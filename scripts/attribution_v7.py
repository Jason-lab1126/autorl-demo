"""Attribution v7: LLM proposals through the Messages Batches API with a neutral prompt, against a random-search
control with the same replay budget.

Phases (WL env; the API calls run separately in the LLM venv, scripts/llm_batch.py):
    python scripts/attribution_v7.py --phase summaries      # evidence summaries of the flagged logs
    python scripts/attribution_v7.py --phase replay         # replay LLM and random-search candidates (needs a free GPU)
    python scripts/attribution_v7.py --phase report         # results/attr/attribution_v7.md

LLM: claude-sonnet-5-5, prompt style "neutral" (the task, the knobs and their ranges, both directions per knob,
no example of any direction), context "both", 3 samples x up to 5 candidates per log, Batch API.
Random search: 15 candidates per log on the same knobs and ranges (one or two knobs changed, values log-uniform
within the range, enum values uniform over the non-nominal options, rounded like the LLM's), fixed seed.
Theta: the final estimate is v4's per-axis fit; v6's 2-D quadratic is in the appendix.
All method comparisons: paired cluster bootstrap over the same logs, Holm over every comparison, alpha 0.05.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attribution_eval as ev  # noqa: E402
import attribution_v4 as v4  # noqa: E402
import attribution_v5 as v5  # noqa: E402
import attribution_v6 as v6  # noqa: E402
import llm_attribution as llm  # noqa: E402
from attr_common import CANDIDATES, CLASSES  # noqa: E402

parser = argparse.ArgumentParser(description="Attribution v7.")
parser.add_argument("--phase", required=True, choices=["summaries", "replay", "report"])
parser.add_argument("--workers", type=int, default=6)
parser.add_argument("--gpus", default="", help="Comma-separated GPU indices for the replays, one runner per GPU.")
args7, _ = parser.parse_known_args()
args = ev.args
LVL, MAIN, OUT = v6.LVL, v6.MAIN, v6.OUT
SUMMARIES = os.path.join(OUT, "v7_summaries.json")
RAW = os.path.join(OUT, "v7_llm_raw.jsonl")
PROPOSALS = os.path.join(OUT, "v7_llm_proposals.json")
RANDOM = os.path.join(OUT, "v7_random_proposals.json")
DIRS = {"llm": os.path.join(args.dir, "replay_llm7"), "random": os.path.join(args.dir, "replay_rand7")}
N_RANDOM = 15


def tag_of(ep):
    return f"{ep['batch']}_env{ep['env']}"


# random search


def random_candidates(tag: str, n: int = N_RANDOM) -> list[dict]:
    rng = np.random.default_rng(int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16))
    names = list(llm.KNOBS)
    out, keys = [], set()
    while len(out) < n:
        c = {name: llm.KNOBS[name][1] for name in names}
        for name in rng.choice(names, size=int(rng.integers(1, 3)), replace=False):
            kind, nominal, lo, hi, _ = llm.KNOBS[name]
            for _ in range(100):
                if kind == "enum":
                    v = str(rng.choice([o for o in hi if o != nominal]))
                elif kind == "int":
                    v = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
                else:
                    v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                    if abs(np.log(v / nominal)) < np.log(1.1):
                        continue
                if v != nominal:
                    break
            c[name] = v
        v = llm.validate_candidate({**c, "kind": "random", "rationale": ""})
        if v is None or llm.candidate_key(v) in keys:
            continue
        keys.add(llm.candidate_key(v))
        out.append({**v, "sample": len(out) // 5})  # 3 "samples" of 5, mirroring the LLM's structure
    return out


# scoring


def rescore(ep, cands, floors, neff, T, tau_other, replay_dir):
    extra, extra_class = {}, {}
    for c in cands:
        ck = llm.candidate_key(c)
        path = os.path.join(replay_dir, f"{ep['batch']}__{ck}.npz")
        if os.path.isfile(path) and ck not in extra:
            extra[ck] = v6.residual_of(ep, path)
            extra_class[ck] = llm.candidate_class(c)
    p = v5.posterior(ep, LVL, "sum", T, neff, floors, extra=extra, extra_class=extra_class)
    pred = max(p, key=p.get)
    allres = {**ep["levels"][LVL]["res"][MAIN], **extra}
    if min(allres.values()) > tau_other.get(pred, np.inf):
        pred = "H_other"
    missing = len({llm.candidate_key(c) for c in cands}) - len(extra)
    return pred, float(np.log(min(allres.values()) / floors[(MAIN, LVL)]["mean"])), missing


def is_correct(ep, pred) -> bool:
    truth = ep["true"]
    if truth == "H_theta-mass+friction":
        return pred in ("H_theta-mass", "H_theta-friction")
    return pred == truth


def lowers_solver(cands) -> float:
    """Share of samples (groups of up to 5 candidates) with a candidate lowering a solver iteration count."""
    samples = sorted({c["sample"] for c in cands})
    return float(np.mean([v6.solver_direction([c for c in cands if c["sample"] == s])[0] for s in samples])) if samples else 0.0


def main():
    episodes, kept, train, floors, neff, T = v6.setup()
    flagged, tau_other = v6.flagged_logs(kept, train, floors, neff, T)
    if args7.phase == "summaries":
        joint_names = [str(n) for n in v4.load(f"logs/{flagged[0]['batch']}.npz")["joint_names"]]
        summaries = {tag_of(ep): v5.proposer_summary(ep, LVL, floors, joint_names) for ep in flagged}
        with open(SUMMARIES, "w") as f:
            json.dump(summaries, f, indent=1)
        print(f"[v7] wrote {len(summaries)} summaries to {SUMMARIES}")
        return
    if args7.phase == "replay":
        rand = {f"{tag_of(ep)}|both": random_candidates(tag_of(ep)) for ep in flagged}
        with open(RANDOM, "w") as f:
            json.dump(rand, f, indent=1)
        jobs = {}
        for name, path in (("llm", PROPOSALS), ("random", RANDOM)):
            if not os.path.isfile(path):
                print(f"[v7] {path} missing, skipping {name}")
                continue
            for key, cands in json.load(open(path)).items():
                bid = key.split("_env")[0]
                for c in cands:
                    ck = llm.candidate_key(c)
                    jobs[(name, bid, ck)] = {"kind": "replay_cfg", "cfg": llm.to_replay_cfg(c),
                                             "log_path": os.path.join(args.dir, "logs", f"{bid}.npz"),
                                             "out": os.path.join(DIRS[name], f"{bid}__{ck}.npz")}
        v5.args5.workers = args7.workers
        v5.args5.gpus = args7.gpus
        print(f"[v7] {len(jobs)} replay jobs")
        v5.run_jobs(list(jobs.values()), "v7")
        return
    print("\n".join(report(kept, flagged, floors, neff, T, tau_other)))


def report(kept, flagged, floors, neff, T, tau_other) -> list[str]:
    v6.COMPARISONS.clear()
    solver_all = [ep for ep in kept if ep["setting"] == "nu_solver_iters_x0.25"]
    base = {tag_of(ep): max((p := v5.posterior(ep, LVL, "sum", T, neff, floors)), key=p.get) for ep in solver_all}
    by_tag = {tag_of(ep): ep for ep in flagged}
    base_flagged = {tag_of(ep): "H_other" for ep in flagged}  # by definition, before proposals
    methods = {}
    for name, path, rdir in (("LLM (neutral, API batch)", PROPOSALS, DIRS["llm"]), ("random search", RANDOM, DIRS["random"])):
        if os.path.isfile(path):
            props = {k.split("|")[0]: v for k, v in json.load(open(path)).items() if k.endswith("|both")}
            methods[name] = (props, rdir)
    # earlier prompts (v6, Claude Code CLI) for reference, scored with their own replays
    for name, path in (("LLM (naive, v6 CLI)", v6.llm_files("naive")[1]), ("LLM (counterfactual, leaking, v6 CLI)", v6.llm_files("counterfactual")[1])):
        if os.path.isfile(path):
            methods[name] = ({k.split("|")[0]: v for k, v in json.load(open(path)).items() if k.endswith("|both")}, v6.LLM6_DIR)
    res = {}
    for name, (props, rdir) in methods.items():
        res[name] = {}
        for tag, ep in by_tag.items():
            cands = props.get(tag, [])
            pred, logbest, missing = rescore(ep, cands, floors, neff, T, tau_other, rdir)
            res[name][tag] = {"pred": pred, "correct": is_correct(ep, pred), "logbest": logbest, "missing": missing,
                              "lowers": lowers_solver(cands), "n_cands": len(cands)}
    solver_tags = [tag_of(ep) for ep in solver_all]
    non_solver = [t for t, ep in by_tag.items() if ep["setting"] != "nu_solver_iters_x0.25"]

    def solver_correct(name):
        return [float((res[name][t]["pred"] if t in res[name] else base[t]) == "H_nu") for t in solver_tags]

    L = ["# Inverse failure attribution v7: neutral LLM proposals (Messages Batches API) vs random search", ""]
    L += [f"{len(flagged)} flagged logs (called H_other at x1 by the v5 likelihood + class-conditional threshold): "
          + ", ".join(f"{s} {sum(ep['setting'] == s for ep in flagged)}" for s in sorted({ep['setting'] for ep in flagged})) + ".",
          f"v5 likelihood (summed, common n_eff, T = {T:.3g}), sensor noise x1. nu_solver_iters_x0.25: {len(solver_all)} kept logs,"
          f" {sum(t in by_tag for t in solver_tags)} flagged; the others keep their label ({', '.join(sorted(set(base[t] for t in solver_tags if t not in by_tag)))}).", ""]
    L += api_section()
    L += ["## 1. Results on the flagged logs", "",
          "Correct: the true class (H_other for the action-delay logs; mass or friction for the compound fault). Mis-proposal rate:",
          "share of samples on the 34 non-solver logs that propose lowering a solver iteration count (low = proposals follow",
          "the evidence, not a fixed answer). For random search a 'sample' is a group of 5 of its 15 candidates.", "",
          "| method | correct / 52 flagged | nu_solver correct / 24 | solver logs with a lowering proposal | mis-proposal rate (non-solver) | median log(best residual / floor) | replays missing |",
          "|---|---|---|---|---|---|---|"]
    for name in res:
        r = res[name]
        L.append(f"| {name} | {sum(v['correct'] for v in r.values())} / {len(r)} | {int(sum(solver_correct(name)))} / {len(solver_tags)} |"
                 f" {sum(r[t]['lowers'] > 0 for t in solver_tags if t in r)} / {sum(t in r for t in solver_tags)} |"
                 f" {np.mean([r[t]['lowers'] for t in non_solver]) * 100:.0f}% |"
                 f" {np.median([v['logbest'] for v in r.values()]):.2f} | {sum(v['missing'] for v in r.values())} |")
    L.append(f"| no proposals (v5 + H_other) | {sum(is_correct(by_tag[t], base_flagged[t]) for t in by_tag)} / {len(by_tag)} |"
             f" {sum(base[t] == 'H_nu' for t in solver_tags)} / {len(solver_tags)} | - | - | "
             f"{np.median([np.log(min(by_tag[t]['levels'][LVL]['res'][MAIN].values()) / floors[(MAIN, LVL)]['mean']) for t in by_tag]):.2f} | - |")
    L.append("| oracle (true solver configuration inserted, v5) | - | 24 / 24 | - | - | - | - |")
    L += ["", "Per setting (correct / logs):", "", "| setting | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for s in sorted({ep["setting"] for ep in flagged}):
        tags = [t for t, ep in by_tag.items() if ep["setting"] == s]
        L.append(f"| {s} | " + " | ".join(f"{sum(res[n][t]['correct'] for t in tags)} / {len(tags)}" for n in res) + " |")
    L += [""]

    # comparisons
    tags52 = sorted(by_tag)
    cl52 = [by_tag[t]["batch"] for t in tags52]
    cl24 = [t.split("_env")[0] for t in solver_tags]
    clns = [by_tag[t]["batch"] for t in non_solver]
    A, R = "LLM (neutral, API batch)", "random search"
    C = v6.COMPARISONS
    if A in res and R in res:
        C.append(("LLM (neutral) vs random search", [float(res[A][t]["correct"]) for t in tags52], [float(res[R][t]["correct"]) for t in tags52], cl52, "correct on the 52 flagged logs"))
        C.append(("LLM (neutral) vs random search", solver_correct(A), solver_correct(R), cl24, "H_nu on the 24 nu_solver logs"))
        C.append(("LLM (neutral) vs random search", [res[A][t]["logbest"] for t in tags52], [res[R][t]["logbest"] for t in tags52], cl52, "log(best residual / floor), lower is better"))
        C.append(("LLM (neutral) vs random search", [res[A][t]["lowers"] for t in non_solver], [res[R][t]["lowers"] for t in non_solver], clns, "mis-proposal rate on the 34 non-solver logs"))
    if A in res:
        C.append(("LLM (neutral) vs no proposals", [float(res[A][t]["correct"]) for t in tags52], [float(is_correct(by_tag[t], "H_other")) for t in tags52], cl52, "correct on the 52 flagged logs"))
        C.append(("oracle vs LLM (neutral)", [1.0] * len(solver_tags), solver_correct(A), cl24, "H_nu on the 24 nu_solver logs"))
        for other in ("LLM (naive, v6 CLI)", "LLM (counterfactual, leaking, v6 CLI)"):
            if other in res:
                C.append((f"LLM (neutral) vs {other}", solver_correct(A), solver_correct(other), cl24, "H_nu on the 24 nu_solver logs"))
                C.append((f"LLM (neutral) vs {other}", [res[A][t]["lowers"] for t in non_solver], [res[other][t]["lowers"] for t in non_solver], clns, "mis-proposal rate on the 34 non-solver logs"))
    theta = theta_section(kept, floors, neff, T)
    L += v6.comparisons_section()
    L += theta
    text = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "attribution_v7.md"), "w") as f:
        f.write(text)
    return L


def api_section() -> list[str]:
    L = ["## LLM run", ""]
    if not os.path.isfile(RAW):
        return L + ["Not run yet.", ""]
    recs = [json.loads(line) for line in open(RAW)]
    test = [r for r in recs if r.get("test_call")]
    batch = [r for r in recs if r.get("backend") == "api_batch"]
    ok = [r for r in batch if r.get("valid_candidates", 0) > 0]
    usage_in = sum(r.get("usage", {}).get("input_tokens", 0) for r in batch)
    usage_out = sum(r.get("usage", {}).get("output_tokens", 0) for r in batch)
    L += ["Backend: **Claude Messages API** (`scripts/llm_batch.py`): one standard test call, then the **Message Batches API**.",
          "Model claude-sonnet-5-5 (fixed); reported by the API: " + ", ".join(sorted({m for r in recs for m in r.get("served_by") or []})) + ".",
          "Sampling: default (temperature 1.0). The request does not send `temperature`: Sonnet 5.5 accepts only its defaults and",
          "API version 2026-10-21 (SDK 2.x) rejects the field even at 1.0. No refusal fallback. Prompt style `neutral`, context `both`.",
          f"Batch requests: {len(batch)}; with at least one valid candidate: {len(ok)}; errored/expired: {sum(1 for r in batch if r.get('error'))};"
          f" stop reasons: {', '.join(f'{k} {v}' for k, v in sorted(_count(r.get('stop_reason') for r in batch).items()))}.",
          f"Tokens (batch): {usage_in:,} input, {usage_out:,} output. Cost: test call ${sum(r.get('cost_usd', 0) for r in test):.3f},"
          f" batch ${sum(r.get('cost_usd', 0) for r in batch):.2f} (Sonnet 5.5 prices, batch at 50%).",
          "Raw replies: `results/attr/v7_llm_raw.jsonl`; validated proposals: `results/attr/v7_llm_proposals.json`;"
          " random-search candidates: `results/attr/v7_random_proposals.json`.",
          "Note: `physics_substeps` can only be increased (range 1-4), so that knob has one direction only.", ""]
    return L


def _count(xs):
    out = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def theta_section(kept, floors, neff, T) -> list[str]:
    """Final theta estimates: v4 per-axis fit. Appendix: v6 2-D quadratic (adds its comparison to the Holm family)."""
    eps = v6.theta_episodes(kept)
    truth = {**{s: ("mass", v) for s, v in v4.MASS_TRUE.items()}, **{s: ("fric", v) for s, v in v4.FRIC_TRUE.items()}}
    rows = {}
    floor = floors[(MAIN, LVL)]["mean"]
    for ep in eps:
        res = ep["levels"][LVL]["res"][MAIN]
        est = (v4.axis_fit(res, ev.MASS_AXIS), v4.axis_fit(res, ev.FRIC_AXIS))
        quad = np.exp(v6.quad_fit(v6.theta_points(ep, 2), floor))
        rows.setdefault(ep["setting"], []).append((est, quad, ep["batch"]))
    L = ["## 2. Theta: final estimates (v4 per-axis fit, noise x1)", "",
         "| true setting | n | estimate: median | median abs rel. error |", "|---|---|---|---|"]
    for s in sorted(rows):
        if s.startswith("compound"):
            continue
        p, tv = truth[s]
        i = 0 if p == "mass" else 1
        e = [r[0][i] for r in rows[s]]
        L.append(f"| {s} | {len(e)} | {np.median(e):.2f} | {np.median([abs(x / tv - 1) for x in e]) * 100:.0f}% |")
    comp = rows.get("compound_mass2.5_fric0.4", [])
    if comp:
        L += ["", f"Compound fault (mass x2.5, friction x0.4; {len(comp)} logs): mass x{np.median([r[0][0] for r in comp]):.2f}"
              f" ({np.median([abs(r[0][0] / 2.5 - 1) for r in comp]) * 100:.0f}%), friction x{np.median([r[0][1] for r in comp]):.2f}"
              f" ({np.median([abs(r[0][1] / 0.4 - 1) for r in comp]) * 100:.0f}%)."]
    L += ["", "### Appendix: v6 off-axis 2-D quadratic fit", "",
          "Two rounds of one off-axis replay per log; see attribution_v6.md. It is worse than the per-axis fit (paired comparison",
          "in the table above), so it is not used for the final estimates.", "",
          "| true setting | n | v6 quadratic: median | median abs rel. error |", "|---|---|---|---|"]
    pooled = []
    for s in sorted(rows):
        if s.startswith("compound"):
            continue
        p, tv = truth[s]
        i = 0 if p == "mass" else 1
        q = [r[1][i] for r in rows[s]]
        L.append(f"| {s} | {len(q)} | {np.median(q):.2f} | {np.median([abs(x / tv - 1) for x in q]) * 100:.0f}% |")
        pooled += [(abs(np.log(r[1][i] / tv)), abs(np.log(r[0][i] / tv)), r[2]) for r in rows[s]]
    v6.COMPARISONS.append(("theta: v6 quadratic (appendix) vs v4 per-axis (final)", [x[0] for x in pooled], [x[1] for x in pooled],
                           [x[2] for x in pooled], "abs log error of the true parameter"))
    return L + [""]


if __name__ == "__main__":
    main()
