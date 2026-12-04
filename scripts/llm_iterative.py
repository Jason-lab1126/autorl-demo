"""Attribution v8: iterative LLM proposer (propose -> replay -> feed residuals back -> propose again) and the
20-knob candidate space, on the 52 logs flagged in v7.

Experiments (results under results/attr/v8/<exp>/):
    iter7      7 knobs, iterative: 3 rounds x 1 request x up to 5 candidates (15 replays per log, as in v7)
    single20   20 knobs, single shot: 1 round x 3 requests x up to 5 candidates (v7's protocol on the bigger space)
    iter20     20 knobs, iterative, 3 rounds x 1 request
    random20   random search over the 20 knobs, 15 candidates per log (no LLM)
v7's single-shot LLM (7 knobs) and random search (7 knobs) are the reference arms; their replays are reused.

Prompt: the v7 "neutral" system prompt (task, knobs and ranges, both directions per knob, no example of any
direction). From round 2 on, the user message also lists every candidate already replayed for this log with its
residual (absolute, over the noise floor, relative to the best existing candidate) and, for the best one so far,
where it still misses (by joint and by phase), i.e. the same evidence format as the round-1 summary. Facts only, no hint.

Phases (WL env unless noted; the API part runs in .venv-llm via scripts/llm_round_batch.py):
    python scripts/llm_iterative.py --phase estimate                       # API cost estimate for every experiment
    python scripts/llm_iterative.py --phase prepare --exp iter7 --round 1  # request file of the round
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_round_batch.py --exp iter7 --round 1 --phase submit|collect
    python scripts/llm_iterative.py --phase replay --exp iter7 --round 1 --gpus 0,1
    ... rounds 2, 3 ...
    python scripts/llm_iterative.py --phase random --gpus 0,1               # random20 candidates + replays
    python scripts/llm_iterative.py --phase smoke --gpus 0                  # one replay per new knob (sanity check)
    python scripts/llm_iterative.py --phase report                         # results/attr/attribution_v8.md
scripts/attr_v8_pipeline.sh runs the whole thing in order.
All method comparisons: paired cluster bootstrap over the same logs + Holm over the report, alpha 0.05.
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
from llm_knobs import KNOB_SETS  # noqa: E402
from traj_metrics import joint_sd  # noqa: E402

parser = argparse.ArgumentParser(description="Attribution v8: iterative LLM proposer, 20 knobs.")
parser.add_argument("--phase", required=True, choices=["estimate", "prepare", "replay", "random", "smoke", "report"])
parser.add_argument("--exp", default="iter7")
parser.add_argument("--round", type=int, default=1)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--gpus", default="")
parser.add_argument("--stop_ratio", type=float, default=0.0,
                    help="Stop iterating on a log once its best residual is within this multiple of the noise floor"
                         " (0 = never stop early: every log gets the full replay budget).")
args8, _ = parser.parse_known_args()
args = ev.args
LVL, MAIN, OUT = v6.LVL, v6.MAIN, v6.OUT
V8 = os.path.join(OUT, "v8")
SUMMARIES = os.path.join(OUT, "v7_summaries.json")
REPLAY_DIR = os.path.join(args.dir, "replay_llm8")
# where existing replays of a candidate key may already be (keys are shared across experiments and with v7)
CACHE_DIRS = [REPLAY_DIR, os.path.join(args.dir, "replay_llm7"), os.path.join(args.dir, "replay_rand7")]
MD = os.path.join(OUT, "attribution_v8.md")

EXPS = {
    "iter7": {"knobs": "7", "rounds": 3, "samples": 1},
    "single20": {"knobs": "20", "rounds": 1, "samples": 3},
    "iter20": {"knobs": "20", "rounds": 3, "samples": 1},
}
RANDOM20 = os.path.join(V8, "random20", "proposals.json")
N_RANDOM = 15
# Sonnet 5.5 prices, batch at 50%; v7's mean output tokens per request scale with the knob count (knob_analysis)
PRICE_IN, PRICE_OUT, BATCH = 2.0e-6, 10.0e-6, 0.5


def tag_of(ep):
    return f"{ep['batch']}_env{ep['env']}"


def exp_dir(exp):
    return os.path.join(V8, exp)


def proposals_path(exp, rnd):
    return os.path.join(exp_dir(exp), f"round{rnd}_proposals.json")


def load_proposals(exp, upto=None) -> dict:
    """tag -> candidates of all rounds up to ``upto`` (each tagged with its round)."""
    out = {}
    rounds = EXPS[exp]["rounds"] if upto is None else upto
    for r in range(1, rounds + 1):
        p = proposals_path(exp, r)
        if os.path.isfile(p):
            for tag, cands in json.load(open(p)).items():
                out.setdefault(tag, []).extend({**c, "round": r} for c in cands)
    return out


def replay_path(bid, key) -> str:
    for d in CACHE_DIRS:
        p = os.path.join(d, f"{bid}__{key}.npz")
        if os.path.isfile(p):
            return p
    return os.path.join(REPLAY_DIR, f"{bid}__{key}.npz")


# evidence


def deviation_profile(ep, rep_path) -> dict:
    """Where a replay still misses the log: mean |deviation| / joint sd by joint and by phase (as in the summary)."""
    log = v4.load(f"logs/{ep['batch']}.npz")
    rep = dict(np.load(rep_path))
    e = ep["env"]
    steps = min(len(log["alive"]), len(rep["alive"]))
    m = log["alive"][:steps, e] & rep["alive"][:steps, e]
    sd_tau, sd_q = joint_sd(log, "applied_torque")
    dtau = np.abs(rep["applied_torque"][:steps, e] - log["applied_torque"][:steps, e]) / sd_tau
    dq = np.abs(rep["joint_pos"][:steps, e] - log["joint_pos"][:steps, e]) / sd_q
    close = np.nonzero(log["action"][:steps, e, 7] < 0)[0]
    t_close = int(close[0]) if len(close) else steps
    z = log["cube_pos"][:steps, e, 2]
    lifted = np.nonzero(z > z[0] + 0.02)[0]
    t_lift = int(lifted[0]) if len(lifted) else steps
    phases = {"approach": (0, t_close), "grasp_and_lift": (t_close, max(t_lift, t_close)),
              "transport_and_hold": (max(t_lift, t_close), steps)}
    per_phase = {}
    for name, (a, b) in phases.items():
        idx = np.arange(a, b)
        idx = idx[m[idx]] if len(idx) else idx
        per_phase[name] = {"torque_dev_sd": round(float(dtau[idx].mean()), 3) if len(idx) else None,
                           "position_dev_sd": round(float(dq[idx].mean()), 3) if len(idx) else None}
    names = [str(n) for n in log["joint_names"]]
    by_joint = {n: {"torque_dev_sd": round(float(dtau[m, j].mean()), 3), "position_dev_sd": round(float(dq[m, j].mean()), 3)}
                for j, n in enumerate(names)}
    return {"by_joint": by_joint, "by_phase": per_phase}


def history(ep, cands, ks, floor) -> tuple[dict, float]:
    """Replayed candidates of earlier rounds for one log, with their residuals; (history block, best over floor)."""
    res = ep["levels"][LVL]["res"][MAIN]
    best_existing = min(res.values())
    tried, seen = [], set()
    for c in cands:
        key = ks.key(c)
        path = replay_path(ep["batch"], key)
        if key in seen or not os.path.isfile(path):
            continue
        seen.add(key)
        r = v6.residual_of(ep, path)
        tried.append({"round": c["round"], "changed_knobs": ks.changed(c), "residual": round(r, 4),
                      "residual_over_noise_floor": round(r / floor, 1),
                      "residual_relative_to_best_existing_candidate": round(r / best_existing, 3), "_path": path})
    if not tried:
        return {}, best_existing / floor
    best = min(tried, key=lambda t: t["residual"])
    block = {
        "candidates_already_replayed": [{k: v for k, v in t.items() if k != "_path"} for t in tried],
        "best_replayed_candidate": best["changed_knobs"],
        "deviation_from_best_replayed_candidate": deviation_profile(ep, best["_path"]),
    }
    return block, min(best["residual"], best_existing) / floor


HISTORY_NOTE = ("Rounds so far: the candidates listed under replay_history were replayed on this episode; their residuals"
                " are in the same units as existing_candidates. Do not repeat a candidate that was already replayed."
                " Propose 3 to 5 new candidates.")


def build_request(summary, ks, hist) -> tuple[str, str, dict]:
    system = llm.PROPOSER_SYSTEM_NEUTRAL.format(knobs=ks.knob_text())
    s = dict(summary)
    s["simulator_configuration"] = ks.sim_config
    if hist:
        s["replay_history"] = hist
    user = "Episode summary (JSON):\n" + json.dumps(s, indent=1)
    if hist:
        user += "\n\n" + HISTORY_NOTE
    return system, user, ks.schema()


def setup():
    episodes, kept, train, floors, neff, T = v6.setup()
    flagged, tau_other = v6.flagged_logs(kept, train, floors, neff, T)
    return kept, flagged, floors, neff, T, tau_other


def prepare(flagged, floors):
    exp, rnd = args8.exp, args8.round
    cfg = EXPS[exp]
    ks = KNOB_SETS[cfg["knobs"]]
    summaries = json.load(open(SUMMARIES))
    floor = floors[(MAIN, LVL)]["mean"]
    os.makedirs(exp_dir(exp), exist_ok=True)
    prev = load_proposals(exp, rnd - 1) if rnd > 1 else {}
    reqs, stopped = [], []
    for ep in flagged:
        tag = tag_of(ep)
        hist, best_over_floor = history(ep, prev.get(tag, []), ks, floor) if rnd > 1 else ({}, None)
        if rnd > 1 and args8.stop_ratio > 0 and best_over_floor <= args8.stop_ratio:
            stopped.append(tag)
            continue
        system, user, schema = build_request(summaries[tag], ks, hist)
        for i in range(cfg["samples"]):
            reqs.append({"custom_id": f"{tag}-r{rnd}-s{i}", "tag": tag, "round": rnd, "sample": i,
                         "params": llm.request_params(system, user, schema)})
    path = os.path.join(exp_dir(exp), f"round{rnd}_requests.json")
    with open(path, "w") as f:
        json.dump({"exp": exp, "round": rnd, "knobs": cfg["knobs"], "requests": reqs}, f)
    print(f"[v8] {exp} round {rnd}: {len(reqs)} requests for {len(reqs) // cfg['samples']} logs"
          f" ({len(stopped)} stopped early) -> {path}")


# replays


def run_replays(jobs, name):
    jobs = [j for j in jobs if not os.path.isfile(j["out"])]
    print(f"[v8] {name}: {len(jobs)} new replay jobs")
    if not jobs:
        return
    os.makedirs(REPLAY_DIR, exist_ok=True)
    v5.args5.workers = args8.workers
    v5.args5.gpus = args8.gpus
    v5.run_jobs(jobs, name)


def jobs_for(props: dict, ks) -> list[dict]:
    jobs = {}
    for tag, cands in props.items():
        bid = tag.split("_env")[0]
        for c in cands:
            key = ks.key(c)
            if (bid, key) not in jobs and not os.path.isfile(replay_path(bid, key)):
                jobs[(bid, key)] = {"kind": "replay_cfg", "cfg": ks.to_replay_cfg(c),
                                    "log_path": os.path.join(args.dir, "logs", f"{bid}.npz"),
                                    "out": os.path.join(REPLAY_DIR, f"{bid}__{key}.npz")}
    return list(jobs.values())


def random_candidates(tag: str, ks, n: int = N_RANDOM) -> list[dict]:
    """One or two knobs changed; ints uniform (log-uniform if the range excludes 0), positive floats log-uniform
    (at least 10% from nominal), signed floats uniform, enums uniform over the non-nominal options."""
    rng = np.random.default_rng(int(hashlib.sha256(f"v8|{ks.name}|{tag}".encode()).hexdigest()[:8], 16))
    names = list(ks.knobs)
    out, keys = [], set()
    while len(out) < n:
        c = {name: ks.knobs[name][1] for name in names}
        for name in rng.choice(names, size=int(rng.integers(1, 3)), replace=False):
            kind, nominal, lo, hi, _, _ = ks.knobs[name]
            for _ in range(100):
                if kind == "enum":
                    v = str(rng.choice([o for o in hi if o != nominal]))
                elif kind == "int":
                    v = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi))))) if lo > 0 else int(rng.integers(lo, hi + 1))
                elif kind == "float":
                    v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
                    if abs(np.log(v / nominal)) < np.log(1.1):
                        continue
                else:
                    v = float(rng.uniform(lo, hi))
                    if abs(v - nominal) < 0.1 * (hi - lo) / 2:
                        continue
                if v != nominal:
                    break
            c[name] = v
        v = ks.validate({**c, "kind": "random", "rationale": ""})
        if v is None or ks.key(v) in keys:
            continue
        keys.add(ks.key(v))
        out.append({**v, "sample": len(out) // 5, "round": 1})
    return out


SMOKE = {  # one non-nominal value per new knob, replayed on one log
    "robot_solver_velocity_iterations": 4, "cube_solver_velocity_iterations": 8, "solver_type": "PGS",
    "contact_restitution": 0.5, "friction_correlation_distance": 0.025, "cube_max_depenetration_velocity": 0.5,
    "arm_stiffness_scale": 2.0, "arm_damping_scale": 3.0, "arm_effort_limit_scale": 0.5, "finger_stiffness_scale": 0.3,
    "cube_size_scale": 1.2, "control_delay_steps": 2, "joint_position_offset_rad": 0.02,
}


def smoke(flagged, floors):
    """Each new knob alone at one non-nominal value on one flagged log: the replay must run, and its residual
    should differ from the nominal replay's (a knob with no effect would be a wiring bug)."""
    ks = KNOB_SETS["20"]
    ep = flagged[0]
    nominal = {n: spec[1] for n, spec in ks.knobs.items()}
    cands = {n: ks.validate({**nominal, n: v, "kind": "smoke"}) for n, v in SMOKE.items()}
    run_replays(jobs_for({tag_of(ep): list(cands.values())}, ks), "v8_smoke")
    r_nom = ep["levels"][LVL]["res"][MAIN]["nominal"]
    floor = floors[(MAIN, LVL)]["mean"]
    print(f"[v8] smoke test on {tag_of(ep)} ({ep['setting']}): nominal residual {r_nom:.4f} ({r_nom / floor:.1f} x floor)")
    for n, c in cands.items():
        path = replay_path(ep["batch"], ks.key(c))
        if not os.path.isfile(path):
            print(f"   {n} = {SMOKE[n]}: replay missing")
            continue
        r = v6.residual_of(ep, path)
        print(f"   {n} = {SMOKE[n]}: residual {r:.4f} ({r / r_nom:.2f} x nominal){'  <- no effect?' if abs(r / r_nom - 1) < 1e-3 else ''}")


# cost estimate


def estimate(flagged):
    """Input tokens from the prompt length (chars / 3.2, calibrated on v7's 156 requests), output tokens from v7's
    mean scaled by the knob count; rounds >= 2 add a history of up to 5 candidates per earlier round."""
    raw = [json.loads(l) for l in open(os.path.join(OUT, "v7_llm_raw.jsonl"))]
    batch = [r for r in raw if r.get("backend") == "api_batch" and "usage" in r]
    summaries = json.load(open(SUMMARIES))
    ks7 = KNOB_SETS["7"]
    chars7 = np.mean([sum(map(len, build_request(summaries[tag_of(ep)], ks7, {})[:2])) + len(json.dumps(ks7.schema())) for ep in flagged])
    in7 = np.mean([r["usage"]["input_tokens"] for r in batch])
    out7 = np.mean([r["usage"]["output_tokens"] for r in batch])
    cpt = chars7 / in7
    # a history entry is ~350 characters; the deviation profile of the best one ~1,500
    total = 0.0
    lines = [f"v7 reference: {len(batch)} requests, mean {in7:.0f} input / {out7:.0f} output tokens, {cpt:.2f} chars per input token."]
    for exp, cfg in EXPS.items():
        ks = KNOB_SETS[cfg["knobs"]]
        base = np.mean([sum(map(len, build_request(summaries[tag_of(ep)], ks, {})[:2])) + len(json.dumps(ks.schema())) for ep in flagged])
        out_tok = out7 * len(ks.knobs) / 7
        cost = 0.0
        for r in range(1, cfg["rounds"] + 1):
            hist_chars = (350 * 5 * (r - 1) + 1500) if r > 1 else 0
            in_tok = (base + hist_chars) / cpt
            n = len(flagged) * cfg["samples"]
            cost += n * BATCH * (in_tok * PRICE_IN + out_tok * PRICE_OUT)
        total += cost
        lines.append(f"{exp}: {len(flagged) * cfg['samples'] * cfg['rounds']} requests, ~{base / cpt:.0f}+ input / ~{out_tok:.0f}"
                     f" output tokens each, estimated ${cost:.2f} (batch)")
    lines.append(f"total ~${total:.2f} (+ 1 standard test call per experiment, ~${total / 150:.2f} each)")
    print("\n".join(lines))


# report


def is_correct(ep, pred) -> bool:
    truth = ep["true"]
    if truth == "H_theta-mass+friction":
        return pred in ("H_theta-mass", "H_theta-friction")
    if truth == "H_other":
        return pred.startswith("H_other")
    return pred == truth


def rescore(ep, cands, ks, floors, neff, T, tau_other):
    extra, extra_class = {}, {}
    for c in cands:
        key = ks.key(c)
        path = replay_path(ep["batch"], key)
        if os.path.isfile(path) and key not in extra:
            extra[key] = v6.residual_of(ep, path)
            extra_class[key] = ks.candidate_class(c)
    p = v5.posterior(ep, LVL, "sum", T, neff, floors, extra=extra, extra_class=extra_class)
    pred = max(p, key=p.get)
    allres = {**ep["levels"][LVL]["res"][MAIN], **extra}
    if min(allres.values()) > tau_other.get(pred, np.inf):
        pred = "H_other"
    best = min(allres, key=allres.get)
    missing = len({ks.key(c) for c in cands}) - len(extra)
    return {"pred": pred, "correct": is_correct(ep, pred), "logbest": float(np.log(allres[best] / floors[(MAIN, LVL)]["mean"])),
            "best": best, "missing": missing, "n_cands": len(cands)}


def methods_table(flagged) -> dict:
    """name -> (knob set, tag -> candidates, rounds) for every arm that has proposals."""
    out = {}
    v7llm, v7rand = os.path.join(OUT, "v7_llm_proposals.json"), os.path.join(OUT, "v7_random_proposals.json")
    for name, path in (("v7 LLM single-shot (7 knobs)", v7llm), ("v7 random (7 knobs)", v7rand)):
        if os.path.isfile(path):
            props = {k.split("|")[0]: [{**c, "round": 1} for c in v] for k, v in json.load(open(path)).items() if k.endswith("|both")}
            out[name] = ("7", props, 1)
    labels = {"iter7": "LLM iterative (7 knobs)", "single20": "LLM single-shot (20 knobs)", "iter20": "LLM iterative (20 knobs)"}
    for exp, cfg in EXPS.items():
        props = load_proposals(exp)
        if props:
            out[labels[exp]] = (cfg["knobs"], props, cfg["rounds"])
    if os.path.isfile(RANDOM20):
        out["random (20 knobs)"] = ("20", json.load(open(RANDOM20)), 1)
    return out


def report(kept, flagged, floors, neff, T, tau_other) -> list[str]:
    v6.COMPARISONS.clear()
    by_tag = {tag_of(ep): ep for ep in flagged}
    tags = sorted(by_tag)
    cl = [by_tag[t]["batch"] for t in tags]
    solver_all = [ep for ep in kept if ep["setting"] == "nu_solver_iters_x0.25"]
    base = {tag_of(ep): max((p := v5.posterior(ep, LVL, "sum", T, neff, floors)), key=p.get) for ep in solver_all}
    solver_tags = [tag_of(ep) for ep in solver_all]
    cl24 = [t.split("_env")[0] for t in solver_tags]
    non_solver = [t for t in tags if by_tag[t]["setting"] != "nu_solver_iters_x0.25"]
    methods = methods_table(flagged)
    res, curve = {}, {}
    for name, (kn, props, rounds) in methods.items():
        ks = KNOB_SETS[kn]
        res[name] = {t: rescore(by_tag[t], props.get(t, []), ks, floors, neff, T, tau_other) for t in tags}
        for t in tags:
            res[name][t]["lowers"] = v7_lowers([c for c in props.get(t, [])])
        if rounds > 1:  # accuracy after each round (cumulative candidates)
            curve[name] = [np.mean([rescore(by_tag[t], [c for c in props.get(t, []) if c["round"] <= r], ks, floors, neff, T, tau_other)["correct"]
                                    for t in tags]) for r in range(1, rounds + 1)]

    def solver_correct(name):
        return [float((res[name][t]["pred"] if t in res[name] else base[t]) == "H_nu") for t in solver_tags]

    L = ["# Inverse failure attribution v8: iterative LLM proposer and a 20-knob candidate space", "",
         f"{len(flagged)} flagged logs (as in v7). v5 likelihood (summed, common n_eff, T = {T:.3g}), sensor noise x1.",
         "Every arm has the same replay budget per log: 15 candidates (single shot: 3 requests x 5; iterative: 3 rounds x 1",
         "request x 5, each round seeing the residuals of the earlier rounds; random search: 15).", ""]
    L += ["## 1. Results on the flagged logs", "",
          "Correct: the true class; for the H_other logs (action delay) any H_other-* class (a delay or sensor candidate, or the",
          "H_other threshold); compound: mass or friction. Mis-proposal rate: share of samples on the non-solver logs that lower",
          "a solver iteration count.", "",
          "| method | correct / flagged | nu_solver correct / 24 | mis-proposal rate (non-solver) | median log(best residual / floor) | replays missing |",
          "|---|---|---|---|---|---|"]
    for name, r in res.items():
        L.append(f"| {name} | {sum(v['correct'] for v in r.values())} / {len(r)} | {int(sum(solver_correct(name)))} / {len(solver_tags)} |"
                 f" {np.mean([r[t]['lowers'] for t in non_solver]) * 100:.0f}% | {np.median([v['logbest'] for v in r.values()]):.2f} |"
                 f" {sum(v['missing'] for v in r.values())} |")
    if curve:
        L += ["", "Iterative arms, accuracy on the flagged logs after each round (cumulative candidates):", "",
              "| method | " + " | ".join(f"round {i + 1}" for i in range(max(map(len, curve.values())))) + " |",
              "|---|" + "---|" * max(map(len, curve.values()))]
        for name, c in curve.items():
            L.append(f"| {name} | " + " | ".join(f"{x * 100:.0f}%" for x in c) + " |")
    L += ["", "Per setting (correct / logs):", "", "| setting | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for s in sorted({ep["setting"] for ep in flagged}):
        st = [t for t in tags if by_tag[t]["setting"] == s]
        L.append(f"| {s} | " + " | ".join(f"{sum(res[n][t]['correct'] for t in st)} / {len(st)}" for n in res) + " |")
    L += ["", "Predicted class counts:", ""]
    for name, r in res.items():
        counts = {}
        for v in r.values():
            counts[v["pred"]] = counts.get(v["pred"], 0) + 1
        L.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    L += [""]

    pairs = [("LLM iterative (7 knobs)", "v7 LLM single-shot (7 knobs)"), ("LLM iterative (7 knobs)", "v7 random (7 knobs)"),
             ("LLM single-shot (20 knobs)", "v7 LLM single-shot (7 knobs)"), ("LLM single-shot (20 knobs)", "random (20 knobs)"),
             ("LLM iterative (20 knobs)", "LLM single-shot (20 knobs)"), ("LLM iterative (20 knobs)", "random (20 knobs)"),
             ("LLM iterative (20 knobs)", "LLM iterative (7 knobs)"), ("random (20 knobs)", "v7 random (7 knobs)")]
    for a, b in pairs:
        if a in res and b in res:
            v6.COMPARISONS.append((f"{a} vs {b}", [float(res[a][t]["correct"]) for t in tags], [float(res[b][t]["correct"]) for t in tags], cl, "correct on the flagged logs"))
            v6.COMPARISONS.append((f"{a} vs {b}", solver_correct(a), solver_correct(b), cl24, "H_nu on the 24 nu_solver logs"))
            v6.COMPARISONS.append((f"{a} vs {b}", [res[a][t]["logbest"] for t in tags], [res[b][t]["logbest"] for t in tags], cl, "log(best residual / floor), lower is better"))
    if v6.COMPARISONS:
        L += v6.comparisons_section()
    return L


def v7_lowers(cands) -> float:
    samples = sorted({(c.get("round", 1), c["sample"]) for c in cands})
    return float(np.mean([v6.solver_direction([c for c in cands if (c.get("round", 1), c["sample"]) == s])[0] for s in samples])) if samples else 0.0


def main():
    kept, flagged, floors, neff, T, tau_other = setup()
    if args8.phase == "estimate":
        estimate(flagged)
    elif args8.phase == "prepare":
        prepare(flagged, floors)
    elif args8.phase == "replay":
        ks = KNOB_SETS[EXPS[args8.exp]["knobs"]]
        props = json.load(open(proposals_path(args8.exp, args8.round)))
        run_replays(jobs_for(props, ks), f"v8_{args8.exp}_r{args8.round}")
    elif args8.phase == "random":
        ks = KNOB_SETS["20"]
        os.makedirs(os.path.dirname(RANDOM20), exist_ok=True)
        props = {tag_of(ep): random_candidates(tag_of(ep), ks) for ep in flagged}
        with open(RANDOM20, "w") as f:
            json.dump(props, f, indent=1)
        run_replays(jobs_for(props, ks), "v8_random20")
    elif args8.phase == "smoke":
        smoke(flagged, floors)
    else:
        L = report(kept, flagged, floors, neff, T, tau_other)
        with open(MD, "w") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
