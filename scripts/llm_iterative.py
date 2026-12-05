"""Attribution v8: iterative LLM proposer (propose -> replay -> feed residuals back -> propose again), scored with v7b's
complexity penalty and held-out validation ((a)+(b)), on every log flagged H_other at x1.

Data added for v8 (GPU only, no API): 3 more batches of other_action_delay (seeds 6-8, batches d00-d02), so the
action-delay and solver settings both have 6 batches; and 9 calibration batches of gripper force-limit faults
(calib_grip_x0.6 / x0.35 / x0.15, seeds 3-5, batches k00-k08) that set the H_other threshold of H_theta-gripper (a
class only proposals imply; v7b used the pooled training threshold for it). The calibration logs are never scored.

Arms (same replay budget, at most 15 candidates per log):
    iter7      LLM, 7 knobs, iterative: 3 rounds x 1 request x up to 5 candidates
    single7    LLM, 7 knobs, single shot: 1 round x 3 requests x up to 5 candidates (same prompt as iter7's round 1)
    random7    random search over the 7 knobs, 15 per log (v7's sampler and seeds; v7's sets reused where they exist)
    single20 / iter20 / random20: the 20-knob versions, run only after the 7-knob report.

Prompt: the v7 "neutral" system prompt (task, knobs and ranges, both directions per knob, no example of any
direction). From round 2 on, the user message also lists every candidate already replayed for this log with its
residual (absolute, over the noise floor, relative to the best existing candidate) and, for the best one so far,
where it still misses (by joint and by phase). Facts only, no hint. Every request and raw reply is kept
(results/attr/v8/<exp>/round<r>_requests.json, round<r>_raw.jsonl).

Phases (WL env unless noted; the API part runs in .venv-llm via scripts/llm_round_batch.py):
    python scripts/llm_iterative.py --phase data --gpus 1 --workers 8      # records + presets of the new batches
    python scripts/llm_iterative.py --phase summaries                      # evidence summaries of all flagged logs
    python scripts/llm_iterative.py --phase estimate --exps iter7,single7  # API cost estimate
    python scripts/llm_iterative.py --phase prepare --exp iter7 --round 1  # request file of the round
    env -u PYTHONPATH .venv-llm/bin/python scripts/llm_round_batch.py --exp iter7 --round 1 --phase submit|collect
    python scripts/llm_iterative.py --phase replay --exp iter7 --round 1 --gpus 0,1   # each proposal on its own log
    ... rounds 2, 3 ...
    python scripts/llm_iterative.py --phase random7 --gpus 1               # random-search arm
    python scripts/llm_iterative.py --phase validate --gpus 1 --max_jobs 300   # held-out replays (exit 3: more to do)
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
from attr_common import CALIB_SETTINGS, CANDIDATES  # noqa: E402
from llm_knobs import KNOB_SETS  # noqa: E402
from traj_metrics import joint_sd  # noqa: E402

parser = argparse.ArgumentParser(description="Attribution v8: iterative LLM proposer, 20 knobs.")
parser.add_argument("--phase", required=True,
                    choices=["data", "summaries", "estimate", "prepare", "replay", "random7", "validate", "random", "smoke", "report"])
parser.add_argument("--exp", default="iter7")
parser.add_argument("--exps", default="iter7,single7", help="--phase estimate / validate / report: experiments to include.")
parser.add_argument("--round", type=int, default=1)
parser.add_argument("--workers", default="8", help="Workers per GPU, one value or one per --gpus entry.")
parser.add_argument("--gpus", default="")
parser.add_argument("--max_jobs", type=int, default=0, help="--phase validate: run at most this many replays (0 = all).")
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
CACHE_DIRS = [REPLAY_DIR, os.path.join(args.dir, "replay_llm7"), os.path.join(args.dir, "replay_rand7"),
              os.path.join(args.dir, "replay_v7b")]
MD = os.path.join(OUT, "attribution_v8.md")
LABELS_V7B = os.path.join(args.dir, "labels_v7b.json")
LABELS_V8 = os.path.join(args.dir, "labels_v8.json")
DELAY_SEEDS = [6, 7, 8]
CALIB_SEEDS = [3, 4, 5]
GRIP_GRID = [0.7, 0.45, 0.2]  # gripper_effort_scale "presets" for the calibration threshold (calibration logs: 0.6 / 0.35 / 0.15)
SUMMARIES8 = os.path.join(V8, "summaries.json")
RANDOM7 = os.path.join(V8, "random7", "proposals.json")
SOLVER, DELAY = "nu_solver_iters_x0.25", "other_action_delay"

EXPS = {
    "iter7": {"knobs": "7", "rounds": 3, "samples": 1},
    "single7": {"knobs": "7", "rounds": 1, "samples": 3},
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


def new_batches() -> dict:
    out = {f"d{i:02d}": {"setting": DELAY, "seed": sd, "true_class": "H_other"} for i, sd in enumerate(DELAY_SEEDS)}
    pairs = [(st, sd) for st in CALIB_SETTINGS for sd in CALIB_SEEDS]
    out.update({f"k{i:02d}": {"setting": st, "seed": sd, "true_class": "H_theta-gripper"} for i, (st, sd) in enumerate(pairs)})
    return out


def data_ready() -> bool:
    return all(os.path.isfile(os.path.join(args.dir, "replay", f"{b}__{c}.npz")) for b in new_batches() for c in CANDIDATES)


def grip_candidates() -> list[dict]:
    ks = KNOB_SETS["7"]
    nominal = {n: spec[1] for n, spec in ks.knobs.items()}
    return [ks.validate({**nominal, "gripper_effort_scale": x, "kind": "do_theta"}) for x in GRIP_GRID]


def setup():
    v4.EXTRA_LABELS[:] = [LABELS_V7B] + ([LABELS_V8] if data_ready() else [])
    episodes, kept, train, floors, neff, T = v6.setup()
    flagged, tau_other = v6.flagged_logs(kept, train, floors, neff, T)
    return episodes, kept, flagged, floors, neff, T, tau_other


def v7b_module():
    """attribution_v7b (scorer, penalty fit, residual cache); its parser needs a phase it knows."""
    saved = sys.argv
    sys.argv = [saved[0], "--phase", "report"]
    try:
        import attribution_v7b as m
    finally:
        sys.argv = saved
    if REPLAY_DIR not in m.REPLAY_DIRS:
        m.REPLAY_DIRS.append(REPLAY_DIR)
    return m


def data():
    """Records and preset replays of the new batches, and the gripper grid on the calibration batches."""
    nb = new_batches()
    with open(LABELS_V8, "w") as f:
        json.dump(nb, f, indent=1)
    logp = lambda b: os.path.join(args.dir, "logs", f"{b}.npz")  # noqa: E731
    run_replays([{"kind": "record", "setting": lab["setting"], "seed": lab["seed"], "out": logp(b)} for b, lab in nb.items()], "v8_records")
    ks = KNOB_SETS["7"]
    jobs = [{"kind": "replay", "cand": c, "log_path": logp(b), "out": os.path.join(args.dir, "replay", f"{b}__{c}.npz")}
            for b in nb for c in CANDIDATES]
    jobs += [{"kind": "replay_cfg", "cfg": ks.to_replay_cfg(c), "log_path": logp(b), "out": os.path.join(REPLAY_DIR, f"{b}__{ks.key(c)}.npz")}
             for b in nb if b.startswith("k") for c in grip_candidates()]
    run_replays(jobs, "v8_data")


def summaries(flagged, floors):
    summ = json.load(open(SUMMARIES))
    joint_names = [str(n) for n in v4.load(f"logs/{flagged[0]['batch']}.npz")["joint_names"]]
    new = [ep for ep in flagged if tag_of(ep) not in summ]
    for ep in new:
        summ[tag_of(ep)] = v5.proposer_summary(ep, LVL, floors, joint_names)
    out = {tag_of(ep): summ[tag_of(ep)] for ep in flagged}
    os.makedirs(V8, exist_ok=True)
    with open(SUMMARIES8, "w") as f:
        json.dump(out, f, indent=1)
    counts = {}
    for ep in flagged:
        counts[ep["setting"]] = counts.get(ep["setting"], 0) + 1
    print(f"[v8] {len(flagged)} flagged logs ({len(new)} new summaries) -> {SUMMARIES8}: {counts}")


def random7(flagged):
    """v7's random search (same sampler and seed per log); v7's sets reused for the logs v7 already had."""
    m = v7b_module()
    v7r = {k.split("|")[0]: v for k, v in json.load(open(os.path.join(OUT, "v7_random_proposals.json"))).items() if k.endswith("|both")}
    props = {tag_of(ep): [{**c, "round": 1} for c in (v7r.get(tag_of(ep)) or m.random_set(tag_of(ep)))] for ep in flagged}
    os.makedirs(os.path.dirname(RANDOM7), exist_ok=True)
    with open(RANDOM7, "w") as f:
        json.dump(props, f, indent=1)
    run_replays(jobs_for(props, KNOB_SETS["7"]), "v8_random7")


def arms_7(flagged) -> dict:
    """arm name -> tag -> candidates (with their round) for the 7-knob arms that exist."""
    out = {"no proposals": {}}
    if os.path.isfile(proposals_path("single7", 1)):
        out["LLM single-shot"] = load_proposals("single7")
    if os.path.isfile(proposals_path("iter7", 1)):
        props = load_proposals("iter7")
        for r in range(1, EXPS["iter7"]["rounds"] + 1):
            if os.path.isfile(proposals_path("iter7", r)):
                out["LLM iterative, round 1" if r == 1 else f"LLM iterative, rounds 1-{r}"] = \
                    {t: [c for c in cs if c["round"] <= r] for t, cs in props.items()}
    if os.path.isfile(RANDOM7):
        out["random search"] = json.load(open(RANDOM7))
    return out


def validate(episodes, flagged):
    """(b)'s replays: every proposed configuration on every batch of its log's setting."""
    batches = {}
    for ep in episodes:
        batches.setdefault(ep["setting"], set()).add(ep["batch"])
    ks = KNOB_SETS["7"]
    setting = {tag_of(ep): ep["setting"] for ep in flagged}
    jobs = {}
    for name, props in arms_7(flagged).items():
        for tag, cands in props.items():
            for c in cands:
                key = ks.key(c)
                for b in sorted(batches[setting[tag]]):
                    if (b, key) not in jobs and not os.path.isfile(replay_path(b, key)):
                        jobs[(b, key)] = {"kind": "replay_cfg", "cfg": ks.to_replay_cfg(c), "log_path": os.path.join(args.dir, "logs", f"{b}.npz"),
                                          "out": os.path.join(REPLAY_DIR, f"{b}__{key}.npz")}
    todo = sorted(jobs.values(), key=lambda j: j["out"])
    print(f"[v8] validation: {len(todo)} replays missing", flush=True)
    run_replays(todo[: args8.max_jobs] if args8.max_jobs else todo, "v8_validate")
    if args8.max_jobs and len(todo) > args8.max_jobs:
        sys.exit(3)


def prepare(flagged, floors):
    exp, rnd = args8.exp, args8.round
    cfg = EXPS[exp]
    ks = KNOB_SETS[cfg["knobs"]]
    summaries = json.load(open(SUMMARIES8))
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
    os.makedirs(os.path.join(args.dir, "logs"), exist_ok=True)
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
    """Input tokens from the prompt length (characters per token calibrated on v7's batch requests, using v7's own
    prompt builder), output tokens from v7's mean scaled by the knob count; rounds >= 2 add the replay history
    (~350 characters per replayed candidate, ~1,500 for the deviation profile of the best one)."""
    raw = [json.loads(l) for l in open(os.path.join(OUT, "v7_llm_raw.jsonl"))]
    batch = [r for r in raw if r.get("backend") == "api_batch" and "usage" in r]
    v7s = json.load(open(SUMMARIES))
    chars_v7 = np.mean([sum(map(len, llm.build_prompt(v7s[r["tag"]], "both", "neutral")[:2])) + len(json.dumps(llm.build_prompt(v7s[r["tag"]], "both", "neutral")[2]))
                        for r in batch])
    in7 = np.mean([r["usage"]["input_tokens"] for r in batch])
    out7 = np.mean([r["usage"]["output_tokens"] for r in batch])
    cpt = chars_v7 / in7
    summaries = json.load(open(SUMMARIES8))
    total = 0.0
    lines = [f"v7 reference: {len(batch)} batch requests, mean {in7:.0f} input / {out7:.0f} output tokens, {cpt:.2f} characters per input token.",
             f"{len(flagged)} flagged logs."]
    for exp in args8.exps.split(","):
        cfg = EXPS[exp]
        ks = KNOB_SETS[cfg["knobs"]]
        base = np.mean([sum(map(len, build_request(summaries[tag_of(ep)], ks, {})[:2])) + len(json.dumps(ks.schema())) for ep in flagged])
        out_tok = out7 * len(ks.knobs) / 7
        cost, n_req = 0.0, 0
        for r in range(1, cfg["rounds"] + 1):
            hist_chars = (350 * 5 * (r - 1) + 1500) if r > 1 else 0
            in_tok = (base + hist_chars) / cpt
            n = len(flagged) * cfg["samples"]
            n_req += n
            cost += n * BATCH * (in_tok * PRICE_IN + out_tok * PRICE_OUT)
            lines.append(f"  {exp} round {r}: {n} requests, ~{in_tok:.0f} input / ~{out_tok:.0f} output tokens each, ${n * BATCH * (in_tok * PRICE_IN + out_tok * PRICE_OUT):.2f}")
        test = (base / cpt) * PRICE_IN + out_tok * PRICE_OUT
        total += cost + test
        lines.append(f"{exp}: {n_req} batch requests ${cost:.2f} + 1 standard test call ${test:.2f}")
    lines.append(f"total ~${total:.2f}")
    print("\n".join(lines))


# report


def grip_tau(m, S, calib, lam) -> float:
    """H_other threshold of H_theta-gripper: the 95th percentile, over the kept calibration logs, of the smallest
    penalised residual among the presets plus the gripper grid (counted like presets: one knob, not proposed)."""
    ks = KNOB_SETS["7"]
    vals = []
    for ep in calib:
        cl, _ = S.candidates(ep, [], [], False)
        for c in grip_candidates():
            r = S.R.vec(ep["batch"], ks.key(c))
            cl.append((ks.key(c), "H_theta-gripper", float(r[ep["env"]]), 1, 0))
        vals.append(min(S.posterior(ep, cl, 1, lam, 0.0)[1].values()))
    return float(np.percentile(vals, args.other_quantile))


def lowers(c) -> bool:
    return c["robot_solver_iterations"] < 8 or c["cube_solver_iterations"] < 16


def report(episodes, kept, flagged, floors, neff, T):
    m = v7b_module()
    train = [ep for ep in kept if ep["suite"] == "train"]
    calib = [ep for ep in kept if ep["suite"] == "calib"]
    R = m.Residuals()
    S = m.Scorer(episodes, train, floors, neff, T, R)
    (lam, mu), _ = m.fit_penalty(S, json.load(open(m.TRAIN_RANDOM)), validate=True)
    tau = S.taus(lam)
    tau["H_theta-gripper"] = grip_tau(m, S, calib, lam)
    _, tau_v7 = v6.flagged_logs(kept, train, floors, neff, T)
    arms = arms_7(flagged)
    by_tag = {tag_of(ep): ep for ep in flagged}
    tags = sorted(by_tag)
    solver_kept = [ep for ep in kept if ep["setting"] == SOLVER]
    unflagged_solver = [ep for ep in solver_kept if tag_of(ep) not in by_tag]
    delay = [t for t in tags if by_tag[t]["setting"] == DELAY]
    comp = [t for t in tags if by_tag[t]["setting"].startswith("compound")]
    stags = sorted(tag_of(ep) for ep in solver_kept)
    variants = {"v7 rule": (0.0, 0.0, False, tau_v7, True), "(a)+(b)": (lam, mu, True, tau, False)}
    res = {}
    for vname, (lm, mu_, val, tv, v7t) in variants.items():
        for aname, props in arms.items():
            r = m.evaluate(S, flagged, props, "own", lm, mu_, val, tv, v7_tau=v7t)
            r.update(m.evaluate(S, unflagged_solver, None, "own", lm, mu_, val, tv, v7_tau=v7t))
            res[(vname, aname)] = r
    R.save()
    AB = "(a)+(b)"
    corr = lambda v, a, ts: [float(res[(v, a)][t][1]) for t in ts]  # noqa: E731
    other = lambda v, a: [float(res[(v, a)][t][0] == "H_other") for t in delay]  # noqa: E731
    snu = lambda v, a: [float(res[(v, a)][t][0] == "H_nu") for t in stags]  # noqa: E731
    counts = {}
    for ep in flagged:
        counts[ep["setting"]] = counts.get(ep["setting"], 0) + 1

    L = ["# Inverse failure attribution v8: iterative LLM proposer (7 knobs), scored with penalty + held-out validation", "",
         f"{len(flagged)} logs flagged H_other at x1 by the v5 rule: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".",
         f"Solver setting: {len(solver_kept)} kept episodes in {len({ep['batch'] for ep in solver_kept})} batches"
         f" ({len(solver_kept) - len(unflagged_solver)} flagged; the others keep their v5 prediction, scored without proposals)."
         f" Action delay: {len(delay)} flagged episodes in {len({by_tag[t]['batch'] for t in delay})} batches.",
         f"v5 likelihood (summed, common n_eff, T = {T:.3g}), sensor noise x1. Scoring (a)+(b) as in v7b: penalty lam = {lam:g},"
         f" mu = {mu:g} (fitted on the training logs only), held-out validation over the other episodes of the setting.",
         "H_other thresholds (penalised residual units): " + ", ".join(f"{k} {v:.3g}" for k, v in sorted(tau.items()))
         + f". H_theta-gripper now comes from {len(calib)} kept calibration episodes (gripper force-limit faults x0.6 / x0.35 /"
         f" x0.15, presets + gripper grid {GRIP_GRID}); v7b used the pooled value.", "",
         "Arms (at most 15 replayed candidates per log): LLM single-shot = 3 independent requests x up to 5 candidates;"
         " LLM iterative = 3 rounds x 1 request x up to 5, each round sees the residuals of the earlier rounds on this log;"
         " random search = 15 random configurations (v7's sampler). claude-sonnet-5-5 via the Batches API, v7's neutral prompt.", ""]
    L += ["## 1. Results", "",
          "| scoring | arm | correct / flagged | action delay -> H_other | solver -> H_nu (all kept) | compound correct | proposed | accepted | missing replays |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (v, a), r in res.items():
        st = [r[t][2] for t in tags]
        L.append(f"| {v} | {a} | {int(sum(corr(v, a, tags)))} / {len(tags)} | {int(sum(other(v, a)))} / {len(delay)} |"
                 f" {int(sum(snu(v, a)))} / {len(stags)} | {int(sum(corr(v, a, comp)))} / {len(comp)} | {sum(x['proposed'] for x in st)} |"
                 f" {sum(x['accepted'] for x in st)} | {sum(x['missing'] for x in st)} |")
    L += ["", "Per setting, (a)+(b), correct / flagged:", "", "| setting | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for sname in sorted(counts):
        ts = [t for t in tags if by_tag[t]["setting"] == sname]
        L.append(f"| {sname} | " + " | ".join(f"{int(sum(corr(AB, a, ts)))} / {len(ts)}" for a in arms) + " |")
    L += ["", "Predicted classes of the action-delay logs and the flagged solver logs, (a)+(b):", ""]
    for sname, ts in ((DELAY, delay), (SOLVER, [t for t in tags if by_tag[t]["setting"] == SOLVER])):
        for a in arms:
            c = {}
            for t in ts:
                c[res[(AB, a)][t][0]] = c.get(res[(AB, a)][t][0], 0) + 1
            L.append(f"- {sname}, {a}: " + ", ".join(f"{k} {n}" for k, n in sorted(c.items())))

    # 2. does the iterative proposer turn towards lowering the solver iterations?
    ks = KNOB_SETS["7"]
    floor = floors[(MAIN, LVL)]["mean"]
    sflag = [t for t in tags if by_tag[t]["setting"] == SOLVER]
    nonsolver = [t for t in tags if by_tag[t]["setting"] != SOLVER]
    groups = []
    if os.path.isfile(proposals_path("iter7", 1)):
        it = load_proposals("iter7")
        groups += [(f"LLM iterative, round {r}", {t: [c for c in it.get(t, []) if c["round"] == r] for t in tags})
                   for r in range(1, EXPS["iter7"]["rounds"] + 1) if os.path.isfile(proposals_path("iter7", r))]
    for a in ("LLM single-shot", "random search"):
        if a in arms:
            groups.append((a, arms[a]))
    rounds_low = {}
    L += ["", "## 2. Direction of the proposals on the solver logs", "",
          f"Flagged solver logs: {len(sflag)}; non-solver flagged logs: {len(nonsolver)}. A request 'lowers' if one of its"
          " candidates sets robot solver iterations < 8 or cube solver iterations < 16; 'near truth' = robot 1-4 and cube 2-8"
          " (within 2x of the true x0.25). Validated = beats the best preset on > 50% of the other episodes of the setting.", "",
          "| proposals | requests lowering (solver logs) | near truth (solver logs) | requests lowering (non-solver logs) |"
          " robot iters lower / higher / same | cube iters lower / higher / same | validated (solver logs) | median best residual / floor (solver logs) |",
          "|---|---|---|---|---|---|---|---|"]
    for name, props in groups:
        def per_request(ts, fn):
            vals = []
            for t in ts:
                cs = props.get(t, [])
                for smp in sorted({(c.get("round", 1), c["sample"]) for c in cs}):
                    vals.append(fn([c for c in cs if (c.get("round", 1), c["sample"]) == smp]))
            return vals
        lo = per_request(sflag, lambda cs: v6.solver_direction(cs)[0])
        near = per_request(sflag, lambda cs: v6.solver_direction(cs)[1])
        lo_ns = per_request(nonsolver, lambda cs: v6.solver_direction(cs)[0])
        cands = [c for t in sflag for c in props.get(t, [])]
        rb = [sum(c["robot_solver_iterations"] < 8 for c in cands), sum(c["robot_solver_iterations"] > 8 for c in cands)]
        cb = [sum(c["cube_solver_iterations"] < 16 for c in cands), sum(c["cube_solver_iterations"] > 16 for c in cands)]
        val, n_val = 0, 0
        for t in sflag:
            for c in props.get(t, []):
                ok = S.validated(c, by_tag[t], m.ep_id(by_tag[t]))
                n_val += 1
                val += bool(ok)
        best = []
        for t in sflag:
            rs = [v6.residual_of(by_tag[t], replay_path(by_tag[t]["batch"], ks.key(c))) for c in props.get(t, [])
                  if os.path.isfile(replay_path(by_tag[t]["batch"], ks.key(c)))]
            best.append(min(rs + [min(by_tag[t]["levels"][LVL]["res"][MAIN].values())]) / floor)
        rounds_low[name] = [float(any(lowers(c) for c in props.get(t, []))) for t in sflag]
        pct = lambda v: f"{np.mean(v) * 100:.0f}% ({int(sum(v))}/{len(v)})" if v else "-"  # noqa: E731
        L.append(f"| {name} | {pct(lo)} | {pct(near)} | {pct(lo_ns)} | {rb[0]} / {rb[1]} / {len(cands) - sum(rb)} |"
                 f" {cb[0]} / {cb[1]} / {len(cands) - sum(cb)} | {val} / {n_val} | {np.median(best):.1f} |")
    R.save()

    # paired comparisons
    v6.COMPARISONS.clear()
    C = v6.COMPARISONS
    cl = [by_tag[t]["batch"] for t in tags]
    cld = [by_tag[t]["batch"] for t in delay]
    cls_ = [t.split("_env")[0] for t in stags]
    clsf = [t.split("_env")[0] for t in sflag]
    IT = next((a for a in reversed(list(arms)) if a.startswith("LLM iterative")), None)
    pairs = [(IT, "random search"), (IT, "LLM single-shot"), (IT, "no proposals"), ("LLM single-shot", "random search")]
    for a, b in pairs:
        if a in arms and b in arms:
            C.append((f"(a)+(b): {a} vs {b}", snu(AB, a), snu(AB, b), cls_, f"H_nu on the {len(stags)} solver logs"))
            C.append((f"(a)+(b): {a} vs {b}", corr(AB, a, tags), corr(AB, b, tags), cl, f"correct on the {len(tags)} flagged logs"))
            C.append((f"(a)+(b): {a} vs {b}", other(AB, a), other(AB, b), cld, f"action-delay logs called H_other ({len(delay)})"))
    for r in (2, 3):
        a, b = f"LLM iterative, round {r}", "LLM iterative, round 1"
        if a in rounds_low and b in rounds_low:
            C.append((f"{a} vs round 1", rounds_low[a], rounds_low[b], clsf, "solver logs whose round's candidates lower an iteration count"))
    if C:
        L += [""] + v6.comparisons_section()
        L += ["", f"Clusters: flagged logs {len(set(cl))} batches, action-delay logs {len(set(cld))}, solver logs {len(set(cls_))}.", ""]
    L += ["Raw outputs: every request and reply of every round is in results/attr/v8/<exp>/round<r>_requests.json and"
          " round<r>_raw.jsonl (reply text, model, stop reason, tokens, cost).", ""]
    return L


def main():
    episodes, kept, flagged, floors, neff, T, tau_other = setup()
    ph = args8.phase
    if ph == "data":
        data()
    elif ph == "summaries":
        summaries(flagged, floors)
    elif ph == "estimate":
        estimate(flagged)
    elif ph == "prepare":
        prepare(flagged, floors)
    elif ph == "replay":
        ks = KNOB_SETS[EXPS[args8.exp]["knobs"]]
        props = json.load(open(proposals_path(args8.exp, args8.round)))
        run_replays(jobs_for(props, ks), f"v8_{args8.exp}_r{args8.round}")
    elif ph == "random7":
        random7(flagged)
    elif ph == "validate":
        validate(episodes, flagged)
    elif ph == "random":
        ks = KNOB_SETS["20"]
        os.makedirs(os.path.dirname(RANDOM20), exist_ok=True)
        props = {tag_of(ep): random_candidates(tag_of(ep), ks) for ep in flagged}
        with open(RANDOM20, "w") as f:
            json.dump(props, f, indent=1)
        run_replays(jobs_for(props, ks), "v8_random20")
    elif ph == "smoke":
        smoke(flagged, floors)
    else:
        L = report(episodes, kept, flagged, floors, neff, T)
        with open(MD, "w") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
