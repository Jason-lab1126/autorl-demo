"""Attribution v6: local off-axis refinement of H_theta, and LLM-proposed candidates through Claude Code.

1. Theta refinement. For every kept mass / friction test log and every compound-fault log, two rounds of
   one off-axis replay each (attribute.py replay_cfg jobs): round 1 at the v5 joint posterior median
   (mass, friction); round 2 at the minimiser of a weighted 2-D quadratic (in log mass, log friction, with
   the cross term, now identifiable) fitted to every point evaluated so far, inside a +-log 2 trust region
   around the best point. Final estimate: the same fit on all points (and, for reference, the best
   replayed point).
2. LLM-proposed candidates. Backend selectable (--backend claude_cli | api); this run uses Claude Code's
   non-interactive mode (`claude -p --output-format json --json-schema`) with the logged-in account, in an
   empty directory and without tools. Context ablation: residual summary only / simulator configuration
   only / both; 3 samples per log and context; raw replies in results/attr/v6_llm_raw.jsonl. Proposals
   are replayed and the v5 posterior recomputed per context.

Usage (from ~/autorl-demo after ``source env.sh``):
    python scripts/attribution_v6.py --theta                       # refinement replays
    python scripts/attribution_v6.py --llm trial                   # 2 logs, context 'both'
    python scripts/attribution_v6.py --llm full                    # all flagged logs, 3 contexts
    python scripts/attribution_v6.py --report                      # writes results/attr/attribution_v6.md
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attribution_eval as ev  # noqa: E402
import attribution_v4 as v4  # noqa: E402
import attribution_v5 as v5  # noqa: E402
import llm_attribution as llm  # noqa: E402
from attr_common import CANDIDATES, CLASSES  # noqa: E402
from traj_metrics import add_sensor_noise, joint_sd, residual_per_env  # noqa: E402

parser = argparse.ArgumentParser(description="Attribution v6.")
parser.add_argument("--theta", action="store_true", help="Run the theta refinement replays.")
parser.add_argument("--llm", choices=["trial", "full"], default=None)
parser.add_argument("--backend", choices=list(llm.BACKENDS), default="claude_cli")
parser.add_argument("--prompt", choices=list(llm.PROMPT_STYLES), default="naive",
                    help="Proposer prompt: naive (first prompt) or counterfactual (reproduce the recording, both directions).")
parser.add_argument("--report", action="store_true")
parser.add_argument("--workers", type=int, default=8, help="Parallel simulator processes.")
parser.add_argument("--llm_workers", type=int, default=6, help="Parallel proposer calls.")
args6, _ = parser.parse_known_args()
args = ev.args
LVL = 1.0
MAIN = ev.MAIN
OUT = os.path.dirname(args.md)
THETA_DIR = os.path.join(args.dir, "replay_theta")
LLM6_DIR = os.path.join(args.dir, "replay_llm6")


def llm_files(style: str) -> tuple[str, str]:
    """Raw-reply log and validated proposals of a prompt style (the naive files keep their first names)."""
    suffix = "" if style == "naive" else f"_{style}"
    return os.path.join(OUT, f"v6_llm_raw{suffix}.jsonl"), os.path.join(OUT, f"v6_llm_proposals{suffix}.json")

STATE = os.path.join(OUT, "v6_state.json")
TRUST = np.log(2.0)
COMPARISONS = []  # (label, per-log values of A, per-log values of B, cluster id per log, metric description)


def paired_bootstrap(a, b, clusters, n_boot=10000, seed=0):
    """Mean of (a - b) over logs, its 95% interval and a two-sided p-value from a paired cluster bootstrap
    (log batches resampled with replacement; both methods always see the same logs)."""
    a, b, clusters = np.asarray(a, float), np.asarray(b, float), np.asarray(clusters)
    d = a - b
    ids = np.unique(clusters)
    groups = [np.nonzero(clusters == c)[0] for c in ids]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        stats[i] = d[pick].mean()
    p = min(1.0, 2 * min((np.sum(stats <= 0) + 1) / (n_boot + 1), (np.sum(stats >= 0) + 1) / (n_boot + 1)))
    return d.mean(), np.percentile(stats, 2.5), np.percentile(stats, 97.5), p


def holm(pvals, alpha=0.05):
    """Holm-adjusted p-values and rejections."""
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvals[i]))
        adj[i] = running
    return adj, adj < alpha


def comparisons_section() -> list[str]:
    rows = [(label, *paired_bootstrap(a, b, cl), desc, len(a), len(set(cl))) for label, a, b, cl, desc in COMPARISONS]
    adj, rej = holm(np.array([r[4] for r in rows]))
    L = ["## Paired comparisons (paired cluster bootstrap over the same logs, Holm-corrected, alpha 0.05)", "",
         "Difference = A - B averaged over the logs both methods are evaluated on; 10,000 resamples of log batches.",
         f"Holm correction over all {len(rows)} comparisons in this report.", "",
         "| comparison (A - B) | metric | logs (batches) | difference | 95% interval | p | Holm p | significant |",
         "|---|---|---|---|---|---|---|---|"]
    for (label, diff, lo, hi, p, desc, n, nb), pa, r in zip(rows, adj, rej):
        L.append(f"| {label} | {desc} | {n} ({nb}) | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {pa:.4f} | {'yes' if r else 'no'} |")
    return L + [""]
LOG_LO, LOG_HI = np.log(0.05), np.log(20.0)
AXIS_POINTS = [((np.log(m), 0.0), c) for m, c in ev.MASS_AXIS] + [((0.0, np.log(f)), c) for f, c in ev.FRIC_AXIS if c != "nominal"]


def setup():
    """Episodes, floors, the final v5 likelihood (common n_eff, in-hypothesis temperature) at x1."""
    episodes, floors = v4.build("v3")
    kept = [ep for ep in episodes if ep["kept"]]
    train = [ep for ep in kept if ep["suite"] == "train"]
    neff = v5.common_neff(v5.neff_table(kept))
    T = v5.fit_temperature([ep for ep in train if v5.in_hypothesis(ep, LVL, floors)], LVL, "sum", neff, floors)
    return episodes, kept, train, floors, neff, T


def residual_of(ep, path) -> float:
    """Residual of one extra replay for one episode (v3 noise model at x1, same draws as v4.build)."""
    q_std, tau_std, _ = v4.NOISE_MODELS["v3"]
    refs = [v4.load(f"logs/ref_s{s}.npz") for s in args.seeds]
    pooled = {k: np.concatenate([r[k] for r in refs], axis=1) for k in ("joint_pos", "alive", "applied_torque")}
    sd_tau0, sd_q0 = joint_sd(pooled, "applied_torque")
    sd_tau, sd_q = np.sqrt(sd_tau0**2 + (LVL * tau_std) ** 2), np.sqrt(sd_q0**2 + (LVL * q_std) ** 2)
    log = v4.load(f"logs/{ep['batch']}.npz")
    noisy = add_sensor_noise(log, LVL * q_std, LVL * tau_std, np.random.default_rng([int(LVL * 10), int(ep["batch"][1:]), ord(ep["batch"][0])]), ev.TORQUE_KEYS)
    rep = dict(np.load(path))
    return float(residual_per_env(noisy, rep, sd_tau, sd_q, torque_key="applied_torque")["residual"][ep["env"]])


# theta refinement


def theta_episodes(kept):
    return [ep for ep in kept if (ep["suite"] == "test" and ep["true"] in ("H_theta-mass", "H_theta-friction"))
            or ep["setting"].startswith("compound")]


def quad_fit(points, floor):
    """Weighted quadratic in (log m, log f) with cross term; returns (minimiser, ok)."""
    X = np.array([p for p, _ in points])
    r = np.array([v for _, v in points])
    A = np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 0] * X[:, 1]])
    w = 1.0 / (r + 2 * floor)
    coef, *_ = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)
    _, b, c, d, e, g = coef
    H = np.array([[2 * d, g], [g, 2 * e]])
    best = X[np.argmin(r)]
    if np.all(np.linalg.eigvalsh(H) > 1e-9):
        x = np.linalg.solve(H, -np.array([b, c]))
    else:  # not convex here: step along the negative gradient at the best point
        grad = np.array([b + 2 * d * best[0] + g * best[1], c + 2 * e * best[1] + g * best[0]])
        x = best - TRUST * grad / max(np.linalg.norm(grad), 1e-9)
    x = np.clip(x, best - TRUST, best + TRUST)
    return np.clip(x, LOG_LO, LOG_HI)


def theta_points(ep, rounds):
    pts = [(p, ep["levels"][LVL]["res"][MAIN][c]) for p, c in AXIS_POINTS]
    for k in range(1, rounds + 1):
        path = os.path.join(THETA_DIR, f"{ep['batch']}_env{ep['env']}_r{k}.npz")
        if os.path.isfile(path):
            with open(path + ".json") as f:
                xy = json.load(f)["log_mass_fric"]
            pts.append((tuple(xy), residual_of(ep, path)))
    return pts


def run_theta(kept, floors, neff, T):
    eps = theta_episodes(kept)
    floor = floors[(MAIN, LVL)]["mean"]
    for k in (1, 2):
        jobs = []
        for ep in eps:
            out = os.path.join(THETA_DIR, f"{ep['batch']}_env{ep['env']}_r{k}.npz")
            if os.path.isfile(out):
                continue
            if k == 1:
                tp = v5.theta_posterior(ep, LVL, T, neff)
                xy = (np.log(tp["mass"]), np.log(tp["fric"]))
            else:
                xy = tuple(quad_fit(theta_points(ep, 1), floor))
            os.makedirs(THETA_DIR, exist_ok=True)
            with open(out + ".json", "w") as f:
                json.dump({"log_mass_fric": [float(xy[0]), float(xy[1])]}, f)
            jobs.append({"kind": "replay_cfg", "cfg": {"cube_mass_scale": float(np.exp(xy[0])), "friction_scale": float(np.exp(xy[1]))},
                         "log_path": os.path.join(args.dir, "logs", f"{ep['batch']}.npz"), "out": out})
        v5.args5.workers = args6.workers
        v5.run_jobs(jobs, f"theta_r{k}")


def theta_report(kept, floors, neff, T) -> list[str]:
    eps = theta_episodes(kept)
    floor = floors[(MAIN, LVL)]["mean"]
    rows = {}
    for ep in eps:
        pts = theta_points(ep, 2)
        xf = quad_fit(pts, floor)
        best = min(pts, key=lambda p: p[1])
        tp = v5.theta_posterior(ep, LVL, T, neff)
        rows.setdefault(ep["setting"], []).append({
            "fit": np.exp(xf), "best": np.exp(best[0]), "v5": (tp["mass"], tp["fric"]), "v4": (
                v4.axis_fit(ep["levels"][LVL]["res"][MAIN], ev.MASS_AXIS), v4.axis_fit(ep["levels"][LVL]["res"][MAIN], ev.FRIC_AXIS)),
            "n_pts": len(pts), "best_over_floor": best[1] / floor, "batch": ep["batch"]})
    L = ["## 1. Local off-axis refinement of H_theta (noise x1)", "",
         "Two rounds of one off-axis replay per log (round 1 at the v5 joint posterior median, round 2 at the minimiser",
         "of a weighted 2-D quadratic with cross term over all evaluated points, +-log 2 trust region). Errors are the",
         "median absolute relative error of the true parameter(s) over the setting's logs.", "",
         "| true setting | n | v4 per-axis fit | v5 posterior median | v6 quadratic fit | v6 best replayed point | v6 estimate (median) | best residual / floor |",
         "|---|---|---|---|---|---|---|---|"]
    truth = {**{s: ("mass", v) for s, v in v4.MASS_TRUE.items()}, **{s: ("fric", v) for s, v in v4.FRIC_TRUE.items()}}
    for setting in sorted(rows):
        rs = rows[setting]
        if setting.startswith("compound"):
            continue
        param, true = truth[setting]
        i = 0 if param == "mass" else 1

        def err(key):
            return np.median([abs(r[key][i] / true - 1) for r in rs]) * 100

        L.append(f"| {setting} | {len(rs)} | {err('v4'):.0f}% | {err('v5'):.0f}% | {err('fit'):.0f}% | {err('best'):.0f}% |"
                 f" {np.median([r['fit'][i] for r in rs]):.2f} | {np.median([r['best_over_floor'] for r in rs]):.1f} |")
    pooled = [(r, truth[st]) for st, rs in rows.items() if not st.startswith("compound") for r in rs]
    if pooled:
        def logerr(key):
            return [abs(np.log(r[key][0 if pr == "mass" else 1] / tv)) for r, (pr, tv) in pooled]
        cl = [r["batch"] for r, _ in pooled]
        COMPARISONS.extend([
            ("theta: v6 quadratic fit vs v4 per-axis fit", logerr("fit"), logerr("v4"), cl, "abs log error of the true parameter (lower is better)"),
            ("theta: v6 quadratic fit vs v5 posterior median", logerr("fit"), logerr("v5"), cl, "abs log error of the true parameter"),
            ("theta: v6 best replayed point vs v4 per-axis fit", logerr("best"), logerr("v4"), cl, "abs log error of the true parameter"),
        ])
    comp = rows.get("compound_mass2.5_fric0.4", [])
    if comp:
        def cerr(key):
            return [(abs(np.log(r[key][0] / 2.5)) + abs(np.log(r[key][1] / 0.4))) / 2 for r in comp]
        cl = [r["batch"] for r in comp]
        COMPARISONS.extend([
            ("compound: v6 quadratic fit vs v4 per-axis fit", cerr("fit"), cerr("v4"), cl, "mean abs log error of mass and friction"),
            ("compound: v6 quadratic fit vs v5 posterior median", cerr("fit"), cerr("v5"), cl, "mean abs log error of mass and friction"),
        ])
        def both(key):
            m = np.median([r[key][0] for r in comp])
            f = np.median([r[key][1] for r in comp])
            em = np.median([abs(r[key][0] / 2.5 - 1) for r in comp]) * 100
            ef = np.median([abs(r[key][1] / 0.4 - 1) for r in comp]) * 100
            return f"mass x{m:.2f} ({em:.0f}%), friction x{f:.2f} ({ef:.0f}%)"
        L += ["", f"Compound fault (true mass x2.5, friction x0.4; {len(comp)} logs), median estimate (median abs rel. error):", "",
              f"- v4 per-axis fit: {both('v4')}", f"- v5 posterior median: {both('v5')}",
              f"- v6 quadratic fit: {both('fit')}", f"- v6 best replayed point: {both('best')}"]
    return L + [""]


# LLM proposals


def flagged_logs(kept, train, floors, neff, T):
    tau_other = {cls: float(np.percentile([min(ep["levels"][LVL]["res"][MAIN].values()) for ep in train if ep["true"] == cls], args.other_quantile))
                 for cls in CLASSES}
    out = []
    for ep in kept:
        if ep["suite"] not in ("gen", "other", "test"):
            continue
        p = v5.posterior(ep, LVL, "sum", T, neff, floors)
        pred = max(p, key=p.get)
        if min(ep["levels"][LVL]["res"][MAIN].values()) > tau_other.get(pred, np.inf):
            out.append(ep)
    return out, tau_other


def run_llm(mode, kept, train, floors, neff, T):
    flagged, _ = flagged_logs(kept, train, floors, neff, T)
    joint_names = [str(n) for n in v4.load(f"logs/{flagged[0]['batch']}.npz")["joint_names"]]
    raw_path, prop_path = llm_files(args6.prompt)
    if mode == "trial":
        picks = [next(ep for ep in flagged if ep["setting"] == "nu_solver_iters_x0.25"),
                 next(ep for ep in flagged if ep["setting"] == "other_action_delay")]
        contexts = ["both"]
    else:  # the context ablation is run on the counterfactual prompt only
        picks = flagged
        contexts = list(llm.CONTEXTS) if args6.prompt == "counterfactual" else ["both"]
    proposals = json.load(open(prop_path)) if os.path.isfile(prop_path) else {}

    def work(item):
        ep, ctx = item
        key = f"{ep['batch']}_env{ep['env']}|{ctx}"
        if key in proposals:
            return key, proposals[key]
        summary = v5.proposer_summary(ep, LVL, floors, joint_names)
        return key, llm.propose(summary, 3, raw_path, key, backend=args6.backend, context=ctx, prompt_style=args6.prompt)

    items = [(ep, ctx) for ep in picks for ctx in contexts]
    with ThreadPoolExecutor(args6.llm_workers) as pool:
        for key, cands in pool.map(work, items):
            proposals[key] = cands
            with open(prop_path, "w") as f:
                json.dump(proposals, f, indent=1)
            print(f"[v6] {key}: {len(cands)} valid candidates", flush=True)
    jobs = {}
    for key, cands in proposals.items():
        bid = key.split("_env")[0]
        for c in cands:
            ck = llm.candidate_key(c)
            jobs[(bid, ck)] = {"kind": "replay_cfg", "cfg": llm.to_replay_cfg(c),
                               "log_path": os.path.join(args.dir, "logs", f"{bid}.npz"), "out": os.path.join(LLM6_DIR, f"{bid}__{ck}.npz")}
    v5.args5.workers = args6.workers
    v5.run_jobs(list(jobs.values()), f"llm6_{args6.prompt}_{mode}")


def solver_direction(cands) -> tuple[bool, bool]:
    """(some candidate lowers a solver iteration count, some candidate is within 2x of the truth: robot 2, cube 4)."""
    lower = any(c["robot_solver_iterations"] < 8 or c["cube_solver_iterations"] < 16 for c in cands)
    magnitude = any(1 <= c["robot_solver_iterations"] <= 4 and 2 <= c["cube_solver_iterations"] <= 8 for c in cands)
    return lower, magnitude


def rescore_log(ep, cands, floors, neff, T, tau_other):
    extra, extra_class = {}, {}
    for c in cands:
        ck = llm.candidate_key(c)
        path = os.path.join(LLM6_DIR, f"{ep['batch']}__{ck}.npz")
        if os.path.isfile(path) and ck not in extra:
            extra[ck] = residual_of(ep, path)
            extra_class[ck] = llm.candidate_class(c)
    p = v5.posterior(ep, LVL, "sum", T, neff, floors, extra=extra, extra_class=extra_class)
    pred = max(p, key=p.get)
    allres = {**ep["levels"][LVL]["res"][MAIN], **extra}
    if min(allres.values()) > tau_other.get(pred, np.inf):
        pred = "H_other"
    best = min(allres, key=allres.get)
    return pred, best not in CANDIDATES, allres[best], len(extra) < len({llm.candidate_key(c) for c in cands})


def llm_report(kept, train, floors, neff, T) -> list[str]:
    L = ["## 2. LLM-proposed candidates", ""]
    flagged, tau_other = flagged_logs(kept, train, floors, neff, T)
    by_tag = {f"{ep['batch']}_env{ep['env']}": ep for ep in flagged}
    solver_all = [ep for ep in kept if ep["setting"] == "nu_solver_iters_x0.25"]
    base = {f"{ep['batch']}_env{ep['env']}": max((p := v5.posterior(ep, LVL, "sum", T, neff, floors)), key=p.get) for ep in solver_all}
    floor = floors[(MAIN, LVL)]["mean"]
    n_solver_flagged = sum(1 for ep in solver_all if f"{ep['batch']}_env{ep['env']}" in by_tag)
    unflagged = [base[t] for t in base if t not in by_tag]
    unflagged_labels = ", ".join("%s %d" % (c, unflagged.count(c)) for c in sorted(set(unflagged)))
    L += [f"Logs flagged for proposals (called H_other at x1 by the v5 likelihood + class-conditional threshold): {len(flagged)}.",
          f"nu_solver_iters_x0.25 has {len(solver_all)} kept logs; {n_solver_flagged} are flagged, the other {len(unflagged)} keep their"
          f" label without proposals ({unflagged_labels or '-'}). Oracle upper bound (v5, true configuration inserted by hand): 24/24.", ""]
    for style in llm.PROMPT_STYLES:
        raw_path, prop_path = llm_files(style)
        if not os.path.isfile(prop_path):
            continue
        proposals = json.load(open(prop_path))
        raw_all = [json.loads(line) for line in open(raw_path)] if os.path.isfile(raw_path) else []
        records = [r for r in raw_all if r.get("prompt_style", "naive") == style and r["tag"] in proposals]
        attempts = len(records)
        latest = {}  # a (log, context, sample) re-run after a failure replaces the failed attempt
        for r in records:
            latest[(r["tag"], r["sample"])] = r
        records = list(latest.values())
        limit_hits = sum(1 for r in records if r.get("is_error") and "usage" in str(r.get("raw", "")).lower())
        backends = sorted({r["backend"] for r in records})
        served = sorted({m for r in records for m in (r.get("served_by") or [])})
        L += [f"### Prompt: {style}", "",
              f"Backend: **{', '.join(backends)}** (Claude Code non-interactive mode with the logged-in account; the Messages API",
              f"backend is kept, `--backend api`). Requested model claude-sonnet-5-5; reported by the backend: {', '.join(served) or 'n/a'}.",
              f"Calls: {len(records)} (latest attempt per log, context and sample; {attempts} attempts in total; attempts that"
              f" failed on the account's usage limit were re-run, and a re-run replaces the failed attempt), with at least one valid candidate:"
              f" {sum(1 for r in records if r.get('valid_candidates', 0) > 0)}; still failing on the usage limit: {limit_hits}."
              f" Raw replies: `{os.path.relpath(raw_path)}`; validated proposals: `{os.path.relpath(prop_path)}`.", ""]
        contexts = sorted({k.split("|")[1] for k in proposals}, key=lambda c: llm.CONTEXTS.index(c))
        L += ["| context | setting | logs | H_nu | H_other | H_theta mass / friction / gripper | H_pi | best is a proposal | median best residual / floor |",
              "|---|---|---|---|---|---|---|---|---|"]
        solver_rows = {}
        for ctx in contexts:
            rows = {}
            for key, cands in proposals.items():
                tag, c_ = key.split("|")
                if c_ != ctx or tag not in by_tag:
                    continue
                ep = by_tag[tag]
                pred, is_prop, best_r, missing = rescore_log(ep, cands, floors, neff, T, tau_other)
                if missing:
                    MISSING.setdefault((style, ctx), []).append(tag)
                rows.setdefault(ep["setting"], []).append((pred, is_prop, best_r / floor))
                PER_LOG.setdefault((style, ctx), {})[tag] = {"pred": pred, "log_best_over_floor": float(np.log(best_r / floor)),
                                                             "batch": ep["batch"], "setting": ep["setting"]}
                if ep["setting"] == "nu_solver_iters_x0.25":
                    solver_rows.setdefault(ctx, {})[tag] = (pred, cands)
            for setting, rs in sorted(rows.items()):
                preds = [r[0] for r in rs]
                L.append(f"| {ctx} | {setting} | {len(rs)} | {preds.count('H_nu')} | {preds.count('H_other')} |"
                         f" {preds.count('H_theta-mass')} / {preds.count('H_theta-friction')} / {preds.count('H_theta-gripper')} |"
                         f" {preds.count('H_pi')} | {sum(r[1] for r in rs)} | {np.median([r[2] for r in rs]):.1f} |")
        for ctx in contexts:
            if MISSING.get((style, ctx)):
                L += ["", f"Context `{ctx}`: {len(MISSING[(style, ctx)])} log(s) ({', '.join(MISSING[(style, ctx)])}) are scored without some of their"
                      " proposals: those replays failed with CUDA out-of-memory on 2026-12-03, when another user's jobs filled GPU 0."]
        L += ["", f"Cost reported by the CLI for this prompt (all {attempts} attempts, billed to the Claude Code account, not the API):"
              f" ${sum((r.get('total_cost_usd') or 0) for r in raw_all if r.get('prompt_style', 'naive') == style):.2f}.", ""]
        L += ["", "nu_solver_iters_x0.25 (truth: robot 8 -> 2, cube 16 -> 4 solver iterations):", "",
              "| context | flagged logs whose proposals lower a solver iteration count | ... and are within 2x of the truth | samples (of 3 per log) lowering one | correct of 24 (H_nu) | gap to oracle 24/24 |",
              "|---|---|---|---|---|---|"]
        for ctx, d in solver_rows.items():
            for tag, (_, cands) in d.items():
                PER_LOG[(style, ctx)][tag]["lowers"] = solver_direction(cands)[0]
            dirs = [solver_direction(c) for _, c in d.values()]
            samples = [solver_direction([c for c in cands if c["sample"] == s])[0] for _, cands in d.values() for s in range(3)]
            correct = sum(1 for p, _ in d.values() if p == "H_nu") + sum(1 for t, p in base.items() if t not in d and p == "H_nu")
            L.append(f"| {ctx} | {sum(x[0] for x in dirs)} / {len(d)} | {sum(x[1] for x in dirs)} / {len(d)} |"
                     f" {sum(samples)} / {len(samples)} | {correct} / {len(solver_all)} | {len(solver_all) - correct} |")
        L += [""]
    L += leakage_section(by_tag)
    llm_comparisons(solver_all, base)
    return L


def leakage_section(by_tag) -> list[str]:
    """Does a prompt push one answer regardless of the evidence? Share of samples proposing lower solver iterations
    on the solver logs and on every other flagged log, and how many non-solver logs end up called H_nu."""
    L = ["### Prompt-leakage check", "",
         "**The counterfactual prompt leaks the answer.** Its text gives \"fewer effective solver iterations, larger time",
         "steps\" as an example of the real system being coarser than the simulator. Under that prompt nearly every sample",
         "proposes lower solver iterations, on the solver logs and on every other flagged log alike, and with only the",
         "simulator configuration (no residuals) it does just as well. The solver-direction result is therefore driven by",
         "the prompt, not by the evidence, and is not a measure of the proposer's reasoning. A clean rerun needs a",
         "counterfactual prompt without directional examples. What the replay step still shows: proposals that do not",
         "reproduce a log do not win the posterior, so the non-solver logs are mostly not turned into H_nu (last column).", "",
         "| prompt / context | solver logs: samples lowering a solver count | other flagged logs: samples lowering one | ... within 2x of robot 2 / cube 4 | other flagged logs called H_nu |",
         "|---|---|---|---|---|"]
    for (style, ctx), d in sorted(PER_LOG.items()):
        _, prop_path = llm_files(style)
        proposals = json.load(open(prop_path))
        counts = {"solver": [0, 0], "other": [0, 0, 0]}
        for key, cands in proposals.items():
            tag, c_ = key.split("|")
            if c_ != ctx or tag not in by_tag:
                continue
            grp = "solver" if by_tag[tag]["setting"] == "nu_solver_iters_x0.25" else "other"
            for smp in range(3):
                cs = [c for c in cands if c["sample"] == smp]
                lower, near = solver_direction(cs)
                counts[grp][0] += lower
                counts[grp][1] += 1
                if grp == "other":
                    counts[grp][2] += near
        others = [v for t, v in d.items() if v["setting"] != "nu_solver_iters_x0.25"]
        L.append(f"| {style} / {ctx} | {counts['solver'][0]} / {counts['solver'][1]} | {counts['other'][0]} / {counts['other'][1]} |"
                 f" {counts['other'][2]} / {counts['other'][1]} | {sum(v['pred'] == 'H_nu' for v in others)} / {len(others)} |")
    return L + [""]


PER_LOG = {}  # (prompt style, context) -> tag -> per-log outcome
MISSING = {}  # (prompt style, context) -> tags scored without some of their proposals' replays


def sim2real_agent_section() -> list[str]:
    """Comparison with Agentic Diagnosis of Robotic Sim-to-Real Gap, from its project page only."""
    return [
        "## 3. Related baseline: Agentic Diagnosis of Robotic Sim-to-Real Gap (Zhu, Malik, Lin; 2026)", "",
        "Source: the project page https://agentic-sim2real.github.io/ only. The linked code repository",
        "(https://github.com/HeliumFlash7/Sim2Real_Agent) returned HTTP 404 on 2026-12-03 (not public; the account lists",
        "4 other public repositories), so nothing below about its implementation is verified against code.", "",
        "| | this work | Agentic Sim2Real (as described on the page) |",
        "|---|---|---|",
        "| \"real\" system | Isaac Lab / PhysX with a hidden fault | Isaac Lab / PhysX with a hidden change |",
        "| agent's simulator | the same PhysX setup, candidate configurations | MuJoCo (a different engine) |",
        "| what is diagnosed | one cause class per log (mass, friction, numerics, policy, other) with a posterior | parameter(s) with direction, magnitude, confidence, or 'unexplained', then a fix |",
        "| evidence | open-loop replay residuals of q and tau per log, 8 grid candidates (+ LLM proposals) | paired real/sim episodes from the same start, open-loop replays, probes; episodes in batches of 3-10, budget 20-30 per task |",
        "| actions | replay candidate configurations; LLM proposes executable configs | evaluate in sim, change sim parameters, retrain the policy, deploy in the 'real' world, run probes |",
        "| outcome metric | attribution accuracy, calibration, parameter error | task success on 25 held-out starts after the fix (mean 19.0% -> 91.5% over 8 tasks) |",
        "| model, cost | claude-sonnet-5-5 proposer (this report) | not stated on the page |",
        "",
        "Overlap with our fault set: friction (Strike, x0.25), cube mass (Insert x8.3, Reorient x2.5), actuator gain",
        "(Push, HandOver), damping (Push, Valve), camera pose (PickPlace), engine-only difference (Spin). Their engine gap",
        "is MuJoCo vs PhysX, whereas our H_nu changes PhysX settings inside one engine. Plugging their agent into our Lift",
        "fault set needs the code; without it, an estimate of the porting effort and API cost would be a guess.", ""]


def llm_comparisons(solver_all, base):
    groups = [("counterfactual", "both", "naive", "both"), ("counterfactual", "both", "counterfactual", "residual"),
              ("counterfactual", "both", "counterfactual", "config"), ("counterfactual", "residual", "counterfactual", "config")]
    tags24 = [f"{ep['batch']}_env{ep['env']}" for ep in solver_all]

    def correct24(key):
        d = PER_LOG.get(key, {})
        return [float((d[t]["pred"] if t in d else base[t]) == "H_nu") for t in tags24]

    cl24 = [t.split("_env")[0] for t in tags24]
    for sa, ca, sb, cb in groups:
        A, B = (sa, ca), (sb, cb)
        if A not in PER_LOG or B not in PER_LOG:
            continue
        name = f"{sa}/{ca} vs {sb}/{cb}"
        COMPARISONS.append((f"solver logs correct: {name}", correct24(A), correct24(B), cl24, "H_nu on the 24 nu_solver logs"))
        common = sorted(set(PER_LOG[A]) & set(PER_LOG[B]))
        COMPARISONS.append((f"flagged logs: {name}", [PER_LOG[A][t]["log_best_over_floor"] for t in common],
                            [PER_LOG[B][t]["log_best_over_floor"] for t in common], [PER_LOG[A][t]["batch"] for t in common],
                            "log(best residual / floor) after proposals (lower is better)"))
        low = [t for t in common if "lowers" in PER_LOG[A][t] and "lowers" in PER_LOG[B][t]]
        if low:
            COMPARISONS.append((f"solver direction: {name}", [float(PER_LOG[A][t]["lowers"]) for t in low],
                                [float(PER_LOG[B][t]["lowers"]) for t in low], [PER_LOG[A][t]["batch"] for t in low],
                                "proposals lower a solver iteration count (flagged solver logs)"))
    if ("counterfactual", "both") in PER_LOG:
        COMPARISONS.append(("solver logs correct: oracle vs counterfactual/both", [1.0] * len(tags24),
                            correct24(("counterfactual", "both")), cl24, "H_nu on the 24 nu_solver logs"))


def main():
    episodes, kept, train, floors, neff, T = setup()
    if args6.theta:
        run_theta(kept, floors, neff, T)
    if args6.llm:
        run_llm(args6.llm, kept, train, floors, neff, T)
    if args6.report:
        L = ["# Inverse failure attribution v6: off-axis theta refinement, LLM proposals via Claude Code", ""]
        L += ["**LLM results in this report are a pilot run on the Claude Code CLI backend** (`claude -p`, logged-in account,",
              "claude-sonnet-5-5), not the Messages API: the API organisation was unavailable. Some calls hit the account's",
              "5-hour usage limit and were re-run; counts below use the latest attempt per log, context and sample.", ""]
        L += ["Re-analysis of the v3/v4 logs plus new open-loop replays (no new closed-loop logs). v5 likelihood (summed,",
              f"common n_eff, temperature T = {T:.3g} fitted on in-hypothesis training logs), sensor noise x1 (q 1e-3 rad, tau 0.5).", ""]
        L += theta_report(kept, floors, neff, T)
        L += llm_report(kept, train, floors, neff, T)
        L += comparisons_section()
        L += sim2real_agent_section()
        L += ["## 4. Factory peg insertion", "",
              "Unchanged since v5: NVIDIA's pretrained PegInsert checkpoint (Isaac Sim 5.0 asset root) runs on the local Isaac Lab",
              "2.0.2 at 98.8% nominal success, so no checkpoint migration or training was needed. The attribution pipeline has not",
              "been ported to Factory yet.", ""]
        with open(os.path.join(OUT, "attribution_v6.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
