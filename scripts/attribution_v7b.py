"""Attribution v7b: v7 re-evaluated with (a) a complexity penalty and (b) held-out validation of proposed
configurations, plus (c) three more solver-fault batches. No API calls; replays only.

(a) Complexity penalty. Every candidate c gets a prior cost
        pen(c) = lam * k(c) * 0.5 * log n_eff  +  mu * s(c) * log N
    k = number of knobs c changes (presets: nominal 0, the others 1), s = 1 if c was proposed (LLM or random search),
    N = number of distinct proposals searched for this log (the look-elsewhere / Occam cost of keeping the best of N),
    n_eff = the episode's effective sample count (v5). The class posterior uses log L(c) - pen(c) in v5's class-mean
    rule; the H_other test uses the penalised residual r'(c) = r(c) + 2 T pen(c) / n_eff against tau_other, where
    tau_other comes from the training logs' presets (penalised the same way) and, for a class the presets do not cover
    (e.g. H_theta-gripper), the pooled 95th percentile over all training logs (v7 used no threshold there).
    lam and mu are fitted on the training logs only: random-search proposals (15 per training batch, same knobs and
    ranges as v7) are replayed on the training logs and (lam, mu) minimises the log loss of the true class.
(b) Held-out validation. A configuration proposed on episode i is accepted for scoring episode j only if it has a
    lower residual than the best preset candidate on more than half of the other episodes of the same fault setting
    (all episodes of the setting except i and j). The grouping by setting stands for "logs from the same deployment
    condition"; the labels are never used.
(c) Seeds 6, 7, 8 of nu_solver_iters_x0.25 (batches s00-s02). These episodes have no LLM proposals (no API in v7b),
    so the 6-batch solver analysis uses each arm's setting-level pool: every configuration proposed on any flagged
    solver episode of the original 3 batches, validated as in (b).

    python scripts/attribution_v7b.py --phase jobs              # write the replay job lists
    python scripts/attribution_v7b.py --phase run --gpus 0,1    # records of the new batches, then all replays
    python scripts/attribution_v7b.py --phase report            # results/attr/attribution_v7b.md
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
from attr_common import CANDIDATES, CLASSES, logsumexp  # noqa: E402
from traj_metrics import add_sensor_noise, joint_sd, residual_per_env  # noqa: E402

parser = argparse.ArgumentParser(description="Attribution v7b.")
parser.add_argument("--phase", required=True, choices=["jobs", "run", "report"])
parser.add_argument("--workers", default="8", help="Workers per GPU, one value or one per --gpus entry.")
parser.add_argument("--gpus", default="")
parser.add_argument("--max_jobs", type=int, default=0, help="--phase run: run at most this many missing replays (0 = all).")
parser.add_argument("--accept_frac", type=float, default=0.5, help="(b): share of held-out episodes that must improve.")
args7b, _ = parser.parse_known_args()
args = ev.args
LVL, MAIN, OUT = v6.LVL, v6.MAIN, v6.OUT
SOLVER = "nu_solver_iters_x0.25"
NEW_SEEDS = [6, 7, 8]
LABELS_EXTRA = os.path.join(args.dir, "labels_v7b.json")
V7B_DIR = os.path.join(args.dir, "replay_v7b")
REPLAY_DIRS = [os.path.join(args.dir, "replay_llm7"), os.path.join(args.dir, "replay_rand7"), V7B_DIR]
JOBS = os.path.join(OUT, "v7b_jobs.json")
TRAIN_RANDOM = os.path.join(OUT, "v7b_train_random.json")
CACHE = os.path.join(OUT, "v7b_residual_cache.json")
MD = os.path.join(OUT, "attribution_v7b.md")
LAM_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
MU_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
ARMS = {"LLM (neutral)": os.path.join(OUT, "v7_llm_proposals.json"), "random search": os.path.join(OUT, "v7_random_proposals.json")}


def tag_of(ep):
    return f"{ep['batch']}_env{ep['env']}"


def new_batches() -> dict:
    return {f"s{i:02d}": {"setting": SOLVER, "seed": s, "true_class": "H_nu"} for i, s in enumerate(NEW_SEEDS)}


def extra_ready() -> bool:
    return all(os.path.isfile(os.path.join(args.dir, "replay", f"{b}__{c}.npz")) for b in new_batches() for c in CANDIDATES)


# candidates and replays


def random_set(tag: str, n: int = 15) -> list[dict]:
    """v7's random search (same knobs, ranges and sampling), seeded by ``tag``."""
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
        out.append({**v, "sample": len(out) // 5})
    return out


def n_knobs(c) -> int:
    return sum(c[n] != llm.KNOBS[n][1] for n in llm.KNOBS)


def replay_path(bid, key) -> str | None:
    for d in REPLAY_DIRS:
        p = os.path.join(d, f"{bid}__{key}.npz")
        if os.path.isfile(p):
            return p
    return None


def load_arm(path) -> dict:
    return {k.split("|")[0]: v for k, v in json.load(open(path)).items() if k.endswith("|both")}


def batches_by_setting(episodes) -> dict:
    out = {}
    for ep in episodes:
        out.setdefault(ep["setting"], set()).add(ep["batch"])
    return {s: sorted(b) for s, b in out.items()}


def make_jobs(episodes, flagged, train):
    """Replays needed by (a), (b), (c): every proposed configuration on every batch of its setting."""
    by_setting = batches_by_setting(episodes)
    for s, b in new_batches().items():
        by_setting.setdefault(SOLVER, [])
        if s not in by_setting[SOLVER]:
            by_setting[SOLVER].append(s)
    need = {}
    for path in ARMS.values():
        props = load_arm(path)
        for ep in flagged:
            for c in props.get(tag_of(ep), []):
                for b in by_setting[ep["setting"]]:
                    need[(b, llm.candidate_key(c))] = c
    train_sets = {b: random_set(f"v7b-train|{b}") for b in sorted({ep["batch"] for ep in train})}
    with open(TRAIN_RANDOM, "w") as f:
        json.dump(train_sets, f, indent=1)
    train_setting = {ep["batch"]: ep["setting"] for ep in train}
    for b, cands in train_sets.items():
        for c in cands:
            for b2 in by_setting[train_setting[b]]:
                need[(b2, llm.candidate_key(c))] = c
    replays = [{"kind": "replay_cfg", "cfg": llm.to_replay_cfg(c), "log_path": os.path.join(args.dir, "logs", f"{b}.npz"),
                "out": os.path.join(V7B_DIR, f"{b}__{k}.npz")} for (b, k), c in sorted(need.items()) if replay_path(b, k) is None]
    records = [{"kind": "record", "setting": SOLVER, "seed": lab["seed"], "out": os.path.join(args.dir, "logs", f"{b}.npz")}
               for b, lab in new_batches().items()]
    presets = [{"kind": "replay", "cand": c, "log_path": os.path.join(args.dir, "logs", f"{b}.npz"),
                "out": os.path.join(args.dir, "replay", f"{b}__{c}.npz")} for b in new_batches() for c in CANDIDATES]
    with open(JOBS, "w") as f:
        json.dump({"records": records, "replays": presets + replays}, f)
    print(f"[v7b] {len(records)} records, {len(presets)} preset replays of the new batches, {len(replays)} candidate replays"
          f" ({len(need)} (batch, configuration) pairs, the rest exist)")


# residuals (cached)


class Residuals:
    def __init__(self):
        q_std, tau_std, _ = v4.NOISE_MODELS["v3"]
        self.q_std, self.tau_std = q_std, tau_std
        refs = [v4.load(f"logs/ref_s{s}.npz") for s in args.seeds]
        pooled = {k: np.concatenate([r[k] for r in refs], axis=1) for k in ("joint_pos", "alive", "applied_torque")}
        sd_tau0, sd_q0 = joint_sd(pooled, "applied_torque")
        self.sd = (np.sqrt(sd_tau0**2 + (LVL * tau_std) ** 2), np.sqrt(sd_q0**2 + (LVL * q_std) ** 2))
        self.cache = json.load(open(CACHE)) if os.path.isfile(CACHE) else {}
        self.noisy = {}
        self.dirty = False

    def vec(self, bid, key) -> np.ndarray | None:
        """Residual of every env of batch ``bid`` under configuration ``key`` (same noise draws as v4.build)."""
        ck = f"{bid}|{key}"
        if ck not in self.cache:
            path = replay_path(bid, key)
            if path is None:
                return None
            if bid not in self.noisy:
                log = v4.load(f"logs/{bid}.npz")
                rng = np.random.default_rng([int(LVL * 10), int(bid[1:]), ord(bid[0])])
                self.noisy[bid] = add_sensor_noise(log, LVL * self.q_std, LVL * self.tau_std, rng, ev.TORQUE_KEYS)
            rep = dict(np.load(path))
            self.cache[ck] = residual_per_env(self.noisy[bid], rep, *self.sd, torque_key="applied_torque")["residual"].tolist()
            self.dirty = True
        return np.array(self.cache[ck])

    def save(self):
        if self.dirty:
            with open(CACHE, "w") as f:
                json.dump(self.cache, f)


# scoring


class Scorer:
    def __init__(self, episodes, train, floors, neff, T, R: Residuals):
        self.floors, self.neff, self.T, self.R = floors, neff, T, R
        self.by_setting = {}
        for ep in episodes:
            self.by_setting.setdefault(ep["setting"], []).append(ep)
        self.train = train

    def ne(self, ep, c="nominal") -> float:
        return self.neff.get((ep["batch"], ep["env"], LVL, c), self.neff[(ep["batch"], ep["env"], LVL, "nominal")])[1]

    def best_preset(self, ep) -> float:
        return min(ep["levels"][LVL]["res"][MAIN].values())

    def validated(self, c, ep, proposer) -> bool | None:
        """(b): does configuration c beat the best preset on > accept_frac of the setting's other episodes?"""
        key = llm.candidate_key(c)
        wins, n = 0, 0
        for v in self.by_setting[ep["setting"]]:
            if (v["batch"], v["env"]) in ((ep["batch"], ep["env"]), proposer):
                continue
            r = self.R.vec(v["batch"], key)
            if r is None:
                return None
            wins += r[v["env"]] < self.best_preset(v)
            n += 1
        return n > 0 and wins / n > args7b.accept_frac

    def candidates(self, ep, cands, proposers, validate: bool):
        """[(key, class, residual, knobs, proposed)] for ep: presets + proposals (accepted ones if validate)."""
        res = ep["levels"][LVL]["res"][MAIN]
        out = [(c, CANDIDATES[c][3], r, 0 if c == "nominal" else 1, 0) for c, r in res.items()]
        seen, stats = set(), {"proposed": 0, "accepted": 0, "missing": 0}
        for c, p in zip(cands, proposers):
            key = llm.candidate_key(c)
            if key in seen:
                continue
            seen.add(key)
            stats["proposed"] += 1
            r = self.R.vec(ep["batch"], key)
            ok = self.validated(c, ep, p) if validate else True
            if r is None or ok is None:
                stats["missing"] += 1
                continue
            if ok:
                stats["accepted"] += 1
                out.append((key, llm.candidate_class(c), float(r[ep["env"]]), n_knobs(c), 1))
        return out, stats

    def pen(self, ep, knobs, proposed, n_search, lam, mu) -> float:
        return lam * knobs * 0.5 * np.log(self.ne(ep)) + mu * proposed * np.log(max(n_search, 1))

    def posterior(self, ep, cl, n_search, lam, mu):
        """Class posterior (v5 class-mean rule with penalised log-likelihoods) and the penalised residuals."""
        T = self.T
        ll, rp, cls_of = {}, {}, {}
        for key, cls, r, k, s in cl:
            ne = self.ne(ep, key if key in CANDIDATES else "nominal")
            p = self.pen(ep, k, s, n_search, lam, mu)
            ll[key] = -ne * r / (2 * T) - p
            rp[key] = r + 2 * T * p / ne
            cls_of[key] = cls
        classes = sorted(set(cls_of.values()) | set(CLASSES))
        f = self.floors[(MAIN, LVL)]
        out = {}
        for c in classes:
            if c == "H_pi":
                out[c] = ll["nominal"] if ep["failed"] and dict((k, r) for k, _, r, _, _ in cl)["nominal"] <= f["thr"] else -np.inf
            else:
                m = np.array([ll[k] for k in ll if cls_of[k] == c])
                out[c] = logsumexp(m) - np.log(len(m)) if len(m) else -np.inf
        z = logsumexp(np.array(list(out.values())))
        return {c: float(np.exp(v - z)) for c, v in out.items()}, rp

    def taus(self, lam):
        """tau_other from the training logs' presets, penalised with lam; pooled value for uncovered classes."""
        def min_rp(ep):
            cl, _ = self.candidates(ep, [], [], False)
            return min(self.posterior(ep, cl, 1, lam, 0.0)[1].values())
        vals = {ep_id(ep): min_rp(ep) for ep in self.train}
        tau = {c: float(np.percentile([vals[ep_id(ep)] for ep in self.train if ep["true"] == c], args.other_quantile)) for c in CLASSES}
        tau["_pooled"] = float(np.percentile(list(vals.values()), args.other_quantile))
        return tau

    def predict(self, ep, cands, proposers, lam, mu, validate, tau, v7_tau=False):
        cl, stats = self.candidates(ep, cands, proposers, validate)
        n_search = max(stats["proposed"], 1)
        p, rp = self.posterior(ep, cl, n_search, lam, mu)
        pred = max(p, key=p.get)
        t = tau.get(pred, np.inf if v7_tau else tau["_pooled"])
        if min(rp.values()) > t:
            pred = "H_other"
        return pred, p, stats


def ep_id(ep):
    return (ep["batch"], ep["env"])


def is_correct(ep, pred) -> bool:
    if ep["true"] == "H_theta-mass+friction":
        return pred in ("H_theta-mass", "H_theta-friction")
    return pred == ep["true"]


# fitting (a) on the training logs


def fit_penalty(S: Scorer, train_sets, validate: bool):
    grid = {}
    for lam in LAM_GRID:
        for mu in MU_GRID:
            losses, correct = [], []
            for ep in S.train:
                cands = train_sets[ep["batch"]]
                prop = [ep_id(ep)] * len(cands)  # proposed for this batch: the episode itself is the proposer
                _, p, _ = S.predict(ep, cands, prop, lam, mu, validate, {"_pooled": np.inf})
                q = p.get(ep["true"], 0.0)
                losses.append(-np.log(max(q, 1e-12)))
                correct.append(max(p, key=p.get) == ep["true"])
            grid[(lam, mu)] = (float(np.mean(losses)), float(np.mean(correct)))
    best = min(grid, key=lambda k: (round(grid[k][0], 4), k[0] + k[1]))  # ties: the weaker penalty
    return best, grid


# report


def evaluate(S, eps, arm_props, mode, lam, mu, validate, tau, pool=None, v7_tau=False):
    """tag -> (pred, correct, stats). mode 'own': each log's own proposals; 'pool': the setting pool ``pool``."""
    out = {}
    for ep in eps:
        if mode == "own":
            cands = arm_props.get(tag_of(ep), []) if arm_props is not None else []
            props = [ep_id(ep)] * len(cands)
        else:
            cands, props = pool if pool is not None else ([], [])
        pred, _, stats = S.predict(ep, cands, props, lam, mu, validate, tau, v7_tau)
        out[tag_of(ep)] = (pred, is_correct(ep, pred), stats)
    return out


def report(episodes, kept, train, flagged, floors, neff, T):
    R = Residuals()
    S = Scorer(episodes, train, floors, neff, T, R)
    train_sets = json.load(open(TRAIN_RANDOM))
    (lam_a, mu_a), grid_a = fit_penalty(S, train_sets, validate=False)
    (lam_ab, mu_ab), grid_ab = fit_penalty(S, train_sets, validate=True)
    tau0, tau_a, tau_ab = S.taus(0.0), S.taus(lam_a), S.taus(lam_ab)
    _, tau_v7 = v6.flagged_logs(kept, train, floors, neff, T)
    variants = {  # name -> (lam, mu, validate, tau, v7 threshold handling)
        "v7 rule": (0.0, 0.0, False, tau_v7, True),
        "(a) penalty": (lam_a, mu_a, False, tau_a, False),
        "(b) held-out": (0.0, 0.0, True, tau0, False),
        "(a)+(b)": (lam_ab, mu_ab, True, tau_ab, False),
    }
    orig = [ep for ep in flagged if not ep["batch"].startswith("s")]
    by_tag = {tag_of(ep): ep for ep in orig}
    tags = sorted(by_tag)
    arms = {name: load_arm(p) for name, p in ARMS.items()}
    arms_none = {"no proposals": None}
    res = {}
    for vname, (lam, mu, val, tau, v7t) in variants.items():
        for aname, props in {**arms_none, **arms}.items():
            res[(vname, aname)] = evaluate(S, orig, props, "own", lam, mu, val, tau, v7_tau=v7t)
    # (c) all kept solver episodes (6 batches), each arm's setting pool from the original flagged solver episodes
    solver_eps = [ep for ep in kept if ep["setting"] == SOLVER]
    pools = {}
    for aname, props in arms.items():
        cands, provs = [], []
        for ep in orig:
            if ep["setting"] == SOLVER:
                for c in props.get(tag_of(ep), []):
                    cands.append(c)
                    provs.append(ep_id(ep))
        pools[aname] = (cands, provs)
    sres = {}
    for vname, (lam, mu, val, tau, v7t) in variants.items():
        sres[(vname, "no proposals")] = evaluate(S, solver_eps, None, "own", lam, mu, val, tau, v7_tau=v7t)
        for aname in arms:
            sres[(vname, aname)] = evaluate(S, solver_eps, None, "pool", lam, mu, val, tau, pool=pools[aname], v7_tau=v7t)
    R.save()

    delay = [t for t in tags if by_tag[t]["setting"] == "other_action_delay"]
    solv = [t for t in tags if by_tag[t]["setting"] == SOLVER]
    L = ["# Inverse failure attribution v7b: complexity penalty and held-out validation of proposals", ""]
    n_new = sum(ep["batch"].startswith("s") for ep in solver_eps)
    L += [f"v7's {len(orig)} flagged logs and proposals (LLM neutral prompt, random search; no new API calls). v5 likelihood"
          f" (summed, common n_eff, T = {T:.3g}), sensor noise x1. Added {len(new_batches())} batches of {SOLVER} (seeds"
          f" {NEW_SEEDS}): {len(solver_eps)} kept solver episodes in {len({ep['batch'] for ep in solver_eps})} batches ({n_new} new).", ""]
    L += ["## Method", "",
          "(a) **Complexity penalty.** pen(c) = lam x k(c) x 0.5 log n_eff + mu x s(c) x log N: k = knobs changed (presets: nominal 0,",
          "others 1), s = 1 for a proposed configuration, N = distinct proposals searched for the log. Penalised log-likelihood in v5's",
          "class-mean rule; H_other test on the penalised residual r + 2T pen / n_eff against tau_other from the training presets",
          "(penalised the same way); classes the presets do not cover (e.g. H_theta-gripper) use the pooled training threshold (v7",
          "had no threshold for them, so any such proposal escaped the H_other test).",
          "(b) **Held-out validation.** A proposed configuration counts only if it beats the best preset on more than"
          f" {args7b.accept_frac:.0%} of the other episodes of the same setting (excluding the scored and the proposing episode).",
          "(c) **More solver batches.** The 3 new batches have no LLM proposals (no API), so the solver analysis below uses each arm's",
          "setting-level pool: all configurations proposed on the original flagged solver episodes, validated as in (b).", "",
          "### Penalty strength (training logs only)", "",
          f"Random-search proposals on the {len(train_sets)} training batches (15 each, v7's knobs and sampling), {len(train)} kept"
          " training logs; (lam, mu) on the grid minimising the log loss of the true class (ties: the weaker penalty).", "",
          f"- (a) alone: lam = {lam_a:g}, mu = {mu_a:g}: log loss {grid_a[(lam_a, mu_a)][0]:.3f}, train accuracy {grid_a[(lam_a, mu_a)][1]:.0%}"
          f" (no penalty: {grid_a[(0.0, 0.0)][0]:.3f}, {grid_a[(0.0, 0.0)][1]:.0%}; presets only: see table).",
          f"- (a) with (b): lam = {lam_ab:g}, mu = {mu_ab:g}: log loss {grid_ab[(lam_ab, mu_ab)][0]:.3f}, train accuracy"
          f" {grid_ab[(lam_ab, mu_ab)][1]:.0%} (no penalty: {grid_ab[(0.0, 0.0)][0]:.3f}, {grid_ab[(0.0, 0.0)][1]:.0%}).", "",
          "Log loss on the training logs, (a) with (b) (rows lam, columns mu):", "",
          "| lam \\ mu | " + " | ".join(f"{m:g}" for m in MU_GRID) + " |", "|---|" + "---|" * len(MU_GRID)]
    for lam in LAM_GRID:
        L.append(f"| {lam:g} | " + " | ".join(f"{grid_ab[(lam, m)][0]:.3f}" for m in MU_GRID) + " |")
    for name, (lm, mu) in (("(a)", (lam_a, mu_a)), ("(a)+(b)", (lam_ab, mu_ab))):
        if lm == LAM_GRID[-1] or mu == MU_GRID[-1]:
            grid = grid_a if name == "(a)" else grid_ab
            prev = (LAM_GRID[-2], mu) if lm == LAM_GRID[-1] else (lm, MU_GRID[-2])
            gap = grid[prev][0] - grid[(lm, mu)][0]
            L += ["", f"Note: the {name} optimum is on the edge of the grid (lam {lm:g}, mu {mu:g})"
                  + (f", but the log loss is flat there (the next grid value inward is worse by only {gap:.4f}): a plateau,"
                     " not a sign that a stronger penalty would fit better." if gap < 1e-3 else
                     ": the training logs favour an even stronger penalty there.")]
    L += ["", "Log loss on the training logs, (a) without (b):", "",
          "| lam \\ mu | " + " | ".join(f"{m:g}" for m in MU_GRID) + " |", "|---|" + "---|" * len(MU_GRID)]
    for lam in LAM_GRID:
        L.append(f"| {lam:g} | " + " | ".join(f"{grid_a[(lam, m)][0]:.3f}" for m in MU_GRID) + " |")
    L += ["", "tau_other (penalised residual units): " + ", ".join(f"{k} {v:.3g}" for k, v in tau_ab.items()) + ".", ""]

    L += [f"## 1. The {len(orig)} flagged logs (each log's own proposals)", "",
          "Action delay -> H_other: action-delay logs called H_other (their correct label). Accepted: proposed configurations that",
          "entered the posterior (after validation, if any), summed over logs.", "",
          "| scoring | arm | correct / 52 | action delay -> H_other / 24 | solver -> H_nu / 18 | compound correct / 3 | proposed | accepted | missing replays |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (vname, aname), r in res.items():
        st = {k: sum(v[2][k] for v in r.values()) for k in ("proposed", "accepted", "missing")}
        L.append(f"| {vname} | {aname} | {sum(v[1] for v in r.values())} | {sum(r[t][0] == 'H_other' for t in delay)} |"
                 f" {sum(r[t][0] == 'H_nu' for t in solv)} | {sum(r[t][1] for t in tags if by_tag[t]['setting'].startswith('compound'))} |"
                 f" {st['proposed']} | {st['accepted']} | {st['missing']} |")
    L += ["", "Predicted classes of the 24 action-delay logs:", ""]
    for (vname, aname), r in res.items():
        cnt = {}
        for t in delay:
            cnt[r[t][0]] = cnt.get(r[t][0], 0) + 1
        L.append(f"- {vname}, {aname}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())))
    L += ["", f"## 2. Solver logs: {len(solver_eps)} kept episodes in {len({ep['batch'] for ep in solver_eps})} batches (setting pools)", "",
          "| scoring | arm | H_nu / " + str(len(solver_eps)) + " | original 3 batches | new 3 batches | accepted configurations (per episode, mean) |",
          "|---|---|---|---|---|---|"]
    stags = [tag_of(ep) for ep in solver_eps]
    for (vname, aname), r in sres.items():
        o = [t for t in stags if not t.startswith("s")]
        n = [t for t in stags if t.startswith("s")]
        L.append(f"| {vname} | {aname} | {sum(r[t][0] == 'H_nu' for t in stags)} | {sum(r[t][0] == 'H_nu' for t in o)} / {len(o)} |"
                 f" {sum(r[t][0] == 'H_nu' for t in n)} / {len(n)} | {np.mean([r[t][2]['accepted'] for t in stags]):.1f} |")
    L += [""]

    # comparisons (paired cluster bootstrap + Holm)
    v6.COMPARISONS.clear()
    C = v6.COMPARISONS
    cl = [by_tag[t]["batch"] for t in tags]
    cld = [by_tag[t]["batch"] for t in delay]
    cls_ = [t.split("_env")[0] for t in stags]
    AB = "(a)+(b)"

    def corr(v, a, ts):
        return [float(res[(v, a)][t][1]) for t in ts]

    def other(v, a):
        return [float(res[(v, a)][t][0] == "H_other") for t in delay]

    def snu(v, a):
        return [float(sres[(v, a)][t][0] == "H_nu") for t in stags]

    for a in ARMS:
        C.append((f"{a}: (a)+(b) vs v7 rule", corr(AB, a, tags), corr("v7 rule", a, tags), cl, "correct on the 52 flagged logs"))
        C.append((f"{a}: (a)+(b) vs v7 rule", other(AB, a), other("v7 rule", a), cld, "action-delay logs called H_other (24)"))
        C.append((f"{a}: (a)+(b) vs v7 rule", snu(AB, a), snu("v7 rule", a), cls_, f"H_nu on the {len(stags)} solver logs"))
    for a, b in (("LLM (neutral)", "random search"), ("LLM (neutral)", "no proposals"), ("random search", "no proposals")):
        C.append((f"(a)+(b): {a} vs {b}", corr(AB, a, tags), corr(AB, b, tags), cl, "correct on the 52 flagged logs"))
        C.append((f"(a)+(b): {a} vs {b}", other(AB, a), other(AB, b), cld, "action-delay logs called H_other (24)"))
        C.append((f"(a)+(b): {a} vs {b}", snu(AB, a), snu(AB, b), cls_, f"H_nu on the {len(stags)} solver logs"))
    L += v6.comparisons_section()
    L += ["", f"Clusters: the 52 flagged logs come from {len(set(cl))} batches, the action-delay logs from {len(set(cld))}, the solver"
          f" logs from {len(set(cls_))}. With 3 clusters a cluster bootstrap can only produce a handful of distinct resamples; the"
          " action-delay comparisons still have that problem (no new action-delay batches were added).", ""]
    return L


def setup(with_extra: bool):
    v4.EXTRA_LABELS[:] = [LABELS_EXTRA] if with_extra else []
    episodes, kept, train, floors, neff, T = v6.setup()
    flagged, _ = v6.flagged_logs(kept, train, floors, neff, T)
    return episodes, kept, train, flagged, floors, neff, T


def main():
    if args7b.phase == "jobs":
        with open(LABELS_EXTRA, "w") as f:
            json.dump(new_batches(), f, indent=1)
        episodes, kept, train, flagged, floors, neff, T = setup(False)
        make_jobs(episodes, flagged, train)
    elif args7b.phase == "run":
        jobs = json.load(open(JOBS))
        v5.args5.workers, v5.args5.gpus = args7b.workers, args7b.gpus
        os.makedirs(V7B_DIR, exist_ok=True)
        v5.run_jobs([j for j in jobs["records"] if not os.path.isfile(j["out"])], "v7b_records")
        todo = [j for j in jobs["replays"] if not os.path.isfile(j["out"])]
        print(f"[v7b] {len(todo)} replays missing", flush=True)
        v5.run_jobs(todo[: args7b.max_jobs] if args7b.max_jobs else todo, "v7b_replays")
        if args7b.max_jobs and len(todo) > args7b.max_jobs:
            sys.exit(3)  # more to do
    else:
        episodes, kept, train, flagged, floors, neff, T = setup(extra_ready())
        L = report(episodes, kept, train, flagged, floors, neff, T)
        with open(MD, "w") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
