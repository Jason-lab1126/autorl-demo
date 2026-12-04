# Inverse failure attribution v6: off-axis theta refinement, LLM proposals via Claude Code

**LLM results in this report are a pilot run on the Claude Code CLI backend** (`claude -p`, logged-in account,
claude-sonnet-5-5), not the Messages API: the API organisation was unavailable. Some calls hit the account's
5-hour usage limit and were re-run; counts below use the latest attempt per log, context and sample.

Re-analysis of the v3/v4 logs plus new open-loop replays (no new closed-loop logs). v5 likelihood (summed,
common n_eff, temperature T = 0.819 fitted on in-hypothesis training logs), sensor noise x1 (q 1e-3 rad, tau 0.5).

## 1. Local off-axis refinement of H_theta (noise x1)

Two rounds of one off-axis replay per log (round 1 at the v5 joint posterior median, round 2 at the minimiser
of a weighted 2-D quadratic with cross term over all evaluated points, +-log 2 trust region). Errors are the
median absolute relative error of the true parameter(s) over the setting's logs.

| true setting | n | v4 per-axis fit | v5 posterior median | v6 quadratic fit | v6 best replayed point | v6 estimate (median) | best residual / floor |
|---|---|---|---|---|---|---|---|
| fric_x0.25 | 11 | 55% | 33% | 34% | 20% | 0.33 | 1.1 |
| fric_x0.4 | 9 | 3% | 23% | 25% | 25% | 0.43 | 1.2 |
| fric_x0.7 | 3 | 41% | 37% | 30% | 29% | 0.49 | 1.1 |
| mass_x1.5 | 10 | 24% | 35% | 20% | 33% | 1.57 | 1.4 |
| mass_x2.5 | 17 | 10% | 20% | 21% | 20% | 2.09 | 1.3 |
| mass_x4 | 24 | 12% | 36% | 26% | 25% | 4.29 | 1.6 |

Compound fault (true mass x2.5, friction x0.4; 19 logs), median estimate (median abs rel. error):

- v4 per-axis fit: mass x2.54 (23%), friction x0.38 (50%)
- v5 posterior median: mass x1.53 (43%), friction x0.51 (49%)
- v6 quadratic fit: mass x2.24 (23%), friction x0.45 (32%)
- v6 best replayed point: mass x2.00 (22%), friction x0.50 (75%)

## 2. LLM-proposed candidates

Logs flagged for proposals (called H_other at x1 by the v5 likelihood + class-conditional threshold): 52.
nu_solver_iters_x0.25 has 24 kept logs; 18 are flagged, the other 6 keep their label without proposals (H_theta-friction 6). Oracle upper bound (v5, true configuration inserted by hand): 24/24.

### Prompt: naive

Backend: **claude_cli** (Claude Code non-interactive mode with the logged-in account; the Messages API
backend is kept, `--backend api`). Requested model claude-sonnet-5-5; reported by the backend: claude-sonnet-5-5.
Calls: 156 (latest attempt per log, context and sample; 159 attempts in total; attempts that failed on the account's usage limit were re-run, and a re-run replaces the failed attempt), with at least one valid candidate: 156; still failing on the usage limit: 0. Raw replies: `results/attr/v6_llm_raw.jsonl`; validated proposals: `results/attr/v6_llm_proposals.json`.

| context | setting | logs | H_nu | H_other | H_theta mass / friction / gripper | H_pi | best is a proposal | median best residual / floor |
|---|---|---|---|---|---|---|---|---|
| both | compound_mass2.5_fric0.4 | 3 | 0 | 2 | 0 / 1 / 0 | 0 | 1 | 30.0 |
| both | nu_solver_iters_x0.25 | 18 | 2 | 9 | 0 / 2 / 5 | 0 | 10 | 185.5 |
| both | op_fric_x0.25 | 2 | 2 | 0 | 0 / 0 / 0 | 0 | 2 | 137.0 |
| both | op_fric_x0.4 | 1 | 0 | 0 | 0 / 1 / 0 | 0 | 1 | 26.9 |
| both | op_fric_x0.7 | 2 | 0 | 2 | 0 / 0 / 0 | 0 | 1 | 1.2 |
| both | op_mass_x1.5 | 1 | 0 | 0 | 0 / 1 / 0 | 0 | 1 | 12.2 |
| both | op_mass_x4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 0 | 269.4 |
| both | other_action_delay | 24 | 11 | 9 | 0 / 0 / 4 | 0 | 20 | 559.0 |

Cost reported by the CLI for this prompt (all 159 attempts, billed to the Claude Code account, not the API): $2.89.


nu_solver_iters_x0.25 (truth: robot 8 -> 2, cube 16 -> 4 solver iterations):

| context | flagged logs whose proposals lower a solver iteration count | ... and are within 2x of the truth | samples (of 3 per log) lowering one | correct of 24 (H_nu) | gap to oracle 24/24 |
|---|---|---|---|---|---|
| both | 0 / 18 | 0 / 18 | 0 / 54 | 2 / 24 | 22 |

### Prompt: counterfactual

Backend: **claude_cli** (Claude Code non-interactive mode with the logged-in account; the Messages API
backend is kept, `--backend api`). Requested model claude-sonnet-5-5; reported by the backend: claude-sonnet-5-5.
Calls: 468 (latest attempt per log, context and sample; 810 attempts in total; attempts that failed on the account's usage limit were re-run, and a re-run replaces the failed attempt), with at least one valid candidate: 468; still failing on the usage limit: 0. Raw replies: `results/attr/v6_llm_raw_counterfactual.jsonl`; validated proposals: `results/attr/v6_llm_proposals_counterfactual.json`.

| context | setting | logs | H_nu | H_other | H_theta mass / friction / gripper | H_pi | best is a proposal | median best residual / floor |
|---|---|---|---|---|---|---|---|---|
| both | compound_mass2.5_fric0.4 | 3 | 0 | 1 | 1 / 1 / 0 | 0 | 3 | 20.6 |
| both | nu_solver_iters_x0.25 | 18 | 18 | 0 | 0 / 0 / 0 | 0 | 18 | 1.0 |
| both | op_fric_x0.25 | 2 | 1 | 1 | 0 / 0 / 0 | 0 | 1 | 189.4 |
| both | op_fric_x0.4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 1 | 349.8 |
| both | op_fric_x0.7 | 2 | 0 | 2 | 0 / 0 / 0 | 0 | 0 | 1.2 |
| both | op_mass_x1.5 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 1 | 346.8 |
| both | op_mass_x4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 0 | 269.4 |
| both | other_action_delay | 24 | 7 | 6 | 0 / 0 / 11 | 0 | 21 | 558.3 |
| residual | compound_mass2.5_fric0.4 | 3 | 0 | 2 | 0 / 1 / 0 | 0 | 2 | 25.7 |
| residual | nu_solver_iters_x0.25 | 18 | 17 | 0 | 0 / 1 / 0 | 0 | 18 | 1.0 |
| residual | op_fric_x0.25 | 2 | 1 | 1 | 0 / 0 / 0 | 0 | 1 | 189.4 |
| residual | op_fric_x0.4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 1 | 349.8 |
| residual | op_fric_x0.7 | 2 | 0 | 2 | 0 / 0 / 0 | 0 | 0 | 1.2 |
| residual | op_mass_x1.5 | 1 | 0 | 0 | 0 / 1 / 0 | 0 | 1 | 12.2 |
| residual | op_mass_x4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 1 | 265.9 |
| residual | other_action_delay | 24 | 8 | 11 | 0 / 0 / 5 | 0 | 20 | 558.9 |
| config | compound_mass2.5_fric0.4 | 3 | 1 | 2 | 0 / 0 / 0 | 0 | 2 | 52.6 |
| config | nu_solver_iters_x0.25 | 18 | 18 | 0 | 0 / 0 / 0 | 0 | 18 | 1.0 |
| config | op_fric_x0.25 | 2 | 2 | 0 | 0 / 0 / 0 | 0 | 2 | 101.0 |
| config | op_fric_x0.4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 1 | 44.5 |
| config | op_fric_x0.7 | 2 | 0 | 1 | 0 / 0 / 0 | 1 | 1 | 1.1 |
| config | op_mass_x1.5 | 1 | 0 | 0 | 0 / 0 / 1 | 0 | 1 | 12.2 |
| config | op_mass_x4 | 1 | 0 | 1 | 0 / 0 / 0 | 0 | 0 | 269.4 |
| config | other_action_delay | 24 | 10 | 8 | 0 / 0 / 6 | 0 | 18 | 579.3 |

Context `residual`: 1 log(s) (o09_env7) are scored without some of their proposals: those replays failed with CUDA out-of-memory on 2026-12-03, when another user's jobs filled GPU 0.

Context `config`: 1 log(s) (o09_env7) are scored without some of their proposals: those replays failed with CUDA out-of-memory on 2026-12-03, when another user's jobs filled GPU 0.

Cost reported by the CLI for this prompt (all 810 attempts, billed to the Claude Code account, not the API): $12.13.


nu_solver_iters_x0.25 (truth: robot 8 -> 2, cube 16 -> 4 solver iterations):

| context | flagged logs whose proposals lower a solver iteration count | ... and are within 2x of the truth | samples (of 3 per log) lowering one | correct of 24 (H_nu) | gap to oracle 24/24 |
|---|---|---|---|---|---|
| both | 18 / 18 | 18 / 18 | 54 / 54 | 18 / 24 | 6 |
| residual | 18 / 18 | 18 / 18 | 51 / 54 | 17 / 24 | 7 |
| config | 18 / 18 | 18 / 18 | 54 / 54 | 18 / 24 | 6 |

### Prompt-leakage check

**The counterfactual prompt leaks the answer.** Its text gives "fewer effective solver iterations, larger time
steps" as an example of the real system being coarser than the simulator. Under that prompt nearly every sample
proposes lower solver iterations, on the solver logs and on every other flagged log alike, and with only the
simulator configuration (no residuals) it does just as well. The solver-direction result is therefore driven by
the prompt, not by the evidence, and is not a measure of the proposer's reasoning. A clean rerun needs a
counterfactual prompt without directional examples. What the replay step still shows: proposals that do not
reproduce a log do not win the posterior, so the non-solver logs are mostly not turned into H_nu (last column).

| prompt / context | solver logs: samples lowering a solver count | other flagged logs: samples lowering one | ... within 2x of robot 2 / cube 4 | other flagged logs called H_nu |
|---|---|---|---|---|
| counterfactual / both | 54 / 54 | 102 / 102 | 101 / 102 | 8 / 34 |
| counterfactual / config | 54 / 54 | 102 / 102 | 99 / 102 | 13 / 34 |
| counterfactual / residual | 51 / 54 | 101 / 102 | 93 / 102 | 9 / 34 |
| naive / both | 0 / 54 | 1 / 102 | 0 / 102 | 13 / 34 |

## Paired comparisons (paired cluster bootstrap over the same logs, Holm-corrected, alpha 0.05)

Difference = A - B averaged over the logs both methods are evaluated on; 10,000 resamples of log batches.
Holm correction over all 18 comparisons in this report.

| comparison (A - B) | metric | logs (batches) | difference | 95% interval | p | Holm p | significant |
|---|---|---|---|---|---|---|---|
| theta: v6 quadratic fit vs v4 per-axis fit | abs log error of the true parameter (lower is better) | 74 (17) | +0.146 | [+0.080, +0.203] | 0.0002 | 0.0036 | yes |
| theta: v6 quadratic fit vs v5 posterior median | abs log error of the true parameter | 74 (17) | -0.029 | [-0.094, +0.040] | 0.4092 | 1.0000 | no |
| theta: v6 best replayed point vs v4 per-axis fit | abs log error of the true parameter | 74 (17) | +0.111 | [+0.054, +0.158] | 0.0006 | 0.0078 | yes |
| compound: v6 quadratic fit vs v4 per-axis fit | mean abs log error of mass and friction | 19 (3) | +0.154 | [+0.032, +0.283] | 0.0002 | 0.0036 | yes |
| compound: v6 quadratic fit vs v5 posterior median | mean abs log error of mass and friction | 19 (3) | -0.024 | [-0.141, +0.059] | 0.5867 | 1.0000 | no |
| solver logs correct: counterfactual/both vs naive/both | H_nu on the 24 nu_solver logs | 24 (3) | +0.667 | [+0.500, +0.875] | 0.0002 | 0.0036 | yes |
| flagged logs: counterfactual/both vs naive/both | log(best residual / floor) after proposals (lower is better) | 52 (14) | -1.734 | [-3.429, -0.021] | 0.0470 | 0.5639 | no |
| solver direction: counterfactual/both vs naive/both | proposals lower a solver iteration count (flagged solver logs) | 18 (3) | +1.000 | [+1.000, +1.000] | 0.0002 | 0.0036 | yes |
| solver logs correct: counterfactual/both vs counterfactual/residual | H_nu on the 24 nu_solver logs | 24 (3) | +0.042 | [+0.000, +0.125] | 0.5829 | 1.0000 | no |
| flagged logs: counterfactual/both vs counterfactual/residual | log(best residual / floor) after proposals (lower is better) | 52 (14) | -0.187 | [-0.614, +0.164] | 0.3340 | 1.0000 | no |
| solver direction: counterfactual/both vs counterfactual/residual | proposals lower a solver iteration count (flagged solver logs) | 18 (3) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| solver logs correct: counterfactual/both vs counterfactual/config | H_nu on the 24 nu_solver logs | 24 (3) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| flagged logs: counterfactual/both vs counterfactual/config | log(best residual / floor) after proposals (lower is better) | 52 (14) | +0.022 | [-0.223, +0.292] | 0.8271 | 1.0000 | no |
| solver direction: counterfactual/both vs counterfactual/config | proposals lower a solver iteration count (flagged solver logs) | 18 (3) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| solver logs correct: counterfactual/residual vs counterfactual/config | H_nu on the 24 nu_solver logs | 24 (3) | -0.042 | [-0.125, +0.000] | 0.5829 | 1.0000 | no |
| flagged logs: counterfactual/residual vs counterfactual/config | log(best residual / floor) after proposals (lower is better) | 52 (14) | +0.209 | [-0.036, +0.599] | 0.1778 | 1.0000 | no |
| solver direction: counterfactual/residual vs counterfactual/config | proposals lower a solver iteration count (flagged solver logs) | 18 (3) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| solver logs correct: oracle vs counterfactual/both | H_nu on the 24 nu_solver logs | 24 (3) | +0.250 | [+0.125, +0.375] | 0.0002 | 0.0036 | yes |

## 3. Related baseline: Agentic Diagnosis of Robotic Sim-to-Real Gap (Zhu, Malik, Lin; 2026)

Source: the project page https://agentic-sim2real.github.io/ only. The linked code repository
(https://github.com/HeliumFlash7/Sim2Real_Agent) returned HTTP 404 on 2026-12-03 (not public; the account lists
4 other public repositories), so nothing below about its implementation is verified against code.

| | this work | Agentic Sim2Real (as described on the page) |
|---|---|---|
| "real" system | Isaac Lab / PhysX with a hidden fault | Isaac Lab / PhysX with a hidden change |
| agent's simulator | the same PhysX setup, candidate configurations | MuJoCo (a different engine) |
| what is diagnosed | one cause class per log (mass, friction, numerics, policy, other) with a posterior | parameter(s) with direction, magnitude, confidence, or 'unexplained', then a fix |
| evidence | open-loop replay residuals of q and tau per log, 8 grid candidates (+ LLM proposals) | paired real/sim episodes from the same start, open-loop replays, probes; episodes in batches of 3-10, budget 20-30 per task |
| actions | replay candidate configurations; LLM proposes executable configs | evaluate in sim, change sim parameters, retrain the policy, deploy in the 'real' world, run probes |
| outcome metric | attribution accuracy, calibration, parameter error | task success on 25 held-out starts after the fix (mean 19.0% -> 91.5% over 8 tasks) |
| model, cost | claude-sonnet-5-5 proposer (this report) | not stated on the page |

Overlap with our fault set: friction (Strike, x0.25), cube mass (Insert x8.3, Reorient x2.5), actuator gain
(Push, HandOver), damping (Push, Valve), camera pose (PickPlace), engine-only difference (Spin). Their engine gap
is MuJoCo vs PhysX, whereas our H_nu changes PhysX settings inside one engine. Plugging their agent into our Lift
fault set needs the code; without it, an estimate of the porting effort and API cost would be a guess.

## 4. Factory peg insertion

Unchanged since v5: NVIDIA's pretrained PegInsert checkpoint (Isaac Sim 5.0 asset root) runs on the local Isaac Lab
2.0.2 at 98.8% nominal success, so no checkpoint migration or training was needed. The attribution pipeline has not
been ported to Factory yet.

