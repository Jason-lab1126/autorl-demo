# Sim-to-real failure attribution: progress (branch `attribution`)

Last updated 2026-12-04. Task: Franka lift-cube in Isaac Lab 2.0.2 (PhysX, implicit actuators), PPO policy
`logs/rsl_rl/franka_lift/2026-10-13_15-19-32_ppo_baseline/model_1499.pt`. "Real" logs are closed-loop rollouts with a
hidden fault; attribution replays each log's actions open loop under candidate simulator changes and scores the
joint-position / torque residuals. Reports are in `results/attr/attribution*.md`.

## Versions

- **v1** (`attribution.md`): 4 logs, cause on the candidate grid. Old posterior (T = median residual, class sums) 2/4;
  lowest-residual candidate 4/4.
- **v2** (`attribution_v2.md`): causes off the grid, 216 per-episode logs (129 kept). Gaussian likelihood with the replay
  noise floor, class-mean likelihood: class-balanced accuracy 97 / 95 / 88 / 85% at sensor noise x0/1/2/5 (old rule 45%).
  Replays made bit-exact by running every rollout in its own process.
- **v3** (`attribution_v3.md`): baselines with bootstrap CIs at x1: ours 95 [89, 99], fitted threshold 94, replay MLP 90,
  SysID-only 44. Class-conditional H_other threshold detects 63% of out-of-hypothesis logs (all action-delay) at no cost.
- **v4** (`attribution_v4.md`): replay-free baselines 54-55% vs 94-95% with replay. Ours under-confident (ECE 18-25%).
  Per-axis parameter fit: mass x2.5/x4 within 10-12%, friction x0.4 within 3%, compound 2.54 / 0.38. New policy 95 -> 93%.
  New numerics faults never reach H_nu. Datasheet torque noise, fingers dropped: q + tau_solver 98% at x1.
- **v5** (`attribution_v5.md`): likelihood summed over time with one n_eff per episode, temperature fitted on
  in-hypothesis training logs: 94-95% at every noise level, ECE 9-12%. Factory peg insertion: NVIDIA's pretrained
  checkpoint runs on Isaac Lab 2.0.2 at 98.8% nominal success. Oracle config insertion: solver logs 24/24.
- **v6** (`attribution_v6.md`): off-axis 2-D refinement of theta is worse than v4's per-axis fit (Holm p 0.004).
  LLM proposer pilot via Claude Code CLI ($15.02): naive prompt 0/54 samples lower solver iterations (2/24 solver logs
  correct); a counterfactual prompt reached 18/24 but leaked the direction in its wording (~100% of samples on every log).
  First report with paired bootstrap + Holm.
- **v7** (`attribution_v7.md`): neutral prompt (no directional examples), Messages Batches API,
  claude-sonnet-5-5, 156 requests, $2.96 incl. one test call. Mis-proposal rate on the 34 non-solver logs 0/102 samples,
  but also 0/54 on the solver logs: single-shot proposals always raise solver iterations. Random-search control with the
  same replay budget (15 replays per log). Results below.

- **v7b** (`attribution_v7b.md`, no API calls): (a) complexity penalty lam*k*0.5 log n_eff + mu*s*log N, strength fitted
  on 144 training logs only; (b) held-out validation (a proposal must beat the best preset on >50% of the other episodes of
  its setting); (c) solver setting extended to 6 batches (48 episodes, seeds 6-8 added). 3486 extra replays.
  With (a)+(b): action-delay -> H_other LLM 24/24 (v7 rule 12), random 19/24 (v7 rule 9); both gains Holm-significant.
  But only 4 of 549 LLM proposals survive (b), so LLM (a)+(b) is identical to no proposals (25/52). Random search: 50 of
  780 survive, 26/52, and its validated pool reaches H_nu on 37/48 solver logs (LLM 0/48, Holm p 0.003); overall accuracy
  LLM vs random vs none not significant.

<!-- v7-results-start -->
### v7 results (filled in automatically from `attribution_v7.md`)

| method | correct / 52 flagged | nu_solver correct / 24 | solver logs with a lowering proposal | mis-proposal rate (non-solver) | median log(best residual / floor) | replays missing |
|---|---|---|---|---|---|---|
| LLM (neutral, API batch) | 15 / 52 | 2 / 24 | 0 / 18 | 0% | 5.85 | 0 |
| random search | 14 / 52 | 5 / 24 | 18 / 18 | 78% | 5.80 | 0 |
| LLM (naive, v6 CLI) | 13 / 52 | 2 / 24 | 0 / 18 | 1% | 5.43 | 0 |
| LLM (counterfactual, leaking, v6 CLI) | 26 / 52 | 18 / 24 | 18 / 18 | 100% | 5.82 | 0 |
| no proposals (v5 + H_other) | 24 / 52 | 0 / 24 | - | - | 5.86 | - |
| oracle (true solver configuration inserted, v5) | - | 24 / 24 | - | - | - | - |
| setting | LLM (neutral, API batch) | random search | LLM (naive, v6 CLI) | LLM (counterfactual, leaking, v6 CLI) |

Paired comparisons involving random search (Holm over the whole report):

| comparison (A - B) | metric | logs (batches) | difference | 95% interval | p | Holm p | significant |
|---|---|---|---|---|---|---|---|
| LLM (neutral) vs random search | correct on the 52 flagged logs | 52 (14) | +0.019 | [-0.114, +0.177] | 0.9595 | 1.0000 | no |
| LLM (neutral) vs random search | H_nu on the 24 nu_solver logs | 24 (3) | -0.125 | [-0.125, -0.125] | 0.0002 | 0.0022 | yes |
| LLM (neutral) vs random search | log(best residual / floor), lower is better | 52 (14) | +0.261 | [+0.039, +0.590] | 0.0122 | 0.0610 | no |
| LLM (neutral) vs random search | mis-proposal rate on the 34 non-solver logs | 34 (11) | -0.784 | [-0.872, -0.739] | 0.0002 | 0.0022 | yes |

See `results/attr/attribution_v7.md` for per-setting results, theta estimates and all comparisons.
<!-- v7-results-end -->

## Established findings

- **Replay is necessary.** Log-only rule tree / MLP reach 54-55%; every replay-based method reaches 90-95% (v4).
- **What the posterior adds.** Not accuracy (a fitted threshold rule on the same residuals is as accurate), but calibrated
  class probabilities after the v5 fix (ECE 9-12%), parameter estimates with intervals, a principled H_pi gate and an
  H_other test (v3-v5).
- **Force signal.** Isaac Lab's `applied_torque` is a PD estimate under implicit actuators. PhysX
  `get_dof_projected_joint_forces` (`tau_solver`) is the best signal under datasheet-level torque noise (98% at x1), but
  its finger channels are ill-posed (the grip force lands on one finger at random) and are excluded (v3-v4).
- **GPU replays must run one rollout per process.** GPU PhysX diverges at first contact after a different history; enhanced
  determinism and a pre-roll do not fix it (v2). Each process needs ~1.5 GB of GPU memory.
- **Friction is not identifiable without slip.** While the cube does not slip, residuals are flat in friction; x0.25 has
  only 55% interval coverage (v5).
- **Theta estimates: use v4's per-axis fit.** v5's posterior median and v6's off-axis quadratic are not better (v6, paired).
- **Proposals overfit without held-out validation.** Each log's own best-fitting proposal pulls out-of-hypothesis logs
  (action delay) into H_nu / H_theta-gripper; requiring the config to reduce residuals on other episodes of the same setting
  restores H_other (v7b). The penalty alone helps less (fitted lam sits on a plateau from 4 to 64).
- **Validated random search finds the solver fault; single-shot LLM does not.** Lower solver iterations generalise across
  episodes, so random proposals that hit them survive validation; the LLM never proposes that direction (v7, v7b).
- **Single-shot LLM proposals follow the prior, not the evidence.** Without a directional hint, the proposer always asks for
  a more accurate simulator (more solver iterations); with a hint it applies the hint to every log (v6, v7).

## Running now

- tmux `attr_v8_data`: `bash scripts/attr_v8_pipeline.sh data` (GPU only, **no API calls**), started 2026-12-04 17:58,
  waiting for GPU memory. Records d00-d02 (action delay, seeds 6-8) and k00-k08 (gripper calibration), their preset
  replays and the gripper grid, then summaries + the API estimate. Stop with `tmux kill-session -t attr_v8_data`.
- The v8 `run` stage (API) is **not started**: waits for the user to check the account balance.

## API spend so far (from the per-request records)

| what | backend | requests | cost |
|---|---|---|---|
| v6 pilot, naive prompt (`v6_llm_raw.jsonl`) | Claude Code CLI | 191 | $2.89 |
| v6 pilot, counterfactual prompt (`v6_llm_raw_counterfactual.jsonl`) | Claude Code CLI | 810 | $12.13 |
| v7 batch (`v7_llm_raw.jsonl`) | Messages Batches API | 156 | $2.92 |
| v7 test call | Messages API (standard) | 1 | $0.04 |
| **total** | | | **$17.97** (API key only: $2.95) |

v8 estimate (`--phase estimate`, Sonnet 5.5 $2 / $10 per Mtok, Batch 50%; 73 flagged logs today, ~97 once the 3
action-delay batches exist, all 24 existing action-delay logs are flagged): iter7 ~$5.85, single7 ~$5.43, + 2 test calls
$0.08 -> **7-knob `run` stage ~$11.4**. The 20-knob arms (after the 7-knob report): iter20 ~$14.70, single20 ~$14.28,
+ $0.20 tests -> ~$29.2. All four arms ~$40.5. Random search and validation are replays only (no API).

## TODO

- [x] Read the v7 results (LLM vs random search, paired + Holm).
- [ ] Iterative LLM proposer (propose -> replay -> feed residuals back -> propose again) and the 20-knob set: **code
  written, not run** (`scripts/llm_iterative.py`, `llm_knobs.py`, `llm_round_batch.py`, `attr_v8_pipeline.sh`). 2026-12-04
  revision: 7-knob arms first (iter7 = 3 rounds x 1 request, single7 = 1 round x 3 requests, random7; 15 replays per
  log), scored with v7b's (a)+(b); +3 action-delay batches d00-d02 (seeds 6-8, so delay and solver both have 6); 9
  gripper calibration batches k00-k08 (gripper_effort_scale 0.6 / 0.35 / 0.15, seeds 3-5, never scored) that set the
  H_other threshold of H_theta-gripper (95th percentile over calibration logs, grid 0.7 / 0.45 / 0.2); pipeline split into
  `data` (GPU) and `run` (API) stages, GPU picker leaves 8 GB for other users. 20-knob arms only after the 7-knob
  report. API estimate: see "API spend so far". Smoke test: all 13 new knobs change the replay (bounce threshold was a no-op at restitution 0 and was
  replaced by contact restitution); note `cube_max_depenetration_velocity` 0.5 alone fits a mass+friction log to 0.09x.
- [x] v7b: complexity penalty + held-out validation + 6 solver batches (no API).
- [ ] Decide on v8 in light of v7b: score every arm with (a)+(b); action-delay setting still has only 3 batches.
- [ ] Port the attribution pipeline to Factory peg insertion (pretrained checkpoint already runs).
- [ ] Repair experiments: apply the attributed fix and measure the policy's recovery.
- [ ] Cross-simulator or real-robot validation (e.g. MuJoCo as "real", or hardware logs).
- [ ] Contact the Sim2Real_Agent authors (Zhu, Malik, Lin): their repository is 404.

## How to resume

- `source env.sh` (Isaac Lab env `WL`, `DEMO_GPU` selects the GPU). Check GPU memory with `nvidia-smi` first; other users
  share both GPUs.
- tmux: `tmux ls`; `tmux attach -t attr_v7` (pipeline), `attr_v7_post` (auto update), `attr_v7b` (v7b replays; `scripts/attr_v7b_pipeline.sh` re-picks GPUs every 300 jobs). Logs in `logs/attr_v7*.log`.
- LLM calls run in the separate venv `.venv-llm` (anthropic SDK 2.x, not installed in `WL`):
  `env -u PYTHONPATH .venv-llm/bin/python scripts/llm_batch.py --phase test|submit|collect`.
- API key: `~/.config/anthropic_key` (mode 600), read only by `scripts/llm_batch.py` at run time. Never commit it.
- Attribution rollouts: `python scripts/attribute.py --phase run --suites test train other gen --out_dir results/attr/v3 --workers 8 --headless --device cuda:0`
  (skips existing outputs). Arbitrary configs: `--jobs_file` with `replay_cfg` jobs.
- Reports: `python scripts/attribution_v5.py`, `python scripts/attribution_v6.py --report`,
  `python scripts/attribution_v7.py --phase report`.
