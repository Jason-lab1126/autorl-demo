# Inverse failure attribution v7: neutral LLM proposals (Messages Batches API) vs random search

52 flagged logs (called H_other at x1 by the v5 likelihood + class-conditional threshold): compound_mass2.5_fric0.4 3, nu_solver_iters_x0.25 18, op_fric_x0.25 2, op_fric_x0.4 1, op_fric_x0.7 2, op_mass_x1.5 1, op_mass_x4 1, other_action_delay 24.
v5 likelihood (summed, common n_eff, T = 0.819), sensor noise x1. nu_solver_iters_x0.25: 24 kept logs, 18 flagged; the others keep their label (H_theta-friction).

## LLM run

Backend: **Claude Messages API** (`scripts/llm_batch.py`): one standard test call, then the **Message Batches API**.
Model claude-sonnet-5-5 (fixed); reported by the API: claude-sonnet-5-5.
Sampling: default (temperature 1.0). The request does not send `temperature`: Sonnet 5.5 accepts only its defaults and
API version 2026-10-21 (SDK 2.x) rejects the field even at 1.0. No refusal fallback. Prompt style `neutral`, context `both`.
Batch requests: 156; with at least one valid candidate: 156; errored/expired: 0; stop reasons: end_turn 156.
Tokens (batch): 495,546 input, 483,892 output. Cost: test call $0.039, batch $2.92 (Sonnet 5.5 prices, batch at 50%).
Raw replies: `results/attr/v7_llm_raw.jsonl`; validated proposals: `results/attr/v7_llm_proposals.json`; random-search candidates: `results/attr/v7_random_proposals.json`.
Note: `physics_substeps` can only be increased (range 1-4), so that knob has one direction only.

## 1. Results on the flagged logs

Correct: the true class (H_other for the action-delay logs; mass or friction for the compound fault). Mis-proposal rate:
share of samples on the 34 non-solver logs that propose lowering a solver iteration count (low = proposals follow
the evidence, not a fixed answer). For random search a 'sample' is a group of 5 of its 15 candidates.

| method | correct / 52 flagged | nu_solver correct / 24 | solver logs with a lowering proposal | mis-proposal rate (non-solver) | median log(best residual / floor) | replays missing |
|---|---|---|---|---|---|---|
| LLM (neutral, API batch) | 15 / 52 | 2 / 24 | 0 / 18 | 0% | 5.85 | 0 |
| random search | 14 / 52 | 5 / 24 | 18 / 18 | 78% | 5.80 | 0 |
| LLM (naive, v6 CLI) | 13 / 52 | 2 / 24 | 0 / 18 | 1% | 5.43 | 0 |
| LLM (counterfactual, leaking, v6 CLI) | 26 / 52 | 18 / 24 | 18 / 18 | 100% | 5.82 | 0 |
| no proposals (v5 + H_other) | 24 / 52 | 0 / 24 | - | - | 5.86 | - |
| oracle (true solver configuration inserted, v5) | - | 24 / 24 | - | - | - | - |

Per setting (correct / logs):

| setting | LLM (neutral, API batch) | random search | LLM (naive, v6 CLI) | LLM (counterfactual, leaking, v6 CLI) |
|---|---|---|---|---|
| compound_mass2.5_fric0.4 | 1 / 3 | 0 / 3 | 1 / 3 | 2 / 3 |
| nu_solver_iters_x0.25 | 2 / 18 | 5 / 18 | 2 / 18 | 18 / 18 |
| op_fric_x0.25 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 |
| op_fric_x0.4 | 0 / 1 | 0 / 1 | 1 / 1 | 0 / 1 |
| op_fric_x0.7 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 |
| op_mass_x1.5 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| op_mass_x4 | 0 / 1 | 0 / 1 | 0 / 1 | 0 / 1 |
| other_action_delay | 12 / 24 | 9 / 24 | 9 / 24 | 6 / 24 |

## Paired comparisons (paired cluster bootstrap over the same logs, Holm-corrected, alpha 0.05)

Difference = A - B averaged over the logs both methods are evaluated on; 10,000 resamples of log batches.
Holm correction over all 11 comparisons in this report.

| comparison (A - B) | metric | logs (batches) | difference | 95% interval | p | Holm p | significant |
|---|---|---|---|---|---|---|---|
| LLM (neutral) vs random search | correct on the 52 flagged logs | 52 (14) | +0.019 | [-0.114, +0.177] | 0.9595 | 1.0000 | no |
| LLM (neutral) vs random search | H_nu on the 24 nu_solver logs | 24 (3) | -0.125 | [-0.125, -0.125] | 0.0002 | 0.0022 | yes |
| LLM (neutral) vs random search | log(best residual / floor), lower is better | 52 (14) | +0.261 | [+0.039, +0.590] | 0.0122 | 0.0610 | no |
| LLM (neutral) vs random search | mis-proposal rate on the 34 non-solver logs | 34 (11) | -0.784 | [-0.872, -0.739] | 0.0002 | 0.0022 | yes |
| LLM (neutral) vs no proposals | correct on the 52 flagged logs | 52 (14) | -0.173 | [-0.391, +0.082] | 0.2184 | 0.8735 | no |
| oracle vs LLM (neutral) | H_nu on the 24 nu_solver logs | 24 (3) | +0.917 | [+0.875, +1.000] | 0.0002 | 0.0022 | yes |
| LLM (neutral) vs LLM (naive, v6 CLI) | H_nu on the 24 nu_solver logs | 24 (3) | +0.000 | [-0.125, +0.125] | 1.0000 | 1.0000 | no |
| LLM (neutral) vs LLM (naive, v6 CLI) | mis-proposal rate on the 34 non-solver logs | 34 (11) | -0.010 | [-0.026, +0.000] | 0.6907 | 1.0000 | no |
| LLM (neutral) vs LLM (counterfactual, leaking, v6 CLI) | H_nu on the 24 nu_solver logs | 24 (3) | -0.667 | [-0.750, -0.500] | 0.0002 | 0.0022 | yes |
| LLM (neutral) vs LLM (counterfactual, leaking, v6 CLI) | mis-proposal rate on the 34 non-solver logs | 34 (11) | -1.000 | [-1.000, -1.000] | 0.0002 | 0.0022 | yes |
| theta: v6 quadratic (appendix) vs v4 per-axis (final) | abs log error of the true parameter | 74 (17) | +0.146 | [+0.080, +0.203] | 0.0002 | 0.0022 | yes |

## 2. Theta: final estimates (v4 per-axis fit, noise x1)

| true setting | n | estimate: median | median abs rel. error |
|---|---|---|---|
| fric_x0.25 | 11 | 0.39 | 55% |
| fric_x0.4 | 9 | 0.39 | 3% |
| fric_x0.7 | 3 | 0.41 | 41% |
| mass_x1.5 | 10 | 1.78 | 24% |
| mass_x2.5 | 17 | 2.38 | 10% |
| mass_x4 | 24 | 3.96 | 12% |

Compound fault (mass x2.5, friction x0.4; 19 logs): mass x2.54 (23%), friction x0.38 (50%).

### Appendix: v6 off-axis 2-D quadratic fit

Two rounds of one off-axis replay per log; see attribution_v6.md. It is worse than the per-axis fit (paired comparison
in the table above), so it is not used for the final estimates.

| true setting | n | v6 quadratic: median | median abs rel. error |
|---|---|---|---|
| fric_x0.25 | 11 | 0.33 | 34% |
| fric_x0.4 | 9 | 0.43 | 25% |
| fric_x0.7 | 3 | 0.49 | 30% |
| mass_x1.5 | 10 | 1.57 | 20% |
| mass_x2.5 | 17 | 2.09 | 21% |
| mass_x4 | 24 | 4.29 | 26% |

