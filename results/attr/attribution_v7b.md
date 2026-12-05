# Inverse failure attribution v7b: complexity penalty and held-out validation of proposals

v7's 52 flagged logs and proposals (LLM neutral prompt, random search; no new API calls). v5 likelihood (summed, common n_eff, T = 0.819), sensor noise x1. Added 3 batches of nu_solver_iters_x0.25 (seeds [6, 7, 8]): 48 kept solver episodes in 6 batches (24 new).

## Method

(a) **Complexity penalty.** pen(c) = lam x k(c) x 0.5 log n_eff + mu x s(c) x log N: k = knobs changed (presets: nominal 0,
others 1), s = 1 for a proposed configuration, N = distinct proposals searched for the log. Penalised log-likelihood in v5's
class-mean rule; H_other test on the penalised residual r + 2T pen / n_eff against tau_other from the training presets
(penalised the same way); classes the presets do not cover (e.g. H_theta-gripper) use the pooled training threshold (v7
had no threshold for them, so any such proposal escaped the H_other test).
(b) **Held-out validation.** A proposed configuration counts only if it beats the best preset on more than 50% of the other episodes of the same setting (excluding the scored and the proposing episode).
(c) **More solver batches.** The 3 new batches have no LLM proposals (no API), so the solver analysis below uses each arm's
setting-level pool: all configurations proposed on the original flagged solver episodes, validated as in (b).

### Penalty strength (training logs only)

Random-search proposals on the 24 training batches (15 each, v7's knobs and sampling), 144 kept training logs; (lam, mu) on the grid minimising the log loss of the true class (ties: the weaker penalty).

- (a) alone: lam = 64, mu = 1: log loss 0.343, train accuracy 90% (no penalty: 0.559, 84%; presets only: see table).
- (a) with (b): lam = 8, mu = 0: log loss 0.321, train accuracy 91% (no penalty: 0.348, 91%).

Log loss on the training logs, (a) with (b) (rows lam, columns mu):

| lam \ mu | 0 | 0.25 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.348 | 0.347 | 0.347 | 0.346 | 0.346 | 0.354 | 0.432 | 0.543 | 0.569 | 0.596 |
| 0.25 | 0.340 | 0.340 | 0.340 | 0.339 | 0.339 | 0.348 | 0.425 | 0.537 | 0.563 | 0.590 |
| 0.5 | 0.335 | 0.335 | 0.335 | 0.334 | 0.334 | 0.343 | 0.421 | 0.532 | 0.558 | 0.585 |
| 1 | 0.328 | 0.328 | 0.328 | 0.328 | 0.328 | 0.337 | 0.415 | 0.526 | 0.552 | 0.579 |
| 2 | 0.323 | 0.323 | 0.323 | 0.324 | 0.324 | 0.332 | 0.411 | 0.521 | 0.547 | 0.574 |
| 4 | 0.321 | 0.321 | 0.322 | 0.322 | 0.322 | 0.331 | 0.410 | 0.520 | 0.546 | 0.573 |
| 8 | 0.321 | 0.321 | 0.322 | 0.322 | 0.322 | 0.331 | 0.412 | 0.520 | 0.546 | 0.572 |
| 16 | 0.321 | 0.321 | 0.322 | 0.322 | 0.322 | 0.331 | 0.414 | 0.520 | 0.546 | 0.572 |
| 32 | 0.321 | 0.321 | 0.322 | 0.322 | 0.322 | 0.331 | 0.416 | 0.520 | 0.546 | 0.572 |
| 64 | 0.321 | 0.321 | 0.322 | 0.322 | 0.322 | 0.331 | 0.417 | 0.520 | 0.546 | 0.572 |

Note: the (a) optimum is on the edge of the grid (lam 64, mu 1), but the log loss is flat there (the next grid value inward is worse by only 0.0001): a plateau, not a sign that a stronger penalty would fit better.

Log loss on the training logs, (a) without (b):

| lam \ mu | 0 | 0.25 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.559 | 0.473 | 0.418 | 0.372 | 0.366 | 0.387 | 0.469 | 0.581 | 0.617 | 0.652 |
| 0.25 | 0.513 | 0.442 | 0.398 | 0.362 | 0.361 | 0.382 | 0.465 | 0.576 | 0.612 | 0.647 |
| 0.5 | 0.483 | 0.422 | 0.385 | 0.356 | 0.358 | 0.378 | 0.461 | 0.573 | 0.608 | 0.643 |
| 1 | 0.450 | 0.401 | 0.372 | 0.349 | 0.353 | 0.374 | 0.457 | 0.568 | 0.604 | 0.639 |
| 2 | 0.430 | 0.388 | 0.363 | 0.345 | 0.350 | 0.371 | 0.455 | 0.565 | 0.601 | 0.636 |
| 4 | 0.423 | 0.384 | 0.361 | 0.343 | 0.349 | 0.370 | 0.455 | 0.564 | 0.600 | 0.635 |
| 8 | 0.422 | 0.383 | 0.360 | 0.343 | 0.349 | 0.370 | 0.457 | 0.564 | 0.600 | 0.635 |
| 16 | 0.421 | 0.383 | 0.360 | 0.343 | 0.349 | 0.370 | 0.459 | 0.564 | 0.600 | 0.635 |
| 32 | 0.421 | 0.382 | 0.359 | 0.343 | 0.349 | 0.370 | 0.461 | 0.564 | 0.600 | 0.635 |
| 64 | 0.420 | 0.382 | 0.359 | 0.343 | 0.349 | 0.371 | 0.462 | 0.564 | 0.600 | 0.635 |

tau_other (penalised residual units): H_theta-mass 0.765, H_theta-friction 2.05, H_nu 96.3, H_pi 0.0171, _pooled 15.3.

## 1. The 52 flagged logs (each log's own proposals)

Action delay -> H_other: action-delay logs called H_other (their correct label). Accepted: proposed configurations that
entered the posterior (after validation, if any), summed over logs.

| scoring | arm | correct / 52 | action delay -> H_other / 24 | solver -> H_nu / 18 | compound correct / 3 | proposed | accepted | missing replays |
|---|---|---|---|---|---|---|---|---|
| v7 rule | no proposals | 24 | 24 | 0 | 0 | 0 | 0 | 0 |
| v7 rule | LLM (neutral) | 15 | 12 | 2 | 1 | 549 | 549 | 0 |
| v7 rule | random search | 14 | 9 | 5 | 0 | 780 | 780 | 0 |
| (a) penalty | no proposals | 25 | 24 | 0 | 1 | 0 | 0 | 0 |
| (a) penalty | LLM (neutral) | 17 | 15 | 0 | 2 | 549 | 549 | 0 |
| (a) penalty | random search | 20 | 17 | 2 | 1 | 780 | 780 | 0 |
| (b) held-out | no proposals | 24 | 24 | 0 | 0 | 0 | 0 | 0 |
| (b) held-out | LLM (neutral) | 23 | 23 | 0 | 0 | 549 | 4 | 0 |
| (b) held-out | random search | 19 | 13 | 6 | 0 | 780 | 50 | 0 |
| (a)+(b) | no proposals | 25 | 24 | 0 | 1 | 0 | 0 | 0 |
| (a)+(b) | LLM (neutral) | 25 | 24 | 0 | 1 | 549 | 4 | 0 |
| (a)+(b) | random search | 26 | 19 | 6 | 1 | 780 | 50 | 0 |

Predicted classes of the 24 action-delay logs:

- v7 rule, no proposals: H_other 24
- v7 rule, LLM (neutral): H_nu 10, H_other 12, H_theta-gripper 2
- v7 rule, random search: H_nu 9, H_other 9, H_theta-gripper 6
- (a) penalty, no proposals: H_other 24
- (a) penalty, LLM (neutral): H_nu 6, H_other 15, H_theta-gripper 3
- (a) penalty, random search: H_nu 3, H_other 17, H_theta-gripper 4
- (b) held-out, no proposals: H_other 24
- (b) held-out, LLM (neutral): H_other 23, H_theta-gripper 1
- (b) held-out, random search: H_nu 4, H_other 13, H_theta-gripper 7
- (a)+(b), no proposals: H_other 24
- (a)+(b), LLM (neutral): H_other 24
- (a)+(b), random search: H_other 19, H_theta-gripper 5

## 2. Solver logs: 48 kept episodes in 6 batches (setting pools)

| scoring | arm | H_nu / 48 | original 3 batches | new 3 batches | accepted configurations (per episode, mean) |
|---|---|---|---|---|---|
| v7 rule | no proposals | 0 | 0 / 24 | 0 / 24 | 0.0 |
| v7 rule | LLM (neutral) | 21 | 13 / 24 | 8 / 24 | 56.0 |
| v7 rule | random search | 42 | 21 / 24 | 21 / 24 | 218.0 |
| (a) penalty | no proposals | 0 | 0 / 24 | 0 / 24 | 0.0 |
| (a) penalty | LLM (neutral) | 2 | 1 / 24 | 1 / 24 | 56.0 |
| (a) penalty | random search | 8 | 5 / 24 | 3 / 24 | 218.0 |
| (b) held-out | no proposals | 0 | 0 / 24 | 0 / 24 | 0.0 |
| (b) held-out | LLM (neutral) | 0 | 0 / 24 | 0 / 24 | 0.0 |
| (b) held-out | random search | 45 | 22 / 24 | 23 / 24 | 17.5 |
| (a)+(b) | no proposals | 0 | 0 / 24 | 0 / 24 | 0.0 |
| (a)+(b) | LLM (neutral) | 0 | 0 / 24 | 0 / 24 | 0.0 |
| (a)+(b) | random search | 37 | 18 / 24 | 19 / 24 | 17.5 |

## Paired comparisons (paired cluster bootstrap over the same logs, Holm-corrected, alpha 0.05)

Difference = A - B averaged over the logs both methods are evaluated on; 10,000 resamples of log batches.
Holm correction over all 15 comparisons in this report.

| comparison (A - B) | metric | logs (batches) | difference | 95% interval | p | Holm p | significant |
|---|---|---|---|---|---|---|---|
| LLM (neutral): (a)+(b) vs v7 rule | correct on the 52 flagged logs | 52 (14) | +0.192 | [-0.053, +0.408] | 0.1482 | 0.8891 | no |
| LLM (neutral): (a)+(b) vs v7 rule | action-delay logs called H_other (24) | 24 (3) | +0.500 | [+0.375, +0.750] | 0.0002 | 0.0030 | yes |
| LLM (neutral): (a)+(b) vs v7 rule | H_nu on the 48 solver logs | 48 (6) | -0.438 | [-0.667, -0.292] | 0.0002 | 0.0030 | yes |
| random search: (a)+(b) vs v7 rule | correct on the 52 flagged logs | 52 (14) | +0.231 | [+0.082, +0.347] | 0.0026 | 0.0260 | yes |
| random search: (a)+(b) vs v7 rule | action-delay logs called H_other (24) | 24 (3) | +0.417 | [+0.375, +0.500] | 0.0002 | 0.0030 | yes |
| random search: (a)+(b) vs v7 rule | H_nu on the 48 solver logs | 48 (6) | -0.104 | [-0.229, +0.021] | 0.1192 | 0.8343 | no |
| (a)+(b): LLM (neutral) vs random search | correct on the 52 flagged logs | 52 (14) | -0.019 | [-0.224, +0.167] | 0.9015 | 1.0000 | no |
| (a)+(b): LLM (neutral) vs random search | action-delay logs called H_other (24) | 24 (3) | +0.208 | [+0.000, +0.375] | 0.0668 | 0.6011 | no |
| (a)+(b): LLM (neutral) vs random search | H_nu on the 48 solver logs | 48 (6) | -0.771 | [-0.896, -0.646] | 0.0002 | 0.0030 | yes |
| (a)+(b): LLM (neutral) vs no proposals | correct on the 52 flagged logs | 52 (14) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| (a)+(b): LLM (neutral) vs no proposals | action-delay logs called H_other (24) | 24 (3) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| (a)+(b): LLM (neutral) vs no proposals | H_nu on the 48 solver logs | 48 (6) | +0.000 | [+0.000, +0.000] | 1.0000 | 1.0000 | no |
| (a)+(b): random search vs no proposals | correct on the 52 flagged logs | 52 (14) | +0.019 | [-0.167, +0.224] | 0.9015 | 1.0000 | no |
| (a)+(b): random search vs no proposals | action-delay logs called H_other (24) | 24 (3) | -0.208 | [-0.375, +0.000] | 0.0668 | 0.6011 | no |
| (a)+(b): random search vs no proposals | H_nu on the 48 solver logs | 48 (6) | +0.771 | [+0.646, +0.896] | 0.0002 | 0.0030 | yes |


Clusters: the 52 flagged logs come from 14 batches, the action-delay logs from 3, the solver logs from 6. With 3 clusters a cluster bootstrap can only produce a handful of distinct resamples; the action-delay comparisons still have that problem (no new action-delay batches were added).

