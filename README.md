# BluffNet

Learning poker equilibria with Counterfactual Regret Minimization (CFR) and Deep CFR.

Poker is an imperfect-information game: optimal play needs *randomised* strategies
(bluffing at exactly the right frequency). This project computes such strategies by
self-play and measures how close they are to a Nash equilibrium using exact
**exploitability**.

## Roadmap

| Week | Goal | Status |
|------|------|--------|
| 1 | Kuhn Poker, vanilla CFR, exact best response / exploitability | Done |
| 2 | Leduc Hold'em; CFR+, Linear CFR, DCFR, external-sampling MCCFR | Done |
| 3 | Deep CFR (advantage + strategy networks, reservoir buffers) | Done |
| 4 | Duplicate-deal tournament | Done |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/kuhn_cfr.py                      # Week 1: Kuhn CFR, plot -> results/
pytest                                      # all tests (OpenSpiel cross-check runs if installed)

# Week 4: tournament (needs the Week 3 policies); ~15 s
python src/run_week4.py

# Week 3: Deep CFR (needs PyTorch); ~3 min per main run on one CPU core
python src/run_week3.py run deepcfr 0       # also: oracle abl_scratch abl_k250 abl_buf20k abl_res abl_steps1000
python src/run_week3.py plot

# Week 2: one run per algorithm, then plot + summary table
python src/run_week2.py run cfr_plus 20000
python src/run_week2.py run mccfr 500000 0  # last argument = seed
python src/run_week2.py plot
```
Algorithm names: `cfr_sim cfr_alt cfr_plus lcfr dcfr mccfr mccfr_linear`.
`pip install open_spiel` is optional and only used by the cross-validation test.

## Week 1 results (Kuhn Poker, 100,000 iterations)

| Check | Result | Theory |
|-------|--------|--------|
| Game value for Player 1 | -0.05555 | -1/18 = -0.05556 |
| Exploitability (average strategy) | 6.3e-4 chips/hand | 0 at equilibrium (target < 0.005) |
| Log-log slope, average strategy (T >= 100) | -0.52 | <= -0.5 worst-case bound (Zinkevich et al.) |
| Log-log slope, last iterate | 0.02 | no convergence guarantee |
| King bet vs 3 x Jack bluff | 0.663 vs 0.660 | bK = 3 bJ |
| Queen call after check-bet | 0.555 vs 0.553 | alpha + 1/3 |
| Player 2 Jack bluff / Queen call | 0.332 / 0.336 | 1/3 each |

The 1:3 bluff-to-value ratio and the game value emerge from self-play without being
hard-coded. The exact bluff frequency alpha is not unique (Kuhn has a one-parameter
family of equilibria for Player 1, alpha in [0, 1/3]); the ratios and the value are.

![CFR convergence on Kuhn Poker](results/kuhn_cfr_convergence.png)

The *average* strategy converges at roughly the theoretical T^(-1/2) rate, while the
*last iterate* keeps oscillating at about 0.2 chips/hand. This is why CFR returns the
reach-weighted average strategy, not the final one.

## Week 2 results (Leduc Hold'em)

Leduc: 6 cards, ante 1, bet sizes 2 / 4, at most 2 raises per round, 288 information
sets (suits abstracted). Every solver runs on the same game interface; the tabular
solvers run on a compiled game tree so a full CFR iteration takes well under a millisecond.

| Algorithm | Final exploitability | Iterations | Nodes to reach 1e-2 | Nodes to reach 1e-3 |
|---|---|---|---|---|
| CFR (simultaneous) | 6.8e-03 | 20,000 | 1.1e+08 | not reached |
| CFR (alternating) | 1.2e-03 | 20,000 | 2.4e+07 | not reached |
| CFR+ | 2.5e-06 | 20,000 | 2.6e+06 | 8.9e+06 |
| Linear CFR | 6.8e-04 | 20,000 | 7.0e+06 | 2.3e+08 |
| DCFR (1.5, 0, 2) | 3.0e-06 | 20,000 | 2.0e+06 | 6.4e+06 |
| ES-MCCFR (3 seeds) | 1.9e-02 | 500,000 | not reached | not reached |
| ES-MCCFR, linear weights (3 seeds) | 1.8e-02 | 500,000 | not reached | not reached |

All converged strategies give Player 1 a game value of about -0.0856 chips/hand.
"Nodes touched" counts every game-tree node visited (an alternating iteration is two
traversals), so it is a fair measure of computation across full-traversal and sampling methods.

![Leduc convergence](results/week2_leduc_convergence.png)

**Findings**
- DCFR and CFR+ are roughly 3-4 orders of magnitude less exploitable than vanilla CFR after
  the same number of iterations; Linear CFR helps only modestly here.
- Alternating updates alone make vanilla CFR about 6x less exploitable at 20,000 iterations.
- On a game this small, full-traversal CFR+/DCFR beat external-sampling MCCFR by node count.
  Sampling pays off only when the tree is too large to traverse (full Hold'em), which is why
  Deep CFR (Week 3) is built on external-sampling traversals.

**Validation**
- The Leduc implementation matches OpenSpiel: uniform-policy exploitability is identical
  (2.3736111...) and alternating vanilla CFR matches OpenSpiel's `CFRSolver` to 1e-9
  (`tests/test_week2.py`).
- Hand-computed payoffs for fold, showdown, pair-vs-high-card, and raise-cap cases.
- On Kuhn, the tree solver reproduces the Week 1 solver exactly once Week 1's strategies
  are frozen per iteration (Week 1 refreshes them after every deal, a slightly different
  but equally valid ordering).
- Note: CFR+ here is not bit-identical to OpenSpiel's (5.07e-3 vs 4.96e-3 at 200 iterations)
  because of small differences in how the linear average is accumulated.

## Week 3 results (Deep CFR on Leduc)

Deep CFR follows Algorithm 1 of the monograph: external-sampling traversals, one advantage
network per player trained on a reservoir buffer of sampled regrets (weight t), and one
strategy network trained on a reservoir buffer of the opponent's strategies (weight t).
The networks see hand-built features (own card, public card, betting history, player), not
table indices, so they must generalise across information sets. Strategies for all 288
information sets are computed in one batched forward pass per traversal phase.

Main configuration: 3-layer MLP (width 64), K = 1000 traversals per player per iteration,
T = 120 iterations, advantage networks warm-started, 300 Adam steps (batch 1024, cosine
learning-rate decay) per iteration, buffers 400k (advantage) and 1M (strategy).

| Method | Exploitability at about 5.0e6 nodes touched |
|---|---|
| **Deep CFR** (3 seeds, median) | **0.180** (range 0.147 - 0.203) |
| Perfect function approximator, same sampling (reference) | 0.050 |
| Tabular ES-MCCFR, linear weights (3 seeds) | 0.037 - 0.046 |
| Tabular CFR+ (full traversal) | 0.0032 |
| Tabular DCFR (full traversal) | 0.0014 |
| Uniform random policy | 2.37 |

![Deep CFR on Leduc](results/week3_deepcfr.png)

**Ablations** (single seed, T = 40, same seed as the main run; main run at T = 40: 0.237):

| Variant | Exploitability | Nodes touched |
|---|---|---|
| Retrain advantage networks from scratch each iteration (300 steps) | 0.565 | 1.6e6 |
| Small buffers (20k / 60k) | 0.373 | 1.7e6 |
| K = 250 traversals per iteration | 0.287 | 4.1e5 |
| LayerNorm residual network (monograph Fig. 4) | 0.272 | 1.7e6 |
| Main configuration | 0.237 | 1.6e6 |
| 1000 SGD steps per iteration | 0.148 | 1.6e6 |

**Findings**
- Deep CFR learns a strategy about 13x less exploitable than uniform play (2.37 to 0.18) but
  plateaus well above the tabular solvers on a game small enough to solve exactly.
- Replacing both networks by the exact weighted mean of the same samples (the "perfect
  approximator") reaches 0.05 with identical sampling, so most of the remaining gap
  is function-approximation error (about 3.5x), not sampling noise.
- The approximation error is mostly an optimisation-budget effect: training from scratch
  for 300 steps per iteration is far worse than warm starting, and more steps per iteration
  help substantially. A cheap run with a fixed compute budget will not match a large-scale one.
- Smaller buffers hurt, and the residual architecture gave no clear gain at this scale.
- With only one seed per ablation, differences smaller than about 30% (the spread across
  main-run seeds) should not be over-interpreted.
- For a game this small, tabular methods are strictly better. Deep CFR's value is that it
  does not need a table, which is what makes games with 10^161 states approachable.

## Week 4 results (duplicate-deal tournament)

Deep CFR (3 seeds) and the CFR+ equilibrium play 40,000 hands each against four rule-based
opponents (Random, Always-Call, Always-Raise, tight-aggressive) and against each other.
Every hand is played twice with seats and cards swapped (duplicate deals). Because Leduc is
small, the **exact** value of every matchup is also computed from the game tree, which
gives ground truth for the sampled results.

| Hero | Exploitability | vs Random | vs Always-Call | vs Always-Raise | vs TAG | vs CFR+ |
|---|---|---|---|---|---|---|
| Deep CFR (seed 0) | 0.203 | +0.793 ± 0.035 | +0.700 ± 0.020 | +0.484 ± 0.050 | +0.097 ± 0.025 | -0.053 ± 0.022 |
| Deep CFR (seed 1) | 0.18 | +0.783 ± 0.034 | +0.622 ± 0.020 | +0.715 ± 0.049 | +0.111 ± 0.024 | -0.035 ± 0.022 |
| Deep CFR (seed 2) | 0.147 | +0.763 ± 0.034 | +0.713 ± 0.019 | +0.500 ± 0.050 | +0.120 ± 0.024 | -0.051 ± 0.022 |
| CFR+ | 3.24e-05 | +0.702 ± 0.035 | +0.641 ± 0.020 | +0.313 ± 0.051 | +0.123 ± 0.022 | n/a |

Chips per hand (ante = 1 chip), 40,000 hands per cell, 95% CI.
Sampled result inside its own 95% CI of the exact value: 18/19 matches (about 95% expected).
Variance reduction from duplicate deals: 34% - 71% (median 60%).

![Tournament](results/week4_tournament.png)

**Findings**
- Deep CFR beats all four rule-based opponents by margins well outside the confidence
  intervals, and is close to the exact equilibrium on three of them (Random, Always-Call, TAG).
- Against the CFR+ equilibrium, Deep CFR loses 0.045 to 0.052 chips/hand (exact values).
  That is far smaller than its exploitability (0.15 - 0.20), which is the loss against a
  *best-responding* opponent; CFR+ does not best-respond, it just plays near-equilibrium.
- Deep CFR wins more than CFR+ against Always-Raise (up to +0.73 vs +0.33): a less
  equilibrium-like policy can exploit a very exploitable opponent harder, at the cost of
  being more exploitable itself. This varies a lot across seeds.
- The arena is validated against exact values: the sampled estimate falls inside its 95% CI of
  the exact value in 18 of 19 matches (about 95% expected).
- Duplicate deals reduced variance by 34% - 71% (median 60%), measured from the paired data.
  This is a measured range, not a guaranteed constant; it depends on the opponents.
- Units: chips per hand with an ante of 1 chip (not big blinds per 100 hands).

## How it works

- **Information set** = own card + public betting history (e.g. `Qpb`).
- **CFR** accumulates counterfactual regret per information set, plays by regret
  matching, and returns the reach-weighted *average* strategy.
- **Exploitability** is computed exactly: a best response is found by grouping deals
  by the best-responder's own card (its information set), and
  `eps = 1/2 [u1(BR1, s2) + u2(s1, BR2)]`.
- The evaluator is validated against the analytic equilibrium family before CFR is trusted.

## Layout

```
src/kuhn_cfr.py      Week 1: standalone Kuhn CFR, best response, exploitability
src/games.py         Kuhn and Leduc behind one OpenSpiel-like interface
src/tree.py          compiles a game to flat arrays; policy evaluation, exact best response
src/cfr.py           CFR, CFR+, Linear CFR, DCFR on the compiled tree
src/mccfr.py         external-sampling MCCFR on the state interface
src/run_week2.py     Week 2 experiments, plot, summary table
src/deepcfr.py       Deep CFR: features, reservoir buffers, networks, training, perfect-approximator reference
src/run_week3.py     Week 3 experiments, ablations, plot (also saves the final policies)
src/baselines.py     rule-based opponents as policies, PolicyAgent
src/arena.py         duplicate-deal matches with CIs, exact matchup values
src/run_week4.py     tournament, summary table, figure
tests/               Week 1 and Week 2 tests
results/             plots; results/week2 and results/week3 hold the raw runs (JSON)
docs/                monograph corrections and references.bib
```

## References

- Zinkevich et al., *Regret Minimization in Games with Incomplete Information*, NIPS 2007.
- Kuhn, *A Simplified Two-Person Poker*, 1950.
- Brown et al., *Deep Counterfactual Regret Minimization*, ICML 2019.

## Acknowledgements

- Game and solver implementations were validated against [OpenSpiel](https://github.com/google-deepmind/open_spiel).
- The baseline-opponent set and duplicate-deal arena design were adapted from an independent
  implementation of this project (the game and exact-exploitability code in that version agreed
  with this one to 12 digits).

## Authors

- Designed, implemented, and documented by **Dhulipalla Naga Anirudh** and **Shourya Jhawar**,covering every layer from extensive-form game engines and      Best, Response oracles to PyTorch Deep CFR ablations and formal convergence proofs.
