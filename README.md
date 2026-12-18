# Regret & Raise

**Self-play poker AI, from exact tabular equilibria to neural regret minimization.**

An undergraduate research and engineering project exploring how agents learn mixed strategies in two-player, zero-sum imperfect-information games. Regret & Raise implements Counterfactual Regret Minimization (CFR), its modern variants, and Deep CFR on Kuhn Poker and Leduc Hold'em, with exact best-response evaluation and a variance-reduced tournament.

Developed by **Dhulipalla Naga Anirudh** and **Shourya Jhawar**, second-year undergraduate students at **Plaksha University**.

## Highlights

| Benchmark | Key result |
|---|---|
| Kuhn Poker | CFR reaches exploitability of 6.3 × 10⁻⁴ chips/hand; learned value matches −1/18 |
| Leduc Hold'em | CFR+ and DCFR reach exploitability of approximately 10⁻⁶ |
| Deep CFR | Median exploitability of 0.180 across three seeds, versus 2.37 for uniform play |
| Week 4 tournament | All three neural policies beat all four rule-based opponents; 19 sampled matchups, 760,000 hands |
| Evaluation | 18/19 exact matchup values fall within the sampled 95% CIs; median duplicate-deal variance reduction of 60% |

These are the recorded experiments in this repository, not claims of performance on full-scale Texas Hold'em.

## Quick start

Clone the repository and run commands from its root.

```bash
git clone https://github.com/D3ANI0/Regret-Raise.git
cd Regret-Raise
python -m venv .venv
```

Activate the virtual environment:

- macOS/Linux (Bash): `source .venv/bin/activate`
- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- Windows (Command Prompt): `.venv\Scripts\activate.bat`

```bash
python -m pip install -r requirements.txt
python -m pytest
python src/run_week4.py
```

The repository includes the three trained Week 3 flat-policy files, so the standard Week 4 tournament can run without retraining Deep CFR. The optional OpenSpiel cross-check activates if `open_spiel` is installed.

## Project roadmap

| Week | Milestone | Status |
|---|---|---|
| 1 | Kuhn Poker, vanilla CFR, exact best response and analytic equilibrium checks | Complete |
| 2 | Leduc Hold'em; CFR+, Linear CFR, DCFR and external-sampling MCCFR | Complete |
| 3 | Deep CFR, advantage and strategy networks, reservoirs and ablations | Complete |
| 4 | Exact and duplicate-deal evaluation against baseline agents | Complete |

## Reproduce the experiments

**Week 4 — tournament.** The default configuration runs 20,000 duplicate pairs (40,000 hands) per matchup, fits the CFR+ reference for 3,000 iterations, and writes a JSON record, Markdown summary and PNG figure.

```bash
python src/run_week4.py
python src/run_week4.py --deals 100 --cfr-iters 100 --out-dir results/smoke
```

The second command is a quick smoke run and writes into a separate directory; its output is not comparable to the published benchmark. If the policies are unavailable, regenerate them using the Week 3 commands below.

**Week 1 — analytic benchmark.**

```bash
python src/kuhn_cfr.py
```

**Week 2 — tabular solver benchmark.** Run each full-tree solver for 20,000 iterations and each external-sampling variant for 500,000 iterations across seeds 0–2:

```bash
python src/run_week2.py run cfr_sim 20000
python src/run_week2.py run cfr_alt 20000
python src/run_week2.py run cfr_plus 20000
python src/run_week2.py run lcfr 20000
python src/run_week2.py run dcfr 20000
python src/run_week2.py run mccfr 500000 0
python src/run_week2.py run mccfr 500000 1
python src/run_week2.py run mccfr 500000 2
python src/run_week2.py run mccfr_linear 500000 0
python src/run_week2.py run mccfr_linear 500000 1
python src/run_week2.py run mccfr_linear 500000 2
python src/run_week2.py plot
```

**Week 3 — neural training and ablations.** Each main run saves its final policy; the three main seeds are used in Week 4.

```bash
python src/run_week3.py run deepcfr 0
python src/run_week3.py run deepcfr 1
python src/run_week3.py run deepcfr 2
python src/run_week3.py run oracle 0
python src/run_week3.py run abl_scratch 0
python src/run_week3.py run abl_k250 0
python src/run_week3.py run abl_buf20k 0
python src/run_week3.py run abl_res 0
python src/run_week3.py run abl_steps1000 0
python src/run_week3.py plot
```

Actual runtime and neural results can vary with hardware and dependency versions. The requirements list intentionally does not pin undocumented versions.

## Week 4 results — duplicate-deal tournament

The tournament evaluates whether neural policies that are still exploitable can nevertheless beat fixed opponents. Each Deep CFR seed plays four rule-based baselines and a near-equilibrium CFR+ policy. CFR+ also plays the four baselines. Exact seat-averaged values cover every pairing of the eight agents.

### Match protocol

For each of 20,000 sampled deals, the two agents play once in each seat using the same three cards. Let $X_k$ and $Y_k$ denote the hero's payoff in the two games. The pair score is $D_k=(X_k+Y_k)/2$. Report the mean of the 20,000 pair scores, with a normal-approximation 95% confidence interval using their sample standard deviation: $\\bar D \\pm 1.96s_D/\\sqrt{20000}$.

This accounts for the within-deal dependence instead of treating the 40,000 hands as independent. Negative covariance between the paired outcomes can reduce variance; the reduction is measured, not assumed.

### Recorded results

| Hero | Exploitability | vs Random | vs Always-Call | vs Always-Raise | vs TAG | vs CFR+ |
|---|---|---|---|---|---|---|
| Deep CFR (seed 0) | 0.203 | +0.793 ± 0.035 | +0.700 ± 0.020 | +0.484 ± 0.050 | +0.097 ± 0.025 | -0.053 ± 0.022 |
| Deep CFR (seed 1) | 0.18 | +0.783 ± 0.034 | +0.622 ± 0.020 | +0.715 ± 0.049 | +0.111 ± 0.024 | -0.035 ± 0.022 |
| Deep CFR (seed 2) | 0.147 | +0.763 ± 0.034 | +0.713 ± 0.019 | +0.500 ± 0.050 | +0.120 ± 0.024 | -0.051 ± 0.022 |
| CFR+ | 3.24e-05 | +0.702 ± 0.035 | +0.641 ± 0.020 | +0.313 ± 0.051 | +0.123 ± 0.022 | n/a |

Values are **chips per hand** (ante = 1 chip); each matchup cell reports the sampled mean ± 95% CI half-width. Exploitability is computed exactly for the two-seat policy profile. CFR+ is evaluated at 3,000 iterations in Week 4, not the 20,000-iteration checkpoint in Week 2.

![Duplicate-deal tournament and exact matchup matrix](results/week4_tournament.png)

- **Practical strength:** every neural seed beats Random, Always-Call, Always-Raise and TAG; all 12 observed confidence intervals exclude zero.
- **Equilibrium strength:** all neural seeds lose to near-equilibrium CFR+. Exact losses are 0.045–0.052 chips/hand, smaller than their 0.147–0.203 exploitability because CFR+ is not a best response to each neural policy.
- **Exploitation vs. robustness:** against Always-Raise, Deep CFR seed 1 earns +0.725 chips/hand in exact evaluation, versus +0.335 for CFR+. Stronger exploitation of a fixed weak opponent does not imply lower exploitability.
- **Statistical check:** exact values fall within 18/19 sampled 95% intervals (94.7%). This is consistent with the nominal coverage, not a formal proof of calibration.
- **Variance reduction:** measured improvement spans 34–71% (median 60%) relative to the variance of two independent seat assignments.

See the [raw tournament record](results/week4/tournament.json) and [summary table](results/week4_summary.md). In the archived heatmap, labels `DCFR s0`–`DCFR s2` refer to **Deep CFR**, not Discounted CFR; regenerating the figure with the updated runner corrects those labels.

## How the system works

1. **Game model:** Kuhn (3 cards, 12 information sets) and Leduc (6 cards, 288 rank-abstracted information sets) expose a common state interface. An information set groups all histories indistinguishable to the current player.
2. **Tabular CFR:** propagate utility and reach probabilities through the compiled tree, accumulate counterfactual regrets, and choose actions via regret matching. Return reach-weighted average strategies rather than the last iterate.
3. **External sampling:** sample chance and opponent actions while exploring all legal traverser actions, replacing full-tree sweeps with sampled regret estimates.
4. **Deep CFR:** train one advantage network per player on iteration-weighted sampled regrets and a final strategy network on sampled action distributions. Reservoir buffers retain a representative sample stream; legal-action masks prevent invalid decisions.
5. **Evaluation:** compute exact best responses constrained to information sets, not hidden cards. In the two-player zero-sum games, exploitability is half the sum of both best-response payoffs:

   $$\\epsilon(\\sigma)=\\tfrac12\\left[u_0(BR_0,\\sigma_1)+u_1(\\sigma_0,BR_1)\\right].$$

   Lower is better; zero corresponds to a Nash equilibrium. Head-to-head results instead measure performance against specific fixed policies.

```
Game states → compiled tree / sampled traversals → regret updates
                                              → advantage & strategy networks
                                              → saved policy
                                              → exact evaluation + duplicate-deal arena
```

## Week 1 results (Kuhn Poker, 100,000 iterations)

| Check | Result | Theory |
|-------|--------|--------|
| Game value for the first player (seat 0) | -0.05555 | -1/18 = -0.05556 |
| Exploitability (average strategy) | 6.3e-4 chips/hand | 0 at equilibrium (target < 0.005) |
| Log-log slope, average strategy (T >= 100) | -0.52 | O(T^-1/2) upper bound on average regret |
| Log-log slope, last iterate | 0.02 | no convergence guarantee |
| King bet vs 3 x Jack bluff | 0.663 vs 0.660 | bK = 3 bJ |
| Queen call after check-bet | 0.555 vs 0.553 | alpha + 1/3 |
| Player 2 Jack bluff / Queen call | 0.332 / 0.336 | 1/3 each |

The 1:3 ratio between Jack bluff and King value-bet probabilities and the game value emerge from self-play without being
hard-coded. The exact bluff frequency alpha is not unique (Kuhn has a one-parameter
family of equilibria for Player 1, alpha in [0, 1/3]); the ratios and the value are.

![CFR convergence on Kuhn Poker](results/kuhn_cfr_convergence.png)

The *average* strategy converges at roughly the theoretical T^(-1/2) rate, while the
*last iterate* in this run keeps oscillating at about 0.2 chips/hand. This is why CFR returns the
reach-weighted average strategy, not the final one.

## Week 2 results (Leduc Hold'em)

Leduc: 6 cards, ante 1, bet sizes 2 / 4, at most 2 raises per round, 288 information
sets (suits abstracted). Every solver runs on the same game interface; the tabular
solvers run on a compiled game tree for vectorized traversal.

| Algorithm | Final exploitability | Iterations | Nodes to reach 1e-2 | Nodes to reach 1e-3 |
|---|---|---|---|---|
| CFR (simultaneous) | 6.8e-03 | 20,000 | 1.1e+08 | not reached |
| CFR (alternating) | 1.2e-03 | 20,000 | 2.4e+07 | not reached |
| CFR+ | 2.5e-06 | 20,000 | 2.6e+06 | 8.9e+06 |
| Linear CFR | 6.8e-04 | 20,000 | 7.0e+06 | 2.3e+08 |
| DCFR (1.5, 0, 2) | 3.0e-06 | 20,000 | 2.0e+06 | 6.4e+06 |
| ES-MCCFR (3 seeds) | 1.9e-02 | 500,000 | not reached | not reached |
| ES-MCCFR, linear weights (3 seeds) | 1.8e-02 | 500,000 | not reached | not reached |

The strongest tabular solvers approach a first-player value of -0.0856 chips/hand.
"Nodes touched" counts every game-tree node visited (an alternating iteration is two
traversals), providing a shared measure of game-tree work (not wall-clock time).

![Leduc convergence](results/week2_leduc_convergence.png)

**Findings**
- DCFR and CFR+ are roughly 3-4 orders of magnitude less exploitable than vanilla CFR after
  the same number of iterations; Linear CFR helps only modestly here.
- Alternating updates alone make vanilla CFR about 6x less exploitable at 20,000 iterations.
- On a game this small, full-traversal CFR+/DCFR beat external-sampling MCCFR by node count.
  Sampling becomes attractive as the game tree grows, which is why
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

Main configuration: 3-linear-layer MLP (two hidden layers of width 64), K = 1000 traversals per player per iteration,
T = 120 iterations, advantage networks warm-started, 300 Adam steps (batch 1024, cosine
learning-rate decay) per iteration, buffers 400k per player (advantage) and 1M (strategy). The strategy network is fit for 1,500 Adam steps at each evaluation checkpoint.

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
| 1,000 Adam steps per iteration | 0.148 | 1.6e6 |

**Findings**
- Deep CFR learns a strategy about 13x less exploitable than uniform play (2.37 to 0.18) but
  plateaus well above the tabular solvers on a game small enough to solve exactly.
- Replacing both networks by the exact weighted mean of the same samples (the "perfect
  approximator") reaches 0.05 under the same sampling design and similar node budget, suggesting function approximation
  contributes substantially to the remaining gap (about 3.6x). The trajectories need not be identical.
- The ablations suggest optimization budget is important: training from scratch
  for 300 steps per iteration is far worse than warm starting, and more steps per iteration
  help substantially. A cheap run with a fixed compute budget will not match a large-scale one.
- Smaller buffers hurt, and the residual architecture gave no clear gain at this scale.
- With only one seed per ablation, differences smaller than about 30% (the spread across
  main-run seeds) should not be over-interpreted.
- For these Leduc runs, full-tree tabular solvers produce the least exploitable policies.
  Deep CFR motivates scaling through neural approximation; this implementation still enumerates
  Leduc information sets for batched evaluation. No full Hold'em result is claimed.

Tree-node counts exclude neural optimization, strategy-network fitting, and evaluation work; they are not a comparison of total training time or compute. All ablations use a single seed.

## Repository structure

| Path | Purpose |
|---|---|
| `src/kuhn_cfr.py` | Week 1 standalone Kuhn CFR and analytic validation |
| `src/games.py`, `src/tree.py` | Shared game models, compiled tree, exact evaluation |
| `src/cfr.py`, `src/mccfr.py` | Tabular CFR variants and external sampling |
| `src/run_week2.py` | Tabular experiments and figures |
| `src/deepcfr.py`, `src/run_week3.py` | Neural training, ablations, policy export |
| `src/baselines.py`, `src/arena.py`, `src/run_week4.py` | Baseline agents, paired matches and tournament CLI |
| `tests/` | Tests across all four weeks |
| `results/` | Archived numerical results, tables, plots and trained policies |

## Validation and limitations

The test suite checks known Kuhn equilibria, Leduc payouts and legal actions, agreement with OpenSpiel (optional), solver convergence, reservoir sampling, legal-action masking, and the agreement between sampled and exact seat-averaged matchup values.

This is a research implementation for small benchmarks, not a production poker bot. The neural model does not match the tabular equilibrium on Leduc; the feature encoding and exact evaluator are tailored to these small games. A natural next step is scaling to a larger imperfect-information game with a representation and evaluation protocol that do not require enumerating its entire game tree. No larger-game result is included here.

## Authors

**Dhulipalla Naga Anirudh** and **Shourya Jhawar**  
Second-year undergraduate students, Plaksha University

Regret & Raise was created as an undergraduate project investigating game theory, self-play learning, neural function approximation, and statistically rigorous evaluation of imperfect-information agents.

## References

- Kuhn, H. W. (1950). *A Simplified Two-Person Poker.*
- Zinkevich, M., Johanson, M., Bowling, M., & Piccione, C. (2007). *Regret Minimization in Games with Incomplete Information.* NIPS.
- Lanctot, M., Waugh, K., Zinkevich, M., & Bowling, M. (2009). *Monte Carlo Sampling for Regret Minimization in Extensive Games.* NIPS.
- Tammelin, O. (2014). *Solving Large Imperfect Information Games Using CFR+.*
- Brown, N., & Sandholm, T. (2019). *Solving Imperfect-Information Games via Discounted Regret Minimization.* AAAI.
- Brown, N., Lerer, A., Gross, S., & Sandholm, T. (2019). *Deep Counterfactual Regret Minimization.* ICML.

## Acknowledgements

- Game and solver implementations were cross-validated against [OpenSpiel](https://github.com/google-deepmind/open_spiel).
- The baseline opponent set and duplicate-deal arena design were adapted from an independent implementation of this project (the game and exact-exploitability code in that version agreed with this one to 12 digits).
