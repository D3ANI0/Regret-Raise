# Regret & Raise

**Self-play poker AI, from exact tabular equilibria to neural regret minimization.**

An undergraduate research and engineering project exploring how agents learn mixed strategies in two-player, zero-sum imperfect-information games. Regret & Raise implements Counterfactual Regret Minimization (CFR), its modern variants, and Deep CFR on Kuhn Poker and Leduc Hold'em, with exact best-response evaluation and a variance-reduced tournament, then studies **restricted heads-up Texas Hold’em** with a 52-card deck. The final extension trains a neural policy on equity buckets and tests how much a responder can earn by retaining its real cards and updating its estimate of the opponent’s hand.

Developed by **Dhulipalla Naga Anirudh** and **Shourya Jhawar**, second-year undergraduate students at **Plaksha University**.

## Highlights

| Benchmark | Key result |
|---|---|
| Kuhn Poker | CFR reaches exploitability of 6.3 × 10⁻⁴ chips/hand; learned value matches −1/18 |
| Leduc Hold'em | CFR+ and DCFR reach exploitability of approximately 10⁻⁶ |
| Deep CFR | Median exploitability of 0.180 across three seeds, versus 2.37 for uniform play |
| Week 4 tournament | All three neural policies beat all four rule-based opponents; 19 sampled matchups, 760,000 hands |
| Restricted Hold’em | DCFR +92.35 bb/100 vs Random and +3.27 vs TAG across 48,000 held-out deal pairs; live-card validation on 6,000 pairs per opponent |
| Evaluation | 18/19 exact matchup values fall within the sampled 95% CIs; median duplicate-deal variance reduction of 60% |
| Week 6 · Hold’em pilot | The same local responder earned +39.16 bb/100 against a small neural policy and −0.88 bb/100 against archived DCFR across 2,048 duplicate pairs per target. Independent JavaScript run. |

These are the recorded experiments in this repository, not claims of performance on full-scale Texas Hold'em.

## Project roadmap

| Week | Milestone | Status |
|---|---|---|
| 1 | Kuhn Poker, vanilla CFR, exact best response and analytic equilibrium checks | Complete |
| 2 | Leduc Hold'em; CFR+, Linear CFR, DCFR and external-sampling MCCFR | Complete |
| 3 | Deep CFR, advantage and strategy networks, reservoirs and ablations | Complete |
| 4 | Exact and duplicate-deal evaluation against baseline agents | Complete |
| 5 | Restricted 52-card Hold’em: equity buckets, vector CFR, held-out evaluation, playable Python agent | Complete |
| 6 | [Deep CFR on equity buckets and a card-aware local best response](extension/README.md) | JavaScript pilot complete · Python verification complete |

**Results by week**  ·  [1. Kuhn](#week-1)  ·  [2. Leduc](#week-2)  ·  [3. Deep CFR](#week-3)  ·  [4. Tournament](#week-4)  ·  [5. Hold’em](#week-5)  ·  [6. Card-aware response](#week-6)

## Research documents

| Coverage | Read | Source |
|---|---|---|
| Weeks 1–5 · Poker fundamentals, solver comparisons, tournaments and restricted Hold’em | [Research monograph](docs/Regret_and_Raise_Extended.pdf) | [LaTeX project and figures](docs/Regret_and_Raise_Extended_LaTeX.zip) |
| Week 6 · Neural Hold’em, Bayesian range updates and local best response | [Four-page supplement](extension/docs/Week_6.pdf) | [Standalone LaTeX chapter](extension/docs/Week_6.tex) |

## Interactive offline demo

**[Offline poker lab (offline-demo/)](offline-demo/)** — the full self-contained browser demo, including the playable table, Leduc coach, and both tournament arenas.

Clone or download the repository, then open `offline-demo/index.html` in a browser. No backend or model-training step is required. For reliable local video playback, you may also serve it with Python:

```bash
python -m http.server 8000 --directory offline-demo
```

Open http://localhost:8000 after starting the server.

| Page | What it demonstrates |
|---|---|
| [Poker lab](offline-demo/index.html) | Play Kuhn, Leduc and restricted Texas Hold’em against available policies; inspect action distributions after a hand. |
| [Leduc coach](offline-demo/leduc-coach.html) | Play both seats and compare against learned equilibrium and neural policies. |
| [Week 4 Leduc arena](offline-demo/arena.html) | Run seeded duplicate-deal tournaments and review archived exact values and confidence intervals. |
| [Restricted Hold’em arena](offline-demo/holdem-arena.html) | Compare browser benchmark policies and the Week 5 research archive, including CFR, CFR+ and DCFR on 48,000 held-out pairs. |

The browser benchmark policies are distinct from the Week 5 research archive. The archive includes the same recorded tournament JSON as the Python experiments and integrates over policy actions for the held-out deals. Its response scores are feasible-response diagnostics, not certified exploitability.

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
python src/verify_holdem.py          # verify the archived Hold’em results (NumPy only)
```

The repository includes the three trained Week 3 flat-policy files, so the standard Week 4 tournament can run without retraining Deep CFR. The optional OpenSpiel cross-check activates if `open_spiel` is installed.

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

<a id="week-1"></a>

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

<a id="week-2"></a>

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

<a id="week-3"></a>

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

<a id="week-4"></a>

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

<a id="week-5"></a>

## Week 5 results — restricted Hold’em with a full deck and capped betting

**Model.** Heads-up, 52 cards (two private cards each, five community cards), blinds 1/2 chips; SB acts first preflop, can fold, limp or raise to 4; after a limp BB checks or raises to 4. A raise can only be called or folded. BB acts first postflop, with a single fixed bet of 2/4/4 chips on flop/turn/river and no re-raises; no rake, stack-size decisions or all-in mechanics. Showdown is best five of seven. Terminal utility is net chips, zero sum.

**Abstraction and learning.** 169 starting-hand classes (13 pairs, 78 suited, 78 offsuit); preflop class equity estimated with 20,000 Monte Carlo rollouts/class, postflop with 250 rollouts against a uniform opponent and random completion (tie = ½). Ten street-specific buckets from training equity quantiles; current bucket + public betting history determines the policy row. There are 160 betting decisions (4/12/36/108 by street), 81 fold and 81 showdown leaves, 1,600 bucket rows, and a legal-action-masked (160,10,3) strategy table. Empty rows use uniform legal play. The abstraction is imperfect recall: prior buckets are discarded. CFR-style regret aggregation is heuristic in this abstraction, so perfect-recall convergence and exact-BR theorems must not be extended here.

**Experiment design.** Three independent 24,000-deal pools (seeds 100/200/300); training uses all train deals on each alternating iteration, with vanilla CFR, CFR+ and DCFR (α=1.5, β=0, γ=2), each 600 iterations. Policy files are final T=600; archived logarithmic checkpoints end at T=599. The held-out pools use the same train quantile cut points. The full betting tree is evaluated for every deal using NumPy, integrating action randomness rather than sampling it. DCFR is the default exported agent.

### Held-out results

Each cell is seat-averaged expected payoff from 48,000 paired deals (96,000 seat evaluations), in big blinds per 100 hands: 50 × chips/hand; 95% normal intervals use the independent pair scores. These are expected-payoff evaluations, not 96,000 independently simulated hands.

| Hero | Random | Always-Call | Always-Raise | TAG | CFR+ | CFR |
|---|---:|---:|---:|---:|---:|---:|
| DCFR | +92.35 ± 0.50 | +54.64 ± 1.04 | +17.24 ± 1.77 | +3.27 ± 1.14 | +0.02 ± 0.05 | +0.26 ± 0.14 |
| CFR+ | +92.69 ± 0.49 | +50.82 ± 0.97 | +17.37 ± 1.77 | +2.95 ± 1.15 | — | +0.25 ± 0.14 |
| CFR | +92.35 ± 0.50 | +59.77 ± 1.09 | +17.18 ± 1.72 | +3.79 ± 1.13 | -0.25 ± 0.14 | — |

All three solvers outperform the four fixed baselines (all 12 baseline intervals exclude zero). DCFR vs CFR+ is not resolved by this interval. TAG raises/bets with buckets 6–9, calls facing a wager with buckets 3–9, and folds weaker hands when folding is legal. Random is uniform over legal actions. Median paired variance reduction is 78.5% (range 61.6–99.97%, versus independent-seat expected scores).

| Policy | Train response proxy | Combined held-out fitted/scored proxy | Cross-fit test → test2 | Cross-fit test2 → test |
|---|---:|---:|---:|---:|
| DCFR | 0.01024 | 0.05742 | -0.00878 | +0.01095 |
| CFR+ | 0.00918 | 0.05652 | +0.00634 | +0.01349 |
| CFR | 0.02927 | 0.05466 | -0.00963 | +0.02065 |

The legacy JSON key `exploitability` stores the mean of two backward-greedy bucket-response payoffs, in chips/hand. Because earlier buckets are forgotten, the recursion need not find a globally optimal response even on the finite pool. Fitting and scoring on the same deals can inflate the response score; cross-fitting scores the fitted tables on an independent pool and can be negative due to noise. **Neither number certifies Nash equilibrium or full Hold’em exploitability.** Cross-fit scores are an evaluation of feasible responses, not an unbiased estimate of an optimal response. No claim of human or full-game superiority is made.

![Archived restricted Hold’em results](results/holdem_results.png)
The archived image uses the original “abstract-game exploitability” label; read it as the response proxy defined above. New plots produced by the runner use the corrected label.

![DCFR action probabilities by bucket and public history](results/holdem_strategy.png)
The strategy visualization is conditional on a specific public history, not an aggregate over all hands. It shows aggressive preflop play and mixed postflop action probabilities; low-bucket betting is not proof of equilibrium bluffing.

### Independent card-level execution

The separately implemented rules engine plays actual deals and estimates visible-card equity live (250 rollouts, one estimate per street, with action sampling). The four archived experiments use 6,000 fresh duplicate pairs each, or 48,000 sampled hands total.

| Opponent | Live cards (bb/100 ± 95% CI) | Pool expectation (bb/100 ± 95% CI) |
|---|---:|---:|
| Random | +93.48 ± 4.37 | +92.35 ± 0.50 |
| Always-Call | +54.47 ± 3.78 | +54.64 ± 1.04 |
| Always-Raise | +15.89 ± 5.62 | +17.24 ± 1.77 |
| TAG | +4.96 ± 3.62 | +3.27 ± 1.14 |

The live-card estimates are consistent with the held-out pool results at the reported precision. This tests the policy execution pathway, not optimality against card-aware opponents.

### Run Week 5

```bash
python src/verify_holdem.py
python src/run_holdem.py tournament
python src/run_holdem.py plot
python src/holdem_agent.py export
```

The shipped pools and models allow verification without retraining. To regenerate the Week 5 experiments (overwrites the corresponding Hold’em archives; back them up first):

```bash
python src/run_holdem.py pool train 24000
python src/run_holdem.py pool test 24000
python src/run_holdem.py pool test2 24000
python src/run_holdem.py train cfr 600
python src/run_holdem.py train cfr+ 600
python src/run_holdem.py train dcfr 600
python src/run_holdem.py tournament
python src/run_holdem.py plot
python src/run_holdem.py endtoend 6000
python src/holdem_agent.py export
```

Use a Python interpreter with NumPy installed:

```python
import sys
sys.path.insert(0, "src")
from holdem_agent import HoldemAgent
agent = HoldemAgent.load(seed=0)
print(agent.action_probs(hole=[51, 47], board=[], history=""))
```

Card IDs are 0–51 (rank = ID // 4, deuce=0, ace=12; suit = ID % 4). Actions: 0 fold, 1 call/check, 2 raise/bet. Histories use f/c/r/k/b and slash-separated streets. See [the player API](src/holdem_agent.py). The [offline poker lab](offline-demo/index.html) supports restricted Hold’em archive policies.

### Verification and research scope

`src/verify_holdem.py` recomputes all saved pool matchup statistics, validates legal distributions, checks unique legal deals and showdown outcomes, and compares 1,200 deterministic card-engine executions with vectorized payoffs. The pytest suite has additional evaluator, abstraction and solver tests; optional Treys, OpenSpiel, Node.js and Playwright checks depend on installation. The archived 600-iteration training and 6,000-pair live games were not retrained/replayed for this documentation audit. A fixed redraw edge case and explicit final logging checkpoint improve future runs; original saved results remain unchanged.

<a id="week-6"></a>

## Week 6 results — neural Hold’em and a card-aware local best response

[Week 6 guide](extension/README.md) · [Mathematical supplement](extension/docs/Week_6.pdf) · [Pilot results](extension/results/holdem_pilot/README.md)

The [trainer](extension/src/holdem_deep.py) and [response evaluator](extension/src/holdem_lbr.py) reuse the Week 5 engine in `src/` and archived data in `results/holdem/`. The [path helper](extension/src/week6_paths.py) locates both from the extension folder. Run all commands from the repository root.

How much does a target give up against an opponent who keeps its own hole cards and the public board? At every decision, the responder samples compatible hands, updates their probabilities using the target’s past actions and compares legal moves under a check-down assumption. The reported score uses realized returns. Neither the target’s private cards nor future board cards enter the decision.

### Independent JavaScript pilot

The pilot used two 32-unit hidden layers, 10 training iterations and 250 traversals per seat per iteration. The responder used 24 particles and 12 equity rollouts. Both policies faced the same deals. Each pair consisted of one hand in each seat.

The local best response earned **40.04 more big blinds per 100 hands** against the small neural policy than against archived DCFR on the same 2,048 duplicate deals. The paired 95% interval for that difference was **+29.24 to +50.84 bb/100**.

![Responder payoffs and paired difference with approximate 95% confidence intervals](extension/results/holdem_pilot/response.svg)

| Target | Responder bb/100 | Approx. 95% interval | Decisions | Mean effective sample size out of 24 |
|---|---:|---:|---:|---:|
| Archived DCFR | −0.88 | [−8.43, +6.67] | 14,194 | 16.40 |
| Neural pilot | +39.16 | [+31.10, +47.22] | 10,547 | 19.37 |

The responder profited against this neural policy. The interval against DCFR includes zero, so the experiment leaves its vulnerability unresolved. A local response can miss profitable deviations. These estimates cover a single training seed and one search budget in the restricted betting game.

[View all three charts, raw data and reproduction instructions](extension/results/holdem_pilot/README.md)

### How the estimates changed

![Running payoff for each target across duplicate deals](extension/results/holdem_pilot/running.svg)

The two policies stayed fixed throughout evaluation. Each checkpoint uses all pairs up to that point, starting at 128 pairs. The curves show how the estimates settle as evidence accumulates.

### Opening play by hand strength

![Raise probability by preflop equity bucket](extension/results/holdem_pilot/opening.svg)

In the weakest bucket, the neural policy raised 37.1% of the time while DCFR almost always folded. In the strongest bucket the neural policy raised 81.7% of the time while DCFR almost always raised. This comparison describes opening play alone. It cannot establish what caused the difference in total returns.

### Reproduce the Week 6 results

```bash
node extension/experiments/holdem_pilot.cjs
python extension/results/holdem_pilot/check_results.py
```

The [Node.js pilot](extension/experiments/holdem_pilot.cjs) requires Node 18+ and checks every paired score against the [archived returns](extension/results/holdem_pilot/paired_returns.csv). The [Python checker](extension/results/holdem_pilot/check_results.py) uses the standard library to recompute the means and confidence intervals without retraining.

[Experiment settings and summary](extension/results/holdem_pilot/summary.json) · [Opening probabilities](extension/results/holdem_pilot/opening.csv) · [Saved neural policy](extension/results/holdem_pilot/pilot.npy)

### Python verification

The Week 6 extension passed all six Python tests. The default 30-iteration run used seed 1. The Python evaluator played 4,096 hands per target. The earlier figures show the independent JavaScript pilot.

| Target | Responder bb/100 | Approx. 95% interval |
|---|---:|---:|
| Python Deep CFR | +14.25 | [+5.79, +22.70] |
| Week 5 DCFR | -7.57 | [-15.36, +0.23] |
| JavaScript pilot policy | +34.84 | [+26.74, +42.94] |
| Paired difference (Python Deep CFR minus DCFR) | +21.81 | [+10.50, +33.13] |

[Verification details, saved policy and reproducible checks](extension/results/python_verification/README.md)

### Python implementation and smoke tests

The Python trainer uses two 128-unit hidden layers. The figures above come from the smaller JavaScript pilot.

```bash
python -m pytest extension/tests -q
python extension/src/holdem_lbr.py --name pilot --pairs 8 --particles 16 --rollouts 12
python extension/src/holdem_lbr.py --name dcfr --pairs 8 --particles 16 --rollouts 12
python extension/src/holdem_deep.py --iterations 2 --traversals 8 --steps 5 --seed 0
python extension/src/holdem_lbr.py --name deep_0 --pairs 8 --particles 16 --rollouts 12
```

The first two evaluations use existing policies. The trainer then creates a small Python policy named `deep_0`. These runs check execution. For a longer comparison, train with the default budget and evaluate both targets using the same deal seed and search settings.

```bash
python extension/src/holdem_deep.py --seed 1
python extension/src/holdem_lbr.py --name deep_1 --pairs 1000 --particles 256 --rollouts 250 --seed 92
python extension/src/holdem_lbr.py --name dcfr --pairs 1000 --particles 256 --rollouts 250 --seed 92
```

The trainer saves a NumPy policy, PyTorch weights and a JSON training trace to `extension/results/runs/`. Evaluation writes paired chip returns, seat means, confidence intervals, effective sample size and fallback counts there. Reusing an output name replaces that run. The archived Week 5 tables and Week 6 pilot remain separate.

## Repository structure

| Path | Purpose |
|---|---|
| `src/kuhn_cfr.py` | Week 1 standalone Kuhn CFR and analytic validation |
| `src/games.py`, `src/tree.py` | Shared game models, compiled tree, exact evaluation |
| `src/cfr.py`, `src/mccfr.py` | Tabular CFR variants and external sampling |
| `src/run_week2.py` | Tabular experiments and figures |
| `src/deepcfr.py`, `src/run_week3.py` | Neural training, ablations, policy export |
| `src/baselines.py`, `src/arena.py`, `src/run_week4.py` | Baseline agents, paired matches and tournament CLI |
| `src/holdem_eval.py`, `src/holdem_abstraction.py` | 52-card scoring and Monte Carlo equity abstraction |
| `src/holdem_cfr.py`, `src/holdem_game.py` | Vector CFR and independent card-level betting engine |
| `src/holdem_agents.py`, `src/holdem_agent.py` | Baselines, playable policy and JSON export |
| `src/run_holdem.py`, `src/verify_holdem.py` | Hold’em reproduction and archive verification |
| [`extension/README.md`](extension/README.md) | Week 6 setup and results |
| [`extension/src/`](extension/src/) | Deep CFR training, policy loading and local response |
| [`extension/experiments/`](extension/experiments/) | Independent JavaScript pilot |
| [`extension/results/holdem_pilot/`](extension/results/holdem_pilot/) | Three charts, model, raw data and verification script |
| [`extension/tests/`](extension/tests/test_holdem_extensions.py) | Week 6 tests |
| [`extension/docs/`](extension/docs/) | Week 6 PDF and LaTeX supplement |
| `docs/` | Weeks 1–5 monograph and LaTeX project |
| `offline-demo/` | Complete offline poker lab, coaching and both tournament arenas |
| `tests/` | Tests for Weeks 1–5 |
| `results/` | Archived numerical results, tables, plots and trained policies |

## Validation and limitations

The test suite checks known Kuhn equilibria, Leduc payouts and legal actions, agreement with OpenSpiel (optional), solver convergence, reservoir sampling, legal-action masking, and the agreement between sampled and exact seat-averaged matchup values.

This is a research implementation for small benchmarks, not a production poker bot. The neural model does not match the tabular equilibrium on Leduc; the feature encoding and exact evaluator are tailored to these small games. The restricted Hold’em extension uses a full deck but capped fixed betting and imperfect-recall abstraction; neither its response proxies nor the fixed-opponent tournament establish Nash equilibrium. Full no-limit Hold’em and globally optimal card-level responses remain open.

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
