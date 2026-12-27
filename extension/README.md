# Week 6 · Neural Hold’em and card-aware local best response

An extension to [Regret & Raise](https://github.com/D3ANI0/Regret-Raise). The trainer learns from the Week 5 equity buckets. The responder keeps its own real cards and estimates which opposing hands are consistent with observed bets.

[Research supplement (PDF)](docs/Week_6.pdf) · [LaTeX source with comparison chart](docs/Week_6.tex) · [Results and raw data](results/holdem_pilot/README.md)

## Pilot results

The responder earned **40.04 more bb/100** against the small neural model than against archived DCFR on the same 2,048 duplicate deals. The approximate 95% interval for this paired difference was +29.24 to +50.84 bb/100. Positive returns favor the responder.

![Response payoff and confidence intervals](results/holdem_pilot/response.svg)

| Target | Responder bb/100 | Approximate 95% interval | Mean effective sample size |
|---|---:|---:|---:|
| Archived DCFR | −0.88 | [−8.43, +6.67] | 16.40 |
| Neural pilot | +39.16 | [+31.10, +47.22] | 19.37 |

The DCFR interval includes zero. This response cannot certify equilibrium. The pilot uses a separate JavaScript implementation with two 32-unit hidden layers. The Python trainer uses 128-unit layers and passed the Python checks.

### Evaluation over 4,096 hands per policy

![Running response estimates](results/holdem_pilot/running.svg)

The policies stay fixed throughout evaluation. Each point uses all earlier duplicate deals.

### First action by equity bucket

![Opening raise probability by equity bucket](results/holdem_pilot/opening.svg)

In the weakest bucket the neural model raised 37.1% of the time. DCFR almost always folded. One decision alone cannot explain the full difference in returns.

## Installation

Keep this directory named `extension` at the repository root, beside `src` and `results`. The dependencies are the existing repository requirements, Week 3 neural utilities and Week 5 engine and data. No edits to earlier weeks are needed. All commands below run from the repository root.

### Verify the CSV or replay the pilot

```bash
python extension/results/holdem_pilot/check_results.py
node extension/experiments/holdem_pilot.cjs
```

The CSV check uses the standard library. The Node 18+ program retrains the pilot, replays both targets and compares each pair with the archived CSV. The saved [pilot policy](results/holdem_pilot/pilot.npy) contains 160 nodes × 10 buckets × 3 action probabilities.

### Python verification

The Week 6 extension passed all six Python tests. The default 30-iteration run used seed 1. The Python evaluator played 4,096 hands per target. The earlier figures show the independent JavaScript pilot.

| Target | Responder bb/100 | Approx. 95% interval |
|---|---:|---:|
| Python Deep CFR | +14.25 | [+5.79, +22.70] |
| Week 5 DCFR | -7.57 | [-15.36, +0.23] |
| JavaScript pilot policy | +34.84 | [+26.74, +42.94] |
| Paired difference (Python Deep CFR minus DCFR) | +21.81 | [+10.50, +33.13] |

[Verification details, saved policy and reproducible checks](results/python_verification/README.md)

### Test and run the Python implementation

```bash
python -m pip install -r requirements.txt
python -m pytest extension/tests -q
python extension/src/holdem_lbr.py --name pilot --pairs 8 --particles 16 --rollouts 12
python extension/src/holdem_lbr.py --name dcfr --pairs 8 --particles 16 --rollouts 12
python extension/src/holdem_deep.py --iterations 2 --traversals 8 --steps 5 --seed 0
python extension/src/holdem_lbr.py --name deep_0 --pairs 8 --particles 16 --rollouts 12
```

These small budgets check execution. They do not reproduce the JavaScript numbers. For the full default Python training configuration, run `python extension/src/holdem_deep.py --seed 1` and evaluate `--name deep_1`. New outputs go to `extension/results/runs/`. Repeating a seed and output name replaces the corresponding local run.

The four-page PDF summarizes the mathematics and pilot. The standalone LaTeX edition includes the paired comparison figure and can be compiled with XeLaTeX.
