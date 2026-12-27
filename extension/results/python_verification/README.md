# Week 6 Python verification

Tested [commit 6e31207](https://github.com/D3ANI0/Regret-Raise/tree/6e312075a9c667660f1230cc5065dd7d7bff2a74) on Linux with Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0+cpu and pytest 9.2.0.

## What passed

The unchanged extension passed all six tests. The original full run had 64 passes, three skips and one failure because the legacy demo test referenced a missing JavaScript file. The included test repair reads the real embedded engine and policies in offline-demo/leduc-coach.html. It checks all 15 policy pairs and replays 110 hands using Chromium. No solver code changed.

With the repair and optional dependencies installed, three batches passed 31, 35 and 2 tests (68 total, no skips or failures). The environment emitted an unrelated AnyIO deprecation warning. The Week 5 archive verifier checked 72,000 deals and 1,200 independent card-engine comparisons. The Week 6 CSV check reproduced the previous JavaScript estimates.

## New evaluation

| Target | Responder bb/100 | Approx. 95% interval |
|---|---:|---:|
| Python Deep CFR | +14.25 | [+5.79, +22.70] |
| Week 5 DCFR | -7.57 | [-15.36, +0.23] |
| JavaScript pilot policy | +34.84 | [+26.74, +42.94] |
| Paired difference (Python Deep CFR minus DCFR) | +21.81 | [+10.50, +33.13] |

Positive values are chips won by the responder, converted to big blinds per 100 hands. These runs use the Python evaluator on two independent batches of 1,024 duplicate pairs per target. Each deal is played in both seats. All policies see the same deals for a given seed. The pilot row evaluates the stored JavaScript policy in Python on fresh deals. It does not rerun the JavaScript trainer.

The comparison uses one training seed and a modest search budget. Confidence intervals use the sample standard deviation across pair means, with within-deal subtraction for differences. They exclude training variability and error from approximating the best response. A weak response can lose against an exploitable strategy.

## Reproduce

Run from the repository root. The standard requirements cover training and evaluation. Optional checks use Treys, OpenSpiel, Node.js, Playwright and Chromium. Set CHROMIUM_EXECUTABLE to a compatible browser path if using a system installation.

```bash
python -m pytest -q tests/test_kuhn.py tests/test_week2.py tests/test_week3.py
python -m pytest -q tests/test_week4.py tests/test_holdem.py extension/tests
python -m pytest -q tests/test_demo.py
python src/verify_holdem.py
python extension/results/holdem_pilot/check_results.py
python extension/results/python_verification/verify.py
python extension/src/holdem_deep.py --seed 1
```

The training run used 30 iterations, 500 traversals per seat per iteration, 300 optimization steps per phase and two 128-unit hidden layers. Reloading the saved PyTorch weights reproduced the exported probabilities exactly on this machine. The archive contains the NumPy policy and training trace. Local .pt checkpoints are excluded under the repository's .gitignore.

Use these commands after training to write fresh outputs under extension/results/runs. The verification script above reads this archived directory and requires no retraining.

```bash
python extension/src/holdem_lbr.py --name deep_1 --pairs 1024 --particles 24 --rollouts 12 --seed 93
python extension/src/holdem_lbr.py --name deep_1 --pairs 1024 --particles 24 --rollouts 12 --seed 94
python extension/src/holdem_lbr.py --name dcfr --pairs 1024 --particles 24 --rollouts 12 --seed 93
python extension/src/holdem_lbr.py --name dcfr --pairs 1024 --particles 24 --rollouts 12 --seed 94
python extension/src/holdem_lbr.py --name pilot --pairs 1024 --particles 24 --rollouts 12 --seed 93
python extension/src/holdem_lbr.py --name pilot --pairs 1024 --particles 24 --rollouts 12 --seed 94
```
