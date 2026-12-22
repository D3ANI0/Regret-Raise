## Hold’em results from the independent JavaScript pilot

The local best response earned **40.04 more big blinds per 100 hands** against the small neural policy than against archived DCFR on the same 2,048 duplicate deals. The paired 95% interval for that difference was **+29.24 to +50.84 bb/100**.

![Responder payoffs and paired difference with approximate 95% confidence intervals](response.svg)

| Target | Responder bb/100 | Approx. 95% interval | Decisions | Mean effective sample size out of 24 |
|---|---:|---:|---:|---:|
| Archived DCFR | −0.88 | [−8.43, +6.67] | 14,194 | 16.40 |
| Neural pilot | +39.16 | [+31.10, +47.22] | 10,547 | 19.37 |

The responder profited against this neural policy. The interval against DCFR includes zero, so the experiment leaves its vulnerability unresolved. A local response can miss profitable deviations. These estimates cover a single training seed and one search budget in the restricted betting game.

### How the estimates changed

![Cumulative returns from 128 to 2048 duplicate deals](running.svg)

Each curve begins at 128 deal pairs and updates every 16 pairs. Each checkpoint reuses the earlier deals. The curves show evaluation noise with fixed policies, not learning during training.

### Opening strategy

![Small blind opening raise probability for each preflop strength bucket](opening.svg)

In bucket 0 the neural policy raised **37.1%** of the time, while DCFR almost always folded. In bucket 9 the neural policy raised **81.7%** of the time and DCFR almost always raised. These opening frequencies describe one decision. They cannot isolate the cause of the difference in returns.

### Study design and reproduction

- The independent JavaScript pilot used two hidden layers of 32 units, 10 iterations, 250 traversals per seat per iteration and training seed 42. It recorded 41,424 advantage samples and 55,232 strategy samples.
- Evaluation used seed 91, 24 particles, 12 equity rollouts and 4,096 hands per policy. Neither target required a zero-likelihood fallback. The responder used visible cards and past actions only.
- Each CSV row averages the responder's two seat returns in chips. Multiply by 50 to convert to bb/100. For each target and for the within-deal difference, the approximate interval is the mean plus or minus 1.96 times the sample standard deviation divided by the square root of 2,048. It excludes training-seed uncertainty.
- The Python trainer uses a different configuration. Its tests and experiments still need a local run.

From the repository root, run `node extension/experiments/holdem_pilot.cjs` with Node 18+ to reproduce the pilot, or `python extension/results/holdem_pilot/check_results.py` to verify the archived estimates without training.

[Paired chip returns](paired_returns.csv) · [Opening probabilities](opening.csv) · [Summary and settings](summary.json)
