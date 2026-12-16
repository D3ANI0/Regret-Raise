| Run | T | Seeds | Exploitability (median) | Min-max | Nodes touched |
|---|---|---|---|---|---|
| Deep CFR (warm start, MLP 64) | 120 | 3 | 0.180 | 0.147-0.203 | 5.0e+06 |
| Perfect approximator (reference) | 120 | 1 | 0.050 | 0.050-0.050 | 5.1e+06 |
| retrain from scratch each iteration | 40 | 1 | 0.565 | 0.565-0.565 | 1.6e+06 |
| K = 250 traversals | 40 | 1 | 0.287 | 0.287-0.287 | 4.1e+05 |
| small buffers (20k / 60k) | 40 | 1 | 0.373 | 0.373-0.373 | 1.7e+06 |
| LayerNorm residual net | 40 | 1 | 0.272 | 0.272-0.272 | 1.7e+06 |
| 1000 SGD steps / iteration | 40 | 1 | 0.148 | 0.148-0.148 | 1.6e+06 |
