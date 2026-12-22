"""Recompute pilot estimates from the public pair-level CSV. Standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parent
summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
with (root / 'paired_returns.csv').open(encoding='utf-8', newline='') as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == summary['pairs']
assert [int(r['pair']) for r in rows] == list(range(1, len(rows) + 1))
for target in ('dcfr', 'neural', 'difference'):
    samples = [float(r[target + '_chips']) for r in rows]
    if target == 'difference':
        assert all(v == float(r['neural_chips']) - float(r['dcfr_chips'])
                   for v, r in zip(samples, rows))
    else:
        assert all(abs(v) <= 14 for v in samples)
    estimate = 50 * mean(samples)
    se = 50 * stdev(samples) / math.sqrt(len(samples))
    low, high = estimate - 1.96 * se, estimate + 1.96 * se
    expected = summary['bb_per_100'][target]
    assert math.isclose(estimate, expected['mean'])
    assert math.isclose(se, expected['se'])
    assert math.isclose(low, expected['ci95'][0])
    assert math.isclose(high, expected['ci95'][1])
    print(f'{target:12s} {estimate:+.2f} [{low:+.2f}, {high:+.2f}] bb/100')
