"""Measure the effect of finite sampling with all gate-error probabilities set to zero."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qlstm import Model, prepare_run, sample, write_csv

# Rounded Supplementary Table 9 values for comparison only.
# Each (horizon, shots) key maps to (standard deviation, mean shift).
SHOT_REFERENCE = {
    (1, 100): ('7.79', '+0.50'),
    (1, 1000): ('2.21', '+0.71'),
    (1, 10000): ('0.76', '+0.10'),
    (1, 100000): ('0.27', '+0.02'),
    (6, 100): ('4.33', '-1.38'),
    (6, 1000): ('1.37', '-0.42'),
    (6, 10000): ('0.40', '-0.04'),
    (6, 100000): ('0.13', '-0.01'),
    (12, 100): ('3.46', '+1.02'),
    (12, 1000): ('0.99', '+0.02'),
    (12, 10000): ('0.36', '+0.09'),
    (12, 100000): ('0.10', '+0.00'),
    (24, 100): ('2.26', '+0.29'),
    (24, 1000): ('0.71', '+0.02'),
    (24, 10000): ('0.28', '-0.01'),
    (24, 100000): ('0.08', '-0.01'),
}


def simulate(m, seed, out):
    raw, summary = [], []
    for h in m["horizon_hours"]:
        model = Model(m, h)
        y0 = model.run()[0]
        for s in (100, 1000, 10000, 100000):
            delta = sample(raw, 'shots_only', h, model, y0, s, 0., 60, seed)
            sd_ref, shift_ref = SHOT_REFERENCE[h, s]
            summary.append(dict(horizon_h=h, shots=s, repeats=60, sd=delta.std(ddof=1),
                                reported_sd=sd_ref, mean_shift=delta.mean(),
                                reported_mean_shift=shift_ref))
    if (len(summary), len(raw)) != (16, 960):
        raise ValueError("Incomplete measurement experiment")
    write_csv(out / 'Shot_repetitions.csv', raw)
    write_csv(out / 'Shot_summary.csv', summary)
    print(f"Shot-only conditions: {len(summary)}. Independent trajectories: {len(raw)}.")


if __name__ == "__main__":
    simulate(*prepare_run(__doc__))
