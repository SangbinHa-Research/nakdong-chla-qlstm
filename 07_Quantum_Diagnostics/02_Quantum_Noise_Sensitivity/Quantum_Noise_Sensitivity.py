"""Measure gate errors alone at four horizons and joint gate and shot noise at 24 h."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qlstm import Model, prepare_run, sample, write_csv

# Rounded Supplementary Table 9 values for comparison only.
# Keys identify the horizon and two-qubit error probability.
GATE_REFERENCE = {
    (1, 0.001): '+0.03',
    (1, 0.003): '+0.10',
    (1, 0.01): '+0.33',
    (1, 0.03): '+1.03',
    (6, 0.001): '+0.03',
    (6, 0.003): '+0.08',
    (6, 0.01): '+0.28',
    (6, 0.03): '+0.80',
    (12, 0.001): '+0.02',
    (12, 0.003): '+0.05',
    (12, 0.01): '+0.18',
    (12, 0.03): '+0.56',
    (24, 0.001): '+0.03',
    (24, 0.003): '+0.09',
    (24, 0.01): '+0.32',
    (24, 0.03): '+0.99',
}


SHOTS = [100, 1000, 10000, 100000, 1000000]
ERRORS = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]
REPORTED = (693., 41.1)  # sigma^2 = A/S + (B*p2)^2, main text


def rms(s, p, A, B):
    return np.sqrt(A/s + (B*p)**2)


def fit(rows):
    # Least squares on mean squared deviations, no intercept.
    x = np.array([[1/r['shots'], r['p2']**2] for r in rows])
    y = np.array([r['rms']**2 for r in rows])
    coeff = np.linalg.lstsq(x, y, rcond=None)[0]
    if min(coeff) < 0:
        # Best nonnegative solution lies along one of the two axes.
        coeff = min([np.eye(2)[j]*(x[:, j]@y)/(x[:, j]@x[:, j]) for j in (0, 1)],
                    key=lambda c: np.linalg.norm(x@c-y))
    return coeff[0], np.sqrt(coeff[1])


def simulate(m, seed, out):
    raw, gate, grid = [], [], []
    for h in m["horizon_hours"]:
        model = Model(m, h)
        y0 = model.run()[0]
        for p in (0.001, 0.003, 0.01, 0.03):
            shift = model.run(p2=p, convention='pauli')[0] - y0
            reported = GATE_REFERENCE[h, p]
            gate.append(dict(horizon_h=h, p2=p, gate_shift=shift, reported_gate_shift=reported))
            np.testing.assert_allclose(shift, float(reported), rtol=0, atol=.005)
        if h == 24:
            for p in ERRORS:
                for s in SHOTS:
                    delta = sample(raw, 'joint', h, model, y0, s, p, 14, seed)
                    grid.append(dict(shots=s, shots_per_forecast=96*s, p2=p, repeats=14,
                                     rms=np.sqrt(np.mean(delta**2)), mean_shift=delta.mean(),
                                     sd=delta.std(ddof=1), reported_surface=rms(s, p, *REPORTED)))
    if (len(gate), len(grid), len(raw)) != (16, 30, 420):
        raise ValueError("Incomplete noise experiment")
    A, B = fit(grid)
    for r in grid:
        r['refitted_surface'] = rms(r['shots'], r['p2'], A, B)
    write_csv(out / 'Gate_only.csv', gate)
    write_csv(out / 'Joint_grid.csv', grid)
    write_csv(out / 'Joint_repetitions.csv', raw)
    summary = {'seed': seed, 'model': 'RMS^2 = A/S + (B*p2)^2'}
    for name, (a, b) in [('manuscript', REPORTED), ('independent_rerun', (A, B))]:
        summary[name] = dict(A=float(a), B=float(b), crossover_factor=float(a/b**2) if b else None,
                             rms_at_1e5_shots_p2_0_001=float(rms(1e5, .001, a, b)))
    with (out / 'Joint_fit.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(f"Gate-only conditions: {len(gate)}. Joint trials: {len(raw)}. A={A:.8g}, B={B:.8g}")


if __name__ == "__main__":
    simulate(*prepare_run(__doc__))
