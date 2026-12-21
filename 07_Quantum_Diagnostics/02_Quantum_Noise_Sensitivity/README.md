# Quantum noise sensitivity

This experiment uses the Seongseo window and four trained QLSTM models from `model.json`. It contains the gate-only sweep and the joint gate and measurement sweep. The [shot-only sweep](../03_Measurement_Shot_Sensitivity/README.md) isolates measurement noise.

## Gate errors

The probability of a uniformly chosen nonidentity Pauli error is `p2` for a CNOT and `p2/10` for a single-qubit gate. The equivalent depolarizing mixing probabilities are `16 p2/15` and `4 (p2/10)/3`. Gate-only forecasts use exact expectations.

`Gate_only.csv` contains 16 shifts for the 1, 6, 12 and 24 h horizons and `p2` values 0.001, 0.003, 0.01 and 0.03. Each shift is the perturbed forecast minus its noiseless counterpart. The script checks the shift against the rounded `reported_gate_shift` from Supplementary Table 9 within 0.005.

## Joint simulation at 24 h

Cross six values of `p2` (0.0001, 0.0003, 0.001, 0.003, 0.01 and 0.03) with five shot counts `S` (100, 1,000, 10,000, 100,000 and 1,000,000). Each of the 30 conditions has 14 trajectories. A trajectory uses 96 × S shots. Each step feeds the sampled estimates into the recurrent update.

- `Joint_repetitions.csv` contains 420 forecasts, noiseless baselines and signed shifts from the reconstructed Figure 5 trials.
- `Joint_grid.csv` contains the root mean square of the shifts, mean shift, sample standard deviation and the two fitted surfaces for each condition. RMS includes the mean shift. It measures departure from the noiseless prediction.
- `Joint_fit.json` distinguishes the manuscript coefficients (A = 693, B = 41.1) from the reconstruction (`independent_rerun`, A ≈ 615.233, B ≈ 38.296). The unweighted fit uses `RMS² = A/S + (B p2)²` with no intercept.

The archived reconstruction uses seed `20250201`. The initial seed, individual random draws and unrounded original RMS values were unavailable. The manuscript coefficients serve as a reference curve. The refit uses the 30 reconstructed RMS values. See the [run instructions](../README.md).
