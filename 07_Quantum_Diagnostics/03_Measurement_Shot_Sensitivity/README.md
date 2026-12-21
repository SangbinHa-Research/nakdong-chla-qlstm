# Measurement shot sensitivity

This experiment isolates finite measurement counts by setting both gate-error probabilities to zero. The [joint grid](../02_Quantum_Noise_Sensitivity/README.md) is stored with the quantum noise experiment.

## Design

Use the shared `model.json` window and trained weights at 1, 6, 12 and 24 h. At each horizon, simulate 60 trajectories for each of 100, 1,000, 10,000 and 100,000 shots per circuit. Each forecast contains 96 circuit evaluations. Each sample is drawn jointly over the 16 four-bit outcomes. The four Z expectations affect the subsequent recurrent states.

The default seed is `20250201`. Each condition has its own NumPy stream derived from the seed, horizon, shots and zero gate-error rate. The same stream convention is used in the joint simulation.

## Archived outputs

- `Shot_repetitions.csv` contains 960 shot-only trajectories. `shift` is the sampled forecast minus the exact noiseless forecast at that horizon.
- `Shot_summary.csv` contains the sample standard deviation (`sd`, denominator 59) and mean shift over the 60 trajectories in each of 16 conditions. The `reported_sd` and `reported_mean_shift` columns retain the rounded values from Supplementary Table 9.

The original random draws were unavailable. The reconstructed statistics can differ from the reported values. No original sampled predictions are inferred from the rounded values. See the [run instructions](../README.md).
