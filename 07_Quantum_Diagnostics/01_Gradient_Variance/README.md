# Gradient variance versus qubit count

This independent reconstruction measures the variance of a depth-one circuit output and two local derivatives under a specified input distribution. It does not estimate training-loss gradients from the river records. The original manuscript's individual Monte Carlo points were unavailable.

## Design

- Use all 19 even qubit counts from 4 to 40. At each count, share 1,500 draws across an ordered ring, open brickwork and periodic brickwork. The seed is `20261220`.
- Draw each encoded coordinate independently from a normal distribution with mean zero and standard deviation 0.78. Draw α uniformly on [−π, π) and β on [0, π). Set γ to zero for the main simulation. The final Z rotation leaves the Z expectation unchanged.
- Propagate signed Pauli strings through the CNOTs. Compare the four-wire ring against the reference strings. Check expectations and parameter-shift derivatives against explicit statevectors for 4, 5, 6 and 8 qubits with 32 probes per size. The periodic brickwork requires an even size, giving 11 checks with tolerance 1e−10.
- Use sample variances with denominator 1,499. Resample complete draws jointly across layouts and wires 2,000 times per size. The interval limits are the 2.5th and 97.5th percentiles.

## Archived outputs

| File | Contents |
| --- | --- |
| `Variances.csv` | 342 combinations of size, layout, scope and metric |
| `Wire_variances.csv` | 3,762 wire-level variances with zero-based wire indices |
| `Slopes.csv` | 18 least-squares slopes of natural log variance against qubit count, with an intercept and equal weight per size |
| `samples/inputs.csv.gz` | Encoded coordinates and rotation angles keyed by `n`, `draw` and `wire` |
| `samples/Ring.csv.gz`, `samples/Brickwork_open.csv.gz`, `samples/Brickwork_periodic.csv.gz` | Pauli expectations, output and derivatives for each draw and wire |
| `samples/bootstrap.npz` | Paired bootstrap variances and slopes, with dimension labels |
| `run_manifest.json` | Original reconstruction settings and checks, checksums of the eight numerical files, and distinct hashes for the original and adapted scripts |

`q` is the final Z expectation. `d_alpha` and `d_beta` are its local derivatives. `last` selects the last wire. `wire_mean` averages the individual wire variances. `theory` is the population variance derived under the same input law. The range [0.06, 0.10] and absolute slope margin 0.002 are comparison criteria only.

See the [run instructions](../README.md). The archived manifest describes the original independent run. Running the adapted script produces a new manifest and checks the saved samples and bootstrap intervals.
