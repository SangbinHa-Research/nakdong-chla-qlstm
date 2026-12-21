# QLSTM circuit diagnostics

Each experiment has the same numbered folder in the code and data archives.

| Experiment | What varies | Data archive |
| --- | --- | --- |
| [01 Gradient variance](01_Gradient_Variance/README.md) | Qubit count and CNOT layout | Independent simulation, reference tables, input draws and bootstrap distributions |
| [02 Quantum noise sensitivity](02_Quantum_Noise_Sensitivity/README.md) | Gate errors alone, then gate errors and finite sampling together at 24 h | 16 gate-only conditions, 30 joint conditions and 420 joint forecasts |
| [03 Measurement shot sensitivity](03_Measurement_Shot_Sensitivity/README.md) | Number of shots with gate errors disabled | 16 conditions and 960 forecasts |

## Reproduction

Run from the directory containing this README. These examples assume that `Github2` and `Zenodo2` are siblings. For experiments 02 and 03, pass the directory containing `model.json` to `--data`. It is `07_Quantum_Diagnostics` in the data archive. Use a fresh `--out` directory outside the code and data trees for every run. Existing output directories are rejected.

The recorded environments were Python 3.13.12, NumPy 2.4.4 and SciPy 1.17.1 for 01, and Python 3.12.10 with NumPy 2.5.4 for 02 and 03. To match both records, use separate environments and install `requirements.txt` in each. The numerical experiments run on a CPU without network access or model training once the dependencies are installed.

```sh
python -m pip install -r requirements.txt
```

In the Python 3.13 environment, check the small circuits and then generate the numerical tables and samples.

```sh
python -B 01_Gradient_Variance/Gradient_Variance.py --check-only
python -B 01_Gradient_Variance/Gradient_Variance.py --out ../../runs/gradient
```

In the Python 3.12 environment, run the two sensitivity experiments independently.

```sh
python -B 02_Quantum_Noise_Sensitivity/Quantum_Noise_Sensitivity.py --data ../../Zenodo2/07_Quantum_Diagnostics --out ../../runs/noise
python -B 03_Measurement_Shot_Sensitivity/Measurement_Shot_Sensitivity.py --data ../../Zenodo2/07_Quantum_Diagnostics --out ../../runs/shots
```

## How to interpret the results

Experiment 01 uses synthetic circuit inputs. Experiments 02 and 03 share `qlstm.py` and the archived `model.json`. The latter supplies a single 24-hour input window ending at Seongseo on 1 February 2025 at 17:00 KST, feature and target scaling, and four sets of 177 trained parameters. The simulator checks each set's size and SHA-256 hash. Each forecast uses four four-qubit circuits at each of 24 time steps. These diagnostics measure sensitivity at this forecast origin. Basin-wide test accuracy is evaluated separately.

The data are archived reconstructions. The initial random draws were unavailable. The gradient study uses the independent reconstruction with seed `20261220`. The gate and shot sweeps use the Figure 5 reconstruction with seed `20250201`. The release scripts separate those sweeps, share the simulator and omit manuscript extraction and plotting. In the sensitivity tables, fields beginning with `reported_` retain the manuscript reference values for comparison. The simulations produce their own forecasts. Compare numerical results and tolerances when environments differ.
