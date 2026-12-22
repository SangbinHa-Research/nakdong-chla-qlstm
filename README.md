# Compact quantum recurrent networks with analytically tractable circuits for river chlorophyll-a forecasting

This package compares DeepLSTM (M1) and a simulated four-qubit QLSTM (M2) at 19 stations. Each model receives the same 24 hourly measurements of six Kalman-processed variables and predicts observed chlorophyll-a at 1, 6, 12 or 24 hours ahead. The shared comparison seed is 20261012. DeepLSTM also has four additional runs per horizon.

## Software and data

[Version 1.0.0](https://github.com/SangbinHa-Research/nakdong-chla-qlstm/releases/tag/v1.0.0) contains the research software. See [CITATION.cff](CITATION.cff) for the authors and citation details. The [MIT License](LICENSE) covers the software in this repository.

The [companion dataset](https://doi.org/10.5281/zenodo.25457830) has a separate DOI, `10.5281/zenodo.25457830`. The DOI resolves once the data record is published. The observations, model weights and predictions are subject to the terms of that record. Please cite the data separately if you use them.

## Verify the reported Test scores on a CPU

Place the extracted data in `Zenodo2` next to this code directory. Run the commands below from the code root, using a fresh Python 3.13 environment. For another data location, replace `../Zenodo2` in the commands. Scripts that accept `--data` also use `NAKDONG_DATA` when that argument is omitted. Each output directory must be new and outside the code and data directories. Use a different run name when repeating a command.

```sh
python -m pip install -r requirements.txt
python -B 06_Evaluation/Nakdong_DL_Test_Metrics_Excel.py --data ../Zenodo2 --out ../runs/scores
python -B verify_outputs.py --data ../Zenodo2 --analysis ../runs/scores --out ../runs/comparison
```

The first script reads the saved predictions, checks the fingerprint of each selected checkpoint and pairs observations by station, target time and horizon. It scores only targets in the independent Test interval. It writes `../runs/scores/Nakdong_DL_Test_Metrics.xlsx`. The comparison script reads that workbook and the archived copy in `06_Performance_Metrics`. Inspect `../runs/comparison/outputs.json` for the number of values compared, the largest absolute difference and any mismatches. No training, GPU, network access or data collection is needed after installation.

The detailed worksheet contains 456 rows and 1,824 metric values. For the primary comparison, filter both models to seed `20261012`. Match the 76 station–horizon pairs using the station ID, horizon, sample count and test-pair digest. To report a basin score, average the 19 station scores with equal weight for each model and horizon. Keep the sign of bias.

## Find the code and its inputs

| Code directory | Corresponding directories in Zenodo2 | Purpose |
| --- | --- | --- |
| [01_Data](01_Data/) | `01_Raw_Data` | Build the raw workbook from the 19 archived station extracts |
| [02_Kalman](02_Kalman/) | `01_Raw_Data`, `02_Kalman_Data` | Check causal imputation with the saved parameters or perform a separate refit |
| [03_Models](03_Models/) | `03_Model_Weights` | Define DeepLSTM and the four-qubit QLSTM simulator |
| [04_Common](04_Common/) | `02_Kalman_Data/Common` | Define eligible windows, fit Training-only scalers and compute metrics |
| [05_Training](05_Training/) | `02_Kalman_Data/Common`, `03_Model_Weights` | Prepare inputs and verify hyperparameter and epoch selection |
| [06_Evaluation](06_Evaluation/) | `01_Raw_Data` through `06_Performance_Metrics` | Replay selected weights or recompute Test scores from archived predictions |
| [07_Quantum_Diagnostics](07_Quantum_Diagnostics/README.md) | `07_Quantum_Diagnostics` | Reproduce the circuit gradient, noise and measurement-shot experiments |

## Study inputs and periods

The input order is water temperature, pH, electrical conductivity, dissolved oxygen, total organic carbon and chlorophyll-a. An eligible sample has 24 consecutive complete input hours at one station and a measured chlorophyll-a target at the requested horizon. The target timestamp assigns each sample to a period, in Korean local time.

| Period | First target time allowed | Last target time allowed | Use |
| --- | --- | --- | --- |
| Training | 2013-11-11 12:00 | 2021-12-31 23:00 | Fit scalers and model parameters |
| Validation | 2022-01-01 00:00 | 2023-12-31 23:00 | Select configurations and checkpoints |
| Test | 2024-01-01 00:00 | 2025-12-29 11:00 | Compare predictions with independent observations |

The first eligible target also depends on the available history and forecast horizon. The data archive includes `DATA_SOURCES.md` for provenance and reuse conditions. The [QLSTM implementation notes](03_Models/QLSTM/FastQLSTM_Engine/README.md) describe the four gates and circuit. The [three circuit diagnostics](07_Quantum_Diagnostics/README.md) have separate instructions.

## Environments

| Task | Recorded environment | Dependency file |
| --- | --- | --- |
| Score reconstruction, workbook comparison, station cache | Windows, Python 3.13.12, NumPy 2.4.4 | [CPU](requirements.txt) |
| Optional data collection and Kalman checks | CPU environment with SciPy 1.17.1 and statsmodels 0.15.0 | [Data](requirements-data.txt) |
| Replay and training input checks | Ubuntu under WSL, Python 3.14.4, NumPy 2.5.3, PyTorch 2.12.1+cu130, RTX 5080 | [GPU](requirements-gpu.txt) |
| Optional DeepLSTM search | GPU environment with Optuna 4.4.0 | [Search](requirements-search.txt) |

Use separate Python environments for the recorded CPU and GPU dependencies. Install the matching CUDA build of PyTorch before installing the GPU requirements. The [engine requirements](03_Models/QLSTM/FastQLSTM_Engine/requirements.txt) pin PennyLane and Lightning GPU. The engine constructs the Lightning GPU backend and simulates the circuits with batched state vectors in PyTorch. The original Test runs used Python 3.13.12 for DeepLSTM and 3.14.4 for QLSTM.

## Model selection

Run this check in the CPU environment. The study used a [DeepLSTM search](05_Training/DeepLSTM/M1_Optimize_v2_Config.json) and separate confirmation settings for [DeepLSTM](05_Training/DeepLSTM/M1_Confirm_Config.json) and [QLSTM](05_Training/QLSTM/M2_Confirm_Config.json).

```sh
python -B 05_Training/verify_selection.py --data ../Zenodo2 --out ../runs/selection
```

DeepLSTM uses separate TPE studies for 1, 6, 12 and 24 hours. The training seed is 20261012. For each newly proposed trial the sampler uses 20261012 + 1000 × the horizon in hours + the zero-based trial number. A resumed trial keeps its saved parameters. The search has a 10-epoch minimum and patience 10 with a 0.1% relative improvement rule. A median pruner uses ten startup trials and ten warm-up steps. Search ends at a minimum of 20 completed trials and ten consecutive completed trials without a 0.5% improvement. Pruned trials do not count towards this streak. The stored search results support checking the ordering of completed trials and the stopping decision. Full historical optimizer state and every pruned learning curve are not part of this package.

The three best configurations per horizon were evaluated across five seeds. Mean validation station-macro RMSE determines the winning configuration. Ties are resolved using sample standard deviation, parameter count, training work time and original rank, in that order. QLSTM uses one fixed configuration and the common seed. Both models' confirmation runs allow stopping after at least 20 epochs with patience 20. The patience counter uses 0.1% relative improvement. The checkpoint saved for scoring is the lowest validation error, including smaller improvements. The verifier checks these decisions against 64 recorded validation histories and 24 locked checkpoints without reading Test scores. It writes `../runs/selection/selection.json`.

Each confirmation run contains `validation_eNNNN/metrics.json` for every recorded epoch. The verifier checks that the epoch list matches the history and that the 19 station RMSEs reproduce the saved macro average within 1e-10. It compares that average to the history within 1e-12. This check uses the original, model-specific record formats. The per-epoch files cover confirmation runs only.

## Source observations and filtering

The frozen input is the set of 19 CSVs in `01_Raw_Data/Station_CSV`. Each filename contains a station code, a Korean name and the suffix `_20131111_20251229.csv`. The source reader selects the six measurement codes by header, enforces station order and checks 106,344 consecutive hourly positions from 11 November 2013 at 12:00 through 29 December 2025 at 11:00, local time.

To verify the archived filter output without fitting a new model, use the CPU environment.

```sh
python -m pip install -r requirements-data.txt
python -B 02_Kalman/verify_filter.py --data ../Zenodo2 --out ../runs/filter
```

The check uses the Training means, standard deviations and three variance parameters for each of the 114 station-variable series in `02_Kalman_Data/Nakdong_Parameters.xlsx`. It checks observed values, missingness and reconstructed values against `Nakdong_Kalman.xlsx`. Filtering fills gaps up to six hours and resets after longer gaps. The output is `filter_check.json`.

### Optional preparation from the frozen inputs

The following scripts use `NAKDONG_DATA` for the data root and `NAKDONG_OUT` for a separate preparation root. Defaults are `../Zenodo2` and `../runs/preparation`. Leave `NAKDONG_COLLECTED_CSV` unset when reproducing the study. Run the two raw-data commands in order using the same preparation root.

```sh
python -B 01_Data/create_og_data_excel.py
python -B 01_Data/Nakdong_Raw.py
python -B 02_Kalman/Nakdong_Kalman.py
python -B 04_Common/Nakdong_DL_BuildCommonIndex.py
```

1. The first two commands create an intermediate `OG_DATA.xlsx` and the raw workbook under `01_Raw_Data` in the preparation root.
2. The third command fits the filter from the archived raw workbook and writes a separate `02_Kalman_Data` directory. To refit from the rebuilt workbook, set `NAKDONG_DATA` to the earlier preparation root and select another unused `NAKDONG_OUT` for that command.
3. The last command uses the **archived** raw and Kalman workbooks and the original data audit. Restore `NAKDONG_DATA` to the archive first. It writes the four Training/Validation indices and their manifest to `02_Kalman_Data/Common/common_index_outputs` in the preparation root. The scaler functions are a library. The station cache check independently recomputes the Training statistics.

A new workbook can have different metadata and a new refit can produce different numerical values. Use the frozen workbooks for all checks that require their original SHA-256 values.

The separate collector `01_Data/download_nakdong_31.py` queries an external service covering 31 stations from July 2012 to June 2026. Its optional API mode reads the caller's `DATA_GO_KR_API_KEY`. None of the commands above contacts that service. For a separate collection study, the collector writes to `download_31` under the preparation root. Set `NAKDONG_COLLECTED_CSV` explicitly to that directory to read files ending in `_20120701_20260630.csv`. The same fixed 19 station codes and hourly interval apply. The provider may revise historical data.

## Replay archived checkpoints

First prepare the station cache in the CPU environment.

```sh
python -B 06_Evaluation/station_inputs.py --data ../Zenodo2 --out ../runs/inputs
```

The program checks workbook hashes, station names, the hourly axis, the common indices and the scalers. Each eligible window contains 24 consecutive hours of six finite Kalman inputs and a future observed chlorophyll-a target. Target times determine the split. The input scalers count each eligible Training station-hour once. Target scalers use the Training targets for each horizon separately.

Use the Linux GPU environment with access to the same input directory. Configure the CUDA and cuQuantum shared libraries for that environment before starting Python. The recorded setup used the cuQuantum directory and NVIDIA library subdirectories in the active environment's site-packages. Use checkpoints from a trusted archive.

```sh
python -m pip install -r requirements-gpu.txt
python -B 06_Evaluation/replay.py --data ../Zenodo2 --inputs ../runs/inputs --out ../runs/replay
```

The default checks Test predictions for 20 DeepLSTM and four QLSTM checkpoints. Use `--model M1` or `--model M2` for a single model. Add `--full` to include Training and Validation. Each run checks the locked weight hash, target, timestamp, sample ID, split and checkpoint identity. The absolute error limit is 1e-5 plus 1e-5 times the absolute archived prediction. The output `replay.json` records the scope and discrepancies. This is separate from the CPU check of the score workbook.

## Optional training workspace

After the station cache step, create the workspace using the CPU environment.

```sh
python -B 05_Training/prepare_workspace.py --data ../Zenodo2 --inputs ../runs/inputs --out ../runs/training
```

Use the GPU environment for the adapter check.

```sh
python -B 05_Training/prepare_workspace.py --out ../runs/training --check-only
```

The builder copies the [input settings](04_Common/Nakdong_DL_ExecutionConfig.json) and model configurations into a new workspace. It records file checksums and ends the training cache at the Validation boundary. Use a fresh workspace for this version of the input checks. The check compares the first 27 eligible windows per station, split and horizon against both model-specific readers. The full Training and Validation indices remain intact.

The public checks reproduce the archived comparison and verify the inputs for a fresh fit. The model-specific training and evaluation scripts expect the original experiment layout. A new fit needs its own pilot, audit, search or fixed settings, confirmation runs and checkpoint selection. The historical finalisation and lock scripts refer to the authors’ original approval records. These records remain outside the public package. Preparing a workspace does not grant a new Test authorisation. Use the selection and replay commands above to check the published results.

## File integrity

The [engine manifest](03_Models/QLSTM/FastQLSTM_Engine/RELEASE_MANIFEST.json) records two identifiers. `final_tree_sha256` identifies the study build recorded in the archived QLSTM model lock. `distribution_tree_sha256` covers the ten files shipped with that manifest. Replay checks the listed files against their individual SHA-256 digests. The [Git settings](.gitattributes) preserve line endings because these checks use the exact bytes.
