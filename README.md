# Deep Learning Models for Classifying Variability in Industrial Vibration Records

This repository contains the triaxial acceleration records, processing code, trained models and test predictions for an industrial band saw study. The models predict low, intermediate or high vibration variability. Training-set dispersion thresholds define these classes. The dataset has no independently verified equipment fault labels.

## Experiments

Both experiments use 50% overlap. All windows from each acquisition segment stay in one split. Segment `s1_t9` supplies the same 660 original test readings for both experiments.

| Experiment | Stride | Training | Validation | Test | Training tertiles (m/s²) |
|---|---:|---:|---:|---:|---:|
| [24 readings](data/windows_24/) | 12 | 147 | 58 | 53 | 7.27, 10.64 |
| [12 readings](data/windows_12/) | 6 | 302 | 118 | 108 | 5.06, 8.55 |

The table below reports mean test macro-F1 and sample standard deviation across five training seeds. Each seed evaluates the same test windows within an experiment.

| Model | [24 readings, Table 5](results/windows_24/comparacion_test.csv) | [12 readings, Table 7](results/windows_12/comparacion_test.csv) |
|---|---:|---:|
| TCN | (85.5 ± 4.3)% | (76.3 ± 3.3)% |
| Transformer | (84.5 ± 4.3)% | (82.2 ± 2.0)% |
| LSTM | (72.4 ± 3.6)% | (77.8 ± 1.1)% |
| RNN | (65.0 ± 4.5)% | (62.5 ± 7.3)% |

## Reproduce the paper

Use Python 3.11 or later in a virtual environment. Run commands from the repository root. The archived runs used Python 3.13.15. Each run's `configuracion.json` records package versions, seeds and input SHA-256 hashes.

### Check the reported scores and plots

```bash
python -m pip install numpy pandas matplotlib scikit-learn
python reproduce.py
```

This checks the archived dataset hashes, reconstructs the confusion matrices from individual predictions, and verifies macro-F1, its sample standard deviation, accuracy and balanced accuracy. It writes Figures 2 and 3 to `build/paper/`. Figure 3 averages row percentages computed separately for each seed.

### Rebuild the datasets

```bash
python prepare.py
```

The script stages the [original preprocessing scripts](preprocessing/) under `build/`, rebuilds both datasets and checks the resulting arrays against the archived splits. Some preprocessing messages and field names are in Spanish.

1. [Sensor records](data/sensor_records.csv.gz) contains 1,255,176 rows in source order. The compressed CSV preserves the six fields read by the cleaning script (`id`, `sensor_id`, `ts` and acceleration on X, Y and Z). The redundant `raw_json` payload is omitted.
2. [Cleaned readings](data/base_aceleraciones.csv) contains 70,985 records from sensors 1, 2 and 6 after timestamp validation and duplicate handling. Gaps over 10 seconds start a new segment.
3. [Selected readings](data/vibraciones_representativas_sensor_1.csv) contains 3,241 of the 61,278 sensor 1 readings. Both experiments use the same nine intervals selected with a 24-reading moving window and a dispersion threshold of 1.0 m/s².
4. Each `data/windows_*` directory contains the train, validation and test splits in CSV and NumPy formats. In the NPZ files, `X` has shape (windows, readings, 3) in X, Y, Z order. Labels `y` are 0 for low, 1 for intermediate and 2 for high. The file `modelo_etiquetado.json` gives the exact training tertiles of the square root of the sum of the three within-window sample variances.

### Train the models

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open [train.ipynb](train.ipynb), set `SEQUENCE_LENGTH` to 24 or 12 and run all cells. Restart the kernel before changing the length. This portable version of the training notebook reads the archived splits in `data/` and writes new runs under `runs/`. Set the environment variable `UCP_SMOKE_TEST=1` before starting Jupyter for a reduced pipeline check.

The scaler fits each axis on unique training readings. Optuna searches 50 trials per architecture using validation data. The selected configurations are retrained with seeds 11, 22, 33, 44 and 55. Hardware and library versions can affect retraining results.

## Archived results and figures

| Experiment | Run ID | Seed-level scores | Predictions and class reports | PyTorch checkpoints |
|---|---|---|---|---|
| 24 readings | `20261012_000057_850fb89d` | [CSV](results/windows_24/metricas_test_por_semilla.csv) | [Test](results/windows_24/test/) | [Weights](results/windows_24/checkpoints/) |
| 12 readings | `20260930_162040_6128e5f1` | [CSV](results/windows_12/metricas_test_por_semilla.csv) | [Test](results/windows_12/test/) | [Weights](results/windows_12/checkpoints/) |

Each results directory includes the Optuna trial exports and selected hyperparameters in `search/`, training curves by seed in `history/`, and the fitted scaler in `normalizador.json`. The class reports under `test/` contain per-seed precision, recall and F1 used for Table 6.

[Figure 1 – Acquisition system](figures/fig1_acquisition_system.png) · [Figure 2 – Filtered acceleration](figures/fig2_filtered_acceleration.png) · [Figure 3 – Confusion matrices](figures/fig3_confusion_matrices_24.png)
