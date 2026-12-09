# BigDataMlLabs

University labs, built with .NET 11 and ML.NET 6.0.

Each lab is split into two separate apps: one to train and save the model (into `Models/`), and another to load it and run predictions.

## Projects

- **Lab 1 (`Lab1.Trainer` / `Lab1.Predictor`)** — PCOS medical diagnosis using logistic regression (`SdcaLogisticRegression`).
- **Lab 2 (`Lab2.Trainer` / `Lab2.Predictor`)** — Water potability classification using random forest (`FastForestBinaryTrainer`).
- **Lab 3 (`Lab3.Trainer` / `Lab3.Predictor`)** — Industrial pump anomaly detection using PCA (`RandomizedPcaTrainer`).
- **Lab 4 (`Lab4.OnnxExporter` / `Lab4.WebApi`)** — Exports the Lab 2 water quality model to ONNX (`ConvertToOnnx`) and serves it in an ASP.NET Core Minimal API via `ApplyOnnxModel`, `PredictionEnginePool`, and Scalar UI.

## Datasets

Datasets and generated models (`Datasets/`, `Models/`) are gitignored. To run the labs from scratch, download the datasets from Kaggle and place them in `Datasets/`:

1. **Lab 1 — PCOS**
   - Source: https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos
   - Expected file: `Datasets/Lab1/pcos_clean.csv`
   - Note: exported from the `Full_new` sheet of `PCOS_data_without_infertility.xlsx` (541 rows, 44 columns; fixed `"1.99."` -> `1.99` in `II beta-HCG` and cleared `"a"` in `AMH` so ML.NET treats it as a missing value).

2. **Lab 2 & Lab 4 — Water Potability**
   - Source: https://www.kaggle.com/datasets/adityakadiwal/water-potability
   - Expected file: `Datasets/Lab2/water_potability.csv`

3. **Lab 3 — SKAB (Skoltech Anomaly Benchmark)**
   - Source: https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab
   - Expected folders: `Datasets/Lab3/SKAB/valve1/*.csv` and `Datasets/Lab3/SKAB/valve2/*.csv`

## How to run

Run commands from the `BigDataMlLabs` folder (always run the trainer/exporter first so the model file exists in `Models/`).
