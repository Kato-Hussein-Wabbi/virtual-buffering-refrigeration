# LSTM sensitivity analyses

Tables S7 and S8 use the first refrigerator. The two seed-42 reference models are the original checkpoints in `outputs/models/`. The `models/` directory here contains the 20 additional checkpoints used in the tables.

## Reproduce the tables

Use the Python environment in the repository's `requirements.txt` and run from the repository root:

```sh
python revisions/sensitivity/evaluate.py
```

The script reads the three original one-minute CSV datasets, rebuilds the input features and training scalers, and evaluates the saved checkpoints. It does not train models. Run it with the original reference checkpoints, before replacing any notebook outputs.

- `results/table_s7.csv`: holdout and prospective RMSE and MAE for seeds 42–46, with the mean, sample standard deviation and range across the five seeds. Summary statistics use unrounded errors.
- `results/table_s8.csv`: validation, holdout and prospective RMSE (MAE) in °C and the two evaluation counts. Each row varies one parameter. The same reference result appears once for each parameter.

A gap longer than 90 seconds starts a new segment. Segments 1–86 supply training data, 87–90 validation data, 91–93 holdout data and 94 prospective data. Rolling and exponential features restart in each segment. Scalers use training data only. Evaluation starts at the first complete input window of each segment, so the number of estimates varies with sequence length.

The reference lengths are 120 observations for BLE and 60 for BME280. Table S8 compares 60, 120 and 180 observations for BLE and 30, 60 and 120 for BME280. Fast exponential moving-average time constants are 2, 5 and 10 minutes; slow time constants are 40, 80 and 160 minutes. Reference values are 5 and 80 minutes. All temporal comparisons use seed 42.

## Optional training

To train one configuration separately, specify a pathway, configuration and new output directory. For example:

```sh
python revisions/sensitivity/train.py bme280_input fast_2 /tmp/bme_fast_2
```

Pathways are `refrigerator_ble_input` and `bme280_input`. Use `reference` for seed 42 with the original settings. Other configuration names correspond to checkpoint filenames without `.keras`. The training script saves the checkpoint with the lowest validation loss. It does not replace the archived models. Training can vary across hardware and software versions.
