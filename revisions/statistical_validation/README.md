# Paired bootstrap comparison of BME280 estimates

Table S6 and Figure S7 compare the ridge and LSTM errors at the same observations in the first refrigerator. The holdout and prospective datasets are analysed separately. Positive differences (ridge minus LSTM) favour the LSTM.

Run from this directory with the packages in `requirements.txt`:

```sh
python paired_model_comparison.py
python plot_figure_s7.py
```

The paired files contain measured P1 temperatures, the original BME280 LSTM estimates and ridge estimates reconstructed with the original 60-observation feature windows, ridge model and scalers. The script checks the timestamps, segment identifiers, measurements and LSTM estimates against the original prediction exports before resampling.

The procedure draws 5,000 paired, non-circular moving-block bootstrap replicates with seed 42. Each segment retains its length. The same block starts apply to both estimators and both error measures. The primary block length is 240 observations; the other lengths are 60, 120 and 480. The 2.5th and 97.5th percentiles give the confidence limits in `results/bootstrap_intervals.csv`.
