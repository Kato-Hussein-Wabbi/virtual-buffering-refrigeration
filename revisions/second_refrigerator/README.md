# LSTM transfer to a second refrigerator

Section 3.6 and Figure 6 use one continuous record from a 22 L B22 refrigerator. The two LSTMs and their scalers are those distributed with the first submission (v1.0.0). No model was retrained. The BLE post-processing rules in supplementary table S9 were developed after examining the B22 temperature profiles. Their effect on this record is a retrospective comparison.

## Reproduction

Use the repository's `requirements.txt` and the original files under `outputs/models/`. Run from the repository root:

```sh
python revisions/second_refrigerator/evaluate.py
```

The script checks the six original model and scaler files against `SHA256SUMS` before loading them. Run this evaluation before regenerating models with the training notebook. A fresh notebook run can replace those files.

## Measurements and estimates

`b22.csv` contains 3,973 one-minute records from 16 to 19 December 2026. Temperatures are in °C. Event labels and times annotate Figure 6 and do not enter the models.

| Input | Glycol-buffered reference | First estimate | Scored pairs |
|---|---|---|---:|
| Refrigerator report (`fridge_current_C`) | Centre (`DDL_P2_C`) | 16 Dec 23:15 | 3,852 |
| Centre BME280 (`CEN_C`) | Centre (`DDL_P2_C`) | 16 Dec 22:15 | 3,912 |
| Lower front-right BME280 (`RFL_C`) | Corner (`DDL_P1_C`) | 16 Dec 22:15 | 3,912 |

The BLE and BME280 models require 120 and 60 observations, respectively. The same BME280 model was applied at both locations. The BLE rules use only current and preceding refrigerator readings and the frozen model output.

The aligned record contains interpolated sensor values at 21:21 and 21:23 on 16 December, before the first estimates. At 15:06 and 15:07 on 18 December, the estimates use the last available input. The BLE reading remained at 3 °C. From 15:08, both endpoints of the gap were available for interpolation. The two gap minutes are excluded from scoring and the plotted reference traces; predicted temperatures remain continuous.

## Outputs

- `results/predictions.csv`: time-aligned estimates. Blank initial BLE entries reflect the longer input window.
- `results/metrics.csv`: RMSE before and after BLE post-processing and at both BME280 locations. Excursion and alarm results apply to the three traces in Figure 6 only.
- `results/figure_6.pdf`: temperature measurements and estimates, with the 2–8 °C storage range shaded green.

Excursion agreement is the percentage of reference minutes below 2 °C or above 8 °C classified in the same state. Alarm timing follows WHO PQS E006/TR06.4, Section 4.2.13, using the same convention as the primary analysis. The first qualifying sample starts the clock at zero. Activation occurs at the first qualifying observation strictly more than 60 minutes at or below −0.5 °C or 10 hours at or above 8 °C. A nonqualifying observation or a gap longer than 90 seconds ends the exposure. Alarms are paired by overlapping exposure intervals. Positive delays indicate later activation by the estimate.
