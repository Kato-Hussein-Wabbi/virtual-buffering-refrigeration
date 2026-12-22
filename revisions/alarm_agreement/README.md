# Excursion sensitivity and alarm agreement

Table 2 and Section 3.4 use measured P1 temperatures and the frozen LSTM predictions from the first refrigerator. Run from the repository root with Python 3.9 or later. No additional packages are required.

```sh
python revisions/alarm_agreement/alarm_agreement.py
```

The script checks the two datasets and four prediction files against `MANIFEST.csv`. It pairs each estimate with P1 at the same timestamp. After a recording gap longer than 90 seconds, the first estimate requires 120 observations for the refrigerator-reported pathway (BLE) or 60 for the BME280 pathway.

- `results/table_2.csv` reports excursion duration, positive predictive value (PPV), missed duration and false-positive duration. Each paired observation represents one minute. Temperatures below 2 °C are cold and those above 8 °C are hot. PPV is the percentage of estimated excursion minutes in which P1 was in the same state.
- `results/holdout_sensitivity.csv` gives the share of each disagreement type at the corresponding setpoint (2 °C for cold, 8 °C for hot). The final two columns give PPV and missed minutes after excluding both setpoints.
- `results/alarm_summary.csv` counts reference, estimated, matched, missed and false-positive alarms on the full paired records. The setpoint exclusions do not apply to alarms.

For WHO Type 1 refrigerator alarms (PQS E006/TR06.4, Section 4.2.13), the first qualifying observation starts the clock at zero. An alarm activates at the first observation strictly more than 60 minutes at or below −0.5 °C or 10 hours at or above 8 °C. The script uses elapsed time without interpolation. Each uninterrupted exposure produces at most one alarm. A nonqualifying reading or segment boundary ends the exposure. Reference and estimated exposures are evaluated independently and matched one to one by overlap within a segment. No reference alarms means sensitivity cannot be estimated.

The [second refrigerator analysis](../second_refrigerator/) reports the results for Section 3.6 separately.
