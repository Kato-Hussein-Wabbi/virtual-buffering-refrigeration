"""Evaluate the frozen LSTMs in the B22 refrigerator (Section 3.6)."""

from pathlib import Path
from hashlib import sha256

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from figure_6 import draw


HERE = Path(__file__).resolve().parent
MINUTE = pd.Timedelta(minutes=1)
GAP = pd.date_range("2026-12-18 15:06", periods=2, freq="min")


def load_models(root):
    # Use the file digests from the first submission, even after a notebook rerun.
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the v1.0.0 file: {name}")

    def load(key):
        folder = root / "outputs" / "models" / key
        net = keras.models.load_model(
            folder / "checkpoints" / f"best_{key}_lstm.keras", compile=False
        )
        x = joblib.load(folder / "scalers" / "scaler_X.joblib")
        y = joblib.load(folder / "scalers" / "scaler_y_p1.joblib")
        return net, x, y

    return load("refrigerator_ble_input"), load("bme280_input")


def predict(signal, model):
    """Use the feature order, precision and window endpoints of the training notebook."""
    net, x_scale, y_scale = model
    window, width = net.input_shape[1:]
    means, deviations = ((15, 30), (15, 30)) if window == 120 else ((5,), (15,))
    columns = [signal]
    columns.extend(signal.rolling(k, min_periods=1).mean() for k in means)
    columns.extend(signal.rolling(k, min_periods=1).std(ddof=0) for k in deviations)
    for tau in (5, 80):
        columns.append(signal.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean())
    columns.append((signal - columns[-1]).clip(-3, 3))
    features = np.column_stack(columns).astype(np.float32)
    if features.shape[1] != width or not np.isfinite(features).all():
        raise ValueError("Invalid temperature features")
    scaled = x_scale.transform(features)
    windows = np.lib.stride_tricks.sliding_window_view(scaled, window, axis=0)
    output = net.predict(windows.transpose(0, 2, 1), batch_size=896, verbose=0)
    estimates = y_scale.inverse_transform(output.astype(float)).ravel()
    return pd.Series(estimates, index=signal.index[window - 1 :])


def bme_estimates(signal, model):
    estimates = predict(signal, model)
    # At the gap itself the next observation is unknown. From 15:08 onward,
    # both endpoints of the interpolated history are available.
    past = signal.loc[: GAP[-1]].copy()
    past.loc[GAP] = signal.at[GAP[0] - MINUTE]
    estimates.loc[GAP] = predict(past, model).loc[GAP]
    return estimates


def postprocess(signal, estimates):
    """Apply the three BLE rules in supplementary table S9, in time order."""
    a5, a15, a80 = -np.expm1(-1 / np.array([5.0, 15.0, 80.0]))
    fast = thermal = slow = previous = signal.iloc[0]
    last_step = rises = interval = 0
    last_cold = -80
    wait = start = floor = None
    correction = reduction = 0.0
    result = []
    for t, (stamp, value) in enumerate(signal.items()):
        fast += a5 * (value - fast)
        thermal += a15 * (fast - thermal)
        slow += a80 * (value - slow)

        if value != previous:
            rises = rises + 1 if value - previous == 1 else 0
            interval = t - last_step
            last_step = t
            previous = value
            if not rises:
                start = floor = None
            wait = max(interval, 15) if rises >= 2 and value < 2 else None
        if value < 2:
            last_cold = t
        age = t - last_step

        # During cold recovery, project from the last confirmed upward steps.
        if age == wait:
            start, anchor = t, thermal
        if start is not None:
            elapsed = t - start
            if elapsed >= 120:
                start = floor = wait = None
            elif wait is not None and age >= wait:
                floor = anchor + min(3, -80 / wait * np.expm1(-elapsed / 80))

        if stamp not in estimates.index:
            continue
        departure = estimates.at[stamp] - thermal
        limited = thermal + departure / (1 + abs(departure))
        target = 0 if floor is None else max(0, floor - limited)
        correction += a5 * (target - correction)
        recovered = limited + correction

        # A plateau is assessed only from step intervals already observed.
        plateau = (
            rises >= 2
            and interval >= 15
            and interval + age >= 30
            and fast > slow
            and t - last_cold >= 80
        )
        excess = recovered - (thermal + slow) / 2
        target = min(1, max(0, excess)) if plateau else 0
        reduction += a5 * (target - reduction)
        result.append(recovered - reduction)
    return pd.Series(result, index=estimates.index)


def alarms(series, cold):
    """Return the start, activation and last qualifying time of each alarm."""
    duration = pd.Timedelta(minutes=60 if cold else 600)
    active = series <= -0.5 if cold else series >= 8
    gaps = series.index.to_series().diff() > pd.Timedelta(seconds=90)
    groups = (gaps | ~active).cumsum()
    episodes = []
    for _, run in series[active].groupby(groups):
        times = run.index
        after = times[times > times[0] + duration]
        if len(after):
            episodes.append((times[0], after[0], times[-1]))
    return episodes


def evaluate(data):
    pathways = [
        ("BLE", "P2", "BLE_LSTM_C"),
        ("BLE_postprocessed", "P2", "BLE_processed_C"),
        ("Centre", "P2", "CEN_LSTM_C"),
        ("Lower_front_right", "P1", "RFL_LSTM_C"),
    ]
    for name, probe, column in pathways:
        paired = data.loc[
            ~data.index.isin(GAP), ["DDL_" + probe + "_C", column]
        ].dropna()
        ref, est = (paired[k] for k in paired)
        row = dict(
            pathway=name,
            probe=probe,
            n=len(ref),
            rmse_C=np.sqrt(((est - ref) ** 2).mean()),
        )
        if column != "BLE_LSTM_C":
            for kind, cold in [("cold", True), ("hot", False)]:
                observed = ref < 2 if cold else ref > 8
                detected = est < 2 if cold else est > 8
                hits = (observed & detected).sum()
                row[kind + "_reference_min"] = observed.sum()
                row[kind + "_identified_min"] = hits
                row[kind + "_identified_pct"] = 100 * hits / observed.sum()
                actual = alarms(ref, cold)
                predicted = alarms(est, cold)
                row[kind + "_reference_alarms"] = len(actual)
                row[kind + "_estimated_alarms"] = len(predicted)
                # Each B22 series has at most one alarm of each type.
                if max(len(actual), len(predicted)) > 1:
                    raise ValueError("Multiple alarms require episode-level pairing")
                matched = 0
                if actual and predicted:
                    a, b = actual[0], predicted[0]
                    if max(a[0], b[0]) <= min(a[2], b[2]):
                        matched = 1
                        row[kind + "_reference_activation"] = a[1]
                        row[kind + "_estimated_activation"] = b[1]
                        row[kind + "_delay_min"] = (b[1] - a[1]) / MINUTE
                row[kind + "_matched"] = matched
                row[kind + "_missed"] = len(actual) - matched
                row[kind + "_false_positive"] = len(predicted) - matched
        yield row


def main(root, out):
    data = pd.read_csv(
        HERE / "b22.csv",
        index_col="Time_stamp",
        parse_dates=["Time_stamp"],
        float_precision="round_trip",
    )
    if not data.index.equals(
        pd.date_range("2026-12-16 21:16", "2026-12-19 15:28", freq="min")
    ):
        raise ValueError("Expected the continuous B22 record at one-minute intervals")
    ble, bme = load_models(root)
    signal = data["fridge_current_C"]
    if not signal.loc[GAP[0] - MINUTE : GAP[-1] + MINUTE].eq(3).all():
        raise ValueError("Unexpected BLE values across the recording gap")
    raw = predict(signal, ble)
    data["BLE_LSTM_C"] = raw
    data["BLE_processed_C"] = postprocess(signal, raw)
    data["CEN_LSTM_C"] = bme_estimates(data["CEN_C"], bme)
    data["RFL_LSTM_C"] = bme_estimates(data["RFL_C"], bme)

    results = pd.DataFrame(evaluate(data))
    out.mkdir(exist_ok=True, parents=True)
    results.to_csv(out / "metrics.csv", index=False)
    data[["BLE_LSTM_C", "BLE_processed_C", "CEN_LSTM_C", "RFL_LSTM_C"]].dropna(
        how="all"
    ).to_csv(out / "predictions.csv")
    print(results[["pathway", "probe", "n", "rmse_C"]].to_string(index=False))
    data.loc[GAP, ["DDL_P1_C", "DDL_P2_C"]] = np.nan
    draw(data, out / "figure_6.pdf")


if __name__ == "__main__":
    main(HERE.parents[1], HERE / "results")
