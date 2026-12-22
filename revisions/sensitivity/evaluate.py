"""Re-evaluate the reported training seeds and temporal settings (Tables S7 and S8)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
from tensorflow import keras

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PATHWAYS = {
    "refrigerator_ble_input": ("fridge_current_C", 120, (60, 120, 180)),
    "bme280_input": ("CEN_C", 60, (30, 60, 120)),
}


def read_segments(folder):
    def split(name):
        df = pd.read_csv(
            folder / f"{name}_dataset.csv",
            parse_dates=["Time_stamp"],
            float_precision="round_trip",
        ).sort_values("Time_stamp")
        intervals = df.Time_stamp.diff().dt.total_seconds()
        if intervals.eq(0).any():
            raise ValueError("Duplicate timestamps")
        return [g for _, g in df.groupby(intervals.gt(90).cumsum())]

    dev = split("development")
    sets = {
        "training": dev[:86],
        "validation": dev[86:],
        "holdout": split("holdout"),
        "prospective": split("prospective_challenge"),
    }
    for segments, expected in zip(
        sets.values(), [(86, 224493), (4, 56078), (3, 26810), (1, 2844)], strict=True
    ):
        if (len(segments), sum(map(len, segments))) != expected:
            raise ValueError("Check the data partitions against the first submission")
    return sets


def features(s, fast, slow):
    means, deviations = (
        ((15, 30), (15, 30)) if s.name == "fridge_current_C" else ((5,), (15,))
    )
    cols = [s]
    cols.extend(s.rolling(k, min_periods=1).mean() for k in means)
    cols.extend(s.rolling(k, min_periods=1).std(ddof=0) for k in deviations)
    for tau in (fast, slow):
        cols.append(s.ewm(alpha=1 - np.exp(-1 / tau), adjust=False).mean())
    cols.append((s - cols[-1]).clip(-3, 3))
    return np.column_stack(cols).astype(np.float32)


def prepare(sets, key, length, fast, slow, splits):
    sensor = PATHWAYS[key][0]
    # Fit each input row once, using only training segments supporting a full window.
    train = sets["training"]
    fit = [features(g[sensor], fast, slow) for g in train if len(g) >= length]
    xscale = RobustScaler(quantile_range=(10, 90)).fit(np.concatenate(fit))
    yscale = StandardScaler().fit(
        np.concatenate([g.P1 for g in train]).astype(np.float32)[:, None]
    )
    data = {}
    for split in splits:
        x, y = [], []
        for g in sets[split]:
            if len(g) < length:
                continue
            scaled = xscale.transform(features(g[sensor], fast, slow))
            windows = np.lib.stride_tricks.sliding_window_view(scaled, length, axis=0)
            x.append(windows.transpose(0, 2, 1))
            y.append(g.P1.to_numpy(dtype=np.float32)[length - 1 :])
        data[split] = np.concatenate(x), np.concatenate(y)
    return data, yscale


def configurations(key):
    _, length, windows = PATHWAYS[key]
    yield "reference", length, 5, 80
    for seed in range(43, 47):
        yield f"seed_{seed}", length, 5, 80
    for k in windows:
        if k != length:
            yield f"window_{k}", k, 5, 80
    for k in (2, 10):
        yield f"fast_{k}", length, k, 80
    for k in (40, 160):
        yield f"slow_{k}", length, 5, k


def score(key, setting, sets):
    name, length, fast, slow = setting
    if name == "reference":
        path = (
            ROOT / "outputs" / "models" / key / "checkpoints" / f"best_{key}_lstm.keras"
        )
    else:
        path = HERE / "models" / key / f"{name}.keras"
    splits = (
        ["holdout", "prospective"]
        if name.startswith("seed_")
        else ["validation", "holdout", "prospective"]
    )
    data, scale = prepare(sets, key, length, fast, slow, splits)
    keras.backend.clear_session()
    model = keras.models.load_model(path, compile=False)
    metrics = {}
    for split, (x, y) in data.items():
        pred = model.predict(x, batch_size=2048, verbose=0)
        error = scale.inverse_transform(pred.astype(float)).ravel() - y
        if not np.isfinite(error).all():
            raise ValueError(f"Invalid estimates for {key} {name}")
        metrics[split] = (np.sqrt(np.mean(error**2)), np.mean(abs(error)), len(y))
    return metrics


def write_tables(all_scores, out):
    seeds, temporal = [], []
    for key, results in all_scores.items():
        label = "BLE" if key == "refrigerator_ble_input" else "BME280"
        rows = []
        for seed in range(42, 47):
            m = results["reference" if seed == 42 else f"seed_{seed}"]
            values = [v for k in ("holdout", "prospective") for v in m[k][:2]]
            rows.append(values)
            seeds.append([label, seed, *[f"{v:.2f}" for v in values]])
        cols = np.array(rows).T
        seeds.append(
            [
                label,
                "Mean ± SD",
                *[f"{x.mean():.2f} ± {x.std(ddof=1):.2f}" for x in cols],
            ]
        )
        seeds.append([label, "Range", *[f"{x.min():.2f}–{x.max():.2f}" for x in cols]])

        _, window, windows = PATHWAYS[key]
        for factor, parameter, unit, reference, settings in [
            ("window", "Sequence length", "obs.", window, windows),
            ("fast", "Fast EMA", "min", 5, (2, 5, 10)),
            ("slow", "Slow EMA", "min", 80, (40, 80, 160)),
        ]:
            for value in settings:
                name = "reference" if value == reference else f"{factor}_{value}"
                scores = [
                    results[name][s] for s in ("validation", "holdout", "prospective")
                ]
                temporal.append(
                    [
                        label,
                        parameter,
                        f"{value} {unit}",
                        *[f"{r:.3f} ({a:.3f})" for r, a, n in scores],
                        scores[1][2],
                        scores[2][2],
                    ]
                )

    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(
        seeds,
        columns=[
            "Pathway",
            "Seed",
            "Holdout RMSE (°C)",
            "Holdout MAE (°C)",
            "Prospective RMSE (°C)",
            "Prospective MAE (°C)",
        ],
    ).to_csv(out / "table_s7.csv", index=False)
    pd.DataFrame(
        temporal,
        columns=[
            "Pathway",
            "Parameter varied",
            "Value",
            "Validation RMSE (MAE)",
            "Holdout RMSE (MAE)",
            "Prospective RMSE (MAE)",
            "Holdout n",
            "Prospective n",
        ],
    ).to_csv(out / "table_s8.csv", index=False)


def main():
    sets = read_segments(ROOT / "data")
    results = {}
    for key in PATHWAYS:
        results[key] = {}
        for setting in configurations(key):
            name = setting[0]
            print(key, name, flush=True)
            results[key][name] = score(key, setting, sets)
    write_tables(results, HERE / "results")


if __name__ == "__main__":
    main()
