"""Paired, non-circular moving-block bootstrap for Table S6 and Figure S7."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPS = 5000


def paired_losses(split):
    pairs = pd.read_csv(
        HERE / "paired_predictions" / f"{split}_paired_original_predictions.csv",
        float_precision="round_trip",
        parse_dates=["Time_stamp"],
    )
    published = pd.read_csv(
        HERE.parents[1]
        / "outputs"
        / "publication"
        / "predictions"
        / f"{split}_bme280_predictions.csv",
        float_precision="round_trip",
        parse_dates=["Time_stamp"],
    )
    for col, original in [
        ("Time_stamp", "Time_stamp"),
        ("source_segment_id", "source_segment_id"),
        ("T_P1", "T_P1_true_C"),
        ("T_P1_hat_lstm_original", "T_P1_predicted_C"),
    ]:
        np.testing.assert_array_equal(pairs[col], published[original])
    if not (pairs.Time_stamp.is_monotonic_increasing and pairs.Time_stamp.is_unique):
        raise ValueError("Expected unique, ordered timestamps")
    group = pairs.Time_stamp.diff().dt.total_seconds().gt(90).cumsum()
    np.testing.assert_array_equal(group, pairs.segment_id)
    segments = []
    for sid, frame in pairs.groupby("source_segment_id", sort=False):
        ridge = frame.T_P1_hat_ridge_reconstructed - frame.T_P1
        lstm = frame.T_P1_hat_lstm_original - frame.T_P1
        losses = np.column_stack((ridge**2, lstm**2, abs(ridge), abs(lstm)))
        if not np.isfinite(losses).all() or frame.segment_id.nunique() != 1:
            raise ValueError(f"Invalid paired observations in segment {sid}")
        segments.append((sid, losses))
    return segments


def bootstrap(segments, length, rng):
    # Shared block starts for both models and both losses. The last drawn full
    # block is truncated as needed to preserve each segment's original length.
    sums = np.zeros((REPS, 4))
    for _, vals in segments:
        n = len(vals)
        q, rem = divmod(n, length)
        if q == 0:
            raise ValueError("Block length exceeds segment length")
        prefix = np.vstack([np.zeros(4), vals.cumsum(axis=0)])
        starts = rng.integers(0, n - length + 1, size=(REPS, q + bool(rem)))
        s = starts[:, :q]
        sums += (prefix[s + length] - prefix[s]).sum(axis=1)
        if rem:
            s = starts[:, -1]
            sums += prefix[s + rem] - prefix[s]
    z = sums / sum(len(v) for _, v in segments)
    return np.sqrt(z[:, 0]) - np.sqrt(z[:, 1]), z[:, 2] - z[:, 3]


def main():
    rng = np.random.default_rng(42)
    rows = []
    for split in ["holdout", "prospective"]:
        segments = paired_losses(split)
        mse_r, mse_l, mae_r, mae_l = np.concatenate([x for _, x in segments]).mean(
            axis=0
        )
        differences = [np.sqrt(mse_r) - np.sqrt(mse_l), mae_r - mae_l]
        for length in [60, 120, 240, 480]:
            samples = bootstrap(segments, length, rng)
            for metric, difference, draws in zip(
                ["rmse", "mae"], differences, samples, strict=True
            ):
                lower, upper = np.quantile(draws, [0.025, 0.975])
                rows.append(
                    dict(
                        dataset=split,
                        metric=metric,
                        block_observations=length,
                        observed_difference_C=difference,
                        lower_95_C=lower,
                        upper_95_C=upper,
                        primary=length == 240,
                    )
                )
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "bootstrap_intervals.csv", index=False)


if __name__ == "__main__":
    main()
