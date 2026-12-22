"""Excursion classification and retrospective alarm agreement (Table 2 and Section 3.4)."""

import argparse
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import groupby
from math import isfinite
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
SPLITS = {
    "holdout": ("holdout_dataset", 91),
    "prospective": ("prospective_challenge_dataset", 94),
}
WINDOWS = {"ble": 120, "bme280": 60}
GAP = timedelta(seconds=90)


class Reading(NamedTuple):
    time: datetime
    reference: float
    estimate: float
    setpoint: float


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        previous = None
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row["Time_stamp"])
            if previous is not None and stamp <= previous:
                raise ValueError(f"Unordered or duplicate timestamp: {path} at {stamp}")
            previous = stamp
            yield stamp, row


def paired_segments(root, split, pathway):
    """Check the window endpoints and pair each estimate with its measured P1."""
    name, segment = SPLITS[split]
    export = (
        root
        / "outputs"
        / "publication"
        / "predictions"
        / f"{split}_{pathway}_predictions.csv"
    )
    predictions = dict(read(export))
    previous = None
    position = 0
    block = []
    for stamp, row in read(root / "data" / f"{name}.csv"):
        if previous is not None and stamp - previous > GAP:
            if block:
                yield block
            segment += 1
            block = []
            position = 0
        previous = stamp
        position += 1
        if position < WINDOWS[pathway]:
            continue
        pred = predictions.pop(stamp, None)
        if pred is None or int(pred["source_segment_id"]) != segment:
            raise ValueError(f"Missing or misaligned prediction at {stamp}")
        pair = Reading(
            stamp,
            float(row["P1"]),
            float(pred["T_P1_predicted_C"]),
            float(row["fridge_set_C"]),
        )
        if not all(map(isfinite, pair[1:])) or pair.reference != float(
            pred["T_P1_true_C"]
        ):
            raise ValueError(f"Invalid pair or different P1 measurement at {stamp}")
        block.append(pair)
    if predictions:
        raise ValueError(f"Unexpected prediction endpoints in {export}")
    if block:
        yield block


def excursions(records, state):
    """One minute per paired observation, as in the primary analysis."""
    outside = (lambda x: x < 2) if state == "cold" else (lambda x: x > 8)
    hits = missed = extra = 0
    for row in records:
        ref = outside(row.reference)
        est = outside(row.estimate)
        hits += ref and est
        missed += ref and not est
        extra += est and not ref
    return hits, missed, extra


def percent(n, total):
    return 100 * n / total if total else None


def table_row(records, state):
    hits, missed, extra = excursions(records, state)
    return dict(
        reference_min=hits + missed,
        ppv_pct=percent(hits, hits + extra),
        missed_min=missed,
        missed_pct=percent(missed, hits + missed),
        false_positive_min=extra,
    )


def sensitivity(records, state):
    threshold = 2 if state == "cold" else 8
    _, missed, extra = excursions(records, state)
    _, at_missed, at_extra = excursions(
        (r for r in records if r.setpoint == threshold), state
    )
    hits, remaining, false = excursions(
        (r for r in records if r.setpoint not in (2, 8)), state
    )
    return dict(
        setpoint_C=threshold,
        share_of_missed_pct=percent(at_missed, missed),
        share_of_false_positive_pct=percent(at_extra, extra),
        ppv_excluding_both_pct=percent(hits, hits + false),
        missed_excluding_both_min=remaining,
    )


class Alarm(NamedTuple):
    start: datetime
    activation: datetime
    last: datetime


def alarms(block, field, state):
    """Replay WHO PQS E006/TR06.4, Section 4.2.13, within one continuous segment."""
    if state == "cold":
        duration = timedelta(hours=1)

        def qualifies(row):
            return getattr(row, field) <= -0.5
    else:
        duration = timedelta(hours=10)

        def qualifies(row):
            return getattr(row, field) >= 8

    for exposed, group in groupby(block, qualifies):
        if not exposed:
            continue
        times = [row.time for row in group]
        deadline = times[0] + duration
        activation = next((t for t in times if t > deadline), None)
        if activation is not None:
            yield Alarm(times[0], activation, times[-1])


def match(blocks, state):
    """Pair overlapping exposures one to one, never across segments."""
    for block in blocks:
        estimates = list(alarms(block, "estimate", state))
        used = set()
        for ref in alarms(block, "reference", state):
            candidates = [
                e for e in estimates if max(ref.start, e.start) <= min(ref.last, e.last)
            ]
            if not candidates:
                yield ref, None
                continue
            if len(candidates) > 1 or candidates[0] in used:
                raise ValueError(f"Ambiguous alarm match at {ref.start}")
            used.add(candidates[0])
            yield ref, candidates[0]
        for est in estimates:
            if est not in used:
                yield None, est


def alarm_counts(blocks, state):
    pairs = list(match(blocks, state))
    missed = sum(est is None for ref, est in pairs)
    extra = sum(ref is None for ref, est in pairs)
    hits = len(pairs) - missed - extra
    return dict(
        reference=hits + missed,
        estimated=hits + extra,
        matched=hits,
        missed=missed,
        false_positive=extra,
    )


def verify_inputs(root):
    with (root / "MANIFEST.csv").open(encoding="utf-8-sig", newline="") as stream:
        checksums = {r["relative_path"]: r["sha256"] for r in csv.DictReader(stream)}
    for split, (name, _) in SPLITS.items():
        paths = [f"data/{name}.csv"]
        paths.extend(
            f"outputs/publication/predictions/{split}_{p}_predictions.csv"
            for p in WINDOWS
        )
        for path in paths:
            if sha256((root / path).read_bytes()).hexdigest() != checksums[path]:
                raise ValueError(f"Input differs from the release manifest: {path}")


def main(root, out):
    verify_inputs(root)
    table, holdout, summary = [], [], []
    for split in SPLITS:
        for pathway in WINDOWS:
            blocks = list(paired_segments(root, split, pathway))
            records = [row for block in blocks for row in block]
            if not records:
                raise ValueError(f"No paired measurements for {split} {pathway}")
            for state in ("cold", "hot"):
                key = dict(dataset=split, pathway=pathway, state=state)
                table.append({**key, **table_row(records, state)})
                if split == "holdout":
                    holdout.append({**key, **sensitivity(records, state)})
                summary.append({**key, **alarm_counts(blocks, state)})

    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("table_2", table),
        ("holdout_sensitivity", holdout),
        ("alarm_summary", summary),
    ]:
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    main(args.repo, args.out)
