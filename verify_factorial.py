"""Recompute all 320 held-out factorial scores from the exported probabilities."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from itertools import product

import numpy as np
from run_factorial import DATASETS, SEEDS, SWITCHES
from runtime_r1 import file_hash, metric_set


def verify(run, expected_ids, expected_labels, split_hash, ds, target, bits, seed):
    summary = json.loads((run / "summary.json").read_text())
    c = summary["config"]
    if (summary["dataset"], summary["label_mode"], summary["modules"], summary["seed"]) != (ds, target, bits, seed):
        raise ValueError(f"{run.name}: wrong run identity")
    if (not summary["completed"] or summary["pilot"] or summary["split_hash"] != split_hash
            or c["checkpoint_rule"] != "best_macro_f1" or c["relia_target_mode"] != "agreement_consistency"):
        raise ValueError(f"{run.name}: unexpected protocol")
    hist = [json.loads(line) for line in (run / "history.jsonl").read_text().splitlines()]
    chosen = max((h for h in hist if h["validation"] is not None), key=lambda h: h["validation"]["f1_macro"])
    if len(hist) != 40 or chosen["epoch"] != summary["best_epoch"]:
        raise ValueError(f"{run.name}: wrong epoch or incomplete history")
    pred = run / "test_predictions.csv"
    meta = json.loads((run / "test_prediction_metadata.json").read_text())
    if file_hash(pred) != meta["csv_sha256"]:
        raise ValueError(f"{run.name}: prediction checksum mismatch")
    with pred.open() as h:
        rows = list(csv.DictReader(h))
    keys = [(r["feature_row"], r["song_id"], r["content_group_id"], r["clip_id"]) for r in rows]
    labels = np.array([int(r["y_true"]) for r in rows])
    if keys != expected_ids or not np.array_equal(labels, expected_labels):
        raise ValueError(f"{run.name}: held-out identity or ground truth differs")
    prob = np.array([float(r["p_positive"]) for r in rows])
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError(f"{run.name}: invalid probabilities")
    metrics = metric_set(labels, prob)
    for key in ("macro_f1", "accuracy", "positive_f1", "auroc", "brier", "ece_10_equal_width"):
        if not np.isclose(metrics[key], summary["test"][key], rtol=0, atol=1e-7):
            raise ValueError(f"{run.name}: {key} differs from the archived score")
    return metrics["macro_f1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grouped = []
    for ds in DATASETS:
        path = args.manifests / (ds + ".csv")
        split_hash = file_hash(path)
        with path.open() as f:
            held = [r for r in csv.DictReader(f) if r["split"] == "test"]
        ids = [(r["feature_row"], r["song_id"], r["content_group_id"], r["clip_id"]) for r in held]
        for target, bits in product(("a", "v"), SWITCHES):
            column = "arousal" if target == "a" else "valence"
            truth = np.array([float(r[column]) > (0.5 if ds == "pmemo" else 0) for r in held])
            scores = [verify(args.runs / f"E1_{ds}_{target}_{bits}_default_s{seed}", ids, truth,
                             split_hash, ds, target, bits, seed) for seed in SEEDS]
            grouped.append((ds, target, bits, *scores, mean(scores), stdev(scores)))
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("dataset", "target", "modules", *SEEDS, "mean_macro_f1", "sample_sd"))
        writer.writerows(grouped)


if __name__ == "__main__":
    main()
