"""Rebuild the four frozen row manifests from public group metadata and local arrays."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

DATASETS = ("memo", "songs1000", "pmemo", "deam")
PROTOCOL = Path(__file__).resolve().parent / "protocol" / "content_v5"
FIELDS = ("dataset", "feature_row", "song_id", "clip_id", "segment_start", "segment_end",
          "arousal", "valence", "provenance_status", "split", "content_group_id")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def prepare(dataset, data_root, output):
    source = PROTOCOL / dataset
    audit_path = source / (dataset + ".audit.json")
    identity_path = source / (dataset + ".content_identity.json")
    audit = json.loads(audit_path.read_text())
    if digest(identity_path) != audit["content_identity_sha256"]:
        raise ValueError("Content-group identity differs from the revision record")
    arrays = {}
    for kind, record in audit["files"].items():
        path = data_root / record["relative_path"]
        if path.stat().st_size != record["size_bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Input file differs from the frozen archive: {path}")
        if kind.startswith("label_"):
            arrays[kind] = np.load(path, allow_pickle=False).reshape(-1)

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        manifest = folder / (dataset + ".csv")
        owners = {}
        next_row = 0
        with manifest.open("w", newline="", encoding="utf-8") as dst, (source / "song_rows.csv").open() as src:
            writer = csv.writer(dst)
            writer.writerow(FIELDS)
            for s in csv.DictReader(src):
                if int(s["first_row"]) != next_row:
                    raise ValueError("The feature rows are discontinuous")
                split = s["split"]
                for key in (s["song_id"], s["content_group_id"]):
                    if owners.setdefault(key, split) != split:
                        raise ValueError(f"{key} occurs in multiple partitions")
                step = float(s["step_s"])
                for offset in range(int(s["rows"])):
                    start = float(s["first_start_s"]) + offset * step
                    writer.writerow((dataset, next_row, s["song_id"], f"{s['clip_prefix']}:{next_row:06d}",
                                     start, start + step, float(arrays["label_a"][next_row]),
                                     float(arrays["label_v"][next_row]), s["provenance_status"],
                                     split, s["content_group_id"]))
                    next_row += 1
        if next_row != audit["rows"] or digest(manifest) != audit["manifest_sha256"]:
            raise ValueError(f"Reconstructed {dataset} manifest differs from the training manifest")
        for path in (identity_path, audit_path):
            shutil.copyfile(path, folder / path.name)
        for path in (identity_path, audit_path, manifest):
            os.replace(folder / path.name, output / path.name)
    print(f"{dataset}: {next_row} rows, {audit['content_group_count']} independent groups, {audit['manifest_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("manifests"))
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Repeat to select corpora; defaults to all four.")
    args = parser.parse_args()
    for dataset in args.dataset or DATASETS:
        prepare(dataset, args.data_root, args.output)
