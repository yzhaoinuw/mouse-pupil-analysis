"""Audit test recordings against labeled sessions and materialized fold images."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def fingerprint(path):
    """Compare decoded grayscale pixels and dimensions, independent of PNG encoding."""
    with Image.open(path) as image:
        gray = image.convert("L")
        return (gray.size, hashlib.sha256(gray.tobytes()).hexdigest())


def normalize(name):
    return name.replace("_pupil_recording", "").replace(" pupil recording", "")


def main():
    output = REPO / "images_test_prediction"
    output.mkdir(exist_ok=True)
    manifest_path = REPO / "training_data_split.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sessions = {s["session"]: s for s in manifest["sessions"]}
    label_index, fold_index = defaultdict(set), defaultdict(set)
    labeled_counts, fold_counts = Counter(), Counter()
    for path in sorted((REPO / "labeled_frames").glob("*/images/*.png")):
        session = path.parents[1].name
        label_index[fingerprint(path)].add(session)
        labeled_counts[session] += 1
    for path in sorted((REPO / "folds").glob("*/images/*/*.png")):
        session = path.parent.name
        fold_index[fingerprint(path)].add(session)
        fold_counts[session] += 1
    groups = defaultdict(list)
    ignored = ("predicted_masks", "central_component_preview", "results", "preview")
    for directory in sorted((REPO / "images_test").iterdir()):
        if not directory.is_dir() or directory.name.lower().startswith(ignored):
            continue
        for path in sorted(directory.rglob("*.png")):
            recording = re.sub(r"_\d+$", "", path.stem)
            groups[(directory.name, recording)].append(path)
    rows = []
    for (directory, recording), paths in groups.items():
        name = normalize(recording)
        candidates = [s for s in sessions if name.startswith(normalize(s))]
        candidates.sort(key=len, reverse=True)
        candidate = candidates[0] if candidates else ""
        # A broad parent key cannot identify one timestamp when siblings have
        # explicit timestamp-specific assignments. Keep such matches ambiguous.
        ambiguous = bool(
            candidate
            and re.search(r"\d{4}-\d{2}-\d{2}T", name)
            and not re.search(r"\d{4}-\d{2}-\d{2}T", candidate)
            and any(
                normalize(s).startswith(normalize(candidate) + "_")
                and re.search(r"\d{4}-\d{2}-\d{2}T", s)
                for s in sessions
            )
        )
        identical_labeled, identical_fold = Counter(), Counter()
        matched_source_labels = matched_source_folds = 0
        for path in paths:
            digest = fingerprint(path)
            labels, folds = label_index.get(digest, set()), fold_index.get(digest, set())
            identical_labeled.update(labels)
            identical_fold.update(folds)
            matched_source_labels += bool(labels)
            matched_source_folds += bool(folds)
        row = {
            "input_folder": directory,
            "recording_prefix": recording,
            "input_images": len(paths),
            "candidate_session": candidate,
            "session_match": (
                "ambiguous_parent_only"
                if ambiguous
                else "session_key_prefix" if candidate else "no_session_key_match"
            ),
            "assigned_fold": sessions[candidate]["fold"] if candidate else "",
            "assigned_holdout": sessions[candidate].get("holdout", False) if candidate else "",
            "manifest_session_pairs": sessions[candidate]["n_images"] if candidate else 0,
            "current_labeled_session_images": labeled_counts[candidate] if candidate else 0,
            "current_fold_session_images": fold_counts[candidate] if candidate else 0,
            "pixel_identical_labeled_inputs": matched_source_labels,
            "pixel_identical_fold_inputs": matched_source_folds,
            "pixel_match_labeled_sessions": dict(identical_labeled),
            "pixel_match_fold_sessions": dict(identical_fold),
        }
        rows.append(row)
        print(
            f"Audited {directory}: {recording}: {len(paths)} inputs, {row['session_match']}, exact fold images {matched_source_folds}",
            flush=True,
        )
    drift = [
        {
            "session": s,
            "manifest_pairs": data["n_images"],
            "labeled_images": labeled_counts[s],
            "fold_images": fold_counts[s],
        }
        for s, data in sessions.items()
        if data["n_images"] != fold_counts[s] or data["n_images"] != labeled_counts[s]
    ]
    report = {
        "input_images": sum(r["input_images"] for r in rows),
        "input_folders": len({r["input_folder"] for r in rows}),
        "manifest_pairs": manifest["n_images"],
        "labeled_images": sum(labeled_counts.values()),
        "fold_images_including_holdout": sum(fold_counts.values()),
        "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "method": "Longest session-key prefix after removing pupil_recording text; broad parent matches with timestamp-specific siblings are ambiguous. Exact frame overlap uses dimensions plus decoded grayscale SHA-256.",
        "limits": "Session membership does not prove every input frame was used for training. Different crops, preprocessing, or compression may prevent pixel-identity matches. The packaged all-labeled checkpoint records 615 pairs but no split-manifest hash; current folds alone cannot prove its historical exact training inputs.",
        "fold_drift": drift,
        "recordings": rows,
    }
    (output / "session_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "session_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()} for row in rows
        )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "input_images",
                    "input_folders",
                    "manifest_pairs",
                    "labeled_images",
                    "fold_images_including_holdout",
                    "fold_drift",
                )
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
