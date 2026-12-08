import argparse
import concurrent.futures
import csv
import hashlib
import json
import logging
import os
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import cv2
import numpy as np
from tqdm import tqdm

# Ensure baselines root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from config import DATASET_SPECS, SplitterConfig

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
CSV_FIELDNAMES = ["relative_path", "label", "class_name", "split"]


def compute_split_hash(rows: List[Dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hash of split assignments."""
    hasher = hashlib.sha256()
    for row in sorted(rows, key=lambda r: (r["split"], r["relative_path"])):
        line = f"{row['split']}|{row['label']}|{row['relative_path']}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def verify_single_image_opencv(abs_path: str) -> Tuple[str, bool, str]:
    """Decode one image via OpenCV (matching Jetson/Marimo runtime) to ensure zero corrupt files."""
    try:
        raw = np.fromfile(abs_path, dtype=np.uint8)
        if raw.size == 0:
            return abs_path, False, "empty file"
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None or bgr.ndim != 3 or bgr.shape[0] <= 0 or bgr.shape[1] <= 0 or bgr.shape[2] != 3:
            return abs_path, False, "cv2.imdecode returned invalid image"
        return abs_path, True, ""
    except Exception as exc:
        return abs_path, False, str(exc)


def _has_valid_official_splits(dataset_dir: Path) -> bool:
    """Return True if dataset_dir contains non-empty train/ and test/ class folders."""
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    if not (train_dir.is_dir() and test_dir.is_dir()):
        return False
    train_classes = [p for p in train_dir.iterdir() if p.is_dir()]
    test_classes = [p for p in test_dir.iterdir() if p.is_dir()]
    return len(train_classes) > 0 and len(test_classes) > 0


def _locate_extracted_train_test_root(staging_dir: Path) -> Optional[Path]:
    """Locate the directory inside an extracted zip archive containing both train/ and test/."""
    if _has_valid_official_splits(staging_dir):
        return staging_dir

    candidates: List[Path] = []
    for root, dirs, _ in os.walk(staging_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__MACOSX"]
        root_path = Path(root)
        if _has_valid_official_splits(root_path):
            candidates.append(root_path)

    if not candidates:
        return None
    candidates.sort(key=lambda p: len(p.parts))
    return candidates[0]


def ensure_dataset_available(config: SplitterConfig) -> Path:
    """
    Ensure <dataset_path>/{train,test} exists locally.
    If missing and config.auto_download=True, downloads wgsr_rice.zip / wgsm_maize.zip
    from Hugging Face (config.hf_repo_id) and unpacks it cleanly into resolved_dataset_path,
    falling back to snapshot_download if needed.
    """
    target_dir = config.resolved_dataset_path.resolve()
    if _has_valid_official_splits(target_dir):
        return target_dir

    if not config.auto_download:
        raise FileNotFoundError(
            f"Dataset directory '{target_dir}' does not contain valid train/ and test/ folders, "
            f"and auto_download=False. Download '{config.hf_repo_id}' into '{config.dataset_root}' first."
        )

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except ImportError:
            token = None

    from huggingface_hub import hf_hub_download, snapshot_download

    dataset_root = target_dir.parent
    dataset_root.mkdir(parents=True, exist_ok=True)
    zip_filename = config.zip_filename

    logger.info("==================================================")
    logger.info(
        f"Dataset '{config.dataset_name}' not found at '{target_dir}'. "
        f"Auto-downloading from Hugging Face: '{config.hf_repo_id}'..."
    )
    logger.info("==================================================")

    staging_dir = dataset_root / f".staging_{config.dataset_name}_{os.getpid()}"
    try:
        logger.info(f"Downloading archive '{zip_filename}' from '{config.hf_repo_id}'...")
        downloaded_zip = hf_hub_download(
            repo_id=config.hf_repo_id,
            repo_type="dataset",
            filename=zip_filename,
            token=token,
        )
        logger.info(f"Extracting '{downloaded_zip}' -> '{staging_dir}'...")
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(downloaded_zip, "r") as zf:
            zf.extractall(staging_dir)

        extracted_root = _locate_extracted_train_test_root(staging_dir)
        if extracted_root is not None:
            target_dir.mkdir(parents=True, exist_ok=True)
            for split_name in ("train", "test"):
                dst = target_dir / split_name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.move(str(extracted_root / split_name), str(dst))
            logger.info(f"Successfully prepared '{config.dataset_name}' dataset at '{target_dir}'.")
            return target_dir
        logger.warning(
            f"Archive '{zip_filename}' did not contain train/ and test/ directories; "
            f"falling back to snapshot_download for '{config.dataset_name}/**'."
        )
    except Exception as exc:
        logger.warning(
            f"Zip download/extraction of '{zip_filename}' failed ({exc}). "
            f"Falling back to snapshot_download for '{config.dataset_name}/**'..."
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    snapshot_download(
        repo_id=config.hf_repo_id,
        repo_type="dataset",
        allow_patterns=[f"{config.dataset_name}/**"],
        local_dir=str(dataset_root),
        token=token,
    )

    if not _has_valid_official_splits(target_dir):
        raise FileNotFoundError(
            f"Auto-download finished, but '{target_dir}' still does not contain valid train/ and test/ folders."
        )

    logger.info(f"Successfully downloaded '{config.dataset_name}' dataset via snapshot_download to '{target_dir}'.")
    return target_dir


class CropVarietyDataSplitter:
    """
    Official Holdout Splitter for Rice (93 varieties) and Maize (224 varieties).

    Split protocol (apple-to-apple with Img2Variety, Plant Phenomics 2026):
      - Official test/: Kept 100% untouched as the held-out test set.
      - Official train/: Split per class via deterministic stratified sampling (seed=42, val_ratio=0.2)
        with minority-class protection: n_val = max(1, min(n - 1, round(n * val_ratio))).
        Guarantees >= 1 train and >= 1 val sample for every variety (e.g., Maize class '227' with
        4 official train images -> 3 train / 1 val).
    """

    def __init__(
        self,
        config: SplitterConfig,
        enforce_expected_num_classes: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.dataset_name = config.dataset_name
        self.dataset_path = ensure_dataset_available(config)
        self.seed = int(config.seed)
        self.val_ratio = float(config.val_ratio)
        self.use_existing_splits = bool(config.use_existing_splits)
        self.save_results = bool(config.save_results)
        self.enforce_expected_num_classes = (
            (config.dataset_path is None)
            if enforce_expected_num_classes is None
            else bool(enforce_expected_num_classes)
        )

    def get_splits_root(self) -> Path:
        return self.dataset_path / "splits"

    def get_split_dir(self) -> Path:
        val_pct = int(round(self.val_ratio * 100))
        return self.get_splits_root() / f"official_holdout_val{val_pct}_seed{self.seed}"

    def _scan_split_dir(self, split_folder: str) -> Tuple[List[str], Dict[str, List[str]]]:
        split_root = self.dataset_path / split_folder
        if not split_root.is_dir():
            raise FileNotFoundError(f"Expected split directory not found: '{split_root}'")

        class_dirs = sorted((p for p in split_root.iterdir() if p.is_dir()), key=lambda p: p.name)
        if not class_dirs:
            raise ValueError(f"No class subdirectories found under '{split_root}'.")

        class_names: List[str] = []
        per_class_rel_paths: Dict[str, List[str]] = {}
        for class_dir in class_dirs:
            cname = class_dir.name
            files = sorted(
                (
                    p
                    for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
                ),
                key=lambda p: p.name,
            )
            if not files:
                raise ValueError(f"Class directory '{class_dir}' contains zero valid image files.")
            class_names.append(cname)
            per_class_rel_paths[cname] = [f"{split_folder}/{cname}/{p.name}" for p in files]

        return class_names, per_class_rel_paths

    def scan_official_splits(self) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Deterministically scan official train/ and test/ directories and verify 100% class parity."""
        train_classes, train_by_class = self._scan_split_dir("train")
        test_classes, test_by_class = self._scan_split_dir("test")

        if train_classes != test_classes:
            only_train = sorted(set(train_classes) - set(test_classes))
            only_test = sorted(set(test_classes) - set(train_classes))
            raise ValueError(
                f"Class mismatch between train/ and test/ under '{self.dataset_path}': "
                f"only_in_train={only_train[:10]} (total {len(only_train)}), "
                f"only_in_test={only_test[:10]} (total {len(only_test)})."
            )

        expected = self.config.expected_num_classes
        if self.enforce_expected_num_classes and len(train_classes) != expected:
            raise ValueError(
                f"Dataset '{self.dataset_name}' at '{self.dataset_path}' has {len(train_classes)} classes, "
                f"expected {expected}."
            )

        class_names = list(train_classes)
        class_to_label = {name: idx for idx, name in enumerate(class_names)}

        official_train_records: List[Dict[str, Any]] = []
        official_test_records: List[Dict[str, Any]] = []

        for cname in class_names:
            label = class_to_label[cname]
            for rel_path in train_by_class[cname]:
                official_train_records.append(
                    {"relative_path": rel_path, "label": label, "class_name": cname}
                )
            for rel_path in test_by_class[cname]:
                official_test_records.append(
                    {"relative_path": rel_path, "label": label, "class_name": cname}
                )

        official_train_records.sort(key=lambda r: r["relative_path"])
        official_test_records.sort(key=lambda r: r["relative_path"])
        return class_names, official_train_records, official_test_records

    def verify_all_images_opencv(self, records: List[Dict[str, Any]], max_workers: Optional[int] = None) -> None:
        """Verify every image decodes cleanly with OpenCV (Jetson-compatible)."""
        workers = max_workers or min(16, (os.cpu_count() or 4) * 2)
        abs_paths = [str(self.dataset_path / r["relative_path"]) for r in records]
        bad_files: List[Tuple[str, str]] = []

        logger.info(f"Verifying {len(abs_paths):,} images with OpenCV ({workers} threads)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(verify_single_image_opencv, p) for p in abs_paths]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="OpenCV verify"):
                path, ok, err = future.result()
                if not ok:
                    bad_files.append((path, err))

        if bad_files:
            preview = "\n".join(f"  - {p}: {e}" for p, e in bad_files[:20])
            raise RuntimeError(
                f"Found {len(bad_files)} unreadable/corrupt image(s) with OpenCV:\n{preview}"
            )
        logger.info(f"OpenCV verification passed: all {len(abs_paths):,} images decoded cleanly.")

    def _split_official_train_stratified(
        self,
        class_names: List[str],
        official_train_records: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split official train/ into train and val per class with minority-class safety."""
        by_label: Dict[int, List[Dict[str, Any]]] = {label: [] for label in range(len(class_names))}
        for rec in official_train_records:
            by_label[rec["label"]].append(rec)

        train_rows: List[Dict[str, Any]] = []
        val_rows: List[Dict[str, Any]] = []

        for label, cname in enumerate(class_names):
            class_items = sorted(by_label[label], key=lambda r: r["relative_path"])
            n = len(class_items)
            if n < 2:
                raise ValueError(
                    f"Class '{cname}' has only {n} sample(s) in official train/; "
                    f"need >= 2 samples to guarantee >= 1 train and >= 1 val sample."
                )

            rng = np.random.RandomState(self.seed + 10000 + label)
            perm = rng.permutation(n)
            shuffled = [class_items[int(i)] for i in perm]

            n_val = max(1, min(n - 1, int(round(n * self.val_ratio))))
            val_rows.extend({**r, "split": "val"} for r in shuffled[:n_val])
            train_rows.extend({**r, "split": "train"} for r in shuffled[n_val:])

        train_rows.sort(key=lambda r: r["relative_path"])
        val_rows.sort(key=lambda r: r["relative_path"])
        return train_rows, val_rows

    def build_holdout_split(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """Build and strictly validate the official holdout split (train/val from train/ + 100% test/)."""
        class_names, official_train_records, official_test_records = self.scan_official_splits()
        train_rows, val_rows = self._split_official_train_stratified(class_names, official_train_records)
        test_rows = [{**r, "split": "test"} for r in official_test_records]

        self._validate_split(
            train_rows=train_rows,
            val_rows=val_rows,
            test_rows=test_rows,
            class_names=class_names,
            expected_train_val_total=len(official_train_records),
            expected_test_total=len(official_test_records),
        )
        return train_rows, val_rows, test_rows, class_names

    @staticmethod
    def _validate_split(
        train_rows: List[Dict[str, Any]],
        val_rows: List[Dict[str, Any]],
        test_rows: List[Dict[str, Any]],
        class_names: List[str],
        expected_train_val_total: Optional[int] = None,
        expected_test_total: Optional[int] = None,
    ) -> None:
        """Strictly verify zero leakage, complete coverage, and all-class presence across train/val/test."""
        train_paths = {r["relative_path"] for r in train_rows}
        val_paths = {r["relative_path"] for r in val_rows}
        test_paths = {r["relative_path"] for r in test_rows}

        assert len(train_paths) == len(train_rows), "Duplicate relative_path found in train split."
        assert len(val_paths) == len(val_rows), "Duplicate relative_path found in val split."
        assert len(test_paths) == len(test_rows), "Duplicate relative_path found in test split."
        assert train_paths.isdisjoint(val_paths), "Leakage detected: train/val overlap."
        assert train_paths.isdisjoint(test_paths), "Leakage detected: train/test overlap."
        assert val_paths.isdisjoint(test_paths), "Leakage detected: val/test overlap."

        if expected_train_val_total is not None:
            assert len(train_paths) + len(val_paths) == expected_train_val_total, (
                f"train+val count ({len(train_paths) + len(val_paths)}) != official train ({expected_train_val_total})."
            )
        if expected_test_total is not None:
            assert len(test_paths) == expected_test_total, (
                f"test count ({len(test_paths)}) != official test ({expected_test_total})."
            )

        expected_labels = set(range(len(class_names)))
        for split_name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
            present = {r["label"] for r in rows}
            assert present == expected_labels, (
                f"Split '{split_name}' missing classes: {sorted(expected_labels - present)[:10]}"
            )

    @staticmethod
    def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _read_csv(path: Path) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    {
                        "relative_path": row["relative_path"],
                        "label": int(row["label"]),
                        "class_name": row["class_name"],
                        "split": row["split"],
                    }
                )
        return rows

    def export_split(
        self,
        train_rows: List[Dict[str, Any]],
        val_rows: List[Dict[str, Any]],
        test_rows: List[Dict[str, Any]],
        class_names: List[str],
    ) -> Path:
        """Export fixed official holdout split manifests (CSV, JSONL, class_names.json, summary.json)."""
        split_dir = self.get_split_dir()
        split_dir.mkdir(parents=True, exist_ok=True)

        split_map = {"train": train_rows, "val": val_rows, "test": test_rows}
        all_rows: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        per_class_counts: Dict[str, Dict[str, int]] = {}

        for split_name in ("train", "val", "test"):
            rows = split_map[split_name]
            self._write_csv(rows, split_dir / f"{split_name}.csv")
            self._write_jsonl(rows, split_dir / f"{split_name}.jsonl")
            all_rows.extend(rows)
            counts[split_name] = len(rows)

            cls_counter = Counter(r["class_name"] for r in rows)
            per_class_counts[split_name] = {name: cls_counter.get(name, 0) for name in class_names}

        with (split_dir / "class_names.json").open("w", encoding="utf-8") as f:
            json.dump(class_names, f, indent=2, ensure_ascii=False)

        total_samples = sum(counts.values())
        split_hash = compute_split_hash(all_rows)
        summary = {
            "dataset_name": self.dataset_name,
            "display_name": self.config.display_name,
            "num_classes": len(class_names),
            "seed": self.seed,
            "split_strategy": "official_test_untouched_stratified_train_val",
            "val_ratio": self.val_ratio,
            "minority_rule": "n_val = max(1, min(n - 1, round(n * val_ratio)))",
            "total_samples": total_samples,
            "counts": counts,
            "ratios": {k: round(v / total_samples, 6) for k, v in counts.items()},
            "split_hash": split_hash,
            "per_class_counts": per_class_counts,
        }
        with (split_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Exported fixed holdout split for '{self.dataset_name}' to '{split_dir}' "
            f"(train={counts['train']:,}, val={counts['val']:,}, test={counts['test']:,}, hash={split_hash[:12]})."
        )
        return split_dir

    def _load_existing_split(
        self,
    ) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]]:
        split_dir = self.get_split_dir()
        train_csv = split_dir / "train.csv"
        val_csv = split_dir / "val.csv"
        test_csv = split_dir / "test.csv"
        class_names_json = split_dir / "class_names.json"

        if not (train_csv.is_file() and val_csv.is_file() and test_csv.is_file() and class_names_json.is_file()):
            return None

        train_rows = self._read_csv(train_csv)
        val_rows = self._read_csv(val_csv)
        test_rows = self._read_csv(test_csv)
        with class_names_json.open("r", encoding="utf-8") as f:
            class_names = list(json.load(f))

        self._validate_split(train_rows, val_rows, test_rows, class_names)

        missing = [
            r["relative_path"]
            for r in (train_rows + val_rows + test_rows)
            if not (self.dataset_path / r["relative_path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Existing split at '{split_dir}' references {len(missing)} missing file(s) under "
                f"'{self.dataset_path}', e.g. '{missing[0]}'."
            )

        logger.info(
            f"Loaded pre-generated split from '{split_dir}' "
            f"(classes={len(class_names)}, train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,})."
        )
        return train_rows, val_rows, test_rows, class_names

    def get_split(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        """Return (train_rows, val_rows, test_rows, class_names) for the active dataset."""
        if self.use_existing_splits:
            loaded = self._load_existing_split()
            if loaded is not None:
                return loaded

        train_rows, val_rows, test_rows, class_names = self.build_holdout_split()
        if self.save_results:
            self.export_split(train_rows, val_rows, test_rows, class_names)
        return train_rows, val_rows, test_rows, class_names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate and validate Official Holdout Splits for Rice (93 classes) or Maize (224 classes)."
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        choices=sorted(DATASET_SPECS.keys()),
        default="rice",
        help="Dataset to split: 'rice' or 'maize' (default: rice).",
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/marimo/Rice_Maze_Dataset",
        help="Root directory containing rice/ and maize/ folders.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio from official train/ (default: 0.2).")
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Decode all images with OpenCV to ensure zero corrupt files before splitting.",
    )
    args = parser.parse_args()

    cfg = SplitterConfig(
        dataset_name=args.dataset_name,
        dataset_root=args.dataset_root,
        seed=args.seed,
        val_ratio=args.val_ratio,
        use_existing_splits=False,
        save_results=True,
    )
    splitter = CropVarietyDataSplitter(cfg)
    class_names, official_train, official_test = splitter.scan_official_splits()
    all_records = official_train + official_test
    logger.info(
        f"Scanned '{args.dataset_name}': {len(all_records):,} images across {len(class_names)} classes "
        f"(official train={len(official_train):,}, official test={len(official_test):,})."
    )

    if args.verify_images:
        splitter.verify_all_images_opencv(all_records)

    train_rows, val_rows, test_rows, class_names = splitter.build_holdout_split()
    splitter.export_split(train_rows, val_rows, test_rows, class_names)

    total = len(train_rows) + len(val_rows) + len(test_rows)
    logger.info("==================================================")
    logger.info(f"Official Holdout Split Summary ({args.dataset_name}):")
    logger.info(f"  train: {len(train_rows):,} ({len(train_rows) / total * 100:.2f}%)")
    logger.info(f"  val:   {len(val_rows):,} ({len(val_rows) / total * 100:.2f}%)")
    logger.info(f"  test:  {len(test_rows):,} ({len(test_rows) / total * 100:.2f}%) [100% official test untouched]")
    logger.info("All assertions passed (0 leakage, all classes present in train/val/test).")
    logger.info("==================================================")


if __name__ == "__main__":
    main()
