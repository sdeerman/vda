"""
Dataset Adapters for Noise-Aware Emotion Recognition Evaluation.

Generates label files compatible with VideoDataset from data/dataset.py
"""

import os
import json
import csv
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import logging

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SampleInfo:
    """Unified sample information."""
    sample_id: str
    dataset: str
    video_path: str
    audio_path: Optional[str] = None
    text: Optional[str] = None
    label: str = ""
    label_raw: str = ""
    split: str = "test"
    annotation: Optional[Dict] = None


class DatasetAdapter:
    """Base class for dataset adapters."""

    def __init__(
        self,
        dataset_name: str,
        data_root: str,
        cache_dir: Optional[str] = None,
    ):
        self.dataset_name = dataset_name
        self.data_root = Path(data_root)
        self.cache_dir = Path(cache_dir) if cache_dir else self.data_root / "processed_data" / dataset_name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.cache_path = self.cache_dir / "dataset_scan.json"
        self.label_file_path = self.cache_dir / "labels.txt"

    def scan_dataset(self) -> List[SampleInfo]:
        """Scan dataset and return list of samples."""
        raise NotImplementedError

    def save_manifest(self, samples: List[SampleInfo]):
        """Save dataset manifest to cache."""
        manifest_path = self.cache_dir / "manifest.jsonl"
        with open(manifest_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(asdict(sample), ensure_ascii=False) + '\n')
        logger.info(f"Saved manifest with {len(samples)} samples to {manifest_path}")

    def load_manifest(self) -> Optional[List[SampleInfo]]:
        """Load dataset manifest from cache."""
        manifest_path = self.cache_dir / "manifest.jsonl"
        if not manifest_path.exists():
            return None

        samples = []
        with open(manifest_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    samples.append(SampleInfo(**data))
        logger.info(f"Loaded manifest with {len(samples)} samples from {manifest_path}")
        return samples

    def generate_label_file(self, samples: List[SampleInfo]) -> str:
        """Generate label file in format expected by VideoDataset.

        Default format: sample_id label
        Subclasses can override for different formats.
        """
        label_path = self.label_file_path

        with open(label_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                # Format: sample_id label (without extension)
                f.write(f"{sample.sample_id} {sample.label}\n")

        logger.info(f"Generated label file: {label_path}")
        return str(label_path)

    def get_or_create_label_file(self, force_rescan: bool = False) -> Tuple[str, List[SampleInfo]]:
        """Get or create label file for VideoDataset."""
        if not force_rescan:
            cached_samples = self.load_manifest()
            if cached_samples and self.label_file_path.exists():
                return str(self.label_file_path), cached_samples

        # Scan dataset
        samples = self.scan_dataset()

        # Save manifest
        self.save_manifest(samples)

        # Generate label file
        label_path = self.generate_label_file(samples)

        return label_path, samples


class MER2023Adapter(DatasetAdapter):
    """Adapter for MER2023 dataset.

    MER2023 Dataset Structure:
    - Official training set: mer2023train/train/ + train-label.csv (3,373 samples)
    - Official test sets: mer2023test/test1|2|3/ + test_labels/*-label.csv
    - MERR pseudo-labels: MERR_Annotation/MERR_coarse_grained.json (28,618 samples)
    """

    # MER2023 emotion labels
    LABELS = ["angry", "happy", "sad", "neutral", "worried", "surprise"]

    def __init__(
        self,
        data_root: str = "/path/to/MER2023_Train",
        split: str = "train",
        cache_dir: Optional[str] = None,
    ):
        super().__init__("MER2023", data_root, cache_dir)
        self.split = split.lower()

        # Setup paths based on split
        if self.split == "train":
            # Official training set
            self.video_dir = self.data_root / "mer2023train/train"
            self.label_file = self.data_root / "mer2023train/train-label.csv"
            self.use_merr_labels = False
        elif self.split in ["test1", "test2", "test3"]:
            # Official test sets
            self.video_dir = self.data_root / f"mer2023test/{self.split}"
            self.label_file = self.data_root / f"test_labels/{self.split}-label.csv"
            self.use_merr_labels = False
        elif self.split == "merr":
            # MERR pseudo-label data (from unlabeled MER2023 samples)
            # Videos are in test3, but we use MERR pseudo-labels
            self.video_dir = self.data_root / "mer2023test/test3"
            self.merr_file = self.data_root / "MERR_Annotation/MERR_coarse_grained.json"
            self.use_merr_labels = True
        else:
            raise ValueError(f"Unknown split for MER2023: {self.split}. "
                           f"Valid splits: train, test1, test2, test3, merr")

        self.merr_dir = self.data_root / "MERR_Annotation"

    def scan_dataset(self) -> List[SampleInfo]:
        """Scan MER2023 dataset."""
        samples = []

        if self.use_merr_labels:
            # Use MERR pseudo-labels
            return self._scan_merr_dataset()

        # Load official labels from CSV
        if not self.label_file.exists():
            logger.warning(f"Label file not found: {self.label_file}")
            return samples

        label_map = {}
        with open(self.label_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row['name']
                label_map[name] = row['discrete']

        # Load MERR annotations as additional info (not as primary label)
        merr_annotations = self._load_merr_annotations()

        # Scan video directory
        if not self.video_dir.exists():
            logger.warning(f"Video directory not found: {self.video_dir}")
            return samples

        video_extensions = ['.avi', '.mp4']
        for ext in video_extensions:
            for video_path in self.video_dir.glob(f"*{ext}"):
                sample_id = video_path.stem

                # Only include samples that have labels
                if sample_id not in label_map:
                    continue

                label = label_map[sample_id]
                if label not in self.LABELS:
                    logger.warning(f"Unknown label '{label}' for sample {sample_id}")
                    label = "neutral"

                # Get MERR annotation (if available)
                annotation = merr_annotations.get(sample_id, {})

                samples.append(SampleInfo(
                    sample_id=sample_id,
                    dataset="MER2023",
                    video_path=str(video_path),
                    label=label,
                    label_raw=label,
                    split=self.split,
                    annotation=annotation,
                ))

        logger.info(f"Scanned {len(samples)} samples from MER2023 {self.split}")
        return samples

    def _scan_merr_dataset(self) -> List[SampleInfo]:
        """Scan MERR pseudo-labeled dataset."""
        samples = []

        if not self.merr_file.exists():
            logger.warning(f"MERR annotation file not found: {self.merr_file}")
            return samples

        # Load MERR annotations
        with open(self.merr_file, 'r', encoding='utf-8') as f:
            merr_data = json.load(f)

        # Scan video directory and match with MERR labels
        if not self.video_dir.exists():
            logger.warning(f"Video directory not found: {self.video_dir}")
            return samples

        for video_path in self.video_dir.glob("*.avi"):
            sample_id = video_path.stem

            # Only include samples that have MERR labels
            if sample_id not in merr_data:
                continue

            merr_annotation = merr_data[sample_id]
            label = merr_annotation.get('pseu_emotion', 'neutral')

            if label not in self.LABELS:
                logger.warning(f"Unknown MERR label '{label}' for sample {sample_id}")
                label = "neutral"

            samples.append(SampleInfo(
                sample_id=sample_id,
                dataset="MER2023",
                video_path=str(video_path),
                label=label,
                label_raw=label,
                split="merr",
                annotation=merr_annotation,
            ))

        logger.info(f"Scanned {len(samples)} samples from MER2023 MERR (split={self.split})")
        return samples

    def _load_merr_annotations(self) -> Dict[str, Dict]:
        """Load MERR annotations as additional info."""
        merr_file = self.merr_dir / "MERR_coarse_grained.json"
        if not merr_file.exists():
            return {}

        with open(merr_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return data


class DFEWAdapter(DatasetAdapter):
    """Adapter for DFEW dataset."""

    # DFEW emotion labels (index to name mapping)
    LABELS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"]

    def __init__(
        self,
        data_root: str = "/path/to/DFEW",
        split: str = "test",
        cache_dir: Optional[str] = None,
    ):
        super().__init__("DFEW", data_root, cache_dir)
        self.split = split

        # Paths
        self.video_dir = self.data_root / "Clip/original"
        self.label_dir = self.data_root / "EmoLabel_DataSplit/test(single-labeled)"

    def scan_dataset(self) -> List[SampleInfo]:
        """Scan DFEW dataset."""
        samples = []

        # Load labels from all set files
        label_map = {}
        for set_file in sorted(self.label_dir.glob("set_*.csv")):
            with open(set_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    video_name = str(row['video_name'])
                    label_idx = int(row['label'])
                    label_map[video_name] = self.LABELS[label_idx - 1]  # 1-based index

        # Scan video directory recursively
        for video_path in self.video_dir.rglob("*.mp4"):
            video_name = video_path.stem

            # Get label
            label = label_map.get(video_name)
            if label is None:
                continue

            samples.append(SampleInfo(
                sample_id=video_name,
                dataset="DFEW",
                video_path=str(video_path),
                label=label,
                label_raw=label,
                split=self.split,
            ))

        logger.info(f"Scanned {len(samples)} samples from DFEW {self.split}")
        return samples


class MAFWAdapter(DatasetAdapter):
    """Adapter for MAFW dataset."""

    # MAFW emotion labels
    LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
              "contempt", "anxiety", "helplessness", "disappointment"]

    def __init__(
        self,
        data_root: str = "/path/to/MAFW",
        split: str = "test",
        cache_dir: Optional[str] = None,
    ):
        super().__init__("MAFW", data_root, cache_dir)
        self.split = split

        # Paths - matching original ERV code structure
        # Original: video_dir = os.path.join(dataset_src, 'MAFW', 'clips')
        # Public repo note: actual clip roots may differ by local machine.
        self.video_dir = self.data_root / "data" / "clips"

        # Label file path - original ERV expects a single label file
        # We'll use the Train & Test Set structure but follow original format
        self.label_base_dir = self.data_root / "Train & Test Set/single/no_caption"

    def scan_dataset(self) -> List[SampleInfo]:
        """Scan MAFW dataset following original ERV code structure."""
        samples = []

        # Load labels following original ERV format:
        # Each line: fname label (space-separated, fname includes .mp4 extension)
        # Example: "10337.mp4 anger"

        label_map = {}  # Maps fname (with extension) to label

        if self.label_base_dir.exists():
            # Load from all set directories
            for set_dir in sorted(self.label_base_dir.glob("set_*")):
                label_file = set_dir / f"{self.split}.txt"
                if label_file.exists():
                    with open(label_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if line and ' ' in line:
                                # Original ERV: fname, label = row.split()
                                # fname includes extension like "10337.mp4"
                                parts = line.split()  # Split by whitespace
                                if len(parts) >= 2:
                                    fname = parts[0]
                                    label = ' '.join(parts[1:])  # Rest is label
                                    label_map[fname] = label

        # Scan video directory - original ERV: video_dir = dataset_src/MAFW/clips
        if self.video_dir.exists():
            for video_path in self.video_dir.glob("*.mp4"):
                fname = video_path.name  # Includes .mp4 extension

                # Get label
                label = label_map.get(fname)
                if label is None:
                    # Skip samples without labels
                    continue

                if label not in self.LABELS:
                    logger.warning(f"Unknown label '{label}' for sample {fname}")
                    label = "neutral"

                # Use fname without extension as sample_id (matching original ERV)
                sample_id = video_path.stem

                samples.append(SampleInfo(
                    sample_id=sample_id,
                    dataset="MAFW",
                    video_path=str(video_path),
                    label=label,
                    label_raw=label,
                    split=self.split,
                ))

        logger.info(f"Scanned {len(samples)} samples from MAFW {self.split}")
        return samples

    def generate_label_file(self, samples: List[SampleInfo]) -> str:
        """Generate label file in format expected by original ERV VideoDataset.

        Original ERV MAFW format: fname.mp4 label (with extension)
        Example: "10337.mp4 anger"
        """
        label_path = self.label_file_path

        with open(label_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                # MAFW format: fname.mp4 label (include .mp4 extension)
                # Reconstruct fname from sample_id
                fname = f"{sample.sample_id}.mp4"
                f.write(f"{fname} {sample.label}\n")

        logger.info(f"Generated label file: {label_path}")
        return str(label_path)


def get_adapter(
    dataset: str,
    data_root: Optional[str] = None,
    split: Optional[str] = None,
    fold: str = "5",
    cache_dir: Optional[str] = None,
) -> DatasetAdapter:
    """Get dataset adapter for specified dataset."""
    try:
        from .dfew_adapter import DFEWAdapter as NewDFEWAdapter
        from .mafw_adapter import MAFWAdapter as NewMAFWAdapter
        from .mer2023_adapter import MER2023Adapter as NewMER2023Adapter
    except ImportError:
        from data.dfew_adapter import DFEWAdapter as NewDFEWAdapter
        from data.mafw_adapter import MAFWAdapter as NewMAFWAdapter
        from data.mer2023_adapter import MER2023Adapter as NewMER2023Adapter

    dataset_key = dataset.upper()
    if not data_root:
        raise ValueError(
            f"Missing data_root for {dataset_key}. Pass an explicit dataset root path when constructing the adapter."
        )
    if dataset_key == "MER2023":
        return NewMER2023Adapter(
            data_root=data_root,
            split=split or "noise",
            cache_dir=cache_dir,
        )
    if dataset_key == "DFEW":
        return NewDFEWAdapter(
            data_root=data_root,
            split=split or "test",
            fold=fold,
            cache_dir=cache_dir,
        )
    if dataset_key == "MAFW":
        return NewMAFWAdapter(
            data_root=data_root,
            split=split or "test",
            fold=fold,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unknown dataset: {dataset}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scan dataset and build a cached manifest.")
    parser.add_argument("--dataset", type=str, required=True, choices=["MER2023", "DFEW", "MAFW"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--fold", type=str, default="5")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--force_rescan", action="store_true")

    args = parser.parse_args()

    adapter = get_adapter(
        dataset=args.dataset,
        data_root=args.data_root,
        split=args.split,
        fold=args.fold,
        cache_dir=args.cache_dir,
    )

    samples = adapter.get_samples(force_rescan=args.force_rescan)
    adapter.generate_label_file(samples)
    print(f"dataset={args.dataset}")
    print(f"samples={len(samples)}")
    print(f"manifest={adapter.manifest_path}")
    print(f"labels={adapter.label_file_path}")
