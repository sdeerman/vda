"""MER2023 adapter with official labels and MERR annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import csv
import json

from .common import DatasetAdapter, SampleInfo


class MER2023Adapter(DatasetAdapter):
    LABELS = ["angry", "happy", "sad", "neutral", "worried", "surprise"]

    def __init__(
        self,
        data_root: str = "/path/to/MER2023_Train",
        split: str = "noise",
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__("MER2023", data_root, cache_dir)
        self.split = split.lower()

    def scan_dataset(self) -> List[SampleInfo]:
        label_records = self._load_official_labels()
        coarse = self._load_json_if_exists(self.data_root / "MERR_Annotation" / "MERR_coarse_grained.json")
        fine = self._load_json_if_exists(self.data_root / "MERR_Annotation" / "MERR_fine_grained.json")

        merged_annotations: Dict[str, Dict] = {}
        for sample_id, payload in coarse.items():
            merged_annotations[sample_id] = {"merr_coarse": payload}
        for sample_id, payload in fine.items():
            merged_annotations.setdefault(sample_id, {})
            merged_annotations[sample_id]["merr_fine"] = payload

        if self.split == "merr":
            return self._scan_merr_only(merged_annotations)

        samples: List[SampleInfo] = []
        for split_name, rows in label_records.items():
            video_dir = self._video_dir_for_split(split_name)
            for row in rows:
                sample_id = row["name"]
                video_path = self._resolve_video_path(video_dir, sample_id)
                if video_path is None:
                    continue
                label = row.get("discrete", "").strip().lower()
                if label not in self.LABELS:
                    continue
                annotation = self.compact_annotation(
                    official_label=row,
                    noise_eval_recommendation="native_primary" if split_name.startswith("test") else "train_probe_prepare",
                    noise_origin_prior="existing_noise_test" if split_name.startswith("test") else "official_train",
                    synthetic_ablation_recommended=True,
                    **merged_annotations.get(sample_id, {}),
                )
                fine_payload = annotation.get("merr_fine", {})
                samples.append(
                    SampleInfo(
                        sample_id=sample_id,
                        dataset="MER2023",
                        video_path=str(video_path),
                        audio_path=self.resolve_audio_path(video_path),
                        text=fine_payload.get("text") or None,
                        label=label,
                        label_raw=row.get("discrete", label),
                        split=split_name,
                        annotation=annotation or {},
                    )
                )
        wanted = self._wanted_splits()
        return [sample for sample in samples if sample.split in wanted]

    def _scan_merr_only(self, merged_annotations: Dict[str, Dict]) -> List[SampleInfo]:
        samples: List[SampleInfo] = []
        video_dirs = [
            self.data_root / "mer2023train" / "train",
            self.data_root / "mer2023test" / "test1",
            self.data_root / "mer2023test" / "test2",
            self.data_root / "mer2023test" / "test3",
        ]
        video_index: Dict[str, Path] = {}
        for directory in video_dirs:
            video_index.update(self.find_video_files(directory))

        for sample_id, payload in merged_annotations.items():
            label = None
            if "merr_fine" in payload:
                label = payload["merr_fine"].get("pseu_emotion")
            if label is None and "merr_coarse" in payload:
                label = payload["merr_coarse"].get("pseu_emotion")
            if label not in self.LABELS:
                continue
            video_path = video_index.get(sample_id)
            if video_path is None:
                continue
            fine_payload = payload.get("merr_fine", {})
            samples.append(
                SampleInfo(
                    sample_id=sample_id,
                    dataset="MER2023",
                    video_path=str(video_path),
                    audio_path=self.resolve_audio_path(video_path),
                    text=fine_payload.get("text") or None,
                    label=label,
                    label_raw=label,
                    split="merr",
                    annotation=payload,
                )
            )
        return samples

    def _load_official_labels(self) -> Dict[str, List[Dict[str, str]]]:
        specs = {
            "train": self.data_root / "mer2023train" / "train-label.csv",
            "test1": self.data_root / "test_labels" / "test1-label.csv",
            "test2": self.data_root / "test_labels" / "test2-label.csv",
            "test3": self.data_root / "test_labels" / "test3-label.csv",
        }
        loaded: Dict[str, List[Dict[str, str]]] = {}
        for split_name, path in specs.items():
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as handle:
                loaded[split_name] = list(csv.DictReader(handle))
        return loaded

    def _video_dir_for_split(self, split_name: str) -> Path:
        if split_name == "train":
            return self.data_root / "mer2023train" / "train"
        return self.data_root / "mer2023test" / split_name

    def _resolve_video_path(self, directory: Path, sample_id: str) -> Optional[Path]:
        for suffix in (".avi", ".mp4", ".mov", ".mkv"):
            candidate = directory / f"{sample_id}{suffix}"
            if candidate.exists():
                return candidate
        return None

    def _wanted_splits(self) -> List[str]:
        if self.split in {"all", "*"}:
            return ["train", "test1", "test2", "test3"]
        if self.split == "noise":
            return ["test1", "test2", "test3"]
        return [self.split]

    @staticmethod
    def _load_json_if_exists(path: Path) -> Dict:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
