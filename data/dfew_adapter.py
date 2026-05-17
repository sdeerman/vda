"""DFEW adapter with auto-discovered video roots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import csv

from .common import DatasetAdapter, SampleInfo


class DFEWAdapter(DatasetAdapter):
    LABELS = {
        "1": "happy",
        "2": "sad",
        "3": "neutral",
        "4": "angry",
        "5": "surprise",
        "6": "disgust",
        "7": "fear",
    }

    def __init__(
        self,
        data_root: str = "/path/to/DFEW",
        split: str = "test",
        fold: str = "5",
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__("DFEW", data_root, cache_dir)
        self.split = split.lower()
        self.fold = str(fold)

    def scan_dataset(self) -> List[SampleInfo]:
        label_rows = self._load_label_rows()
        video_index = self._load_video_index()
        samples: List[SampleInfo] = []
        for row in label_rows:
            sample_id = str(row["video_name"]).strip()
            label = self.LABELS.get(str(row["label"]).strip())
            video_path = video_index.get(sample_id)
            if label is None or video_path is None:
                continue
            samples.append(
                SampleInfo(
                    sample_id=sample_id,
                    dataset="DFEW",
                    video_path=str(video_path),
                    audio_path=None,
                    text=None,
                    label=label,
                    label_raw=str(row["label"]).strip(),
                    split=f"{self.split}_set_{self.fold}",
                    annotation=self.compact_annotation(
                        fold=self.fold,
                        split=self.split,
                        noise_eval_recommendation="native_primary",
                        noise_origin_prior="in_the_wild",
                        synthetic_ablation_recommended=True,
                    ),
                )
            )
        return samples

    def _load_label_rows(self) -> List[Dict[str, str]]:
        if self.split not in {"train", "test"}:
            raise ValueError(f"Unsupported DFEW split: {self.split}")
        label_dir = self.data_root / f"EmoLabel_DataSplit/{self.split}(single-labeled)"
        if self.fold == "all":
            files = sorted(label_dir.glob("set_*.csv"))
        else:
            files = [label_dir / f"set_{self.fold}.csv"]
        rows: List[Dict[str, str]] = []
        for path in files:
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as handle:
                rows.extend(csv.DictReader(handle))
        return rows

    def _load_video_index(self) -> Dict[str, Path]:
        candidates = [
            self.data_root / "Clip" / "clip_224x224_avi",
            self.data_root / "Clip" / "original",
            self.data_root / "Clip",
        ]
        best: Dict[str, Path] = {}
        for directory in candidates:
            videos = self.find_video_files(directory)
            if len(videos) > len(best):
                best = videos
        return best
