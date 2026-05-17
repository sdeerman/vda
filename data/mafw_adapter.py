"""MAFW adapter with label, split, and description parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from .common import DatasetAdapter, SampleInfo
from utils.xlsx_reader import read_xlsx_rows


class MAFWAdapter(DatasetAdapter):
    LABELS = [
        "anger",
        "disgust",
        "fear",
        "happiness",
        "neutral",
        "sadness",
        "surprise",
        "contempt",
        "anxiety",
        "helplessness",
        "disappointment",
    ]

    def __init__(
        self,
        data_root: str = "/path/to/MAFW",
        split: str = "test",
        fold: str = "5",
        subset: str = "single",
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__("MAFW", data_root, cache_dir)
        self.split = split.lower()
        self.fold = str(fold)
        self.subset = subset.lower()

    def scan_dataset(self) -> List[SampleInfo]:
        video_index = self.find_video_files(self.data_root / "data" / "clips")
        labels = self._load_split_labels()
        descriptions = self._load_descriptions()
        score_table = self._load_single_label_scores()

        samples: List[SampleInfo] = []
        for fname, label in labels.items():
            sample_id = Path(fname).stem
            video_path = video_index.get(sample_id)
            if video_path is None:
                continue
            desc = descriptions.get(fname) or descriptions.get(sample_id)
            scores = score_table.get(fname) or score_table.get(sample_id)
            annotation = {
                "fold": self.fold,
                "split_source": self.split,
                "subset": self.subset,
                "noise_eval_recommendation": "native_primary",
                "noise_origin_prior": "in_the_wild",
                "synthetic_ablation_recommended": True,
            }
            text = None
            if desc:
                annotation.update(desc)
                text = desc.get("description_en") or None
            if scores:
                annotation.update(scores)
            samples.append(
                SampleInfo(
                    sample_id=sample_id,
                    dataset="MAFW",
                    video_path=str(video_path),
                    audio_path=None,
                    text=text,
                    label=label,
                    label_raw=label,
                    split=f"{self.subset}_{self.split}_set_{self.fold}",
                    annotation=annotation,
                )
            )
        return samples

    def _load_split_labels(self) -> Dict[str, str]:
        label_file = (
            self.data_root
            / "Train & Test Set"
            / self.subset
            / "no_caption"
            / f"set_{self.fold}"
            / f"{self.split}.txt"
        )
        labels: Dict[str, str] = {}
        if not label_file.exists():
            return labels
        with label_file.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                labels[parts[0]] = " ".join(parts[1:])
        return labels

    def _load_descriptions(self) -> Dict[str, Dict[str, str]]:
        path = self.data_root / "Labels" / "descriptive_text.xlsx"
        if not path.exists():
            return {}
        rows = read_xlsx_rows(path)
        table: Dict[str, Dict[str, str]] = {}
        for row in rows:
            if len(row) < 3:
                continue
            key = row[0]
            table[key] = {
                "description_zh": row[1] or None,
                "description_en": row[2] or None,
            }
        return table

    def _load_single_label_scores(self) -> Dict[str, Dict[str, object]]:
        path = self.data_root / "Labels" / "single-set.xlsx"
        if not path.exists():
            return {}
        rows = read_xlsx_rows(path)
        if not rows:
            return {}
        header = rows[0]
        score_keys = header[1:12]
        table: Dict[str, Dict[str, object]] = {}
        for row in rows[1:]:
            if len(row) < 13:
                continue
            key = row[0]
            table[key] = {
                "single_label_id": row[12],
                "label_scores": {
                    score_key: row[index + 1]
                    for index, score_key in enumerate(score_keys)
                },
            }
        return table
