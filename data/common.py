"""Shared dataset adapter utilities."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional
import json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_ROOT = REPO_ROOT / "outputs" / "dataset_cache"


@dataclass
class SampleInfo:
    sample_id: str
    dataset: str
    video_path: str
    audio_path: Optional[str] = None
    text: Optional[str] = None
    label: str = ""
    label_raw: str = ""
    split: str = ""
    annotation: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class DatasetAdapter:
    def __init__(
        self,
        dataset_name: str,
        data_root: str,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.data_root = Path(data_root)
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_ROOT / dataset_name.upper()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.jsonl"
        self.label_file_path = self.cache_dir / "labels.txt"

    def scan_dataset(self) -> List[SampleInfo]:
        raise NotImplementedError

    def load_manifest(self) -> Optional[List[SampleInfo]]:
        if not self.manifest_path.exists():
            return None
        samples: List[SampleInfo] = []
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    samples.append(SampleInfo(**json.loads(line)))
        return samples

    def save_manifest(self, samples: Iterable[SampleInfo]) -> None:
        with self.manifest_path.open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    def generate_label_file(self, samples: Iterable[SampleInfo]) -> str:
        with self.label_file_path.open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(f"{sample.sample_id} {sample.label}\n")
        return str(self.label_file_path)

    def get_samples(self, force_rescan: bool = False) -> List[SampleInfo]:
        if not force_rescan:
            cached = self.load_manifest()
            if cached is not None:
                return cached
        samples = self.scan_dataset()
        self.save_manifest(samples)
        self.generate_label_file(samples)
        return samples

    @staticmethod
    def resolve_audio_path(video_path: Path) -> Optional[str]:
        for suffix in (".wav", ".mp3", ".flac"):
            candidate = video_path.with_suffix(suffix)
            if candidate.exists():
                return str(candidate)
        return None

    @staticmethod
    def find_video_files(root: Path) -> Dict[str, Path]:
        videos: Dict[str, Path] = {}
        if not root.exists():
            return videos
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                videos[path.stem] = path
        return videos

    @staticmethod
    def compact_annotation(**kwargs: object) -> Dict:
        return {key: value for key, value in kwargs.items() if value not in (None, "", [], {})}
