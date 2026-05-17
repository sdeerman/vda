"""Dataset-aware label normalization and optional common-space mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import re
import yaml


DEFAULT_ALIASES = {
    "MER2023": {
        "angry": "angry",
        "anger": "angry",
        "happy": "happy",
        "happiness": "happy",
        "sad": "sad",
        "sadness": "sad",
        "neutral": "neutral",
        "surprise": "surprise",
        "surprised": "surprise",
        "worried": "worried",
    },
    "DFEW": {
        "happy": "happy",
        "happiness": "happy",
        "sad": "sad",
        "sadness": "sad",
        "neutral": "neutral",
        "angry": "anger",
        "anger": "anger",
        "surprise": "surprise",
        "surprised": "surprise",
        "fear": "fear",
        "fearful": "fear",
        "disgust": "disgust",
    },
    "MAFW": {
        "anger": "anger",
        "angry": "anger",
        "disgust": "disgust",
        "fear": "fear",
        "happiness": "happiness",
        "happy": "happiness",
        "neutral": "neutral",
        "sadness": "sadness",
        "sad": "sadness",
        "surprise": "surprise",
        "surprised": "surprise",
        "contempt": "contempt",
        "contemptuous": "contempt",
        "anxiety": "anxiety",
        "anxious": "anxiety",
        "helplessness": "helplessness",
        "helpless": "helplessness",
        "disappointment": "disappointment",
        "disappointed": "disappointment",
    },
}


@dataclass
class MappingDecision:
    dataset: str
    requested_space: str
    input_text: str
    normalized_text: str
    mapped_label: Optional[str]


class LabelMapper:
    def __init__(self, config_path: str = "configs/label_mapping.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.decisions: List[MappingDecision] = []

    def dataset_labels(self, dataset: str, space: str = "dataset") -> List[str]:
        dataset_key = dataset.upper()
        if space == "common":
            return list(self.config["common_label_space"]["labels"])
        return list(self.config["datasets"][dataset_key]["labels"])

    def normalize(self, text: str, dataset: str, space: str = "dataset") -> Optional[str]:
        dataset_key = dataset.upper()
        normalized = self._preprocess(text)
        mapped = self._normalize_dataset_label(normalized, dataset_key)
        if mapped is None and normalized:
            mapped = self._search_label_in_text(normalized, dataset_key)
        if mapped is not None and space == "common":
            mapped = self._to_common_space(mapped, dataset_key)

        self.decisions.append(
            MappingDecision(
                dataset=dataset_key,
                requested_space=space,
                input_text=text,
                normalized_text=normalized,
                mapped_label=mapped,
            )
        )
        return mapped

    def dump_decisions(self, output_path: str | Path) -> None:
        rows = []
        for decision in self.decisions:
            rows.append(
                {
                    "dataset": decision.dataset,
                    "requested_space": decision.requested_space,
                    "input_text": decision.input_text,
                    "normalized_text": decision.normalized_text,
                    "mapped_label": decision.mapped_label,
                }
            )
        Path(output_path).write_text(
            yaml.safe_dump(rows, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        self.decisions = []

    def _preprocess(self, text: str) -> str:
        value = text or ""
        config = self.config.get("normalization", {})
        if config.get("lowercase", True):
            value = value.lower()
        if config.get("strip_whitespace", True):
            value = value.strip()
        if config.get("replace_underscores", False):
            value = value.replace("_", " ")
        value = re.sub(r"\s+", " ", value)
        return value

    def _normalize_dataset_label(self, normalized: str, dataset_key: str) -> Optional[str]:
        aliases = DEFAULT_ALIASES.get(dataset_key, {})
        if normalized in aliases:
            return aliases[normalized]
        valid = set(self.dataset_labels(dataset_key))
        if normalized in valid:
            return normalized
        return None

    def _search_label_in_text(self, normalized: str, dataset_key: str) -> Optional[str]:
        aliases = DEFAULT_ALIASES.get(dataset_key, {})
        for key in sorted(aliases, key=len, reverse=True):
            pattern = rf"(^|[^a-z]){re.escape(key)}([^a-z]|$)"
            if re.search(pattern, normalized):
                return aliases[key]
        return None

    def _to_common_space(self, label: str, dataset_key: str) -> Optional[str]:
        common_cfg = self.config.get("common_label_space", {})
        mappings = common_cfg.get("mappings", {}).get(dataset_key, {})
        common_labels = set(common_cfg.get("labels", []))
        if label in mappings:
            return mappings[label]
        if label in common_labels:
            return label
        return None
