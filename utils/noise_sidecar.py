"""Helpers for reusable visual-noise sidecar annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import json


def sidecar_key(
    sample_id: str,
    noise_type: str,
    severity: str,
    annotation_source: str,
) -> str:
    return f"{sample_id}::{noise_type}::{severity}::{annotation_source}"


def derive_noise_severity(report: Dict[str, Any]) -> str:
    explicit = str(report.get("vision_noise_severity") or "").strip().lower()
    if explicit:
        return explicit

    reliability = str(report.get("vision_reliability") or "").strip().lower()
    score = report.get("vision_reliability_score")
    noise_types = [str(item).strip().lower() for item in (report.get("vision_noise_type") or []) if str(item).strip()]

    if noise_types == ["clean"]:
        return "none"
    if reliability == "low":
        return "high"
    if reliability == "medium":
        return "medium"
    if reliability == "high":
        return "low"
    if isinstance(score, (float, int)):
        if score <= 0.35:
            return "high"
        if score <= 0.65:
            return "medium"
        return "low"
    return "unknown"


def build_evidence_text(report: Dict[str, Any]) -> str:
    custom = report.get("evidence_text") or report.get("vision_evidence_text")
    if custom:
        return str(custom)

    lines = []
    source = report.get("evidence_source")
    if source:
        lines.append(f"- source: {source}")

    noise_types = report.get("vision_noise_type") or []
    if noise_types:
        lines.append(f"- noise_types: {', '.join(str(item) for item in noise_types)}")

    for key in (
        "vision_reliability",
        "vision_reliability_score",
        "face_detect_confidence",
        "blur_score",
        "brightness_score",
        "detail_loss_score",
        "edge_density",
        "occlusion_proxy",
    ):
        value = report.get(key)
        if value is not None:
            lines.append(f"- {key}: {value}")

    frame_metadata = report.get("frame_metadata") or {}
    if frame_metadata:
        lines.append(
            f"- sampled_video_meta: width={frame_metadata.get('width')}, "
            f"height={frame_metadata.get('height')}, fps={frame_metadata.get('fps')}, "
            f"frames={frame_metadata.get('frame_count')}"
        )

    key_frames = report.get("key_frames") or []
    if key_frames:
        preview = ", ".join(str(item) for item in key_frames[:8])
        suffix = " ..." if len(key_frames) > 8 else ""
        lines.append(f"- key_frames: {preview}{suffix}")

    if not lines:
        lines.append("- no detailed visual inspection evidence available")
    return "\n".join(lines)


def build_sidecar_record(
    *,
    sample_id: str,
    dataset: str,
    split: str,
    video_path: str,
    noise_type: str,
    severity: str,
    report: Dict[str, Any],
    annotation_source: str,
    noise_origin: str,
    label: Optional[str] = None,
    verified: bool = False,
) -> Dict[str, Any]:
    record = dict(report)
    record["sample_id"] = sample_id
    record["dataset"] = dataset
    record["split"] = split
    record["video_path"] = video_path
    record["label"] = label
    record["noise_type"] = noise_type
    record["severity"] = severity
    record["annotation_source"] = annotation_source
    record["noise_origin"] = noise_origin
    record["verified"] = bool(record.get("verified", verified))
    record["is_pseudo_label"] = bool(record.get("is_pseudo_label", annotation_source == "predicted_probe"))
    record["evidence_text"] = build_evidence_text(record)
    record["vision_noise_severity"] = derive_noise_severity(record)
    record["sidecar_key"] = sidecar_key(sample_id, noise_type, severity, annotation_source)
    return record


class NoiseSidecarStore:
    """Simple JSONL-backed store for reusable noise annotations."""

    def __init__(self, path: str, force_refresh: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.force_refresh = force_refresh
        self.records: Dict[str, Dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    key = record.get("sidecar_key")
                    if key:
                        self.records[key] = record
        self.dirty = False

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.force_refresh:
            return None
        return self.records.get(key)

    def upsert(self, record: Dict[str, Any]) -> None:
        key = record.get("sidecar_key")
        if not key:
            return
        self.records[key] = record
        self.dirty = True

    def flush(self) -> None:
        if not self.dirty:
            return
        with self.path.open("w", encoding="utf-8") as handle:
            for key in sorted(self.records):
                handle.write(json.dumps(self.records[key], ensure_ascii=False) + "\n")
        self.dirty = False
