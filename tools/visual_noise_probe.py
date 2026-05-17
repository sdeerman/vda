"""Lightweight visual noise probe based on traditional CV heuristics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json

import cv2
import numpy as np
import yaml

from utils.noise_sidecar import build_evidence_text, derive_noise_severity


class VisualNoiseProbe:
    def __init__(self, config_path: str = "configs/noise_probe.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.face_detector = self._init_face_detector()

    def analyze_video(self, video_path: str, num_frames: Optional[int] = None) -> Dict[str, Any]:
        frame_budget = num_frames or int(self.config["vda"]["num_frames"])
        frames, frame_indices, metadata = self._sample_frames(video_path, frame_budget)
        if not frames:
            return self._default_result(video_path)

        blur_scores = []
        brightness_scores = []
        underexposed_ratios = []
        overexposed_ratios = []
        edge_densities = []
        face_hits = 0
        face_area_scores = []
        occlusion_scores = []

        brightness_cfg = self.config["brightness"]
        blur_cfg = self.config["blur"]
        compression_cfg = self.config["compression"]

        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            blur_scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

            mean_brightness = float(np.mean(gray))
            brightness_scores.append(mean_brightness)
            underexposed_ratios.append(float(np.mean(gray < brightness_cfg["low_threshold"])))
            overexposed_ratios.append(float(np.mean(gray > brightness_cfg["high_threshold"])))

            edges = cv2.Canny(gray, 50, 150)
            edge_densities.append(float(np.mean(edges > 0)))

            face_info = self._detect_face(gray)
            if face_info is not None:
                face_hits += 1
                x, y, w, h = face_info
                face_area_scores.append(float((w * h) / (gray.shape[0] * gray.shape[1])))
                face_roi = gray[y:y + h, x:x + w]
                occlusion_scores.append(float(np.mean(face_roi < 20)))
            else:
                face_area_scores.append(0.0)

        blur_score = float(np.mean(blur_scores))
        brightness_score = float(np.mean(brightness_scores))
        edge_density = float(np.mean(edge_densities))
        face_detect_confidence = float(face_hits / max(len(frames), 1))
        occlusion_proxy = float(np.mean(occlusion_scores)) if occlusion_scores else None

        blur_norm = self._normalize_range(
            blur_score,
            float(blur_cfg["low_threshold"]),
            float(blur_cfg["high_threshold"]),
        )
        brightness_norm = self._brightness_reliability(
            brightness_score=brightness_score,
            under_ratio=float(np.mean(underexposed_ratios)),
            over_ratio=float(np.mean(overexposed_ratios)),
            target_range=self.config["brightness"]["target_range"],
        )
        detail_norm = self._detail_reliability(
            edge_density=edge_density,
            width=metadata["width"],
            compression_cfg=compression_cfg,
        )
        occlusion_norm = 1.0 if occlusion_proxy is None else max(0.0, 1.0 - min(1.0, occlusion_proxy / 0.35))
        face_norm = face_detect_confidence

        weights = self.config["reliability_weights"]
        reliability_score = (
            blur_norm * weights["blur"]
            + brightness_norm * weights["brightness"]
            + detail_norm * weights["detail"]
            + face_norm * weights["face"]
            + occlusion_norm * weights["occlusion"]
        )

        reliability = self._to_reliability_label(reliability_score)
        noise_types = self._infer_noise_types(
            blur_score=blur_score,
            edge_density=edge_density,
            width=metadata["width"],
            brightness_score=brightness_score,
            occlusion_proxy=occlusion_proxy,
        )

        result = {
            "sample_id": Path(video_path).stem,
            "video_path": video_path,
            "vision_noise_type": noise_types,
            "vision_noise_severity": derive_noise_severity(
                {
                    "vision_noise_type": noise_types,
                    "vision_reliability": reliability,
                    "vision_reliability_score": reliability_score,
                }
            ),
            "vision_reliability": reliability,
            "vision_reliability_score": round(float(reliability_score), 4),
            "face_detect_confidence": round(face_detect_confidence, 4),
            "blur_score": round(blur_score, 4),
            "brightness_score": round(brightness_score, 4),
            "detail_loss_score": round(1.0 - detail_norm, 4),
            "edge_density": round(edge_density, 4),
            "occlusion_proxy": None if occlusion_proxy is None else round(float(occlusion_proxy), 4),
            "key_frames": frame_indices,
            "frame_metadata": metadata,
            "evidence_source": "visual_noise_probe",
            "annotation_source": "predicted_probe",
            "verified": False,
            "is_pseudo_label": True,
            "noise_origin": "native",
        }
        result["evidence_text"] = build_evidence_text(result)
        return result

    def analyze_batch(self, video_paths: List[str], num_frames: Optional[int] = None) -> List[Dict[str, Any]]:
        return [self.analyze_video(video_path, num_frames=num_frames) for video_path in video_paths]

    def get_oracle_noise_info(self, noise_type: str, severity: str) -> Dict[str, Any]:
        mapping = {
            "clean": [],
            "gaussian_blur": ["blur"],
            "motion_blur": ["blur"],
            "jpeg_compression": ["detail_loss", "compression"],
            "downsample_upsample": ["detail_loss"],
            "synthetic_occlusion": ["occlusion"],
        }
        reliability = self.config["oracle"]["reliability_by_severity"].get(severity, "medium")
        score = float(self.config["oracle"]["score_by_severity"].get(severity, 0.5))
        result = {
            "vision_noise_type": mapping.get(noise_type, ["unknown"]),
            "vision_noise_severity": severity,
            "vision_reliability": reliability,
            "vision_reliability_score": score,
            "face_detect_confidence": 0.9 if noise_type == "clean" else 0.65,
            "blur_score": 120.0 if noise_type == "clean" else 15.0,
            "brightness_score": 128.0,
            "detail_loss_score": 0.0 if noise_type == "clean" else 0.65,
            "edge_density": 0.08 if noise_type == "clean" else 0.03,
            "occlusion_proxy": 0.5 if noise_type == "synthetic_occlusion" else None,
            "key_frames": [],
            "is_oracle": True,
            "evidence_source": "synthetic_noise_metadata",
            "annotation_source": "synthetic_oracle",
            "verified": False,
            "is_pseudo_label": False,
            "noise_origin": "synthetic",
        }
        result["evidence_text"] = build_evidence_text(result)
        return result

    def format_noise_report(self, noise_info: Dict[str, Any]) -> str:
        noise_types = noise_info.get("vision_noise_type") or ["clean"]
        return "\n".join(
            [
                f"Vision noise type: {', '.join(noise_types)}",
                f"Vision reliability: {noise_info.get('vision_reliability', 'medium')}",
                f"Vision reliability score: {noise_info.get('vision_reliability_score', 0.5):.2f}",
            ]
        )

    def _init_face_detector(self) -> Optional[cv2.CascadeClassifier]:
        backend = self.config["face_detector"]["backend"]
        if backend != "haar":
            return None
        cascade_path = self.config["face_detector"]["haar"].get("cascade_path")
        if not cascade_path:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(cascade_path)
        return detector if not detector.empty() else None

    def _sample_frames(self, video_path: str, num_frames: int) -> tuple[list[np.ndarray], list[int], Dict[str, int]]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [], [], {"width": 0, "height": 0, "fps": 0, "frame_count": 0}

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS) or 0)
        if frame_count <= 0:
            cap.release()
            return [], [], {"width": width, "height": height, "fps": fps, "frame_count": frame_count}

        indices = np.linspace(0, max(frame_count - 1, 0), num=min(num_frames, frame_count), dtype=int).tolist()
        frames: List[np.ndarray] = []
        collected_indices: List[int] = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
                collected_indices.append(index)
        cap.release()
        return frames, collected_indices, {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
        }

    def _detect_face(self, gray: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        if self.face_detector is None:
            return None
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=float(self.config["face_detector"]["haar"]["scale_factor"]),
            minNeighbors=int(self.config["face_detector"]["haar"]["min_neighbors"]),
        )
        if len(faces) == 0:
            return None
        faces = sorted(faces, key=lambda item: item[2] * item[3], reverse=True)
        x, y, w, h = faces[0]
        return int(x), int(y), int(w), int(h)

    @staticmethod
    def _normalize_range(value: float, low: float, high: float) -> float:
        if high <= low:
            return 0.0
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    @staticmethod
    def _brightness_reliability(
        brightness_score: float,
        under_ratio: float,
        over_ratio: float,
        target_range: List[float],
    ) -> float:
        lower, upper = float(target_range[0]), float(target_range[1])
        if lower <= brightness_score <= upper:
            base = 1.0
        elif brightness_score < lower:
            base = max(0.0, 1.0 - (lower - brightness_score) / max(lower, 1.0))
        else:
            base = max(0.0, 1.0 - (brightness_score - upper) / max(255.0 - upper, 1.0))
        penalty = min(1.0, under_ratio + over_ratio)
        return max(0.0, base * (1.0 - 0.5 * penalty))

    @staticmethod
    def _detail_reliability(edge_density: float, width: int, compression_cfg: Dict[str, Any]) -> float:
        edge_norm = min(1.0, edge_density / max(float(compression_cfg["edge_density_low"]) * 2.0, 1e-6))
        width_norm = min(1.0, width / max(float(compression_cfg["min_width"]), 1.0))
        return float(0.6 * edge_norm + 0.4 * width_norm)

    def _to_reliability_label(self, score: float) -> str:
        high = float(self.config["reliability"]["high_threshold"])
        low = float(self.config["reliability"]["low_threshold"])
        if score >= high:
            return "high"
        if score <= low:
            return "low"
        return "medium"

    def _infer_noise_types(
        self,
        blur_score: float,
        edge_density: float,
        width: int,
        brightness_score: float,
        occlusion_proxy: Optional[float],
    ) -> List[str]:
        labels: List[str] = []
        if blur_score < float(self.config["blur"]["low_threshold"]):
            labels.append("blur")
        if edge_density < float(self.config["compression"]["edge_density_low"]) or width < int(self.config["compression"]["min_width"]):
            labels.append("detail_loss")
        if occlusion_proxy is not None and occlusion_proxy > 0.18:
            labels.append("occlusion")
        if brightness_score < float(self.config["brightness"]["low_threshold"]) or brightness_score > float(self.config["brightness"]["high_threshold"]):
            labels.append("brightness_issue")
        return labels

    @staticmethod
    def _default_result(video_path: str) -> Dict[str, Any]:
        result = {
            "sample_id": Path(video_path).stem,
            "video_path": video_path,
            "vision_noise_type": ["unknown"],
            "vision_noise_severity": "unknown",
            "vision_reliability": "low",
            "vision_reliability_score": 0.0,
            "face_detect_confidence": 0.0,
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "detail_loss_score": 1.0,
            "edge_density": 0.0,
            "occlusion_proxy": None,
            "key_frames": [],
            "frame_metadata": {"width": 0, "height": 0, "fps": 0, "frame_count": 0},
            "evidence_source": "visual_noise_probe",
            "annotation_source": "predicted_probe",
            "verified": False,
            "is_pseudo_label": True,
            "noise_origin": "native",
        }
        result["evidence_text"] = build_evidence_text(result)
        return result


def format_noise_report(noise_info: Dict[str, Any]) -> str:
    probe = VisualNoiseProbe()
    return probe.format_noise_report(noise_info)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze video for visual noise.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="configs/noise_probe.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    probe = VisualNoiseProbe(args.config)
    result = probe.analyze_video(args.video)
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
