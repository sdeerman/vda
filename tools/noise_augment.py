"""
Visual Noise Augmentation for Videos.

Applies various types of visual noise to video files for robustness testing.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class NoiseMetadata:
    """Metadata for noise augmentation."""
    sample_id: str
    dataset: str
    original_video: str
    noisy_video: str
    noise_type: str
    severity: str
    params: Dict

    def to_dict(self) -> Dict:
        return asdict(self)


class NoiseAugmenter:
    """Visual noise augmenter for videos."""

    def __init__(self, config_path: Optional[str] = None):
        """Initialize noise augmenter.

        Args:
            config_path: Path to noise augmentation config YAML
        """
        if config_path is None:
            config_path = "configs/noise_augment.yaml"

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.output_dir = Path(self.config['output']['base_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_dir = Path(self.config['output']['metadata_dir']) \
            if self.config['output'].get('metadata_dir') \
            else self.output_dir / "metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def add_noise(
        self,
        video_path: str,
        noise_type: str,
        severity: str,
        output_path: Optional[str] = None,
        sample_id: Optional[str] = None,
        dataset: str = "unknown",
    ) -> Tuple[str, NoiseMetadata]:
        """Add noise to a video file.

        Args:
            video_path: Path to input video
            noise_type: Type of noise to apply
            severity: Severity level (low/medium/high)
            output_path: Path for output video (auto-generated if None)
            sample_id: Sample identifier
            dataset: Dataset name

        Returns:
            Tuple of (output_path, metadata)
        """
        if noise_type == "clean":
            # No noise, just return original
            if output_path is None:
                output_path = str(self.output_dir / f"{Path(video_path).name}")
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            if not os.path.exists(output_path):
                # Create symlink or copy
                if os.path.islink(output_path):
                    os.unlink(output_path)
                os.symlink(os.path.abspath(video_path), output_path)

            metadata = NoiseMetadata(
                sample_id=sample_id or Path(video_path).stem,
                dataset=dataset,
                original_video=video_path,
                noisy_video=output_path,
                noise_type="clean",
                severity="none",
                params={},
            )
            return output_path, metadata

        # Get noise parameters
        noise_config = self.config['noise_types'].get(noise_type, {})
        severity_config = noise_config.get('severity', {}).get(severity, {})

        # Generate output path
        if output_path is None:
            video_name = Path(video_path).stem
            ext = Path(video_path).suffix
            output_name = f"{video_name}_{noise_type}_{severity}{ext}"
            output_path = str(self.output_dir / output_name)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Apply noise
        if noise_type == "gaussian_blur":
            params = self._add_gaussian_blur(video_path, output_path, severity_config)
        elif noise_type == "motion_blur":
            params = self._add_motion_blur(video_path, output_path, severity_config)
        elif noise_type == "jpeg_compression":
            params = self._add_jpeg_compression(video_path, output_path, severity_config)
        elif noise_type == "downsample_upsample":
            params = self._add_downsample_upsample(video_path, output_path, severity_config)
        elif noise_type == "synthetic_occlusion":
            params = self._add_synthetic_occlusion(video_path, output_path, severity_config)
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")

        # Create metadata
        metadata = NoiseMetadata(
            sample_id=sample_id or Path(video_path).stem,
            dataset=dataset,
            original_video=video_path,
            noisy_video=output_path,
            noise_type=noise_type,
            severity=severity,
            params=params,
        )

        # Save metadata
        if sample_id:
            metadata_path = self.metadata_dir / f"{sample_id}_{noise_type}_{severity}.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata.to_dict(), f, indent=2)

        return output_path, metadata

    def _add_gaussian_blur(
        self,
        input_path: str,
        output_path: str,
        config: Dict,
    ) -> Dict:
        """Apply Gaussian blur to video."""
        kernel_size = config.get('kernel_size', 5)
        sigma = config.get('sigma', 2.0)

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*self.config['output'].get('codec', 'mp4v'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            blurred = cv2.GaussianBlur(frame, (kernel_size, kernel_size), sigma)
            out.write(blurred)

        cap.release()
        out.release()

        return {"kernel_size": kernel_size, "sigma": sigma}

    def _add_motion_blur(
        self,
        input_path: str,
        output_path: str,
        config: Dict,
    ) -> Dict:
        """Apply motion blur to video."""
        kernel_size = config.get('kernel_size', 9)
        angle = config.get('angle', 0)

        # Create motion blur kernel
        kernel = np.zeros((kernel_size, kernel_size))
        kernel[int((kernel_size - 1) / 2), :] = np.ones(kernel_size)
        kernel = kernel / kernel_size

        # Rotate kernel if angle specified
        if angle != 0:
            center = (kernel_size // 2, kernel_size // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1)
            kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*self.config['output'].get('codec', 'mp4v'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            blurred = cv2.filter2D(frame, -1, kernel)
            out.write(blurred)

        cap.release()
        out.release()

        return {"kernel_size": kernel_size, "angle": angle}

    def _add_jpeg_compression(
        self,
        input_path: str,
        output_path: str,
        config: Dict,
    ) -> Dict:
        """Apply JPEG compression artifacts to video."""
        quality = config.get('quality', 50)

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*self.config['output'].get('codec', 'mp4v'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Encode and decode with JPEG compression
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, encoded = cv2.imencode('.jpg', frame, encode_param)
            decoded = cv2.imdecode(encoded, 1)

            out.write(decoded)

        cap.release()
        out.release()

        return {"quality": quality}

    def _add_downsample_upsample(
        self,
        input_path: str,
        output_path: str,
        config: Dict,
    ) -> Dict:
        """Apply downsample-then-upsample to video."""
        scale_factor = config.get('scale_factor', 0.5)

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate new dimensions
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)

        fourcc = cv2.VideoWriter_fourcc(*self.config['output'].get('codec', 'mp4v'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Downsample
            downsampled = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            # Upsample back to original size
            upsampled = cv2.resize(downsampled, (width, height), interpolation=cv2.INTER_LINEAR)

            out.write(upsampled)

        cap.release()
        out.release()

        return {"scale_factor": scale_factor, "intermediate_size": (new_width, new_height)}

    def _add_synthetic_occlusion(
        self,
        input_path: str,
        output_path: str,
        config: Dict,
    ) -> Dict:
        """Apply synthetic occlusion to video."""
        num_boxes = config.get('num_boxes', 2)
        box_size_ratio = config.get('box_size_ratio', 0.15)

        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*self.config['output'].get('codec', 'mp4v'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Calculate box size
        box_w = int(width * box_size_ratio)
        box_h = int(height * box_size_ratio)

        rng = np.random.default_rng(42)  # For reproducibility

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            occluded = frame.copy()

            # Add random occlusion boxes
            for _ in range(num_boxes):
                x = rng.integers(0, max(1, width - box_w))
                y = rng.integers(0, max(1, height - box_h))
                occluded[y:y+box_h, x:x+box_w] = 0  # Black box

            out.write(occluded)

        cap.release()
        out.release()

        return {"num_boxes": num_boxes, "box_size": (box_w, box_h)}


def batch_augment(
    video_paths: List[str],
    noise_type: str,
    severity: str,
    output_base_dir: str,
    config_path: Optional[str] = None,
) -> List[NoiseMetadata]:
    """Batch apply noise to videos.

    Args:
        video_paths: List of input video paths
        noise_type: Type of noise
        severity: Severity level
        output_base_dir: Base directory for outputs
        config_path: Path to config file

    Returns:
        List of metadata objects
    """
    augmenter = NoiseAugmenter(config_path)
    augmenter.output_dir = Path(output_base_dir)
    augmenter.metadata_dir = Path(output_base_dir) / "metadata"
    augmenter.output_dir.mkdir(parents=True, exist_ok=True)
    augmenter.metadata_dir.mkdir(parents=True, exist_ok=True)

    metadata_list = []

    for video_path in video_paths:
        try:
            output_path, metadata = augmenter.add_noise(
                video_path=video_path,
                noise_type=noise_type,
                severity=severity,
            )
            metadata_list.append(metadata)
            logger.info(f"Processed: {video_path} -> {output_path}")
        except Exception as e:
            logger.error(f"Failed to process {video_path}: {e}")

    return metadata_list


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Apply visual noise to videos")
    parser.add_argument("--video", type=str, help="Path to input video")
    parser.add_argument("--video_list", type=str, help="Path to file containing video paths")
    parser.add_argument("--noise_type", type=str, default="gaussian_blur",
                       choices=["clean", "gaussian_blur", "motion_blur", "jpeg_compression",
                               "downsample_upsample", "synthetic_occlusion"])
    parser.add_argument("--severity", type=str, default="medium",
                       choices=["low", "medium", "high"])
    parser.add_argument("--output_dir", type=str, default="outputs/noisy_videos")
    parser.add_argument("--config", type=str, default="configs/noise_augment.yaml")

    args = parser.parse_args()

    augmenter = NoiseAugmenter(args.config)

    # Collect video paths
    video_paths = []
    if args.video:
        video_paths.append(args.video)
    if args.video_list:
        with open(args.video_list, 'r') as f:
            video_paths.extend([line.strip() for line in f if line.strip()])

    if not video_paths:
        print("No videos to process. Use --video or --video_list.")
        exit(1)

    # Process videos
    for video_path in video_paths:
        try:
            output_path, metadata = augmenter.add_noise(
                video_path=video_path,
                noise_type=args.noise_type,
                severity=args.severity,
            )
            print(f"Processed: {video_path} -> {output_path}")
            print(f"Metadata: {metadata.to_dict()}")
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
