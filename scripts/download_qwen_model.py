"""
Model download script for VRA-ERV.

Supports downloading Qwen2.5-Omni models with resume capability and HuggingFace mirror support.
"""

import os
import argparse
from typing import Dict, List, Optional
from pathlib import Path

try:
    from huggingface_hub import snapshot_download, hf_hub_download
    from huggingface_hub.utils import tqdm
except ImportError:
    raise ImportError(
        "Please install huggingface_hub: pip install huggingface_hub"
    )

# Model configurations
MODELS_TO_DOWNLOAD = {
    "Qwen/Qwen2.5-Omni-7B": {
        "purpose": "Teacher模型 + 主实验",
        "vram_gb": 28,
        "files": ["*.safetensors", "*.json", "*.txt", "*.py"],
        "description": "Qwen2.5-Omni 7B multimodal model for text, image, audio, and video"
    },
    "Qwen/Qwen2.5-Omni-3B": {
        "purpose": "中等规模实验",
        "vram_gb": 14,
        "files": ["*.safetensors", "*.json", "*.txt", "*.py"],
        "description": "Qwen2.5-Omni 3B multimodal model"
    },
}


def download_model(
    model_id: str,
    output_dir: Optional[str] = None,
    mirror: str = "https://hf-mirror.com",
    resume: bool = True,
    token: Optional[str] = None,
) -> str:
    """
    Download a model from HuggingFace Hub.

    Args:
        model_id: Model identifier (e.g., "Qwen/Qwen2.5-Omni-7B")
        output_dir: Directory to save the model. Defaults to ./pre-trained_models/{model_name}
        mirror: Mirror URL for HuggingFace Hub
        resume: Resume download if interrupted
        token: HuggingFace authentication token

    Returns:
        Path to the downloaded model
    """
    if output_dir is None:
        output_dir = f"./pre-trained_models/{model_id.replace('/', '_')}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set mirror as endpoint
    endpoint = mirror if mirror else None

    print(f"Downloading {model_id}...")
    print(f"Output directory: {output_dir}")
    print(f"Using mirror: {endpoint or 'default'}")

    try:
        model_path = snapshot_download(
            repo_id=model_id,
            local_dir=str(output_dir),
            local_dir_use_symlinks=False,
            resume_download=resume,
            endpoint=endpoint,
            token=token,
        )
        print(f"\nModel downloaded successfully to: {model_path}")
        return model_path

    except Exception as e:
        print(f"Error downloading model: {e}")
        raise


def download_all_models(
    output_base_dir: str = "./pre-trained_models",
    mirror: str = "https://hf-mirror.com",
    skip_existing: bool = True,
) -> Dict[str, str]:
    """
    Download all configured models.

    Args:
        output_base_dir: Base directory for all models
        mirror: Mirror URL for HuggingFace Hub
        skip_existing: Skip models that already exist

    Returns:
        Dictionary mapping model_id to download path
    """
    results = {}

    for model_id, config in MODELS_TO_DOWNLOAD.items():
        model_name = model_id.replace("/", "_")
        output_dir = os.path.join(output_base_dir, model_name)

        if skip_existing and os.path.exists(output_dir):
            # Check if model files exist
            safetensors_files = list(Path(output_dir).glob("*.safetensors"))
            if safetensors_files:
                print(f"Skipping {model_id} (already exists at {output_dir})")
                results[model_id] = output_dir
                continue

        print(f"\n{'='*60}")
        print(f"Downloading: {model_id}")
        print(f"Purpose: {config['purpose']}")
        print(f"Estimated VRAM: {config['vram_gb']}GB")
        print(f"Description: {config['description']}")
        print(f"{'='*60}\n")

        try:
            model_path = download_model(
                model_id=model_id,
                output_dir=output_dir,
                mirror=mirror,
            )
            results[model_id] = model_path
        except Exception as e:
            print(f"Failed to download {model_id}: {e}")
            results[model_id] = None

    return results


def verify_model(model_path: str) -> bool:
    """
    Verify that a downloaded model is complete.

    Args:
        model_path: Path to the model directory

    Returns:
        True if model is complete, False otherwise
    """
    model_path = Path(model_path)

    # Check for required files
    required_files = ["config.json", "tokenizer_config.json"]
    for file in required_files:
        if not (model_path / file).exists():
            print(f"Missing required file: {file}")
            return False

    # Check for model weights
    safetensors_files = list(model_path.glob("*.safetensors"))
    bin_files = list(model_path.glob("*.bin"))

    if not safetensors_files and not bin_files:
        print("No model weights found (*.safetensors or *.bin)")
        return False

    print(f"Model verification passed:")
    print(f"  - Config: {(model_path / 'config.json').exists()}")
    print(f"  - Weights: {len(safetensors_files) + len(bin_files)} files")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download models for VRA-ERV")
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODELS_TO_DOWNLOAD.keys()) + ["all"],
        default="all",
        help="Model to download",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./pre-trained_models",
        help="Output directory for downloaded models",
    )
    parser.add_argument(
        "--mirror",
        type=str,
        default="https://hf-mirror.com",
        help="HuggingFace mirror URL",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable resume download",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if model exists",
    )
    parser.add_argument(
        "--token",
        type=str,
        help="HuggingFace authentication token",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify downloaded models",
    )

    args = parser.parse_args()

    if args.model == "all":
        results = download_all_models(
            output_base_dir=args.output_dir,
            mirror=args.mirror,
            skip_existing=not args.force,
        )

        if args.verify:
            print("\n" + "="*60)
            print("Verifying downloaded models...")
            print("="*60)
            for model_id, path in results.items():
                if path:
                    print(f"\nVerifying {model_id}...")
                    verify_model(path)
    else:
        model_path = download_model(
            model_id=args.model,
            output_dir=os.path.join(args.output_dir, args.model.replace("/", "_")),
            mirror=args.mirror,
            resume=not args.no_resume,
            token=args.token,
        )

        if args.verify:
            verify_model(model_path)


if __name__ == "__main__":
    main()
