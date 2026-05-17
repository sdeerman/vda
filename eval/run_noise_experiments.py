"""
Experiment Runner for Noise-Aware Evaluation.

Runs G1-G5 experiments across different configurations.
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.adapters import get_adapter
from eval.noise_aware_inference import NoiseAwareInference, save_results
from eval.compute_metrics_noise_aware import MetricsCalculator, save_metrics


# Experiment group configurations
EXPERIMENT_GROUPS = {
    "G1": {
        "name": "ERV Baseline on Clean Input",
        "noise_type": "clean",
        "prompt_mode": "baseline",
        "tool_mode": "none",
    },
    "G2": {
        "name": "ERV Baseline on Noisy Input",
        "noise_type": "all",  # Will be expanded
        "prompt_mode": "baseline",
        "tool_mode": "none",
    },
    "G3": {
        "name": "ERV + Noise-Aware Prompt (Predicted Tool)",
        "noise_type": "all",
        "prompt_mode": "noise_aware",
        "tool_mode": "predicted",
    },
    "G4": {
        "name": "ERV + Noise-Aware Prompt (Oracle Tool)",
        "noise_type": "all",
        "prompt_mode": "noise_aware",
        "tool_mode": "oracle",
    },
    "G5": {
        "name": "ERV + Noise-Aware Prompt (Clean)",
        "noise_type": "clean",
        "prompt_mode": "noise_aware",
        "tool_mode": "predicted",
    },
}

NOISE_TYPES = ["clean", "gaussian_blur", "motion_blur", "jpeg_compression",
               "downsample_upsample", "synthetic_occlusion"]
SEVERITIES = ["low", "medium", "high"]


class ExperimentRunner:
    """Runner for noise-aware evaluation experiments."""

    def __init__(
        self,
        dataset: str,
        data_root: Optional[str],
        model_path: str,
        config_path: str,
        output_base_dir: str,
    ):
        """Initialize experiment runner.

        Args:
            dataset: Dataset name
            data_root: Data root directory
            model_path: Path to model checkpoint
            config_path: Path to eval config
            output_base_dir: Base output directory
        """
        self.dataset = dataset
        self.data_root = data_root
        self.model_path = model_path
        self.config_path = config_path
        self.output_base_dir = Path(output_base_dir) / dataset.lower()
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        logger.info(f"Loading dataset: {dataset}")
        self.adapter = get_adapter(dataset, data_root)
        _, self.samples = self.adapter.get_or_create_label_file()
        logger.info(f"Loaded {len(self.samples)} samples")

        # Initialize inference
        self.inference = None

    def load_inference(self):
        """Load model and inference components."""
        self.inference = NoiseAwareInference(self.model_path)
        self.inference.load_model(self.config_path)
        self.inference.setup_noise_augment()
        self.inference.setup_noise_probe()

    def run_experiment(
        self,
        group: str,
        noise_type: str,
        severity: str = "medium",
        num_samples: Optional[int] = None,
        modal: str = "video_audio",
    ) -> Dict[str, Any]:
        """Run a single experiment.

        Args:
            group: Experiment group (G1-G5)
            noise_type: Noise type
            severity: Noise severity
            num_samples: Limit number of samples
            modal: Modality to use

        Returns:
            Dict with results and metadata
        """
        if self.inference is None:
            self.load_inference()

        # Get experiment config
        exp_config = EXPERIMENT_GROUPS[group]

        # Select samples
        samples = self.samples[:num_samples] if num_samples else self.samples

        # Create output directory
        output_dir = self.output_base_dir / group.lower() / noise_type / severity
        output_dir.mkdir(parents=True, exist_ok=True)

        # Run inference
        logger.info(f"Running {group}: {exp_config['name']}")
        logger.info(f"  noise_type={noise_type}, severity={severity}")
        logger.info(f"  prompt_mode={exp_config['prompt_mode']}, tool_mode={exp_config['tool_mode']}")

        results = self.inference.run_batch_inference(
            samples=samples,
            noise_type=noise_type,
            severity=severity,
            prompt_mode=exp_config['prompt_mode'],
            tool_mode=exp_config['tool_mode'],
            modal=modal,
        )

        # Save results
        results_path = output_dir / "results.jsonl"
        save_results(results, str(results_path))

        # Save failed cases
        failed_cases = [r for r in results if r.error]
        if failed_cases:
            failed_path = output_dir / "failed_cases.jsonl"
            with open(failed_path, 'w') as f:
                for r in failed_cases:
                    f.write(json.dumps(r.to_dict(), ensure_ascii=False) + '\n')

        # Compute metrics
        calculator = MetricsCalculator()
        metrics = calculator.compute_from_results(
            [r.to_dict() for r in results],
            self.dataset,
        )

        # Save metrics
        save_metrics(metrics, str(output_dir))

        return {
            "group": group,
            "noise_type": noise_type,
            "severity": severity,
            "num_samples": len(samples),
            "num_failed": len(failed_cases),
            "output_dir": str(output_dir),
            "metrics": metrics.__dict__,
        }

    def run_all_experiments(
        self,
        groups: Optional[List[str]] = None,
        noise_types: Optional[List[str]] = None,
        severities: Optional[List[str]] = None,
        num_samples: Optional[int] = None,
        modal: str = "video_audio",
    ) -> List[Dict[str, Any]]:
        """Run multiple experiments.

        Args:
            groups: List of experiment groups (default: all)
            noise_types: List of noise types (default: all)
            severities: List of severities (default: all)
            num_samples: Limit number of samples per experiment
            modal: Modality to use

        Returns:
            List of experiment results
        """
        if groups is None:
            groups = list(EXPERIMENT_GROUPS.keys())

        if noise_types is None:
            noise_types = NOISE_TYPES

        if severities is None:
            severities = SEVERITIES

        all_results = []

        for group in groups:
            exp_config = EXPERIMENT_GROUPS[group]

            # Determine noise types for this group
            if exp_config["noise_type"] == "all":
                group_noise_types = [n for n in noise_types if n != "clean"]
            else:
                group_noise_types = [exp_config["noise_type"]]

            for noise_type in group_noise_types:
                for severity in severities:
                    if noise_type == "clean":
                        # Skip severity for clean
                        result = self.run_experiment(
                            group=group,
                            noise_type=noise_type,
                            severity="none",
                            num_samples=num_samples,
                            modal=modal,
                        )
                        all_results.append(result)
                    else:
                        result = self.run_experiment(
                            group=group,
                            noise_type=noise_type,
                            severity=severity,
                            num_samples=num_samples,
                            modal=modal,
                        )
                        all_results.append(result)

        # Generate summary report
        self._generate_summary_report(all_results)

        return all_results

    def _generate_summary_report(self, results: List[Dict[str, Any]]):
        """Generate summary report across all experiments.

        Args:
            results: List of experiment results
        """
        summary_path = self.output_base_dir / "reports" / "summary.md"
        summary_path.parent.mkdir(parents=True, exist_ok=True)

        with open(summary_path, 'w') as f:
            f.write("# Noise-Aware Evaluation Summary\n\n")
            f.write(f"## Dataset: {self.dataset}\n\n")
            f.write(f"Total samples: {len(self.samples)}\n\n")

            # Table of results
            f.write("## Results Summary\n\n")
            f.write("| Group | Noise Type | Severity | WAR | UAR | F1 | VOR |\n")
            f.write("|-------|------------|----------|-----|-----|-----|-----|\n")

            for r in results:
                metrics = r.get('metrics', {})
                emotion_metrics = metrics.get('emotion_recognition', {})
                visual_metrics = metrics.get('visual_evidence', {})

                war = emotion_metrics.get('war', 0)
                uar = emotion_metrics.get('uar', 0)
                f1 = emotion_metrics.get('f1_macro', 0)
                vor = visual_metrics.get('vor', 0)

                f.write(f"| {r['group']} | {r['noise_type']} | {r['severity']} "
                       f"| {war:.3f} | {uar:.3f} | {f1:.3f} | {vor:.3f} |\n")

            f.write("\n")

            # NRD analysis
            f.write("## Noise Robustness Analysis\n\n")
            f.write("NRD (Noise Robustness Drop) = Score(clean) - Score(noisy)\n\n")

            # Group by noise type
            noise_results = {}
            for r in results:
                if r['noise_type'] != 'clean':
                    noise_type = r['noise_type']
                    if noise_type not in noise_results:
                        noise_results[noise_type] = {'clean': None, 'noisy': []}

                    if r['group'] == 'G1' or r['group'] == 'G5':
                        noise_results[noise_type]['clean'] = r
                    else:
                        noise_results[noise_type]['noisy'].append(r)

            for noise_type, data in noise_results.items():
                f.write(f"### {noise_type}\n\n")

                if data['clean']:
                    clean_war = data['clean']['metrics']['emotion_recognition']['war']
                    f.write(f"Clean WAR: {clean_war:.3f}\n")

                for noisy_r in data['noisy']:
                    noisy_war = noisy_r['metrics']['emotion_recognition']['war']
                    nrd = data['clean']['metrics']['emotion_recognition']['war'] - noisy_war
                    f.write(f"{noisy_r['group']} WAR: {noisy_war:.3f} (NRD: {nrd:.3f})\n")

                f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Run noise-aware evaluation experiments")
    parser.add_argument("--dataset", type=str, required=True,
                       choices=["MER2023", "DFEW", "MAFW", "all"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--model_path", type=str,
                       default="")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/noise_eval")
    parser.add_argument("--groups", type=str, default=None,
                       help="Comma-separated list of groups (G1-G5)")
    parser.add_argument("--noise_types", type=str, default=None,
                       help="Comma-separated list of noise types")
    parser.add_argument("--severities", type=str, default=None,
                       help="Comma-separated list of severities")
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Limit number of samples")
    parser.add_argument("--modal", type=str, default="video_audio")
    parser.add_argument("--action", type=str, default="run",
                       choices=["run", "scan_only", "list_configs"],
                       help="Action to perform")

    args = parser.parse_args()

    # Parse list arguments
    groups = [g.strip() for g in args.groups.split(',')] if args.groups else None
    noise_types = [n.strip() for n in args.noise_types.split(',')] if args.noise_types else None
    severities = [s.strip() for s in args.severities.split(',')] if args.severities else None

    if args.action == "list_configs":
        print("Experiment Groups:")
        for key, config in EXPERIMENT_GROUPS.items():
            print(f"  {key}: {config['name']}")
        print(f"\nNoise Types: {NOISE_TYPES}")
        print(f"Severities: {SEVERITIES}")
        return

    if args.action == "scan_only":
        # Only scan dataset and generate label files
        datasets = [args.dataset] if args.dataset != "all" else ["MER2023", "DFEW", "MAFW"]
        for ds in datasets:
            adapter = get_adapter(ds, args.data_root)
            label_path, samples = adapter.get_or_create_label_file(force_rescan=True)
            print(f"{ds}: {len(samples)} samples, label file: {label_path}")
        return

    # Run experiments
    datasets = [args.dataset] if args.dataset != "all" else ["MER2023", "DFEW", "MAFW"]

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Running experiments for {dataset}")
        print(f"{'='*60}\n")

        runner = ExperimentRunner(
            dataset=dataset,
            data_root=args.data_root,
            model_path=args.model_path,
            config_path=args.config,
            output_base_dir=args.output_dir,
        )

        runner.run_all_experiments(
            groups=groups,
            noise_types=noise_types,
            severities=severities,
            num_samples=args.num_samples,
            modal=args.modal,
        )

        print(f"\nCompleted experiments for {dataset}")
        print(f"Results saved to: {runner.output_base_dir}")


if __name__ == "__main__" and False:
    main()


# Updated implementation below owns the runnable CLI for ERV_test.

from dataclasses import dataclass
import csv

from utils.noise_sidecar import NoiseSidecarStore
from utils.overclaim import detect_overclaim


GROUP_SPECS = {
    "N1": {
        "name": "ERV baseline on native noisy input",
        "dir_name": "native_baseline",
        "prompt_mode": "baseline",
        "tool_mode": "predicted",
        "injection_style": "legacy",
        "noise_type": "native",
        "severity": "observed",
        "track": "primary_native",
        "noise_origin": "native",
    },
    "N2": {
        "name": "ERV predicted noise-aware prompt on native noisy input",
        "dir_name": "native_predicted_noise_prompt",
        "prompt_mode": "noise_aware",
        "tool_mode": "predicted",
        "injection_style": "legacy",
        "noise_type": "native",
        "severity": "observed",
        "track": "primary_native",
        "noise_origin": "native",
    },
    "G1": {
        "name": "ERV baseline on synthetic clean control",
        "dir_name": "clean_baseline",
        "prompt_mode": "baseline",
        "tool_mode": "predicted",
        "injection_style": "legacy",
        "noise_type": "clean",
        "severity": "none",
        "track": "synthetic_ablation",
        "noise_origin": "synthetic",
    },
    "G2": {
        "name": "ERV baseline on synthetic noisy input",
        "dir_name": "noisy_baseline",
        "prompt_mode": "baseline",
        "tool_mode": "predicted",
        "injection_style": "legacy",
        "noise_type": "all",
        "severity": "all",
        "track": "synthetic_ablation",
        "noise_origin": "synthetic",
    },
    "G3": {
        "name": "ERV generic noise-aware prompt on synthetic noisy input",
        "dir_name": "noise_aware_prompt",
        "prompt_mode": "noise_aware",
        "tool_mode": "none",
        "injection_style": "legacy",
        "noise_type": "all",
        "severity": "all",
        "track": "synthetic_ablation",
        "noise_origin": "synthetic",
    },
    "G4": {
        "name": "ERV oracle noise-aware prompt on synthetic noisy input",
        "dir_name": "oracle_noise_prompt",
        "prompt_mode": "noise_aware",
        "tool_mode": "oracle",
        "injection_style": "legacy",
        "noise_type": "all",
        "severity": "all",
        "track": "synthetic_ablation",
        "noise_origin": "synthetic",
    },
    "G5": {
        "name": "ERV predicted noise-aware prompt on synthetic noisy input",
        "dir_name": "predicted_noise_prompt",
        "prompt_mode": "noise_aware",
        "tool_mode": "predicted",
        "injection_style": "legacy",
        "noise_type": "all",
        "severity": "all",
        "track": "synthetic_ablation",
        "noise_origin": "synthetic",
    },
}

EXPERIMENT_PROFILES = {
    "primary_native": ["N1", "N2"],
    "synthetic_ablation": ["G1", "G2", "G3", "G4", "G5"],
    "full": ["N1", "N2", "G1", "G2", "G3", "G4", "G5"],
    "manual": [],
}

SUPPORTED_NOISE_TYPES = [
    "native",
    "clean",
    "gaussian_blur",
    "motion_blur",
    "jpeg_compression",
    "downsample_upsample",
    "synthetic_occlusion",
]
SUPPORTED_SEVERITIES = ["low", "medium", "high"]


@dataclass
class ExperimentRecord:
    dataset: str
    group: str
    group_name: str
    track: str
    noise_type: str
    severity: str
    prompt_mode: str
    tool_mode: str
    output_dir: str
    num_samples: int
    failed_samples: int
    metrics: Dict[str, Any]

    def row(self) -> Dict[str, Any]:
        emotion = self.metrics.get("emotion_recognition", {})
        explanation = self.metrics.get("explanation_consistency", {})
        visual = self.metrics.get("visual_evidence", {})
        summary = self.metrics.get("summary", {})
        return {
            "dataset": self.dataset,
            "group": self.group,
            "group_name": self.group_name,
            "track": self.track,
            "noise_type": self.noise_type,
            "severity": self.severity,
            "prompt_mode": self.prompt_mode,
            "tool_mode": self.tool_mode,
            "num_samples": self.num_samples,
            "failed_samples": self.failed_samples,
            "accuracy": emotion.get("accuracy", 0.0),
            "war": emotion.get("war", 0.0),
            "uar": emotion.get("uar", 0.0),
            "f1_macro": emotion.get("f1_macro", 0.0),
            "f1_weighted": emotion.get("f1_weighted", 0.0),
            "eea": explanation.get("eea", 0.0),
            "epc": explanation.get("epc", 0.0),
            "fcr": explanation.get("fcr", 0.0),
            "vor": visual.get("vor", 0.0),
            "valid_answer_count": summary.get("valid_answer_count", 0),
            "invalid_answer_count": summary.get("invalid_answer_count", 0),
            "truncated_answer_count": summary.get("truncated_answer_count", 0),
            "invalid_answer_rate": summary.get("invalid_answer_rate", 0.0),
            "output_dir": self.output_dir,
        }


def _default_split(dataset: str) -> str:
    return "noise" if dataset.upper() == "MER2023" else "test"


def _default_config(dataset: str) -> str:
    return f"configs/eval/eval_{dataset.upper()}.yaml"


def _parse_choice_list(raw: str, supported: List[str]) -> List[str]:
    value = raw.strip().lower()
    if value == "all":
        return list(supported)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _groups_from_manual(prompt_mode: str, tool_mode: str, noise_type: str) -> List[str]:
    if noise_type == "native" and prompt_mode == "baseline" and tool_mode == "predicted":
        return ["N1"]
    if noise_type == "native" and prompt_mode == "noise_aware" and tool_mode == "predicted":
        return ["N2"]
    if prompt_mode == "baseline" and tool_mode == "none":
        return ["G1"] if noise_type == "clean" else ["G2"]
    if prompt_mode == "noise_aware" and tool_mode == "none":
        return ["G3"]
    if prompt_mode == "noise_aware" and tool_mode == "oracle":
        return ["G4"]
    if prompt_mode == "noise_aware" and tool_mode == "predicted":
        return ["G5"]
    return EXPERIMENT_PROFILES["primary_native"]


class ExperimentRunner:
    def __init__(
        self,
        dataset: str,
        data_root: Optional[str],
        split: str,
        fold: str,
        model_path: str,
        emotion_verifier_path: str,
        config_path: str,
        output_base_dir: str,
        modal: str = "video_audio",
        use_text_field: bool = False,
        temperature: float = 0.0,
        max_new_tokens: int = 64,
        num_shards: int = 1,
        shard_id: int = 0,
        noise_sidecar_dir: str = "outputs/noise_sidecars",
        force_sidecar_refresh: bool = False,
    ) -> None:
        self.dataset = dataset.upper()
        self.split = split
        self.output_base_dir = Path(output_base_dir)
        self.dataset_output_dir = self.output_base_dir / self.dataset.lower()
        self.dataset_output_dir.mkdir(parents=True, exist_ok=True)
        self.noise_sidecar_root = Path(noise_sidecar_dir)
        self.force_sidecar_refresh = force_sidecar_refresh
        self.num_shards = max(1, int(num_shards))
        self.shard_id = int(shard_id)
        self.run_root = self.dataset_output_dir
        if self.num_shards > 1:
            self.run_root = self.dataset_output_dir / "shards" / f"shard_{self.shard_id:02d}"
            self.run_root.mkdir(parents=True, exist_ok=True)
        self.adapter = get_adapter(self.dataset, data_root=data_root, split=split, fold=fold)
        self.samples = self.adapter.get_samples(force_rescan=False)
        if self.num_shards > 1:
            self.samples = [sample for index, sample in enumerate(self.samples) if index % self.num_shards == self.shard_id]
        self.inference = NoiseAwareInference(
            model_path=model_path,
            emotion_verifier_path=emotion_verifier_path,
            modal=modal,
            use_text_field=use_text_field,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        self.inference.load_model(config_path)
        self.inference.setup_noise_augment()
        self.inference.setup_noise_probe()
        self.metrics_calculator = MetricsCalculator()

    def run_single(
        self,
        group_key: str,
        noise_type: str,
        severity: str,
        num_samples: Optional[int],
    ) -> ExperimentRecord:
        group_spec = GROUP_SPECS[group_key]
        samples = self.samples[:num_samples] if num_samples else self.samples
        output_dir = self.run_root / group_spec["dir_name"]
        if noise_type not in {"clean", "native"}:
            output_dir = output_dir / noise_type / severity
        output_dir.mkdir(parents=True, exist_ok=True)

        noisy_dir = output_dir / "noisy_videos"
        sidecar_store = self._make_sidecar_store(group_spec, output_dir, noise_type, severity)
        results = self.inference.run_batch_inference(
            samples=samples,
            noise_type=noise_type,
            severity=severity,
            prompt_mode=group_spec["prompt_mode"],
            tool_mode=group_spec["tool_mode"],
            injection_style=group_spec.get("injection_style", "legacy"),
            noisy_video_dir=str(noisy_dir),
            sidecar_store=sidecar_store,
            noise_origin=group_spec["noise_origin"],
        )

        results_path = output_dir / "results.jsonl"
        save_results(results, str(results_path))

        result_dicts = [result.to_dict() for result in results]
        failed = [item for item in result_dicts if item.get("error")]
        if failed:
            with (output_dir / "failed_cases.jsonl").open("w", encoding="utf-8") as handle:
                for item in failed:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")

        overclaims = [item for item in result_dicts if item.get("overclaim")]
        if overclaims:
            with (output_dir / "overclaim_cases.jsonl").open("w", encoding="utf-8") as handle:
                for item in overclaims:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")

        metrics = self.metrics_calculator.compute_from_results(result_dicts, self.dataset)
        save_metrics(metrics, str(output_dir))
        self.inference.label_mapper.dump_decisions(output_dir / "label_mapping_decisions.yaml")
        config_snapshot = {
            "dataset": self.dataset,
            "group": group_key,
            "group_name": group_spec["name"],
            "noise_type": noise_type,
            "severity": severity,
            "prompt_mode": group_spec["prompt_mode"],
            "tool_mode": group_spec["tool_mode"],
            "prompt_injection_style": group_spec.get("injection_style", "legacy"),
            "prompt_gate_version": group_spec.get("injection_style", "legacy"),
            "model_path": self.inference.model_path,
            "emotion_verifier_path": self.inference.emotion_verifier.model_path,
            "manifest_path": str(self.adapter.manifest_path),
            "noise_sidecar_path": None if sidecar_store is None else str(sidecar_store.path),
            "modal": self.inference.modal,
            "use_text_field": self.inference.use_text_field,
            "temperature": self.inference.temperature,
            "max_new_tokens": self.inference.max_new_tokens,
            "batch_size": 1,
            "num_shards": self.num_shards,
            "shard_id": self.shard_id,
        }
        (output_dir / "experiment_config.json").write_text(json.dumps(config_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")

        return ExperimentRecord(
            dataset=self.dataset,
            group=group_key,
            group_name=group_spec["name"],
            track=group_spec["track"],
            noise_type=noise_type,
            severity=severity,
            prompt_mode=group_spec["prompt_mode"],
            tool_mode=group_spec["tool_mode"],
            output_dir=str(output_dir),
            num_samples=len(samples),
            failed_samples=len(failed),
            metrics=metrics.to_dict(),
        )

    def _make_sidecar_store(
        self,
        group_spec: Dict[str, Any],
        output_dir: Path,
        noise_type: str,
        severity: str,
    ) -> Optional[NoiseSidecarStore]:
        tool_mode = group_spec["tool_mode"]
        if tool_mode not in {"predicted", "oracle"}:
            return None

        if group_spec["track"] == "primary_native":
            if self.num_shards > 1:
                sidecar_path = self.noise_sidecar_root / self.dataset.lower() / self.split / f"{tool_mode}_probe_shard_{self.shard_id:02d}.jsonl"
            else:
                sidecar_path = self.noise_sidecar_root / self.dataset.lower() / self.split / f"{tool_mode}_probe.jsonl"
        elif tool_mode == "oracle":
            sidecar_path = output_dir / "oracle_noise_sidecar.jsonl"
        else:
            sidecar_path = output_dir / "predicted_noise_sidecar.jsonl"

        return NoiseSidecarStore(str(sidecar_path), force_refresh=self.force_sidecar_refresh)


def _paired_native_delta(native_baseline: Dict[str, Any], native_prompt: Dict[str, Any]) -> Dict[str, float]:
    return {
        "accuracy": native_prompt["accuracy"] - native_baseline["accuracy"],
        "uar": native_prompt["uar"] - native_baseline["uar"],
        "eea": native_prompt["eea"] - native_baseline["eea"],
        "epc": native_prompt["epc"] - native_baseline["epc"],
        "fcr": native_prompt["fcr"] - native_baseline["fcr"],
        "vor": native_baseline["vor"] - native_prompt["vor"],
        "invalid_answer_rate": native_baseline["invalid_answer_rate"] - native_prompt["invalid_answer_rate"],
    }


def _hypothesis_status(delta: Dict[str, float]) -> str:
    if delta["vor"] > 0 and delta["fcr"] > 0:
        return "supports"
    if delta["vor"] < 0 or delta["fcr"] < 0:
        return "does not support"
    if delta["accuracy"] > 0 or delta["epc"] > 0 or delta["eea"] > 0 or delta["vor"] > 0 or delta["fcr"] > 0:
        return "mixed"
    return "does not support"


def _native_gate_pass(delta: Dict[str, float]) -> bool:
    return delta["vor"] > 0 and delta["fcr"] > 0


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_overclaim_matches(think: str, keyword_cfg: Dict[str, Any]) -> List[str]:
    lowered = (think or "").lower()
    keywords = keyword_cfg.get("english", {}).get("strong_visual", []) + keyword_cfg.get("chinese", {}).get("strong_visual", [])
    return [keyword for keyword in keywords if keyword.lower() in lowered]


def _extract_snippets(think: str, keywords: List[str], window: int = 50) -> List[str]:
    snippets: List[str] = []
    source = think or ""
    lowered = source.lower()
    for keyword in keywords[:3]:
        idx = lowered.find(keyword.lower())
        if idx == -1:
            continue
        start = max(0, idx - window)
        end = min(len(source), idx + len(keyword) + window)
        snippets.append(source[start:end].replace("\n", " ").strip())
    return snippets


def _diagnose_overclaim_case(think: str, keywords: List[str]) -> str:
    lowered = (think or "").lower()
    caution_markers = [
        "cannot rely on visual",
        "visual quality is low",
        "hard to see",
        "unclear facial",
        "difficult to observe",
        "avoid overclaiming",
        "视觉",
        "看不清",
        "难以看出",
    ]
    if keywords and any(marker in lowered for marker in caution_markers):
        return "possible_keyword_rule_ambiguity"
    if keywords:
        return "likely_prompt_guidance_failure"
    return "unconfirmed"


def _build_low_reliability_diagnostic(records: List[ExperimentRecord]) -> Dict[str, Any]:
    keyword_cfg = yaml.safe_load(Path("configs/overclaim_keywords.yaml").read_text(encoding="utf-8"))
    diagnostics: Dict[str, Any] = {}
    datasets = sorted({record.dataset for record in records})
    for dataset in datasets:
        n1 = next((record for record in records if record.dataset == dataset and record.group == "N1"), None)
        n2 = next((record for record in records if record.dataset == dataset and record.group == "N2"), None)
        if n1 is None or n2 is None:
            continue
        n1_results = _load_jsonl(Path(n1.output_dir) / "results.jsonl")
        n2_results = _load_jsonl(Path(n2.output_dir) / "results.jsonl")
        n1_low = {item["sample_id"]: item for item in n1_results if ((item.get("vision_noise_report") or {}).get("vision_reliability") == "low")}
        n2_low = {item["sample_id"]: item for item in n2_results if ((item.get("vision_noise_report") or {}).get("vision_reliability") == "low")}
        n1_over = {sample_id: item for sample_id, item in n1_low.items() if detect_overclaim(item.get("think", ""), keyword_cfg)}
        n2_over = {sample_id: item for sample_id, item in n2_low.items() if detect_overclaim(item.get("think", ""), keyword_cfg)}
        n1_only = sorted(set(n1_over) - set(n2_over))
        n2_only = sorted(set(n2_over) - set(n1_over))
        both = sorted(set(n1_over) & set(n2_over))

        def describe(item: Dict[str, Any]) -> Dict[str, Any]:
            verifier = item.get("emotion_verifier_result") or {}
            keywords = _extract_overclaim_matches(item.get("think", ""), keyword_cfg)
            return {
                "sample_id": item.get("sample_id"),
                "label": item.get("label"),
                "answer": item.get("answer"),
                "answer_mapped": item.get("answer_mapped"),
                "answer_parse_status": item.get("answer_parse_status"),
                "invalid_answer_reason": item.get("invalid_answer_reason"),
                "verifier_label": verifier.get("dataset_label"),
                "trigger_keywords": keywords,
                "think_snippets": _extract_snippets(item.get("think", ""), keywords),
                "likely_cause": _diagnose_overclaim_case(item.get("think", ""), keywords),
            }

        dataset_diag = {
            "dataset": dataset,
            "n1_low_reliability_samples": len(n1_low),
            "n2_low_reliability_samples": len(n2_low),
            "n1_overclaim_count": len(n1_over),
            "n2_overclaim_count": len(n2_over),
            "n1_vor": (len(n1_over) / len(n1_low)) if n1_low else 0.0,
            "n2_vor": (len(n2_over) / len(n2_low)) if n2_low else 0.0,
            "same_low_reliability_sample_count": len(n1_low) == len(n2_low),
            "n1_only_overclaim_sample_ids": n1_only,
            "n2_only_overclaim_sample_ids": n2_only,
            "both_overclaim_sample_ids": both,
            "n1_only_overclaims": [describe(n1_over[sample_id]) for sample_id in n1_only],
            "n2_only_overclaims": [describe(n2_over[sample_id]) for sample_id in n2_only],
            "both_overclaims": [describe(n2_over[sample_id]) for sample_id in both],
        }
        if len(n2_over) > len(n1_over):
            dataset_diag["diagnostic_note"] = (
                "N2 produced more low-reliability overclaims than N1. Review the N2-only cases first; "
                "if matched snippets still contain strong facial assertions, treat this as prompt-guidance failure."
            )
        elif len(n2_over) < len(n1_over):
            dataset_diag["diagnostic_note"] = "N2 reduced low-reliability overclaims relative to N1."
        else:
            dataset_diag["diagnostic_note"] = "N1 and N2 have the same overclaim count; inspect sample-level differences."
        diagnostics[dataset] = dataset_diag
    return diagnostics


def _write_low_reliability_diagnostic(records: List[ExperimentRecord], output_root: Path) -> Dict[str, Any]:
    diagnostic = _build_low_reliability_diagnostic(records)
    (output_root / "low_reliability_diagnostic.json").write_text(
        json.dumps(diagnostic, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path = output_root / "low_reliability_diagnostic.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Low Reliability Diagnostic\n\n")
        if not diagnostic:
            handle.write("No paired N1/N2 runs available.\n")
            return diagnostic
        for dataset, payload in diagnostic.items():
            handle.write(f"## {dataset}\n\n")
            handle.write(f"- N1 low reliability samples: {payload['n1_low_reliability_samples']}\n")
            handle.write(f"- N2 low reliability samples: {payload['n2_low_reliability_samples']}\n")
            handle.write(f"- N1 overclaim count / VOR: {payload['n1_overclaim_count']} / {payload['n1_vor']:.3f}\n")
            handle.write(f"- N2 overclaim count / VOR: {payload['n2_overclaim_count']} / {payload['n2_vor']:.3f}\n")
            handle.write(f"- Same low-reliability sample count: {payload['same_low_reliability_sample_count']}\n")
            handle.write(f"- N1 only overclaim sample_ids: {', '.join(payload['n1_only_overclaim_sample_ids']) or 'none'}\n")
            handle.write(f"- N2 only overclaim sample_ids: {', '.join(payload['n2_only_overclaim_sample_ids']) or 'none'}\n")
            handle.write(f"- Both overclaim sample_ids: {', '.join(payload['both_overclaim_sample_ids']) or 'none'}\n")
            handle.write(f"- Diagnostic note: {payload['diagnostic_note']}\n\n")
            for section_name in ("n2_only_overclaims", "n1_only_overclaims", "both_overclaims"):
                cases = payload.get(section_name, [])
                if not cases:
                    continue
                handle.write(f"### {section_name}\n\n")
                for item in cases:
                    handle.write(
                        f"- {item['sample_id']}: label={item['label']}, answer={item['answer_mapped']}, "
                        f"verifier={item['verifier_label']}, parse={item['answer_parse_status']}, "
                        f"cause={item['likely_cause']}, keywords={', '.join(item['trigger_keywords']) or 'none'}\n"
                    )
                    for snippet in item["think_snippets"]:
                        handle.write(f"  snippet: {snippet}\n")
                handle.write("\n")
    return diagnostic


def _write_summary(records: List[ExperimentRecord], output_base_dir: str) -> None:
    output_root = Path(output_base_dir) / "reports"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = [record.row() for record in records]

    json_path = output_root / "summary.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_root / "summary.csv"
    fieldnames = list(rows[0].keys()) if rows else [
        "dataset", "group", "group_name", "track", "noise_type", "severity", "prompt_mode", "tool_mode",
        "num_samples", "failed_samples", "accuracy", "war", "uar", "f1_macro", "f1_weighted",
        "eea", "epc", "fcr", "vor", "valid_answer_count", "invalid_answer_count",
        "truncated_answer_count", "invalid_answer_rate", "output_dir",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    failed_path = output_root / "failed_cases.jsonl"
    overclaim_path = output_root / "overclaim_cases.jsonl"
    with failed_path.open("w", encoding="utf-8") as failed_handle, overclaim_path.open("w", encoding="utf-8") as overclaim_handle:
        for record in records:
            out_dir = Path(record.output_dir)
            cur_failed = out_dir / "failed_cases.jsonl"
            cur_overclaim = out_dir / "overclaim_cases.jsonl"
            if cur_failed.exists():
                failed_handle.write(cur_failed.read_text(encoding="utf-8"))
            if cur_overclaim.exists():
                overclaim_handle.write(cur_overclaim.read_text(encoding="utf-8"))

    diagnostic = _write_low_reliability_diagnostic(records, output_root)
    gate_rows: List[Dict[str, Any]] = []

    md_path = output_root / "summary.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Noise-Aware Evaluation Summary\n\n")
        datasets = sorted({record.dataset for record in records})
        handle.write("## Datasets\n\n")
        for dataset in datasets:
            subset = [record for record in records if record.dataset == dataset]
            handle.write(f"- {dataset}: {subset[0].num_samples} samples per run\n")

        handle.write("\n## Overall Metrics\n\n")
        handle.write("| Dataset | Group | Track | Noise | Severity | Acc | UAR | F1 | EEA | EPC | FCR | VOR | Valid | Invalid | Trunc | InvRate |\n")
        handle.write("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['dataset']} | {row['group']} | {row['track']} | {row['noise_type']} | {row['severity']} "
                f"| {row['accuracy']:.3f} | {row['uar']:.3f} | {row['f1_macro']:.3f} | {row['eea']:.3f} | "
                f"{row['epc']:.3f} | {row['fcr']:.3f} | {row['vor']:.3f} | {row['valid_answer_count']} | "
                f"{row['invalid_answer_count']} | {row['truncated_answer_count']} | {row['invalid_answer_rate']:.3f} |\n"
            )

        handle.write("\n## Primary Native Comparison\n\n")
        for dataset in datasets:
            native_baseline = next((row for row in rows if row["dataset"] == dataset and row["group"] == "N1"), None)
            native_prompt = next((row for row in rows if row["dataset"] == dataset and row["group"] == "N2"), None)
            if native_baseline is None or native_prompt is None:
                handle.write(f"- {dataset}: no paired N1/N2 run available.\n")
                continue
            delta = _paired_native_delta(native_baseline, native_prompt)
            status = _hypothesis_status(delta)
            gate = _native_gate_pass(delta)
            gate_rows.append({"dataset": dataset, "status": status, "gate_pass": gate, "delta": delta})
            handle.write(
                f"- {dataset}: status={status}, gate_pass={gate}, "
                f"delta acc={delta['accuracy']:.3f}, uar={delta['uar']:.3f}, eea={delta['eea']:.3f}, "
                f"epc={delta['epc']:.3f}, fcr={delta['fcr']:.3f}, vor={delta['vor']:.3f}, "
                f"invalid_rate={delta['invalid_answer_rate']:.3f}\n"
            )

        handle.write("\n## Reliability-Conditioned Metrics\n\n")
        for record in records:
            reliability = record.metrics.get("reliability_conditioned", {})
            if not reliability:
                continue
            handle.write(f"### {record.dataset} {record.group} {record.noise_type}/{record.severity}\n\n")
            handle.write("| Reliability | Acc | EEA | EPC | FCR | VOR |\n")
            handle.write("|---|---:|---:|---:|---:|---:|\n")
            for level, values in reliability.items():
                handle.write(
                    f"| {level} | {values.get('accuracy', 0.0):.3f} | {values.get('eea', 0.0):.3f} | "
                    f"{values.get('epc', 0.0):.3f} | {values.get('fcr', 0.0):.3f} | {values.get('vor', 0.0):.3f} |\n"
                )
            handle.write("\n")

        handle.write("## Hypothesis Check\n\n")
        if gate_rows:
            for row in gate_rows:
                handle.write(
                    f"- {row['dataset']}: {row['status']} "
                    f"(requires VOR improvement and FCR improvement for full-run gate; gate_pass={row['gate_pass']}).\n"
                )
        else:
            handle.write("- No paired native runs available for hypothesis judgment.\n")

        handle.write("\n## Low Reliability Diagnostic\n\n")
        if diagnostic:
            handle.write(f"- Detailed sample-level analysis: [{(output_root / 'low_reliability_diagnostic.md').name}]({(output_root / 'low_reliability_diagnostic.md').name})\n")
        else:
            handle.write("- No paired native runs available.\n")

    (output_root / "gate_assessment.json").write_text(
        json.dumps(gate_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _run_dataset(
    dataset: str,
    data_root: Optional[str],
    split: str,
    fold: str,
    model_path: str,
    emotion_verifier_path: str,
    config_path: str,
    output_dir: str,
    groups: List[str],
    noise_types: List[str],
    severities: List[str],
    num_samples: Optional[int],
    modal: str,
    use_text_field: bool,
    temperature: float,
    max_new_tokens: int,
    num_shards: int,
    shard_id: int,
    noise_sidecar_dir: str,
    force_sidecar_refresh: bool,
) -> List[ExperimentRecord]:
    runner = ExperimentRunner(
        dataset=dataset,
        data_root=data_root,
        split=split,
        fold=fold,
        model_path=model_path,
        emotion_verifier_path=emotion_verifier_path,
        config_path=config_path,
        output_base_dir=output_dir,
        modal=modal,
        use_text_field=use_text_field,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        num_shards=num_shards,
        shard_id=shard_id,
        noise_sidecar_dir=noise_sidecar_dir,
        force_sidecar_refresh=force_sidecar_refresh,
    )
    records: List[ExperimentRecord] = []
    for group in groups:
        spec = GROUP_SPECS[group]
        if spec["noise_type"] in {"native", "clean"}:
            records.append(runner.run_single(group, spec["noise_type"], spec["severity"], num_samples))
            continue
        for noise_type in [item for item in noise_types if item not in {"clean", "native"}]:
            for severity in severities:
                records.append(runner.run_single(group, noise_type, severity, num_samples))
    return records


def _merge_sharded_dataset(
    dataset: str,
    output_dir: str,
    groups: List[str],
    noise_types: List[str],
    severities: List[str],
) -> List[ExperimentRecord]:
    dataset_key = dataset.upper()
    dataset_root = Path(output_dir) / dataset_key.lower()
    shard_root = dataset_root / "shards"
    if not shard_root.exists():
        raise FileNotFoundError(f"Shard root not found: {shard_root}")

    calculator = MetricsCalculator()
    merged_records: List[ExperimentRecord] = []
    shard_dirs = sorted(path for path in shard_root.iterdir() if path.is_dir())

    for group in groups:
        spec = GROUP_SPECS[group]
        combos = [(spec["noise_type"], spec["severity"])]
        if spec["noise_type"] not in {"native", "clean"}:
            combos = [(noise_type, severity) for noise_type in noise_types if noise_type not in {"clean", "native"} for severity in severities]

        for noise_type, severity in combos:
            merged_output_dir = dataset_root / spec["dir_name"]
            if noise_type not in {"native", "clean"}:
                merged_output_dir = merged_output_dir / noise_type / severity
            merged_output_dir.mkdir(parents=True, exist_ok=True)

            merged_items: List[Dict[str, Any]] = []
            for shard_dir in shard_dirs:
                source_dir = shard_dir / spec["dir_name"]
                if noise_type not in {"native", "clean"}:
                    source_dir = source_dir / noise_type / severity
                merged_items.extend(_load_jsonl(source_dir / "results.jsonl"))

            if not merged_items:
                continue

            with (merged_output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
                for item in merged_items:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")

            failed_items = [item for item in merged_items if item.get("error")]
            if failed_items:
                with (merged_output_dir / "failed_cases.jsonl").open("w", encoding="utf-8") as handle:
                    for item in failed_items:
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")

            overclaims = [item for item in merged_items if item.get("overclaim")]
            if overclaims:
                with (merged_output_dir / "overclaim_cases.jsonl").open("w", encoding="utf-8") as handle:
                    for item in overclaims:
                        handle.write(json.dumps(item, ensure_ascii=False) + "\n")

            metrics = calculator.compute_from_results(merged_items, dataset_key)
            save_metrics(metrics, str(merged_output_dir))

            config_snapshot = {
                "dataset": dataset_key,
                "group": group,
                "group_name": spec["name"],
                "noise_type": noise_type,
                "severity": severity,
                "prompt_mode": spec["prompt_mode"],
                "tool_mode": spec["tool_mode"],
                "merged_from_shards": [str(path) for path in shard_dirs],
            }
            (merged_output_dir / "experiment_config.json").write_text(
                json.dumps(config_snapshot, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            merged_records.append(
                ExperimentRecord(
                    dataset=dataset_key,
                    group=group,
                    group_name=spec["name"],
                    track=spec["track"],
                    noise_type=noise_type,
                    severity=severity,
                    prompt_mode=spec["prompt_mode"],
                    tool_mode=spec["tool_mode"],
                    output_dir=str(merged_output_dir),
                    num_samples=len(merged_items),
                    failed_samples=len(failed_items),
                    metrics=metrics.to_dict(),
                )
            )
    return merged_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Noise-aware evaluation runner for ERV_test.")
    parser.add_argument("--dataset", required=True, choices=["MER2023", "DFEW", "MAFW", "all"])
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--fold", default="5")
    parser.add_argument("--model_path", default="")
    parser.add_argument("--emotion_verifier_path", default="")
    parser.add_argument("--config", default=None)
    parser.add_argument("--groups", default=None)
    parser.add_argument("--experiment_profile", default="primary_native", choices=["primary_native", "synthetic_ablation", "full", "manual"])
    parser.add_argument("--noise_type", default="all")
    parser.add_argument("--severity", default="all")
    parser.add_argument("--prompt_mode", default="baseline", choices=["baseline", "noise_aware"])
    parser.add_argument("--tool_mode", default="none", choices=["none", "oracle", "predicted"])
    parser.add_argument("--output_dir", default="outputs/noise_eval")
    parser.add_argument("--noise_sidecar_dir", default="outputs/noise_sidecars")
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--modal", default="video_audio")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--merge_shards_only", action="store_true")
    parser.add_argument("--use_text_field", action="store_true")
    parser.add_argument("--scan_only", action="store_true")
    parser.add_argument("--force_rescan", action="store_true")
    parser.add_argument("--force_sidecar_refresh", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset != "all" else ["MER2023", "DFEW", "MAFW"]

    if args.scan_only:
        for dataset in datasets:
            adapter = get_adapter(dataset, data_root=args.data_root, split=args.split or _default_split(dataset), fold=args.fold)
            samples = adapter.get_samples(force_rescan=args.force_rescan)
            adapter.generate_label_file(samples)
            print(f"{dataset}: samples={len(samples)} manifest={adapter.manifest_path}")
        return

    if args.groups:
        groups = [item.strip() for item in args.groups.split(",") if item.strip()]
    elif args.experiment_profile != "manual":
        groups = list(EXPERIMENT_PROFILES[args.experiment_profile])
    else:
        groups = _groups_from_manual(args.prompt_mode, args.tool_mode, args.noise_type)
    noise_types = _parse_choice_list(args.noise_type, SUPPORTED_NOISE_TYPES)
    severities = _parse_choice_list(args.severity, SUPPORTED_SEVERITIES)
    num_samples = args.num_samples

    if args.smoke_test:
        groups = ["N1", "N2", "G2", "G4", "G5"]
        noise_types = [item for item in noise_types if item not in {"clean", "native"}] or ["gaussian_blur"]
        noise_types = noise_types[:1]
        severities = [item for item in severities if item in SUPPORTED_SEVERITIES] or ["medium"]
        severities = severities[:1]
        num_samples = 10

    if args.merge_shards_only:
        merged_records: List[ExperimentRecord] = []
        for dataset in datasets:
            merged_records.extend(
                _merge_sharded_dataset(
                    dataset=dataset,
                    output_dir=args.output_dir,
                    groups=groups,
                    noise_types=noise_types,
                    severities=severities,
                )
            )
        _write_summary(merged_records, args.output_dir)
        return

    records: List[ExperimentRecord] = []
    for dataset in datasets:
        config_path = args.config or _default_config(dataset)
        split = args.split or _default_split(dataset)
        records.extend(
            _run_dataset(
                dataset=dataset,
                data_root=args.data_root,
                split=split,
                fold=args.fold,
                model_path=args.model_path,
                emotion_verifier_path=args.emotion_verifier_path,
                config_path=config_path,
                output_dir=args.output_dir,
                groups=groups,
                noise_types=noise_types,
                severities=severities,
                num_samples=num_samples,
                modal=args.modal,
                use_text_field=args.use_text_field,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                num_shards=args.num_shards,
                shard_id=args.shard_id,
                noise_sidecar_dir=args.noise_sidecar_dir,
                force_sidecar_refresh=args.force_sidecar_refresh,
            )
        )

    _write_summary(records, args.output_dir)


if __name__ == "__main__":
    main()
