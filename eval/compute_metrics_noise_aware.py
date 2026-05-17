"""
Metrics Computation for Noise-Aware Evaluation.

Computes WAR, UAR, F1, EEA, EPC, FCR, VOR, NRD and other metrics.
"""

import json
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict, Counter
import numpy as np
from dataclasses import dataclass

from utils.overclaim import detect_overclaim

try:
    from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class MetricsResult:
    """Container for metrics results."""
    emotion_recognition: Dict[str, float]
    noise_robustness: Dict[str, float]
    visual_evidence: Dict[str, float]
    reliability_conditioned: Dict[str, Dict[str, float]]
    per_noise_type: Dict[str, Dict[str, float]]
    summary: Dict[str, Any]


class MetricsCalculator:
    """Calculate metrics for noise-aware evaluation."""

    def __init__(self, overclaim_config_path: str = "configs/overclaim_keywords.yaml"):
        """Initialize metrics calculator.

        Args:
            overclaim_config_path: Path to overclaim keywords config
        """
        with open(overclaim_config_path, 'r') as f:
            self.overclaim_config = yaml.safe_load(f)

        self.dataset_labels = {
            "MER2023": ["angry", "happy", "sad", "neutral", "worried", "surprise"],
            "DFEW": ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger"],
            "MAFW": ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
                     "contempt", "anxiety", "helplessness", "disappointment"],
        }

    def compute_from_results(
        self,
        results: List[Dict[str, Any]],
        dataset: str,
    ) -> MetricsResult:
        """Compute metrics from inference results.

        Args:
            results: List of inference result dicts or InferenceResult objects
            dataset: Dataset name

        Returns:
            MetricsResult with all computed metrics
        """
        # Convert InferenceResult objects to dicts if needed
        normalized_results = []
        for r in results:
            if hasattr(r, 'to_dict'):
                normalized_results.append(r.to_dict())
            elif isinstance(r, dict):
                normalized_results.append(r)
            else:
                # Skip unsupported types
                continue

        results = normalized_results

        # Separate by noise type
        results_by_noise = defaultdict(list)
        clean_results = []
        noisy_results = []

        for r in results:
            noise_type = r.get('noise_type', 'clean')
            results_by_noise[noise_type].append(r)
            if noise_type == 'clean':
                clean_results.append(r)
            else:
                noisy_results.append(r)

        # 1. Emotion Recognition Metrics
        emotion_metrics = self._compute_emotion_metrics(results, dataset)

        # 2. Noise Robustness Metrics
        noise_robustness = self._compute_noise_robustness(clean_results, noisy_results, dataset)

        # 3. Visual Evidence Metrics (VOR)
        visual_evidence = self._compute_visual_evidence_metrics(results)

        # 4. Reliability-Conditioned Metrics
        reliability_metrics = self._compute_reliability_metrics(results, dataset)

        # 5. Per-Noise-Type Metrics
        per_noise_metrics = {}
        for noise_type, noise_results in results_by_noise.items():
            if noise_type != 'clean':
                per_noise_metrics[noise_type] = self._compute_emotion_metrics(noise_results, dataset)

        # 6. Summary statistics
        summary = {
            "total_samples": len(results),
            "clean_samples": len(clean_results),
            "noisy_samples": len(noisy_results),
            "failed_samples": sum(1 for r in results if r.get('error')),
            "by_noise_type": {k: len(v) for k, v in results_by_noise.items()},
        }

        return MetricsResult(
            emotion_recognition=emotion_metrics,
            noise_robustness=noise_robustness,
            visual_evidence=visual_evidence,
            reliability_conditioned=reliability_metrics,
            per_noise_type=per_noise_metrics,
            summary=summary,
        )

    def _compute_emotion_metrics(
        self,
        results: List[Dict[str, Any]],
        dataset: str,
    ) -> Dict[str, float]:
        """Compute emotion recognition metrics."""
        valid_results = [r for r in results if not r.get('error') and r.get('answer')]

        if not valid_results:
            return {"war": 0.0, "uar": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0, "accuracy": 0.0}

        labels = self.dataset_labels.get(dataset, [])
        predictions = [r.get('answer', '').lower() for r in valid_results]
        ground_truth = [r.get('label', '').lower() for r in valid_results]

        if SKLEARN_AVAILABLE:
            war = accuracy_score(ground_truth, predictions)
            uar = recall_score(ground_truth, predictions, average='macro', zero_division=0, labels=labels)
            f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0, labels=labels)
            f1_weighted = f1_score(ground_truth, predictions, average='weighted', zero_division=0, labels=labels)
        else:
            # Manual computation
            correct = sum(p == g for p, g in zip(predictions, ground_truth))
            war = correct / len(predictions)
            uar = self._compute_uar_manual(predictions, ground_truth, labels)
            f1_macro = 0.0
            f1_weighted = 0.0

        return {
            "war": float(war),
            "uar": float(uar),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "accuracy": float(war),
        }

    def _compute_uar_manual(
        self,
        predictions: List[str],
        ground_truth: List[str],
        labels: List[str],
    ) -> float:
        """Manually compute unweighted average recall."""
        recalls = []
        for label in labels:
            tp = sum(p == label and g == label for p, g in zip(predictions, ground_truth))
            actual_positive = sum(g == label for g in ground_truth)
            if actual_positive > 0:
                recalls.append(tp / actual_positive)
            else:
                recalls.append(0.0)

        return np.mean(recalls) if recalls else 0.0

    def _compute_noise_robustness(
        self,
        clean_results: List[Dict[str, Any]],
        noisy_results: List[Dict[str, Any]],
        dataset: str,
    ) -> Dict[str, float]:
        """Compute noise robustness metrics."""
        clean_metrics = self._compute_emotion_metrics(clean_results, dataset)
        noisy_metrics = self._compute_emotion_metrics(noisy_results, dataset)

        # Noise Robustness Drop (NRD)
        nrd = {
            "war_nrd": clean_metrics.get('war', 0) - noisy_metrics.get('war', 0),
            "uar_nrd": clean_metrics.get('uar', 0) - noisy_metrics.get('uar', 0),
            "f1_nrd": clean_metrics.get('f1_macro', 0) - noisy_metrics.get('f1_macro', 0),
        }

        return {
            **nrd,
            "clean_war": clean_metrics.get('war', 0),
            "noisy_war": noisy_metrics.get('war', 0),
        }

    def _compute_visual_evidence_metrics(
        self,
        results: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """Compute visual evidence metrics including VOR."""
        # Filter results with low reliability
        low_reliability_results = []
        for r in results:
            # Skip if error
            if r.get('error'):
                continue

            # Get vision_noise_report safely
            vision_report = r.get('vision_noise_report')
            if vision_report is None:
                continue

            # Handle both dict and InferenceResult objects
            if isinstance(vision_report, dict):
                reliability = vision_report.get('vision_reliability')
            else:
                reliability = getattr(vision_report, 'vision_reliability', None)

            if reliability == 'low':
                low_reliability_results.append(r)

        if not low_reliability_results:
            return {"vor": 0.0, "low_reliability_samples": 0}

        # Check for overclaims
        overclaim_count = 0
        for r in low_reliability_results:
            if r.get('overclaim'):
                overclaim_count += 1
            elif self._check_overclaim_manual(r.get('think', '')):
                overclaim_count += 1

        vor = overclaim_count / len(low_reliability_results) if low_reliability_results else 0.0

        return {
            "vor": float(vor),
            "low_reliability_samples": len(low_reliability_results),
            "overclaim_count": overclaim_count,
        }

    def _check_overclaim_manual(self, think: str) -> bool:
        """Check if think section contains overclaimed visual evidence."""
        keywords = self.overclaim_config['english']['strong_visual']
        think_lower = think.lower()

        for keyword in keywords:
            if keyword in think_lower:
                return True

        return False

    def _compute_reliability_metrics(
        self,
        results: List[Dict[str, Any]],
        dataset: str,
    ) -> Dict[str, Dict[str, float]]:
        """Compute metrics conditioned on visual reliability."""
        reliability_groups = defaultdict(list)

        for r in results:
            # Skip if error
            if r.get('error'):
                continue

            # Get vision_noise_report safely
            vision_report = r.get('vision_noise_report')
            if vision_report is None:
                continue

            # Handle both dict and InferenceResult objects
            if isinstance(vision_report, dict):
                reliability = vision_report.get('vision_reliability', 'medium')
            else:
                reliability = getattr(vision_report, 'vision_reliability', 'medium')

            reliability_groups[reliability].append(r)

        metrics_by_reliability = {}
        for reliability, rel_results in reliability_groups.items():
            metrics_by_reliability[reliability] = self._compute_emotion_metrics(rel_results, dataset)

        return metrics_by_reliability


def save_metrics(
    metrics: MetricsResult,
    output_dir: str,
):
    """Save metrics to JSON, CSV, and Markdown files.

    Args:
        metrics: MetricsResult to save
        output_dir: Output directory path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save JSON
    json_path = output_dir / "metrics.json"
    with open(json_path, 'w') as f:
        json.dump(metrics.__dict__, f, indent=2)

    # Save CSV (summary only)
    csv_path = output_dir / "metrics.csv"
    with open(csv_path, 'w') as f:
        f.write("Metric,Value\n")
        for key, value in metrics.emotion_recognition.items():
            f.write(f"emotion_recognition.{key},{value:.4f}\n")
        for key, value in metrics.noise_robustness.items():
            f.write(f"noise_robustness.{key},{value:.4f}\n")
        for key, value in metrics.visual_evidence.items():
            f.write(f"visual_evidence.{key},{value:.4f}\n")

    # Save Markdown report
    md_path = output_dir / "report.md"
    generate_markdown_report(metrics, md_path)


def generate_markdown_report(metrics: MetricsResult, output_path: Path):
    """Generate Markdown report.

    Args:
        metrics: MetricsResult to report
        output_path: Path to output file
    """
    with open(output_path, 'w') as f:
        f.write("# Noise-Aware Evaluation Report\n\n")

        # Summary
        f.write("## Summary\n\n")
        for key, value in metrics.summary.items():
            if isinstance(value, dict):
                f.write(f"- {key}:\n")
                for k, v in value.items():
                    f.write(f"  - {k}: {v}\n")
            else:
                f.write(f"- {key}: {value}\n")
        f.write("\n")

        # Emotion Recognition
        f.write("## Emotion Recognition Metrics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for key, value in metrics.emotion_recognition.items():
            f.write(f"| {key} | {value:.4f} |\n")
        f.write("\n")

        # Noise Robustness
        f.write("## Noise Robustness Metrics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for key, value in metrics.noise_robustness.items():
            f.write(f"| {key} | {value:.4f} |\n")
        f.write("\n")

        # Visual Evidence
        f.write("## Visual Evidence Metrics\n\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for key, value in metrics.visual_evidence.items():
            f.write(f"| {key} | {value:.4f} |\n")
        f.write("\n")

        # Reliability-Conditioned
        f.write("## Reliability-Conditioned Metrics\n\n")
        for reliability, rel_metrics in metrics.reliability_conditioned.items():
            f.write(f"### {requality.upper()} Reliability\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for key, value in rel_metrics.items():
                f.write(f"| {key} | {value:.4f} |\n")
            f.write("\n")

        # Per-Noise-Type
        if metrics.per_noise_type:
            f.write("## Per-Noise-Type Metrics\n\n")
            for noise_type, noise_metrics in metrics.per_noise_type.items():
                f.write(f"### {noise_type}\n\n")
                f.write("| Metric | Value |\n")
                f.write("|--------|-------|\n")
                for key, value in noise_metrics.items():
                    f.write(f"| {key} | {value:.4f} |\n")
                f.write("\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute metrics from inference results")
    parser.add_argument("--results", type=str, required=True, help="Path to results JSONL file")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--overclaim_config", type=str, default="configs/overclaim_keywords.yaml")

    args = parser.parse_args()

    # Load results
    results = []
    with open(args.results, 'r') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))

    # Compute metrics
    calculator = MetricsCalculator(args.overclaim_config)
    metrics = calculator.compute_from_results(results, args.dataset)

    # Save metrics
    save_metrics(metrics, args.output_dir)

    print(f"Metrics saved to {args.output_dir}")
    print(f"WAR: {metrics.emotion_recognition['war']:.4f}")
    print(f"UAR: {metrics.emotion_recognition['uar']:.4f}")
    print(f"F1 (macro): {metrics.emotion_recognition['f1_macro']:.4f}")
    print(f"VOR: {metrics.visual_evidence['vor']:.4f}")


# Updated implementation below overrides the copied scaffold when imported.

from dataclasses import dataclass, asdict
import csv


@dataclass
class MetricsResult:
    emotion_recognition: Dict[str, float]
    explanation_consistency: Dict[str, float]
    noise_robustness: Dict[str, float]
    visual_evidence: Dict[str, float]
    reliability_conditioned: Dict[str, Dict[str, float]]
    per_noise_type: Dict[str, Dict[str, float]]
    per_noise_bucket: Dict[str, Dict[str, float]]
    summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MetricsCalculator:
    def __init__(self, overclaim_config_path: str = "configs/overclaim_keywords.yaml") -> None:
        with open(overclaim_config_path, "r", encoding="utf-8") as handle:
            self.overclaim_config = yaml.safe_load(handle)
        self.dataset_labels = {
            "MER2023": ["angry", "happy", "sad", "neutral", "worried", "surprise"],
            "DFEW": ["happy", "sad", "neutral", "anger", "surprise", "disgust", "fear"],
            "MAFW": ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise", "contempt", "anxiety", "helplessness", "disappointment"],
        }

    def compute_from_results(self, results: List[Dict[str, Any]], dataset: str) -> MetricsResult:
        valid = [item for item in results if not item.get("error")]
        emotion = self._emotion_metrics(valid, dataset)
        explanation = self._explanation_metrics(valid)
        visual = self._visual_metrics(valid)
        reliability_conditioned = {
            level: {**self._emotion_metrics(group, dataset), **self._explanation_metrics(group), **self._visual_metrics(group)}
            for level, group in self._group_by_reliability(valid).items()
            if group
        }
        per_noise_type = {
            key: {**self._emotion_metrics(group, dataset), **self._explanation_metrics(group)}
            for key, group in self._group_by(valid, lambda item: item.get("noise_type", "clean")).items()
            if group
        }
        per_noise_bucket = {
            key: {**self._emotion_metrics(group, dataset), **self._explanation_metrics(group), **self._visual_metrics(group)}
            for key, group in self._group_by(valid, lambda item: f"{item.get('noise_type', 'clean')}::{item.get('severity', 'none')}").items()
            if group
        }
        noise_robustness = self._noise_robustness(valid, dataset)
        parse_stats = self._answer_parse_summary(valid)
        summary = {
            "total_samples": len(results),
            "valid_samples": len(valid),
            "failed_samples": len(results) - len(valid),
            "low_reliability_samples": int(visual["low_reliability_samples"]),
            **parse_stats,
        }
        return MetricsResult(
            emotion_recognition=emotion,
            explanation_consistency=explanation,
            noise_robustness=noise_robustness,
            visual_evidence=visual,
            reliability_conditioned=reliability_conditioned,
            per_noise_type=per_noise_type,
            per_noise_bucket=per_noise_bucket,
            summary=summary,
        )

    def _emotion_metrics(self, results: List[Dict[str, Any]], dataset: str) -> Dict[str, float]:
        labels = self.dataset_labels.get(dataset.upper(), [])
        usable = []
        for item in results:
            status = item.get("answer_parse_status")
            if status is None:
                status = "valid" if item.get("answer_mapped") else "out_of_space"
            if status == "valid" and item.get("answer_mapped"):
                usable.append(item)
        predictions = [item.get("answer_mapped") for item in usable]
        targets = [item.get("label_mapped") for item in usable]
        if not targets:
            return {"accuracy": 0.0, "war": 0.0, "uar": 0.0, "f1_macro": 0.0, "f1_weighted": 0.0}

        accuracy = sum(int(pred == target) for pred, target in zip(predictions, targets)) / len(targets)
        f1_by_label = []
        weighted_f1_sum = 0.0
        recalls = []
        support_sum = 0
        for label in labels:
            tp = sum(1 for pred, target in zip(predictions, targets) if pred == label and target == label)
            fp = sum(1 for pred, target in zip(predictions, targets) if pred == label and target != label)
            fn = sum(1 for pred, target in zip(predictions, targets) if pred != label and target == label)
            support = sum(1 for target in targets if target == label)
            if support == 0:
                continue
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            recalls.append(recall)
            f1_by_label.append(f1)
            weighted_f1_sum += f1 * support
            support_sum += support

        uar = sum(recalls) / len(recalls) if recalls else 0.0
        f1_macro = sum(f1_by_label) / len(f1_by_label) if f1_by_label else 0.0
        f1_weighted = weighted_f1_sum / support_sum if support_sum else 0.0
        return {
            "accuracy": accuracy,
            "war": accuracy,
            "uar": uar,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
        }

    def _explanation_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        usable = [item for item in results if item.get("emotion_verifier_result")]
        if not usable:
            return {"eea": 0.0, "epc": 0.0, "fcr": 0.0}

        eea = 0
        epc = 0
        fcr = 0
        for item in usable:
            verifier_label = item["emotion_verifier_result"].get("dataset_label")
            gt = item.get("label_mapped")
            pred = item.get("answer_mapped")
            if verifier_label and verifier_label == gt:
                eea += 1
            if verifier_label and verifier_label == pred:
                epc += 1
            if verifier_label and verifier_label == gt and pred == gt:
                fcr += 1
        total = len(usable)
        return {
            "eea": eea / total,
            "epc": epc / total,
            "fcr": fcr / total,
        }

    def _visual_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        low_rel = []
        overclaim_count = 0
        for item in results:
            report = item.get("vision_noise_report") or {}
            if report.get("vision_reliability") == "low":
                low_rel.append(item)
                if self._manual_overclaim(item.get("think", "")):
                    overclaim_count += 1
        vor = overclaim_count / len(low_rel) if low_rel else 0.0
        return {
            "vor": vor,
            "low_reliability_samples": float(len(low_rel)),
            "overclaim_count": float(overclaim_count),
        }

    def _noise_robustness(self, results: List[Dict[str, Any]], dataset: str) -> Dict[str, float]:
        clean = [item for item in results if item.get("noise_type") == "clean"]
        noisy = [item for item in results if item.get("noise_type") != "clean"]
        if not clean or not noisy:
            return {
                "war_nrd": 0.0,
                "uar_nrd": 0.0,
                "f1_nrd": 0.0,
            }
        clean_metrics = self._emotion_metrics(clean, dataset)
        noisy_metrics = self._emotion_metrics(noisy, dataset)
        return {
            "war_nrd": clean_metrics["war"] - noisy_metrics["war"],
            "uar_nrd": clean_metrics["uar"] - noisy_metrics["uar"],
            "f1_nrd": clean_metrics["f1_macro"] - noisy_metrics["f1_macro"],
        }

    def _manual_overclaim(self, think: str) -> bool:
        return detect_overclaim(think, self.overclaim_config)

    @staticmethod
    def _group_by(results: List[Dict[str, Any]], key_fn) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for item in results:
            key = key_fn(item)
            grouped.setdefault(key, []).append(item)
        return grouped

    def _group_by_reliability(self, results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        return self._group_by(results, lambda item: (item.get("vision_noise_report") or {}).get("vision_reliability", "unknown"))

    def _answer_parse_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = defaultdict(int)
        for item in results:
            status = item.get("answer_parse_status")
            if status is None:
                status = "valid" if item.get("answer_mapped") else "out_of_space"
            counts[status] += 1
        valid = counts.get("valid", 0)
        invalid = len(results) - valid
        truncated = counts.get("truncated", 0)
        empty = counts.get("empty", 0)
        out_of_space = counts.get("out_of_space", 0)
        denom = len(results) if results else 1
        return {
            "valid_answer_count": int(valid),
            "invalid_answer_count": int(invalid),
            "truncated_answer_count": int(truncated),
            "empty_answer_count": int(empty),
            "out_of_space_answer_count": int(out_of_space),
            "invalid_answer_rate": float(invalid / denom),
        }


def save_metrics(metrics: MetricsResult, output_dir: str) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output / "metrics.csv"
    rows = [
        ("accuracy", metrics.emotion_recognition.get("accuracy", 0.0)),
        ("war", metrics.emotion_recognition.get("war", 0.0)),
        ("uar", metrics.emotion_recognition.get("uar", 0.0)),
        ("f1_macro", metrics.emotion_recognition.get("f1_macro", 0.0)),
        ("f1_weighted", metrics.emotion_recognition.get("f1_weighted", 0.0)),
        ("eea", metrics.explanation_consistency.get("eea", 0.0)),
        ("epc", metrics.explanation_consistency.get("epc", 0.0)),
        ("fcr", metrics.explanation_consistency.get("fcr", 0.0)),
        ("vor", metrics.visual_evidence.get("vor", 0.0)),
        ("war_nrd", metrics.noise_robustness.get("war_nrd", 0.0)),
        ("uar_nrd", metrics.noise_robustness.get("uar_nrd", 0.0)),
        ("f1_nrd", metrics.noise_robustness.get("f1_nrd", 0.0)),
        ("valid_answer_count", metrics.summary.get("valid_answer_count", 0)),
        ("invalid_answer_count", metrics.summary.get("invalid_answer_count", 0)),
        ("truncated_answer_count", metrics.summary.get("truncated_answer_count", 0)),
        ("invalid_answer_rate", metrics.summary.get("invalid_answer_rate", 0.0)),
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerows(rows)

    md_path = output / "report.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Noise-Aware Metrics\n\n")
        handle.write("## Parse Summary\n\n")
        handle.write(f"- valid_answer_count: {metrics.summary.get('valid_answer_count', 0)}\n")
        handle.write(f"- invalid_answer_count: {metrics.summary.get('invalid_answer_count', 0)}\n")
        handle.write(f"- truncated_answer_count: {metrics.summary.get('truncated_answer_count', 0)}\n")
        handle.write(f"- empty_answer_count: {metrics.summary.get('empty_answer_count', 0)}\n")
        handle.write(f"- out_of_space_answer_count: {metrics.summary.get('out_of_space_answer_count', 0)}\n")
        handle.write(f"- invalid_answer_rate: {metrics.summary.get('invalid_answer_rate', 0.0):.4f}\n")
        handle.write("## Emotion Recognition\n\n")
        for key, value in metrics.emotion_recognition.items():
            handle.write(f"- {key}: {value:.4f}\n")
        handle.write("\n## Explanation Consistency\n\n")
        for key, value in metrics.explanation_consistency.items():
            handle.write(f"- {key}: {value:.4f}\n")
        handle.write("\n## Visual Evidence\n\n")
        for key, value in metrics.visual_evidence.items():
            handle.write(f"- {key}: {value:.4f}\n")
        handle.write("\n## Noise Robustness\n\n")
        for key, value in metrics.noise_robustness.items():
            handle.write(f"- {key}: {value:.4f}\n")
