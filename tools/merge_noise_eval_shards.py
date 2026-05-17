"""Merge sharded noise-aware evaluation outputs and recompute summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.compute_metrics_noise_aware import MetricsCalculator, save_metrics
from eval.run_noise_experiments import GROUP_SPECS, ExperimentRecord, _write_summary


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def reverse_group_map() -> Dict[str, str]:
    return {spec["dir_name"]: group for group, spec in GROUP_SPECS.items()}


def infer_record(group_key: str, dataset: str, output_dir: Path, results: List[Dict[str, Any]], metrics: Dict[str, Any]) -> ExperimentRecord:
    spec = GROUP_SPECS[group_key]
    sample = results[0] if results else {}
    return ExperimentRecord(
        dataset=dataset.upper(),
        group=group_key,
        group_name=spec["name"],
        track=spec["track"],
        noise_type=sample.get("noise_type", spec["noise_type"]),
        severity=sample.get("severity", spec["severity"]),
        prompt_mode=spec["prompt_mode"],
        tool_mode=spec["tool_mode"],
        output_dir=str(output_dir),
        num_samples=len(results),
        failed_samples=sum(1 for row in results if row.get("error")),
        metrics=metrics,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge sharded N/G evaluation outputs.")
    parser.add_argument("--dataset", required=True, choices=["MER2023", "DFEW", "MAFW"])
    parser.add_argument("--shard_roots", required=True, help="Comma-separated shard output roots")
    parser.add_argument("--output_dir", required=True, help="Merged output root")
    args = parser.parse_args()

    dataset = args.dataset.upper()
    dataset_dirname = dataset.lower()
    shard_roots = [Path(item.strip()) for item in args.shard_roots.split(",") if item.strip()]
    merged_root = Path(args.output_dir)
    merged_dataset_root = merged_root / dataset_dirname
    merged_dataset_root.mkdir(parents=True, exist_ok=True)

    group_dirs = reverse_group_map()
    relative_targets = set()
    for shard_root in shard_roots:
        base = shard_root / dataset_dirname
        if not base.exists():
            continue
        for results_path in base.rglob("results.jsonl"):
            relative_targets.add(str(results_path.parent.relative_to(base)))

    calculator = MetricsCalculator()
    records: List[ExperimentRecord] = []

    for relative in sorted(relative_targets):
        relative_path = Path(relative)
        first_part = relative_path.parts[0]
        group_key = group_dirs.get(first_part)
        if group_key is None:
            continue

        merged_results: List[Dict[str, Any]] = []
        merged_failed: List[Dict[str, Any]] = []
        merged_overclaim: List[Dict[str, Any]] = []
        config_payload = {
            "dataset": dataset,
            "shard_roots": [str(item) for item in shard_roots],
            "relative_path": relative,
        }

        for shard_root in shard_roots:
            shard_group_dir = shard_root / dataset_dirname / relative_path
            merged_results.extend(load_jsonl(shard_group_dir / "results.jsonl"))
            merged_failed.extend(load_jsonl(shard_group_dir / "failed_cases.jsonl"))
            merged_overclaim.extend(load_jsonl(shard_group_dir / "overclaim_cases.jsonl"))

        output_dir = merged_dataset_root / relative_path
        write_jsonl(output_dir / "results.jsonl", merged_results)
        if merged_failed:
            write_jsonl(output_dir / "failed_cases.jsonl", merged_failed)
        if merged_overclaim:
            write_jsonl(output_dir / "overclaim_cases.jsonl", merged_overclaim)

        metrics_obj = calculator.compute_from_results(merged_results, dataset)
        save_metrics(metrics_obj, str(output_dir))
        metrics = metrics_obj.to_dict()
        (output_dir / "merged_experiment_config.json").write_text(
            json.dumps(config_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        records.append(infer_record(group_key, dataset, output_dir, merged_results, metrics))

    _write_summary(records, str(merged_root))


if __name__ == "__main__":
    main()
