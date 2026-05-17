"""Build reusable visual-noise sidecar annotations for native dataset samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tqdm import tqdm

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import get_adapter
from tools.visual_noise_probe import VisualNoiseProbe
from utils.noise_sidecar import NoiseSidecarStore, build_sidecar_record


def default_output_path(dataset: str, split: str) -> Path:
    return Path("outputs") / "noise_sidecars" / dataset.lower() / split / "predicted_probe.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reusable predicted noise sidecar annotations.")
    parser.add_argument("--dataset", required=True, choices=["MER2023", "DFEW", "MAFW"])
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--fold", default="5")
    parser.add_argument("--output", default=None)
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--force_rescan", action="store_true")
    parser.add_argument("--force_refresh", action="store_true")
    parser.add_argument("--config", default="configs/noise_probe.yaml")
    args = parser.parse_args()

    split = args.split or ("noise" if args.dataset == "MER2023" else "test")
    adapter = get_adapter(args.dataset, data_root=args.data_root, split=split, fold=args.fold)
    samples = adapter.get_samples(force_rescan=args.force_rescan)
    if args.num_samples:
        samples = samples[:args.num_samples]

    output_path = Path(args.output) if args.output else default_output_path(args.dataset, split)
    store = NoiseSidecarStore(str(output_path), force_refresh=args.force_refresh)
    probe = VisualNoiseProbe(args.config)

    written = 0
    for sample in tqdm(samples, desc=f"sidecar:{args.dataset}:{split}"):
        report = probe.analyze_video(sample.video_path)
        record = build_sidecar_record(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            split=sample.split,
            video_path=sample.video_path,
            noise_type="native",
            severity="observed",
            report=report,
            annotation_source="predicted_probe",
            noise_origin="native",
            label=sample.label,
            verified=False,
        )
        store.upsert(record)
        written += 1

    store.flush()
    print(
        json.dumps(
            {
                "dataset": args.dataset,
                "split": split,
                "samples": len(samples),
                "records_written": written,
                "output": str(output_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
