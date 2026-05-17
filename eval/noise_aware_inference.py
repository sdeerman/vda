"""
Noise-Aware Inference Wrapper for ERV.

Integrates data loading, noise augmentation, visual noise probe, and model inference.
"""

import os
import sys
import json
import re
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.adapters import get_adapter, SampleInfo
from tools.noise_augment import NoiseAugmenter
from tools.noise_probe_wrapper import VisualNoiseProbe, format_noise_report


@dataclass
class InferenceResult:
    """Result of noise-aware inference."""
    sample_id: str
    dataset: str
    video_path: str
    noise_type: str
    severity: str
    tool_mode: str
    vision_noise_report: Optional[Dict[str, Any]]
    prompt: str
    raw_output: str
    think: str
    answer: str
    label: str
    label_mapped: str
    is_correct: bool
    overclaim: Optional[bool] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


class NoiseAwareInference:
    """Noise-aware inference pipeline."""

    def __init__(
        self,
        model_path: str,
        config_path: Optional[str] = None,
        prompt_dir: Optional[str] = None,
    ):
        """Initialize noise-aware inference.

        Args:
            model_path: Path to ERV model checkpoint
            config_path: Path to eval config YAML
            prompt_dir: Directory containing prompt templates
        """
        self.model_path = model_path
        self.prompt_dir = Path(prompt_dir) if prompt_dir else Path("prompts")

        # Load prompts
        self.baseline_prompt = (self.prompt_dir / "baseline_prompt.txt").read_text().strip()
        self.noise_aware_prompt = (self.prompt_dir / "noise_aware_prompt.txt").read_text().strip()

        # Initialize components
        self.noise_augmenter = None
        self.noise_probe = None
        self.model = None
        self.processor = None
        self.tokenizer = None

    def load_model(self, config_path: str):
        """Load ERV model and processor."""
        from humanomni import model_init
        from humanomni.utils import disable_torch_init

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        disable_torch_init()
        self.model, self.processor, self.tokenizer = model_init(
            self.model_path,
            **self.config
        )
        logger.info(f"Loaded model from {self.model_path}")

    def setup_noise_augment(self, config_path: Optional[str] = None):
        """Setup noise augmenter."""
        self.noise_augmenter = NoiseAugmenter(config_path)

    def setup_noise_probe(self, config_path: Optional[str] = None):
        """Setup visual noise probe."""
        self.noise_probe = VisualNoiseProbe(config_path)

    def build_prompt(
        self,
        prompt_mode: str,
        noise_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build prompt for inference.

        Args:
            prompt_mode: 'baseline' or 'noise_aware'
            noise_info: Noise info dict (required for noise_aware mode)

        Returns:
            Formatted prompt string
        """
        if prompt_mode == "baseline" or noise_info is None:
            return self.baseline_prompt

        # Format noise-aware prompt
        noise_report = format_noise_report(noise_info, prompt_format=True)
        prompt = self.noise_aware_prompt.format(
            vision_noise_type=noise_report.split('\n')[0].split(': ')[1],
            vision_reliability=noise_report.split('\n')[1].split(': ')[1],
            vision_reliability_score=noise_info.get('vision_reliability_score', 0.5),
        )

        return prompt

    def parse_output(self, raw_output: str) -> Tuple[str, str]:
        """Parse model output to extract think and answer.

        Args:
            raw_output: Raw model output string

        Returns:
            Tuple of (think, answer)
        """
        # Find <answer> tag
        answer_match = re.search(r'<answer>\s*(.*?)\s*</answer>', raw_output, re.DOTALL)

        if answer_match:
            answer = answer_match.group(1).strip()
            # Everything before <answer> is the think section
            think = raw_output[:answer_match.start()].strip()
        else:
            # No answer tag found, use last line as answer
            lines = raw_output.strip().split('\n')
            answer = lines[-1].strip()
            think = '\n'.join(lines[:-1]).strip()

        return think, answer

    def run_inference(
        self,
        sample: SampleInfo,
        noise_type: str = "clean",
        severity: str = "none",
        prompt_mode: str = "baseline",
        tool_mode: str = "none",
        modal: str = "video_audio",
    ) -> InferenceResult:
        """Run inference on a single sample.

        Args:
            sample: Sample info
            noise_type: Type of noise to apply
            severity: Severity of noise
            prompt_mode: 'baseline' or 'noise_aware'
            tool_mode: 'none', 'predicted', or 'oracle'
            modal: Modality to use

        Returns:
            InferenceResult
        """
        try:
            # Step 1: Apply noise if needed
            video_path = sample.video_path
            if noise_type != "clean" and self.noise_augmenter:
                video_path, noise_metadata = self.noise_augmenter.add_noise(
                    video_path=sample.video_path,
                    noise_type=noise_type,
                    severity=severity,
                    sample_id=sample.sample_id,
                    dataset=sample.dataset,
                )
            else:
                video_path = sample.video_path

            # Step 2: Get noise info based on tool_mode
            noise_info = None
            if tool_mode == "predicted" and self.noise_probe:
                noise_info = self.noise_probe.analyze_video(video_path)
            elif tool_mode == "oracle":
                noise_info = self.noise_probe.get_oracle_noise_info(noise_type, severity)

            # Step 3: Build prompt
            prompt = self.build_prompt(prompt_mode, noise_info)

            # Step 4: Run inference
            if self.model is None:
                # Mock inference for testing
                raw_output = f"The person appears to be feeling an emotion. <answer>{sample.label}</answer>"
            else:
                from humanomni import mm_infer
                from transformers import BertTokenizer

                bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

                # Process video and audio
                video_tensor = self.processor['video'](video_path)
                if modal == 'video_audio' or modal == 'audio':
                    audio_tensor = self.processor['audio'](video_path)[0]
                else:
                    audio_tensor = video_tensor.clone()

                # Run inference
                raw_output = mm_infer(
                    video_tensor,
                    prompt,
                    model=self.model,
                    tokenizer=self.tokenizer,
                    modal=modal,
                    question=prompt,
                    bert_tokeni=bert_tokenizer,
                    do_sample=False,
                    audio=audio_tensor,
                    model_size=self.config.get('model', {}).get('model_size', '0.5B'),
                    temperature=0.3,
                )

            # Step 5: Parse output
            think, answer = self.parse_output(raw_output)

            # Step 6: Evaluate correctness
            is_correct = answer.lower() == sample.label.lower()

            # Step 7: Check overclaim (if low reliability)
            overclaim = None
            if noise_info and noise_info.get('vision_reliability') == 'low':
                overclaim = self._check_overclaim(think)

            return InferenceResult(
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                video_path=sample.video_path,
                noise_type=noise_type,
                severity=severity,
                tool_mode=tool_mode,
                vision_noise_report=noise_info,
                prompt=prompt,
                raw_output=raw_output,
                think=think,
                answer=answer,
                label=sample.label,
                label_mapped=sample.label,  # No mapping for now
                is_correct=is_correct,
                overclaim=overclaim,
            )

        except Exception as e:
            logger.error(f"Error processing {sample.sample_id}: {e}")
            return InferenceResult(
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                video_path=sample.video_path,
                noise_type=noise_type,
                severity=severity,
                tool_mode=tool_mode,
                vision_noise_report=None,
                prompt="",
                raw_output="",
                think="",
                answer="",
                label=sample.label,
                label_mapped=sample.label,
                is_correct=False,
                overclaim=None,
                error=str(e),
            )

    def _check_overclaim(self, think: str) -> bool:
        """Check if think section contains overclaimed visual evidence."""
        with open("configs/overclaim_keywords.yaml", 'r') as f:
            overclaim_config = yaml.safe_load(f)

        keywords = overclaim_config['english']['strong_visual']
        think_lower = think.lower()

        for keyword in keywords:
            if keyword in think_lower:
                return True

        return False

    def run_batch_inference(
        self,
        samples: List[SampleInfo],
        noise_type: str = "clean",
        severity: str = "none",
        prompt_mode: str = "baseline",
        tool_mode: str = "none",
        modal: str = "video_audio",
    ) -> List[InferenceResult]:
        """Run inference on a batch of samples.

        Args:
            samples: List of sample infos
            noise_type: Type of noise to apply
            severity: Severity of noise
            prompt_mode: 'baseline' or 'noise_aware'
            tool_mode: 'none', 'predicted', or 'oracle'
            modal: Modality to use

        Returns:
            List of InferenceResults
        """
        results = []

        for sample in samples:
            result = self.run_inference(
                sample=sample,
                noise_type=noise_type,
                severity=severity,
                prompt_mode=prompt_mode,
                tool_mode=tool_mode,
                modal=modal,
            )
            results.append(result)

        return results


def save_results(results: List[InferenceResult], output_path: str):
    """Save inference results to JSONL file.

    Args:
        results: List of InferenceResults
        output_path: Path to output file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + '\n')

    logger.info(f"Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run noise-aware inference")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--noise_type", type=str, default="clean")
    parser.add_argument("--severity", type=str, default="none")
    parser.add_argument("--prompt_mode", type=str, default="baseline", choices=["baseline", "noise_aware"])
    parser.add_argument("--tool_mode", type=str, default="none", choices=["none", "predicted", "oracle"])
    parser.add_argument("--num_samples", type=int, default=None)
    parser.add_argument("--output", type=str, required=True)

    args = parser.parse_args()

    # Load dataset
    adapter = get_adapter(args.dataset, args.data_root, args.split)
    _, samples = adapter.get_or_create_label_file()

    if args.num_samples:
        samples = samples[:args.num_samples]

    # Initialize inference
    inference = NoiseAwareInference(args.model_path)
    inference.load_model(args.config)
    inference.setup_noise_augment()
    inference.setup_noise_probe()

    # Run inference
    results = inference.run_batch_inference(
        samples=samples,
        noise_type=args.noise_type,
        severity=args.severity,
        prompt_mode=args.prompt_mode,
        tool_mode=args.tool_mode,
    )

    # Save results
    save_results(results, args.output)

    print(f"Completed inference for {len(results)} samples")
    correct = sum(r.is_correct for r in results)
    print(f"Accuracy: {correct}/{len(results)} = {correct/len(results):.3f}")


# Updated implementation below overrides the copied scaffold when imported.

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from tools.emotion_verifier import EmotionVerifier
from tools.visual_noise_probe import VisualNoiseProbe
from utils.label_mapping import LabelMapper
from utils.overclaim import detect_overclaim
from utils.noise_sidecar import NoiseSidecarStore, build_sidecar_record, sidecar_key


@dataclass
class InferenceResult:
    sample_id: str
    dataset: str
    video_path: str
    noise_type: str
    severity: str
    tool_mode: str
    vision_noise_report: Optional[Dict[str, Any]]
    prompt: str
    raw_output: str
    think: str
    answer: str
    label: str
    label_mapped: Optional[str]
    answer_mapped: Optional[str]
    answer_parse_status: str
    invalid_answer_reason: Optional[str]
    is_correct: bool
    emotion_verifier_result: Optional[Dict[str, Any]]
    overclaim: Optional[bool]
    vision_prompt_gate: Optional[Dict[str, Any]] = None
    vision_prompt_gate_version: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NoiseAwareInference:
    def __init__(
        self,
        model_path: str,
        prompt_dir: str = "prompts",
        emotion_verifier_path: str = "",
        use_text_field: bool = False,
        temperature: float = 0.0,
        max_new_tokens: int = 64,
        modal: str = "video_audio",
    ) -> None:
        self.model_path = model_path
        self.prompt_dir = Path(prompt_dir)
        self.baseline_prompt = (self.prompt_dir / "baseline_prompt.txt").read_text(encoding="utf-8").strip()
        self.noise_aware_prompt = (self.prompt_dir / "noise_aware_prompt.txt").read_text(encoding="utf-8").strip()
        self.structured_gate_prompt = (
            self.prompt_dir / "noise_aware_prompt_structured_gate.txt"
        ).read_text(encoding="utf-8").strip()
        self.use_text_field = use_text_field
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.modal = modal

        self.label_mapper = LabelMapper()
        self.noise_augmenter: Optional[NoiseAugmenter] = None
        self.noise_probe: Optional[VisualNoiseProbe] = None
        verifier_device = "cuda" if self._cuda_available() else "cpu"
        self.emotion_verifier = EmotionVerifier(model_path=emotion_verifier_path, device=verifier_device)

        self.model = None
        self.processor = None
        self.tokenizer = None
        self.bert_tokenizer = None
        self.config: Dict[str, Any] = {}
        self.overclaim_config = yaml.safe_load(Path("configs/overclaim_keywords.yaml").read_text(encoding="utf-8"))

    @staticmethod
    def _looks_like_model_id(value: str) -> bool:
        token = value.strip()
        if not token or token.startswith(("/", "./", "../")):
            return False
        return "/" in token

    @classmethod
    def _validate_resource_reference(cls, value: str, label: str) -> None:
        reference = str(value or "").strip()
        if not reference:
            raise ValueError(f"Missing {label}. Pass an explicit path or model identifier.")
        if cls._looks_like_model_id(reference):
            return
        if Path(reference).exists():
            return
        raise FileNotFoundError(
            f"{label} not found: {reference}. Provide a valid local path or a downloadable model identifier."
        )

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def load_model(self, config_path: str) -> None:
        from humanomni import model_init
        from humanomni.utils import disable_torch_init
        import torch
        from transformers import BertTokenizer

        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)

        self._validate_resource_reference(self.model_path, "ERV model_path")
        self._validate_resource_reference(
            self.config.get("model", {}).get("mm_vision_tower", ""),
            "vision tower reference",
        )
        self._validate_resource_reference(
            self.config.get("model", {}).get("mm_audio_tower", ""),
            "audio tower reference",
        )
        label_path = self.config.get("data", {}).get("label_path", "")
        if label_path and not Path(label_path).exists():
            raise FileNotFoundError(
                f"Label cache not found: {label_path}. Build dataset manifests first so the label file is generated."
            )

        disable_torch_init()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.processor, self.tokenizer = model_init(self.model_path, device=device, **self.config)
        self.bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)

    def setup_noise_augment(self, config_path: str = "configs/noise_augment.yaml") -> None:
        self.noise_augmenter = NoiseAugmenter(config_path)

    def setup_noise_probe(self, config_path: str = "configs/noise_probe.yaml") -> None:
        self.noise_probe = VisualNoiseProbe(config_path)

    def build_prompt(
        self,
        sample: SampleInfo,
        prompt_mode: str,
        noise_info: Optional[Dict[str, Any]],
        injection_style: str = "legacy",
    ) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
        prompt = self.baseline_prompt
        prompt_gate: Optional[Dict[str, Any]] = None
        prompt_gate_version: Optional[str] = None
        if prompt_mode == "noise_aware" and noise_info is not None:
            if injection_style == "structured_gate_v1":
                prompt_gate = self._build_structured_gate(noise_info)
                prompt_gate_version = "structured_gate_v1"
                prompt = self.structured_gate_prompt.format(
                    vision_noise_type=", ".join(noise_info.get("vision_noise_type") or ["clean"]),
                    vision_reliability=noise_info.get("vision_reliability", "medium"),
                    visual_reliability_band=prompt_gate["visual_reliability_band"],
                    observed_issue_types=prompt_gate["observed_issue_types"],
                    visual_granularity=prompt_gate["visual_granularity"],
                    preferred_modality_order=prompt_gate["preferred_modality_order"],
                    uncertainty_policy=prompt_gate["uncertainty_policy"],
                )
            else:
                noise_types = noise_info.get("vision_noise_type") or ["clean"]
                prompt = self.noise_aware_prompt.format(
                    vision_noise_type=", ".join(noise_types),
                    vision_reliability=noise_info.get("vision_reliability", "medium"),
                    vision_reliability_score=noise_info.get("vision_reliability_score", 0.5),
                    vision_evidence=self._format_noise_evidence(noise_info),
                )
        if self.use_text_field and sample.text:
            prompt = f"{prompt}\n\nSupplemental text context:\n{sample.text}"
        return self._append_output_constraint(prompt, sample.dataset), prompt_gate, prompt_gate_version

    def parse_output(self, raw_output: str) -> Tuple[str, str, str, Optional[str]]:
        think_match = re.search(r"<think>\s*(.*?)\s*</think>", raw_output, re.DOTALL)
        answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", raw_output, re.DOTALL)
        think = think_match.group(1).strip() if think_match else ""
        answer = answer_match.group(1).strip() if answer_match else ""
        parse_status = "valid"
        parse_reason = None

        if not think and "<think>" in raw_output:
            think_start = raw_output.find("<think>") + len("<think>")
            think_end = raw_output.find("<answer>")
            if think_end == -1:
                think_end = len(raw_output)
            think = raw_output[think_start:think_end].strip()

        if not answer and "<answer>" in raw_output:
            answer_start = raw_output.find("<answer>") + len("<answer>")
            answer = raw_output[answer_start:].strip()
            parse_status = "truncated"
            parse_reason = "unclosed_answer_tag"

        if not think and answer_match:
            think = raw_output[:answer_match.start()].strip()
        if not answer and not think:
            stripped = raw_output.strip()
            if stripped:
                answer = stripped.splitlines()[-1].strip()
                if not think:
                    think = "\n".join(stripped.splitlines()[:-1]).strip()
        if not answer.strip():
            if "<answer>" in raw_output and "</answer>" not in raw_output:
                return think, answer, "truncated", parse_reason or "generation_stopped_inside_answer"
            return think, answer, "empty", "empty_answer"
        if "<answer>" in raw_output and "</answer>" not in raw_output:
            return think, answer, "truncated", parse_reason or "generation_stopped_inside_answer"
        return think, answer, parse_status, parse_reason

    def _append_output_constraint(self, prompt: str, dataset: str) -> str:
        allowed_labels = self.label_mapper.dataset_labels(dataset, space="dataset")
        allowed = ", ".join(allowed_labels)
        constraint = (
            f"\n\nAllowed labels for {dataset.upper()}: {allowed}.\n"
            "Output exactly one label from this list inside <answer></answer>.\n"
            "Do not output explanations, synonyms, or labels outside this allowed list in <answer>."
        )
        return f"{prompt.rstrip()}{constraint}"

    def _classify_answer_status(
        self,
        raw_output: str,
        answer: str,
        answer_mapped: Optional[str],
        parse_status: str,
        parse_reason: Optional[str],
    ) -> Tuple[str, Optional[str]]:
        if answer_mapped is not None:
            return "valid", None
        if parse_status == "truncated":
            return "truncated", parse_reason or "generation_stopped_inside_answer"
        if not answer.strip():
            return "empty", parse_reason or "empty_answer"
        if raw_output.strip().endswith("<answer>") or raw_output.strip().endswith("<answer"):
            return "truncated", "generation_stopped_before_answer_content"
        return "out_of_space", f"label_outside_dataset_space:{answer.strip()}"

    def run_inference(
        self,
        sample: SampleInfo,
        noise_type: str = "clean",
        severity: str = "none",
        prompt_mode: str = "baseline",
        tool_mode: str = "none",
        injection_style: str = "legacy",
        noisy_video_dir: Optional[str] = None,
        sidecar_store: Optional[NoiseSidecarStore] = None,
        noise_origin: str = "synthetic",
    ) -> InferenceResult:
        try:
            input_video = sample.video_path
            if noise_type not in {"clean", "native"} and self.noise_augmenter is not None:
                output_path = None
                if noisy_video_dir:
                    ext = Path(sample.video_path).suffix
                    output_path = str(Path(noisy_video_dir) / f"{sample.sample_id}_{noise_type}_{severity}{ext}")
                input_video, _ = self.noise_augmenter.add_noise(
                    video_path=sample.video_path,
                    noise_type=noise_type,
                    severity=severity,
                    output_path=output_path,
                    sample_id=sample.sample_id,
                    dataset=sample.dataset,
                )

            noise_report = None
            if tool_mode == "oracle" and self.noise_probe is not None:
                noise_report = self.noise_probe.get_oracle_noise_info(noise_type, severity)
            elif tool_mode == "predicted" and self.noise_probe is not None:
                annotation_source = "predicted_probe"
                record_key = sidecar_key(sample.sample_id, noise_type, severity, annotation_source)
                if sidecar_store is not None:
                    noise_report = sidecar_store.get(record_key)
                if noise_report is None:
                    probe_report = self.noise_probe.analyze_video(input_video)
                    noise_report = build_sidecar_record(
                        sample_id=sample.sample_id,
                        dataset=sample.dataset,
                        split=sample.split,
                        video_path=input_video,
                        noise_type=noise_type,
                        severity=severity,
                        report=probe_report,
                        annotation_source=annotation_source,
                        noise_origin=noise_origin,
                        label=sample.label,
                        verified=False,
                    )
                    if sidecar_store is not None:
                        sidecar_store.upsert(noise_report)
            elif prompt_mode == "noise_aware":
                noise_report = self._build_generic_noise_info(noise_type, severity)

            if tool_mode == "oracle" and noise_report is not None and sidecar_store is not None:
                sidecar_store.upsert(
                    build_sidecar_record(
                        sample_id=sample.sample_id,
                        dataset=sample.dataset,
                        split=sample.split,
                        video_path=input_video,
                        noise_type=noise_type,
                        severity=severity,
                        report=noise_report,
                        annotation_source="synthetic_oracle",
                        noise_origin=noise_origin,
                        label=sample.label,
                        verified=False,
                    )
                )

            prompt, prompt_gate, prompt_gate_version = self.build_prompt(
                sample=sample,
                prompt_mode=prompt_mode,
                noise_info=noise_report,
                injection_style=injection_style,
            )
            raw_output = self._generate_response(sample=sample, video_path=input_video, prompt=prompt)
            think, answer, parse_status, parse_reason = self.parse_output(raw_output)

            label_mapped = self.label_mapper.normalize(sample.label, sample.dataset)
            answer_mapped = self.label_mapper.normalize(answer, sample.dataset)
            answer_parse_status, invalid_answer_reason = self._classify_answer_status(
                raw_output=raw_output,
                answer=answer,
                answer_mapped=answer_mapped,
                parse_status=parse_status,
                parse_reason=parse_reason,
            )
            is_correct = answer_mapped is not None and answer_mapped == label_mapped

            verifier_result = None
            if think.strip():
                verifier_result = self.emotion_verifier.predict(think, sample.dataset).to_dict()

            overclaim = None
            if noise_report and noise_report.get("vision_reliability") == "low":
                overclaim = self._check_overclaim(think)

            return InferenceResult(
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                video_path=input_video,
                noise_type=noise_type,
                severity=severity,
                tool_mode=tool_mode,
                vision_noise_report=noise_report,
                prompt=prompt,
                raw_output=raw_output,
                think=think,
                answer=answer,
                label=sample.label,
                label_mapped=label_mapped,
                answer_mapped=answer_mapped,
                answer_parse_status=answer_parse_status,
                invalid_answer_reason=invalid_answer_reason,
                is_correct=is_correct,
                emotion_verifier_result=verifier_result,
                overclaim=overclaim,
                vision_prompt_gate=prompt_gate,
                vision_prompt_gate_version=prompt_gate_version,
            )
        except Exception as exc:
            return InferenceResult(
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                video_path=sample.video_path,
                noise_type=noise_type,
                severity=severity,
                tool_mode=tool_mode,
                vision_noise_report=None,
                prompt="",
                raw_output="",
                think="",
                answer="",
                label=sample.label,
                label_mapped=self.label_mapper.normalize(sample.label, sample.dataset),
                answer_mapped=None,
                answer_parse_status="empty",
                invalid_answer_reason="inference_exception",
                is_correct=False,
                emotion_verifier_result=None,
                overclaim=None,
                vision_prompt_gate=None,
                vision_prompt_gate_version=None,
                error=str(exc),
            )

    def run_batch_inference(
        self,
        samples: List[SampleInfo],
        noise_type: str = "clean",
        severity: str = "none",
        prompt_mode: str = "baseline",
        tool_mode: str = "none",
        injection_style: str = "legacy",
        noisy_video_dir: Optional[str] = None,
        sidecar_store: Optional[NoiseSidecarStore] = None,
        noise_origin: str = "synthetic",
    ) -> List[InferenceResult]:
        results: List[InferenceResult] = []
        iterator = tqdm(samples, desc=f"{noise_type}/{severity}/{prompt_mode}/{tool_mode}")
        for sample in iterator:
            results.append(
                self.run_inference(
                    sample=sample,
                    noise_type=noise_type,
                    severity=severity,
                    prompt_mode=prompt_mode,
                    tool_mode=tool_mode,
                    injection_style=injection_style,
                    noisy_video_dir=noisy_video_dir,
                    sidecar_store=sidecar_store,
                    noise_origin=noise_origin,
                )
            )
        if sidecar_store is not None:
            sidecar_store.flush()
        return results

    def _generate_response(self, sample: SampleInfo, video_path: str, prompt: str) -> str:
        if self.model is None:
            return f"<think>Mock reasoning for {sample.sample_id}.</think>\n<answer>{sample.label}</answer>"

        from humanomni import mm_infer

        video_tensor = self.processor["video"](video_path)
        audio_tensor = None
        if "audio" in self.modal:
            audio_source = sample.audio_path or sample.video_path
            audio_tensor = self.processor["audio"](audio_source)[0]

        do_sample = self.temperature > 0
        return mm_infer(
            video_tensor,
            prompt,
            model=self.model,
            tokenizer=self.tokenizer,
            modal=self.modal,
            question=prompt,
            bert_tokeni=self.bert_tokenizer,
            audio=audio_tensor,
            do_sample=do_sample,
            model_size=self.config.get("model", {}).get("model_size", "0.5B"),
            temperature=self.temperature if do_sample else 0.0,
            max_new_tokens=self.max_new_tokens,
        )

    def _build_generic_noise_info(self, noise_type: str, severity: str) -> Dict[str, Any]:
        if noise_type == "native":
            report = {
                "vision_noise_type": ["native_observed_noise"],
                "vision_noise_severity": "observed",
                "vision_reliability": "medium",
                "vision_reliability_score": 0.5,
                "vision_evidence_text": (
                    "- source: generic native-noise prior\n"
                    "- this sample comes from a dataset where real-world visual degradations may already exist\n"
                    "- no synthetic degradation was injected for this condition"
                ),
                "annotation_source": "generic_native_prior",
                "evidence_source": "generic_native_prior",
                "verified": False,
                "is_pseudo_label": True,
                "noise_origin": "native",
            }
            report["evidence_text"] = report["vision_evidence_text"]
            return report
        if noise_type == "clean":
            return {
                "vision_noise_type": ["clean"],
                "vision_noise_severity": "none",
                "vision_reliability": "high",
                "vision_reliability_score": 0.95,
                "vision_evidence_text": "- synthetic condition: clean input\n- no degradation detected or injected in this condition",
                "annotation_source": "synthetic_clean_control",
                "evidence_source": "synthetic_clean_control",
                "verified": False,
                "is_pseudo_label": False,
                "noise_origin": "synthetic",
            }
        reliability = "low" if severity == "high" else "medium"
        score = 0.25 if severity == "high" else 0.55
        report = {
            "vision_noise_type": ["unknown_visual_noise"],
            "vision_noise_severity": severity,
            "vision_reliability": reliability,
            "vision_reliability_score": score,
            "vision_evidence_text": (
                f"- synthetic condition: {noise_type}\n"
                f"- configured severity: {severity}\n"
                "- no predicted frame-level probe metrics were injected in this condition"
            ),
            "annotation_source": "generic_synthetic_prior",
            "evidence_source": "generic_synthetic_prior",
            "verified": False,
            "is_pseudo_label": False,
            "noise_origin": "synthetic",
        }
        report["evidence_text"] = report["vision_evidence_text"]
        return report

    def _format_noise_evidence(self, noise_info: Dict[str, Any]) -> str:
        custom = noise_info.get("vision_evidence_text") or noise_info.get("evidence_text")
        if custom:
            return str(custom)

        lines: List[str] = []
        lines.append(
            "- source: oracle synthetic noise label"
            if noise_info.get("is_oracle")
            else "- source: predicted visual noise probe"
        )

        for key in (
            "face_detect_confidence",
            "blur_score",
            "brightness_score",
            "detail_loss_score",
            "edge_density",
            "occlusion_proxy",
        ):
            value = noise_info.get(key)
            if value is not None:
                lines.append(f"- {key}: {value}")

        frame_metadata = noise_info.get("frame_metadata") or {}
        if frame_metadata:
            lines.append(
                f"- sampled_video_meta: width={frame_metadata.get('width')}, "
                f"height={frame_metadata.get('height')}, fps={frame_metadata.get('fps')}, "
                f"frames={frame_metadata.get('frame_count')}"
            )

        key_frames = noise_info.get("key_frames") or []
        if key_frames:
            preview = ", ".join(str(item) for item in key_frames[:8])
            suffix = " ..." if len(key_frames) > 8 else ""
            lines.append(f"- key_frames: {preview}{suffix}")

        if not lines:
            lines.append("- no detailed visual inspection evidence available")
        return "\n".join(lines)

    def _build_structured_gate(self, noise_info: Dict[str, Any]) -> Dict[str, str]:
        reliability = str(noise_info.get("vision_reliability", "medium")).strip().lower() or "medium"
        issue_types = noise_info.get("vision_noise_type") or ["unknown_visual_issue"]
        observed_issue_types = ", ".join(str(item) for item in issue_types)

        if reliability == "high":
            return {
                "visual_reliability_band": "high",
                "observed_issue_types": observed_issue_types,
                "visual_granularity": "normal",
                "preferred_modality_order": "visual + audio + text_if_available",
                "uncertainty_policy": "normal_reasoning",
            }
        if reliability == "low":
            return {
                "visual_reliability_band": "low",
                "observed_issue_types": observed_issue_types,
                "visual_granularity": "scene_body_only",
                "preferred_modality_order": "audio > text_if_available > coarse_scene_visual",
                "uncertainty_policy": "if non_visual cues are weak, state limited evidence instead of inferring facial detail",
            }
        return {
            "visual_reliability_band": "medium",
            "observed_issue_types": observed_issue_types,
            "visual_granularity": "coarse_only",
            "preferred_modality_order": "audio > text_if_available > coarse_visual",
            "uncertainty_policy": "cross_check_before_specific_claims",
        }

    def _check_overclaim(self, think: str) -> bool:
        return detect_overclaim(think, self.overclaim_config)


def save_results(results: List[InferenceResult], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
