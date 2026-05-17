"""Local wrapper around the ERV emotion verifier checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


RAW_TO_DATASET = {
    "MER2023": {
        "joy": "happy",
        "amusement": "happy",
        "excitement": "happy",
        "optimism": "happy",
        "love": "happy",
        "caring": "happy",
        "anger": "angry",
        "annoyance": "angry",
        "disgust": "disgust",
        "fear": "fear",
        "nervousness": "worried",
        "sadness": "sad",
        "grief": "sad",
        "remorse": "sad",
        "disappointment": "sad",
        "surprise": "surprise",
        "neutral": "neutral",
    },
    "DFEW": {
        "joy": "happy",
        "amusement": "happy",
        "excitement": "happy",
        "optimism": "happy",
        "love": "happy",
        "caring": "happy",
        "anger": "anger",
        "annoyance": "anger",
        "disgust": "disgust",
        "fear": "fear",
        "nervousness": "fear",
        "sadness": "sad",
        "grief": "sad",
        "remorse": "sad",
        "disappointment": "sad",
        "surprise": "surprise",
        "neutral": "neutral",
    },
    "MAFW": {
        "joy": "happiness",
        "amusement": "happiness",
        "excitement": "happiness",
        "optimism": "happiness",
        "love": "happiness",
        "caring": "happiness",
        "anger": "anger",
        "annoyance": "anger",
        "disgust": "disgust",
        "fear": "fear",
        "nervousness": "anxiety",
        "sadness": "sadness",
        "grief": "helplessness",
        "remorse": "sadness",
        "disappointment": "disappointment",
        "surprise": "surprise",
        "neutral": "neutral",
        "disapproval": "contempt",
    },
}


@dataclass
class EmotionPrediction:
    dataset_label: Optional[str]
    dataset_score: float
    raw_top_label: Optional[str]
    raw_top_score: float
    dataset_candidates: List[Dict[str, float]]
    raw_candidates: List[Dict[str, float]]

    def to_dict(self) -> Dict:
        return {
            "dataset_label": self.dataset_label,
            "dataset_score": self.dataset_score,
            "raw_top_label": self.raw_top_label,
            "raw_top_score": self.raw_top_score,
            "dataset_candidates": self.dataset_candidates,
            "raw_candidates": self.raw_candidates,
        }


class EmotionVerifier:
    def __init__(
        self,
        model_path: str = "",
        device: str = "cpu",
        threshold: float = 0.10,
    ) -> None:
        if not str(model_path or "").strip():
            raise ValueError("Missing emotion verifier model_path. Pass an explicit local checkpoint path.")
        self.device = torch.device(device)
        self.threshold = threshold
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {
            int(index): label.lower()
            for index, label in self.model.config.id2label.items()
        }

    def predict(self, text: str, dataset: str, top_k: int = 5) -> EmotionPrediction:
        if not text or not text.strip():
            return EmotionPrediction(
                dataset_label=None,
                dataset_score=0.0,
                raw_top_label=None,
                raw_top_score=0.0,
                dataset_candidates=[],
                raw_candidates=[],
            )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.sigmoid(logits)

        top_values, top_indices = torch.topk(probs, k=min(top_k, probs.shape[0]))
        raw_candidates: List[Dict[str, float]] = []
        for score, index in zip(top_values.tolist(), top_indices.tolist()):
            raw_candidates.append(
                {
                    "label": self.id2label[index],
                    "score": float(score),
                }
            )

        dataset_scores: Dict[str, float] = {}
        mapping = RAW_TO_DATASET.get(dataset.upper(), {})
        for index, score in enumerate(probs.tolist()):
            raw_label = self.id2label[index]
            mapped = mapping.get(raw_label)
            if mapped is None:
                continue
            dataset_scores[mapped] = max(dataset_scores.get(mapped, 0.0), float(score))

        dataset_candidates = [
            {"label": label, "score": score}
            for label, score in sorted(dataset_scores.items(), key=lambda item: item[1], reverse=True)
        ]
        dataset_label = dataset_candidates[0]["label"] if dataset_candidates else None
        dataset_score = float(dataset_candidates[0]["score"]) if dataset_candidates else 0.0

        raw_top_label = raw_candidates[0]["label"] if raw_candidates else None
        raw_top_score = float(raw_candidates[0]["score"]) if raw_candidates else 0.0

        return EmotionPrediction(
            dataset_label=dataset_label,
            dataset_score=dataset_score,
            raw_top_label=raw_top_label,
            raw_top_score=raw_top_score,
            dataset_candidates=dataset_candidates,
            raw_candidates=raw_candidates,
        )

    def predict_batch(self, texts: List[str], dataset: str, top_k: int = 5) -> List[EmotionPrediction]:
        return [self.predict(text, dataset=dataset, top_k=top_k) for text in texts]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run the local ERV emotion verifier on text.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--dataset", required=True, choices=["MER2023", "DFEW", "MAFW"])
    parser.add_argument("--model_path", default="")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    verifier = EmotionVerifier(model_path=args.model_path, device=args.device)
    result = verifier.predict(args.text, args.dataset)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
