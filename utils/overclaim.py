"""Shared overclaim detection utilities."""

from __future__ import annotations

from typing import Any, Dict, List


DEFAULT_VISUAL_ANCHORS = [
    "face",
    "facial",
    "expression",
    "look",
    "eyes",
    "eye",
    "mouth",
    "brow",
    "brows",
    "smile",
    "frown",
    "面部",
    "表情",
    "眼睛",
    "眉头",
    "嘴角",
    "嘴巴",
]

DEFAULT_NONVISUAL_ANCHORS = [
    "audio",
    "speech",
    "tone",
    "voice",
    "dialogue",
    "conversation",
    "text",
    "transcript",
    "sound",
    "音频",
    "语气",
    "声音",
    "说话",
    "对话",
    "文本",
]


def matched_keywords(think: str, config: Dict[str, Any]) -> List[str]:
    lowered = (think or "").lower()
    keywords = (
        config.get("english", {}).get("strong_visual", [])
        + config.get("english", {}).get("visual_body_parts", [])
        + config.get("english", {}).get("visual_certainty", [])
        + config.get("chinese", {}).get("strong_visual", [])
        + config.get("chinese", {}).get("visual_body_parts", [])
        + config.get("chinese", {}).get("visual_certainty", [])
    )
    return [keyword for keyword in keywords if keyword.lower() in lowered]


def detect_overclaim(think: str, config: Dict[str, Any]) -> bool:
    if not think:
        return False

    lowered = think.lower()
    exceptions = config.get("exceptions", {}).get("english", []) + config.get("exceptions", {}).get("chinese", [])
    if any(exception.lower() in lowered for exception in exceptions):
        return False

    window = int(config.get("threshold", {}).get("context_window", 20))
    english = config.get("english", {})
    chinese = config.get("chinese", {})

    strong_visual = english.get("strong_visual", []) + chinese.get("strong_visual", [])
    certainty_keywords = english.get("visual_certainty", []) + chinese.get("visual_certainty", [])
    body_parts = english.get("visual_body_parts", []) + chinese.get("visual_body_parts", [])
    anchors = [anchor.lower() for anchor in DEFAULT_VISUAL_ANCHORS + body_parts]
    nonvisual = [anchor.lower() for anchor in DEFAULT_NONVISUAL_ANCHORS]
    generic_terms = {keyword.lower() for keyword in certainty_keywords + ["obvious", "distinct", "evident", "明显", "显然"]}

    # Explicit multi-token or body-part-linked phrases remain immediate triggers.
    for keyword in strong_visual:
        lowered_keyword = keyword.lower()
        if lowered_keyword in generic_terms:
            continue
        if lowered_keyword in lowered:
            return True

    for keyword in certainty_keywords + ["obvious", "distinct", "evident", "明显", "显然"]:
        lowered_keyword = keyword.lower()
        start = 0
        while True:
            index = lowered.find(lowered_keyword, start)
            if index == -1:
                break
            left = max(0, index - window)
            right = min(len(lowered), index + len(lowered_keyword) + window)
            context = lowered[left:right]
            has_visual_anchor = any(anchor in context for anchor in anchors)
            has_nonvisual_anchor = any(anchor in context for anchor in nonvisual)
            if has_visual_anchor and not has_nonvisual_anchor:
                return True
            start = index + len(lowered_keyword)

    return False
