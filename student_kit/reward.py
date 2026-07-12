from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any


ALLOWED_TAGS = {
    "svg",
    "defs",
    "g",
    "path",
    "circle",
    "ellipse",
    "rect",
    "polygon",
    "polyline",
    "line",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "mask",
    "filter",
    "feGaussianBlur",
    "feOffset",
    "feBlend",
    "feMerge",
    "feMergeNode",
    "feDropShadow",
    "style",
    "title",
    "desc",
}

BANNED_TAGS = {"script", "foreignObject", "image", "iframe", "audio", "video", "canvas"}
SHAPE_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}
SAFE_COLOR_NAMES = {
    "black",
    "white",
    "red",
    "green",
    "blue",
    "navy",
    "teal",
    "cyan",
    "orange",
    "yellow",
    "gold",
    "brown",
    "gray",
    "grey",
    "purple",
    "pink",
    "none",
    "transparent",
}

KEYWORD_MAP = {
    "circle": ("circle", "round", "circular", "disc", "disk", "badge", "coin", "ring"),
    "rect": ("square", "rectangle", "rounded-square", "badge", "frame", "block"),
    "polygon": ("triangle", "star", "diamond", "arrow", "roof", "polygon"),
    "line": ("line", "stroke", "ray", "staff", "bar", "outline"),
    "path": (
        "leaf",
        "hand",
        "swirl",
        "curve",
        "ribbon",
        "wave",
        "sprout",
        "note",
        "brush",
        "house",
        "column",
        "arrow",
        "nut",
    ),
}

COLOR_WORDS = {
    "red",
    "orange",
    "yellow",
    "gold",
    "green",
    "teal",
    "blue",
    "navy",
    "purple",
    "pink",
    "brown",
    "cream",
    "white",
    "black",
    "gray",
    "grey",
}

NUM_RE = re.compile(r"(?<![A-Za-z])[-+]?\d*\.?\d+(?:e[-+]?\d+)?", re.I)
HEX_RE = re.compile(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?\b")
COLOR_ATTR_RE = re.compile(r"\b(?:fill|stroke|stop-color)\s*=\s*['\"]([^'\"]+)['\"]", re.I)
URL_RE = re.compile(r"(?:https?:)?//|data:", re.I)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _component(points: float, maximum: float) -> dict[str, float]:
    points = round(_clamp(points, 0.0, maximum), 3)
    return {"points": points, "max": float(maximum)}


def _extract_svg(svg: str) -> str:
    match = re.search(r"<svg\b.*?</svg\s*>", svg or "", flags=re.I | re.S)
    return match.group(0).strip() if match else (svg or "").strip()


def _parse_svg(svg: str) -> tuple[ET.Element | None, str | None]:
    try:
        return ET.fromstring(svg), None
    except ET.ParseError as exc:
        return None, str(exc)


def _shape_counts(root: ET.Element | None) -> Counter[str]:
    counts: Counter[str] = Counter()
    if root is None:
        return counts
    for elem in root.iter():
        name = _local_name(elem.tag)
        if name in SHAPE_TAGS:
            counts[name] += 1
    return counts


def _all_tags(root: ET.Element | None) -> list[str]:
    if root is None:
        return []
    return [_local_name(elem.tag) for elem in root.iter()]


def _numbers_from_svg(svg: str) -> list[float]:
    numbers = []
    for raw in NUM_RE.findall(svg):
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            numbers.append(value)
    return numbers


def _colors_from_svg(svg: str) -> list[str]:
    colors = [c.upper() for c in HEX_RE.findall(svg)]
    for raw in COLOR_ATTR_RE.findall(svg):
        value = raw.strip()
        if value.startswith("url("):
            continue
        if value.lower() in SAFE_COLOR_NAMES:
            colors.append(value.lower())
        elif value.startswith("rgb"):
            colors.append(value.lower())
    return colors


def _prompt_keywords(prompt: str) -> set[str]:
    words = set(re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", (prompt or "").lower()))
    keywords = set()
    for tag, aliases in KEYWORD_MAP.items():
        if any(alias in words or alias in (prompt or "").lower() for alias in aliases):
            keywords.add(tag)
    keywords.update(words & COLOR_WORDS)
    return keywords


def score_svg(prompt: str, svg: str) -> dict[str, Any]:
    """Score one generated SVG logo on a 0-100 training-proxy scale."""

    raw_svg = svg or ""
    candidate = _extract_svg(raw_svg)
    root, parse_error = _parse_svg(candidate)
    issues: list[str] = []
    components: dict[str, dict[str, float]] = {}

    has_single_svg = bool(re.fullmatch(r"\s*<svg\b.*?</svg\s*>\s*", raw_svg, flags=re.I | re.S))
    root_name = _local_name(root.tag) if root is not None else ""
    view_box = root.attrib.get("viewBox", "") if root is not None else ""
    xmlns_ok = "xmlns" in candidate[:300] and "http://www.w3.org/2000/svg" in candidate[:400]

    validity = 0.0
    if candidate.lower().startswith("<svg"):
        validity += 5
    if has_single_svg:
        validity += 5
    else:
        issues.append("output should be exactly one SVG document with no prose")
    if root is not None and root_name == "svg":
        validity += 7
    else:
        issues.append(f"XML parse failed: {parse_error}")
    if xmlns_ok:
        validity += 3
    else:
        issues.append("missing standard SVG xmlns")
    if re.sub(r"\s+", " ", view_box).strip() == "0 0 256 256":
        validity += 5
    else:
        issues.append("viewBox should be 0 0 256 256")
    components["validity"] = _component(validity, 25)

    tags = _all_tags(root)
    tag_counts = Counter(tags)
    banned = sorted(set(tags) & BANNED_TAGS)
    unknown = sorted(set(tags) - ALLOWED_TAGS)
    safety = 15.0
    if re.search(r"```|^Here is|markdown", raw_svg, flags=re.I):
        safety -= 4
        issues.append("contains prose or markdown markers")
    if URL_RE.search(candidate):
        safety -= 4
        issues.append("contains external/data URL")
    if banned:
        safety -= 6
        issues.append(f"contains banned tags: {', '.join(banned)}")
    if unknown:
        safety -= min(4, len(unknown))
        issues.append(f"contains unusual tags: {', '.join(unknown[:5])}")
    components["safety_rules"] = _component(safety, 15)

    shape_counts = _shape_counts(root)
    element_count = sum(shape_counts.values())
    length = len(candidate)
    structure = 0.0
    if parse_error is None:
        structure += 4
    if 4 <= element_count <= 45:
        structure += 7
    elif 2 <= element_count <= 75:
        structure += 4
        issues.append(f"element count is marginal: {element_count}")
    else:
        issues.append(f"element count is poor: {element_count}")
    if 450 <= length <= 4200:
        structure += 4
    elif 250 <= length <= 6500:
        structure += 2
        issues.append(f"SVG length is marginal: {length}")
    else:
        issues.append(f"SVG length is poor: {length}")
    if len(shape_counts) >= 2:
        structure += 3
    elif element_count:
        structure += 1
        issues.append("uses too little shape variety")
    if tag_counts.get("defs", 0) <= 2 and tag_counts.get("svg", 0) == 1:
        structure += 2
    components["structure"] = _component(structure, 20)

    numbers = _numbers_from_svg(candidate)
    coord = 0.0
    if numbers:
        in_canvas = sum(-32 <= n <= 288 for n in numbers) / len(numbers)
        in_focus = sum(0 <= n <= 256 for n in numbers) / len(numbers)
        coord += 8 * in_canvas
        coord += 4 * in_focus
        if any(abs(n) > 1000 for n in numbers):
            coord -= 4
            issues.append("contains extreme coordinate values")
        if statistics.median(numbers) >= -16:
            coord += 1.5
        if max(numbers) >= 32:
            coord += 1.5
    else:
        issues.append("no numeric geometry found")
    components["coordinates_canvas"] = _component(coord, 15)

    colors = _colors_from_svg(candidate)
    unique_colors = {c for c in colors if c not in {"none", "transparent"}}
    color_score = 0.0
    if 2 <= len(unique_colors) <= 8:
        color_score += 5
    elif len(unique_colors) == 1 or 9 <= len(unique_colors) <= 12:
        color_score += 3
        issues.append(f"color palette is marginal: {len(unique_colors)} unique colors")
    else:
        issues.append(f"color palette is poor: {len(unique_colors)} unique colors")
    if re.search(r"\b(fill|stroke|stop-color)\s*=", candidate, re.I):
        color_score += 2
    if any(c not in {"#000", "#000000", "black", "#FFF", "#FFFFFF", "white"} for c in unique_colors):
        color_score += 2
    if "url(#" in candidate or "none" in {c.lower() for c in colors} or len(unique_colors) >= 3:
        color_score += 1
    components["color_quality"] = _component(color_score, 10)

    keywords = _prompt_keywords(prompt)
    coverage = 0.0
    if keywords:
        matched = 0
        svg_lower = candidate.lower()
        present_tags = set(shape_counts)
        for key in keywords:
            if key in COLOR_WORDS:
                matched += int(key in svg_lower or (key == "grey" and "gray" in svg_lower))
            else:
                matched += int(key in present_tags or key in svg_lower)
        coverage = 15 * (matched / len(keywords))
        if matched == 0:
            issues.append("no prompt keyword coverage detected")
    else:
        coverage = 7.5
        issues.append("prompt yielded few measurable keywords")
    components["prompt_coverage"] = _component(coverage, 15)

    total = round(sum(part["points"] for part in components.values()), 3)
    return {
        "score": total,
        "components": components,
        "metadata": {
            "length": length,
            "element_count": element_count,
            "shape_counts": dict(shape_counts),
            "unique_color_count": len(unique_colors),
            "prompt_keywords": sorted(keywords),
        },
        "issues": issues[:12],
    }


def _score_jsonl(path: Path) -> dict[str, Any]:
    scores = []
    component_scores: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        svg = messages[-1]["content"]
        result = score_svg(prompt, svg)
        scores.append(result["score"])
        for name, data in result["components"].items():
            component_scores.setdefault(name, []).append(data["points"])
    return {
        "count": len(scores),
        "mean": round(statistics.mean(scores), 3),
        "min": round(min(scores), 3),
        "max": round(max(scores), 3),
        "components": {k: round(statistics.mean(v), 3) for k, v in component_scores.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score SVG logo generations.")
    parser.add_argument("--jsonl", type=Path, help="Chat-format JSONL to score target SVGs.")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--svg", default="")
    args = parser.parse_args()

    if args.jsonl:
        print(json.dumps(_score_jsonl(args.jsonl), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(score_svg(args.prompt, args.svg), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

