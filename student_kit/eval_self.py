from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward import score_svg


DEFAULT_SYSTEM = (
    "You are an expert logo designer working in clean, scalable vector graphics. "
    "Given a description of a logo's visual elements, output ONE complete SVG document "
    "for the logo. Output only one <svg>...</svg> document."
)


def load_examples(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        messages = row["messages"]
        examples.append(
            {
                "system": next((m["content"] for m in messages if m["role"] == "system"), DEFAULT_SYSTEM),
                "prompt": next(m["content"] for m in messages if m["role"] == "user"),
                "target": messages[-1]["content"],
            }
        )
        if limit and len(examples) >= limit:
            break
    return examples


def build_prompt(tokenizer: Any, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{system}\n\nUser:\n{user}\n\nAssistant:\n"


def extract_svg(text: str) -> str:
    start = text.lower().find("<svg")
    end = text.lower().rfind("</svg>")
    if start >= 0 and end >= start:
        return text[start : end + len("</svg>")].strip()
    return text.strip()


def load_model(model_path: Path, adapter_path: Path | None = None, fp16: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if fp16 and torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def generate_svg(tokenizer, model, system: str, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
    text = build_prompt(tokenizer, system, prompt)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    return extract_svg(generated)


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [item["reward"]["score"] for item in items]
    component_names = items[0]["reward"]["components"].keys() if items else []
    components = {
        name: round(statistics.mean(item["reward"]["components"][name]["points"] for item in items), 3)
        for name in component_names
    }
    return {
        "count": len(items),
        "mean_score": round(statistics.mean(scores), 3) if scores else 0.0,
        "min_score": round(min(scores), 3) if scores else 0.0,
        "max_score": round(max(scores), 3) if scores else 0.0,
        "components": components,
    }


def evaluate_split(name: str, tokenizer, model, examples: list[dict[str, str]], args) -> dict[str, Any]:
    rows = []
    for idx, example in enumerate(examples):
        svg = generate_svg(
            tokenizer,
            model,
            example["system"],
            example["prompt"],
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        reward = score_svg(example["prompt"], svg)
        rows.append(
            {
                "index": idx,
                "prompt": example["prompt"],
                "target": example["target"],
                "generated": svg,
                "reward": reward,
            }
        )
        print(f"{name} {idx + 1}/{len(examples)} score={reward['score']:.2f}")
    return {"summary": summarize(rows), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base and optional LoRA models with reward.py.")
    parser.add_argument("--model-path", type=Path, default=Path("gemma3-270m"))
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--valid-jsonl", type=Path, default=Path("logo-detailed-prompt/valid.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 generation. Disabled by default because GTX 1650 produced NaNs.")
    args = parser.parse_args()

    examples = load_examples(args.valid_jsonl, args.limit)
    result: dict[str, Any] = {
        "config": {
            "model_path": str(args.model_path),
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
            "valid_jsonl": str(args.valid_jsonl),
            "limit": args.limit,
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
    }

    if not args.skip_base:
        tokenizer, model = load_model(args.model_path, fp16=args.fp16)
        result["base"] = evaluate_split("base", tokenizer, model, examples, args)
        del model
        torch.cuda.empty_cache()

    if args.adapter_path:
        tokenizer, model = load_model(args.model_path, args.adapter_path, fp16=args.fp16)
        result["finetuned"] = evaluate_split("finetuned", tokenizer, model, examples, args)

    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
