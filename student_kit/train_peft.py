from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


DEFAULT_SYSTEM = (
    "You are an expert logo designer working in clean, scalable vector graphics. "
    "Given a description of a logo's visual elements, output ONE complete SVG document for the logo."
)


class SvgChatDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int, limit: int | None = None):
        self.rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            messages = row["messages"]
            system = next((m["content"] for m in messages if m["role"] == "system"), DEFAULT_SYSTEM)
            user = next(m["content"] for m in messages if m["role"] == "user")
            assistant = messages[-1]["content"]
            self.rows.append((system, user, assistant))
            if limit and len(self.rows) >= limit:
                break
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def _format_prompt(self, system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return f"{system}\n\nUser:\n{user}\n\nAssistant:\n"

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        system, user, assistant = self.rows[idx]
        prompt = self._format_prompt(system, user)
        eos = self.tokenizer.eos_token or ""
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        assistant_ids = self.tokenizer(assistant + eos, add_special_tokens=False)["input_ids"]

        if len(assistant_ids) >= self.max_length:
            assistant_ids = assistant_ids[: self.max_length - 1]
            prompt_ids = prompt_ids[-1:]
        else:
            prompt_budget = self.max_length - len(assistant_ids)
            if len(prompt_ids) > prompt_budget:
                prompt_ids = prompt_ids[-prompt_budget:]

        input_ids = prompt_ids + assistant_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + assistant_ids.copy()
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class DataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            batch["input_ids"].append(
                torch.cat([item["input_ids"], torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)])
            )
            batch["attention_mask"].append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
            batch["labels"].append(torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
        return {key: torch.stack(value) for key, value in batch.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA SFT for Gemma 3 270M SVG generation.")
    parser.add_argument("--model-path", type=Path, default=Path("gemma3-270m"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("logo-detailed-prompt/train.jsonl"))
    parser.add_argument("--valid-jsonl", type=Path, default=Path("logo-detailed-prompt/valid.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("adapter"))
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--valid-limit", type=int)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--fp16", action="store_true", help="Use fp16 training. Disabled by default because GTX 1650 produced NaNs.")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if args.fp16 and torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available():
        model.to("cuda")
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds = SvgChatDataset(args.train_jsonl, tokenizer, args.max_length, args.train_limit)
    valid_ds = SvgChatDataset(args.valid_jsonl, tokenizer, args.max_length, args.valid_limit)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        fp16=args.fp16 and torch.cuda.is_available(),
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=DataCollator(tokenizer),
    )
    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
