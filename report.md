# Gemma 3 270M SVG Logo LoRA Report

## Goal

This project trains a small Gemma 3 270M model to generate valid SVG logos from detailed visual prompts. The objective is not to match Sonnet visual quality, but to improve over the 270M base model and explain the result.

## Reward Design

The reward is a 100-point training proxy implemented in `student_kit/reward.py`.

- Validity: one parseable SVG document, standard namespace, `viewBox="0 0 256 256"`.
- Safety/rules: no scripts, images, external URLs, markdown, or unsupported tags.
- Structure: reasonable element count, shape variety, length, and non-empty vector content.
- Coordinates: geometry should mostly stay within or near the 256x256 canvas.
- Color: a cohesive palette with usable fill/stroke colors, avoiding blank monochrome output.
- Prompt coverage: weak keyword matching between prompt concepts and generated SVG tags/colors.

This reward is intentionally programmatic and imperfect. It is used as a proxy for training and analysis, not as a claim that it matches the private teacher metric.

## Experiments

| Run | Data | LoRA rank | LR | Epochs | Notes |
|---|---:|---:|---:|---:|---|
| smoke | 8 train / 4 valid | 8 | 2e-4 | 0.1 | Pipeline and adapter save/load test |
| full | 219 train / 17 valid | 8 | 2e-4 | 3 | Final local run, fp32, max_length 1024 |

The final training run completed 84 optimizer steps. Validation loss improved from 0.9069 at epoch 0.91 to 0.7890 at epoch 3.0.

## Results

| Model | Mean reward | Validity | Structure | Prompt coverage |
|---|---:|---:|---:|---:|
| Base Gemma 3 270M | 28.431 | 0.588 | 3.176 | 4.761 |
| LoRA fine-tuned | 45.488 | 8.000 | 4.000 | 4.932 |

The LoRA model improved the proxy reward by +17.057 points on the public validation set. The largest gains were SVG validity, coordinate sanity, and color quality. Prompt coverage improved only slightly, which suggests the model learned the output format more than detailed semantic alignment.

## Analysis

The improvement is mostly in SVG validity, coordinate sanity, and use of fill/stroke colors. Visual fidelity remains rough because Gemma 3 270M is very small relative to the Sonnet model that produced the targets.

Potential Goodhart effects to watch:

- The model may learn to emit syntactically valid but generic logos.
- It may improve element/color counts without matching prompt semantics.
- It may exploit simple keyword coverage by using repeated tags or color names.

The current result shows exactly this risk: the reward went up strongly, but prompt coverage barely moved. This should be discussed as a likely Goodhart effect rather than hidden.

## Reproducibility

Environment:

- Python: `D:\Anoconda\envs\MyenvGPU\python.exe`
- GPU: NVIDIA GeForce GTX 1650
- Base model: `gemma3-270m`
- Architecture: `Gemma3ForCausalLM`
- Training script: `student_kit/train_peft.py`
- Reward/eval script: `student_kit/reward.py`, `student_kit/eval_self.py`
- Precision: fp32 by default. fp16 was tested on this GTX 1650 and produced NaN logits/loss for this checkpoint.
