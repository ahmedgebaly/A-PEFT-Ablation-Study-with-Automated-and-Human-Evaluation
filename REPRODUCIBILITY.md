# Reproducibility Guide — Full Pipeline

This document describes how to reproduce **QLoRA for Academic Question Generation: A Parameter-Efficient Fine-Tuning Ablation Study with Automated and Human Evaluation** by Ahmed El Gebaly, Fahima A. Maghraby, and Ahmed Salem.

The study evaluates 41 configurations of `meta-llama/Llama-3.1-8B-Instruct`: one zero-shot baseline and 40 QLoRA adapters across eight fine-tuning scenarios. Each configuration is evaluated on SQuAD v2.0 (open-ended question generation) and SciQ (multiple-choice question generation), giving 82 automated evaluations. A separate human evaluation covers 820 question–answer items from two unseen academic passages.

**Scope:** A full reproduction starts with the published datasets, trains all 40 adapters, regenerates questions, and repeats both evaluations. To skip training, start at Step 3 with the published adapters in the [model index](#model-index). To recompute automated metrics only, start at Step 4 with the archived JSON files. To rebuild the human-evaluation summaries and figures, start at Step 5 or Step 6.

The main workflow follows the paper. Differences between the paper and the archived artifacts are listed in [Differences between the paper and archived artifacts](#differences-between-the-paper-and-archived-artifacts).

---

## Pipeline overview

```mermaid
flowchart TD
    data[Step1_Datasets] --> stage1["Step 2: Stage 1, Scenarios 1.1, 2.1, 3.1, 4.1"]
    stage1 --> stage2["Step 2: Stage 2, Scenarios 1.2, 2.2, 3.2, 4.2"]
    stage1 --> gen[Step3_BenchmarkGeneration]
    stage2 --> gen
    base[Scenario_0.0_ZeroShot] --> gen
    gen --> classic[Step4a_ClassicMetrics]
    gen --> bert[Step4b_BERTScore]
    classic --> aggregate[Step4c_AggregateWorkbook]
    bert --> aggregate
    stage1 --> human[Step5_HumanEvaluation]
    stage2 --> human
    base --> human
    aggregate --> figures[Step6_FiguresAndCorrelations]
    human --> figures
```

## Repository layout

```text
Scenario 0.0/                              Zero-shot baseline
Scenario 1.1/ ... Scenario 4.2/            Eight fine-tuning scenarios
  01.CompineQuestions/AAST/                Generation notebooks
  02.GeneratedQuestions/                   Generated questions and references (JSON)
  03.Evaluate/                             F1, ROUGE, BLEU, and METEOR notebooks
  04.BERTScore/                            BERTScore notebooks
CallAllModels_AAST_Adapters_For_Human.ipynb
                                           Human-evaluation generation in Colab
CallAllModels_AAST_Adapter_LOCAL.py        Human-evaluation generation locally
AAST_Adapters_Outputs_For_Human/           82 generated files for human evaluation
AAST_Adapters_Outputs_For_Human_10_Questions/
                                           Same outputs, evaluation instructions,
                                           and human rating workbooks
EVALUATION_AASTFineTune.xlsx               Aggregated automated metrics (82 rows)
Models.xlsx, Models.txt                    Model identifiers and Hub adapters
diagrams/                                  Human scoring, figures, and correlations
DiagramsApp/                               Interactive evaluation comparison app
```

`CallAllModels_AAST_Models.ipynb` and its identical copy, `CallAllModels_AAST_Models - Copy.ipynb`, refer to models from an earlier set of experiments. Use `CallAllModels_AAST_Adapters_For_Human.ipynb` for this study.

---

## Prerequisites

### Clone the repository

```bash
git clone https://github.com/ahmedgebaly/A-PEFT-Ablation-Study-with-Automated-and-Human-Evaluation.git
cd A-PEFT-Ablation-Study-with-Automated-and-Human-Evaluation
```

### Accounts and secrets

| Account / secret | Used for |
|------------------|----------|
| Hugging Face account and `HF_TOKEN` | Downloading the gated base model and accessing Hub adapters and datasets |
| Llama 3.1 Community License | Accept the license on [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) before downloading |

In Google Colab, add `HF_TOKEN` under **Secrets** and grant the notebook access:

```python
from google.colab import userdata
from huggingface_hub import login

login(token=userdata.get("HF_TOKEN"))
```

For a local environment, set the `HF_TOKEN` environment variable.

### Hardware and runtime

- **Training:** A single NVIDIA GeForce RTX 5070 Ti (16 GB VRAM), using [Axolotl](https://github.com/axolotl-ai-cloud/axolotl).
- **Generation:** A CUDA-capable GPU. Most generation notebooks use Colab; the generation code places inputs on `cuda`.
- **Evaluation:** Classic metrics run on CPU. BERTScore uses CUDA when available and otherwise falls back to CPU.
- **Analysis:** The figure and human-analysis notebooks use Colab for file uploads and downloads. Locally, place the required workbooks in the working directory and skip or replace the `google.colab` cells.

### Python packages

This repository has no root `requirements.txt`. Install the packages used by the notebooks and scripts:

```bash
python -m pip install torch transformers accelerate datasets bitsandbytes peft sentencepiece huggingface_hub evaluate sacrebleu rouge-score nltk bert-score numpy pandas openpyxl scipy matplotlib jupyter
```

Recorded versions:

| Component | Recorded version | Source |
|-----------|------------------|--------|
| Axolotl | `0.17.0.dev0` | Reverse-order sequential model cards |
| PEFT | `0.19.1` | Published adapter configurations |
| BERTScore | `0.3.12` | Saved BERTScore outputs |
| Transformers | `5.20.2` and `5.24.1` | Saved BERTScore outputs |

Install Axolotl in a separate GPU environment by following the [Axolotl installation guide](https://github.com/axolotl-ai-cloud/axolotl#installation).

---

## Step 1 — Datasets

### Published datasets

| Dataset | Task | Train | Validation | Test |
|---------|------|------:|-----------:|-----:|
| [ahmedelgebaly/SQuad_2_Alpaca](https://huggingface.co/datasets/ahmedelgebaly/SQuad_2_Alpaca) | Open-ended question generation | 86,821 | 5,928 | — |
| [ahmedelgebaly/SciQ_Alpaca](https://huggingface.co/datasets/ahmedelgebaly/SciQ_Alpaca) | Multiple-choice question generation | 11,679 | 1,000 | 1,000 |

Training uses the `train` split. Both training-time validation and the question-generation benchmark use the `validation` split. Each training record is an Alpaca triplet with `instruction`, `input`, and `output` fields:

```json
{
  "instruction": "Based on the provided input, create a question and answer.",
  "input": "<source passage>",
  "output": "Q: <question>\nA: <answer>"
}
```

```json
{
  "instruction": "Based on the provided input, create an MCQ or Multiple Choice Question and answer.",
  "input": "<science passage>",
  "output": "Q: <question>\nOptions: ['<option 1>', '<option 2>', '<option 3>', '<option 4>']\nAnswer: <correct answer>"
}
```

```python
from datasets import load_dataset

squad = load_dataset("ahmedelgebaly/SQuad_2_Alpaca")
sciq = load_dataset("ahmedelgebaly/SciQ_Alpaca")
```

### Rebuilding the datasets from the original sources

The published datasets are the direct starting point. To rebuild them, use the preprocessing notebooks from the earlier [SQuAD_SciQ_QLoRA_Paper](https://github.com/ahmedgebaly/SQuAD_SciQ_QLoRA_Paper/tree/main/Scripts/01.DatasetsPrepration) repository:

- [01.Squad_Preprocessing.ipynb](https://github.com/ahmedgebaly/SQuAD_SciQ_QLoRA_Paper/blob/main/Scripts/01.DatasetsPrepration/01.Squad_Preprocessing.ipynb) loads `rajpurkar/squad_v2`, keeps answerable examples, renames `context` to `input`, and formats the question and first answer as `Q: ...\nA: ...`.
- [02.SCIQ_Processing.ipynb](https://github.com/ahmedgebaly/SQuAD_SciQ_QLoRA_Paper/blob/main/Scripts/01.DatasetsPrepration/02.SCIQ_Processing.ipynb) loads `allenai/sciq`, renames `support` to `input`, shuffles the correct answer with the three distractors, and formats the multiple-choice output.

Those notebooks upload to dataset names ending in `TEST`. Change the `push_to_hub(...)` destination to your own dataset before uploading.

### Experience replay datasets

Replay adds examples from the first-stage task to the full training set of the second-stage task. The number of replay examples is 10% of the second-stage training set:

| Scenario | Second-stage data | Training rows |
|----------|-------------------|--------------:|
| 2.2 | All 11,679 SciQ rows + 1,167 SQuAD rows | 12,846 |
| 4.2 | All 86,821 SQuAD rows + 8,682 SciQ rows (`seq_sciq_then_squad.jsonl`) | 95,503 |

The Scenario 2.2 mixture is published as [ahmedelgebaly/Seq_SQuAD_then_SciQ_Alpaca](https://huggingface.co/datasets/ahmedelgebaly/Seq_SQuAD_then_SciQ_Alpaca). Its validation split is the full SciQ validation set. According to the dataset card, the replay rows were drawn with `random.sample` and seed 42.

The following script builds local replay files from the training splits only. It is a reconstruction procedure; the original preparation script is not archived here.

```python
import json
import random
from datasets import load_dataset

squad = load_dataset("ahmedelgebaly/SQuad_2_Alpaca", split="train")
sciq = load_dataset("ahmedelgebaly/SciQ_Alpaca", split="train")

def alpaca(row):
    return {k: row[k] for k in ("instruction", "input", "output")}

def build(primary, previous, filename):
    rng = random.Random(42)
    n = int(0.10 * len(primary))
    indices = rng.sample(range(len(previous)), n)
    rows = [alpaca(r) for r in primary] + [alpaca(previous[i]) for i in indices]
    with open(filename, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(filename, len(rows))

build(sciq, squad, "seq_squad_then_sciq.jsonl")  # 12,846
build(squad, sciq, "seq_sciq_then_squad.jsonl")  # 95,503
```

---

## Step 2 — Fine-tuning with Axolotl

### Fixed hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | `meta-llama/Llama-3.1-8B-Instruct` |
| `adapter` | `qlora` |
| `load_in_4bit` | `true` (4-bit NF4, frozen base weights) |
| `lora_target_linear` | `true` |
| `lora_dropout` | `0.05` |
| `lora_r` / `lora_alpha` | V1: `16` / `32`; V2: `32` / `64` (ratio 2) |
| `sequence_len` | `512` |
| `sample_packing` | `true` |
| `eval_sample_packing` | `false` |
| `train_on_inputs` | `false` |
| Padding token | `<|finetune_right_pad_id|>` |
| `micro_batch_size` | `1` |
| `gradient_accumulation_steps` | `16` (effective batch size 16) |
| `optimizer` | `paged_adamw_8bit` |
| `learning_rate` | `0.0002` |
| `lr_scheduler` | `cosine` |
| Warmup ratio | `0.03` |
| `weight_decay` | `0.0` |
| `max_grad_norm` | `1.0` |
| Precision | `bf16` and `tf32` |
| `seed` | `42` |
| `num_epochs` | `1`, `2`, `3`, `4`, or `5` |

The published `adapter_config.json` files confirm that the adapters target `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.

### Scenarios and training order

Scenario 0.0 (`Model_Base`) uses the base model without an adapter and requires no training.

| Order | Scenario | Models | Training data | LoRA (r, alpha) | Starting point |
|-------|----------|--------|---------------|-----------------|----------------|
| 1 | 1.1 | Model1–Model5 | SQuAD | 16, 32 | Base model |
| 1 | 2.1 | Model11–Model15 | SQuAD | 32, 64 | Base model |
| 1 | 3.1 | Model21–Model25 | SciQ | 16, 32 | Base model |
| 1 | 4.1 | Model31–Model35 | SciQ | 32, 64 | Base model |
| 2 | 1.2 | Model6–Model10 | SciQ (0% replay) | 16, 32 | Scenario 1.1, same epoch |
| 2 | 2.2 | Model16–Model20 | SciQ + 10% SQuAD replay | 32, 64 | Scenario 2.1, same epoch |
| 2 | 3.2 | Model26–Model30 | SQuAD (0% replay) | 16, 32 | Scenario 3.1, same epoch |
| 2 | 4.2 | Model36–Model40 | SQuAD + 10% SciQ replay | 32, 64 | Scenario 4.1, same epoch |

```mermaid
flowchart LR
    base["Llama-3.1-8B-Instruct"] --> s11["Scenario 1.1"]
    base --> s21["Scenario 2.1"]
    base --> s31["Scenario 3.1"]
    base --> s41["Scenario 4.1"]
    s11 --> s12["Scenario 1.2"]
    s21 --> s22["Scenario 2.2"]
    s31 --> s32["Scenario 3.2"]
    s41 --> s42["Scenario 4.2"]
```

Each second-stage run starts from the first-stage adapter of the same variant and the same epoch, and trains for that same number of epochs. For example, Model16 (Scenario 2.2, epoch 1) starts from Model11 (Scenario 2.1, epoch 1), and Model20 (Scenario 2.2, epoch 5) starts from Model15 (Scenario 2.1, epoch 5). Set the parent adapter with `lora_model_dir`. The second stage uses the same learning rate as the first.

The table above follows the paper. The published model cards for Scenarios 1.2 and 3.2 indicate that those adapters also used replay; see [Differences between the paper and archived artifacts](#differences-between-the-paper-and-archived-artifacts).

### Running a training job

The original Axolotl YAML files for this study are not included in this repository. Create one YAML file per run using the fixed hyperparameters above and the scenario and epoch settings from the tables. Use a separate `output_dir` for each run, and use your own `hub_model_id` if you upload the resulting adapters.

```bash
# Stage 1: create and run the configuration for a single-task model
accelerate launch -m axolotl.cli.train <stage1-config>.yml

# Stage 2: run after setting lora_model_dir to the matching Stage 1 adapter
accelerate launch -m axolotl.cli.train <stage2-config>.yml
```

Replace the placeholders with your configuration filenames. The YAML files in the [earlier repository](https://github.com/ahmedgebaly/SQuAD_SciQ_QLoRA_Paper/tree/main/Scripts/02.Fine-tuning) show the Axolotl file format, but their base model and hyperparameters differ from this study.

If you retrain the models, update `peft_model_id` in the generation notebooks, or the `SCENARIOS` mapping in the human-evaluation notebook and script, to point to your adapters.

### Model index

The identifiers below follow [Models.xlsx](Models.xlsx). In `Models.xlsx`, use the `Name` column: its `No.` column skips Model22 and is offset afterward. All 40 adapters are published under the Hugging Face account `ahmedelgebaly`.

| Paper model | Scenario | Epoch | Descriptive name | Hugging Face model | Parent adapter |
|---|---|---:|---|---|---|
| Model_Base | 0.0 | 0 | Model_Base | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | — |
| Model1 | 1.1 | 1 | SQuAD-V1-E1 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e1) | — |
| Model2 | 1.1 | 2 | SQuAD-V1-E2 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e2) | — |
| Model3 | 1.1 | 3 | SQuAD-V1-E3 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e3) | — |
| Model4 | 1.1 | 4 | SQuAD-V1-E4 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e4) | — |
| Model5 | 1.1 | 5 | SQuAD-V1-E5 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e5) | — |
| Model6 | 1.2 | 1 | SQuAD-then-SciQ-V1-E1 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e1) | Model1 |
| Model7 | 1.2 | 2 | SQuAD-then-SciQ-V1-E2 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e2) | Model2 |
| Model8 | 1.2 | 3 | SQuAD-then-SciQ-V1-E3 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e3) | Model3 |
| Model9 | 1.2 | 4 | SQuAD-then-SciQ-V1-E4 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e4) | Model4 |
| Model10 | 1.2 | 5 | SQuAD-then-SciQ-V1-E5 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e5) | Model5 |
| Model11 | 2.1 | 1 | SQuAD-V2-E1 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e1) | — |
| Model12 | 2.1 | 2 | SQuAD-V2-E2 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e2) | — |
| Model13 | 2.1 | 3 | SQuAD-V2-E3 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e3) | — |
| Model14 | 2.1 | 4 | SQuAD-V2-E4 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e4) | — |
| Model15 | 2.1 | 5 | SQuAD-V2-E5 | [Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e5) | — |
| Model16 | 2.2 | 1 | SQuAD-then-SciQ-V2-E1 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e1) | Model11 |
| Model17 | 2.2 | 2 | SQuAD-then-SciQ-V2-E2 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e2) | Model12 |
| Model18 | 2.2 | 3 | SQuAD-then-SciQ-V2-E3 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e3) | Model13 |
| Model19 | 2.2 | 4 | SQuAD-then-SciQ-V2-E4 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e4) | Model14 |
| Model20 | 2.2 | 5 | SQuAD-then-SciQ-V2-E5 | [Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e5) | Model15 |
| Model21 | 3.1 | 1 | SciQ-V1-E1 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e1) | — |
| Model22 | 3.1 | 2 | SciQ-V1-E2 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e2) | — |
| Model23 | 3.1 | 3 | SciQ-V1-E3 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e3) | — |
| Model24 | 3.1 | 4 | SciQ-V1-E4 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e4) | — |
| Model25 | 3.1 | 5 | SciQ-V1-E5 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e5) | — |
| Model26 | 3.2 | 1 | SciQ-then-SQuAD-V1-E1 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e1) | Model21 |
| Model27 | 3.2 | 2 | SciQ-then-SQuAD-V1-E2 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e2) | Model22 |
| Model28 | 3.2 | 3 | SciQ-then-SQuAD-V1-E3 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e3) | Model23 |
| Model29 | 3.2 | 4 | SciQ-then-SQuAD-V1-E4 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e4) | Model24 |
| Model30 | 3.2 | 5 | SciQ-then-SQuAD-V1-E5 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e5) | Model25 |
| Model31 | 4.1 | 1 | SciQ-V2-E1 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e1) | — |
| Model32 | 4.1 | 2 | SciQ-V2-E2 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e2) | — |
| Model33 | 4.1 | 3 | SciQ-V2-E3 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e3) | — |
| Model34 | 4.1 | 4 | SciQ-V2-E4 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e4) | — |
| Model35 | 4.1 | 5 | SciQ-V2-E5 | [Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e5) | — |
| Model36 | 4.2 | 1 | SciQ-then-SQuAD-V2-E1 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e1](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e1) | Model31 |
| Model37 | 4.2 | 2 | SciQ-then-SQuAD-V2-E2 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e2](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e2) | Model32 |
| Model38 | 4.2 | 3 | SciQ-then-SQuAD-V2-E3 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e3](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e3) | Model33 |
| Model39 | 4.2 | 4 | SciQ-then-SQuAD-V2-E4 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e4](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e4) | Model34 |
| Model40 | 4.2 | 5 | SciQ-then-SQuAD-V2-E5 | [Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e5](https://huggingface.co/ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e5) | Model35 |

To download all published adapters without generating questions:

```bash
python CallAllModels_AAST_Adapter_LOCAL.py --download-only --adapters-dir adapters
```

---

## Step 3 — Benchmark question generation

**Location:** `Scenario <X.Y>/01.CompineQuestions/AAST/` (82 notebooks)  
**Output:** `Scenario <X.Y>/02.GeneratedQuestions/` (82 JSON files)

Match files by scenario folder, numeric filename prefix, and evaluation dataset. The prefix is the epoch number for fine-tuned models and `1` for the baseline. `_SQUAD_DS_` and `_SCIQ_DS_` identify the evaluation dataset, which can differ from the training dataset.

| Scenario | Notebook filename suffix after `Llama_3_1_8B_Instruct_` |
|----------|----------------------------------------------------------|
| 0.0 | `Base` |
| 1.1 | `SQuAD_QLoRA_e<epoch>` |
| 1.2 | `Seq_SQuAD_Sciq_V1_QLoRA_e<epoch>` |
| 2.1 | `SQuAD_V2_QLoRA_e<epoch>` |
| 2.2 | `Seq_SQuAD_Sciq_V2_QLoRA_e<epoch>` |
| 3.1 | `Sciq_QLoRA_e<epoch>` |
| 3.2 | `Seq_Sciq_SQuAD_V1_QLoRA_e<epoch>` |
| 4.1 | `Sciq_QLoRA_V2_e<epoch>` |
| 4.2 | `Seq_Sciq_SQuAD_V2_QLoRA_e<epoch>` |

### Procedure

1. Open the generation notebook for the chosen model and evaluation dataset in Google Colab with a GPU runtime.
2. Install the dependencies and log in to Hugging Face.
3. Load the `validation` split and group examples by the exact `input` passage:
   - **SQuAD:** References are taken from the `question` field, giving **1,204** unique contexts.
   - **SciQ:** Empty passages are skipped. References are extracted from the first line of `output`, giving **887** unique contexts.
4. Check `peft_model_id` against the [model index](#model-index). Load the base model in 4-bit NF4 and attach the adapter:

   ```python
   bnb_config = BitsAndBytesConfig(
       load_in_4bit=True,
       bnb_4bit_compute_dtype=torch.float16,
       bnb_4bit_quant_type="nf4",
   )
   base_model = AutoModelForCausalLM.from_pretrained(
       "meta-llama/Llama-3.1-8B-Instruct",
       quantization_config=bnb_config,
       device_map="auto",
   )
   model = PeftModel.from_pretrained(base_model, peft_model_id)
   ```

   For Scenario 0.0, the baseline notebooks use the base model directly. They point `base_model_id` to a local Windows path; replace it with `meta-llama/Llama-3.1-8B-Instruct` or your own local copy.

5. Generate one question per context. The prompt places the input before the instruction:

   ```python
   prompt = f"### Input:\n{context}\n\n### Instruction:\n{instruction}\n\n### Output:\n"

   output = model.generate(
       **inputs,
       max_length=1024,
       temperature=0.7,
       top_p=0.9,
       do_sample=True,
       pad_token_id=tokenizer.pad_token_id,
   )
   ```

6. Extract the question stem:
   - Most SQuAD notebooks use `re.search(r"Q[:\-]?\s*(.+?)\s*A[:\-]", response, re.IGNORECASE | re.DOTALL)` and fall back to the first line.
   - SciQ notebooks, and the epoch-2 SQuAD notebooks of Scenarios 3.1–4.2, take the text after `Q:` and truncate it at an options or answer marker. If `Q:` is absent, they use the first line ending in `?`.
7. Save and download the JSON file, then place it in the corresponding `02.GeneratedQuestions/` folder. The generation loop skips contexts that raise an error, so check the number of saved records.

### Inference instructions in the archived notebooks

| Notebooks | Instruction |
|-----------|-------------|
| All 41 SciQ notebooks; epoch-2 SQuAD notebooks in Scenarios 3.1, 3.2, 4.1, and 4.2 | `Based on the provided input, create a relevant Question and answer` |
| Baseline SQuAD; SQuAD epochs 1, 2, and 4 in Scenarios 1.1–2.2; SQuAD epochs 1 and 4 in Scenarios 3.1–4.2 | `Based on the provided input create a Question and answer.` |
| SQuAD epochs 3 and 5 in all fine-tuned scenarios | `Based on the provided input, create a relevant question and its answer.` |

### Output schema

Each JSON file is a list of records:

```json
{
  "input": "<context text>",
  "questions": ["<reference question 1>", "<reference question 2>"],
  "generated_question": "<generated question stem>"
}
```

---

## Step 4 — Automated evaluation

Both evaluation stages can run directly on the archived files in `02.GeneratedQuestions/`. Upload or copy the matching JSON file to the path read by the notebook. Several SciQ evaluation notebooks read from `/content/...`; adjust these paths when running locally.

### 4a. Classic metrics

**Location:** `Scenario <X.Y>/03.Evaluate/` (82 notebooks)

Download the NLTK resources:

```python
import nltk

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
```

Run all cells. Every metric scores the generated question against the reference questions for the same context, then averages the context-level scores.

| Metric | Implementation | Multiple references |
|--------|----------------|---------------------|
| F1 | Harmonic mean of precision and recall over sets of lowercased NLTK word tokens | Maximum across references |
| ROUGE-1, ROUGE-2, ROUGE-L | `rouge_score.RougeScorer(..., use_stemmer=True)`, F-measure | Maximum across references, independently for each ROUGE variant |
| BLEU-1 to BLEU-4 | NLTK `sentence_bleu` on lowercased tokens, smoothing method 4 | All references passed together to `sentence_bleu` |
| METEOR | NLTK `meteor_score` on lowercased tokens | Called once per reference; average across references |

### 4b. BERTScore

**Location:** `Scenario <X.Y>/04.BERTScore/` (82 notebooks)

The notebooks remove records with an empty generated question or missing references, then compute BERTScore with `roberta-large`, `lang="en"`, and `batch_size=32`. Each generated question receives the best match among its references.

Each notebook writes:

- `bertscore_per_sample.csv`
- `bertscore_summary.csv`

Both raw and baseline-rescaled scores are computed. Record the **raw F1**, which matches the values in the aggregated workbook. The final notebook cell prints the rescaled F1. Rename or move the CSV files after each run because every BERTScore notebook uses the same output filenames.

### 4c. Aggregate results

Enter the ten metrics into the `LLAMA3.1 8B` sheet of [EVALUATION_AASTFineTune.xlsx](EVALUATION_AASTFineTune.xlsx), with one row per model and validation dataset (82 rows). The `ValidationDS` column is `SQUAD` or `SCIQ`.

Compute each model's cross-task average as the unweighted mean of its SQuAD and SciQ scores. Compute scenario averages across the five epochs of that scenario.

---

## Step 5 — Human evaluation

### Contexts

**Context 1 — Economics (Purchasing Power Parity)**

> Purchasing power parity (PPP) is an economic indicator that signifies the purchasing power of the currencies of various nations of the world against each other. It helps in comparing living standards between different countries and estimating economic productivity.

**Context 2 — History (Medieval India)**

> During the medieval period in India, Islamic rulers held significant power, leading to the blending of Indian and Islamic cultures, which can still be observed in the architecture and artwork created at that time. The country was governed and administered by notable rulers who made exceptional contributions in the fields of art, culture, literature, and architecture during this period.

### 5a. Generate candidate questions

Use either Colab or the local script. Both load the base model once, evaluate the baseline, and then attach each of the 40 adapters in turn.

**Google Colab:** Open [CallAllModels_AAST_Adapters_For_Human.ipynb](CallAllModels_AAST_Adapters_For_Human.ipynb), keep `NUM_QUESTIONS = 20`, and run all cells. Set `USE_DRIVE = True` to save outputs to Google Drive. The last cell downloads the outputs as a ZIP archive.

**Local:** Download the base model:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    local_dir="./Llama-3.1-8B-Instruct",
)
```

Then run:

```bash
python CallAllModels_AAST_Adapter_LOCAL.py --base-model-path ./Llama-3.1-8B-Instruct --adapters-dir adapters --output-dir outputs --num-questions 20
```

For each model and context, the code generates 20 candidates: 10 multiple-choice questions followed by 10 open-ended questions. It uses the same prompt template and decoding settings as the benchmark, with these instructions:

```text
Based on the provided input, create a relevant  MCQ   Question and answer
Based on the provided input, create a relevant    Question and answer
```

The exact instruction is constructed as:

```python
instruction = f"Based on the provided input, create a relevant {question_type}  Question and answer"
```

where `question_type` is `" MCQ "` or `" "`.

Both implementations skip existing output files. Use a new output directory to regenerate results. New outputs are written to `outputs/00_Base/` and `outputs/Scenario_<X.Y>/`.

The archived candidates are in [AAST_Adapters_Outputs_For_Human](AAST_Adapters_Outputs_For_Human/). The JSON files in [AAST_Adapters_Outputs_For_Human_10_Questions](AAST_Adapters_Outputs_For_Human_10_Questions/) are identical copies; the selected ten items are stored in that folder's Excel workbooks.

### 5b. Select and rate ten items

The archived instructions are in Arabic:

- [Evaluate_Economics_Context1.txt](AAST_Adapters_Outputs_For_Human_10_Questions/Evaluate_Economics_Context1.txt)
- [Evaluate_History_Context2.txt](AAST_Adapters_Outputs_For_Human_10_Questions/Evaluate_History_Context2.txt)

They ask the evaluator to select exactly ten questions from each candidate file, favoring high-quality and diverse questions across both formats. They exclude highly similar questions, out-of-context or truncated outputs, non-question outputs, and options that contradict the passage, and they ask for repeated text and damaged HTML to be cleaned up.

According to the paper, three evaluators independently rated every selected item from 1 to 5 on each of the following criteria:

| Criterion | Definition |
|-----------|------------|
| Fluency | Naturalness and readability of the question and answer |
| Clarity | Absence of ambiguity in the question |
| Conciseness | Economy of wording without excessive copying from the passage |
| Relevance | Direct alignment with the topic of the source passage |
| Consistency | Factual fidelity to the passage |
| Answerability | Whether the question can be answered strictly from the context |
| Answer Consistency | Agreement between the answer and the question |
| Coverage | Breadth of substantive concepts tested |
| Grammaticality | Syntactic correctness, punctuation, and formatting |
| Usefulness | Overall academic value for classroom exams or quizzes |

Sum the ten criteria and average across the three evaluators to obtain an item score $s_i$ between 10 and 50. This gives 41 models × 2 contexts × 10 items = **820 items**.

### 5c. Aggregate ratings

The archived ratings are under [AAST_Adapters_Outputs_For_Human_10_Questions/all_82_excel_files](AAST_Adapters_Outputs_For_Human_10_Questions/all_82_excel_files/):

| File | Contents |
|------|----------|
| `Scenario_<X.Y>/<model>-context<N>.xlsx` | 82 individual rating workbooks, one per model and context (`N` = 1 or 2) |
| `Context1_Totals_All_Models.xlsx` | Context 1 ratings, one sheet per model |
| `Context2_Totals_All_Models.xlsx` | Context 2 ratings, one sheet per model |
| `Per_Context_Model_Evaluation_Metrics.xlsx` | Composite metrics in `Context1_Metrics` and `Context2_Metrics` |
| `EVALUATION_AASTFineTune.xlsx` | Additional copy of the automated evaluation workbook |

To rebuild the combined workbooks, copy each model's ratings into a sheet named `Model_Base` or `Model1` through `Model40`, keeping the columns `No`, `Question`, `Answer`, the ten criteria, and `Total /50`.

Open [diagrams/Human_Evaluations.ipynb](diagrams/Human_Evaluations.ipynb) and upload the two `Context*_Totals_All_Models.xlsx` files. The notebook excludes summary rows and computes, for each model and context:

$$
\mu = \frac{1}{N}\sum_{i=1}^{N}s_i, \qquad
\sigma = \sqrt{\frac{1}{N-1}\sum_{i=1}^{N}(s_i-\mu)^2}
$$

$$
\text{Penalized\_Score} = \mu - \sigma
$$

$$
\text{Diversity\_Adjusted\_Score} = (\mu - \sigma)\times\frac{U}{N}
$$

Here $N = 10$, and $U$ is the number of distinct values in the `Question` column after stripping whitespace and converting to lowercase. The notebook also records the minimum score, the percentage of perfect scores (50), the failure rate (scores below 45), the gain over the baseline, and the weakest criterion. It exports `Per_Context_Model_Evaluation_Metrics.xlsx`, sorted by diversity-adjusted score.

---

## Step 6 — Figures and correlations

Place the listed input workbook in the notebook's working directory, such as `/content/` in Google Colab. `Human_Evaluation_Diagrams_.ipynb` also prompts for an upload.

| Paper output | Source | Input |
|--------------|--------|-------|
| Figure 1 — Study architecture | [diagrams/ablation_study_architecture.ipynb](diagrams/ablation_study_architecture.ipynb) | None |
| Figure 2 — Strategies versus baseline | [diagrams/fig2_strategy_vs_baseline.ipynb](diagrams/fig2_strategy_vs_baseline.ipynb) | `EVALUATION_AASTFineTune.xlsx` |
| Figure 3 — Cross-task Pareto frontier | [diagrams/fig3_pareto_scatter.ipynb](diagrams/fig3_pareto_scatter.ipynb) | `EVALUATION_AASTFineTune.xlsx` |
| Figure 4 — Curriculum order and replay | [diagrams/fig4_curriculum_vs_replay.ipynb](diagrams/fig4_curriculum_vs_replay.ipynb) | `EVALUATION_AASTFineTune.xlsx` |
| Figure 5 — Epoch sensitivity | [diagrams/fig5_epoch_sensitivity.ipynb](diagrams/fig5_epoch_sensitivity.ipynb) | `EVALUATION_AASTFineTune.xlsx` |
| Figure 6 — LoRA rank ablation | [diagrams/fig6_lora_rank_ablation.ipynb](diagrams/fig6_lora_rank_ablation.ipynb) | `EVALUATION_AASTFineTune.xlsx` |
| Figure 7 — Top ten models versus baseline | [diagrams/Human_Evaluation_Diagrams_.ipynb](diagrams/Human_Evaluation_Diagrams_.ipynb), output `Fig1_Top10_vs_Base` | `Per_Context_Model_Evaluation_Metrics.xlsx` |
| Figure 8 — Quality versus consistency | Same notebook, output `Fig2_Quality_vs_Consistency` | `Per_Context_Model_Evaluation_Metrics.xlsx` |
| Figure 9 — Weakest criteria | Same notebook, output `Fig4_Weakest_Criteria_Distribution` | `Per_Context_Model_Evaluation_Metrics.xlsx` |
| Figure 10 — Human and automated correlations | [diagrams/Human_vs_Auto_Analysis_Package.zip](diagrams/Human_vs_Auto_Analysis_Package.zip), `Fig5_Human_vs_Auto_Heatmap` | Archived figure and correlation workbook |
| Figure 11 — Cross-context rank stability | [diagrams/Fig6_Cross_Context_Rank_Stability.ipynb](diagrams/Fig6_Cross_Context_Rank_Stability.ipynb) | `Per_Context_Model_Evaluation_Metrics.xlsx` |

Two notebooks have `fig6` in their filenames; use the table above to match them to the paper. [diagrams/Springer_Paper_Figures.zip](diagrams/Springer_Paper_Figures.zip) contains exported human-evaluation figures, including an additional cross-context plot.

### Recompute correlations

`Human_vs_Auto_Full_Analysis.xlsx` inside `diagrams/Human_vs_Auto_Analysis_Package.zip` stores the archived correlations in `Corr_Overall_Avg`, `Corr_SQUAD`, and `Corr_SCIQ`, along with the scenario summary in `Scenario_Summary`. The repository does not include a separate notebook for this calculation. The following script reproduces all 150 archived Spearman correlations:

```python
import pandas as pd
from scipy.stats import spearmanr

auto = pd.read_excel("EVALUATION_AASTFineTune.xlsx", sheet_name="LLAMA3.1 8B")
auto = auto.dropna(subset=["Name"]).rename(
    columns={"BERTScore/ roberta-large": "BERTScore"}
)
human_path = "Per_Context_Model_Evaluation_Metrics.xlsx"
c1 = pd.read_excel(human_path, sheet_name="Context1_Metrics").set_index("Model")
c2 = pd.read_excel(human_path, sheet_name="Context2_Metrics").set_index("Model")
c2 = c2.loc[c1.index]

metrics = [
    "METEOR", "ROUGE 1", "ROUGE 2", "ROUGE L", "F1",
    "BLEU 1", "BLEU 2", "BLEU 3", "BLEU 4", "BERTScore",
]
squad = auto[auto["ValidationDS"] == "SQUAD"].set_index("Name").loc[c1.index, metrics]
sciq = auto[auto["ValidationDS"] == "SCIQ"].set_index("Name").loc[c1.index, metrics]

human = {
    "Human_Avg": (c1["Student_Avg_per_Q"] + c2["Student_Avg_per_Q"]) / 2,
    "Human_Penalized": (c1["Penalized_Score"] + c2["Penalized_Score"]) / 2,
    "Human_DivAdj": (c1["Diversity_Adjusted_Score"] + c2["Diversity_Adjusted_Score"]) / 2,
    "Human_C1_DivAdj": c1["Diversity_Adjusted_Score"],
    "Human_C2_DivAdj": c2["Diversity_Adjusted_Score"],
}

rows = []
for dataset, values in {
    "Avg(SQUAD+SCIQ)": (squad + sciq) / 2,
    "SQUAD": squad,
    "SCIQ": sciq,
}.items():
    for human_name, human_values in human.items():
        for metric in metrics:
            rho, p = spearmanr(values[metric], human_values)
            rows.append({
                "ValidationDS": dataset,
                "Human_Metric": human_name,
                "Auto_Metric": metric,
                "Spearman_rho": rho,
                "Spearman_p": p,
            })

pd.DataFrame(rows).to_csv("human_auto_correlations.csv", index=False)
```

For cross-context stability, align the two human-evaluation sheets by model and apply `scipy.stats.spearmanr` and `scipy.stats.kendalltau` to `Student_Avg_per_Q`, `Penalized_Score`, and `Diversity_Adjusted_Score`.

---

## Expected results

Automated results from Table 5 of the paper:

| Model | SQuAD F1 | SciQ F1 | Average F1 | SQuAD ROUGE-L | SciQ ROUGE-L | Average BERTScore |
|-------|---------:|--------:|-----------:|--------------:|-------------:|------------------:|
| Model_Base | 0.4742 | 0.3734 | 0.4238 | 0.4051 | 0.2775 | 0.9021 |
| Model1 | 0.5313 | 0.4450 | 0.4882 | 0.4532 | 0.3396 | 0.9124 |
| Model33 | 0.4089 | 0.5678 | 0.4884 | 0.3249 | 0.4780 | 0.9010 |
| Model6 | 0.5222 | 0.5306 | 0.5264 | 0.4418 | 0.4350 | 0.9173 |
| Model16 | 0.5231 | 0.5331 | 0.5281 | 0.4469 | 0.4397 | 0.9175 |
| Model40 | 0.5299 | 0.4656 | 0.4978 | 0.4518 | 0.3637 | 0.9136 |

Additional reference values:

- **Human evaluation:** Model_Base scores 47.50/50 overall (48.90 in Context 1 and 46.10 in Context 2). Scenario 2.2 has the highest raw human average (49.59), and Scenario 4.2 has the highest diversity-adjusted average (47.42).
- **Human–automated correlation:** Across both datasets, METEOR has Spearman ρ = 0.621 and BERTScore has ρ = 0.497 against the penalized human score. METEOR against the diversity-adjusted score is ρ = 0.336.
- **Cross-context stability:** Spearman ρ between the two contexts is 0.403 for mean scores, 0.441 for penalized scores, and −0.127 for diversity-adjusted scores.

---

## Differences between the paper and archived artifacts

- **Replay in Scenarios 1.2 and 3.2:** The paper describes both scenarios as having 0% replay. [Models.txt](Models.txt) labels all four sequential collections as 10% replay. The Hugging Face cards for all five Scenario 1.2 adapters state that they were trained on `ahmedelgebaly/Seq_SQuAD_then_SciQ_Alpaca`, the same 12,846-row replay mixture listed for Scenario 2.2; both scenarios report 294 training steps at epoch 1. The Scenario 3.2 and 4.2 cards both name `seq_sciq_then_squad.jsonl` as the training file and report 2,790 steps at epoch 1. The paper's main description is retained in Step 2; the published adapters' cards indicate replay for these V1 sequential runs.
- **Adapter identifiers in two generation notebooks:** Check these notebooks before regenerating questions:
  - [Scenario 2.2, epoch 5, SQuAD](Scenario%202.2/01.CompineQuestions/AAST/5_AAST_Compine_QuestionsSameContext_SQUAD_DS_Llama_3_1_8B_Instruct_Seq_SQuAD_Sciq_V2_QLoRA_e5.ipynb) loads `ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e5` (Model10). The scenario corresponds to Model20, `ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e5`.
  - [Scenario 3.1, epoch 1, SciQ](Scenario%203.1/01.CompineQuestions/AAST/1_AAST_Compine_QuestionsSameContext_SCIQ_DS_Llama_3_1_8B_Instruct_Sciq_QLoRA_e1.ipynb) loads `ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e1` (Model1). The scenario corresponds to Model21, `ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e1`.
- **Epoch-2 SQuAD generation:** The SQuAD notebooks for epoch 2 of Scenarios 1.1, 1.2, 2.1, and 2.2 (Model2, Model7, Model12, Model17) use `max_length=512`, `top_k=50`, and `repetition_penalty=1.2`. The paper specifies `max_length=1024`. Each of these four archived JSON files contains 1,196 records; the other 37 SQuAD files contain 1,204. All 41 SciQ files contain 887.
- **Inference prompts:** The archived notebooks use several instruction wordings, listed in Step 3.
- **Additional filename variations:** The Scenario 2.2, epoch-2 SQuAD generation notebook and its JSON output use `Seq_SQuAD_Sci_V2`; its evaluation notebooks are named with `Seq_SQuAD_Sciq_V2` but read the `Seq_SQuAD_Sci_V2` JSON file. The Scenario 2.2, epoch-5 SQuAD JSON output is named with `Seq_SQuAD_Sciq_V1`, consistent with the adapter loaded by that notebook. In Scenario 4.1, generation notebooks use `Sciq_QLoRA_V2`, while the JSON and evaluation files use lowercase `v2`.
- **Filename mismatch:** The Scenario 1.2, epoch-2 SQuAD generation notebook writes `2_AAST_Compine_QuestionsSameContext_SQUAD_DS_Llama_3_1_8B_Instruct_Seq_SQuAD_Sci_V1_QLoRA_e2.json`. The archived JSON and both evaluation notebooks use `Seq_SQuAD_Sciq_V1` in that position. Rename the generated file before evaluating it.
- **Validation data in reverse-order training:** The model cards for Scenarios 3.2 and 4.2 describe training-time validation as SQuAD v1 validation (`squad_val.jsonl`). Their benchmark question-generation notebooks load `ahmedelgebaly/SQuad_2_Alpaca` and `ahmedelgebaly/SciQ_Alpaca`.
- **Human-evaluation items:** Section 3.3 of the paper describes ten question–answer items produced per model and context. The archived generation code produces 20 candidates per context, and the archived instructions select ten for rating. The paper also reports repeated questions for some models, such as Model5 in Context 1, although the archived selection instructions ask evaluators to exclude duplicates.

---

## Reproduction checklist

- [ ] SQuAD and SciQ datasets loaded, and replay datasets prepared
- [ ] Stage 1 adapters trained or downloaded (Scenarios 1.1, 2.1, 3.1, 4.1)
- [ ] Stage 2 adapters trained from matching parent adapters or downloaded (Scenarios 1.2, 2.2, 3.2, 4.2)
- [ ] 82 benchmark JSON files generated or taken from the archive
- [ ] Classic metrics and raw BERTScore F1 computed for all 82 files
- [ ] Automated results collected in `EVALUATION_AASTFineTune.xlsx`
- [ ] Human-evaluation candidates generated, selected, and rated
- [ ] Human composite metrics exported to `Per_Context_Model_Evaluation_Metrics.xlsx`
- [ ] Figures and correlations rebuilt and compared with the paper

---

## Known limitations

- **Original training configurations:** The original Axolotl YAML files and the original replay-preparation script are not archived in this repository.
- **Environment versions:** Dependencies are unpinned, and the recorded versions cover only some packages.
- **Network access:** Downloading the base model, datasets, adapters, and BERTScore model requires internet access.
- **Randomness:** Training used a single seed (42). Generation uses stochastic sampling without a fixed decoding seed, so newly generated questions and their scores can differ. Scoring the archived JSON files avoids this generation variability.
- **Human ratings:** The archived workbooks contain the ratings used for analysis; separate ratings from each of the three evaluators are not included. The paper reports no formal inter-annotator agreement.
- **Manual aggregation:** Automated metric values and individual human rating workbooks are compiled into summary workbooks without an archived aggregation script.
