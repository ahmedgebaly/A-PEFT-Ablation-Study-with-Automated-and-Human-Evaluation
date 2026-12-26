"""
Local Runner: Base Model + 40 QLoRA Adapters (8 scenarios x 5 epochs)

Loads a locally stored Llama-3.1-8B-Instruct base model once in 4-bit,
verifies/downloads any missing QLoRA adapters from Hugging Face into a local
directory, then generates 20 Q&A pairs (10 MCQ + 10 open-ended) per context
for the base model and each adapter.

Re-running the script skips any JSON output file that already exists.
"""

import argparse
import gc
import json
import logging
import os
import traceback

# =============================================================================
# Default Configuration (override here or via CLI arguments)
# =============================================================================
BASE_MODEL_PATH = r"./Llama-3.1-8B-Instruct"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
ADAPTERS_DIR = "adapters"
OUTPUT_DIR = "outputs"
NUM_QUESTIONS = 20
RUN_BASE = True

SCENARIOS = {
    "1.1": "ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-e{e}",
    "1.2": "ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-e{e}",
    "2.1": "ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-QLoRA-v2-e{e}",
    "2.2": "ahmedelgebaly/Llama-3.1-8B-Instruct-SQuAD-then-SciQ-QLoRA-v2-e{e}",
    "3.1": "ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-e{e}",
    "3.2": "ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-e{e}",
    "4.1": "ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-QLoRA-v2-e{e}",
    "4.2": "ahmedelgebaly/Llama-3.1-8B-Instruct-SciQ-then-SQuAD-QLoRA-v2-e{e}",
}
EPOCHS = [1, 2, 3, 4, 5]

context1 = """Purchasing power parity (PPP) is an economic indicator that signifies
the purchasing power of the currencies of various nations of the world against each other.
It helps in comparing living standards between different countries and estimating economic productivity."""

context2 = """During the medieval period in India, Islamic rulers held significant power, leading to
the blending of Indian and Islamic cultures, which can still be observed in the architecture and artwork created at that time.
The country was governed and administered by notable rulers who made exceptional contributions
in the fields of art, culture, literature, and architecture during this period."""

CONTEXTS = {1: context1, 2: context2}

ADAPTERS = [
    (scenario_id, e, pattern.format(e=e))
    for scenario_id, pattern in SCENARIOS.items()
    for e in EPOCHS
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run local Llama-3.1-8B-Instruct base model + 40 QLoRA adapters."
    )
    parser.add_argument(
        "--base-model-path",
        default=BASE_MODEL_PATH,
        help=f"Local folder containing the base model (default: {BASE_MODEL_PATH})",
    )
    parser.add_argument(
        "--hf-token",
        default=HF_TOKEN,
        help="Hugging Face token (defaults to HF_TOKEN environment variable)",
    )
    parser.add_argument(
        "--adapters-dir",
        default=ADAPTERS_DIR,
        help=f"Local directory to store/check downloaded adapters (default: {ADAPTERS_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Directory to save generated JSON files (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=NUM_QUESTIONS,
        help=f"Number of Q&A pairs per context (default: {NUM_QUESTIONS})",
    )
    parser.add_argument(
        "--skip-base",
        action="store_true",
        default=not RUN_BASE,
        help="Skip generating questions for the base model",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only verify/download missing adapters without loading the model or generating",
    )
    return parser.parse_args()


def ensure_adapters_downloaded(adapters, adapters_dir, hf_token):
    from huggingface_hub import login, snapshot_download

    token = hf_token.strip() if hf_token else None
    if token:
        login(token=token, add_to_git_credential=False)

    os.makedirs(adapters_dir, exist_ok=True)
    local_paths = {}
    failed_downloads = []
    already_present = 0
    downloaded = 0

    total = len(adapters)
    print(f"\nChecking {total} adapters in '{adapters_dir}'...")

    for idx, (scenario_id, e, adapter_id) in enumerate(adapters, start=1):
        adapter_name = os.path.basename(adapter_id)
        local_dir = os.path.join(adapters_dir, adapter_name)
        config_file = os.path.join(local_dir, "adapter_config.json")

        if os.path.isfile(config_file):
            already_present += 1
            local_paths[adapter_id] = local_dir
            print(f"[{idx}/{total}] Found locally: {adapter_name}")
            continue

        print(f"[{idx}/{total}] Downloading: {adapter_id} -> {local_dir}")
        try:
            snapshot_download(
                repo_id=adapter_id,
                local_dir=local_dir,
                token=token,
            )
            if not os.path.isfile(config_file):
                raise FileNotFoundError(
                    f"Download finished but adapter_config.json is missing in {local_dir}"
                )
            downloaded += 1
            local_paths[adapter_id] = local_dir
        except Exception as ex:
            print(f"Failed to download {adapter_id}: {ex}")
            traceback.print_exc()
            failed_downloads.append(adapter_id)

    print(
        f"\nAdapter check complete: {already_present} already local, "
        f"{downloaded} downloaded, {len(failed_downloads)} failed."
    )
    return local_paths, failed_downloads


def release_gpu_memory():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_question_And_Answer(context, question_type, model, tokenizer):
    import torch

    instruction = (
        f"Based on the provided input, create a relevant {question_type}  Question and answer"
    )
    prompt = f"### Input:\n{context}\n\n### Instruction:\n{instruction}\n\n### Output:\n"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=1024,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    response = decoded.split("### Output:\n")[-1].strip()
    return response


def generate_questions_for_model(model, tokenizer, context, num_questions, output_path):
    if os.path.exists(output_path):
        print(f"Skipping, already exists: {output_path}")
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    questions = []
    half = num_questions // 2

    for i in range(num_questions):
        question_type = " MCQ " if i < half else " "
        response = generate_question_And_Answer(context, question_type, model, tokenizer)
        full_qa = str(response).strip()
        questions.append(full_qa)

        print(f"Q{len(questions)}:")
        print(full_qa)
        print("-" * 40)

    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=4)
    os.replace(tmp_path, output_path)

    print(f"\nSaved {len(questions)} questions to {output_path}")
    return questions


def load_base_model(base_model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not os.path.isdir(base_model_path):
        raise FileNotFoundError(
            f"Base model folder not found: '{base_model_path}'. "
            "Pass the correct path via --base-model-path or edit BASE_MODEL_PATH."
        )

    print(f"\nLoading local base model from '{base_model_path}'...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        quantization_config=bnb_config,
        device_map="auto",
        local_files_only=True,
    )
    base_model.eval()
    print("Base model loaded successfully!")
    return base_model, tokenizer


def main():
    args = parse_args()
    logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)

    local_adapter_paths, failed_downloads = ensure_adapters_downloaded(
        ADAPTERS, args.adapters_dir, args.hf_token
    )

    if args.download_only:
        if failed_downloads:
            print("\nFailed downloads:")
            for adapter_id in failed_downloads:
                print(f"  - {adapter_id}")
        return

    from peft import PeftModel

    os.makedirs(args.output_dir, exist_ok=True)
    base_model, tokenizer = load_base_model(args.base_model_path)

    # 1. Base model generation
    if not args.skip_base:
        base_name = os.path.basename(os.path.normpath(args.base_model_path))
        for c, ctx in CONTEXTS.items():
            output_path = os.path.join(
                args.output_dir, "00_Base", f"{base_name}-context{c}.json"
            )
            print(f"\n=== Base model | context {c} ===")
            generate_questions_for_model(
                base_model, tokenizer, ctx, args.num_questions, output_path
            )
        release_gpu_memory()

    # 2. Adapter generation loop
    model = None
    current_adapter = None
    failed_runs = []
    total = len(ADAPTERS)

    for k, (scenario_id, e, adapter_id) in enumerate(ADAPTERS, start=1):
        adapter_name = os.path.basename(adapter_id)
        output_paths = {
            c: os.path.join(
                args.output_dir, f"Scenario_{scenario_id}", f"{adapter_name}-context{c}.json"
            )
            for c in CONTEXTS
        }
        print(f"\n[{k}/{total}] Scenario {scenario_id} e{e}: {adapter_id}")

        if all(os.path.exists(p) for p in output_paths.values()):
            print("All outputs already exist, skipping.")
            continue

        local_dir = local_adapter_paths.get(adapter_id)
        if not local_dir:
            print(f"Skipping {adapter_id}: adapter was not downloaded.")
            failed_runs.append(adapter_id)
            continue

        slot = f"s{scenario_id.replace('.', '_')}_e{e}"
        try:
            if model is None:
                model = PeftModel.from_pretrained(base_model, local_dir, adapter_name=slot)
            else:
                model.load_adapter(local_dir, adapter_name=slot)
            model.set_adapter(slot)
            if current_adapter is not None and current_adapter != slot:
                model.delete_adapter(current_adapter)
            current_adapter = slot
            model.eval()

            for c, ctx in CONTEXTS.items():
                print(f"\n=== {adapter_name} | context {c} ===")
                generate_questions_for_model(
                    model, tokenizer, ctx, args.num_questions, output_paths[c]
                )
        except Exception as ex:
            print(f"Failed: {adapter_id}: {ex}")
            traceback.print_exc()
            failed_runs.append(adapter_id)
            if model is not None and slot in model.peft_config and slot != current_adapter:
                try:
                    model.delete_adapter(slot)
                except Exception:
                    pass
        finally:
            release_gpu_memory()

    print(f"\nDone. {total - len(failed_runs)}/{total} adapters succeeded.")
    if failed_downloads:
        print("Failed downloads:")
        for a in failed_downloads:
            print(f"  - {a}")
    if failed_runs:
        print("Failed adapter runs (re-run the script to retry):")
        for a in failed_runs:
            print(f"  - {a}")


if __name__ == "__main__":
    main()
