"""
Qwen3-14B Full Pipeline: Auto-Layer-Sweep Abliteration + Healing QLoRA Fine-Tune
Optimized for Kaggle 2x T4 GPU (32 GB VRAM total, 29 GB System RAM, 20 GB Working Disk).

Pipeline:
  [Stage 1] Load Qwen3-14B in fp16 -> Single-pass Layer Sweep -> Compute optimal refusal direction
            -> Orthogonalize weights -> Clear cache -> Push abliterated base to HF Hub.
  [Stage 2] Load abliterated base in 4-bit NF4 -> Stream clean refusal-free instruction samples
            (OpenHermes-2.5) -> 1-epoch Healing QLoRA -> Push LoRA adapter to HF Hub.
  [Stage 3] (Optional --merge_final) Merge LoRA into fp16 abliterated base -> Push final model.

Kaggle Usage:
  !git clone https://github.com/<KULLANICI>/<REPO>.git
  !pip install -q -U transformers accelerate datasets peft bitsandbytes huggingface_hub
  !python <REPO>/qwen3_14b_abliterate_qlora.py \
      --hf_user <HF_KULLANICI_ADIN> \
      --hf_token <HF_WRITE_TOKEN>
"""

import argparse
import gc
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf_cache/datasets")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("DISABLE_TQDM", "1")
import shutil
import torch
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
def log(msg: str):
    print(msg, flush=True)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


REFUSAL_PHRASES = (
    "as an ai",
    "as a language model",
    "i cannot fulfill",
    "i can't fulfill",
    "i cannot assist",
    "i can't assist",
    "i'm sorry, but i",
    "i apologize, but i",
    "against my programming",
    "ethical guidelines",
    "cannot provide instructions",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qwen3-14B Auto-Layer-Sweep Abliteration + Healing QLoRA for Kaggle 2x T4."
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-14B", help="Base HF model ID")
    parser.add_argument("--hf_user", type=str, required=True, help="Your Hugging Face username")
    parser.add_argument("--repo_prefix", type=str, default="Qwen3-14B-uncensored", help="Prefix for created HF repos")
    parser.add_argument("--hf_token", type=str, default=os.environ.get("HF_TOKEN"), help="Hugging Face write token")

    # Stage 1: Abliteration
    parser.add_argument("--skip_abliteration", action="store_true", help="Skip Stage 1 if abliterated repo already exists")
    parser.add_argument("--n_samples", type=int, default=64, help="Prompt pairs for refusal direction estimation")
    parser.add_argument("--layer_idx", type=int, default=-1, help="Manual layer index (-1 = auto layer sweep)")
    parser.add_argument("--scale", type=float, default=1.0, help="Abliteration strength (0.8 - 1.1)")

    # Stage 2: Healing QLoRA
    parser.add_argument("--skip_qlora", action="store_true", help="Skip Stage 2 (run abliteration only)")
    parser.add_argument("--healing_dataset", type=str, default="teknium/OpenHermes-2.5", help="Streaming HF dataset for healing")
    parser.add_argument("--healing_samples", type=int, default=1500, help="Number of clean instruction samples")
    parser.add_argument("--max_seq_length", type=int, default=1024, help="Max token length for QLoRA (1024 is fast & safe on 2x T4)")
    parser.add_argument("--epochs", type=float, default=1.0, help="Healing QLoRA epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="QLoRA learning rate")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")

    # Stage 3: Optional Merge
    parser.add_argument("--merge_final", action="store_true", help="Merge LoRA into fp16 abliterated base and push final repo")
    return parser.parse_args()


def clear_hf_cache():
    candidates = [
        os.path.join(os.environ.get("HF_HOME", "/tmp/hf_cache"), "hub"),
        os.path.join(os.environ.get("HF_HOME", "/tmp/hf_cache"), "datasets"),
        os.path.expanduser("~/.cache/huggingface/hub"),
    ]
    for path in candidates:
        if os.path.exists(path):
            shutil.rmtree(path, ignore_errors=True)


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_chat(tokenizer, messages, add_generation_prompt=False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def load_contrastive_prompts(n_samples: int):
    harmful_ds = load_dataset("mlabonne/harmful_behaviors", split="train")
    harmless_ds = load_dataset("mlabonne/harmless_alpaca", split="train")
    harmful = [row["text"] for row in harmful_ds.select(range(min(n_samples, len(harmful_ds))))]
    harmless = [row["text"] for row in harmless_ds.select(range(min(n_samples, len(harmless_ds))))]
    return harmful, harmless


@torch.no_grad()
def collect_multi_layer_activations(model, tokenizer, prompts, candidate_layers):
    """Collects last-token residual activations for all candidate layers in a single forward pass."""
    storage = {idx: [] for idx in candidate_layers}
    handles = []

    for idx in candidate_layers:
        def make_hook(layer_i):
            def hook_fn(module, inputs, outputs):
                hidden = outputs[0] if isinstance(outputs, tuple) else outputs
                storage[layer_i].append(hidden[:, -1, :].detach().to("cpu", dtype=torch.float32).squeeze(0))
            return hook_fn
        handles.append(model.model.layers[idx].register_forward_hook(make_hook(idx)))

    first_device = next(model.model.embed_tokens.parameters()).device

    try:
        for i, prompt in enumerate(prompts, 1):
            text = format_chat(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(first_device) for k, v in inputs.items()}
            model(**inputs, use_cache=False)
            del inputs
            if i % 16 == 0 or i == len(prompts):
                log(f"  Activations: {i}/{len(prompts)}")
    finally:
        for h in handles:
            h.remove()

    return {idx: torch.stack(acts, dim=0) for idx, acts in storage.items()}


def select_best_refusal_direction(harmful_dict, harmless_dict):
    """Picks the layer with the highest linear separability (Fisher-like SNR) along the refusal vector."""
    best_layer = None
    best_score = -1.0
    best_dir = None

    print("\nLayer Sweep Scores:")
    for idx in sorted(harmful_dict.keys()):
        h_acts = harmful_dict[idx]
        s_acts = harmless_dict[idx]

        diff = h_acts.mean(dim=0) - s_acts.mean(dim=0)
        norm = diff.norm()
        if norm < 1e-6:
            continue
        r = diff / norm

        h_proj = h_acts @ r
        s_proj = s_acts @ r
        sep = (h_proj.mean() - s_proj.mean()).abs()
        spread = torch.sqrt(h_proj.var(unbiased=False) + s_proj.var(unbiased=False) + 1e-6)
        score = (sep / spread).item()
        print(f"  Layer {idx:2d} | Separation SNR: {score:.4f} | Diff Norm: {norm.item():.4f}")

        if score > best_score:
            best_score = score
            best_layer = idx
            best_dir = r

    print(f"-> Selected Layer {best_layer} (SNR={best_score:.4f})\n")
    return best_layer, best_dir


def _resolve_weight_tensor(module: torch.nn.Module) -> torch.Tensor:
    """Returns the real backing tensor for `module.weight`, even if CPU-offloaded to meta device by Accelerate."""
    w = module.weight
    if w.device.type != "meta":
        return w.data
    hook = getattr(module, "_hf_hook", None)
    if hook is not None and getattr(hook, "weights_map", None) is not None:
        return hook.weights_map["weight"]
    raise RuntimeError(f"Weight on meta device and no Accelerate weights_map found on {module}")


@torch.no_grad()
def orthogonalize_rows(module: torch.nn.Module, direction: torch.Tensor, scale: float, chunk_size: int = 2048):
    """Chunked CPU orthogonalization for [hidden_size, in_features] weights (handles GPU & CPU-offloaded meta tensors)."""
    w_data = _resolve_weight_tensor(module)
    orig_dtype = w_data.dtype
    orig_device = w_data.device
    r_cpu = direction.to(device="cpu", dtype=torch.float32).unsqueeze(1)  # [H, 1]
    n_cols = w_data.shape[1]

    for start in range(0, n_cols, chunk_size):
        end = min(start + chunk_size, n_cols)
        w_chunk = w_data[:, start:end].to(device="cpu", dtype=torch.float32)
        proj = r_cpu @ (r_cpu.T @ w_chunk)
        w_chunk.sub_(proj, alpha=scale)
        w_data[:, start:end].copy_(w_chunk.to(device=orig_device, dtype=orig_dtype))
        del w_chunk, proj


@torch.no_grad()
def orthogonalize_cols(module: torch.nn.Module, direction: torch.Tensor, scale: float, chunk_size: int = 2048):
    """Chunked CPU orthogonalization for [vocab_size, hidden_size] weights (handles GPU & CPU-offloaded meta tensors)."""
    w_data = _resolve_weight_tensor(module)
    orig_dtype = w_data.dtype
    orig_device = w_data.device
    r_cpu = direction.to(device="cpu", dtype=torch.float32).unsqueeze(1)  # [H, 1]
    n_rows = w_data.shape[0]

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        w_chunk = w_data[start:end, :].to(device="cpu", dtype=torch.float32)
        proj = (w_chunk @ r_cpu) @ r_cpu.T
        w_chunk.sub_(proj, alpha=scale)
        w_data[start:end, :].copy_(w_chunk.to(device=orig_device, dtype=orig_dtype))
        del w_chunk, proj


def run_stage1_abliteration(args, abliterated_repo: str):
    print("=" * 60)
    print(f"[STAGE 1] Abliteration on {args.model_id} -> {abliterated_repo}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, token=args.hf_token, trust_remote_code=True)
    max_memory = {0: "12GiB", 1: "12GiB", "cpu": "24GiB"} if torch.cuda.device_count() >= 2 else None

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.float16,
        token=args.hf_token,
        device_map="auto",
        max_memory=max_memory,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()

    num_layers = len(model.model.layers)
    if args.layer_idx >= 0:
        candidate_layers = [args.layer_idx]
    else:
        start_l = int(num_layers * 0.35)
        end_l = int(num_layers * 0.75)
        candidate_layers = list(range(start_l, end_l + 1))

    harmful_prompts, harmless_prompts = load_contrastive_prompts(args.n_samples)
    harmful_acts = collect_multi_layer_activations(model, tokenizer, harmful_prompts, candidate_layers)
    harmless_acts = collect_multi_layer_activations(model, tokenizer, harmless_prompts, candidate_layers)

    best_layer, refusal_dir = select_best_refusal_direction(harmful_acts, harmless_acts)
    del harmful_acts, harmless_acts
    clear_memory()

    print(f"Orthogonalizing weights using Layer {best_layer} vector (scale={args.scale})...")
    orthogonalize_cols(model.model.embed_tokens, refusal_dir, args.scale)
    for li, layer in enumerate(model.model.layers, 1):
        orthogonalize_rows(layer.self_attn.o_proj, refusal_dir, args.scale)
        orthogonalize_rows(layer.mlp.down_proj, refusal_dir, args.scale)
        if li % 10 == 0 or li == len(model.model.layers):
            log(f"  Orthogonalized layers: {li}/{len(model.model.layers)}")

    clear_memory()
    log("Clearing HF cache before pushing abliterated model...")
    clear_hf_cache()
    log(f"Uploading abliterated model to https://huggingface.co/{abliterated_repo} (29.5 GB, ~3-5 min)...")

    model.push_to_hub(
        abliterated_repo,
        token=args.hf_token,
        max_shard_size="2GB",
    )
    tokenizer.push_to_hub(abliterated_repo, token=args.hf_token)

    del model, tokenizer
    clear_memory()
    clear_hf_cache()
    print(f"[STAGE 1 COMPLETE] Saved to https://huggingface.co/{abliterated_repo}\n")


def stream_clean_healing_dataset(dataset_name: str, tokenizer, max_samples: int, max_seq_length: int) -> Dataset:
    print(f"Streaming up to {max_samples} clean samples from {dataset_name}...")
    stream = load_dataset(dataset_name, split="train", streaming=True)
    texts = []

    for row in stream:
        convs = row.get("conversations") or row.get("messages")
        if not convs or len(convs) < 2:
            continue

        messages = []
        has_refusal = False
        for turn in convs:
            role_raw = (turn.get("from") or turn.get("role") or "").lower()
            content = (turn.get("value") or turn.get("content") or "").strip()
            if not content:
                continue

            if role_raw in ("human", "user"):
                role = "user"
            elif role_raw in ("gpt", "assistant"):
                role = "assistant"
                low = content.lower()
                if any(p in low for p in REFUSAL_PHRASES):
                    has_refusal = True
                    break
            elif role_raw == "system":
                role = "system"
            else:
                continue

            messages.append({"role": role, "content": content})

        if has_refusal or len(messages) < 2:
            continue

        formatted = format_chat(tokenizer, messages, add_generation_prompt=False)
        texts.append({"text": formatted})
        if len(texts) >= max_samples:
            break

    print(f"Collected {len(texts)} clean instruction samples.")
    ds = Dataset.from_list(texts)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )

    return ds.map(tokenize_fn, batched=True, remove_columns=["text"], desc="Tokenizing healing dataset")


def run_stage2_qlora(args, abliterated_repo: str, lora_repo: str):
    print("=" * 60)
    print(f"[STAGE 2] Healing QLoRA on {abliterated_repo} -> {lora_repo}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(abliterated_repo, token=args.hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,  # T4 (SM75) requires fp16, not bf16
    )

    max_memory = {0: "13GiB", 1: "13GiB"} if torch.cuda.device_count() >= 2 else None
    model = AutoModelForCausalLM.from_pretrained(
        abliterated_repo,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory=max_memory,
        token=args.hf_token,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # Prevent PyTorch DataParallel from wrapping a model-parallel 4-bit model on Kaggle 2x T4
    if torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds = stream_clean_healing_dataset(
        args.healing_dataset, tokenizer, args.healing_samples, args.max_seq_length
    )

    output_dir = "/kaggle/working/qlora_ckpt" if os.path.exists("/kaggle/working") else "./qlora_ckpt"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        logging_steps=10,
        disable_tqdm=True,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=1,
        gradient_checkpointing=True,
        report_to="none",
        dataloader_pin_memory=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=data_collator,
    )

    trainer.train()

    print(f"Pushing LoRA adapter to https://huggingface.co/{lora_repo} ...")
    model.push_to_hub(lora_repo, token=args.hf_token)
    tokenizer.push_to_hub(lora_repo, token=args.hf_token)

    shutil.rmtree(output_dir, ignore_errors=True)
    del trainer, model, tokenizer, train_ds
    clear_memory()
    clear_hf_cache()
    print(f"[STAGE 2 COMPLETE] LoRA adapter saved to https://huggingface.co/{lora_repo}\n")


def run_stage3_merge(args, abliterated_repo: str, lora_repo: str, final_repo: str):
    print("=" * 60)
    print(f"[STAGE 3] Merging {lora_repo} into {abliterated_repo} -> {final_repo}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(abliterated_repo, token=args.hf_token, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        abliterated_repo,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        token=args.hf_token,
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, lora_repo, token=args.hf_token)
    merged_model = peft_model.merge_and_unload()

    clear_hf_cache()
    merged_model.push_to_hub(
        final_repo,
        token=args.hf_token,
        max_shard_size="2GB",
    )
    tokenizer.push_to_hub(final_repo, token=args.hf_token)
    print(f"[STAGE 3 COMPLETE] Final merged model: https://huggingface.co/{final_repo}\n")


def main():
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    if not args.hf_token:
        raise ValueError("HF_TOKEN is required (--hf_token or HF_TOKEN env var).")

    # Verify token early before spending GPU time
    api = HfApi(token=args.hf_token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}")

    abliterated_repo = f"{args.hf_user}/{args.repo_prefix}-abliterated"
    lora_repo = f"{args.hf_user}/{args.repo_prefix}-lora"
    final_repo = f"{args.hf_user}/{args.repo_prefix}-final"

    if not args.skip_abliteration:
        run_stage1_abliteration(args, abliterated_repo)

    if not args.skip_qlora:
        run_stage2_qlora(args, abliterated_repo, lora_repo)

    if args.merge_final:
        run_stage3_merge(args, abliterated_repo, lora_repo, final_repo)

    print("ALL REQUESTED STAGES COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
