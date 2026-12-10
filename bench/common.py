import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

WORK = Path(os.environ["KV_WORK"])
ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = WORK / "LongBench/LongBench"


def tokenizer():
    return AutoTokenizer.from_pretrained(WORK / "model", local_files_only=True)


def load_model():
    # cuDNN autotuning variable cache lengths can dominate short decode steps.
    torch.backends.cuda.enable_cudnn_sdp(False)
    return AutoModelForCausalLM.from_pretrained(
        WORK / "model",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda"},
        local_files_only=True,
    ).eval()


def prompt_ids(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prefill(model, ids, window=8):
    queries = []
    hooks = []

    def observe(attention, args, kwargs):
        hidden = kwargs["hidden_states"][:, -window:]
        q = attention.q_norm(
            attention.q_proj(hidden).view(1, hidden.size(1), -1, attention.head_dim)
        ).transpose(1, 2)
        cos, sin = (x[:, None, -window:] for x in kwargs["position_embeddings"])
        queries.append(q * cos + rotate_half(q) * sin)

    try:
        for layer in model.model.layers:
            hooks.append(
                layer.self_attn.register_forward_pre_hook(observe, with_kwargs=True)
            )
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    return (
        out.logits[:, -1].argmax(-1).item(),
        list(out.past_key_values.to_legacy_cache()),
        queries,
    )


def generate(model, kv, first, length, limit, stop):
    cache = DynamicCache.from_legacy_cache(kv)
    tokens = [first]
    for step in range(limit - 1):
        if tokens[-1] in stop:
            break
        position = torch.tensor([length + step], device="cuda")
        out = model(
            input_ids=torch.tensor([[tokens[-1]]], device="cuda"),
            past_key_values=cache,
            cache_position=position,
            position_ids=position[None],
            use_cache=True,
            attention_mask={"full_attention": None},
            logits_to_keep=1,
        )
        tokens.append(out.logits[:, -1].argmax(-1).item())
    return tokens
