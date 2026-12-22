"""
eval_v14_real_prompts.py
========================
Fast Real-Output Correctness Check (Correctness Over Similarity!)
Skips redundant warmstart, builds recipes straight from disk `.pt`, and generates
96 tokens per prompt in `on_the_spot_mode = True` (0 dense layers stored!).
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))
from bench_smollm2_v14_turbo import OUT_DIR, TurboScalarFuncGenBank

PROMPTS = [
    "Write a short Python function `is_palindrome(text)` that ignores spaces and case.",
    "A coffee shop sells small cups for $3 and large cups for $5. They sold 40 cups total and made $156. How many large cups did they sell? Show steps.",
    "Explain in 3 simple sentences why the sky looks blue during the day.",
    "Which is heavier: a pound of steel or a pound of feathers, and why?",
]


class FastOnTheSpotSmolLM2(nn.Module):
    def __init__(self, teacher: nn.Module, ckpt_path: Path, svd_rank: int, device: torch.device):
        super().__init__()
        self.num_layers = len(teacher.model.layers)
        self.model = copy.deepcopy(teacher)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for nm, p in self.model.named_parameters():
            if "norm" in nm:
                p.data = p.data.bfloat16()

        self.qkv_bank = TurboScalarFuncGenBank(self.num_layers, 1600, 960, 3, 8, 0).to(device)
        self.o_bank = TurboScalarFuncGenBank(self.num_layers, 960, 960, 3, 8, 0).to(device)
        self.gu_bank = TurboScalarFuncGenBank(self.num_layers, 5120, 960, 3, 8, svd_rank).to(device)
        self.dn_bank = TurboScalarFuncGenBank(self.num_layers, 960, 2560, 3, 8, svd_rank).to(device)

        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
        for nm, b in (("qkv", self.qkv_bank), ("o", self.o_bank), ("gu", self.gu_bank), ("dn", self.dn_bank)):
            for k, v in payload[nm].items():
                getattr(b, k).data.copy_(v.to(getattr(b, k).dtype))
        for nm, p in self.model.named_parameters():
            if nm in payload["norms"]:
                p.data.copy_(payload["norms"][nm].to(p.dtype))

        for l, lyr in enumerate(self.model.model.layers):
            att, mlp = lyr.self_attn, lyr.mlp
            att.q_proj = att.k_proj = att.v_proj = att.o_proj = nn.Identity()
            mlp.gate_proj = mlp.up_proj = mlp.down_proj = nn.Identity()
            self._patch_layer(lyr, l)

    def _patch_layer(self, lyr: nn.Module, l_idx: int):
        att, mlp, parent = lyr.self_attn, lyr.mlp, self

        def _attn_fwd(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
            B, L, _ = hidden_states.shape
            W_qkv = parent.qkv_bank.build_layer_bf16(l_idx)
            W_o = parent.o_bank.build_layer_bf16(l_idx)
            qkv = F.linear(hidden_states.to(torch.bfloat16), W_qkv)
            q = qkv[..., :960].view(B, L, 15, 64).transpose(1, 2)
            k = qkv[..., 960:1280].view(B, L, 5, 64).transpose(1, 2)
            v = qkv[..., 1280:1600].view(B, L, 5, 64).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})
            is_c = (L > 1) and (attention_mask is None)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=is_c, enable_gqa=True)
            a = a.transpose(1, 2).contiguous().view(B, L, 960)
            return F.linear(a.to(torch.bfloat16), W_o), None

        def _mlp_fwd(x):
            W_gu = parent.gu_bank.build_layer_bf16(l_idx)
            W_dn = parent.dn_bank.build_layer_bf16(l_idx)
            gu = F.linear(x.to(torch.bfloat16), W_gu)
            act = F.silu(gu[..., :2560]) * gu[..., 2560:]
            return F.linear(act.to(torch.bfloat16), W_dn)

        att.forward = _attn_fwd
        mlp.forward = _mlp_fwd


@torch.no_grad()
def gen_answers(model, tok, device, label: str, max_new_tokens: int = 96) -> list[str]:
    model.eval()
    outputs = []
    for i, p in enumerate(PROMPTS):
        t0 = time.perf_counter()
        chat = tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(chat, return_tensors="pt").input_ids.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        n_tok = int(out.shape[1] - ids.shape[1])
        dt = time.perf_counter() - t0
        print(f"  [{label}] P{i+1}: {n_tok} tok in {dt:.1f}s ({n_tok/max(dt,1e-6):.1f} tok/s)", flush=True)
        outputs.append(gen)
    return outputs


def main():
    device = torch.device("cuda")
    model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device).eval()

    results = {"prompts": PROMPTS}
    print("Generating TEACHER (630 MB)...", flush=True)
    results["teacher"] = gen_answers(teacher, tok, device, "TEACHER")

    for name, svd_r, ckpt_name in [
        ("v14_3_scalar_svd8_turbo_bf16", 8, "v14_3_scalar_svd8_turbo_bf16.pt"),
        ("v14_4_scalar_svd16_turbo_bf16", 16, "v14_4_scalar_svd16_turbo_bf16.pt"),
    ]:
        print(f"Generating {name}...", flush=True)
        wrap = FastOnTheSpotSmolLM2(teacher, OUT_DIR / ckpt_name, svd_r, device)
        results[name] = gen_answers(wrap.model, tok, device, name)
        del wrap
        torch.cuda.empty_cache()

    out_p = REPO / "v14_turbo_real_prompts.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
