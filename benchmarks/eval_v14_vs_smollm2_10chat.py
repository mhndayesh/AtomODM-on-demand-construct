"""
eval_v14_vs_smollm2_10chat.py
=============================
Concurrent 2-GPU 10-Prompt Everyday Chat Duel (NO Code):
  - GPU 0: HuggingFaceTB/SmolLM2-360M-Instruct (724 MB dense BF16, 4T tokens)
  - GPU 1: ODM V14 Standalone Pure-BF16 (169.6 MB standalone, 500M tokens, ZERO Teacher, 0.84 GiB VRAM)
Both use identical chat template & mild sampling (temp=0.6, top_p=0.9, rep_penalty=1.15).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
CKPT = REPO / "checkpoints" / "v14_standalone_pretrain" / "v14_standalone_500m_chat_sft_best.pt"

PROMPTS = [
    "Hi! Who are you and what can you help me with today?",
    "What is the capital of France, and what is it famous for?",
    "Give me 3 quick tips for getting better sleep at night.",
    "Explain why the sky looks blue during the day in simple words.",
    "I have eggs, tomatoes, and cheese in my fridge. What quick breakfast can I make?",
    "What is the difference between a fruit and a vegetable?",
    "Write a short, polite message to my boss saying I am sick and need the day off.",
    "Why do we have four seasons in a year?",
    "Suggest 3 fun weekend hobbies that don't cost a lot of money.",
    "Tell me a short 3-sentence bedtime story about a brave little cat.",
]


def sample_next_token(logits, seen_ids, temp=0.6, top_p=0.9, rep_penalty=1.15):
    import torch
    import torch.nn.functional as F

    l = logits.float().clone()
    if rep_penalty != 1.0 and len(seen_ids) > 0:
        uniq = list(set(seen_ids))
        vals = l[uniq]
        l[uniq] = torch.where(vals < 0, vals * rep_penalty, vals / rep_penalty)
    l = l / max(temp, 1e-5)
    probs = F.softmax(l, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_probs, dim=-1)
    mask = cdf > top_p
    mask[..., 1:] = mask[..., :-1].clone()
    mask[..., 0] = False
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    pick = torch.multinomial(sorted_probs, 1)
    return int(sorted_idx[pick].item())


def run_hf_worker(out_path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.bfloat16).to(device).eval()

    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in PROMPTS]
    enc = tok(chats, return_tensors="pt", padding=True).to(device)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(
            **enc,
            max_new_tokens=110,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tok.eos_token_id,
        )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    in_len = enc.input_ids.shape[1]
    answers = []
    tot_tok = 0
    for i in range(len(PROMPTS)):
        gen_ids = out[i, in_len:]
        tot_tok += int((gen_ids != tok.eos_token_id).sum().item())
        answers.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
    vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    res = {"model": "SmolLM2-360M-Instruct (724 MB dense BF16, 4T tokens)", "tok_s": round(tot_tok / max(dt, 1e-6), 1), "vram_gib": vram, "answers": answers}
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GPU 0 | HF SmolLM2-360M] Done in {dt:.1f}s ({res['tok_s']} tok/s) | VRAM={vram} GiB", flush=True)


def run_v14_worker(ckpt_path: Path, out_path: Path):
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "training"))
    from atom_odc import V14HipGraphGenerator, V14StandaloneLM

    device = torch.device("cuda")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")

    m = V14StandaloneLM.load_standalone_bf16(ckpt_path, device, inference_bf16=True)
    torch.cuda.reset_peak_memory_stats(0)
    gen = V14HipGraphGenerator(m, batch_size=1, max_seq_len=384)

    answers = []
    token_counts = []
    tot_tok = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for p in PROMPTS:
            ans, n_tok = gen.chat(tok, p, max_new_tokens=128, temperature=0.6, top_p=0.9, repetition_penalty=1.15)
            tot_tok += n_tok
            token_counts.append(n_tok)
            answers.append(ans)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    res = {
        "model": f"ODM V14 Standalone ({ckpt_path.name}, 169.6 MB pure BF16, ZERO Teacher)",
        "tok_s": round(tot_tok / max(dt, 1e-6), 1),
        "vram_gib": vram,
        "token_counts": token_counts,
        "answers": answers,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GPU 1 | V14 Standalone 169.6MB] Done in {dt:.1f}s ({res['tok_s']} tok/s) | VRAM={vram} GiB | tok_counts={token_counts}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["hf", "v14"], default=None)
    ap.add_argument("--ckpt", type=str, default=str(CKPT))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--save", type=str, default=str(REPO / "v14_chat_sft_vs_smollm2_10chat_duel.json"))
    args = ap.parse_args()

    if args.worker == "hf":
        run_hf_worker(Path(args.out))
        return
    if args.worker == "v14":
        run_v14_worker(Path(args.ckpt), Path(args.out))
        return

    env0 = os.environ.copy(); env0["HIP_VISIBLE_DEVICES"] = "0"; env0["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env1 = os.environ.copy(); env1["HIP_VISIBLE_DEVICES"] = "1"; env1["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"

    out_hf = REPO / "_duel_hf.json"
    out_v14 = REPO / "_duel_v14.json"
    print("=== LAUNCHING CONCURRENT 2-GPU 10-PROMPT CHAT DUEL ===", flush=True)
    p0 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "hf", "--out", str(out_hf)], env=env0)
    p1 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "v14", "--ckpt", args.ckpt, "--out", str(out_v14)], env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Duel failed: rc0={rc0}, rc1={rc1}")

    hf = json.loads(out_hf.read_text(encoding="utf-8"))
    v14 = json.loads(out_v14.read_text(encoding="utf-8"))
    out_hf.unlink(missing_ok=True)
    out_v14.unlink(missing_ok=True)

    combined = {"prompts": PROMPTS, "hf_smollm2_360m": hf, "v14_standalone_chat_sft": v14}
    final_p = Path(args.save)
    final_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"Saved -> {final_p}", flush=True)


if __name__ == "__main__":
    main()
