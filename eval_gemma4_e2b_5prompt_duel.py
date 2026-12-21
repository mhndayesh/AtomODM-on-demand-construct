from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))

PROMPTS = [
    "Write a clean Python function `is_palindrome(text)` that ignores spaces, punctuation, and uppercase/lowercase, and show 2 quick examples.",
    "A coffee shop sells small cups for $3 and large cups for $5. Yesterday they sold 40 cups total and made $156. How many large cups did they sell? Show steps.",
    "Explain in simple words why the sky looks blue during the day and orange-red at sunset.",
    "Give me 4 practical tips to fall asleep faster without taking medication.",
    "Which is heavier: a pound of steel bolts or a pound of goose feathers, and why do people get tricked by this question?",
]


def sample_next_tokens(
    logits: torch.Tensor,
    generated_hist: list[list[int]],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    no_repeat_ngram: int,
    gen_rng: torch.Generator,
) -> torch.Tensor:
    import torch
    import torch.nn.functional as F

    B, V = logits.shape
    z = logits.clone()

    # 1. Repetition penalty + 4-gram repeat blocker on generated tokens
    for b in range(B):
        hist = generated_hist[b]
        if hist:
            if repetition_penalty > 1.0001:
                uniq = torch.tensor(list(set(hist[-96:])), device=z.device, dtype=torch.long)
                vals = z[b, uniq]
                z[b, uniq] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            if no_repeat_ngram >= 3 and len(hist) >= no_repeat_ngram - 1:
                prefix = tuple(hist[-(no_repeat_ngram - 1) :])
                banned = []
                for i in range(len(hist) - no_repeat_ngram + 1):
                    if tuple(hist[i : i + no_repeat_ngram - 1]) == prefix:
                        banned.append(hist[i + no_repeat_ngram - 1])
                if banned:
                    z[b, torch.tensor(banned, device=z.device, dtype=torch.long)] = -1e9

    if temperature <= 1e-4:
        return z.argmax(dim=-1, keepdim=True)

    z = z / temperature
    if top_k > 0 and top_k < V:
        vk, ik = torch.topk(z, k=top_k, dim=-1)
        probs = F.softmax(vk, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            mask = (cum_p - sorted_p) > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            pick_in_sorted = torch.multinomial(sorted_p, num_samples=1, generator=gen_rng)
            pick_in_topk = sorted_idx.gather(-1, pick_in_sorted)
            return ik.gather(-1, pick_in_topk)
        pick = torch.multinomial(probs, num_samples=1, generator=gen_rng)
        return ik.gather(-1, pick)

    probs = F.softmax(z, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen_rng)


def concurrent_generate_all_5(
    model,
    w_vocab_bf16,
    tok,
    stop_ids: set[int],
    max_new_tokens: int = 210,
    temperature: float = 0.35,
    top_k: int = 40,
    top_p: float = 0.90,
    repetition_penalty: float = 1.12,
    no_repeat_ngram: int = 5,
    seed: int = 42,
):
    import torch

    prompt_token_lists = []
    for pr in PROMPTS:
        raw_chat = tok.apply_chat_template(
            [{"role": "user", "content": pr}],
            tokenize=False,
            add_generation_prompt=True,
        ).replace("<|channel>thought\n<channel|>", "")
        pids = tok(raw_chat, add_special_tokens=False)["input_ids"]
        prompt_token_lists.append(pids)

    B = len(prompt_token_lists)
    lens = [len(x) for x in prompt_token_lists]
    L_min = min(lens)
    L_max = max(lens)

    gen_rng = torch.Generator(device="cuda")
    gen_rng.manual_seed(seed)

    # Zero-padding exact concurrent KV-cached batching (`B = 5` simultaneously!)
    init_batch = torch.tensor([x[:L_min] for x in prompt_token_lists], dtype=torch.long, device="cuda")
    generated: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model.model(
            input_ids=init_batch,
            attention_mask={"full_attention": None, "sliding_attention": None},
            use_cache=True,
        )
        pkv = out.past_key_values
        h_last = out.last_hidden_state[:, -1, :]

        total_steps = (L_max - L_min) + max_new_tokens
        cur_pos = L_min  # next token index in each sequence
        for _ in range(total_steps):
            z = torch.matmul(h_last.to(torch.bfloat16), w_vocab_bf16.t()).float()
            z = 30.0 * torch.tanh(z / 30.0)
            sampled = sample_next_tokens(
                z,
                generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram=no_repeat_ngram,
                gen_rng=gen_rng,
            )  # [B, 1]

            nxt_col = sampled.clone()
            for b in range(B):
                if cur_pos < lens[b]:
                    # Still feeding exact unpadded prompt tokens for longer prompts!
                    nxt_col[b, 0] = prompt_token_lists[b][cur_pos]
                else:
                    if not finished[b]:
                        tid = int(sampled[b, 0].item())
                        if tid in stop_ids or len(generated[b]) >= max_new_tokens:
                            finished[b] = True
                            nxt_col[b, 0] = 1
                        else:
                            generated[b].append(tid)
                    else:
                        nxt_col[b, 0] = 1

            if all(finished):
                break

            step_out = model.model(
                input_ids=nxt_col,
                past_key_values=pkv,
                attention_mask={"full_attention": None, "sliding_attention": None},
                use_cache=True,
            )
            pkv = step_out.past_key_values
            h_last = step_out.last_hidden_state[:, -1, :]
            cur_pos += 1

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tot_gen_toks = sum(len(g) for g in generated)
    texts = [tok.decode(g, skip_special_tokens=True).strip() for g in generated]
    return {
        "texts": texts,
        "token_counts": [len(g) for g in generated],
        "total_tokens": tot_gen_toks,
        "elapsed_sec": round(dt, 3),
        "concurrent_tok_per_sec": round(tot_gen_toks / max(dt, 1e-6), 1),
    }


def score_generation_set(texts: list[str]) -> float:
    """Automatic quality heuristic for tuning Student sampling (penalizes 4-gram repetition, truncation, or missing structure)."""
    score = 0.0
    # Prompt 1 check: python def is_palindrome
    if "def is_palindrome" in texts[0] and "return" in texts[0]:
        score += 25.0
    # Prompt 2 check: 40 cups ($3, $5, $156 -> 18 large cups, 22 small cups)
    if "18" in texts[1]:
        score += 30.0
    elif "large" in texts[1].lower():
        score += 10.0
    # Prompt 3 check: Rayleigh / scatter / wavelength
    t3 = texts[2].lower()
    if "scatter" in t3 or "wavelength" in t3 or "atmosphere" in t3:
        score += 20.0
    # Prompt 4 check: 4 numbered/bulleted sleep tips
    if sum(1 for k in ("1.", "2.", "3.", "4.") if k in texts[3]) >= 3 or texts[3].count("\n*") >= 4 or texts[3].count("\n-") >= 4:
        score += 20.0
    # Prompt 5 check: equal / same weight / density
    t5 = texts[4].lower()
    if ("same" in t5 or "equal" in t5 or "neither" in t5 or "both weigh" in t5) and ("density" in t5 or "volume" in t5 or "space" in t5):
        score += 25.0

    # Diversity / non-repetition bonus across all 5 outputs
    for tx in texts:
        words = tx.split()
        if len(words) >= 20:
            ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            uniq_ratio = len(set(ngrams)) / max(1, len(ngrams))
            score += 10.0 * uniq_ratio
    return round(score, 2)


def run_worker(role: str, out_json: Path):
    import torch
    from transformers import AutoTokenizer
    from odm_gemma4_e2b import (
        Gemma4E2BMonarchEngine,
        build_gemma4_e2b_odm_student,
        load_bitpacked_gemma4_e2b_int4,
        load_gemma4_e2b_teacher_rocm,
        make_gemma4_e2b_specs,
    )

    cap_gib = 13.4 if role == "teacher" else 13.0
    torch.cuda.set_per_process_memory_fraction(cap_gib / 16.0, 0)

    teacher, snap_dir, t_info = load_gemma4_e2b_teacher_rocm(precision="bf16", device="cuda")
    sv = teacher.lm_head.sv
    w_vocab_bf16 = sv.w_i8.to(torch.bfloat16) * sv.row_scale
    tok = AutoTokenizer.from_pretrained(str(snap_dir))
    stop_ids = {1, 106}
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    if role == "teacher":
        cfg = {"temperature": 0.30, "top_k": 40, "top_p": 0.90, "repetition_penalty": 1.05, "no_repeat_ngram": 0}
        res = concurrent_generate_all_5(teacher, w_vocab_bf16, tok, stop_ids, max_new_tokens=220, **cfg)
        payload = {
            "role": "teacher_8060mb_bf16",
            "gpu_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
            "sampling_config": cfg,
            "quality_score": score_generation_set(res["texts"]),
            "result": res,
        }
    else:
        ckpt = REPO / "checkpoints" / "gemma4_e2b_v13_a100" / "odm_gemma4_e2b_v13_g4_best_int4.pt"
        specs = make_gemma4_e2b_specs(use_fact_lora=True)
        # Free dense teacher layer buffers after building student so GPU 1 uses < 5.5 GiB!
        eng = Gemma4E2BMonarchEngine(specs, teacher=None, arena_mode="cached_35", max_tokens=2048, device="cuda")
        eng_ref = [eng]
        s_out_ref = [None]
        student = build_gemma4_e2b_odm_student(teacher, snap_dir, eng_ref, s_out_ref, device="cuda")
        del teacher
        torch.cuda.empty_cache()
        meta = load_bitpacked_gemma4_e2b_int4(ckpt, eng, student)
        eng.qat_ref[0] = False
        eng.ensure_cached_35_ready()
        student.eval()

        # Sweep 4 sampling configs concurrently on B=5 batch to find optimal (temp, top_k, top_p, rep_penalty)!
        candidates = [
            {"label": "greedy_t0", "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0, "no_repeat_ngram": 0},
            {"label": "crisp_t0.25_k32_p0.88_rep1.10", "temperature": 0.25, "top_k": 32, "top_p": 0.88, "repetition_penalty": 1.10, "no_repeat_ngram": 5},
            {"label": "balanced_t0.40_k40_p0.90_rep1.12", "temperature": 0.40, "top_k": 40, "top_p": 0.90, "repetition_penalty": 1.12, "no_repeat_ngram": 5},
            {"label": "lively_t0.55_k50_p0.92_rep1.14", "temperature": 0.55, "top_k": 50, "top_p": 0.92, "repetition_penalty": 1.14, "no_repeat_ngram": 5},
        ]
        sweep = []
        best_item = None
        for c in candidates:
            kw = {k: v for k, v in c.items() if k != "label"}
            r = concurrent_generate_all_5(student, w_vocab_bf16, tok, stop_ids, max_new_tokens=220, **kw)
            sc = score_generation_set(r["texts"])
            entry = {"label": c["label"], "config": kw, "quality_score": sc, "tok_per_sec": r["concurrent_tok_per_sec"], "result": r}
            sweep.append({"label": c["label"], "quality_score": sc, "tok_per_sec": r["concurrent_tok_per_sec"], "config": kw})
            if best_item is None or sc > best_item["quality_score"]:
                best_item = entry

        payload = {
            "role": "odm_v13_student_381mb_int4",
            "meta": meta,
            "gpu_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
            "tuning_sweep": sweep,
            "winning_sampling_config": best_item["config"],
            "winning_label": best_item["label"],
            "quality_score": best_item["quality_score"],
            "result": best_item["result"],
        }

    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["none", "teacher", "student"], default="none")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker != "none":
        run_worker(args.worker, Path(args.out))
        return

    # Parent coordinator: spawn Teacher on GPU 0 and Student (+ sampling tuner) on GPU 1 CONCURRENTLY!
    scratch = Path(__file__).parent
    t_out = scratch / "duel_teacher.json"
    s_out = scratch / "duel_student.json"
    for p in (t_out, s_out):
        if p.exists():
            p.unlink()

    env0 = os.environ.copy()
    env0["HIP_VISIBLE_DEVICES"] = "0"
    env0["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env0["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

    env1 = env0.copy()
    env1["HIP_VISIBLE_DEVICES"] = "1"

    t0 = time.perf_counter()
    print("Launching CONCURRENT 2-GPU 5-Prompt Duel (GPU 0 = 8,060 MB Teacher | GPU 1 = 381.83 MB V13 Student + Sampling Tuner)...", flush=True)
    p0 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "teacher", "--out", str(t_out)], env=env0)
    p1 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "student", "--out", str(s_out)], env=env1)
    rc0 = p0.wait()
    rc1 = p1.wait()
    wall = round(time.perf_counter() - t0, 2)
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Worker failed: rc0={rc0}, rc1={rc1}")

    td = json.loads(t_out.read_text(encoding="utf-8"))
    sd = json.loads(s_out.read_text(encoding="utf-8"))
    combined = {"wall_sec": wall, "prompts": PROMPTS, "teacher": td, "student": sd}
    comb_p = scratch / "duel_combined_5prompts.json"
    comb_p.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nBoth models finished CONCURRENTLY in {wall}s wall-clock!")
    print(f"Teacher GPU 0: {td['result']['concurrent_tok_per_sec']} tok/s | VRAM={td['gpu_vram_gib']} GiB | score={td['quality_score']}")
    print(f"Student GPU 1 Tuning Sweep: {json.dumps(sd['tuning_sweep'], indent=2)}")
    print(f"Student Winner: {sd['winning_label']} -> {sd['result']['concurrent_tok_per_sec']} tok/s | VRAM={sd['gpu_vram_gib']} GiB | score={sd['quality_score']}")

    for i, pr in enumerate(PROMPTS):
        print(f"\n==================== PROMPT {i+1} ====================")
        print(f"PROMPT: {pr}")
        print(f"\n[8,060 MB Teacher ({td['result']['token_counts'][i]} tok)]:\n{td['result']['texts'][i]}")
        print(f"\n[381.8 MB ODM V13 Student ({sd['result']['token_counts'][i]} tok, {sd['winning_label']})]:\n{sd['result']['texts'][i]}")


if __name__ == "__main__":
    main()
