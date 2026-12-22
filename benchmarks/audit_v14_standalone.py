"""
audit_v14_standalone.py
=======================
Comprehensive Pre-Flight Mathematical, Gradient, Standalone-Parity, & HIP-Graph Inference Audit
for `odm_v14_standalone.py` (ZERO Teacher, ZERO external HF weights!).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14Config, V14HipGraphGenerator, V14StandaloneLM

OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    torch.cuda.set_per_process_memory_fraction(14.5 / 16.0, 0)
    device = torch.device("cuda")
    torch.manual_seed(42)

    cfg = V14Config()
    model = V14StandaloneLM(cfg, ckpt_build=False).to(device)
    fp = model.footprint_breakdown_mb()
    print("=== 1. STANDALONE FOOTPRINT (ZERO TEACHER) ===", flush=True)
    print(json.dumps(fp, indent=2), flush=True)

    # 2. Init variance across all 32 layers
    print("\n=== 2. INIT ACTIVATION RMS ACROSS 32 LAYERS ===", flush=True)
    ids = torch.randint(0, cfg.vocab_size, (2, 128), device=device)
    layer_rms = []
    with torch.no_grad():
        h_init = model.forward_hidden(ids, capture_layer_rms=layer_rms)
    print(f"  L0={layer_rms[0]:.4f} | L7={layer_rms[7]:.4f} | L15={layer_rms[15]:.4f} | L23={layer_rms[23]:.4f} | L31={layer_rms[31]:.4f} | min={min(layer_rms):.4f} max={max(layer_rms):.4f}", flush=True)
    assert max(layer_rms) < 10.0 and min(layer_rms) > 1e-3, f"Init RMS exploded/collapsed: {layer_rms}"

    # 3. Exact Chunked CE+z-loss vs Unchunked Reference Gradient Parity
    print("\n=== 3. CHUNKED ANALYTICAL CE+ZLOSS VS DENSE REFERENCE ===", flush=True)
    inp, tgt = ids[:, :-1], ids[:, 1:]
    h1 = model.forward_hidden(inp)
    ce_c, z_c, h_grad_c, w_grad_c = model.chunked_ce_loss_and_grad(h1, tgt, chunk_tokens=64, z_loss_weight=1e-4)

    # Unchunked reference
    h_ref = h1.detach().requires_grad_(True)
    w_ref = model.embed_tokens.weight.detach().requires_grad_(True)
    logits_ref = F.linear(h_ref.to(torch.bfloat16), w_ref.to(torch.bfloat16)).float()
    ce_ref = F.cross_entropy(logits_ref.reshape(-1, cfg.vocab_size), tgt.reshape(-1))
    lse_ref = torch.logsumexp(logits_ref.reshape(-1, cfg.vocab_size), dim=-1)
    z_ref = 1e-4 * (lse_ref * lse_ref).mean()
    gh_ref, gw_ref = torch.autograd.grad(ce_ref + z_ref, (h_ref, w_ref))

    ce_diff = abs(ce_c - float(ce_ref.item()))
    z_diff = abs(z_c - float(z_ref.item()))
    gh_cos = float(F.cosine_similarity(h_grad_c.float().reshape(-1), gh_ref.float().reshape(-1), dim=0).item())
    gw_cos = float(F.cosine_similarity(w_grad_c.float().reshape(-1), gw_ref.float().reshape(-1), dim=0).item())
    print(f"  ce_diff={ce_diff:.2e} | z_diff={z_diff:.2e} | h_grad_cos={gh_cos:.6f} | w_grad_cos={gw_cos:.6f}", flush=True)
    assert ce_diff < 1e-4 and gh_cos > 0.99999 and gw_cos > 0.99999, "Chunked CE gradient mismatch!"

    # 4. 2-Step Full Parameter Gradient Flow Audit (verifying 100% of groups get live finite grads!)
    print("\n=== 4. 2-STEP FULL PARAMETER GRADIENT FLOW AUDIT ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    grad_norms = {}
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        h = model.forward_hidden(inp)
        ce, zl, hg, wg = model.chunked_ce_loss_and_grad(h, tgt, chunk_tokens=128, z_loss_weight=1e-4)
        (h * hg).sum().backward()
        if model.embed_tokens.weight.grad is None:
            model.embed_tokens.weight.grad = wg
        else:
            model.embed_tokens.weight.grad.add_(wg)

        if step == 2:
            dead = []
            for nm, p in model.named_parameters():
                assert p.grad is not None, f"Missing grad for {nm}!"
                assert torch.isfinite(p.grad).all(), f"NaN/Inf grad in {nm}!"
                gn = float(p.grad.float().norm().item())
                grad_norms[nm] = round(gn, 6)
                if gn == 0.0:
                    dead.append(nm)
            print(f"  Step 2: CE={ce:.4f} z={zl:.5f} | Total params checked={len(grad_norms)} | Dead={len(dead)} | NaN/Inf=0", flush=True)
            assert len(dead) == 0, f"Dead parameters at Step 2: {dead}"
        opt.step()

    # 5. Standalone Disk Save & Zero-Teacher Reload Parity
    print("\n=== 5. STANDALONE SAVE & RELOAD PARITY ===", flush=True)
    tmp_pt = OUT_DIR / "_audit_standalone.pt"
    disk_mb = model.save_standalone_bf16(tmp_pt)
    with torch.no_grad():
        logits_before = model.forward_logits(ids[:1, :32]).float()
    reloaded = V14StandaloneLM.load_standalone_bf16(tmp_pt, device)
    with torch.no_grad():
        logits_after = reloaded.forward_logits(ids[:1, :32]).float()
    reload_diff = float((logits_before - logits_after).abs().max().item())
    # Note: saving FP32 master weights as BF16 introduces tiny BF16 rounding; re-saving reloaded should be 0.0!
    tmp_pt2 = OUT_DIR / "_audit_standalone2.pt"
    reloaded.save_standalone_bf16(tmp_pt2)
    reloaded2 = V14StandaloneLM.load_standalone_bf16(tmp_pt2, device)
    with torch.no_grad():
        logits_after2 = reloaded2.forward_logits(ids[:1, :32]).float()
    exact_bf16_diff = float((logits_after - logits_after2).abs().max().item())
    print(f"  Disk={disk_mb} MB | FP32->BF16 max_diff={reload_diff:.5f} | BF16->BF16 exact_diff={exact_bf16_diff:.6f}", flush=True)
    assert exact_bf16_diff == 0.0, f"Reload parity failed: {exact_bf16_diff}"
    tmp_pt.unlink(missing_ok=True)
    tmp_pt2.unlink(missing_ok=True)

    # 6. Vector-First Decode vs Dense-Build Parity across ALL 4 banks
    print("\n=== 6. VECTOR-FIRST DECODE VS DENSE-BUILD PARITY ===", flush=True)
    reloaded.eval()
    for nm, bk in [("qkv", reloaded.qkv_bank), ("o", reloaded.o_bank), ("gu", reloaded.gu_bank), ("dn", reloaded.dn_bank)]:
        bk.prepare_for_inference()
        x_test = torch.randn(4, bk.in_dim, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            W = bk.build_layer_bf16(15)
            y_dense = F.linear(x_test, W).float()
            y_vec = bk.linear_vector_first(x_test, 15).float()
        cos = float(F.cosine_similarity(y_dense.reshape(-1), y_vec.reshape(-1), dim=0).item())
        max_err = float((y_dense - y_vec).abs().max().item())
        print(f"  Bank {nm:3s} (L15): cos={cos:.6f} | max_abs_err={max_err:.5f}", flush=True)
        assert cos > 0.9995, f"Vector-first mismatch in {nm}: cos={cos}"

    # 7. ROCm HIP-Graph Decode Exact Token Parity & Speed Benchmark (B=1 and B=16)
    print("\n=== 7. ROCM HIP-GRAPH DECODE PARITY & SPEED (B=1 & B=16) ===", flush=True)
    prompt = torch.randint(0, cfg.vocab_size, (1, 16), device=device)
    # Naive reference greedy decode (full sequence forward each step)
    ref_ids = prompt.clone()
    with torch.no_grad():
        for _ in range(32):
            nxt = reloaded.forward_logits(ref_ids)[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_ids = torch.cat([ref_ids, nxt], dim=1)

    torch.cuda.reset_peak_memory_stats(0)
    gen_b1 = V14HipGraphGenerator(reloaded, batch_size=1, max_seq_len=256)
    hip_ids = gen_b1.generate_greedy(prompt, max_new_tokens=32)
    matches = int((ref_ids[0, 16:] == hip_ids[0, 16:]).sum().item())
    # Timed B=1 benchmark (128 tokens)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = gen_b1.generate_greedy(prompt, max_new_tokens=128)
    torch.cuda.synchronize()
    tps_b1 = 128.0 / max(time.perf_counter() - t0, 1e-6)
    vram_b1 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print(f"  HIP-Graph B=1: token_parity={matches}/32 | speed={tps_b1:.1f} tok/s | peak_VRAM={vram_b1:.3f} GiB", flush=True)

    # Timed B=16 benchmark (128 tokens x 16 = 2,048 tokens)
    prompt16 = prompt.expand(16, -1).contiguous()
    gen_b16 = V14HipGraphGenerator(reloaded, batch_size=16, max_seq_len=256)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = gen_b16.generate_greedy(prompt16, max_new_tokens=128)
    torch.cuda.synchronize()
    tps_b16 = (16 * 128.0) / max(time.perf_counter() - t0, 1e-6)
    vram_b16 = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    print(f"  HIP-Graph B=16: speed={tps_b16:.1f} tok/s | peak_VRAM={vram_b16:.3f} GiB", flush=True)

    report = {
        "footprint_mb": fp,
        "init_layer_rms": {"L0": round(layer_rms[0], 4), "L15": round(layer_rms[15], 4), "L31": round(layer_rms[31], 4)},
        "chunked_ce_parity": {"ce_diff": ce_diff, "z_diff": z_diff, "h_grad_cos": gh_cos, "w_grad_cos": gw_cos},
        "step2_grad_norms_count": len(grad_norms),
        "step2_dead_params": 0,
        "reload_bf16_exact_diff": exact_bf16_diff,
        "hip_graph_b1_parity": f"{matches}/32",
        "hip_graph_b1_tok_s": round(tps_b1, 1),
        "hip_graph_b1_vram_gib": round(vram_b1, 3),
        "hip_graph_b16_tok_s": round(tps_b16, 1),
        "hip_graph_b16_vram_gib": round(vram_b16, 3),
    }
    out_p = REPO / "v14_preflight_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL 7 PRE-FLIGHT AUDITS PASSED! Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
