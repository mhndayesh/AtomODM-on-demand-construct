# Tickets

Every fix or edit starts here. Open the ticket *before* touching a file.
Lifecycle: OPEN -> FIXING -> CLOSED (resolution + commit ref) or WONT-FIX (reason required).
Never delete a ticket. Only one ticket may be FIXING at a time.

## Template
### T-000 — short title
- **Status:** OPEN
- **Opened:** YYYY-MM-DD
- **Area:** file or subsystem
- **Problem:** what is wrong, and how it shows up.
- **Resolution:** (filled at close) what was done + commit ref.
- **Docs to update:** (filled at close) exact file + section, or `none`.

## Open

## Fixing
_none_

## Closed

### T-002 — Simplify top half of GitHub & Hugging Face READMEs for general readers
- **Status:** CLOSED
- **Opened:** 2026-12-23
- **Area:** `README.md`, Hugging Face model card (`README.md`)
- **Problem:** The top of both GitHub and Hugging Face pages opened with dense jargon and benchmark numbers instead of clearly explaining the ODC idea, why it matters, and showing the 26-second animated explainer first.
- **Resolution:** Rewrote the top half of both GitHub `README.md` and Hugging Face `README.md` into a plain-English explainer (3 simple takeaways, 26-second animated video near the top, clean 5-row comparison, theoretical scaling callout, 2-command quickstart) and moved all equations, diagrams, 3-way benchmarks, and training flags below the fold; uploaded updated model card to Hugging Face.
- **Docs to update:** `none` (`README.md` and HF model card updated in this ticket).

### T-001 — Fix ODC audit findings across code, same-engine dense benchmark, README, and architecture paper
- **Status:** CLOSED
- **Opened:** 2026-12-23
- **Area:** `atom_odc.py`, `benchmarks/bench_same_engine_dense_vs_odc.py`, `README.md`, `docs/ODC_Architecture_Paper.pdf`
- **Problem:** External audit identified: (1) `shift = dim // 2 + b // 2` in `atom_odc.py` loses half-block straddling when `dim / b` is odd, plus top docstring misstates `D=0` and mixed-unit `7.94x`; (2) Paper Table 1 & README mixed binary `MiB` (ODC) with decimal `MB` (HF Dense), inflating `7.56x` body / `4.07x` total compression to `7.94x` / `4.27x`, and listed stale parameter counts (`41,632,512` vs actual `41,616,128`); (3) Paper Sec 2.3/2.4 misstated `D=0`, omitted `beta` init, wrote `3x` instead of `6x` Regime-1 GEMM FLOPs, omitted `B*` derivation and explicit `-s_c`/`+s_r` roll signs; (4) Inference Table 2 lacked a same-engine pre-materialized dense baseline isolating engine fusion from ODC architecture & L3 Infinity Cache effects; (5) Paper lacked 2024–2026 related work (`MASA`, `RRT`, `Zamba2`, `Basis Sharing`, `VeRA/BOFT`, `MobileLLM`, `Huginn`, `DeepSeek Engram`) and Sec 5 training VRAM (`O(Ld^2)` cached vs `O(d^2)` re-synthesized) + `K(L)` assumptions.
- **Resolution:** (`7dc0c71`) Fixed odd/even-block-safe half-block shift `((dim // b) // 2) * b + b // 2`, made `prepare_for_inference()` idempotent for multi-generator HIP-Graph safety, added `decode_mode="prematerialized_dense"`, tuned fused crossover to analytical `B* = 8` (`+78.9%` faster at `B=32`), ran isolated-subprocess 3-way Same-Engine Dense vs. ODC benchmark (`audits/same_engine_dense_vs_odc_bench.json`), unified all `README.md` & `ODC_Architecture_Paper.pdf` (`v1.2`) figures/tables in strict binary `MiB` (`7.56x` body, `4.07x` total, exact `41,616,128` / `88,929,984` params), and added full 2024–2026 related work & training memory analysis.
- **Docs to update:** `none` (`README.md`, `docs/ODC_Architecture_Paper.pdf`, and `docs/PAPER_DRAFT.md` updated in this ticket).
