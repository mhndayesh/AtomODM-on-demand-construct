# Changes

Every change lands here as it is made — what, and why. Newest first.

---

- **2026-12-23 (`T-001`):** Made `V14FuncGenBank.prepare_for_inference()` idempotent (`if self._inf_ready and not force: return`) so instantiating multiple `AtomODCGenerator` objects on the same model never reallocates `_A_bf`/`_B_bf` buffers underneath an already-captured HIP/CUDA Graph.
- **2026-12-23 (`T-001`):** Updated `README.md`, `docs/PAPER_DRAFT.md`, and compiled `docs/ODC_Architecture_Paper.pdf` (`v1.2`) with unified binary `MiB` accounting (`7.56x` body / `4.07x` standalone, exact `41,616,128` / `88,929,984` param counts), corrected `C=0, D~N(0,0.02)` & unit-circle `beta` initialization, `4K BMN` (`6x`) Regime-1 FLOPs + `B* = 8` analytical crossover + explicit `-s_c/+s_r` roll signs, de-confounded 3-way Same-Engine Pre-Materialized Dense + HF Dense + ODC benchmark (`audits/same_engine_dense_vs_odc_bench.json`), `O(Ld^2)` vs `O(d^2)` training VRAM modes, and 2024–2026 literature positioning (`MASA`, `RRT`, `Zamba2`, `Basis Sharing`, `VeRA/BOFT`, `MobileLLM`, `Huginn`, `DeepSeek Engram`).
- **2026-12-23 (`T-001`):** Tightened `AtomODCGenerator` automatic regime crossover from legacy pre-fusion `B* = 32` to `B* = 8` when fused HIP/Triton unpack (`10.4 ms` vs `70.8 ms` eager) is active, matching the analytical `B*_FLOP ~= 10` crossover (`B* = 32` retained for non-fused fallback), and isolated each benchmark mode in its own fresh subprocess so `hipBLASLt` workspace never contaminates persistent VRAM accounting.
- **2026-12-23 (`T-001`):** Added `benchmarks/bench_same_engine_dense_vs_odc.py` to benchmark ODC (`decode_mode="auto"`) against pre-materialized 32-layer Dense (`690.24 MiB` total, zero ODC bank overhead) inside the identical `AtomODCGenerator` engine (same HIP Graph, fused QKV/GateUp, Sandwich/QK norms, and static KV cache), plus odd-block (`25x17`) shift & Regime 1/2 parity assertion.
- **2026-12-23 (`T-001`):** Updated `atom_odc.py` with odd/even-block-safe half-block shift `((dim // b) // 2) * b + b // 2`, accurate MiB/ratio & `D ~ N(0, 0.02)` init docstring, skipped unused `_layer_bufs` allocation in `vector_first` mode, and added `decode_mode="prematerialized_dense"` (with matching HIP/CUDA Graph capture at `B <= 32`) for fair same-engine dense comparisons.

