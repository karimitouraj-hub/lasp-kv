# Paper #2 Execution Blueprint (`Bank the Quick Win` -> `Zenodo` + `arXiv` + `"Kill-or-Crown"` Ep. 1 & 2)

**Workspace Root:** `C:\Users\karim\spherewave`  
**Strict Coexistence Rules:**
1. **`C:\Users\karim\ssd_moe`** is **STRICTLY READ-ONLY** (published Paper #1 repo, DOI `10.5281/zenodo.25641515` — never modify any file or `.venv` inside `ssd_moe`; verify `git -C C:\Users\karim\ssd_moe status --short` is empty at every checkpoint).
2. **`C:\Users\karim\OneDrive\Desktop\IRJ` (`Loomgraph`)** is **STRICTLY UNTOUCHED** (never kill global `python.exe` or `node.exe`).
3. **Cloud Spend:** Strictly **`$0.00`**. Store newly downloaded multi-GB HuggingFace weights under **`D:\models\`** (`>790 GB` free).

---

## 1. Paper #2 Thesis & Already-Completed Empirical Foundation

**Working Title:**
> *From Front-Door Failure to Shared-Latent Memory: Falsifying Wave-Packet Prompt Compression and Resolving the Single-Digit Surprisal Paradox in Zero-Training KV/MLA Caching*

**Author:** Touraj Karimi (`Independent Researcher`, `karimitouraj@gmail.com`, ORCID: `https://orcid.org/0009-0000-1745-7857`)

### Completed & Verified Experiments Already on Disk (`C:\Users\karim\spherewave\runs\`)
1. **Stage 0 (`runs/stage0_physics/stage0_physics_report.md`, `scripts/run_stage0_physics.py`):**
   - Tested `131,072` multi-domain tokens (`2,048` `W=64` windows) on `OLMoE-1B-7B` (`6.9B`) and `DeepSeek-V2-Lite` (`15.7B`).
   - Reconciled **Dey et al. (ACL 2026)** vs. **FourierAttention (`arXiv:2506.11886`)**: isolated causal attention updates ($\Delta_{\text{attn}}^{(1)}$) are genuinely low-pass (`61.46%` and `74.59%` energy in bottom `12.5%` RFFT modes), whereas full residual trajectories $h_t^{(\ell)}$ exhibit `22.5%–41.6%` static `DC k=0` narrow-cone anisotropy and only **`12.14%–18.71%` oscillatory `AC` carrier energy** (`>81%` variance in high-frequency jumps).
   - Discovered **Geodesic Digit Anti-Selection**: step angle $\Delta\theta_t = \arccos(u_t^\top u_{t-1})$ scores **`ROC-AUC = 0.054–0.130` (`50x` worse than random)** on numeric digits (`0–9`) and `0.333–0.508` on negations.
2. **Stage 0B (`runs/stage0b_head2head/stage0b_report.md`, `scripts/run_stage0b_head2head.py`):**
   - Proved under strict zero-leakage out-of-sample evaluation (`8.0x`, `256 -> 32` slots) that per-sample Layer-0 continuous vector optimization (*Kuratov et al., ACL 2025* style) explodes in radial norm (`59.0x` on `OLMoE`), overfits internal prefix slices, and collapses on unseen questions (`30.5%–34.2%`), while zero-training Pre-RoPE `KV`/`MLA` compression wins across every domain (`63.7%–66.7%`).
3. **Stage 0C (`runs/stage0c_lasp_kv/stage0c_lasp_report.md`, `scripts/run_stage0c_lasp_kv.py`):**
   - Tested `11` zero-training `8.0x` (`256 -> 32`) arms across **`OLMoE-1B-7B` (`16:16` MHA)**, **`Ministral-3-3B-Instruct-2512-BF16` (`32:8` Dense GQA + `Tekken` `131k`)**, and **`DeepSeek-V2-Lite` (`1`-Stream Shared `512`-D `MLA`)**:
     - Discovered the **$\ln(10) = 2.30$ Nat Single-Digit Surprisal Paradox**: single-digit BPE tokenization caps per-digit causal surprisal at $\le \ln(10) \approx 2.30$ nats (below replaceable `6–8` nat prose words), causing pure-surprisal KV methods (`SeKV`, `ChunkKV`) to evict numbers (`22.2%–35.6%` digit recall).
     - Introduced **`LaSP-KV`** (*Latent-Shared Peak-Gated KV*): **(a)** Two-Tier Zero-Redundancy Novel-Symbolic + Locally-Demeaned Causal-Surprisal Atomic Anchoring, **(b)** Post-`RMSNorm` (`MLA` linear-commutativity fix) Pre-RoPE Background Carriers, and **(c)** Query-Time Peak-Gated Partitioned LSE Multiplicity Bias $b_{h,q,r} = \sigma(\tau - (\max_a s_a - \max_r s_r)) \ln(m_r)$, resolving the *Smoothness–Recall Paradox* **inside a single shared KV/MLA stream** where head-bifurcation (*Duo-NTK*, `arXiv:2612.37426`) cannot operate.
     - Results at `8.0x` (`0` training): **`31.8% (ChunkKV) -> 71.2%` (`95.8%` digits)** on `Ministral-3-3B`; **`43.7% (ChunkKV) -> 76.8%` (`92.5%` digits, `79.2%` identifiers)** on `DeepSeek-V2-Lite`; **`46.1% (ChunkKV) -> 68.5%` (`74.7%` identifiers, `90.0%` negations)** on `OLMoE-7B`.

---

## 2. Remaining Steps to Complete & Package Paper #2

### Step 1 — Long-Context (`2,048` / `4,096` / `8,192` Tokens) & Multi-Ratio (`4x`, `8x`, `16x`) Scaling + 4th Flagship Model (`Meta Muse-Glimmer-1.5-30B`)
Build `scripts/run_stage1_longcontext_4models.py`:
1. **4-Model Architecture Coverage (`16` KV heads $\to$ `8` KV heads $\to$ `2` KV heads $\to$ `1` Shared `MLA` Stream):**
   - `OLMoE-1B-7B-0924` (`16:16` MHA + QK-Norm MoE — `C:\Users\karim\ssd_moe\models\OLMoE-1B-7B-0924`)
   - `Ministral-3-3B-Instruct-2512-BF16` (`32:8` Dense GQA + `Tekken` `131k` — `D:\models\Ministral-3-3B-Instruct-2512-BF16`)
   - `DeepSeek-V2-Lite` (`16:1` Shared `512`-D `MLA` MoE — `C:\Users\karim\ssd_moe\models\DeepSeek-V2-Lite`)
   - **`meta-models/Muse-Glimmer-1.5-30B`** (`32:2` Extreme `16:1` GQA, `52` layers, `hidden=6656`, Dec 18, 2026 Meta Superintelligence Labs release):
     - Download text-backbone `safetensors` + `config.json` + `tokenizer.json` cleanly to `D:\models\Muse-Glimmer-1.5-30B` (skipping vision-only shards if separable, or downloading the pure `BF16` repo to `D:\models\Muse-Glimmer-1.5-30B`).
     - **Zero-Quantization Layer-Streaming Loader:** Because `ssd_moe\.venv` does not have `accelerate`/`modelopt` (and must remain unmodified), stream `Muse-Glimmer-1.5-30B` **one `BF16` decoder layer at a time (`~1.05 GB/layer`)** directly from `safetensors` on `D:\models\` (or host `64 GB` DDR5 RAM) into a reusable GPU layer buffer—advancing all arms together layer-by-layer so peak GPU VRAM stays **`< 6.5 GB` in exact unquantized `BF16`**! (Verify `max_logit_diff == 0.0` on a 2-layer test first.)
2. **Long-Context Multi-Depth Evaluation (`4,096` tokens -> `512` physical GPU slots at `8.0x`, plus `4x` / `8x` / `16x` Pareto curve):**
   - Multi-depth Multilingual & Disaggregated Literal Retrieval (`10%`, `30%`, `50%`, `70%`, `90%` depth across `Digits`, `Negations`, `Identifiers`, and `Persian/Arabic/Chinese/Spanish` needles inside authentic `4,096`-token multi-domain contexts).
   - Long-Context Continuation `KL` & `ΔPPL` across `val_prose`, `val_math`, `val_code`, and `val_mixed_switch` (`4,096` prefix + `256` unseen continuation).
   - Physical GPU KV/MLA Cache Memory (`MiB`) and Batched Decode Attention Throughput (`ms/step` at `4K` / `8K` / `16K` context).

### Step 2 — Publication-Grade Figures & Camera-Ready LaTeX Package (`paper/`)
1. Generate 5 clean vector figures (`fig1_residual_vs_attn_spectrum.pdf`, `fig2_digit_paradox_and_dtheta.pdf`, `fig3_headshared_peakgate_diagram.pdf`, `fig4_4model_longcontext_pareto.pdf`, `fig5_multilingual_depth_heatmap.pdf`).
2. Visually inspect **every rendered PDF page** via `read_file` (`ContentLayers: ["page_image"]`) to guarantee **zero overlapping labels, zero clipped error bars, and zero overfull tables**.
3. Verify every BibTeX citation live via `arXiv` / `Crossref` API (`Dey et al. ACL 2026`, `Kuratov et al. ACL 2025`, `Liu et al. 2025 FourierAttention`, `Ma et al. 2025 FourierCompress`, `ChunkKV 2502.00299`, `SeKV 2606.31145`, `Duo-NTK 2612.37426`, `arXiv:2609.28029`, `QuantMLA 2609.36760`, `NVFP4-MLA 2611.18972`, and Karimi `Paper #1 10.5281/zenodo.25641515`).
4. Compile `C:\Users\karim\spherewave\paper\arxiv_submission\main.pdf` (`0` LaTeX/BibTeX warnings) using `C:\Users\karim\.gemini\antigravity\brain\baa882a2-d966-4ec7-b0d6-a1b86b057c58\scratch\tools\tectonic.exe` and package flat `C:\Users\karim\spherewave\paper\arxiv_submission.zip` ready for Zenodo DOI + arXiv upload.
