# From Front-Door Failure to Shared-Latent Memory (`LaSP-KV`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703382.svg)](https://doi.org/10.5281/zenodo.25703382)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Falsifying Wave-Packet Prompt Compression and Resolving the Single-Digit Surprisal Paradox in Zero-Training KV/MLA Caching**

**Author:** Touraj Karimi (Independent Researcher · `karimitouraj@gmail.com` · ORCID: [`0009-0000-1745-7857`](https://orcid.org/0009-0000-1745-7857))  
**DOI:** [`10.5281/zenodo.25703382`](https://doi.org/10.5281/zenodo.25703382) (`https://zenodo.org/records/25703382`)  
**License:** Apache-2.0 (`LICENSE`)  
**Preprint Manuscript:** [`paper/arxiv_submission/main.pdf`](paper/arxiv_submission/main.pdf)  
**Companion Paper #1 (`ssd_moe`):** [`10.5281/zenodo.25641515`](https://doi.org/10.5281/zenodo.25641515) ([`karimitouraj-hub/ssd-moe`](https://github.com/karimitouraj-hub/ssd-moe))

---

## Overview

Compressing long contexts for local open-weight LLMs exposes an unresolved tension between **front-door continuous prompt compression** and **in-network KV / Multi-Head Latent Attention (MLA) caching**: wavelet transforms on Layer-0 soft prompts exhibit flat white-noise spectra (*Dey et al., ACL 2026*), rotary attention tensors display strong low-frequency concentration (*FourierAttention*, *FourierCompress*), per-sample vector optimization can cram `>1,500` tokens into a single vector (*Kuratov et al., ACL 2025*), and modern zero-training KV eviction methods remain fragile on exact numbers inside long contexts (*SeKV*, *ChunkKV*).

This repository provides a pre-registered, four-stage investigation across **four frozen BF16 architectures** spanning **`16 -> 8 -> 2 -> 1` KV/latent streams**—`OLMoE-1B-7B-0924` (`6.9B`, `16:16` MHA + QK-Norm), `Ministral-3-3B-Instruct-2512-BF16` (`3.4B`, `32:8` Dense GQA + `Tekken` `131k`), `Muse-Glimmer-1.5-30B` (`30B+`, `52L`, `32:2` `16:1` Extreme GQA + `3:1` Sliding-Window/NoPE, layer-streamed in exact unquantized `BF16` inside `6.70 GB` VRAM at `0.0` logit parity error), and `DeepSeek-V2-Lite` (`15.7B`, `1`-stream shared `512-D` `MLA`)—executed on a single consumer `NVIDIA GeForce RTX 5080 (16 GB)` at `$0.00` cloud spend:

1. **Falsifying Shallow Wave-Packet Prompt Compression (Stage 0):**
   - Across `131,072` multi-domain tokens (`2,048` Parseval-verified `W=64` windows), isolated causal attention updates ($\Delta_{\text{attn}}^{(1)}$) are genuinely low-pass (`61.46%` on `OLMoE`, `74.59%` on `DeepSeek` in bottom `12.5%` RFFT modes), reconciling *Dey et al.* with *FourierAttention*.
   - Full shallow residual trajectories ($L_1..L_4$), however, fail our pre-registered `65%–70%` gate (`37.68%` and `52.28%` raw): stripping static `k=0` narrow-cone anisotropy (`22.5%–41.6%`) leaves only **`12.14%–18.71%` true oscillatory AC wave energy** (barely above the `11.11%` white-noise floor).
   - Geodesic step angle $\Delta\theta_t = \arccos(u_t^\top u_{t-1})$ **catastrophically anti-selects numeric digits** (`ROC-AUC = 0.054–0.130` on `DeepSeek L2`, up to **`50x` worse than random**) and negations (`0.333–0.508`).
2. **Out-of-Sample Front-Door vs. Pre-RoPE KV/MLA Head-to-Head (Stage 0B):**
   - Under strict zero-leakage `8.0x` compression (`256 -> 32` slots), unconstrained per-sample Layer-0 optimization inflates radial norm by `58.82x` mean on `OLMoE` and collapses on unseen multilingual/literal QA (`30.5%–34.2%`), whereas zero-training Pre-RoPE KV/MLA retention reaches `63.7%–66.7%`.
3. **The $\ln(10) = 2.30$ Nat Single-Digit Surprisal Paradox & `LaSP-KV` (Stages 0C & 1):**
   - Single-digit BPE tokenization caps per-digit causal surprisal at $\le \ln(10) \approx 2.30$ nats (below replaceable `6–8` nat prose words), causing pure-surprisal KV methods (`SeKV`-style token surprisal, `ChunkKV`) to systematically discard numbers (`16.0%–18.7%` English digit recall at `4K` `8x` on `DeepSeek` and `Ministral-3`).
   - **`LaSP-KV` (*Latent-Shared Peak-Gated KV*)** combines **(i)** Two-Tier Zero-Redundancy Atomic Anchoring, **(ii)** Post-`RMSNorm` Pre-RoPE background block carriers (preserving linearity under `MLA` up-projections), and **(iii)** query-time **Peak-Gated Partitioned Log-Sum-Exp (`LSE`)** multiplicity bias $g = \sigma(\tau - (\max_a s_a - \max_r s_r))$—resolving the *Smoothness–Recall Paradox* inside a **single shared KV/MLA stream** where head-bifurcation (*Duo-NTK*) cannot operate.

---

## Key `4,096`-Token Multi-Depth Results (`0` Training Steps, Exact Physical Slot Budgets)

| Model (`KV Geometry`) | Ratio (`Active Slots`) | `StreamingLLM` | `SeKV` *(Tok-Surp)* | `ChunkKV` | **`LaSP-KV` (Ours)** | **`LaSP-KV` English / Multi Digits** |
|---|---|---:|---:|---:|---:|---:|
| **`OLMoE-1B-7B`** (`16:16` MHA) | `8.0x` (`512`) | `34.6%` | `73.9%` | `67.3%` | **`65.5%`** *(KL `0.551` vs `0.600`)* | **`73.3%` / `50.0%`** |
| **`Ministral-3-3B`** (`32:8` GQA) | `8.0x` (`512`) | `37.7%` | `61.3%` *(`18.7%` digits)* | `77.5%` *(`54.7%` digits)* | **`80.0%`** *(`93.3%` of Teacher)* | **`100.0%` / `95.0%`** |
| **`Ministral-3-3B`** (`32:8` GQA) | `16.0x` (`256`) | `21.7%` | `57.5%` *(`18.7%` digits)* | `68.6%` *(`39.0%` digits)* | **`77.0%`** *(+`8.4 pp` vs `ChunkKV`)* | **`100.0%` / `95.0%`** |
| **`DeepSeek-V2-Lite`** (`16:1` Shared `MLA`) | `8.0x` (`512`, `15.2 MiB`) | `36.1%` | `64.9%` *(`16.0%` digits)* | `74.8%` *(`46.0%` digits)* | **`83.5%`** *(`3.9x` lower Answer KL)* | **`100.0%` / `91.0%`** |
| **`DeepSeek-V2-Lite`** (`16:1` Shared `MLA`) | `16.0x` (`256`, `7.6 MiB`) | `22.4%` | `54.6%` *(`16.0%` digits)* | `68.5%` *(`31.0%` digits)* | **`84.5%`** *(+`16.0 pp` vs `ChunkKV`)* | **`100.0%` / `95.0%`** |
| **`Muse-Glimmer-1.5-30B`** (`32:2` GQA, `52L`) | `8.0x` (`16.2 MiB`) | `51.1%` | `85.7%` *(`76.7%` digits)* | `86.0%` *(KL `0.890`)* | **`91.2%`** *(+`5.9 pp` over `1x` Teacher, KL `0.455`)* | **`100.0%` / `100.0%`** |

---

## Repository Structure

| Path | Description |
|---|---|
| `scripts/run_stage0_physics.py` | Stage-0 Parseval-verified 1D `RFFT` / 3-level Haar `DWT` anisotropy decomposition & $\Delta\theta_t$ literal retrieval audit (`131,072` tokens) |
| `scripts/run_stage0b_head2head.py` | Stage-0B strict zero-leakage `8.0x` head-to-head: Layer-0 continuous slot optimization vs. zero-training Pre-RoPE KV/MLA |
| `scripts/run_stage0c_lasp_kv.py` | Stage-0C `256 -> 32` (`8.0x`) 11-arm ablation across `OLMoE-7B`, `Ministral-3-3B`, and `DeepSeek-V2-Lite` |
| `scripts/run_stage1_longcontext_4models.py` | Stage-1 `4,096`-token multi-depth 4-model benchmark (including 52-layer unquantized `BF16` layer-streamed `Muse-Glimmer-1.5-30B` & `16K` latency profiler) |
| `scripts/make_paper2_figures.py` | Vector PDF figure generator (`fig1`–`fig5`) |
| `scripts/verify_bibtex.py` | Automated live `arXiv` / `ACL Anthology` / `Zenodo` BibTeX verifier |
| `runs/` | Raw JSON & Markdown experimental telemetry reports across Stages 0, 0B, 0C, and 1 |
| `paper/arxiv_submission/` | Camera-ready LaTeX source (`main.tex`), verified `references.bib`, vector figures (`fig1..fig5.pdf`), and compiled [`main.pdf`](paper/arxiv_submission/main.pdf) |

---

## Reproduction Commands

```powershell
# Stage 0: 131k-token shallow wave & geodesic step-angle diagnostic (~111s)
python scripts/run_stage0_physics.py

# Stage 0B: Out-of-sample Layer-0 optimization vs. Pre-RoPE KV/MLA head-to-head
python scripts/run_stage0b_head2head.py

# Stage 0C: 11-arm 8.0x ablation across OLMoE-7B, Ministral-3-3B, and DeepSeek-V2-Lite (~5 min)
python scripts/run_stage0c_lasp_kv.py

# Stage 1: 4,096-token 4-model multi-depth recall, 4x/8x/16x Pareto, & 16K decode benchmark
python scripts/run_stage1_longcontext_4models.py

# Regenerate vector PDF figures & verify BibTeX entries live
python scripts/make_paper2_figures.py
python scripts/verify_bibtex.py
```

---

## Citation

```bibtex
@misc{karimi2026laspkv,
  title     = {From Front-Door Failure to Shared-Latent Memory: Falsifying Wave-Packet Prompt Compression and Resolving the Single-Digit Surprisal Paradox in Zero-Training {KV/MLA} Caching},
  author    = {Karimi, Touraj},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25703382},
  url       = {https://doi.org/10.5281/zenodo.25703382}
}
```
