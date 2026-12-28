# Stage 0B — Dual Gate-0 (`Gate A + Gate B`) Head-to-Head Shootout
## Angle 6A (`EntropyMux`) vs. Angle 6B (`AttnKV-Wave`) Across Prose, Math, Code, Domain-Switch, & Multilingual Exact Needles

- **Workspace:** `C:\Users\karim\spherewave` (`C:\Users\karim\ssd_moe` strictly read-only; `Loomgraph` untouched; `$0.00` cloud spend)
- **Compression Ratio Under Test:** Strictly **`8.000x`** (`N = 256` prefix tokens $\to$ strictly `K = 32` active Layer-0 slots or `32` stored KV/MLA vectors per layer)
- **Out-of-Sample Protocol (Zero Continuation Leakage):**
  - Every arm processes only the **`256`-token prefix** $X_{\text{pre}}$ (`0` access to the unseen `128`-token continuation $Y_{\text{cont}}$ or unseen needle QA query $Q_{\text{test}}$).
  - For **Angle 6A (`EntropyMux`)**, Gate-A manifold optimization optimizes its `16` continuous slots solely on **masked chunk self-distillation inside $X_{\text{pre}}$** (`X_pre[64:128]`, `X_pre[128:192]`, `X_pre[192:256]` conditioned only on the `32`-slot compressed prefix), then freezes the `32` slots and evaluates out-of-sample on unseen $Y_{\text{cont}}$ and unseen $Q_{\text{test}}$.
  - For **Angle 6B (`AttnKV-Wave`)**, compression is **100% zero-training (`0` gradient steps)**: `16` Gate-B deterministic literal/norm KV anchors + `16` orthonormal `RFFT` real Fourier DOFs on **pre-RoPE `K, V` (`OLMoE`) / un-rotated `MLA` `[comp_kv, k_pe_pre_rope]` (`DeepSeek-V2-Lite`)**.

---

## 1. Five Evaluation Domains (Including Multilingual Script-Inflation + Disaggregated Literal Needles)

1. **`val_prose`** (`FineWeb-Edu` held-out shards)
2. **`val_math`** (`FineMath-3plus` held-out shards)
3. **`val_code`** (`github-code-clean` held-out shards)
4. **`val_mixed_switch`** (rapid cross-domain switch shards)
5. **`multilingual_needles`** (`20` controlled `~256`-token contexts across **English, Persian/Farsi (`فارسی`), Arabic (`العربية`), Chinese (`中文`), Spanish (`Español`), and Python/TypeScript/SQL** containing exact multi-digit ports/prices/IDs, explicit negations/comparators `not`/`False`/`!=`, and code identifiers/hex hashes, paired with unseen factual completion probes).

---

## 2. Pre-Registered Kill-or-Crown Metrics (`Gate A + Gate B`)

1. **Unseen Continuation Teacher-Student `KL(P_full || P_8x)`** (`nats/token` across `128` unseen continuation tokens; lower is better, `0.00` = lossless).
2. **Prefix Benefit Retained (`%`):** $\frac{\text{NLL}_{\text{no\_prefix}} - \text{NLL}_{8\times}}{\text{NLL}_{\text{no\_prefix}} - \text{NLL}_{\text{full}}}$ (`100%` = retains full uncompressed context gain; `0%` = equivalent to dropping the entire prefix).
3. **Gate-B Disaggregated Continuation Top-1 Agreement (`%` match vs. uncompressed teacher argmax):**
   - **Numeric Digits (`0–9`)**
   - **Negations & Comparators (`not`, `no`, `never`, `false`, `null`, `!=`)**
   - **Code / Rare Identifiers**
4. **Multilingual & Exact-Needle Answer Accuracy (`%` exact token match on unseen factual probes):**
   - Stratified across **Digits**, **Negation/Polarity**, **Identifiers**, and **Non-English Multilingual Scripts (`Persian`, `Arabic`, `Chinese`, `Spanish`)**.

---

## 3. Multi-Family Model Lineup (Continuity + 2026 Flagship Expansion)

- **Wave 1 (Immediate Local Zero-Download Shootout):**
  1. **`OLMoE-1B-7B-0924`** (`6.9B` BF16 — Standard MHA + QK-Norm Sparse MoE; Paper #1 baseline)
  2. **`DeepSeek-V2-Lite`** (`15.7B` BF16 — `512`-D Multi-Head Latent Attention `MLA` + YaRN + Shared Experts; Paper #1 baseline)
- **Wave 2 (Verified 2026 Modern Model Expansion onto `D:\models\` for the Winning Architecture):**
  3. **`mistralai/Ministral-3-3B-Instruct-2512-BF16`** (`7.17 GB` pure unquantized `BF16` via `Mistral3ForConditionalGeneration` in `transformers 5.20.2` — Dense `32Q/8KV` GQA + `Tekken` `131k` multilingual BPE; fits `100%` in `RTX 5080` `16 GB` VRAM; direct comparison with Kyutai `ARC-Encoder` Mistral benchmarks).
  4. **`meta-models/Muse-Glimmer-1.5-30B`** / **`Muse-Glimmer-1.5-30B-NVFP4`** (`Meta Superintelligence Labs`, Dec 18, 2026 release, `29.6B`, `52` layers, `hidden = 6656`, **`32Q/2KV` extreme `16:1` GQA**, Apache-2.0 via `MuseGlimmerForConditionalGeneration`).
