# Stage 0 — Zero-Training Physics Diagnostic Report (`Kill-or-Crown`)

- **Execution Wall-Clock Time:** `111.0s` (`$0.00` cloud spend, `0` training steps, strictly read-only on `ssd_moe`)
- **Window Geometry:** `W = 64` tokens, exact Parseval orthonormal 1D `RFFT` (`8 / 64 = 12.500%` real Fourier DOFs: `F[0]`, `Re/Im(F[1..3])`, `Re(F[4])`) + `3`-level Haar `DWT` (`8 / 64 = 12.500%` scaling DOFs)
- **Isotropic White-Noise Baselines:** `12.500%` total energy (`1.563%` DC `k=0`, `11.111%` AC oscillatory `7 / 63` modes)

## 1. Pre-Registered Stage-0 Gate Summary

| Model (`Frozen BF16`) | Layer-0 `RFFT 12.5%` (`Gate < 35%`) | Layer-0 `Haar DWT 12.5%` | Best Shallow (`L1..L4`) `RFFT 12.5%` (`Gate >= 65%–70%`) | Best Shallow `AC-Only (7/63)` *(vs `11.1%` noise)* | Best Shallow `Centered-Sphere 12.5%` | `Δθ_t` vs Surprisal `Spearman ρ` | High-Surp Literal `ROC-AUC` / `Lift@12.5%` | Pre-Registered Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm RoPE)` | `20.08%` | `20.08%` | `37.68%` (`L1`) | `18.71%` | `35.27%` | `+0.3505` | `0.7038` (`2.50x`) | **HARD KILL** |
| `DeepSeek-V2-Lite (15.7B, 27L, MLA + YaRN + Shared Experts)` | `24.23%` | `24.16%` | `52.28%` (`L4`) | `18.17%` | `66.39%` | `+0.0916` | `0.7340` (`2.82x`) | **HARD KILL** |

---

## 2. Layer-by-Layer Spectral & Angular-Velocity Profile — `OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm RoPE)` (`65,536` Held-Out Tokens, `1,024` Windows)

| Layer `ℓ` | Raw `RFFT 12.5%` (`±95% CI`) | `Haar DWT 12.5%` | `DC k=0` (`Cone / Mean`) | `AC Oscillatory (7/63)` *(True Wave vs `11.11%`)* | `Centered-Sphere 12.5%` | `Attn-Delta Only 12.5%` | `Mean Δθ_t` (rad) | `ρ(Δθ_t, Surprisal)` | `ρ(HighPassRes, Surprisal)` | Top-`12.5%` Surprisal `AUC` (`Lift`) | High-Surp Literal `AUC` (`Lift`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0` | **20.08%** (`±0.16%`) | `20.08%` | `10.09%` | **11.09%** | `15.18%` | — | `1.492` | `+0.0212` | `+0.1422` | `0.5613` (`1.15x`) | `0.5904` (`1.41x`) |
| `L1` | **37.68%** (`±0.31%`) | `37.63%` | `29.04%` | **12.14%** | `17.68%` | `61.46%` | `1.264` | `+0.0363` | `+0.1672` | `0.5863` (`1.34x`) | `0.5835` (`1.49x`) |
| `L2` | **33.78%** (`±0.33%`) | `33.53%` | `22.47%` | **14.52%** | `21.31%` | `46.92%` | `1.274` | `+0.2337` | `+0.2528` | `0.6755` (`1.82x`) | `0.6352` (`1.72x`) |
| `L3` | **34.81%** (`±0.31%`) | `34.34%` | `21.30%` | **17.09%** | `34.13%` | `57.47%` | `1.235` | `+0.3317` | `+0.3112` | `0.7344` (`2.31x`) | `0.6884` (`2.24x`) |
| `L4` | **34.63%** (`±0.27%`) | `33.98%` | `19.50%` | **18.71%** | `35.27%` | `55.63%` | `1.225` | `+0.3505` | `+0.3260` | `0.7445` (`2.42x`) | `0.7038` (`2.50x`) |
| `L8` | **43.81%** (`±0.20%`) | `42.74%` | `24.55%` | **25.43%** | `37.80%` | — | `1.080` | `+0.2719` | `+0.2105` | `0.7222` (`2.27x`) | `0.7179` (`2.72x`) |
| `L12` | **45.17%** (`±0.19%`) | `44.21%` | `26.48%` | **25.29%** | `38.72%` | — | `1.081` | `+0.1318` | `+0.1774` | `0.6587` (`1.90x`) | `0.6552` (`2.02x`) |
| `L16` | **51.55%** (`±0.54%`) | `50.89%` | `36.29%` | **23.88%** | `42.96%` | — | `1.020` | `-0.2480` | `-0.2255` | `0.4626` (`0.90x`) | `0.5350` (`1.41x`) |

### Domain Breakdown (`val_prose`, `val_math`, `val_code`, `val_mixed_switch`) — `OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm RoPE)`

| Domain Split | Pretrained PPL | `L0` `RFFT 12.5%` | `L1` `RFFT 12.5%` | `L2` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L4` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L2` `ρ(Δθ_t, Surp)` | `L2` High-Surp Literal `AUC` (`Lift@12.5%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val_prose` | `8.000` | `19.37%` | `35.28%` | `29.87%` (`14.43%` / `19.98%`) | `32.06%` (`18.58%` / `35.26%`) | `+0.2225` | `0.6284` (`1.67x`) |
| `val_math` | `7.192` | `21.51%` | `40.46%` | `35.52%` (`14.70%` / `23.31%`) | `35.89%` (`18.68%` / `36.50%`) | `+0.2781` | `0.6133` (`1.73x`) |
| `val_code` | `2.264` | `19.59%` | `37.71%` | `37.03%` (`13.91%` / `19.85%`) | `37.02%` (`18.31%` / `33.66%`) | `+0.1282` | `0.6928` (`1.62x`) |
| `val_mixed_switch` | `9.202` | `19.84%` | `37.28%` | `32.72%` (`15.02%` / `22.11%`) | `33.54%` (`19.25%` / `35.68%`) | `+0.2505` | `0.6703` (`1.92x`) |

---

## 2. Layer-by-Layer Spectral & Angular-Velocity Profile — `DeepSeek-V2-Lite (15.7B, 27L, MLA + YaRN + Shared Experts)` (`65,536` Held-Out Tokens, `1,024` Windows)

| Layer `ℓ` | Raw `RFFT 12.5%` (`±95% CI`) | `Haar DWT 12.5%` | `DC k=0` (`Cone / Mean`) | `AC Oscillatory (7/63)` *(True Wave vs `11.11%`)* | `Centered-Sphere 12.5%` | `Attn-Delta Only 12.5%` | `Mean Δθ_t` (rad) | `ρ(Δθ_t, Surprisal)` | `ρ(HighPassRes, Surprisal)` | Top-`12.5%` Surprisal `AUC` (`Lift`) | High-Surp Literal `AUC` (`Lift`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L0` | **24.23%** (`±0.24%`) | `24.16%` | `14.39%` | **11.49%** | `15.72%` | — | `1.431` | `+0.0889` | `+0.2306` | `0.6086` (`1.35x`) | `0.6399` (`1.61x`) |
| `L1` | **44.43%** (`±0.22%`) | `44.32%` | `36.55%` | **12.41%** | `17.60%` | `74.59%` | `1.183` | `+0.0824` | `+0.2196` | `0.6253` (`1.56x`) | `0.7187` (`2.57x`) |
| `L2` | **45.72%** (`±0.22%`) | `45.55%` | `37.10%` | **13.69%** | `20.34%` | `57.12%` | `1.154` | `+0.0916` | `+0.1933` | `0.6388` (`1.64x`) | `0.7340` (`2.82x`) |
| `L3` | **48.50%** (`±0.24%`) | `48.17%` | `38.57%` | **16.12%** | `25.47%` | `47.12%` | `1.091` | `+0.0595` | `+0.0891` | `0.6434` (`1.64x`) | `0.7323` (`2.68x`) |
| `L4` | **52.28%** (`±0.24%`) | `51.83%` | `41.63%` | **18.17%** | `66.39%` | `54.35%` | `1.027` | `+0.0830` | `+0.0524` | `0.6580` (`1.75x`) | `0.7275` (`2.73x`) |
| `L8` | **57.75%** (`±0.18%`) | `57.10%` | `45.37%` | **22.57%** | `52.32%` | — | `0.932` | `+0.1258` | `+0.0844` | `0.6859` (`1.98x`) | `0.7225` (`2.70x`) |
| `L16` | **64.07%** (`±0.28%`) | `63.34%` | `51.07%` | **26.50%** | `43.81%` | — | `0.842` | `-0.1857` | `-0.1197` | `0.5708` (`1.09x`) | `0.6281` (`1.52x`) |
| `L27` | **85.21%** (`±0.46%`) | `84.99%` | `79.94%` | **26.15%** | `48.37%` | — | `0.520` | `-0.3196` | `-0.2779` | `0.4276` (`0.63x`) | `0.5318` (`1.20x`) |

### Domain Breakdown (`val_prose`, `val_math`, `val_code`, `val_mixed_switch`) — `DeepSeek-V2-Lite (15.7B, 27L, MLA + YaRN + Shared Experts)`

| Domain Split | Pretrained PPL | `L0` `RFFT 12.5%` | `L1` `RFFT 12.5%` | `L2` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L4` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L2` `ρ(Δθ_t, Surp)` | `L2` High-Surp Literal `AUC` (`Lift@12.5%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `val_prose` | `7.391` | `22.34%` | `43.73%` | `45.75%` (`13.14%` / `18.62%`) | `53.46%` (`17.57%` / `72.00%`) | `+0.1673` | `0.7768` (`3.15x`) |
| `val_math` | `6.538` | `25.83%` | `46.29%` | `47.91%` (`14.23%` / `21.09%`) | `54.34%` (`18.62%` / `65.73%`) | `+0.2528` | `0.7656` (`3.40x`) |
| `val_code` | `2.457` | `24.79%` | `43.62%` | `43.84%` (`13.45%` / `20.34%`) | `49.28%` (`18.09%` / `59.85%`) | `+0.0941` | `0.6964` (`2.29x`) |
| `val_mixed_switch` | `8.395` | `23.97%` | `44.09%` | `45.41%` (`13.95%` / `21.29%`) | `52.03%` (`18.40%` / `67.97%`) | `+0.0842` | `0.7476` (`2.95x`) |

---

## 3. Per-Category Literal Breakdown (`Δθ_t` Anti-Selection on Digits & Negations)

Disaggregating `exact_literal` into **Numeric Literals** (`0–9`), **Negations** (`not`, `no`, `never`, `!=`, `false`, `null`), and **Identifiers** exposes a severe geometric blind spot in geodesic angular velocity $\Delta\theta_t = \arccos(u_t^\top u_{t-1})$:

| Model | Split | Layer | Numeric `ROC-AUC` (`Lift@12.5%`) | Negation `ROC-AUC` (`Lift@12.5%`) | Identifier `ROC-AUC` (`Lift@12.5%`) |
|---|---|---:|---:|---:|---:|
| `OLMoE-1B-7B` | `val_prose` | `L2` | **`0.4012` (`0.19x`)** | **`0.3459` (`0.81x`)** | `0.5600` (`1.19x`) |
| `OLMoE-1B-7B` | `val_math` | `L2` | **`0.3323` (`0.12x`)** | **`0.4569` (`0.59x`)** | `0.6914` (`1.74x`) |
| `OLMoE-1B-7B` | `val_code` | `L2` | **`0.4093` (`0.12x`)** | `0.5083` (`0.50x`) | `0.7216` (`1.39x`) |
| `OLMoE-1B-7B` | `val_mixed_switch` | `L2` | **`0.3478` (`0.14x`)** | **`0.3925` (`0.16x`)** | `0.6464` (`1.30x`) |
| `DeepSeek-V2-Lite` | `val_prose` | `L2` | **`0.0537` (`0.02x`)** | **`0.3327` (`0.66x`)** | `0.7429` (`2.13x`) |
| `DeepSeek-V2-Lite` | `val_math` | `L2` | **`0.1270` (`0.05x`)** | **`0.4290` (`1.37x`)** | `0.7943` (`2.66x`) |
| `DeepSeek-V2-Lite` | `val_code` | `L2` | **`0.1299` (`0.10x`)** | **`0.4610` (`0.22x`)** | `0.7251` (`1.79x`) |
| `DeepSeek-V2-Lite` | `val_mixed_switch` | `L2` | **`0.1173` (`0.10x`)** | **`0.3538` (`0.47x`)** | `0.7732` (`2.37x`) |

---

## 4. Uncurved Pre-Registered Verdict: **STAGE-0 HARD KILL**

1. **Gate 1 Confirmed (`Dey et al., ACL 2026` Reproduced):** Raw Layer-0 unit-sphere embeddings concentrate only **`20.08%`** (`OLMoE`) and **`24.23%`** (`DeepSeek`) energy in the bottom `12.5%` `RFFT` modes (`20.08%` / `24.16%` `Haar DWT`), and once static cone offset (`DC k=0`) is separated out, their oscillatory AC energy is **`11.09%`** (`OLMoE`) and **`11.49%`** (`DeepSeek`) — statistically indistinguishable from the theoretical **`11.111%` (`7/63`)** isotropic white-noise floor.
2. **Gate 2 Failed (`< 65%–70%` Shallow Unit-Sphere Spectral Concentration):**
   - Across `L1..L4`, unit-sphere trajectories reach at most **`37.68%`** (`OLMoE L1`; `33.78%` at `L2`) and **`52.28%`** (`DeepSeek L4`; `45.72%` at `L2`) — **failing the pre-registered `>= 65%–70%` Stage-0 bar on both architectures across every domain**.
   - **Physical Cause (Anisotropy vs. True Carrier Wave):** While isolated causal attention deltas ($\Delta_{\text{attn}}^{(\ell)}$) are strongly low-pass (`61.46%` on `OLMoE L1`, `74.59%` on `DeepSeek L1`), the full residual trajectory $h_t^{(\ell)} = e_t + \sum_{j \le \ell} (\Delta_{\text{attn}}^{(j)} + \Delta_{\text{mlp}}^{(j)})$ is dominated by per-token lexical embeddings and pointwise MLP/MoE updates. Stripping out the static `k = 0` narrow-cone mean (`22.5%–41.6%` DC energy) reveals that **true oscillatory wave modes (`AC 7/63`) capture only `12.1%–18.7%` of temporal trajectory variance at `L1..L4`**, leaving **`> 81%` of token-to-token trajectory energy in high frequencies (`k >= 4`)** with `59°–73°` (`1.03–1.27 rad`) jumps per token.
3. **Gate 3 Sub-Class Failure (`Δθ_t` Anti-Selects Numbers and Negations):** While shallow $\Delta\theta_t$ correlates with overall surprisal (`ρ = +0.3505` on `OLMoE L4`) and selects rare subword identifiers (`AUC = 0.69–0.79`), digit tokens cluster tightly in a low-angle numeric subspace (`ROC-AUC = 0.054–0.409`, `Lift@12.5% = 0.02x–0.19x` at `L2` — **5x to 50x worse than random**) and negations sit smoothly inside the grammatical cone (`ROC-AUC = 0.333–0.508`). An angular-velocity gate would therefore systematically route multi-digit numbers (`8080` vs `8081`) and negations (`not`) *into* the lossy low-pass wave pool rather than bypassing them.

Per `BLUEPRINT.md` Section 3 and `AGENTS.md` Rule #3 (`Zero-Curve Technical Integrity`), execution stops cleanly at **Stage 0 (`HARD KILL`)** without moving goalposts or burning Stage-1 training compute on a falsified physical premise.
