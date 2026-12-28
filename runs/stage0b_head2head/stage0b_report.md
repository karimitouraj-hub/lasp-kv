# Stage 0B — `8.0x` Head-to-Head Report: Angle 6A (`EntropyMux`) vs. Angle 6B (`AttnKV-Wave`)

- **Total Wall-Clock Time:** `1447.6s` (`$0.00` cloud spend, strictly read-only on `ssd_moe`)
- **Strict `8.000x` Budget:** `256` prefix tokens $\to$ strictly **`32` active Layer-0 slots (`6A`)** or **`32` stored KV/MLA vectors per layer (`6B`)**
- **Zero Continuation Leakage:** Compressors process *only* the `256`-token prefix; evaluated strictly out-of-sample on unseen `128`-token continuations across `4` domains + `20` multilingual & exact-literal needle probes (`English`, `Persian`, `Arabic`, `Chinese`, `Spanish`, `Code`).

---

## Model: `OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm MHA MoE)` (`175.3s`)

**Measured Tokenizer Script Density (`chars / token` on Needle Contexts):** `en`: `5.62`, `fa`: `1.34`, `ar`: `1.41`, `zh`: `0.67`, `code`: `3.30`, `es`: `3.60`

### A. Pooled Multi-Domain Continuation (`val_prose` + `val_math` + `val_code` + `val_mixed_switch`)

| Arm (`32 / 256 = 8.0x`) | Unseen Cont `KL` *(nats, lower=better)* | Prefix Benefit Retained | All Top-1 Agree | **Digit (`0–9`)** Agree | **Negation** Agree | **Identifier** Agree |
|---|---:|---:|---:|---:|---:|---:|
| `0_no_prefix` | **`0.6389`** | `0.0%` | `74.3%` | `54.1%` | `57.1%` | `67.1%` |
| `1_token_prune_8x` | **`0.5633`** | `11.3%` | `75.3%` | `55.9%` | `42.9%` | `69.3%` |
| `2_6A_unit_norm_mux_8x` | **`0.4990`** | `22.9%` | `75.9%` | `52.4%` | `57.1%` | `70.9%` |
| `3_6A_entropymux_8x` | **`0.5576`** | `14.1%` | `75.0%` | `53.5%` | `57.1%` | `69.6%` |
| `4_6B_postrope_no_anchor_8x` | **`0.6523`** | `-3.7%` | `70.9%` | `50.6%` | `57.1%` | `62.7%` |
| `5_6B_prerope_no_anchor_8x` | **`0.6195`** | `1.6%` | `71.2%` | `48.8%` | `57.1%` | `64.2%` |
| `6_6B_attnkv_wave_8x` | **`0.3954`** | `43.0%` | `79.3%` | `60.6%` | `71.4%` | `74.0%` |
| `7_6B_direct_32kv_slots_8x` | **`0.4162`** | `41.6%` | `77.6%` | `57.6%` | `85.7%` | `74.0%` |

### B. Multilingual + Disaggregated Exact-Needle QA (`20` Contexts: `en`, `fa`, `ar`, `zh`, `es`, `code`)

| Arm (`32 / 256 = 8.0x`) | Answer `KL` | Overall Answer Acc | Teacher Agree | **Digits (`0–9`)** | **Negations** | **Identifiers** | **Multilingual (`fa/ar/zh/es`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_teacher_1x` | `0.0000` | **`85.8%`** | `100.0%` | **`75.0%`** | **`90.0%`** | **`95.8%`** | **`86.7%`** |
| `0_no_prefix` | `2.5776` | **`35.2%`** | `42.8%` | **`5.6%`** | **`50.0%`** | **`25.3%`** | **`64.1%`** |
| `1_token_prune_8x` | `1.4633` | **`53.7%`** | `63.7%` | **`69.4%`** | **`50.0%`** | **`21.7%`** | **`64.1%`** |
| `2_6A_unit_norm_mux_8x` | `2.0260` | **`40.2%`** | `45.2%` | **`22.2%`** | **`50.0%`** | **`25.3%`** | **`64.1%`** |
| `3_6A_entropymux_8x` | `2.1499` | **`30.5%`** | `39.7%` | **`13.9%`** | **`30.0%`** | **`19.1%`** | **`60.1%`** |
| `4_6B_postrope_no_anchor_8x` | `2.6474` | **`33.0%`** | `45.5%` | **`5.6%`** | **`50.0%`** | **`25.3%`** | **`55.1%`** |
| `5_6B_prerope_no_anchor_8x` | `2.7170` | **`31.6%`** | `44.1%` | **`5.6%`** | **`50.0%`** | **`25.3%`** | **`49.4%`** |
| `6_6B_attnkv_wave_8x` | `0.8428` | **`62.0%`** | `74.5%` | **`61.1%`** | **`70.0%`** | **`55.6%`** | **`60.1%`** |
| `7_6B_direct_32kv_slots_8x` | `0.8107` | **`63.7%`** | `71.2%` | **`61.1%`** | **`70.0%`** | **`59.2%`** | **`64.1%`** |

---

## Model: `DeepSeek-V2-Lite (15.7B, 27L, 512-D MLA + YaRN + Shared Experts)` (`1246.8s`)

**Measured Tokenizer Script Density (`chars / token` on Needle Contexts):** `en`: `5.80`, `fa`: `1.18`, `ar`: `1.15`, `zh`: `1.54`, `code`: `3.25`, `es`: `3.99`

### A. Pooled Multi-Domain Continuation (`val_prose` + `val_math` + `val_code` + `val_mixed_switch`)

| Arm (`32 / 256 = 8.0x`) | Unseen Cont `KL` *(nats, lower=better)* | Prefix Benefit Retained | All Top-1 Agree | **Digit (`0–9`)** Agree | **Negation** Agree | **Identifier** Agree |
|---|---:|---:|---:|---:|---:|---:|
| `0_no_prefix` | **`0.6207`** | `0.0%` | `76.4%` | `67.0%` | `66.7%` | `66.7%` |
| `1_token_prune_8x` | **`0.5710`** | `6.8%` | `76.9%` | `73.6%` | `66.7%` | `66.7%` |
| `2_6A_unit_norm_mux_8x` | **`0.5903`** | `4.0%` | `74.5%` | `69.8%` | `66.7%` | `60.8%` |
| `3_6A_entropymux_8x` | **`0.6793`** | `-12.0%` | `72.2%` | `62.3%` | `66.7%` | `58.2%` |
| `4_6B_postrope_no_anchor_8x` | **`1.0660`** | `-75.3%` | `65.8%` | `62.3%` | `66.7%` | `51.8%` |
| `5_6B_prerope_no_anchor_8x` | **`0.8664`** | `-43.3%` | `68.3%` | `67.0%` | `83.3%` | `55.9%` |
| `6_6B_attnkv_wave_8x` | **`0.3789`** | `37.5%` | `82.1%` | `77.4%` | `83.3%` | `73.7%` |
| `7_6B_direct_32kv_slots_8x` | **`0.4066`** | `34.1%` | `82.0%` | `78.3%` | `83.3%` | `71.9%` |

### B. Multilingual + Disaggregated Exact-Needle QA (`20` Contexts: `en`, `fa`, `ar`, `zh`, `es`, `code`)

| Arm (`32 / 256 = 8.0x`) | Answer `KL` | Overall Answer Acc | Teacher Agree | **Digits (`0–9`)** | **Negations** | **Identifiers** | **Multilingual (`fa/ar/zh/es`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_teacher_1x` | `0.0000` | **`91.9%`** | `100.0%` | **`92.5%`** | **`80.0%`** | **`95.8%`** | **`100.0%`** |
| `0_no_prefix` | `2.3595` | **`26.9%`** | `33.7%` | **`25.6%`** | **`0.0%`** | **`24.0%`** | **`57.7%`** |
| `1_token_prune_8x` | `1.8615` | **`50.5%`** | `55.1%` | **`74.4%`** | **`40.0%`** | **`25.0%`** | **`52.7%`** |
| `2_6A_unit_norm_mux_8x` | `2.1108` | **`34.3%`** | `35.3%` | **`40.0%`** | **`20.0%`** | **`20.8%`** | **`52.7%`** |
| `3_6A_entropymux_8x` | `2.2788` | **`34.2%`** | `36.5%` | **`41.1%`** | **`20.0%`** | **`20.8%`** | **`51.0%`** |
| `4_6B_postrope_no_anchor_8x` | `2.4191` | **`26.7%`** | `29.8%` | **`28.9%`** | **`20.0%`** | **`20.8%`** | **`35.3%`** |
| `5_6B_prerope_no_anchor_8x` | `1.8965` | **`38.0%`** | `46.0%` | **`38.3%`** | **`20.0%`** | **`32.3%`** | **`60.0%`** |
| `6_6B_attnkv_wave_8x` | `1.2824` | **`58.2%`** | `61.8%` | **`85.0%`** | **`40.0%`** | **`37.5%`** | **`61.0%`** |
| `7_6B_direct_32kv_slots_8x` | `1.4182` | **`66.7%`** | `70.3%` | **`94.4%`** | **`60.0%`** | **`40.6%`** | **`61.0%`** |

