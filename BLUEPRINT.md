# SphereWave — Phase 2 Blueprint (`Kill-or-Crown` Research + `Loomgraph` Live Chat Tool)

**Workspace Root:** `C:\Users\karim\spherewave`  
**Prior Shipped Foundation:**
- **Paper #1 (`ssd_moe`, Published DOI `10.5281/zenodo.25641515`):** `C:\Users\karim\ssd_moe` *(STRICTLY READ-ONLY — reuse its downloaded models & packed shards in place; never modify any file inside `ssd_moe`)*
- **`loomcodec` (`104/104` passing tests):** `C:\Users\karim\loomcodec` *(Structured JSON/DAG BPE-firewalled codec)*
- **PocketDocket & Phase 3 (`hetero_moe` 3-Node Fabric):** `C:\Users\karim\PocketDocket\POCKET_DOCKET.md`
- **Originating Brainstorm Thread:** `conversation://baa882a2-d966-4ec7-b0d6-a1b86b057c58`

---

## 1. The Core Problem & Kill-or-Crown Thesis

Plain-text prompt tools hit an information-theoretic brick wall (`~4.5–5.5 chars/token` $\approx$ `17.2-bit` discrete token ID straw) on **raw plain English and raw unwrapped code files**. Meanwhile, one microsecond inside a local open-weight LLM (`Qwen3`, `DeepSeek-V2-Lite`, `OLMoE`), every input slot is a **`2,048`-dimensional `BF16` continuous vector (`32,768 bits` = `1,900x` higher raw bit capacity)**.

Existing attempts to compress continuous text prompts hit two opposite failure modes:
1. **Microsoft Research India's 2026 Negative Result** (*"Do Soft Prompts Have Useful Wavelet Structure? Negative Evidence In A Controlled Setup"*, Soumyadeep Dey, Srikanth Tenneti, Bamdev Mishra, Shobhit Niranjan, Mayur Datar, ACL 2026 *Workshop on Insights from Negative Results in NLP*): Applied Discrete Wavelet Transforms (DWT) directly to **Layer-0 soft prompts / raw embeddings**, observed flat white-noise energy across bands, and reported a negative result.
   - **Why it failed (Missing Physics):** At Layer 0, words have not interacted with neighbors—adjacent dictionary vectors are uncorrelated orthogonal arrows (white noise, not a wave). After just **2 shallow layers of $2\pi$ rotary self-attention (`RoPE`) normalized onto the unit hypersphere $S^{d-1}$**, semantic trajectories become smooth curves whose energy concentrates heavily in low Fourier modes (corroborated on activations/KV by *FourierCompress*, `arXiv:2510.16418`, and *FourierAttention*, `arXiv:2506.11886`).
2. **Sentence-Concept / Flat Mean-Pool Compressors** (Meta *Large Concept Models*, `arXiv:2412.08821`; flat soft-token pooling): Keep only Frequency $0$ (the flat average vector), discarding $2\pi$ phase (word order) and high-frequency transitions—causing exact numbers (`8080` vs `8081`), UUIDs, negations, and code identifiers to blur into mush.

### How `SphereWave` Closes the Loop
1. **2-Layer Unit-Hypersphere Trajectory Smoother (`nGPT` Geometry):** Maps raw input embeddings $e_{1:N}$ through 2 lightweight causal RoPE layers with strict unit-norm projection $u_t = h_t / \|h_t\|_2 \in S^{d-1}$.
2. **$2\pi$ Complex Fourier Carrier Waves:** Over windows $u_{1:W}$ ($W = 32\text{ or }64$), 1D `RFFT` retains the top $K \ll W$ complex modes $F_k = A_k e^{i\phi_k}$ (both real & imaginary parts, preserving $2\pi$ phase / sequential order across $W$ words in $2K$ or $K$ projected vectors).
3. **Angular-Velocity Exact-Literal Spike Bypass:** Geodesic step angle on the sphere $\Delta\theta_t = \arccos(\mathrm{clip}(u_t^\top u_{t-1}, -1, 1))$ spikes wherever an unpredictable literal occurs (numbers, variable names, hex hashes, negations). High-$\Delta\theta_t$ tokens bypass wave compression as **exact frozen Layer-0 embeddings** interleaved in causal order—keeping total active context slots at **`N / 8` to `N / 6` (`6x–8x` compression)** with **zero blur on exact literals**.

---

## 2. Local Read-Only Assets Already on Disk (`$0.00` Cloud Spend)

Reuse directly from `C:\Users\karim\ssd_moe` (**read-only**, do not copy multi-GB weights):
- **Frozen Models:**
  - `C:\Users\karim\ssd_moe\models\OLMoE-1B-7B-0924` (`6.9B`, `16` layers, `d_model = 2048`)
  - `C:\Users\karim\ssd_moe\models\DeepSeek-V2-Lite` (`15.7B`, `27` layers, MLA + `2` Shared Experts, `d_model = 2048`)
  - *(Optional dense backbone comparison)*: `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B` if needed for dense vs. MoE universality.
- **Disjoint Multi-Domain Token Shards (`FineWeb-Edu` Prose + `FineMath-3plus` Math + `github-code-clean` Code):**
  - `C:\Users\karim\ssd_moe\data\packed\` (`OLMoE` BPE, `30M` train / `2.0M` disjoint val across `4` splits)
  - `C:\Users\karim\ssd_moe\data\packed_deepseek\` (`DeepSeek` BPE, `3.0M` train / `400k` disjoint val)
- **CUDA Python Environment:** Either create `C:\Users\karim\spherewave\.venv` with CUDA PyTorch or invoke `C:\Users\karim\ssd_moe\.venv\Scripts\python.exe` (`Python 3.13.12`, `torch 2.12.1+cu130` BF16 on `NVIDIA GeForce RTX 5080 16GB`).

---

## 3. Pre-Registered "Kill-or-Crown" Execution Stages

### Stage 0 — 15-Minute Zero-Training Physics Diagnostic (`scripts/run_stage0_physics.py`)
Feed real prose, math, and raw Python/TypeScript code through frozen local layers (`0` training steps):
1. **Reproduce Dey et al. (ACL 2026) at Layer 0:** Measure 1D `RFFT` spectral energy concentration across `W = 64` windows on raw Layer-0 embeddings $e_t / \|e_t\|_2$ (confirm flat white-noise spectrum: `< 35%` energy in bottom `12.5%` modes).
2. **Test Unit-Sphere Wave Emergence at Shallow Layers (`Layer 1..4`):** Measure `RFFT` energy concentration in bottom `12.5%` (`1/8th`) modes on $u_t^{(\ell)} = h_t^{(\ell)} / \|h_t^{(\ell)}\|_2$.
3. **Test Angular-Velocity Spike Correlation:** Measure correlation / precision-recall of $\Delta\theta_t = \arccos(u_t^\top u_{t-1})$ against true token surprisal ($-\log P(x_t \mid x_{<t})$) and exact numeric/identifier/code spans.
- **Stage-0 Gate:** If shallow unit-sphere representations do NOT concentrate `>= 65%–70%` spectral energy in the bottom `12.5%` modes OR $\Delta\theta_t$ fails to isolate high-surprisal literals significantly above random, declare **HARD KILL** immediately.

### Stage 1 — 75-Minute Controlled `8.0x` Shootout (`2,048` Raw Tokens $\to$ `256` Active Layer-0 Slots)
Freeze `100%` of the target LLM and train only the lightweight compressor/projector (`< 15M`–`25M` params) using chunked Self-Teacher Exact Full-Vocabulary KL Distillation ($D_{\mathrm{KL}}(P_{\text{teacher } 2048} \,\|\, P_{\text{student } 256})$ on `512`-token continuations following a `2,048`-token compressed prefix) across **4 strictly matched `256`-slot (`8.0x`) arms**:
1. **`arm1_text_prune`:** Keep `256 / 2,048` highest-surprisal discrete tokens (`LLMLingua`-style word dropping).
2. **`arm2_layer0_wavelet`:** Haar DWT / RFFT low-pass directly on Layer-0 embeddings + learned projector *(Dey et al., ACL 2026 baseline)*.
3. **`arm3_flat_concept_pool`:** 2-layer contextual encoder + flat `8:1` mean-pooling (`k = 0` DC average only; no $2\pi$ Fourier phase, no angular-spike bypass — *Meta LCM / ICAE baseline*).
4. **`arm4_spherewave`:** 2-layer unit-hypersphere smoother + $2\pi$ complex RFFT carrier modes + angular-velocity exact-literal spike bypass (**total carrier + spike slots strictly `== 256`**).

#### Hard Stage-1 Kill-or-Crown Verdict Table
| Benchmark Metric (`8.0x` Compression: `2,048 -> 256` Slots) | **HARD CROWN** *(Proceed to Stage 2 & `Loomgraph` Tool)* | **HARD KILL** *(Stop & Record Honest Negative Result)* |
|---|---|---|
| **1. Held-Out Continuation KL & ΔPPL** *(Prose, Math, Code)* | Beats **all 3 baselines** (`Arms 1, 2, 3`) across domains | Loses to Flat Concept Pool (`Arm 3`) or Layer-0 Wavelet (`Arm 2`) |
| **2. Exact Literal / Needle Recall** *(Exact ports, UUIDs, Python identifiers, negations inside 2k context)* | **`>= 95.0%` exact match** at `6x–8x` compression | `< 85.0%` exact match |
| **3. Net Wall-Clock TTFT & KV-Cache VRAM** *(including compressor forward time)* | **`>= 4.0x` net prefill speedup** at `8K` tokens & **`>= 6.0x` KV VRAM cut** | `< 2.0x` net prefill speedup |

### Stage 2 — Multi-Ratio (`4x`, `8x`, `12x`) & Dense + MoE Scaling + Paper #2 Package
- Evaluate across dense (`Qwen3`) and SSD-streamed MoE (`DeepSeek-V2-Lite` / `OLMoE`, measuring simultaneous `KV-VRAM` + `Direct-I/O NVMe` prefill byte savings), generate vector figures, and publish **Paper #2** (`Zenodo` + `arXiv`).

### Stage 3 — Live `Loomgraph` Chat-Tab Visual Tool Integration
- Expose a local OpenAI-compatible server (`http://127.0.0.1:8090/v1/chat/completions`) with a toggleable **`spherewave_compress`** tool / attachment handler for `Loomgraph`.
- **Visual Demo Target:** Dropping a `10,000`-token raw English doc or code file into `Loomgraph`'s Chat Tab visibly drops `Loomgraph`'s on-screen active context token counter from **`~10,000` $\to$ `~1,250` slots (`~8x` reduction)** while answering exact number, identifier, and summary questions live side-by-side.
