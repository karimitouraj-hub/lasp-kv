# SphereWave — Complete Stage-0 Negative-Result Dossier
**Preprint Blueprint + `"Kill-or-Crown"` Episode #1 Production Notes + Extracted Gates**

- **Date Recorded:** `2026-12-27`
- **Author:** Touraj Karimi (`Independent Researcher`, ORCID: `https://orcid.org/0009-0000-1745-7857`)
- **Primary Empirical Artifacts:**
  - Diagnostic Script: `C:\Users\karim\spherewave\scripts\run_stage0_physics.py`
  - Raw Metrics JSON (`262 KB`): `C:\Users\karim\spherewave\runs\stage0_physics\stage0_physics_report.json`
  - Summary Tables: `C:\Users\karim\spherewave\runs\stage0_physics\stage0_physics_report.md`
  - Original Pre-Registered Spec: `C:\Users\karim\spherewave\BLUEPRINT.md`
- **Compute & Cost:** `111.0 seconds` wall-clock on a single consumer `NVIDIA GeForce RTX 5080 (16 GB)`, `0` training steps, `$0.00` cloud spend, `131,072` held-out tokens (`2,048` disjoint `W = 64` windows across `4` domains and `2` frozen MoE architectures: `OLMoE-1B-7B-0924` [`6.9B`] and `DeepSeek-V2-Lite` [`15.7B`]).

---

## Part I — Short Negative-Result Preprint Blueprint (4–5 Pages, Workshop / arXiv Ready)

### Working Title
> **Why Wave-Packet Context Compression Fails on Shallow LLM Trajectories: Residual Cone Anisotropy and Angular Anti-Selection of Numeric Literals**

### Draft Abstract
Recent work by Dey et al. (ACL 2026) demonstrated that discrete wavelet transforms applied directly to Layer-0 soft prompts exhibit flat spectral energy and yield no compression advantage over vanilla prompt tuning. A natural counter-hypothesis—motivated by strong low-frequency structure reported inside rotary attention tensors (*FourierAttention*, *FourierCompress*)—is that raw token embeddings require 1–4 shallow layers of $2\pi$ rotary self-attention (`RoPE`) projected onto the unit hypersphere $S^{d-1}$ before low-frequency semantic carrier waves emerge, while high-surprisal exact literals (digits, identifiers, negations) can bypass wave pooling via geodesic angular-velocity spikes $\Delta\theta_t = \arccos(u_t^\top u_{t-1})$.

We pre-register and test this hypothesis across `131,072` multi-domain tokens (prose, math, source code, and rapid domain switches) on frozen `OLMoE-1B-7B` (`6.9B`, QK-Norm RoPE) and `DeepSeek-V2-Lite` (`15.7B`, Multi-Head Latent Attention + YaRN) and report a **decisive negative result** driven by two distinct geometric mechanisms:
1. **Anisotropy Illusion vs. True Carrier Waves:** While isolated causal attention updates ($\Delta_{\text{attn}}^{(1)}$) are genuinely low-pass (`61.46%` and `74.59%` of Parseval energy in the bottom `12.5%` Fourier modes), the full residual trajectory $h_t^{(\ell)} = e_t + \sum_{j \le \ell}(\Delta_{\text{attn}}^{(j)} + \Delta_{\text{mlp}}^{(j)})$ remains dominated by orthogonal lexical embeddings and pointwise FFN jumps (`37.68%` best shallow concentration on `OLMoE`, `52.28%` on `DeepSeek`, failing our pre-registered `65%–70%` gate). Decomposing `RFFT` energy into the static `k = 0` narrow-cone offset (`22.5%–41.6%`) versus oscillatory `AC` modes (`k >= 1`) reveals that **true low-frequency carrier waves capture only `12.14%–18.71%` of shallow trajectory variance** (barely above the **`11.11%` [`7/63`] isotropic white-noise floor**), leaving **`> 81%` of token-to-token variation in sharp `59°–73°` high-frequency transitions**.
2. **Geometric Anti-Selection of Digits and Negations:** Although shallow geodesic angular velocity $\Delta\theta_t$ correlates positively with aggregate token surprisal ($\rho = +0.351$) and isolates rare code identifiers (`ROC-AUC = 0.69–0.79`), disaggregating exact literals by symbol class reveals severe **anti-selection** on numeric digits (`ROC-AUC = 0.332–0.409` on `OLMoE L2`; **`0.054–0.130` on `DeepSeek L2`**, up to **`50x` worse than random selection** at a `12.5%` bypass budget) and grammatical negations (`ROC-AUC = 0.333–0.508`). Consecutive digit tokens cluster tightly inside a low-angle numeric subspace, causing any angular-jump gate to systematically route exact numbers and negations *into* the lossy low-pass pool.

### Paper Section Outline & Core Contributions
1. **Introduction & Reconciliation of Prior Literature (`1.0 page`):**
   - Reconciles the apparent contradiction between **Dey et al. (ACL 2026)** (flat wavelet spectrum on Layer-0 prompts) and **Liu et al. (`arXiv:2506.11886`, *FourierAttention*) / Ma et al. (`arXiv:2510.16418`, *FourierCompress*)** (strong low-frequency concentration in attention/KV sub-tensors).
   - Shows both observations are simultaneously true because *isolated attention outputs* ($\Delta_{\text{attn}}$) act as causal low-pass filters (`61.5%–74.6%` low-frequency energy), whereas *residual hidden states* ($h_t$) preserve high-frequency per-token lexical orthogonality across layers.
2. **Exact Orthonormal Spectral & Geodesic Diagnostic Methodology (`1.0 page`):**
   - Windowed Parseval-verified 1D `RFFT` (`W = 64`, exact `8 / 64 = 12.500%` real Fourier DOFs: `F[0]`, `Re/Im(F[1..3])`, $\sqrt{2}\text{Re}(F[4])$) cross-checked against `3`-level orthonormal Haar `DWT` (`8 / 64` scaling DOFs).
   - **Mandatory Anisotropy Controls:** Separation of static cone offset (`DC k = 0`), oscillatory carrier energy (`AC 7/63` vs. `11.111%` white-noise baseline), and corpus-centered unit-sphere projection $(h_t - \mu) / \|h_t - \mu\|_2$.
   - Causal token surprisal $S_t = -\log P(x_t \mid x_{<t})$ paired with disaggregated literal retrieval (`Numeric [0-9]`, `Negations`, `Identifiers`).
3. **Empirical Findings Across `6.9B` QK-Norm and `15.7B` MLA Architectures (`1.5 pages`):**
   - **Table 1 (Layer-0 White-Noise Confirmation):** `OLMoE` Layer-0 `RFFT 12.5% = 20.08% ± 0.16%` (`AC 7/63 = 11.09%`); `DeepSeek-V2-Lite` Layer-0 `RFFT 12.5% = 24.23% ± 0.24%` (`AC 7/63 = 11.49%`) vs. theoretical white noise (`11.111%`).
   - **Table 2 (Shallow Residual vs. Attention-Delta Decomposition):** Demonstrates that rising total low-frequency energy across depth (`24.2% -> 52.3%` at `L4` -> `85.2%` at `L27` on `DeepSeek`) is predominantly **static narrow-cone anisotropy (`DC k = 0` rising from `14.4% -> 41.6% -> 79.9%`)**, while oscillatory `AC` energy never exceeds `18.7%` in shallow layers (`L1..L4`) or `26.5%` at any depth.
   - **Table 3 (The Numeric & Negation Blind Spot):** Full `ROC-AUC` and `Lift@12.5%` breakdown across `val_prose`, `val_math`, `val_code`, and `val_mixed_switch`, proving that aggregate correlation hides catastrophic digit anti-selection (`0.02x–0.19x` lift).
4. **Design Implications for Context & KV Compression (`0.75 page`):**
   - **Rule 1:** Time-domain per-channel linear filters (`RFFT`, `DWT`, flat pooling) cannot compress residual token trajectories because orthogonal vectors superposed within the *same* feature coordinates lose `(1 - 1/R)` energy (`87.5%` at `8:1`); compression into continuous slots requires **cross-channel subspace multiplexing with unconstrained radial norm** (consistent with Kuratov et al., ACL 2025).
   - **Rule 2:** Frequency/low-rank compression belongs on **attention sub-tensors (`KV` / `MLA` caches)** where $\Delta_{\text{attn}}$ is genuinely low-pass (`61%–75%`), **not** on Layer-0 residual embeddings.
   - **Rule 3:** Literal protection gates must use **true causal entropy + explicit symbolic token classes** rather than embedding step angles $\Delta\theta_t$.

---

## Part II — `"Kill-or-Crown"` Video / Social Series — Episode #1 Script & Beat Sheet

### Series Format Hook
> *"Tried this -> drawing from this research / built from scratch -> ran these exact pre-registered steps -> in the end it's a **HARD KILL** or a **HARD CROWN** because of XYZ."*

### Episode #1 Title Ideas
- **"Kill-or-Crown Ep. 1: Can You Compress Text 8x Into 2π Waves Before an LLM Reads It?"**
- **"Kill-or-Crown Ep. 1: Testing a Half-Asleep 2π Sphere-Wave Idea Against a 16B AI in 111 Seconds (\$0 Spent)"**

### 60–90 Second Visual Beat Sheet
1. **The Setup (`0:00–0:15` — The `17-Bit` Straw Problem):**
   - *"Every time you paste raw text or code into an AI, the tokenizer chops it into ~4.5 characters per token—basically sipping through a 17-bit straw—even though one microsecond inside the GPU, every slot is a `2,048`-dimensional `32,768`-bit continuous vector (`1,900x` wider)."*
2. **The Hypothesis & The Research Clash (`0:15–0:35`):**
   - *"Microsoft Research India dropped an ACL 2026 paper showing wavelets on raw Layer-0 prompts fail—just flat white noise. My hypothesis: of course Layer 0 is white noise, the words haven't talked to each other yet! What if we pass them through 2 layers of $2\pi$ rotary attention onto a unit sphere so prose turns into smooth carrier waves, and use sharp angular jumps ($\Delta\theta_t$) on the sphere to let exact numbers and variable names bypass the wave untouched?"*
3. **The Pre-Registered Anti-BS Gate (`0:35–0:50`):**
   - *"Instead of spending `\$2,000` and three days training a neural projector first and praying, we locked a zero-training Stage-0 physics gate: run `131,000` tokens of real prose, math, and code through frozen `OLMoE-7B` and `DeepSeek-V2-16B`. To survive Stage 0, shallow layers must pack `>= 65%` of their energy into the bottom `12.5%` wave modes, AND angular jumps must catch exact literals."*
4. **The Result (`0:50–1:20` — Two Brutal Plot Twists in `111` Seconds):**
   - **On-Screen Receipt #1 (The Fake Wave Trap):** *"Pure attention updates alone actually DID form smooth waves (`74.6%` low-frequency energy on DeepSeek Layer 1!). **BUT** inside the full residual stream, raw word vectors drowned it out (`37.7%` on OLMoE, `52.3%` on DeepSeek)—and once we stripped out the static `k=0` cone average, **real oscillatory waves held only `12%–18%` of the signal** (barely above `11.1%` white noise). Over `81%` of word-to-word meaning was sharp `60°–73°` jumps."*
   - **On-Screen Receipt #2 (The Number Trap):** *"Even crazier: angular jumps caught rare code variable names (`0.79 AUC`), **but scored `0.054 AUC` on digits (`0–9`)**—`50x` worse than flipping a coin! Why? Because all digits live clustered in the same tiny neighborhood on the sphere, so stepping `8 -> 0 -> 8 -> 1` barely changes the angle at all. Our gate would have thrown port `8081` and the word `'not'` straight into the lossy blender."*
5. **The Verdict Stamp (`1:20–1:30`):**
   - **Verdict:** **`HARD KILL`** (`111.0 seconds`, `\$0.00` burned).
   - **Cliffhanger for Ep. 2:** *"We killed the wave-on-tokens idea in under two minutes, discovered WHERE the `74.6%` wave actually lives inside attention, and built a literal-trap detector that almost every compression paper misses. Next episode: using those two gates to attack the bottleneck for real."*

---

## Part III — The Two Permanent Gates Extracted for Future Attacks

Every new candidate architecture attacking the discrete-token bottleneck must clear **both** pre-flight gates (`< 10 minutes`, `\$0.00`) before any full training run:

1. **Gate A — The Anti-`Atlas3` Frozen-Manifold Capacity Gate (`Kuratov Upper-Bound Probe`):**
   - Before training an amortized encoder, verify via direct `200`-step per-batch vector optimization on the frozen target LLM (`OLMoE` / `DeepSeek`) that $K = N / R$ unconstrained continuous slots (or compressed KV/MLA states) *physically possess the manifold capacity* to reconstruct the target continuation at `< 0.05` KL and `>= 99%` exact literal fidelity. If per-sample direct optimization cannot hold it, **no neural encoder ever will (`HARD KILL` in 10 min)**.
2. **Gate B — The `SphereWave` Anisotropy & Disaggregated Literal Gate:**
   - **B1 (Anisotropy Separation):** Never report total low-rank / spectral retention without stripping out `DC k = 0` / static mean-cone offset (`AC` retention above white noise).
   - **B2 (Disaggregated Critical Token Recall):** Never report aggregate PPL, aggregate BLEU, or aggregate literal `AUC` alone. Always report **separate exact-match / retrieval recall** on:
     1. **Numeric Digits (`0–9`, multi-digit ports, floats, dates)**
     2. **Polarity / Negations & Comparators (`not`, `never`, `false`, `null`, `!=`, `<=`)**
     3. **Identifiers / UUIDs / OOV Multilingual Spans**
