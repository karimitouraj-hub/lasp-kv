"""Stage 0 — Zero-Training Spectral & Angular-Velocity Diagnostic.

Pre-registered tests (0 training steps, frozen BF16 checkpoints):
1. Reproduce Dey et al. (ACL 2026) at Layer 0:
   Measure 1D RFFT (and 3-level Haar DWT) spectral energy concentration across W = 64
   windows on raw Layer-0 unit-norm embeddings e_t / ||e_t||_2 (confirm flat white-noise
   spectrum: < 35% energy in bottom 12.5% modes).
2. Test Unit-Sphere Wave Emergence at Shallow Layers (Layer 1..4, plus deeper reference layers):
   Measure RFFT energy concentration in bottom 12.5% (8 / 64 exact Parseval DOFs) on
   u_t^(l) = h_t^(l) / ||h_t^(l)||_2, alongside rigorous anisotropy controls:
   - DC k=0 fraction (static cone mean / flat mean-pooling component)
   - AC-only oscillatory fraction (7 / 63 lowest oscillatory modes vs 11.11% white-noise floor)
   - Corpus-centered unit-sphere (h_t^(l) - mu^(l)) / ||h_t^(l) - mu^(l)||_2
   - Post-attention sublayer states & pure attention updates
3. Test Angular-Velocity Spike Correlation:
   Measure Pearson r, Spearman rho, ROC-AUC, PR-AUC, and Top-12.5% Enrichment Lift of
   geodesic step angle Delta_theta_t = arccos(clip(u_t^T u_{t-1}, -1, 1)) (and local
   high-pass wave residual ||u_t - u_hat_t||_2) against true causal LLM token surprisal
   S_t = -log P(x_t | x_{<t}) and exact numeric / identifier / negation literal tokens.

Stage-0 Pre-Registered Falsification Criteria:
- Layer 0 bottom 12.5% energy < 35% (reproducing Dey et al., ACL 2026)
- Shallow unit-sphere (Layer 1..4) bottom 12.5% spectral energy >= 65%-70%
- Delta_theta_t isolates high-surprisal tokens & unpredictable exact literals
  significantly above random.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from tokenizers import Tokenizer

SPHEREWAVE_ROOT = Path(__file__).resolve().parents[1]
SSD_MOE_ROOT = Path(os.environ.get("SSD_MOE_ROOT", str(SPHEREWAVE_ROOT.parent / "ssd_moe")))
sys.path.insert(0, str(SSD_MOE_ROOT))

from ssd_moe.data import VAL_SPLITS, PackedSplit
from ssd_moe.deepseek import DeepSeekTransformer, load_pretrained_deepseek
from ssd_moe.olmoe import OLMoETransformer, load_pretrained_olmoe


OUT_DIR = SPHEREWAVE_ROOT / "runs" / "stage0_physics"

COMMON_FUNCTION_WORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
    "people", "into", "year", "your", "good", "some", "could", "them", "see", "other",
    "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first", "well", "way",
    "even", "new", "want", "because", "any", "these", "give", "day", "most", "us",
    "is", "are", "was", "were", "been", "has", "had", "did", "may", "might",
    "must", "shall", "should", "where", "while", "each", "more", "very", "such",
})

CODE_SYNTAX_KEYWORDS = frozenset({
    "def", "class", "return", "import", "from", "if", "elif", "else", "for", "while",
    "try", "except", "finally", "with", "as", "pass", "break", "continue", "yield",
    "lambda", "raise", "assert", "global", "nonlocal", "del", "True", "true",
    " self", "self", "this", "const", "let", "var", "function", "async", "await",
    "export", "default", "interface", "type", "public", "private", "protected",
    "static", "void", "int", "float", "double", "char", "bool", "string", "str",
    "list", "dict", "set", "tuple", "struct", "enum", "impl", "fn", "pub", "mut",
    "match", "case", "switch", "new", "include", "using", "namespace", "package",
})

NEGATION_TOKENS = frozenset({
    "not", "no", "never", "none", "null", "nil", "false", "nan",
    "!=", "!==", "!", "~", "neither", "nor", "without", "n't", "nt",
    "cannot", "cant", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
})

DIGIT_RE = re.compile(r"[0-9]")
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def classify_vocab_tokens(tokenizer: Tokenizer, vocab_size: int) -> dict[str, np.ndarray]:
    """Deterministically classify every token ID into literal categories."""
    is_numeric = np.zeros(vocab_size, dtype=bool)
    is_negation = np.zeros(vocab_size, dtype=bool)
    is_identifier = np.zeros(vocab_size, dtype=bool)
    is_whitespace_or_punct = np.zeros(vocab_size, dtype=bool)

    actual_vocab = min(vocab_size, tokenizer.get_vocab_size())
    for tid in range(actual_vocab):
        s = tokenizer.decode([tid], skip_special_tokens=False)
        stripped = s.strip()
        if not stripped:
            is_whitespace_or_punct[tid] = True
            continue
        low = stripped.lower()
        if low in NEGATION_TOKENS or s.lower() in ("n't", " not", " no", " never", " none", " false", " null"):
            is_negation[tid] = True
        if DIGIT_RE.search(stripped):
            is_numeric[tid] = True
        if IDENT_RE.match(stripped):
            has_underscore = "_" in stripped
            has_mixed_case = (not stripped.islower()) and (not stripped.isupper()) and len(stripped) >= 2
            is_all_caps_const = stripped.isupper() and len(stripped) >= 2
            is_nontrivial_word = (
                len(stripped) >= 4
                and low not in COMMON_FUNCTION_WORDS
                and stripped not in CODE_SYNTAX_KEYWORDS
                and low not in CODE_SYNTAX_KEYWORDS
            )
            if has_underscore or has_mixed_case or (is_all_caps_const and low not in COMMON_FUNCTION_WORDS):
                is_identifier[tid] = True
            elif is_nontrivial_word and not s.startswith(" "):
                # Subword continuation or unspaced code identifier
                is_identifier[tid] = True
        elif all(not ch.isalnum() for ch in stripped):
            is_whitespace_or_punct[tid] = True

    is_exact_literal = is_numeric | is_negation | is_identifier
    return {
        "is_numeric": is_numeric,
        "is_negation": is_negation,
        "is_identifier": is_identifier,
        "is_exact_literal": is_exact_literal,
        "is_whitespace_or_punct": is_whitespace_or_punct,
    }


def unit_sphere(h: Tensor, eps: float = 1e-12) -> Tensor:
    """Project hidden states onto S^{d-1} in FP32."""
    hf = h.float()
    return hf / hf.norm(dim=-1, keepdim=True).clamp_min(eps)


def compute_window_spectral_metrics(u_win: Tensor) -> dict[str, Tensor]:
    """Compute exact Parseval 1D RFFT and 3-level Haar DWT spectral concentration on W=64 windows.

    Args:
        u_win: FP32 tensor of shape [N_win, W=64, D] with ||u_win[n, t, :]||_2 == 1.

    Returns:
        Per-window tensors [N_win] for each spectral metric, plus [N_win, 33] mode energy distribution.
    """
    n_win, w, _ = u_win.shape
    if w != 64:
        raise ValueError(f"Expected W=64 window size, got {w}")

    # Orthonormal 1D RFFT along time axis W=64 -> [N_win, 33, D] complex64
    f = torch.fft.rfft(u_win, dim=1, norm="ortho")
    mag2 = (f.real.pow(2) + f.imag.pow(2)).sum(dim=-1)  # [N_win, 33]

    # Parseval weights for real-input ortho RFFT of even length W=64:
    # k=0 has weight 1, k=1..31 have weight 2 (+k and -k conjugates), k=32 (Nyquist) has weight 1
    weights = torch.ones(w // 2 + 1, device=u_win.device, dtype=torch.float32)
    weights[1:-1] = 2.0
    mode_energy = mag2 * weights.unsqueeze(0)  # [N_win, 33]
    total_energy = mode_energy.sum(dim=-1)  # [N_win], must equal 64.0

    max_parseval_err = (total_energy - float(w)).abs().max().item()
    if max_parseval_err > 1e-2:
        raise RuntimeError(f"Parseval check failed on unit-sphere window: max err = {max_parseval_err}")

    # Exact 8 / 64 = 12.500% orthonormal real Fourier DOFs:
    # 1 DOF from F[0] (DC) + 6 DOFs from F[1..3] (Re & Im) + 1 DOF from sqrt(2)*Re(F[4]) (cosine k=4)
    cos_k4_energy = 2.0 * f[:, 4, :].real.pow(2).sum(dim=-1)
    e_8of64 = mode_energy[:, 0] + mode_energy[:, 1:4].sum(dim=-1) + cos_k4_energy
    rfft_12p5 = e_8of64 / total_energy

    # Also record whole-bin boundaries k=0..3 (7/64 = 10.94%) and k=0..4 (9/64 = 14.06%)
    rfft_bins_0_3 = mode_energy[:, :4].sum(dim=-1) / total_energy
    rfft_bins_0_4 = mode_energy[:, :5].sum(dim=-1) / total_energy

    # Also record bottom 25% (16/64 DOFs: k=0, k=1..7, Re(k=8))
    cos_k8_energy = 2.0 * f[:, 8, :].real.pow(2).sum(dim=-1)
    e_16of64 = mode_energy[:, 0] + mode_energy[:, 1:8].sum(dim=-1) + cos_k8_energy
    rfft_25p0 = e_16of64 / total_energy

    # DC k=0 fraction & AC-only oscillatory concentration (7/63 = 11.111% white-noise baseline)
    dc_k0 = mode_energy[:, 0] / total_energy
    ac_total = (total_energy - mode_energy[:, 0]).clamp_min(1e-12)
    ac_7of63 = (mode_energy[:, 1:4].sum(dim=-1) + cos_k4_energy) / ac_total

    # Exact 8-DOF low-pass wave reconstruction u_hat [N_win, 64, D] for per-token high-pass residual
    f_low = torch.zeros_like(f)
    f_low[:, :4, :] = f[:, :4, :]
    f_low[:, 4, :] = torch.complex(f[:, 4, :].real, torch.zeros_like(f[:, 4, :].imag))
    u_hat = torch.fft.irfft(f_low, n=w, dim=1, norm="ortho")
    highpass_res_norm = (u_win - u_hat).norm(dim=-1)  # [N_win, 64]

    # 3-level orthonormal Haar DWT coarse scaling energy (64 -> 8 blocks of length 8 = 12.50% DOFs)
    # Scaling coeff a_m = (1 / sqrt(8)) * sum_{r=0..7} u_{8m + r}
    haar_coarse = u_win.view(n_win, 8, 8, -1).sum(dim=2) / math.sqrt(8.0)  # [N_win, 8, D]
    haar_12p5 = haar_coarse.pow(2).sum(dim=(1, 2)) / total_energy

    return {
        "rfft_12p5": rfft_12p5,
        "rfft_bins_0_3_10p94": rfft_bins_0_3,
        "rfft_bins_0_4_14p06": rfft_bins_0_4,
        "rfft_25p0": rfft_25p0,
        "haar_dwt_12p5": haar_12p5,
        "dc_k0": dc_k0,
        "ac_oscillatory_7of63": ac_7of63,
        "mode_energy_frac": mode_energy / total_energy.unsqueeze(-1),
        "highpass_res_norm": highpass_res_norm,
    }


def rankdata_average(a: np.ndarray) -> np.ndarray:
    """Fast tie-aware average rank (1-based) in pure NumPy."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sorted_a = a[order]
    n = len(a)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_a[j] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xf = x.astype(np.float64) - np.mean(x, dtype=np.float64)
    yf = y.astype(np.float64) - np.mean(y, dtype=np.float64)
    denom = math.sqrt(float(np.sum(xf * xf) * np.sum(yf * yf)))
    return float(np.sum(xf * yf) / denom) if denom > 0 else 0.0


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_r(rankdata_average(x), rankdata_average(y))


def binary_retrieval_metrics(scores: np.ndarray, labels: np.ndarray, budget_frac: float = 0.125) -> dict:
    """Compute exact ROC-AUC, PR-AUC (Average Precision), Precision@budget, Recall@budget, and Lift."""
    labels_b = labels.astype(bool)
    n = len(labels_b)
    n_pos = int(labels_b.sum())
    n_neg = n - n_pos
    base_rate = n_pos / max(1, n)
    if n_pos == 0 or n_neg == 0:
        return {
            "prevalence": base_rate,
            "roc_auc": 0.5,
            "pr_auc": base_rate,
            "precision_at_budget": base_rate,
            "recall_at_budget": budget_frac,
            "lift_at_budget": 1.0,
        }

    # ROC-AUC via Mann-Whitney U statistic on tie-aware ranks
    ranks = rankdata_average(scores)
    sum_pos_ranks = float(ranks[labels_b].sum())
    roc_auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Descending order for PR-AUC & Top-budget precision/recall
    desc = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels_b[desc]
    cum_tp = np.cumsum(sorted_labels, dtype=np.float64)
    positions = np.arange(1, n + 1, dtype=np.float64)
    precisions = cum_tp / positions
    pr_auc = float(precisions[sorted_labels].sum() / n_pos)

    k = max(1, int(round(budget_frac * n)))
    tp_k = int(sorted_labels[:k].sum())
    prec_k = tp_k / k
    rec_k = tp_k / n_pos
    lift_k = prec_k / base_rate if base_rate > 0 else 1.0

    return {
        "prevalence": round(base_rate, 5),
        "roc_auc": round(float(roc_auc), 5),
        "pr_auc": round(pr_auc, 5),
        "precision_at_12p5": round(prec_k, 5),
        "recall_at_12p5": round(rec_k, 5),
        "lift_at_12p5": round(lift_k, 4),
    }


@torch.inference_mode()
def forward_olmoe_probe(
    model: OLMoETransformer,
    input_ids: Tensor,
    target_ids: Tensor,
    probe_layers: tuple[int, ...],
) -> tuple[dict[int, Tensor], dict[int, Tensor], Tensor]:
    """Run frozen OLMoE forward, returning hidden states at probe_layers, post-attn states, and exact surprisal."""
    x = model.embed_tokens(input_ids.long())
    angles = model._angles(0, x.size(1))
    states: dict[int, Tensor] = {0: x.detach().float().cpu()}
    attn_updates: dict[int, Tensor] = {}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            layer_num = i + 1
            attn_delta = block.self_attn(block.input_layernorm(x), angles, None, i)
            x_post_attn = x + attn_delta
            if layer_num <= 4:
                attn_updates[layer_num] = attn_delta.detach().float().cpu()
            y_mlp, _, _, _ = block.mlp(block.post_attention_layernorm(x_post_attn), i, None)
            x = x_post_attn + y_mlp
            if layer_num in probe_layers:
                states[layer_num] = x.detach().float().cpu()

        normed = model.norm(x)
        bsz, seq_len, d_m = normed.shape
        flat_h = normed.reshape(-1, d_m)
        flat_y = target_ids.reshape(-1)
        nll_chunks = []
        for h_ch, y_ch in zip(flat_h.split(512), flat_y.split(512)):
            lg = F.linear(h_ch, model.lm_head.weight).float()
            nll_chunks.append(F.cross_entropy(lg, y_ch, reduction="none"))
        surprisal_next = torch.cat(nll_chunks, dim=0).view(bsz, seq_len).cpu()

    return states, attn_updates, surprisal_next


@torch.inference_mode()
def forward_deepseek_probe(
    model: DeepSeekTransformer,
    input_ids: Tensor,
    target_ids: Tensor,
    probe_layers: tuple[int, ...],
) -> tuple[dict[int, Tensor], dict[int, Tensor], Tensor]:
    """Run frozen DeepSeek-V2-Lite forward (streaming routed experts from RAM), returning probe states & surprisal."""
    cfg = model.cfg
    device = model.embed_tokens.weight.device
    if model._gpu_expert_stage is None or model._gpu_expert_stage.device != device:
        model._gpu_expert_stage = torch.empty(
            (cfg.n_routed_experts, cfg.expert_params),
            dtype=model.embed_tokens.weight.dtype,
            device=device,
        )
    cos, sin = model._rope_tables(0, input_ids.size(1), device)
    x = model.embed_tokens(input_ids.long())
    states: dict[int, Tensor] = {0: x.detach().float().cpu()}
    attn_updates: dict[int, Tensor] = {}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            layer_num = i + 1
            attn_delta = block.self_attn(block.input_layernorm(x), cos, sin, None, i)
            x_post_attn = x + attn_delta
            if layer_num <= 4:
                attn_updates[layer_num] = attn_delta.detach().float().cpu()
            xn = block.post_attention_layernorm(x_post_attn)
            if block.is_moe:
                moe_idx = i - cfg.first_k_dense_replace
                y_mlp, _, _, _ = block.mlp(xn, moe_idx, None, gpu_stage=model._gpu_expert_stage)
            else:
                y_mlp = block.mlp(xn)
            x = x_post_attn + y_mlp
            if layer_num in probe_layers:
                states[layer_num] = x.detach().float().cpu()

        normed = model.norm(x)
        bsz, seq_len, d_m = normed.shape
        flat_h = normed.reshape(-1, d_m)
        flat_y = target_ids.reshape(-1)
        nll_chunks = []
        for h_ch, y_ch in zip(flat_h.split(256), flat_y.split(256)):
            lg = F.linear(h_ch, model.lm_head.weight).float()
            nll_chunks.append(F.cross_entropy(lg, y_ch, reduction="none"))
        surprisal_next = torch.cat(nll_chunks, dim=0).view(bsz, seq_len).cpu()

    return states, attn_updates, surprisal_next


def evaluate_model_stage0(
    *,
    model_name: str,
    model,
    forward_fn,
    data_dir: Path,
    tokenizer_path: Path,
    vocab_size: int,
    eos_id: int,
    probe_layers: tuple[int, ...],
    contexts_per_split: int = 32,
    seq_len: int = 512,
    window_size: int = 64,
    batch_size: int = 4,
) -> dict:
    """Run all 3 Stage-0 diagnostics across all 4 disjoint multi-domain splits for one frozen model."""
    t0 = perf_counter()
    device = next(model.parameters()).device
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_flags = classify_vocab_tokens(tokenizer, vocab_size)

    if seq_len % window_size != 0:
        raise ValueError(f"seq_len={seq_len} must be divisible by window_size={window_size}")
    wins_per_seq = seq_len // window_size

    split_reports: dict[str, dict] = {}

    # Pooled accumulators across all splits
    pooled_spec_raw: dict[int, dict[str, list[np.ndarray]]] = {l: {} for l in probe_layers}
    pooled_spec_centered: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    pooled_attn_update_spec: dict[int, list[np.ndarray]] = {l: [] for l in (1, 2, 3, 4) if l in probe_layers}

    pooled_surprisal: list[np.ndarray] = []
    pooled_token_ids: list[np.ndarray] = []
    pooled_valid_mask: list[np.ndarray] = []
    pooled_dtheta_raw: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    pooled_dtheta_centered: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    pooled_hpres_raw: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}

    for split_name in VAL_SPLITS:
        sp_t0 = perf_counter()
        split = PackedSplit(data_dir, split_name)
        stride = (len(split) - seq_len - 1) // contexts_per_split
        starts = [i * stride for i in range(contexts_per_split)]

        all_states: dict[int, list[Tensor]] = {l: [] for l in probe_layers}
        all_attn_upd: dict[int, list[Tensor]] = {l: [] for l in (1, 2, 3, 4) if l in probe_layers}
        all_inp: list[np.ndarray] = []
        all_surprisal_next: list[Tensor] = []

        for b0 in range(0, len(starts), batch_size):
            b_starts = starts[b0:b0 + batch_size]
            inp_np = np.stack([split.tokens[s:s + seq_len] for s in b_starts]).astype(np.int64)
            tgt_np = np.stack([split.tokens[s + 1:s + seq_len + 1] for s in b_starts]).astype(np.int64)
            x_gpu = torch.from_numpy(inp_np).to(device)
            y_gpu = torch.from_numpy(tgt_np).to(device)

            st, att_u, surp_next = forward_fn(model, x_gpu, y_gpu, probe_layers)
            all_inp.append(inp_np)
            all_surprisal_next.append(surp_next)
            for l in probe_layers:
                all_states[l].append(st[l])
            for l in all_attn_upd:
                all_attn_upd[l].append(att_u[l])

        inp_all = np.concatenate(all_inp, axis=0)  # [N_ctx, seq_len]
        surp_next_all = torch.cat(all_surprisal_next, dim=0).numpy()  # [N_ctx, seq_len]
        # Causal alignment: surp_next_all[:, t-1] is -log P(inp_all[:, t] | inp_all[:, :t]) for t >= 1!
        token_surprisal_t = surp_next_all[:, :-1]  # [N_ctx, seq_len - 1], corresponding to positions t = 1..seq_len-1
        tokens_t = inp_all[:, 1:]  # [N_ctx, seq_len - 1], tokens x_t at positions t = 1..seq_len-1
        prev_tokens_t = inp_all[:, :-1]  # tokens x_{t-1}
        valid_intra_doc = (tokens_t != eos_id) & (prev_tokens_t != eos_id)

        n_ctx = inp_all.shape[0]
        mean_nll = float(surp_next_all.mean())
        split_ppl = math.exp(mean_nll)

        pooled_surprisal.append(token_surprisal_t.reshape(-1))
        pooled_token_ids.append(tokens_t.reshape(-1))
        pooled_valid_mask.append(valid_intra_doc.reshape(-1))

        layer_summaries: dict[str, dict] = {}

        for l in probe_layers:
            h_full = torch.cat(all_states[l], dim=0)  # [N_ctx, seq_len, D] FP32 on CPU
            # 1. Raw unit-sphere projection u_t = h_t / ||h_t||_2
            u_raw = unit_sphere(h_full)
            # Pairwise cosine anisotropy check across random token pairs in split
            flat_u = u_raw.reshape(-1, u_raw.size(-1))
            mean_dir_norm = float(flat_u.mean(dim=0).norm().item())
            # Note: E[u_i^T u_j] for i != j is approximately ||E[u]||_2^2
            expected_random_cos = mean_dir_norm ** 2

            u_win = u_raw.view(n_ctx * wins_per_seq, window_size, -1)
            spec = compute_window_spectral_metrics(u_win)

            # 2. Corpus-centered unit-sphere control: (h_t - mu_split) / ||h_t - mu_split||_2
            mu_split = h_full.reshape(-1, h_full.size(-1)).mean(dim=0, keepdim=True).unsqueeze(0)
            u_centered = unit_sphere(h_full - mu_split)
            spec_centered = compute_window_spectral_metrics(
                u_centered.view(n_ctx * wins_per_seq, window_size, -1)
            )

            # 3. Attention-delta-only unit-sphere spectrum (for l in 1..4)
            attn_upd_12p5 = None
            if l in all_attn_upd:
                a_full = torch.cat(all_attn_upd[l], dim=0)
                u_attn = unit_sphere(a_full)
                spec_attn = compute_window_spectral_metrics(
                    u_attn.view(n_ctx * wins_per_seq, window_size, -1)
                )
                attn_upd_12p5 = float(spec_attn["rfft_12p5"].mean().item())
                pooled_attn_update_spec[l].append(spec_attn["rfft_12p5"].numpy())

            # 4. Geodesic angular velocity Delta_theta_t = arccos(clip(u_t^T u_{t-1}, -1, 1)) for t = 1..seq_len-1
            cos_step = (u_raw[:, 1:, :] * u_raw[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
            dtheta = torch.acos(cos_step).numpy()  # [N_ctx, seq_len - 1]

            cos_step_c = (u_centered[:, 1:, :] * u_centered[:, :-1, :]).sum(dim=-1).clamp(-1.0, 1.0)
            dtheta_c = torch.acos(cos_step_c).numpy()

            hp_res_seq = spec["highpass_res_norm"].view(n_ctx, seq_len)[:, 1:].numpy()

            # Accumulate for pooled report
            for k_name in ("rfft_12p5", "rfft_bins_0_3_10p94", "rfft_bins_0_4_14p06",
                           "rfft_25p0", "haar_dwt_12p5", "dc_k0", "ac_oscillatory_7of63"):
                pooled_spec_raw[l].setdefault(k_name, []).append(spec[k_name].numpy())
            pooled_spec_centered[l].append(spec_centered["rfft_12p5"].numpy())
            pooled_dtheta_raw[l].append(dtheta.reshape(-1))
            pooled_dtheta_centered[l].append(dtheta_c.reshape(-1))
            pooled_hpres_raw[l].append(hp_res_seq.reshape(-1))

            # Evaluate correlation & literal isolation on valid intra-document positions
            vm = valid_intra_doc.reshape(-1)
            s_v = token_surprisal_t.reshape(-1)[vm]
            dt_v = dtheta.reshape(-1)[vm]
            dtc_v = dtheta_c.reshape(-1)[vm]
            hp_v = hp_res_seq.reshape(-1)[vm]
            tid_v = tokens_t.reshape(-1)[vm]

            q875 = float(np.quantile(s_v, 0.875))
            q800 = float(np.quantile(s_v, 0.800))
            top12p5_surp = s_v >= q875
            lit_mask = vocab_flags["is_exact_literal"][tid_v]
            num_mask = vocab_flags["is_numeric"][tid_v]
            ident_mask = vocab_flags["is_identifier"][tid_v]
            neg_mask = vocab_flags["is_negation"][tid_v]
            high_surp_lit = lit_mask & (s_v >= q800)

            layer_summaries[str(l)] = {
                "spectral_w64": {
                    "rfft_12p5_pct": round(100.0 * float(spec["rfft_12p5"].mean().item()), 3),
                    "rfft_12p5_std_pct": round(100.0 * float(spec["rfft_12p5"].std().item()), 3),
                    "rfft_bins_0_3_10p94_pct": round(100.0 * float(spec["rfft_bins_0_3_10p94"].mean().item()), 3),
                    "rfft_bins_0_4_14p06_pct": round(100.0 * float(spec["rfft_bins_0_4_14p06"].mean().item()), 3),
                    "rfft_25p0_pct": round(100.0 * float(spec["rfft_25p0"].mean().item()), 3),
                    "haar_dwt_12p5_pct": round(100.0 * float(spec["haar_dwt_12p5"].mean().item()), 3),
                    "dc_k0_pct": round(100.0 * float(spec["dc_k0"].mean().item()), 3),
                    "ac_oscillatory_7of63_pct": round(100.0 * float(spec["ac_oscillatory_7of63"].mean().item()), 3),
                    "centered_sphere_rfft_12p5_pct": round(100.0 * float(spec_centered["rfft_12p5"].mean().item()), 3),
                    "centered_sphere_ac_7of63_pct": round(
                        100.0 * float(spec_centered["ac_oscillatory_7of63"].mean().item()), 3
                    ),
                    "attn_delta_only_rfft_12p5_pct": (
                        round(100.0 * attn_upd_12p5, 3) if attn_upd_12p5 is not None else None
                    ),
                    "anisotropy_random_cos": round(expected_random_cos, 4),
                },
                "angular_velocity": {
                    "mean_rad": round(float(dt_v.mean()), 4),
                    "std_rad": round(float(dt_v.std()), 4),
                    "pearson_r_surprisal": round(pearson_r(dt_v, s_v), 4),
                    "spearman_rho_surprisal": round(spearman_rho(dt_v, s_v), 4),
                    "centered_pearson_r_surprisal": round(pearson_r(dtc_v, s_v), 4),
                    "centered_spearman_rho_surprisal": round(spearman_rho(dtc_v, s_v), 4),
                    "highpass_res_pearson_r_surprisal": round(pearson_r(hp_v, s_v), 4),
                    "highpass_res_spearman_rho_surprisal": round(spearman_rho(hp_v, s_v), 4),
                    "top12p5_surprisal_isolation": binary_retrieval_metrics(dt_v, top12p5_surp),
                    "high_surprisal_literal_isolation": binary_retrieval_metrics(dt_v, high_surp_lit),
                    "all_exact_literal_isolation": binary_retrieval_metrics(dt_v, lit_mask),
                    "numeric_literal_isolation": binary_retrieval_metrics(dt_v, num_mask),
                    "identifier_isolation": binary_retrieval_metrics(dt_v, ident_mask),
                    "negation_isolation": binary_retrieval_metrics(dt_v, neg_mask),
                    "highpass_res_high_surp_literal_isolation": binary_retrieval_metrics(hp_v, high_surp_lit),
                },
            }

        split_reports[split_name] = {
            "tokens_evaluated": int(inp_all.size),
            "windows_w64": int(n_ctx * wins_per_seq),
            "valid_step_transitions": int(valid_intra_doc.sum()),
            "pretrained_ppl": round(split_ppl, 4),
            "elapsed_sec": round(perf_counter() - sp_t0, 2),
            "layers": layer_summaries,
        }
        print(
            f"  [{model_name}] {split_name}: PPL={split_ppl:.3f}, "
            f"L0 RFFT12.5%={layer_summaries['0']['spectral_w64']['rfft_12p5_pct']:.1f}%, "
            f"L2 RFFT12.5%={layer_summaries['2']['spectral_w64']['rfft_12p5_pct']:.1f}% "
            f"(AC={layer_summaries['2']['spectral_w64']['ac_oscillatory_7of63_pct']:.1f}%, "
            f"Centered={layer_summaries['2']['spectral_w64']['centered_sphere_rfft_12p5_pct']:.1f}%), "
            f"L2 rho(dtheta,surp)={layer_summaries['2']['angular_velocity']['spearman_rho_surprisal']:+.3f} "
            f"({perf_counter() - sp_t0:.1f}s)",
            flush=True,
        )

    # Compute pooled summary across all 4 disjoint splits
    all_s = np.concatenate(pooled_surprisal)
    all_tid = np.concatenate(pooled_token_ids)
    all_vm = np.concatenate(pooled_valid_mask)
    s_v = all_s[all_vm]
    tid_v = all_tid[all_vm]
    q875 = float(np.quantile(s_v, 0.875))
    q800 = float(np.quantile(s_v, 0.800))
    top12p5_surp = s_v >= q875
    lit_mask = vocab_flags["is_exact_literal"][tid_v]
    high_surp_lit = lit_mask & (s_v >= q800)

    pooled_layers: dict[str, dict] = {}
    for l in probe_layers:
        rfft_arr = np.concatenate(pooled_spec_raw[l]["rfft_12p5"])
        # 95% bootstrap/normal SE confidence interval across 1,024 disjoint W=64 windows
        ci95 = 1.96 * float(rfft_arr.std(ddof=1)) / math.sqrt(len(rfft_arr))
        dt_v = np.concatenate(pooled_dtheta_raw[l])[all_vm]
        dtc_v = np.concatenate(pooled_dtheta_centered[l])[all_vm]
        hp_v = np.concatenate(pooled_hpres_raw[l])[all_vm]

        pooled_layers[str(l)] = {
            "spectral_w64": {
                "rfft_12p5_pct": round(100.0 * float(rfft_arr.mean()), 3),
                "rfft_12p5_ci95_pct": round(100.0 * ci95, 3),
                "rfft_bins_0_3_10p94_pct": round(
                    100.0 * float(np.concatenate(pooled_spec_raw[l]["rfft_bins_0_3_10p94"]).mean()), 3
                ),
                "rfft_bins_0_4_14p06_pct": round(
                    100.0 * float(np.concatenate(pooled_spec_raw[l]["rfft_bins_0_4_14p06"]).mean()), 3
                ),
                "rfft_25p0_pct": round(100.0 * float(np.concatenate(pooled_spec_raw[l]["rfft_25p0"]).mean()), 3),
                "haar_dwt_12p5_pct": round(
                    100.0 * float(np.concatenate(pooled_spec_raw[l]["haar_dwt_12p5"]).mean()), 3
                ),
                "dc_k0_pct": round(100.0 * float(np.concatenate(pooled_spec_raw[l]["dc_k0"]).mean()), 3),
                "ac_oscillatory_7of63_pct": round(
                    100.0 * float(np.concatenate(pooled_spec_raw[l]["ac_oscillatory_7of63"]).mean()), 3
                ),
                "centered_sphere_rfft_12p5_pct": round(
                    100.0 * float(np.concatenate(pooled_spec_centered[l]).mean()), 3
                ),
                "attn_delta_only_rfft_12p5_pct": (
                    round(100.0 * float(np.concatenate(pooled_attn_update_spec[l]).mean()), 3)
                    if l in pooled_attn_update_spec
                    else None
                ),
            },
            "angular_velocity": {
                "mean_rad": round(float(dt_v.mean()), 4),
                "pearson_r_surprisal": round(pearson_r(dt_v, s_v), 4),
                "spearman_rho_surprisal": round(spearman_rho(dt_v, s_v), 4),
                "centered_pearson_r_surprisal": round(pearson_r(dtc_v, s_v), 4),
                "centered_spearman_rho_surprisal": round(spearman_rho(dtc_v, s_v), 4),
                "highpass_res_pearson_r_surprisal": round(pearson_r(hp_v, s_v), 4),
                "highpass_res_spearman_rho_surprisal": round(spearman_rho(hp_v, s_v), 4),
                "top12p5_surprisal_isolation": binary_retrieval_metrics(dt_v, top12p5_surp),
                "high_surprisal_literal_isolation": binary_retrieval_metrics(dt_v, high_surp_lit),
                "all_exact_literal_isolation": binary_retrieval_metrics(dt_v, lit_mask),
                "highpass_res_top12p5_surprisal_isolation": binary_retrieval_metrics(hp_v, top12p5_surp),
                "highpass_res_high_surp_literal_isolation": binary_retrieval_metrics(hp_v, high_surp_lit),
            },
        }

    return {
        "model_name": model_name,
        "probe_layers": list(probe_layers),
        "contexts_per_split": contexts_per_split,
        "seq_len": seq_len,
        "window_size": window_size,
        "total_tokens": int(sum(sp["tokens_evaluated"] for sp in split_reports.values())),
        "total_windows_w64": int(sum(sp["windows_w64"] for sp in split_reports.values())),
        "total_elapsed_sec": round(perf_counter() - t0, 2),
        "pooled": pooled_layers,
        "splits": split_reports,
    }


def evaluate_stage0_criteria(results: dict[str, dict]) -> dict:
    """Evaluate pre-registered Stage-0 falsification criteria."""
    verdicts = {}
    for m_key, m_res in results.items():
        p = m_res["pooled"]
        l0_e = p["0"]["spectral_w64"]["rfft_12p5_pct"]
        l0_dwt = p["0"]["spectral_w64"]["haar_dwt_12p5_pct"]
        shallow_layers = ["1", "2", "3", "4"]
        best_shallow_l = max(shallow_layers, key=lambda l: p[l]["spectral_w64"]["rfft_12p5_pct"])
        best_shallow_raw = p[best_shallow_l]["spectral_w64"]["rfft_12p5_pct"]
        best_shallow_centered = max(p[l]["spectral_w64"]["centered_sphere_rfft_12p5_pct"] for l in shallow_layers)
        best_shallow_ac = max(p[l]["spectral_w64"]["ac_oscillatory_7of63_pct"] for l in shallow_layers)

        best_spike_l = max(
            shallow_layers,
            key=lambda l: p[l]["angular_velocity"]["high_surprisal_literal_isolation"]["roc_auc"],
        )
        best_rho = max(p[l]["angular_velocity"]["spearman_rho_surprisal"] for l in shallow_layers)
        best_surp_auc = max(
            p[l]["angular_velocity"]["top12p5_surprisal_isolation"]["roc_auc"] for l in shallow_layers
        )
        best_lit_auc = p[best_spike_l]["angular_velocity"]["high_surprisal_literal_isolation"]["roc_auc"]
        best_lit_lift = p[best_spike_l]["angular_velocity"]["high_surprisal_literal_isolation"]["lift_at_12p5"]

        gate1_dey_repro = l0_e < 35.0
        gate2_raw_65 = best_shallow_raw >= 65.0
        gate2_raw_70 = best_shallow_raw >= 70.0
        # Physical non-anisotropy check: AC oscillatory energy significantly above 11.11% white-noise floor
        gate2_true_wave_beyond_dc = best_shallow_ac >= 20.0
        gate3_spike_isolation = (best_lit_auc >= 0.60 and best_lit_lift >= 1.35) or (best_surp_auc >= 0.60)

        verdicts[m_key] = {
            "gate1_layer0_below_35pct": gate1_dey_repro,
            "layer0_rfft_12p5_pct": l0_e,
            "layer0_haar_dwt_12p5_pct": l0_dwt,
            "best_shallow_layer": int(best_shallow_l),
            "best_shallow_raw_rfft_12p5_pct": best_shallow_raw,
            "best_shallow_centered_rfft_12p5_pct": best_shallow_centered,
            "best_shallow_ac_oscillatory_7of63_pct": best_shallow_ac,
            "white_noise_ac_floor_pct": round(100.0 * 7.0 / 63.0, 3),
            "gate2_raw_ge_65pct": gate2_raw_65,
            "gate2_raw_ge_70pct": gate2_raw_70,
            "gate2_true_ac_wave_beyond_dc_anisotropy": gate2_true_wave_beyond_dc,
            "best_shallow_spearman_rho_surprisal": best_rho,
            "best_shallow_top12p5_surprisal_roc_auc": best_surp_auc,
            "best_shallow_high_surp_literal_roc_auc": best_lit_auc,
            "best_shallow_high_surp_literal_lift_at_12p5": best_lit_lift,
            "gate3_angular_spike_above_random": gate3_spike_isolation,
            "passes_blueprint_stage0": bool(gate1_dey_repro and gate2_raw_65 and gate3_spike_isolation),
        }
    return verdicts


def format_markdown_report(results: dict[str, dict], verdicts: dict, total_sec: float) -> str:
    lines = [
        "# Stage 0 — Zero-Training Spectral & Angular-Velocity Diagnostic Report",
        "",
        f"- **Execution Wall-Clock Time:** `{total_sec:.1f}s` (`0` training steps, frozen BF16 checkpoints)",
        "- **Window Geometry:** `W = 64` tokens, exact Parseval orthonormal 1D `RFFT` (`8 / 64 = 12.500%` real Fourier DOFs: `F[0]`, `Re/Im(F[1..3])`, `Re(F[4])`) + `3`-level Haar `DWT` (`8 / 64 = 12.500%` scaling DOFs)",
        "- **Isotropic White-Noise Baselines:** `12.500%` total energy (`1.563%` DC `k=0`, `11.111%` AC oscillatory `7 / 63` modes)",
        "",
        "## 1. Pre-Registered Stage-0 Criterion Summary",
        "",
        "| Model (`Frozen BF16`) | Layer-0 `RFFT 12.5%` (`Criterion < 35%`) | Layer-0 `Haar DWT 12.5%` | Best Shallow (`L1..L4`) `RFFT 12.5%` (`Criterion >= 65%–70%`) | Best Shallow `AC-Only (7/63)` *(vs `11.1%` noise)* | Best Shallow `Centered-Sphere 12.5%` | `Δθ_t` vs Surprisal `Spearman ρ` | High-Surp Literal `ROC-AUC` / `Lift@12.5%` | Pre-Registered Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m_key, v in verdicts.items():
        status = "**PASS**" if v["passes_blueprint_stage0"] else "**FAIL (Falsified)**"
        lines.append(
            f"| `{results[m_key]['model_name']}` | `{v['layer0_rfft_12p5_pct']:.2f}%` | "
            f"`{v['layer0_haar_dwt_12p5_pct']:.2f}%` | "
            f"`{v['best_shallow_raw_rfft_12p5_pct']:.2f}%` (`L{v['best_shallow_layer']}`) | "
            f"`{v['best_shallow_ac_oscillatory_7of63_pct']:.2f}%` | "
            f"`{v['best_shallow_centered_rfft_12p5_pct']:.2f}%` | "
            f"`{v['best_shallow_spearman_rho_surprisal']:+.4f}` | "
            f"`{v['best_shallow_high_surp_literal_roc_auc']:.4f}` (`{v['best_shallow_high_surp_literal_lift_at_12p5']:.2f}x`) | "
            f"{status} |"
        )

    for m_key, m_res in results.items():
        lines += [
            "",
            f"---",
            "",
            f"## 2. Layer-by-Layer Spectral & Angular-Velocity Profile — `{m_res['model_name']}` (`{m_res['total_tokens']:,}` Held-Out Tokens, `{m_res['total_windows_w64']:,}` Windows)",
            "",
            "| Layer `ℓ` | Raw `RFFT 12.5%` (`±95% CI`) | `Haar DWT 12.5%` | `DC k=0` (`Cone / Mean`) | `AC Oscillatory (7/63)` *(True Wave vs `11.11%`)* | `Centered-Sphere 12.5%` | `Attn-Delta Only 12.5%` | `Mean Δθ_t` (rad) | `ρ(Δθ_t, Surprisal)` | `ρ(HighPassRes, Surprisal)` | Top-`12.5%` Surprisal `AUC` (`Lift`) | High-Surp Literal `AUC` (`Lift`) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for l_str, l_data in m_res["pooled"].items():
            sw = l_data["spectral_w64"]
            av = l_data["angular_velocity"]
            att_s = f"`{sw['attn_delta_only_rfft_12p5_pct']:.2f}%`" if sw["attn_delta_only_rfft_12p5_pct"] is not None else "—"
            s_iso = av["top12p5_surprisal_isolation"]
            l_iso = av["high_surprisal_literal_isolation"]
            lines.append(
                f"| `L{l_str}` | **{sw['rfft_12p5_pct']:.2f}%** (`±{sw['rfft_12p5_ci95_pct']:.2f}%`) | "
                f"`{sw['haar_dwt_12p5_pct']:.2f}%` | `{sw['dc_k0_pct']:.2f}%` | "
                f"**{sw['ac_oscillatory_7of63_pct']:.2f}%** | `{sw['centered_sphere_rfft_12p5_pct']:.2f}%` | "
                f"{att_s} | `{av['mean_rad']:.3f}` | `{av['spearman_rho_surprisal']:+.4f}` | "
                f"`{av['highpass_res_spearman_rho_surprisal']:+.4f}` | "
                f"`{s_iso['roc_auc']:.4f}` (`{s_iso['lift_at_12p5']:.2f}x`) | "
                f"`{l_iso['roc_auc']:.4f}` (`{l_iso['lift_at_12p5']:.2f}x`) |"
            )

        lines += [
            "",
            f"### Domain Breakdown (`val_prose`, `val_math`, `val_code`, `val_mixed_switch`) — `{m_res['model_name']}`",
            "",
            "| Domain Split | Pretrained PPL | `L0` `RFFT 12.5%` | `L1` `RFFT 12.5%` | `L2` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L4` `RFFT 12.5%` (`AC 7/63` / `Centered`) | `L2` `ρ(Δθ_t, Surp)` | `L2` High-Surp Literal `AUC` (`Lift@12.5%`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sp_name, sp_data in m_res["splits"].items():
            ly = sp_data["layers"]
            l2_sw = ly["2"]["spectral_w64"]
            l4_sw = ly["4"]["spectral_w64"]
            l2_av = ly["2"]["angular_velocity"]
            l2_lit = l2_av["high_surprisal_literal_isolation"]
            lines.append(
                f"| `{sp_name}` | `{sp_data['pretrained_ppl']:.3f}` | "
                f"`{ly['0']['spectral_w64']['rfft_12p5_pct']:.2f}%` | "
                f"`{ly['1']['spectral_w64']['rfft_12p5_pct']:.2f}%` | "
                f"`{l2_sw['rfft_12p5_pct']:.2f}%` (`{l2_sw['ac_oscillatory_7of63_pct']:.2f}%` / `{l2_sw['centered_sphere_rfft_12p5_pct']:.2f}%`) | "
                f"`{l4_sw['rfft_12p5_pct']:.2f}%` (`{l4_sw['ac_oscillatory_7of63_pct']:.2f}%` / `{l4_sw['centered_sphere_rfft_12p5_pct']:.2f}%`) | "
                f"`{l2_av['spearman_rho_surprisal']:+.4f}` | "
                f"`{l2_lit['roc_auc']:.4f}` (`{l2_lit['lift_at_12p5']:.2f}x`) |"
            )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="LaSP-KV Stage-0 Zero-Training Spectral and Angular-Velocity Diagnostic")
    parser.add_argument("--contexts-per-split", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--models", nargs="+", default=["olmoe", "deepseek"], choices=["olmoe", "deepseek"])
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Stage-0 physics diagnostic.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    results: dict[str, dict] = {}

    if "olmoe" in args.models:
        print("[Stage 0] Loading frozen OLMoE-1B-7B-0924 (BF16, read-only from ssd_moe)...", flush=True)
        olmoe_dir = SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924"
        olmoe = load_pretrained_olmoe(olmoe_dir, device="cuda", dtype=torch.bfloat16, prefetch_enabled=False)
        olmoe.eval()
        results["olmoe"] = evaluate_model_stage0(
            model_name="OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm RoPE)",
            model=olmoe,
            forward_fn=forward_olmoe_probe,
            data_dir=SSD_MOE_ROOT / "data" / "packed",
            tokenizer_path=olmoe_dir / "tokenizer.json",
            vocab_size=olmoe.cfg.vocab_size,
            eos_id=50279,
            probe_layers=(0, 1, 2, 3, 4, 8, 12, 16),
            contexts_per_split=args.contexts_per_split,
            seq_len=args.seq_len,
            window_size=args.window_size,
            batch_size=args.batch_size,
        )
        del olmoe
        gc.collect()
        torch.cuda.empty_cache()

    if "deepseek" in args.models:
        print("[Stage 0] Loading frozen DeepSeek-V2-Lite (15.7B BF16, RAM-streamed experts, read-only)...", flush=True)
        ds_dir = SSD_MOE_ROOT / "models" / "DeepSeek-V2-Lite"
        ds_manifest = json.loads((SSD_MOE_ROOT / "data" / "packed_deepseek" / "manifest.json").read_text("utf-8"))
        ds = load_pretrained_deepseek(
            ds_dir,
            device="cuda",
            dtype=torch.bfloat16,
            prefetch_enabled=False,
            stream_experts_from_ram=True,
        )
        ds.eval()
        results["deepseek"] = evaluate_model_stage0(
            model_name="DeepSeek-V2-Lite (15.7B, 27L, MLA + YaRN + Shared Experts)",
            model=ds,
            forward_fn=forward_deepseek_probe,
            data_dir=SSD_MOE_ROOT / "data" / "packed_deepseek",
            tokenizer_path=ds_dir / "tokenizer.json",
            vocab_size=ds.cfg.vocab_size,
            eos_id=int(ds_manifest["eos_id"]),
            probe_layers=(0, 1, 2, 3, 4, 8, 16, 27),
            contexts_per_split=args.contexts_per_split,
            seq_len=args.seq_len,
            window_size=args.window_size,
            batch_size=args.batch_size,
        )
        del ds
        gc.collect()
        torch.cuda.empty_cache()

    total_sec = perf_counter() - t_start
    verdicts = evaluate_stage0_criteria(results)

    payload = {
        "args": vars(args),
        "total_elapsed_sec": round(total_sec, 2),
        "verdicts": verdicts,
        "models": results,
    }
    json_path = OUT_DIR / "stage0_physics_report.json"
    md_path = OUT_DIR / "stage0_physics_report.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_markdown_report(results, verdicts, total_sec), encoding="utf-8")

    print(f"\n[Stage 0 Complete in {total_sec:.1f}s]", flush=True)
    print(f"  JSON: {json_path}", flush=True)
    print(f"  MD:   {md_path}", flush=True)
    print("  Verdicts:", json.dumps(verdicts, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
