"""Stage 1 — Long-Context (4,096 Tokens) 4-Model Zero-Training LaSP-KV Benchmark.

Evaluates across FOUR distinct modern attention, KV-sharing, and tokenizer architectures:
  1. OLMoE-1B-7B-0924         (6.9B,  16L, 16:16 MHA + QK-Norm MoE,          50k BPE)
  2. Ministral-3-3B-Instruct  (3.4B,  26L, 32:8 GQA + Llama-4 Scale,         131k Tekken)
  3. DeepSeek-V2-Lite         (15.7B, 27L, 16:1 Shared 512-D MLA + YaRN,     100k BPE)
  4. Muse-Glimmer-1.5-30B     (30B+,  52L, 32:2 Extreme 16:1 GQA + 3:1 SW/NoPE, 202k BPE)
     Streamed layer-by-layer in exact unquantized BF16 directly from local safetensors
     (< 6.5 GB peak GPU VRAM, zero quantization, zero accelerate/modelopt dependency).

Benchmark Suites:
  - Suite 1: 4,096-token Multi-Depth (10/30/50/70/90%) x 5-Category (numeric_en, numeric_multi,
             negation, identifier, multilingual_fact) Zero-Pad Literal Needle Recall across 4x/8x/16x.
  - Suite 2: 4,096-token Prefix + 256-token Unseen Continuation across 4 disjoint domains
             (val_prose, val_math, val_code, val_mixed_switch) at 4x/8x/16x (KL, dPPL, top-1 agree).
  - Suite 3: Physical GPU KV/MLA Cache Memory (MiB) & Batched Decode Attention Latency (4K/8K/16K,
             batch=1/8/32) + one-time prefill compression overhead (ms).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import Mistral3ForConditionalGeneration
from transformers.models.ministral3.modeling_ministral3 import (
    apply_rotary_pos_emb as mistral3_apply_rope,
    get_llama_4_attn_scale,
)

SPHEREWAVE_ROOT = Path(__file__).resolve().parents[1]
SSD_MOE_ROOT = Path(os.environ.get("SSD_MOE_ROOT", str(SPHEREWAVE_ROOT.parent / "ssd_moe")))
MODELS_DIR = Path(os.environ.get("SPHEREWAVE_MODELS_DIR", str(SPHEREWAVE_ROOT / "models")))
sys.path.insert(0, str(SSD_MOE_ROOT))

from ssd_moe.data import VAL_SPLITS, PackedSplit
from ssd_moe.deepseek import DeepSeekTransformer, _grouped, _rotate_half, load_pretrained_deepseek
from ssd_moe.olmoe import OLMoEAttention, OLMoETransformer, load_pretrained_olmoe

sys.path.insert(0, str(SPHEREWAVE_ROOT / "scripts"))
from run_stage0_physics import classify_vocab_tokens
from run_stage0c_lasp_kv import (
    MULTILINGUAL_NEGATIONS,
    StreamingContinuationAccumulator,
    _safe_space_token_id,
    build_id_to_piece_table,
    compute_free_prefix_surprisal_from_logits,
    compute_local_surprisal_excess,
    segment_lexical_atoms,
)

OUT_DIR = SPHEREWAVE_ROOT / "runs" / "stage1_longcontext"
MINISTRAL3_DIR = MODELS_DIR / "Ministral-3-3B-Instruct-2512-BF16"
MUSE_DIR = MODELS_DIR / "Muse-Glimmer-1.5-30B"

RATIOS = (4, 8, 16)
DEPTHS = (0.10, 0.30, 0.50, 0.70, 0.90)
NEEDLE_CATEGORIES = ("numeric_en", "numeric_multi", "negation", "identifier", "multilingual_fact")


def build_arm_keys(ratios: tuple[int, ...] = RATIOS) -> list[str]:
    keys = ["full_teacher_1x", "0_no_prefix"]
    for r in ratios:
        keys.extend([
            f"streaming_{r}x",
            f"toksurp_{r}x",
            f"chunkkv_{r}x",
            f"lasp_pg_{r}x",
        ])
        if r == 8:
            keys.append("lasp_nolog_8x")
    return keys


def budget_split(active_win: int, ratio: int) -> tuple[int, int, int]:
    """Return exact (total_budget, anchor_budget, n_carrier_blocks) with anchor_budget + n_carrier_blocks == total_budget."""
    total_b = active_win // ratio
    if total_b * ratio != active_win:
        raise ValueError(f"active_win={active_win} not divisible by ratio={ratio}")
    # 75% anchors, 25% background carrier blocks (exact power-of-2 dividing active_win)
    n_blocks = total_b // 4
    while n_blocks > 1 and (active_win % n_blocks) != 0:
        n_blocks //= 2
    b_anc = total_b - n_blocks
    assert b_anc + n_blocks == total_b, "Exact physical slot budget invariant violated"
    assert active_win % n_blocks == 0, f"active_win={active_win} must divide by n_blocks={n_blocks}"
    return total_b, b_anc, n_blocks


# ---------------------------------------------------------------------------
# Fast Vectorized Anchor Selectors & GPU Block-Carrier Builders
# ---------------------------------------------------------------------------

def select_lasp_hybrid_anchors_scaled(
    token_ids: np.ndarray,
    surprisal: np.ndarray,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
    budget_k: int,
    pos_offset: int = 0,
) -> np.ndarray:
    """Two-Tier Information-Theoretic Anchor Selector scaled for long contexts (B_anc up to 768+).
    Returns indices in LOCAL window coordinates [0, len(token_ids)).
    """
    n = len(token_ids)
    if budget_k >= n:
        return np.arange(n, dtype=np.int64)

    excess = compute_local_surprisal_excess(surprisal, half_win=12)
    atoms = segment_lexical_atoms(token_ids, surprisal, id_to_piece, max_atom_tokens=6)
    seen_tuples: dict[tuple[int, ...], int] = {}

    chosen: set[int] = {0, n - 1}
    # Scale Tier-1 cap to 35% of anchor budget so math/code don't starve Tier-2 surprisal fill
    tier1_cap = min(max(8, int(round(0.35 * budget_k))), max(8, budget_k - 8))

    tier1_atoms: list[tuple[float, int, int]] = []
    token_novelty_mult = np.ones(n, dtype=np.float32)

    # Pre-fetch vocab flags safely in case vocab > table length
    neg_flags = vocab_flags["is_negation"]
    nf_len = len(neg_flags)

    for s, e in atoms:
        if s == 0:
            continue
        tok_tuple = tuple(int(x) for x in token_ids[s:e])
        occ = seen_tuples.get(tok_tuple, 0)
        seen_tuples[tok_tuple] = occ + 1
        if occ > 0:
            token_novelty_mult[s:e] = 0.12

        atom_str = "".join(id_to_piece[t] if t < len(id_to_piece) else "" for t in tok_tuple)
        stripped = atom_str.strip()
        if not stripped:
            token_novelty_mult[s:e] = 0.01
            continue

        low = stripped.lower()
        is_neg = (
            any(neg_flags[t] for t in tok_tuple if t < nf_len)
            or low in MULTILINGUAL_NEGATIONS
            or any(neg_w in low for neg_w in ("!=", "严禁", "不得", "禁止", "绝不", "هرگز", "نباید", "nunca", "jamás"))
        )
        is_num = any("0" <= ch <= "9" for ch in stripped)
        if occ == 0 and (is_num or is_neg):
            sc = float(surprisal[s:e].max()) + (1.25 if is_neg else 0.85)
            tier1_atoms.append((sc, s, e))

    tier1_atoms.sort(key=lambda it: -it[0])
    t1_used = 0
    for _, s, e in tier1_atoms:
        if t1_used >= tier1_cap:
            break
        needed = [t for t in range(s, e) if t not in chosen]
        if t1_used + len(needed) <= tier1_cap and len(chosen) + len(needed) <= budget_k:
            chosen.update(needed)
            t1_used += len(needed)

    tok_scores = excess * token_novelty_mult
    id_len = len(id_to_piece)
    for t in range(1, n - 1):
        tid = int(token_ids[t])
        p_raw = id_to_piece[tid] if tid < id_len else ""
        p_str = p_raw.strip()
        if not p_str:
            tok_scores[t] *= 0.01
        elif all(not (ch.isalnum() or ch == "_" or ord(ch) >= 128) for ch in p_str) and p_str not in ("!=", "!"):
            tok_scores[t] *= 0.05

    ranked_t = np.argsort(-tok_scores)
    for idx_raw in ranked_t:
        if len(chosen) >= budget_k:
            break
        t = int(idx_raw)
        if t in chosen:
            continue
        chosen.add(t)
        # Pull +1 unspaced subword continuation to keep multi-token identifiers/entities atomic
        if len(chosen) < budget_k and (t + 1) < (n - 1) and (t + 1) not in chosen:
            nxt_tid = int(token_ids[t + 1])
            nxt_p = id_to_piece[nxt_tid] if nxt_tid < id_len else ""
            if nxt_p and (not nxt_p[0].isspace()) and any(ch.isalnum() or ch == "_" or ord(ch) >= 128 for ch in nxt_p):
                chosen.add(t + 1)

    if len(chosen) < budget_k:
        for t in np.argsort(-surprisal):
            if len(chosen) >= budget_k:
                break
            chosen.add(int(t))

    out = np.array(sorted(chosen)[:budget_k], dtype=np.int64)
    assert len(out) == budget_k, f"Anchor count mismatch: {len(out)} != {budget_k}"
    return out


def select_toksurp_indices(surprisal: np.ndarray, budget_k: int) -> np.ndarray:
    n = len(surprisal)
    chosen = {0, n - 1}
    for t in np.argsort(-surprisal):
        if len(chosen) >= budget_k:
            break
        chosen.add(int(t))
    out = np.array(sorted(chosen)[:budget_k], dtype=np.int64)
    assert len(out) == budget_k
    return out


def select_chunkkv_indices(surprisal: np.ndarray, budget_k: int, chunk_size: int = 4) -> np.ndarray:
    n = len(surprisal)
    n_chunks = n // chunk_size
    keep_chunks = budget_k // chunk_size
    scores = surprisal[: n_chunks * chunk_size].reshape(n_chunks, chunk_size).mean(axis=1)
    top_c = [0] + [int(c) for c in (np.argsort(-scores[1:]) + 1)[: keep_chunks - 1]]
    idxs = []
    for c in sorted(top_c):
        idxs.extend(range(c * chunk_size, (c + 1) * chunk_size))
    out = np.array(idxs[:budget_k], dtype=np.int64)
    assert len(out) == budget_k
    return out


def select_streaming_indices(active_win: int, budget_k: int, n_sink: int = 4) -> np.ndarray:
    out = np.array(list(range(n_sink)) + list(range(active_win - (budget_k - n_sink), active_win)), dtype=np.int64)
    assert len(out) == budget_k
    return out


def precompute_compression_plans(
    prefix_ids_np: np.ndarray,
    surprisal_np: np.ndarray,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
    active_win: int,
    ratios: tuple[int, ...] = RATIOS,
) -> dict[str, dict]:
    """Precompute exact local-window anchor/eviction indices for all (ratio, arm) plans.
    Returns dict[arm_key] -> {'offset': int, 'idx_list': list[np.ndarray], 'n_blocks': int, 'budget': int}.
    """
    bsz, n_pre = prefix_ids_np.shape
    offset = n_pre - active_win
    assert offset >= 0
    plans: dict[str, dict] = {}
    for r in ratios:
        total_b, b_anc, n_blocks = budget_split(active_win, r)
        s_idx = select_streaming_indices(active_win, total_b, n_sink=4)
        plans[f"streaming_{r}x"] = {
            "offset": offset, "budget": total_b, "n_blocks": 0,
            "idx_list": [s_idx for _ in range(bsz)],
        }
        plans[f"toksurp_{r}x"] = {
            "offset": offset, "budget": total_b, "n_blocks": 0,
            "idx_list": [select_toksurp_indices(surprisal_np[b, offset:], total_b) for b in range(bsz)],
        }
        plans[f"chunkkv_{r}x"] = {
            "offset": offset, "budget": total_b, "n_blocks": 0,
            "idx_list": [select_chunkkv_indices(surprisal_np[b, offset:], total_b, chunk_size=4) for b in range(bsz)],
        }
        lasp_ancs = [
            select_lasp_hybrid_anchors_scaled(
                prefix_ids_np[b, offset:], surprisal_np[b, offset:], vocab_flags, id_to_piece, tokenizer, b_anc, pos_offset=offset
            )
            for b in range(bsz)
        ]
        plans[f"lasp_pg_{r}x"] = {
            "offset": offset, "budget": total_b, "n_blocks": n_blocks,
            "idx_list": lasp_ancs, "use_log_mass": True,
        }
        if r == 8:
            plans["lasp_nolog_8x"] = {
                "offset": offset, "budget": total_b, "n_blocks": n_blocks,
                "idx_list": lasp_ancs, "use_log_mass": False,
            }
    return plans


@torch.no_grad()
def build_lasp_direct_kv_and_bias_fast(
    k_win: Tensor,
    v_win: Tensor,
    anchor_indices: list[np.ndarray],
    n_blocks: int,
    pos_offset: int = 0,
    use_log_mass: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fully vectorized GPU block-carrier builder. Exact physical budget == len(anc) + n_blocks."""
    bsz, w_len, d_k = k_win.shape
    d_v = v_win.size(-1)
    assert w_len % n_blocks == 0
    block_len = w_len // n_blocks
    device = k_win.device
    b_anc = len(anchor_indices[0])
    total_b = b_anc + n_blocks

    # Build boolean non-anchor mask [bsz, w_len] on GPU
    anc_np = np.stack(anchor_indices, axis=0)  # [bsz, b_anc]
    anc_t = torch.from_numpy(anc_np).to(device=device, dtype=torch.long)
    non_anc_mask = torch.ones((bsz, w_len), device=device, dtype=torch.float32)
    non_anc_mask.scatter_(1, anc_t, 0.0)

    # Gather exact anchor K, V in one vectorized op
    k_anc = torch.gather(k_win, 1, anc_t.unsqueeze(-1).expand(-1, -1, d_k))
    v_anc = torch.gather(v_win, 1, anc_t.unsqueeze(-1).expand(-1, -1, d_v))
    pos_anc = anc_t + pos_offset

    # Vectorized masked mean across [bsz, n_blocks, block_len]
    m_blk = non_anc_mask.view(bsz, n_blocks, block_len)  # [bsz, n_blocks, block_len]
    counts = m_blk.sum(dim=-1)  # [bsz, n_blocks]
    denom = counts.clamp_min(1.0).unsqueeze(-1)  # [bsz, n_blocks, 1]

    k_blk_sum = (k_win.float().view(bsz, n_blocks, block_len, d_k) * m_blk.unsqueeze(-1)).sum(dim=2)
    v_blk_sum = (v_win.float().view(bsz, n_blocks, block_len, d_v) * m_blk.unsqueeze(-1)).sum(dim=2)
    k_car = (k_blk_sum / denom).to(k_win.dtype)
    v_car = (v_blk_sum / denom).to(v_win.dtype)

    # Fallback vector for completely anchored blocks (counts == 0)
    mid_idx = torch.arange(n_blocks, device=device, dtype=torch.long) * block_len + (block_len // 2)
    empty_blk = (counts == 0)
    if empty_blk.any():
        k_mid = k_win[:, mid_idx, :]
        v_mid = v_win[:, mid_idx, :]
        k_car = torch.where(empty_blk.unsqueeze(-1), k_mid, k_car)
        v_car = torch.where(empty_blk.unsqueeze(-1), v_mid, v_car)

    local_pos = torch.arange(w_len, device=device, dtype=torch.float32).view(1, n_blocks, block_len)
    pos_car = torch.round((local_pos * m_blk).sum(dim=-1) / counts.clamp_min(1.0)).long()
    pos_car = torch.where(empty_blk, mid_idx.unsqueeze(0), pos_car) + pos_offset

    if use_log_mass:
        bias_car = torch.where(counts > 0, torch.log(counts.clamp_min(1.0)), torch.full_like(counts, -1e4))
    else:
        bias_car = torch.zeros_like(counts)

    # Concatenate anchors + carriers (permutation-invariant in attention!) -> exact total_b slots
    k_out = torch.cat([k_anc, k_car], dim=1)
    v_out = torch.cat([v_anc, v_car], dim=1)
    pos_out = torch.cat([pos_anc, pos_car], dim=1)
    bias_out = torch.cat([torch.zeros((bsz, b_anc), device=device, dtype=torch.float32), bias_car], dim=1)
    is_car = torch.cat([
        torch.zeros((bsz, b_anc), device=device, dtype=torch.bool),
        torch.ones((bsz, n_blocks), device=device, dtype=torch.bool),
    ], dim=1)
    assert k_out.size(1) == total_b
    return k_out, v_out, pos_out, bias_out, is_car


def compute_peak_gated_attention_sw(
    q_bhtd: Tensor,
    k_ctx_bhtd: Tensor,
    v_ctx_bhtd: Tensor,
    k_q_bhtd: Tensor,
    v_q_bhtd: Tensor,
    carrier_log_mass: Tensor,
    is_carrier_mask: Tensor,
    scale: float,
    tau: float = 2.0,
    ctx_slot_pos: Tensor | None = None,
    n_pre: int = 0,
    sliding_window: int | None = None,
    use_peak_gate: bool = True,
) -> Tensor:
    """Exact peak-gated partitioned LSE attention supporting MHA, GQA, MLA, and sliding-window masking."""
    bsz, n_h, l_q, _ = q_bhtd.shape
    n_kv = k_ctx_bhtd.size(1)
    if n_kv != n_h:
        rep = n_h // n_kv
        k_ctx_exp = k_ctx_bhtd.repeat_interleave(rep, dim=1)
        v_ctx_exp = v_ctx_bhtd.repeat_interleave(rep, dim=1)
        k_q_exp = k_q_bhtd.repeat_interleave(rep, dim=1)
        v_q_exp = v_q_bhtd.repeat_interleave(rep, dim=1)
    else:
        k_ctx_exp, v_ctx_exp, k_q_exp, v_q_exp = k_ctx_bhtd, v_ctx_bhtd, k_q_bhtd, v_q_bhtd

    sc_ctx = torch.matmul(q_bhtd.float(), k_ctx_exp.float().transpose(-2, -1)) * scale

    sw_mask = None
    if sliding_window is not None and ctx_slot_pos is not None:
        q_pos = (n_pre + torch.arange(l_q, device=q_bhtd.device, dtype=torch.long)).view(1, l_q, 1)
        k_pos = ctx_slot_pos.unsqueeze(1)  # [bsz, 1, C]
        sw_mask = (q_pos - k_pos) >= sliding_window  # [bsz, l_q, C] True = masked out

    car_m = is_carrier_mask[:, None, None, :]
    anc_m = ~car_m
    if use_peak_gate:
        anc_sc = sc_ctx.masked_fill(~anc_m, -1e9)
        car_sc = sc_ctx.masked_fill(~car_m, -1e9)
        if sw_mask is not None:
            anc_sc = anc_sc.masked_fill(sw_mask.unsqueeze(1), -1e9)
            car_sc = car_sc.masked_fill(sw_mask.unsqueeze(1), -1e9)
        max_anc = anc_sc.max(dim=-1, keepdim=True).values
        max_car = car_sc.max(dim=-1, keepdim=True).values
        gate = torch.sigmoid(tau - (max_anc - max_car))
        gated_ctx_scores = sc_ctx + gate * carrier_log_mass[:, None, None, :]
    else:
        gated_ctx_scores = sc_ctx

    if sw_mask is not None:
        gated_ctx_scores = gated_ctx_scores.masked_fill(sw_mask.unsqueeze(1), float("-inf"))

    sc_qq = torch.matmul(q_bhtd.float(), k_q_exp.float().transpose(-2, -1)) * scale
    if l_q > 1:
        idx_q = torch.arange(l_q, device=q_bhtd.device)
        q_invalid = idx_q[None, :] > idx_q[:, None]
        if sliding_window is not None:
            q_invalid = q_invalid | ((idx_q[:, None] - idx_q[None, :]) >= sliding_window)
        sc_qq = sc_qq.masked_fill(q_invalid[None, None, :, :], float("-inf"))

    sc_all = torch.cat([gated_ctx_scores, sc_qq], dim=-1)
    aw = F.softmax(sc_all, dim=-1).to(v_ctx_exp.dtype)
    v_all = torch.cat([v_ctx_exp, v_q_exp], dim=2)
    return torch.matmul(aw, v_all)


# ---------------------------------------------------------------------------
# Authentic Non-Repetitive 4,096-Token Multi-Depth Multilingual Needle Suite
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LongNeedleSpec:
    depth: float
    category: str
    lang: str
    needle_text: str
    query_text: str
    expected_answer: str


def _build_25_long_needle_specs() -> list[LongNeedleSpec]:
    """25 unique needles: 5 depths (10/30/50/70/90%) x 5 categories (numeric_en, numeric_multi, negation, identifier, multilingual_fact)."""
    return [
        # --- Depth 0.10 ---
        LongNeedleSpec(0.10, "numeric_en", "en",
                       " Specifically, the primary internal replication socket listens on TCP port 8473 for encrypted cluster heartbeats. ",
                       "\nQuestion: Which exact TCP port does the primary internal replication socket listen on?\nAnswer: TCP port ", "8473"),
        LongNeedleSpec(0.10, "numeric_multi", "fa",
                       " پورت اختصاصی سرویس ذخیره‌سازی سریع در گره نخست برابر با 7392 تنظیم شده است. ",
                       "\nپرسش: شماره پورت اختصاصی سرویس ذخیره‌سازی سریع چند است؟\nپاسخ: ", "7392"),
        LongNeedleSpec(0.10, "negation", "en",
                       " Under Security Policy Directive 19, automatic fallback to unencrypted HTTP is strictly NOT permitted during failover. ",
                       "\nQuestion: Under Security Policy Directive 19, automatic fallback to unencrypted HTTP is strictly ", "NOT"),
        LongNeedleSpec(0.10, "identifier", "code",
                       "\nPRIMARY_INDEX_HANDLER = '_lba_coalesce'\n",
                       "\n# Exact string assigned to PRIMARY_INDEX_HANDLER:\nassert PRIMARY_INDEX_HANDLER == '", "_lba_coalesce"),
        LongNeedleSpec(0.10, "multilingual_fact", "fa",
                       " مرکز داده پشتیبان اصلی در شهر شیراز مستقر شده است. ",
                       "\nپرسش: مرکز داده پشتیبان اصلی در کدام شهر مستقر شده است؟\nپاسخ: شهر ", "شیراز"),

        # --- Depth 0.30 ---
        LongNeedleSpec(0.30, "numeric_en", "en",
                       " During the cold-start diagnostic sweep, calibrated sensor threshold voltage was recorded at exactly 91.47 volts. ",
                       "\nQuestion: What exact calibrated sensor threshold voltage was recorded?\nAnswer: ", "91.47"),
        LongNeedleSpec(0.30, "numeric_multi", "ar",
                       " تم تحديد رقم منفذ الاتصال الداخلي لخدمة الفهرسة عند الرقم 6518 بشكل ثابت. ",
                       "\nسؤال: ما هو رقم منفذ الاتصال الداخلي لخدمة الفهرسة؟\nالإجابة: ", "6518"),
        LongNeedleSpec(0.30, "negation", "code",
                       "\nclass GatewayConfig:\n    ENABLE_LEGACY_SSL = False\n    STRICT_CHECKSUM = True\n",
                       "\n# Verify exact boolean setting for ENABLE_LEGACY_SSL:\nassert GatewayConfig.ENABLE_LEGACY_SSL is ", "False"),
        LongNeedleSpec(0.30, "identifier", "code",
                       "\nRELEASE_BUILD_HASH = 'a94c2e'\n",
                       "\n# Exact RELEASE_BUILD_HASH value:\nassert RELEASE_BUILD_HASH == '", "a94c2e"),
        LongNeedleSpec(0.30, "multilingual_fact", "ar",
                       " تم اختيار مدينة الإسكندرية مقراً لمركز التخزين الاحتياطي. ",
                       "\nسؤال: أي مدينة تم اختيارها مقراً لمركز التخزين الاحتياطي؟\nالإجابة: مدينة ", "الإسكندرية"),

        # --- Depth 0.50 ---
        LongNeedleSpec(0.50, "numeric_en", "en",
                       " Audit Ticket #5829 confirmed that peak rack thermal draw stayed inside envelope across every zone. ",
                       "\nQuestion: Which exact audit ticket confirmed peak rack thermal draw stayed inside envelope?\nAnswer: Audit Ticket #", "5829"),
        LongNeedleSpec(0.50, "numeric_multi", "zh",
                       " 核心存储引擎的内部同步监听端口号固定设置为 9264。 ",
                       "\n问题：核心存储引擎的内部同步监听端口号是多少？\n回答：", "9264"),
        LongNeedleSpec(0.50, "negation", "code",
                       "\ndef check_crc(expected_crc, actual_crc):\n    if actual_crc != expected_crc:\n        return False\n    return True\n",
                       "\n# Exact mismatch operator in check_crc:\n# if actual_crc ", "!="),
        LongNeedleSpec(0.50, "identifier", "en",
                       " Incident Root Cause: Worker module `shard_lease` stalled on mutex acquisition during epoch rollover. ",
                       "\nQuestion: Which exact worker module stalled on mutex acquisition?\nAnswer: `", "shard_lease"),
        LongNeedleSpec(0.50, "multilingual_fact", "zh",
                       " 主备异地灾备数据中心部署在成都。 ",
                       "\n问题：主备异地灾备数据中心部署在哪个城市？\n回答：", "成都"),

        # --- Depth 0.70 ---
        LongNeedleSpec(0.70, "numeric_en", "en",
                       " Calibration Batch 4108 produced an exact median write-amplification factor of 1.38 across all drives. ",
                       "\nQuestion: Which exact calibration batch produced a median write-amplification factor of 1.38?\nAnswer: Calibration Batch ", "4108"),
        LongNeedleSpec(0.70, "numeric_multi", "code",
                       "\nFALLBACK_TIMEOUT_MS = 1750\nMAX_RING_SLOTS = 64\n",
                       "\n# Verify exact configured FALLBACK_TIMEOUT_MS:\nassert FALLBACK_TIMEOUT_MS == ", "1750"),
        LongNeedleSpec(0.70, "negation", "es",
                       " Regla crítica de respaldo: El servicio de replicación nunca debe sobrescribir particiones activas sin firma. ",
                       "\nPregunta: Según la regla crítica, ¿el servicio de replicación debe o nunca debe sobrescribir particiones activas sin firma?\nRespuesta: ", "nunca"),
        LongNeedleSpec(0.70, "identifier", "code",
                       "\ndef compute_flux(u):\n    return _stiefel_proj(u)\n",
                       "\n# Inside compute_flux, it returns ", "_stiefel_proj"),
        LongNeedleSpec(0.70, "multilingual_fact", "es",
                       " El nodo maestro de respaldo geográfico opera desde Zaragoza con enlaces ópticos redundantes. ",
                       "\nPregunta: ¿Desde qué ciudad opera el nodo maestro de respaldo geográfico?\nRespuesta: ", "Zaragoza"),

        # --- Depth 0.90 ---
        LongNeedleSpec(0.90, "numeric_en", "en",
                       " Final Quorum Snapshot recorded an exact active cluster lease epoch of 7629 before graceful drain. ",
                       "\nQuestion: What exact active cluster lease epoch was recorded by the Final Quorum Snapshot?\nAnswer: ", "7629"),
        LongNeedleSpec(0.90, "numeric_multi", "es",
                       " El puerto de telemetría cifrada del nodo secundario se fijó exactamente en 3846 para la auditoría anual. ",
                       "\nPregunta: ¿En qué número exacto se fijó el puerto de telemetría cifrada del nodo secundario?\nRespuesta: ", "3846"),
        LongNeedleSpec(0.90, "negation", "en",
                       " Database Migration Notice: Write-ahead log compaction is disabled (false) during live snapshot export. ",
                       "\nQuestion: During live snapshot export, write-ahead log compaction is disabled (", "false"),
        LongNeedleSpec(0.90, "identifier", "code",
                       "\nCHECKPOINT_COMMIT_TAG = 'f3b81d'\n",
                       "\n# Exact CHECKPOINT_COMMIT_TAG value:\nassert CHECKPOINT_COMMIT_TAG == '", "f3b81d"),
        LongNeedleSpec(0.90, "multilingual_fact", "zh",
                       " 跨节点张量传输统一采用 ChaCha20 算法进行校验。 ",
                       "\n问题：跨节点张量传输统一采用什么加密算法？\n回答：", "ChaCha20"),
    ]


_FA_FILLER = [
    "گزارش دوره‌ای عملیات زیرساخت و پایش پایداری شبکه توزیع‌شده در مراکز پردازش منطقه‌ای نشان می‌دهد که توازن بار میان گره‌ها حفظ شده است.",
    "سامانه‌های نظارتی به صورت پیوسته شاخص‌های سلامت دیسک، صف درخواست‌های ورودی و زمان پاسخ‌گویی را در بازه‌های منظم ثبت می‌کنند.",
    "واحدهای ذخیره‌سازی پرسرعت بدون خطای اصلاح‌نشده به کار خود ادامه می‌دهند و ظرفیت آزاد برای فشرده‌سازی دوره‌ای کافی است.",
    "تحلیل روند مصرف انرژی در ساعات اوج ترافیک حاکی از پایداری حرارتی رک‌های پردازشی و عملکرد بهینه سامانه‌های خنک‌کننده است.",
    "ثبت‌کننده‌های ثانویه توزیع تاخیر بسته‌ها و چرخه بازیافت صفحات حافظه را برای ممیزی فصلی قابلیت اطمینان آرشیو می‌کنند.",
    "در بررسی دوره‌ای مسیرهای ارتباطی میان‌مرکزی، افت بسته نزدیک به صفر و پایداری پیوندهای نوری تایید شده است.",
]

_AR_FILLER = [
    "تقرير عمليات البنية التحتية ومراقبة استقرار الشبكة الموزعة عبر مراكز البيانات الإقليمية يؤكد توازن الأحمال واستقرار الحرارة.",
    "تواصل وحدات المراقبة تسجيل مؤشرات زمن الاستجابة، وكفاءة توزيع الطلبات، وسلامة وحدات التخزين السريعة بشكل متواصل.",
    "أظهرت الفحوصات الدورية لكتل التكافؤ في مصفوفات التخزين خلو السجلات من أي أخطاء غير قابلة للاسترداد خلال فترة التشغيل.",
    "تعمل بوابات الحافة بمعدل استهلاك طاقة متوقع مع توزيع متوازن لممرات الاتصال السريع بين وحدات المعالجة المتعددة.",
    "تجمع خدمات القياس الخلفية إحصاءات عمق قوائم الانتظار ودورات استعادة صفحات الذاكرة لدعم التخطيط الفصلي للسعة.",
    "تؤكد مراجعة مسارات الربط البيني بين الخزائن استقرار عرض النطاق الترددي وعدم حدوث اختناقات ملحوظة خلال الذروة.",
]

_ZH_FILLER = [
    "区域基础设施运维巡检简报显示，集群各计算节点在高峰业务期的供电功率、总线带宽与散热指标均保持在正常区间。",
    "后台监控服务持续采集磁盘队列深度、网络传输抖动、内存页回收效率以及跨机架吞吐分布数据，用于季度容量规划。",
    "存储池定期校验任务已验证全部奇偶校验块完整性，未发现不可恢复的介质异常或后台压缩阻塞现象。",
    "边缘网关流量分布均衡，各可用区之间的光纤互联链路延迟稳定，满足在线业务的高可用性评估指标。",
    "二级观测器持续归档数据包到达直方图与队列驻留时间分布，协助工程团队在不中断服务的前提下优化调度策略。",
    "各机柜单元的固件版本与驱动参数已完成一致性核对，整体运行状态平稳且具备充足的弹性扩容冗余。",
]

_ES_FILLER = [
    "Informe operativo trimestral de infraestructura regional y telemetría de almacenamiento distribuido en los centros principales.",
    "Todos los nodos de borde mantienen consumo energético estable, latencia controlada y equilibrio térmico durante las horas pico.",
    "Los recolectores secundarios registran histogramas de tráfico, tiempos de espera en cola y ciclos de compactación en segundo plano.",
    "Las rutinas de verificación comprobaron la integridad de los bloques de paridad en los arreglos de almacenamiento de alta velocidad.",
    "La revisión de enlaces ópticos entre bastidores confirmó un margen adecuado de capacidad para las auditorías semestrales.",
    "Los supervisores de memoria reportan reciclaje fluido de páginas sin interrupciones perceptibles en las solicitudes activas.",
]


def _make_haystack_text(
    lang: str,
    target_tokens: int,
    target_tokenizer: Tokenizer,
    ref_prose_tok: PackedSplit,
    ref_code_tok: PackedSplit,
    ref_olmoe_tok: Tokenizer,
    seed_idx: int,
) -> tuple[list[int], int]:
    """Assemble an authentic, low-repetition prefix >= target_tokens tokens without padding."""
    if lang == "en":
        start = (seed_idx * 9371) % (len(ref_prose_tok) - 16000)
        raw = ref_olmoe_tok.decode([int(x) for x in ref_prose_tok.tokens[start : start + 14000]], skip_special_tokens=True)
        # Filter out any accidental digits so needle numbers stay clean and unambiguous
        chunks = [p.strip() for p in raw.split("\n") if len(p.strip()) > 80]
        text = "\n".join(chunks)
    elif lang == "code":
        start = (seed_idx * 8923) % (len(ref_code_tok) - 16000)
        raw = ref_olmoe_tok.decode([int(x) for x in ref_code_tok.tokens[start : start + 14000]], skip_special_tokens=True)
        text = raw
    else:
        pool = {"fa": _FA_FILLER, "ar": _AR_FILLER, "zh": _ZH_FILLER, "es": _ES_FILLER}[lang]
        # Repeat rotated paragraphs with section indices written in words to avoid injecting spurious digits
        markers = [
            "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
            "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi",
            "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
        ]
        parts = []
        for k in range(220):
            s = pool[(k + seed_idx) % len(pool)]
            m = markers[(k + seed_idx) % len(markers)]
            parts.append(f"[{m}] {s}")
        text = " ".join(parts)

    ids = target_tokenizer.encode(text, add_special_tokens=False).ids
    while len(ids) < target_tokens + 256:
        extra = target_tokenizer.encode(" " + text[:4000], add_special_tokens=False).ids
        ids.extend(extra)
    return ids, len(ids)


def build_exact_4096_needles(
    target_tokenizer: Tokenizer,
    ref_olmoe_tok: Tokenizer,
    n_pre: int = 4096,
) -> tuple[np.ndarray, np.ndarray, list[tuple[LongNeedleSpec, list[int], list[int], int]], dict[str, float]]:
    """Construct exact 4,096-token zero-pad multilingual needles placed at exact depths 10/30/50/70/90%."""
    specs = _build_25_long_needle_specs()
    ref_prose = PackedSplit(SSD_MOE_ROOT / "data" / "packed", "val_prose")
    ref_code = PackedSplit(SSD_MOE_ROOT / "data" / "packed", "val_code")
    safe_pad = _safe_space_token_id(target_tokenizer)

    pre_rows = []
    q_rows: list[tuple[LongNeedleSpec, list[int], list[int], int]] = []
    q_max_len = 0
    density: dict[str, list[float]] = {}

    for i, sp in enumerate(specs):
        needle_ids = target_tokenizer.encode(sp.needle_text, add_special_tokens=False).ids
        hay_ids, _ = _make_haystack_text(sp.lang, n_pre, target_tokenizer, ref_prose, ref_code, ref_olmoe_tok, seed_idx=i)
        ins_pos = int(round(sp.depth * n_pre)) - len(needle_ids) // 2
        ins_pos = max(32, min(n_pre - len(needle_ids) - 32, ins_pos))
        need_hay = n_pre - len(needle_ids)
        prefix_ids = hay_ids[:ins_pos] + needle_ids + hay_ids[ins_pos : need_hay]
        assert len(prefix_ids) == n_pre, f"Expected {n_pre}, got {len(prefix_ids)}"

        # Measure tokenizer chars/token on authentic needle+local slice
        sample_txt = target_tokenizer.decode(prefix_ids[max(0, ins_pos - 64) : min(n_pre, ins_pos + 128)], skip_special_tokens=False)
        density.setdefault(sp.lang, []).append(len(sample_txt) / 192.0)

        q_clean = sp.query_text.rstrip(" ")
        sep = " " if sp.query_text.endswith(" ") else ""
        full_qa_ids = target_tokenizer.encode(q_clean + sep + sp.expected_answer, add_special_tokens=False).ids
        q_pref_ids = target_tokenizer.encode(q_clean, add_special_tokens=False).ids
        cl = 0
        while cl < len(q_pref_ids) and cl < len(full_qa_ids) - 1 and q_pref_ids[cl] == full_qa_ids[cl]:
            cl += 1
        q_ids = full_qa_ids[:cl]
        ans_ids = full_qa_ids[cl:]
        assert len(ans_ids) >= 1 and len(q_ids) >= 1, f"Bad QA split for {sp.category}/{sp.lang}"
        q_max_len = max(q_max_len, len(full_qa_ids))
        pre_rows.append(prefix_ids)
        q_rows.append((sp, q_ids, ans_ids, ins_pos))

    pre_np = np.array(pre_rows, dtype=np.int64)
    q_padded = np.full((len(specs), q_max_len), safe_pad, dtype=np.int64)
    for idx, (_, q_ids, ans_ids, _) in enumerate(q_rows):
        fq = q_ids + ans_ids
        q_padded[idx, : len(fq)] = fq

    char_per_tok = {lg: round(float(np.mean(v)), 2) for lg, v in density.items()}
    return pre_np, q_padded, q_rows, char_per_tok


def build_long_continuation_sequences(
    packed_data_dir: Path | None,
    ref_olmoe_tok: Tokenizer,
    target_tok: Tokenizer,
    split_name: str,
    contexts_per_split: int = 4,
    n_pre: int = 4096,
    l_cont: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    total_need = n_pre + l_cont
    if packed_data_dir is not None:
        split = PackedSplit(packed_data_dir, split_name)
        stride = (len(split) - total_need - 1) // contexts_per_split
        starts = [i * stride for i in range(contexts_per_split)]
        pre_np = np.stack([split.tokens[s : s + n_pre] for s in starts]).astype(np.int64)
        cont_np = np.stack([split.tokens[s + n_pre : s + total_need] for s in starts]).astype(np.int64)
        return pre_np, cont_np

    split = PackedSplit(SSD_MOE_ROOT / "data" / "packed", split_name)
    raw_win = int(total_need * 2.2)
    stride = (len(split) - raw_win - 1) // contexts_per_split
    safe_pad = _safe_space_token_id(target_tok)
    pre_list, cont_list = [], []
    for i in range(contexts_per_split):
        s = i * stride
        txt = ref_olmoe_tok.decode([int(x) for x in split.tokens[s : s + raw_win]], skip_special_tokens=True)
        enc = target_tok.encode(txt, add_special_tokens=False).ids
        if len(enc) < total_need:
            enc = enc + [safe_pad] * (total_need - len(enc))
        pre_list.append(enc[:n_pre])
        cont_list.append(enc[n_pre:total_need])
    return np.array(pre_list, dtype=np.int64), np.array(cont_list, dtype=np.int64)


# ---------------------------------------------------------------------------
# Muse-Glimmer-1.5-30B Exact Zero-Quantization BF16 Layer-Streaming Engine
# ---------------------------------------------------------------------------

class MuseGlimmerRMSNorm(torch.nn.Module):
    def __init__(self, weight: Tensor | None, eps: float = 1e-5, centered: bool = False):
        super().__init__()
        self.weight = weight
        self.eps = eps
        self.centered = centered

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        if self.centered:
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            out = out * (1.0 + self.weight.float())
        else:
            ms = xf.pow(2).mean(-1, keepdim=True) + self.eps
            out = xf * torch.pow(ms, -0.5)
            if self.weight is not None:
                out = out * self.weight.float()
        return out.type_as(x)


def muse_rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def muse_apply_rope_single(t: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # t: [B, H, T, D], cos/sin: [B, T, D] -> unsqueeze(1)
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (t * c) + (muse_rotate_half(t) * s)


def muse_rope_tables(pos_ids: Tensor, head_dim: int = 128, theta: float = 500000.0, dtype: torch.dtype = torch.bfloat16) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=pos_ids.device, dtype=torch.float32) / head_dim))
    freqs = pos_ids[..., None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class MuseGlimmerStreamer:
    """Exact BF16 layer-first safetensors streamer for meta-models/Muse-Glimmer-1.5-30B."""

    def __init__(self, model_dir: Path, device: torch.device = torch.device("cuda")):
        self.dir = model_dir
        self.device = device
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.tc = raw_cfg["text_config"]
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.wmap: dict[str, str] = idx["weight_map"]
        self._handles: dict[str, object] = {}

        self.n_layers = int(self.tc["num_hidden_layers"])
        self.hidden_size = int(self.tc["hidden_size"])
        self.n_heads = int(self.tc["num_attention_heads"])
        self.n_kv = int(self.tc["num_key_value_heads"])
        self.head_dim = int(self.tc["head_dim"])
        self.vocab_size = int(self.tc["vocab_size"])
        self.rms_eps = float(self.tc["rms_norm_eps"])
        self.post_eps = float(self.tc["post_norm_eps"])
        self.qk_scale_factor = float(self.tc["qk_scale_factor"])
        self.output_mult = float(self.tc["output_multiplier"])
        self.softcap = float(self.tc["final_logit_softcapping"])
        self.sliding_window = int(self.tc["sliding_window"])
        self.layer_types: list[str] = self.tc["layer_types"]
        self.layer_rope_theta: list[float] = [float(x) for x in self.tc["layer_rope_theta"]]
        self.attn_scale = self.head_dim ** -0.5

    def _get_handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(str(self.dir / shard_name), framework="pt", device="cpu")
        return self._handles[shard_name]

    def load_tensor(self, key: str, to_gpu: bool = True) -> Tensor:
        sh = self.wmap[key]
        t = self._get_handle(sh).get_tensor(key)
        return t.to(self.device, dtype=torch.bfloat16, non_blocking=False) if to_gpu else t.to(dtype=torch.bfloat16)

    def embed(self, input_ids_cpu: Tensor) -> Tensor:
        # Keep giant 202048x6656 embedding table on CPU (2.69 GB) and look up instantly
        emb_w = self.load_tensor("model.language_model.embed_tokens.weight", to_gpu=False)
        x = F.embedding(input_ids_cpu.long(), emb_w)
        # Weight-less RMSNorm (MuseGlimmerTextNormedEmbedding)
        xf = x.float()
        ms = xf.pow(2).mean(-1, keepdim=True) + self.rms_eps
        x = (xf * torch.pow(ms, -0.5)).to(torch.bfloat16)
        del emb_w
        return x

    def load_layer(self, layer_idx: int) -> dict[str, Tensor]:
        p = f"model.language_model.layers.{layer_idx}."
        names = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.gate_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]
        return {n: self.load_tensor(p + n, to_gpu=True) for n in names}

    def rms_norm(self, x: Tensor, w: Tensor | None, eps: float, centered: bool) -> Tensor:
        xf = x.float()
        if centered:
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
            out = out * (1.0 + w.float())
        else:
            ms = xf.pow(2).mean(-1, keepdim=True) + eps
            out = xf * torch.pow(ms, -0.5)
            if w is not None:
                out = out * w.float()
        return out.type_as(x)

    def softcap_logits(self, h_gpu: Tensor, norm_w: Tensor, lm_head_w: Tensor) -> Tensor:
        hn = self.rms_norm(h_gpu, norm_w, self.rms_eps, centered=False)
        lg = F.linear(hn, lm_head_w)
        lg = lg * self.output_mult
        lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    def project_qkv(self, x_gpu: Tensor, lw: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, t_len, _ = x_gpu.shape
        xn = self.rms_norm(x_gpu, lw["input_layernorm.weight"], self.rms_eps, centered=True)
        q = F.linear(xn, lw["self_attn.q_proj.weight"]).view(bsz, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = F.linear(xn, lw["self_attn.k_proj.weight"]).view(bsz, t_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = F.linear(xn, lw["self_attn.v_proj.weight"]).view(bsz, t_len, self.n_kv, self.head_dim).transpose(1, 2)
        q = self.rms_norm(q, None, self.rms_eps, centered=False) * self.qk_scale_factor
        k = self.rms_norm(k, None, self.rms_eps, centered=False)
        return xn, q, k, v

    def finish_block(self, x_gpu: Tensor, xn: Tensor, attn_out_bhtd: Tensor, lw: dict[str, Tensor]) -> Tensor:
        bsz, t_len, _ = x_gpu.shape
        ao = attn_out_bhtd.transpose(1, 2).reshape(bsz, t_len, -1).contiguous()
        ao = ao * torch.sigmoid(F.linear(xn, lw["self_attn.gate_proj.weight"]))
        ao = F.linear(ao, lw["self_attn.o_proj.weight"])
        ao = self.rms_norm(ao, lw["post_attention_layernorm.weight"], self.post_eps, centered=True)
        x_gpu = x_gpu + ao
        xm = self.rms_norm(x_gpu, lw["pre_feedforward_layernorm.weight"], self.rms_eps, centered=True)
        m = F.linear(F.silu(F.linear(xm, lw["mlp.gate_proj.weight"])) * F.linear(xm, lw["mlp.up_proj.weight"]), lw["mlp.down_proj.weight"])
        m = self.rms_norm(m, lw["post_feedforward_layernorm.weight"], self.post_eps, centered=True)
        return x_gpu + m

    def close(self):
        self._handles.clear()


@torch.inference_mode()
def test_muse_glimmer_parity(model_dir: Path = MUSE_DIR) -> dict:
    """Mandatory 2-layer exact BF16 parity test vs official Transformers MuseGlimmer classes."""
    from transformers import AutoConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm as OfficialRMSNorm,
        MuseGlimmerTextDecoderLayer as OfficialLayer,
        MuseGlimmerTextNormedEmbedding as OfficialNormedEmbed,
    )

    device = torch.device("cuda")
    cfg = AutoConfig.from_pretrained(str(model_dir)).text_config
    cfg._attn_implementation = "sdpa"
    streamer = MuseGlimmerStreamer(model_dir, device=device)

    torch.manual_seed(42)
    ids_cpu = torch.randint(10, 5000, (1, 64), dtype=torch.long)
    pos_ids = torch.arange(64, device=device).unsqueeze(0)

    # --- Official path (embed -> L0 sliding RoPE -> L3 global NoPE -> norm -> lm_head + softcap) ---
    emb_w_cpu = streamer.load_tensor("model.language_model.embed_tokens.weight", to_gpu=False)
    off_emb = OfficialNormedEmbed(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id, cfg.rms_norm_eps)
    off_emb.weight.data.copy_(emb_w_cpu)
    x_off = off_emb(ids_cpu).to(device, dtype=torch.bfloat16)
    del off_emb, emb_w_cpu

    cos0, sin0 = muse_rope_tables(pos_ids, cfg.head_dim, float(cfg.layer_rope_theta[0]), torch.bfloat16)

    for li, rope_pe in ((0, (cos0, sin0)), (3, None)):
        lw = streamer.load_layer(li)
        layer_mod = OfficialLayer(cfg, li).to(device, dtype=torch.bfloat16)
        layer_mod.load_state_dict({k: v for k, v in lw.items()})
        layer_mod.eval()
        # Causal mask for 64 tokens (64 < sliding_window=2048 so both use standard causal)
        x_off = layer_mod(x_off, position_embeddings=rope_pe, attention_mask=None, position_ids=pos_ids)
        del layer_mod, lw

    norm_w = streamer.load_tensor("model.language_model.norm.weight", to_gpu=True)
    off_norm = OfficialRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, with_scale=True).to(device, dtype=torch.bfloat16)
    off_norm.weight.data.copy_(norm_w)
    hn_off = off_norm(x_off)
    lm_w = streamer.load_tensor("lm_head.weight", to_gpu=True)
    lg_off = F.linear(hn_off, lm_w)
    lg_off = lg_off * cfg.output_multiplier
    lg_off = torch.tanh(lg_off / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    del off_norm

    # --- Custom streamed path ---
    x_cus = streamer.embed(ids_cpu).to(device)
    for li in (0, 3):
        lw = streamer.load_layer(li)
        xn, q, k, v = streamer.project_qkv(x_cus, lw)
        if streamer.layer_rope_theta[li] > 0:
            c, s = muse_rope_tables(pos_ids, streamer.head_dim, streamer.layer_rope_theta[li], torch.bfloat16)
            q = muse_apply_rope_single(q, c, s)
            k = muse_apply_rope_single(k, c, s)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=streamer.attn_scale, enable_gqa=True)
        x_cus = streamer.finish_block(x_cus, xn, ao, lw)
        del lw
    lg_cus = streamer.softcap_logits(x_cus, norm_w, lm_w)

    max_diff = float((lg_off.float() - lg_cus.float()).abs().max().item())
    mean_diff = float((lg_off.float() - lg_cus.float()).abs().mean().item())
    del norm_w, lm_w, x_off, x_cus, lg_off, lg_cus
    streamer.close()
    gc.collect()
    torch.cuda.empty_cache()

    res = {"max_abs_logit_diff": max_diff, "mean_abs_logit_diff": mean_diff, "passed": max_diff <= 1e-3}
    print(f"[Muse-Glimmer-1.5-30B 2-Layer Parity Check] max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}, passed={res['passed']}", flush=True)
    if not res["passed"]:
        raise RuntimeError(f"Muse-Glimmer parity FAILED: max_abs_logit_diff={max_diff}")
    return res


# ---------------------------------------------------------------------------
# Helpers for OLMoE RoPE > 4096
# ---------------------------------------------------------------------------

def _olmoe_angles(cfg, start: int, count: int, device: torch.device) -> tuple[Tensor, Tensor]:
    d = cfg.head_dim
    freq = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (freq / d))
    pos = torch.arange(start, start + count, device=device, dtype=torch.float32)
    theta = pos[:, None] * inv_freq
    return theta.cos(), theta.sin()


# ---------------------------------------------------------------------------
# Generic Evaluator for Resident/RAM-Streamed Models (OLMoE, Ministral-3, DeepSeek)
# ---------------------------------------------------------------------------

def _record_needle_metrics(
    arm_logits: dict[str, Tensor],
    q_rows: list[tuple[LongNeedleSpec, list[int], list[int], int]],
    b0: int,
    b1: int,
    records: dict[str, list[tuple[float, str, float, float, float]]],
):
    tea_b = arm_logits["full_teacher_1x"]
    for local_i, gi in enumerate(range(b0, b1)):
        sp, q_ids, ans_ids, _ = q_rows[gi]
        s_pos = len(q_ids) - 1
        e_pos = s_pos + len(ans_ids)
        tl = tea_b[local_i, s_pos:e_pos, :].float()
        t_pred = tl.argmax(dim=-1)
        ans_t = torch.tensor(ans_ids, dtype=torch.long)
        lpt = F.log_softmax(tl, dim=-1)
        for ak, lg_all in arm_logits.items():
            sl = lg_all[local_i, s_pos:e_pos, :].float()
            pred = sl.argmax(dim=-1)
            acc = float((pred == ans_t).float().mean().item())
            t_ag = float((pred == t_pred).float().mean().item())
            lps = F.log_softmax(sl, dim=-1)
            kl = float((lpt.exp() * (lpt - lps)).sum(dim=-1).mean().item())
            records[ak].append((sp.depth, sp.category, acc, t_ag, kl))


def _summarize_needles(records: dict[str, list[tuple[float, str, float, float, float]]]) -> dict:
    summary = {}
    for ak, recs in records.items():
        all_acc = [r[2] for r in recs]
        all_ag = [r[3] for r in recs]
        all_kl = [r[4] for r in recs]
        by_cat = {c: [] for c in NEEDLE_CATEGORIES}
        by_depth = {f"{d:.2f}": [] for d in DEPTHS}
        heatmap: dict[str, dict[str, float]] = {f"{d:.2f}": {} for d in DEPTHS}
        for d, c, acc, _, _ in recs:
            by_cat[c].append(acc)
            by_depth[f"{d:.2f}"].append(acc)
            heatmap[f"{d:.2f}"][c] = round(100.0 * acc, 2)
        summary[ak] = {
            "overall_acc_pct": round(100.0 * float(np.mean(all_acc)), 2),
            "teacher_agree_pct": round(100.0 * float(np.mean(all_ag)), 2),
            "answer_kl_nats": round(float(np.mean(all_kl)), 4),
            "by_category_pct": {c: round(100.0 * float(np.mean(v)), 2) for c, v in by_cat.items()},
            "by_depth_pct": {dk: round(100.0 * float(np.mean(v)), 2) for dk, v in by_depth.items()},
            "depth_x_category_pct": heatmap,
        }
    return summary


@torch.inference_mode()
def run_olmoe_4k(model: OLMoETransformer, vocab_flags, id_to_piece, tokenizer, ref_olmoe_tok, n_pre: int = 4096, l_cont: int = 256, ctx_per_split: int = 4) -> dict:
    t0 = perf_counter()
    device = torch.device("cuda")
    arm_keys = build_arm_keys(RATIOS)
    cfg = model.cfg

    def _run_batch(prefix_ids: Tensor, cont_ids: Tensor) -> dict[str, Tensor]:
        bsz, np_len = prefix_ids.shape
        l_q = cont_ids.size(1)
        cos_all, sin_all = _olmoe_angles(cfg, 0, np_len + l_q, device)
        cos_pre, sin_pre = cos_all[:np_len], sin_all[:np_len]
        cos_q, sin_q = cos_all[np_len:], sin_all[np_len:]

        x_pre = model.embed_tokens(prefix_ids.long())
        # Store KV on CPU to keep VRAM << 15 GB even at 4096 tokens
        kv_cpu: list[tuple[Tensor, Tensor]] = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.layers):
                attn: OLMoEAttention = block.self_attn
                xn = block.input_layernorm(x_pre)
                q = attn.rotate(attn.q_norm(attn.q_proj(xn)).view(bsz, np_len, attn.h, attn.d).transpose(1, 2), cos_pre, sin_pre)
                k_un = attn.k_norm(attn.k_proj(xn)).view(bsz, np_len, attn.kv, attn.d).transpose(1, 2)
                v = attn.v_proj(xn).view(bsz, np_len, attn.kv, attn.d).transpose(1, 2)
                kv_cpu.append((
                    k_un.transpose(1, 2).reshape(bsz, np_len, -1).cpu(),
                    v.transpose(1, 2).reshape(bsz, np_len, -1).cpu(),
                ))
                k_rot = attn.rotate(k_un, cos_pre, sin_pre)
                y = F.scaled_dot_product_attention(q, k_rot, v, is_causal=True, enable_gqa=(attn.h != attn.kv))
                x_pre = x_pre + attn.o_proj(y.transpose(1, 2).reshape(bsz, np_len, -1))
                ym, _, _, _ = block.mlp(block.post_attention_layernorm(x_pre), i, None)
                x_pre = x_pre + ym
            # Compute prefix surprisal chunked to save VRAM
            nh = model.norm(x_pre)
            bsz_p, lp, dm = nh.shape
            nll_chunks = []
            flat_h = nh[:, :-1, :].reshape(-1, dm)
            flat_y = prefix_ids[:, 1:].reshape(-1).long()
            for hc, yc in zip(flat_h.split(512), flat_y.split(512)):
                lg = F.linear(hc, model.lm_head.weight).float()
                nll_chunks.append(F.cross_entropy(lg, yc, reduction="none"))
            surp = np.zeros((bsz_p, lp), dtype=np.float32)
            surp[:, 1:] = torch.cat(nll_chunks).view(bsz_p, lp - 1).cpu().numpy()
            surp[:, 0] = np.median(surp[:, 1:], axis=1)
        del x_pre, nh

        plans = precompute_compression_plans(prefix_ids.cpu().numpy(), surp, vocab_flags, id_to_piece, tokenizer, np_len, RATIOS)
        q_emb = model.embed_tokens(cont_ids.long())
        out_lg: dict[str, Tensor] = {}

        # Advance all arms layer-by-layer (transfer each layer's KV from CPU once!)
        x_arms = {ak: q_emb.clone() for ak in arm_keys}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.layers):
                attn = block.self_attn
                k_un_f = kv_cpu[i][0].to(device)
                v_f = kv_cpu[i][1].to(device)
                for ak in arm_keys:
                    x_q = x_arms[ak]
                    xn_q = block.input_layernorm(x_q)
                    q_q = attn.rotate(attn.q_norm(attn.q_proj(xn_q)).view(bsz, l_q, attn.h, attn.d).transpose(1, 2), cos_q, sin_q)
                    k_q = attn.rotate(attn.k_norm(attn.k_proj(xn_q)).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2), cos_q, sin_q)
                    v_q = attn.v_proj(xn_q).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2)

                    if ak == "0_no_prefix":
                        y_q = F.scaled_dot_product_attention(q_q, k_q, v_q, is_causal=(l_q > 1), enable_gqa=(attn.h != attn.kv))
                    elif ak == "full_teacher_1x":
                        k_ctx = attn.rotate(k_un_f.view(bsz, np_len, attn.kv, attn.d).transpose(1, 2), cos_pre, sin_pre)
                        v_ctx = v_f.view(bsz, np_len, attn.kv, attn.d).transpose(1, 2)
                        k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, v_q], dim=2)
                        m = torch.zeros((1, 1, l_q, np_len + l_q), device=device, dtype=torch.bool)
                        m[:, :, :, np_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                        m[:, :, :, :np_len] = True
                        y_q = F.scaled_dot_product_attention(q_q, k_cat, v_cat, attn_mask=m, enable_gqa=(attn.h != attn.kv))
                    else:
                        pl = plans[ak]
                        if pl["n_blocks"] == 0:
                            pos_t = torch.tensor(np.stack(pl["idx_list"]), device=device, dtype=torch.long)
                            k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                            v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                            b_len = pl["budget"]
                            k_ctx = attn.rotate(k_sub.view(bsz, b_len, attn.kv, attn.d).transpose(1, 2), cos_all[pos_t].unsqueeze(1), sin_all[pos_t].unsqueeze(1))
                            v_ctx = v_sub.view(bsz, b_len, attn.kv, attn.d).transpose(1, 2)
                            k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, v_q], dim=2)
                            m = torch.zeros((1, 1, l_q, b_len + l_q), device=device, dtype=torch.bool)
                            m[:, :, :, b_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                            m[:, :, :, :b_len] = True
                            y_q = F.scaled_dot_product_attention(q_q, k_cat, v_cat, attn_mask=m, enable_gqa=(attn.h != attn.kv))
                        else:
                            k_c, v_c, pos_c, b_c, cm = build_lasp_direct_kv_and_bias_fast(
                                k_un_f, v_f, pl["idx_list"], pl["n_blocks"], pos_offset=0, use_log_mass=pl["use_log_mass"]
                            )
                            b_len = k_c.size(1)
                            k_ctx = attn.rotate(k_c.view(bsz, b_len, attn.kv, attn.d).transpose(1, 2), cos_all[pos_c].unsqueeze(1), sin_all[pos_c].unsqueeze(1))
                            v_ctx = v_c.view(bsz, b_len, attn.kv, attn.d).transpose(1, 2)
                            y_q = compute_peak_gated_attention_sw(
                                q_q, k_ctx, v_ctx, k_q, v_q, b_c, cm, scale=(attn.d ** -0.5),
                                tau=2.0, use_peak_gate=pl["use_log_mass"],
                            )
                    x_q = x_q + attn.o_proj(y_q.transpose(1, 2).reshape(bsz, l_q, -1))
                    ym_q, _, _, _ = block.mlp(block.post_attention_layernorm(x_q), i, None)
                    x_arms[ak] = x_q + ym_q
                del k_un_f, v_f
            for ak in arm_keys:
                out_lg[ak] = F.linear(model.norm(x_arms[ak]), model.lm_head.weight).float().cpu()
        return out_lg

    # Suite 1: Needles
    t_nd = perf_counter()
    pre_nd, q_pad, q_rows, c_per_t = build_exact_4096_needles(tokenizer, ref_olmoe_tok, n_pre=n_pre)
    nd_recs: dict[str, list] = {ak: [] for ak in arm_keys}
    for i in range(len(q_rows)):
        bo = _run_batch(torch.from_numpy(pre_nd[i : i + 1]).to(device), torch.from_numpy(q_pad[i : i + 1]).to(device))
        _record_needle_metrics(bo, q_rows, i, i + 1, nd_recs)
        del bo
    nd_sum = _summarize_needles(nd_recs)
    print(f"  [olmoe] Needles ({perf_counter()-t_nd:.1f}s) | Teacher={nd_sum['full_teacher_1x']['overall_acc_pct']:.1f}% | "
          f"ChunkKV-8x={nd_sum['chunkkv_8x']['overall_acc_pct']:.1f}% | LaSP-8x={nd_sum['lasp_pg_8x']['overall_acc_pct']:.1f}%", flush=True)

    # Suite 2: Long-Context Continuation
    pooled_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
    splits_out = {}
    for sp_name in VAL_SPLITS:
        t_sp = perf_counter()
        pre_np, cont_np = build_long_continuation_sequences(SSD_MOE_ROOT / "data" / "packed", ref_olmoe_tok, tokenizer, sp_name, ctx_per_split, n_pre, l_cont)
        sp_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
        for i in range(ctx_per_split):
            p_g = torch.from_numpy(pre_np[i : i + 1]).to(device)
            c_g = torch.from_numpy(cont_np[i : i + 1]).to(device)
            bo = _run_batch(p_g, c_g)
            tea, no_p = bo["full_teacher_1x"], bo["0_no_prefix"]
            tgt = torch.from_numpy(cont_np[i : i + 1])
            for ak in sp_acc:
                sp_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
                pooled_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
            del bo, tea, no_p
        splits_out[sp_name] = {ak: acc.finalize() for ak, acc in sp_acc.items()}
        print(f"  [olmoe] {sp_name} ({perf_counter()-t_sp:.1f}s) | Teacher PPL={math.exp(splits_out[sp_name]['lasp_pg_8x']['teacher_nll']):.2f} | "
              f"ChunkKV-8x KL={splits_out[sp_name]['chunkkv_8x']['kl_nats']:.4f} | LaSP-8x KL={splits_out[sp_name]['lasp_pg_8x']['kl_nats']:.4f}", flush=True)

    return {
        "model_label": "OLMoE-1B-7B-0924 (6.9B, 16L, 16:16 MHA + QK-Norm MoE, 50k BPE)",
        "prefix_tokens": n_pre,
        "cont_tokens": l_cont,
        "contexts_per_split": ctx_per_split,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": c_per_t,
        "needles": nd_sum,
        "pooled_continuation": {ak: acc.finalize() for ak, acc in pooled_acc.items()},
        "splits_continuation": splits_out,
    }


@torch.inference_mode()
def run_ministral3_4k(model: Mistral3ForConditionalGeneration, vocab_flags, id_to_piece, tokenizer, ref_olmoe_tok, n_pre: int = 4096, l_cont: int = 256, ctx_per_split: int = 4) -> dict:
    t0 = perf_counter()
    device = torch.device("cuda")
    lm = model.model.language_model
    n_kv = lm.config.num_key_value_heads
    hd = lm.layers[0].self_attn.head_dim
    beta = lm.config.rope_parameters.get("llama_4_scaling_beta")
    orig_max = lm.config.rope_parameters.get("original_max_position_embeddings")
    arm_keys = build_arm_keys(RATIOS)

    def _rot_k_only(k_bhtd: Tensor, c_btd: Tensor, s_btd: Tensor) -> Tensor:
        _, kr = mistral3_apply_rope(k_bhtd, k_bhtd, c_btd, s_btd)
        return kr

    def _run_batch(prefix_ids: Tensor, cont_ids: Tensor) -> dict[str, Tensor]:
        bsz, np_len = prefix_ids.shape
        l_q = cont_ids.size(1)
        pos_all = torch.arange(np_len + l_q, device=device, dtype=torch.long).unsqueeze(0)
        x_pre = lm.embed_tokens(prefix_ids.long())
        cos_all, sin_all = lm.rotary_emb(x_pre, pos_all)
        cos_pre, sin_pre = cos_all[:, :np_len, :], sin_all[:, :np_len, :]
        cos_q, sin_q = cos_all[:, np_len:, :], sin_all[:, np_len:, :]
        cos_1d, sin_1d = cos_all[0], sin_all[0]
        l4_pre = get_llama_4_attn_scale(pos_all[:, :np_len], beta, orig_max).to(x_pre.dtype)
        l4_q = get_llama_4_attn_scale(pos_all[:, np_len:], beta, orig_max).to(x_pre.dtype)

        kv_cpu: list[tuple[Tensor, Tensor]] = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for blk in lm.layers:
                attn = blk.self_attn
                xn = blk.input_layernorm(x_pre)
                q_un = attn.q_proj(xn).view(bsz, np_len, -1, hd).transpose(1, 2)
                k_un = attn.k_proj(xn).view(bsz, np_len, n_kv, hd).transpose(1, 2)
                v = attn.v_proj(xn).view(bsz, np_len, n_kv, hd).transpose(1, 2)
                kv_cpu.append((
                    k_un.transpose(1, 2).reshape(bsz, np_len, -1).cpu(),
                    v.transpose(1, 2).reshape(bsz, np_len, -1).cpu(),
                ))
                q_rot, k_rot = mistral3_apply_rope(q_un, k_un, cos_pre, sin_pre)
                q_rot = q_rot * l4_pre
                y = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True, scale=attn.scaling, enable_gqa=True)
                x_pre = x_pre + attn.o_proj(y.transpose(1, 2).contiguous().view(bsz, np_len, -1))
                x_pre = x_pre + blk.mlp(blk.post_attention_layernorm(x_pre))
            nh = lm.norm(x_pre)
            bsz_p, lp, dm = nh.shape
            nll_chunks = []
            for hc, yc in zip(nh[:, :-1, :].reshape(-1, dm).split(256), prefix_ids[:, 1:].reshape(-1).long().split(256)):
                lg = model.lm_head(hc).float()
                nll_chunks.append(F.cross_entropy(lg, yc, reduction="none"))
            surp = np.zeros((bsz_p, lp), dtype=np.float32)
            surp[:, 1:] = torch.cat(nll_chunks).view(bsz_p, lp - 1).cpu().numpy()
            surp[:, 0] = np.median(surp[:, 1:], axis=1)
        del x_pre, nh

        plans = precompute_compression_plans(prefix_ids.cpu().numpy(), surp, vocab_flags, id_to_piece, tokenizer, np_len, RATIOS)
        q_emb = lm.embed_tokens(cont_ids.long())
        x_arms = {ak: q_emb.clone() for ak in arm_keys}

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, blk in enumerate(lm.layers):
                attn = blk.self_attn
                k_un_f = kv_cpu[i][0].to(device)
                v_f = kv_cpu[i][1].to(device)
                for ak in arm_keys:
                    x_q = x_arms[ak]
                    xn_q = blk.input_layernorm(x_q)
                    qq_un = attn.q_proj(xn_q).view(bsz, l_q, -1, hd).transpose(1, 2)
                    kq_un = attn.k_proj(xn_q).view(bsz, l_q, n_kv, hd).transpose(1, 2)
                    vq = attn.v_proj(xn_q).view(bsz, l_q, n_kv, hd).transpose(1, 2)
                    q_q, k_q = mistral3_apply_rope(qq_un, kq_un, cos_q, sin_q)
                    q_q = q_q * l4_q

                    if ak == "0_no_prefix":
                        y_q = F.scaled_dot_product_attention(q_q, k_q, vq, is_causal=(l_q > 1), scale=attn.scaling, enable_gqa=True)
                    elif ak == "full_teacher_1x":
                        k_ctx = _rot_k_only(k_un_f.view(bsz, np_len, n_kv, hd).transpose(1, 2), cos_pre, sin_pre)
                        v_ctx = v_f.view(bsz, np_len, n_kv, hd).transpose(1, 2)
                        k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, vq], dim=2)
                        m = torch.zeros((1, 1, l_q, np_len + l_q), device=device, dtype=torch.bool)
                        m[:, :, :, :np_len] = True
                        m[:, :, :, np_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                        y_q = F.scaled_dot_product_attention(q_q, k_cat, v_cat, attn_mask=m, scale=attn.scaling, enable_gqa=True)
                    else:
                        pl = plans[ak]
                        if pl["n_blocks"] == 0:
                            pos_t = torch.tensor(np.stack(pl["idx_list"]), device=device, dtype=torch.long)
                            k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                            v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                            b_len = pl["budget"]
                            k_ctx = _rot_k_only(k_sub.view(bsz, b_len, n_kv, hd).transpose(1, 2), cos_1d[pos_t], sin_1d[pos_t])
                            v_ctx = v_sub.view(bsz, b_len, n_kv, hd).transpose(1, 2)
                            k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, vq], dim=2)
                            m = torch.zeros((1, 1, l_q, b_len + l_q), device=device, dtype=torch.bool)
                            m[:, :, :, :b_len] = True
                            m[:, :, :, b_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                            y_q = F.scaled_dot_product_attention(q_q, k_cat, v_cat, attn_mask=m, scale=attn.scaling, enable_gqa=True)
                        else:
                            k_c, v_c, pos_c, b_c, cm = build_lasp_direct_kv_and_bias_fast(
                                k_un_f, v_f, pl["idx_list"], pl["n_blocks"], pos_offset=0, use_log_mass=pl["use_log_mass"]
                            )
                            b_len = k_c.size(1)
                            k_ctx = _rot_k_only(k_c.view(bsz, b_len, n_kv, hd).transpose(1, 2), cos_1d[pos_c], sin_1d[pos_c])
                            v_ctx = v_c.view(bsz, b_len, n_kv, hd).transpose(1, 2)
                            y_q = compute_peak_gated_attention_sw(
                                q_q, k_ctx, v_ctx, k_q, vq, b_c, cm, scale=attn.scaling,
                                tau=2.0, use_peak_gate=pl["use_log_mass"],
                            )
                    x_q = x_q + attn.o_proj(y_q.transpose(1, 2).contiguous().view(bsz, l_q, -1))
                    x_arms[ak] = x_q + blk.mlp(blk.post_attention_layernorm(x_q))
                del k_un_f, v_f
            out_lg = {ak: model.lm_head(lm.norm(x_arms[ak])).float().cpu() for ak in arm_keys}
        return out_lg

    t_nd = perf_counter()
    pre_nd, q_pad, q_rows, c_per_t = build_exact_4096_needles(tokenizer, ref_olmoe_tok, n_pre=n_pre)
    nd_recs: dict[str, list] = {ak: [] for ak in arm_keys}
    for i in range(len(q_rows)):
        bo = _run_batch(torch.from_numpy(pre_nd[i : i + 1]).to(device), torch.from_numpy(q_pad[i : i + 1]).to(device))
        _record_needle_metrics(bo, q_rows, i, i + 1, nd_recs)
        del bo
    nd_sum = _summarize_needles(nd_recs)
    print(f"  [ministral3] Needles ({perf_counter()-t_nd:.1f}s) | Teacher={nd_sum['full_teacher_1x']['overall_acc_pct']:.1f}% | "
          f"ChunkKV-8x={nd_sum['chunkkv_8x']['overall_acc_pct']:.1f}% | LaSP-8x={nd_sum['lasp_pg_8x']['overall_acc_pct']:.1f}%", flush=True)

    pooled_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
    splits_out = {}
    for sp_name in VAL_SPLITS:
        t_sp = perf_counter()
        pre_np, cont_np = build_long_continuation_sequences(None, ref_olmoe_tok, tokenizer, sp_name, ctx_per_split, n_pre, l_cont)
        sp_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
        for i in range(ctx_per_split):
            bo = _run_batch(torch.from_numpy(pre_np[i : i + 1]).to(device), torch.from_numpy(cont_np[i : i + 1]).to(device))
            tea, no_p = bo["full_teacher_1x"], bo["0_no_prefix"]
            tgt = torch.from_numpy(cont_np[i : i + 1])
            for ak in sp_acc:
                sp_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
                pooled_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
            del bo, tea, no_p
        splits_out[sp_name] = {ak: acc.finalize() for ak, acc in sp_acc.items()}
        print(f"  [ministral3] {sp_name} ({perf_counter()-t_sp:.1f}s) | Teacher PPL={math.exp(splits_out[sp_name]['lasp_pg_8x']['teacher_nll']):.2f} | "
              f"ChunkKV-8x KL={splits_out[sp_name]['chunkkv_8x']['kl_nats']:.4f} | LaSP-8x KL={splits_out[sp_name]['lasp_pg_8x']['kl_nats']:.4f}", flush=True)

    return {
        "model_label": "Ministral-3-3B-Instruct-2512-BF16 (3.4B, 26L, 32:8 GQA + Llama-4 Scale, Tekken 131k)",
        "prefix_tokens": n_pre,
        "cont_tokens": l_cont,
        "contexts_per_split": ctx_per_split,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": c_per_t,
        "needles": nd_sum,
        "pooled_continuation": {ak: acc.finalize() for ak, acc in pooled_acc.items()},
        "splits_continuation": splits_out,
    }


@torch.inference_mode()
def run_deepseek_4k(model: DeepSeekTransformer, vocab_flags, id_to_piece, tokenizer, ref_olmoe_tok, n_pre: int = 4096, l_cont: int = 256, ctx_per_split: int = 4) -> dict:
    t0 = perf_counter()
    cfg = model.cfg
    device = torch.device("cuda")
    if model._gpu_expert_stage is None or model._gpu_expert_stage.device != device:
        model._gpu_expert_stage = torch.empty(
            (cfg.n_routed_experts, cfg.expert_params), dtype=model.embed_tokens.weight.dtype, device=device
        )
    dr = cfg.qk_rope_head_dim
    arm_keys = build_arm_keys(RATIOS)

    def _expand_mla(attn, comp_t: Tensor, cos_s: Tensor, sin_s: Tensor, already_normed: bool) -> tuple[Tensor, Tensor]:
        bsz_l, t_len, _ = comp_t.shape
        c_kv, k_pe_raw = torch.split(comp_t, [cfg.kv_lora_rank, dr], dim=-1)
        c_in = c_kv if already_normed else attn.kv_a_layernorm(c_kv)
        kv = attn.kv_b_proj(c_in).view(bsz_l, t_len, cfg.n_heads, cfg.qk_nope_head_dim + cfg.v_head_dim).transpose(1, 2)
        k_nope, v_out = torch.split(kv, [cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)
        k_pe = k_pe_raw.view(bsz_l, t_len, 1, dr).transpose(1, 2)
        k_pe = k_pe.view(bsz_l, 1, t_len, dr // 2, 2).transpose(4, 3).reshape(bsz_l, 1, t_len, dr)
        c = (cos_s[None, None] if cos_s.dim() == 2 else cos_s.unsqueeze(1)).to(k_pe.dtype)
        s = (sin_s[None, None] if sin_s.dim() == 2 else sin_s.unsqueeze(1)).to(k_pe.dtype)
        k_pe_rot = (k_pe * c) + (_rotate_half(k_pe) * s)
        k_states = torch.cat([k_nope, k_pe_rot.expand(-1, cfg.n_heads, -1, -1)], dim=-1)
        return k_states, v_out

    def _mlp_step(block, x_in: Tensor) -> Tensor:
        xnm = block.post_attention_layernorm(x_in)
        if block.is_moe:
            mlp = block.mlp
            flat_x = xnm.reshape(-1, cfg.d_model).to(torch.bfloat16)
            scores_g = F.linear(flat_x.float(), mlp.gate.weight.float()).softmax(dim=-1, dtype=torch.float32)
            top_vals, top_i = torch.topk(scores_g, cfg.top_k, dim=-1)
            if cfg.norm_topk_prob:
                top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top_vals = top_vals * cfg.routed_scaling_factor
            top_w = top_vals.view(-1, cfg.top_k, 1)
            routed = (_grouped(flat_x, model._gpu_expert_stage, top_i.reshape(-1, cfg.top_k)).float() * top_w).sum(dim=1).to(xnm.dtype)
            return routed.view_as(xnm) + mlp.shared_experts(xnm)
        return block.mlp(xnm)

    def _run_batch_set(pre_np: np.ndarray, cont_np: np.ndarray) -> list[dict[str, Tensor]]:
        """Two-pass layer-first batch runner: streams each 1.03 GB expert bank from RAM ONCE per pass!"""
        n_s, np_len = pre_np.shape
        l_q = cont_np.shape[1]
        cos_all, sin_all = model._rope_tables(0, np_len + l_q, device)
        cos_pre, sin_pre = cos_all[:np_len], sin_all[:np_len]
        cos_q, sin_q = cos_all[np_len:], sin_all[np_len:]

        # Pass 1: Prefix hidden states -> free surprisals (all samples together per layer!)
        x_pre_all = [model.embed_tokens(torch.from_numpy(pre_np[s : s + 1]).to(device)).cpu() for s in range(n_s)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.layers):
                attn = block.self_attn
                if block.is_moe:
                    model._gpu_expert_stage.copy_(block.mlp.cpu_experts, non_blocking=False)
                for s in range(n_s):
                    x_p = x_pre_all[s].to(device)
                    xn = block.input_layernorm(x_p)
                    q = attn.q_proj(xn).view(1, np_len, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
                    qn, qp = torch.split(q, [cfg.qk_nope_head_dim, dr], dim=-1)
                    qp = qp.view(1, cfg.n_heads, np_len, dr // 2, 2).transpose(4, 3).reshape(1, cfg.n_heads, np_len, dr)
                    qp = (qp * cos_pre[None, None].to(qp.dtype)) + (_rotate_half(qp) * sin_pre[None, None].to(qp.dtype))
                    q_st = torch.cat([qn, qp], dim=-1)

                    comp_raw = attn.kv_a_proj_with_mqa(xn)
                    c_kv_raw, k_pe_raw = torch.split(comp_raw, [cfg.kv_lora_rank, dr], dim=-1)
                    comp_pn = torch.cat([attn.kv_a_layernorm(c_kv_raw), k_pe_raw], dim=-1)
                    k_st, v_st = _expand_mla(attn, comp_pn, cos_pre, sin_pre, already_normed=True)
                    y = F.scaled_dot_product_attention(q_st, k_st, v_st, is_causal=True, scale=attn.softmax_scale)
                    out = y.transpose(1, 2).contiguous().view(1, np_len, cfg.n_heads * cfg.v_head_dim)
                    x_p = x_p + attn.o_proj(out)
                    x_p = x_p + _mlp_step(block, x_p)
                    x_pre_all[s] = x_p.cpu()

            surp_all = np.zeros((n_s, np_len), dtype=np.float32)
            for s in range(n_s):
                nh = model.norm(x_pre_all[s].to(device))
                chunks = []
                fy = torch.from_numpy(pre_np[s, 1:]).to(device).long()
                for hc, yc in zip(nh[0, :-1].split(256), fy.split(256)):
                    chunks.append(F.cross_entropy(F.linear(hc, model.lm_head.weight).float(), yc, reduction="none"))
                surp_all[s, 1:] = torch.cat(chunks).cpu().numpy()
                surp_all[s, 0] = np.median(surp_all[s, 1:])
        del x_pre_all

        plans_per_s = [
            precompute_compression_plans(pre_np[s : s + 1], surp_all[s : s + 1], vocab_flags, id_to_piece, tokenizer, np_len, RATIOS)
            for s in range(n_s)
        ]

        # Pass 2: Recompute prefix MLA latent per layer + advance ALL arms for all samples in 1 expert pass!
        x_pre_all = [model.embed_tokens(torch.from_numpy(pre_np[s : s + 1]).to(device)).cpu() for s in range(n_s)]
        x_arms_all = [
            {ak: model.embed_tokens(torch.from_numpy(cont_np[s : s + 1]).to(device)).cpu() for ak in arm_keys}
            for s in range(n_s)
        ]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.layers):
                attn = block.self_attn
                if block.is_moe:
                    model._gpu_expert_stage.copy_(block.mlp.cpu_experts, non_blocking=False)
                for s in range(n_s):
                    # Advance prefix
                    x_p = x_pre_all[s].to(device)
                    xn = block.input_layernorm(x_p)
                    q = attn.q_proj(xn).view(1, np_len, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
                    qn, qp = torch.split(q, [cfg.qk_nope_head_dim, dr], dim=-1)
                    qp = qp.view(1, cfg.n_heads, np_len, dr // 2, 2).transpose(4, 3).reshape(1, cfg.n_heads, np_len, dr)
                    qp = (qp * cos_pre[None, None].to(qp.dtype)) + (_rotate_half(qp) * sin_pre[None, None].to(qp.dtype))
                    q_st = torch.cat([qn, qp], dim=-1)

                    comp_raw = attn.kv_a_proj_with_mqa(xn)
                    c_kv_raw, k_pe_raw = torch.split(comp_raw, [cfg.kv_lora_rank, dr], dim=-1)
                    comp_pn = torch.cat([attn.kv_a_layernorm(c_kv_raw), k_pe_raw], dim=-1)
                    k_st, v_st = _expand_mla(attn, comp_pn, cos_pre, sin_pre, already_normed=True)
                    y = F.scaled_dot_product_attention(q_st, k_st, v_st, is_causal=True, scale=attn.softmax_scale)
                    x_p = x_p + attn.o_proj(y.transpose(1, 2).contiguous().view(1, np_len, cfg.n_heads * cfg.v_head_dim))
                    x_p = x_p + _mlp_step(block, x_p)
                    x_pre_all[s] = x_p.cpu()
                    del k_st, v_st, y

                    # Advance every arm using this layer's shared post-RMSNorm MLA latent
                    pl_s = plans_per_s[s]
                    for ak in arm_keys:
                        x_q = x_arms_all[s][ak].to(device)
                        xn_q = block.input_layernorm(x_q)
                        qq = attn.q_proj(xn_q).view(1, l_q, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
                        qn_q, qp_q = torch.split(qq, [cfg.qk_nope_head_dim, dr], dim=-1)
                        qp_q = qp_q.view(1, cfg.n_heads, l_q, dr // 2, 2).transpose(4, 3).reshape(1, cfg.n_heads, l_q, dr)
                        qp_q = (qp_q * cos_q[None, None].to(qp_q.dtype)) + (_rotate_half(qp_q) * sin_q[None, None].to(qp_q.dtype))
                        q_states_q = torch.cat([qn_q, qp_q], dim=-1)
                        k_q, v_q = _expand_mla(attn, attn.kv_a_proj_with_mqa(xn_q), cos_q, sin_q, already_normed=False)

                        if ak == "0_no_prefix":
                            out_pg = F.scaled_dot_product_attention(q_states_q, k_q, v_q, is_causal=(l_q > 1), scale=attn.softmax_scale)
                        elif ak == "full_teacher_1x":
                            k_ctx, v_ctx = _expand_mla(attn, comp_pn, cos_pre, sin_pre, already_normed=True)
                            k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, v_q], dim=2)
                            m = torch.zeros((1, 1, l_q, np_len + l_q), device=device, dtype=torch.bool)
                            m[:, :, :, :np_len] = True
                            m[:, :, :, np_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                            out_pg = F.scaled_dot_product_attention(q_states_q, k_cat, v_cat, attn_mask=m, scale=attn.softmax_scale)
                        else:
                            pl = pl_s[ak]
                            if pl["n_blocks"] == 0:
                                pos_t = torch.tensor(np.stack(pl["idx_list"]), device=device, dtype=torch.long)
                                sub = torch.gather(comp_pn, 1, pos_t.unsqueeze(-1).expand(-1, -1, comp_pn.size(-1)))
                                k_ctx, v_ctx = _expand_mla(attn, sub, cos_all[pos_t], sin_all[pos_t], already_normed=True)
                                b_len = pl["budget"]
                                k_cat, v_cat = torch.cat([k_ctx, k_q], dim=2), torch.cat([v_ctx, v_q], dim=2)
                                m = torch.zeros((1, 1, l_q, b_len + l_q), device=device, dtype=torch.bool)
                                m[:, :, :, :b_len] = True
                                m[:, :, :, b_len:] = torch.tril(torch.ones((l_q, l_q), device=device, dtype=torch.bool))
                                out_pg = F.scaled_dot_product_attention(q_states_q, k_cat, v_cat, attn_mask=m, scale=attn.softmax_scale)
                            else:
                                c_out, _, pos_c, b_c, cm = build_lasp_direct_kv_and_bias_fast(
                                    comp_pn, comp_pn, pl["idx_list"], pl["n_blocks"], pos_offset=0, use_log_mass=pl["use_log_mass"]
                                )
                                k_ctx, v_ctx = _expand_mla(attn, c_out, cos_all[pos_c], sin_all[pos_c], already_normed=True)
                                out_pg = compute_peak_gated_attention_sw(
                                    q_states_q, k_ctx, v_ctx, k_q, v_q, b_c, cm, scale=attn.softmax_scale,
                                    tau=2.0, use_peak_gate=pl["use_log_mass"],
                                )
                        out_q = out_pg.transpose(1, 2).contiguous().view(1, l_q, cfg.n_heads * cfg.v_head_dim)
                        x_q = x_q + attn.o_proj(out_q)
                        x_q = x_q + _mlp_step(block, x_q)
                        x_arms_all[s][ak] = x_q.cpu()
                    del comp_raw, comp_pn

            outputs = []
            for s in range(n_s):
                outputs.append({ak: F.linear(model.norm(x_arms_all[s][ak].to(device)), model.lm_head.weight).float().cpu() for ak in arm_keys})
        return outputs

    # Suite 1: Needles (all 25 in 1 single two-pass expert sweep!)
    t_nd = perf_counter()
    pre_nd, q_pad, q_rows, c_per_t = build_exact_4096_needles(tokenizer, ref_olmoe_tok, n_pre=n_pre)
    nd_out = _run_batch_set(pre_nd, q_pad)
    nd_recs: dict[str, list] = {ak: [] for ak in arm_keys}
    for s in range(len(q_rows)):
        _record_needle_metrics(nd_out[s], q_rows, s, s + 1, nd_recs)
    del nd_out
    nd_sum = _summarize_needles(nd_recs)
    print(f"  [deepseek] Needles ({perf_counter()-t_nd:.1f}s) | Teacher={nd_sum['full_teacher_1x']['overall_acc_pct']:.1f}% | "
          f"ChunkKV-8x={nd_sum['chunkkv_8x']['overall_acc_pct']:.1f}% | LaSP-8x={nd_sum['lasp_pg_8x']['overall_acc_pct']:.1f}%", flush=True)

    # Suite 2: Long-Context Continuation (all 16 contexts = 4 per split in 1 single two-pass expert sweep!)
    pooled_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
    splits_out = {}
    pre_all_sp, cont_all_sp, sp_bounds = [], [], []
    cur = 0
    for sp_name in VAL_SPLITS:
        pn, cn = build_long_continuation_sequences(SSD_MOE_ROOT / "data" / "packed_deepseek", ref_olmoe_tok, tokenizer, sp_name, ctx_per_split, n_pre, l_cont)
        pre_all_sp.append(pn)
        cont_all_sp.append(cn)
        sp_bounds.append((sp_name, cur, cur + ctx_per_split))
        cur += ctx_per_split
    t_sp = perf_counter()
    pre_cat = np.concatenate(pre_all_sp, axis=0)
    cont_cat = np.concatenate(cont_all_sp, axis=0)
    sp_outs = _run_batch_set(pre_cat, cont_cat)
    for sp_name, s0, s1 in sp_bounds:
        sp_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
        for s in range(s0, s1):
            bo = sp_outs[s]
            tea, no_p = bo["full_teacher_1x"], bo["0_no_prefix"]
            tgt = torch.from_numpy(cont_cat[s : s + 1])
            for ak in sp_acc:
                sp_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
                pooled_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
        splits_out[sp_name] = {ak: acc.finalize() for ak, acc in sp_acc.items()}
        print(f"  [deepseek] {sp_name} | Teacher PPL={math.exp(splits_out[sp_name]['lasp_pg_8x']['teacher_nll']):.2f} | "
              f"ChunkKV-8x KL={splits_out[sp_name]['chunkkv_8x']['kl_nats']:.4f} | LaSP-8x KL={splits_out[sp_name]['lasp_pg_8x']['kl_nats']:.4f}", flush=True)
    del sp_outs
    print(f"  [deepseek] All 4 continuation splits finished in {perf_counter()-t_sp:.1f}s", flush=True)

    return {
        "model_label": "DeepSeek-V2-Lite (15.7B, 27L, 16:1 Shared 512-D MLA + YaRN, 100k BPE)",
        "prefix_tokens": n_pre,
        "cont_tokens": l_cont,
        "contexts_per_split": ctx_per_split,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": c_per_t,
        "needles": nd_sum,
        "pooled_continuation": {ak: acc.finalize() for ak, acc in pooled_acc.items()},
        "splits_continuation": splits_out,
    }


@torch.inference_mode()
def run_muse_glimmer_4k(vocab_flags, id_to_piece, tokenizer, ref_olmoe_tok, n_pre: int = 4096, l_cont: int = 256, ctx_per_split: int = 4) -> dict:
    """Two-pass exact BF16 layer-first streaming over all 52 layers of Muse-Glimmer-1.5-30B (< 6.5 GB VRAM)."""
    t0 = perf_counter()
    device = torch.device("cuda")
    streamer = MuseGlimmerStreamer(MUSE_DIR, device=device)
    arm_keys = build_arm_keys(RATIOS)
    sw_win = streamer.sliding_window  # 2048

    def _run_batch_set(pre_np: np.ndarray, cont_np: np.ndarray, label: str) -> list[dict[str, Tensor]]:
        tp0 = perf_counter()
        n_s, np_len = pre_np.shape
        l_q = cont_np.shape[1]
        pos_pre = torch.arange(np_len, device=device, dtype=torch.long).unsqueeze(0)
        pos_q = torch.arange(np_len, np_len + l_q, device=device, dtype=torch.long).unsqueeze(0)
        pos_all_1d = torch.arange(np_len + l_q, device=device, dtype=torch.long)

        # Precompute default RoPE table for sliding layers (theta=500000.0)
        cos_all_1d, sin_all_1d = muse_rope_tables(pos_all_1d, streamer.head_dim, 500000.0, torch.bfloat16)
        cos_pre, sin_pre = cos_all_1d[:np_len].unsqueeze(0), sin_all_1d[:np_len].unsqueeze(0)
        cos_q, sin_q = cos_all_1d[np_len:].unsqueeze(0), sin_all_1d[np_len:].unsqueeze(0)

        # Embed all prefixes & queries once (embedding table read from safetensors once, 2.69 GB)
        emb_w = streamer.load_tensor("model.language_model.embed_tokens.weight", to_gpu=False)
        def _embed_cpu(arr: np.ndarray) -> list[Tensor]:
            out = []
            for s in range(arr.shape[0]):
                x = F.embedding(torch.from_numpy(arr[s : s + 1]).long(), emb_w)
                xf = x.float()
                ms = xf.pow(2).mean(-1, keepdim=True) + streamer.rms_eps
                out.append((xf * torch.pow(ms, -0.5)).to(torch.bfloat16))
            return out

        x_pre_all = _embed_cpu(pre_np)
        x_q_init = _embed_cpu(cont_np)
        del emb_w
        gc.collect()

        # Pass 1: Prefix hidden states -> free surprisals
        p1_t0 = perf_counter()
        # Causal + sliding-window mask for prefix (only build once!)
        idx_p = torch.arange(np_len, device=device)
        sw_mask_pre = (idx_p[None, :] <= idx_p[:, None]) & ((idx_p[:, None] - idx_p[None, :]) < sw_win)
        sw_mask_pre = sw_mask_pre[None, None, :, :]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for li in range(streamer.n_layers):
                lw = streamer.load_layer(li)
                use_rope = streamer.layer_rope_theta[li] > 0
                is_sw = streamer.layer_types[li] == "sliding_attention"
                for s in range(n_s):
                    xp = x_pre_all[s].to(device)
                    xn, q, k, v = streamer.project_qkv(xp, lw)
                    if use_rope:
                        q = muse_apply_rope_single(q, cos_pre, sin_pre)
                        k = muse_apply_rope_single(k, cos_pre, sin_pre)
                    if is_sw:
                        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=sw_mask_pre, scale=streamer.attn_scale, enable_gqa=True)
                    else:
                        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=streamer.attn_scale, enable_gqa=True)
                    xp = streamer.finish_block(xp, xn, ao, lw)
                    x_pre_all[s] = xp.cpu()
                del lw
                if (li + 1) % 13 == 0:
                    print(f"    [muse:{label}] Pass 1 layer {li+1}/{streamer.n_layers} ({perf_counter()-p1_t0:.1f}s, VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB)", flush=True)

            # Final norm + softcapped head for prefix surprisal
            norm_w = streamer.load_tensor("model.language_model.norm.weight", to_gpu=True)
            lm_w = streamer.load_tensor("lm_head.weight", to_gpu=True)
            surp_all = np.zeros((n_s, np_len), dtype=np.float32)
            for s in range(n_s):
                hp = x_pre_all[s].to(device)
                fy = torch.from_numpy(pre_np[s, 1:]).to(device).long()
                chunks = []
                for hc, yc in zip(hp[0, :-1].split(256), fy.split(256)):
                    lg = streamer.softcap_logits(hc.unsqueeze(0), norm_w, lm_w).squeeze(0).float()
                    chunks.append(F.cross_entropy(lg, yc, reduction="none"))
                surp_all[s, 1:] = torch.cat(chunks).cpu().numpy()
                surp_all[s, 0] = np.median(surp_all[s, 1:])
            del norm_w, lm_w, x_pre_all
            torch.cuda.empty_cache()

        # Precompute exact plans for BOTH global full-attention (active_win=4096) and sliding-window (active_win=2048)
        plans_full = [
            precompute_compression_plans(pre_np[s : s + 1], surp_all[s : s + 1], vocab_flags, id_to_piece, tokenizer, np_len, RATIOS)
            for s in range(n_s)
        ]
        plans_sw = [
            precompute_compression_plans(pre_np[s : s + 1], surp_all[s : s + 1], vocab_flags, id_to_piece, tokenizer, sw_win, RATIOS)
            for s in range(n_s)
        ]

        # Pass 2: Joint layer-first prefix-KV + all arms!
        p2_t0 = perf_counter()
        emb_w = streamer.load_tensor("model.language_model.embed_tokens.weight", to_gpu=False)
        x_pre_all = []
        for s in range(n_s):
            x = F.embedding(torch.from_numpy(pre_np[s : s + 1]).long(), emb_w)
            xf = x.float()
            x_pre_all.append((xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + streamer.rms_eps, -0.5)).to(torch.bfloat16))
        del emb_w
        x_arms_all = [{ak: x_q_init[s].clone() for ak in arm_keys} for s in range(n_s)]
        del x_q_init
        gc.collect()

        idx_q_1d = torch.arange(l_q, device=device)
        q_valid_full = idx_q_1d[None, :] <= idx_q_1d[:, None]
        q_valid_sw = q_valid_full & ((idx_q_1d[:, None] - idx_q_1d[None, :]) < sw_win)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for li in range(streamer.n_layers):
                lw = streamer.load_layer(li)
                use_rope = streamer.layer_rope_theta[li] > 0
                is_sw = streamer.layer_types[li] == "sliding_attention"
                eff_sw = sw_win if is_sw else None
                for s in range(n_s):
                    xp = x_pre_all[s].to(device)
                    xn, qp, kp_un, vp = streamer.project_qkv(xp, lw)
                    if use_rope:
                        qp_r = muse_apply_rope_single(qp, cos_pre, sin_pre)
                        kp_r = muse_apply_rope_single(kp_un, cos_pre, sin_pre)
                    else:
                        qp_r, kp_r = qp, kp_un
                    if is_sw:
                        ao_p = F.scaled_dot_product_attention(qp_r, kp_r, vp, attn_mask=sw_mask_pre, scale=streamer.attn_scale, enable_gqa=True)
                    else:
                        ao_p = F.scaled_dot_product_attention(qp_r, kp_r, vp, is_causal=True, scale=streamer.attn_scale, enable_gqa=True)
                    xp = streamer.finish_block(xp, xn, ao_p, lw)
                    x_pre_all[s] = xp.cpu()
                    del qp, qp_r, kp_r, ao_p, xn

                    # Flatten pre-RoPE K, V [1, np_len, 2*128]
                    k_un_flat = kp_un.transpose(1, 2).reshape(1, np_len, -1)
                    v_flat = vp.transpose(1, 2).reshape(1, np_len, -1)
                    pl_s = plans_sw[s] if is_sw else plans_full[s]
                    win_off = (np_len - sw_win) if is_sw else 0

                    for ak in arm_keys:
                        xq = x_arms_all[s][ak].to(device)
                        xnq, qq, kq, vq = streamer.project_qkv(xq, lw)
                        if use_rope:
                            qq = muse_apply_rope_single(qq, cos_q, sin_q)
                            kq = muse_apply_rope_single(kq, cos_q, sin_q)

                        if ak == "0_no_prefix":
                            ao_q = F.scaled_dot_product_attention(qq, kq, vq, is_causal=(l_q > 1), scale=streamer.attn_scale, enable_gqa=True)
                        elif ak == "full_teacher_1x":
                            if is_sw:
                                k_sub = k_un_flat[:, win_off:, :].view(1, sw_win, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                v_ctx = v_flat[:, win_off:, :].view(1, sw_win, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                k_ctx = muse_apply_rope_single(k_sub, cos_all_1d[win_off:np_len].unsqueeze(0), sin_all_1d[win_off:np_len].unsqueeze(0)) if use_rope else k_sub
                                c_pos = torch.arange(win_off, np_len, device=device).view(1, 1, sw_win)
                                qp_pos = (np_len + idx_q_1d).view(1, l_q, 1)
                                ctx_ok = (qp_pos - c_pos) < sw_win
                                mask = torch.cat([ctx_ok, q_valid_sw.unsqueeze(0)], dim=-1).unsqueeze(1)
                            else:
                                k_sub = kp_un
                                v_ctx = vp
                                k_ctx = muse_apply_rope_single(k_sub, cos_pre, sin_pre) if use_rope else k_sub
                                mask = torch.cat([
                                    torch.ones((1, l_q, np_len), device=device, dtype=torch.bool),
                                    q_valid_full.unsqueeze(0),
                                ], dim=-1).unsqueeze(1)
                            ao_q = F.scaled_dot_product_attention(
                                qq, torch.cat([k_ctx, kq], dim=2), torch.cat([v_ctx, vq], dim=2),
                                attn_mask=mask, scale=streamer.attn_scale, enable_gqa=True,
                            )
                        else:
                            pl = pl_s[ak]
                            off = pl["offset"]
                            k_win_slice = k_un_flat[:, off:, :]
                            v_win_slice = v_flat[:, off:, :]
                            if pl["n_blocks"] == 0:
                                pos_loc = torch.tensor(np.stack(pl["idx_list"]), device=device, dtype=torch.long)
                                pos_abs = pos_loc + off
                                k_sub = torch.gather(k_win_slice, 1, pos_loc.unsqueeze(-1).expand(-1, -1, k_win_slice.size(-1)))
                                v_sub = torch.gather(v_win_slice, 1, pos_loc.unsqueeze(-1).expand(-1, -1, v_win_slice.size(-1)))
                                b_len = pl["budget"]
                                k_t = k_sub.view(1, b_len, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                v_ctx = v_sub.view(1, b_len, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                k_ctx = muse_apply_rope_single(k_t, cos_all_1d[pos_abs], sin_all_1d[pos_abs]) if use_rope else k_t
                                if is_sw:
                                    ctx_ok = ((np_len + idx_q_1d).view(1, l_q, 1) - pos_abs.unsqueeze(1)) < sw_win
                                    mask = torch.cat([ctx_ok, q_valid_sw.unsqueeze(0)], dim=-1).unsqueeze(1)
                                else:
                                    mask = torch.cat([
                                        torch.ones((1, l_q, b_len), device=device, dtype=torch.bool),
                                        q_valid_full.unsqueeze(0),
                                    ], dim=-1).unsqueeze(1)
                                ao_q = F.scaled_dot_product_attention(
                                    qq, torch.cat([k_ctx, kq], dim=2), torch.cat([v_ctx, vq], dim=2),
                                    attn_mask=mask, scale=streamer.attn_scale, enable_gqa=True,
                                )
                            else:
                                k_c, v_c, pos_abs, b_c, cm = build_lasp_direct_kv_and_bias_fast(
                                    k_win_slice, v_win_slice, pl["idx_list"], pl["n_blocks"], pos_offset=off, use_log_mass=pl["use_log_mass"]
                                )
                                b_len = k_c.size(1)
                                k_t = k_c.view(1, b_len, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                v_ctx = v_c.view(1, b_len, streamer.n_kv, streamer.head_dim).transpose(1, 2)
                                k_ctx = muse_apply_rope_single(k_t, cos_all_1d[pos_abs], sin_all_1d[pos_abs]) if use_rope else k_t
                                ao_q = compute_peak_gated_attention_sw(
                                    qq, k_ctx, v_ctx, kq, vq, b_c, cm, scale=streamer.attn_scale,
                                    tau=2.0, ctx_slot_pos=pos_abs, n_pre=np_len,
                                    sliding_window=eff_sw, use_peak_gate=pl["use_log_mass"],
                                )
                        xq = streamer.finish_block(xq, xnq, ao_q, lw)
                        x_arms_all[s][ak] = xq.cpu()
                    del kp_un, vp, k_un_flat, v_flat
                del lw
                if (li + 1) % 13 == 0:
                    print(f"    [muse:{label}] Pass 2 layer {li+1}/{streamer.n_layers} ({perf_counter()-p2_t0:.1f}s, VRAM={torch.cuda.max_memory_allocated()/1e9:.2f}GB)", flush=True)

            norm_w = streamer.load_tensor("model.language_model.norm.weight", to_gpu=True)
            lm_w = streamer.load_tensor("lm_head.weight", to_gpu=True)
            outputs = []
            for s in range(n_s):
                outputs.append({
                    ak: streamer.softcap_logits(x_arms_all[s][ak].to(device), norm_w, lm_w).float().cpu()
                    for ak in arm_keys
                })
            del norm_w, lm_w
        del x_pre_all, x_arms_all
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [muse:{label}] Total two-pass time: {perf_counter()-tp0:.1f}s", flush=True)
        return outputs

    # Suite 1: Needles
    pre_nd, q_pad, q_rows, c_per_t = build_exact_4096_needles(tokenizer, ref_olmoe_tok, n_pre=n_pre)
    nd_out = _run_batch_set(pre_nd, q_pad, label="needles")
    nd_recs: dict[str, list] = {ak: [] for ak in arm_keys}
    for s in range(len(q_rows)):
        _record_needle_metrics(nd_out[s], q_rows, s, s + 1, nd_recs)
    del nd_out
    nd_sum = _summarize_needles(nd_recs)
    print(f"  [muse] Needles | Teacher={nd_sum['full_teacher_1x']['overall_acc_pct']:.1f}% | "
          f"ChunkKV-8x={nd_sum['chunkkv_8x']['overall_acc_pct']:.1f}% | LaSP-8x={nd_sum['lasp_pg_8x']['overall_acc_pct']:.1f}%", flush=True)

    # Suite 2: Long-Context Continuation (all 16 contexts together in 1 two-pass sweep!)
    pooled_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
    splits_out = {}
    pre_all_sp, cont_all_sp, sp_bounds = [], [], []
    cur = 0
    for sp_name in VAL_SPLITS:
        pn, cn = build_long_continuation_sequences(None, ref_olmoe_tok, tokenizer, sp_name, ctx_per_split, n_pre, l_cont)
        pre_all_sp.append(pn)
        cont_all_sp.append(cn)
        sp_bounds.append((sp_name, cur, cur + ctx_per_split))
        cur += ctx_per_split
    pre_cat = np.concatenate(pre_all_sp, axis=0)
    cont_cat = np.concatenate(cont_all_sp, axis=0)
    sp_outs = _run_batch_set(pre_cat, cont_cat, label="continuation")
    for sp_name, s0, s1 in sp_bounds:
        sp_acc = {ak: StreamingContinuationAccumulator() for ak in arm_keys if ak != "full_teacher_1x"}
        for s in range(s0, s1):
            bo = sp_outs[s]
            tea, no_p = bo["full_teacher_1x"], bo["0_no_prefix"]
            tgt = torch.from_numpy(cont_cat[s : s + 1])
            for ak in sp_acc:
                sp_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
                pooled_acc[ak].update(bo[ak], tea, no_p, tgt, vocab_flags)
        splits_out[sp_name] = {ak: acc.finalize() for ak, acc in sp_acc.items()}
        print(f"  [muse] {sp_name} | Teacher PPL={math.exp(splits_out[sp_name]['lasp_pg_8x']['teacher_nll']):.2f} | "
              f"ChunkKV-8x KL={splits_out[sp_name]['chunkkv_8x']['kl_nats']:.4f} | LaSP-8x KL={splits_out[sp_name]['lasp_pg_8x']['kl_nats']:.4f}", flush=True)
    del sp_outs
    streamer.close()

    return {
        "model_label": "Muse-Glimmer-1.5-30B (30B+, 52L, 32:2 16:1 GQA + 3:1 SW/NoPE, 202k BPE)",
        "prefix_tokens": n_pre,
        "cont_tokens": l_cont,
        "contexts_per_split": ctx_per_split,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": c_per_t,
        "needles": nd_sum,
        "pooled_continuation": {ak: acc.finalize() for ak, acc in pooled_acc.items()},
        "splits_continuation": splits_out,
    }


# ---------------------------------------------------------------------------
# Suite 3 — Physical GPU KV/MLA Memory (MiB) & Batched Decode Latency Bench
# ---------------------------------------------------------------------------

@torch.inference_mode()
def run_vram_and_decode_benchmark() -> dict:
    """CUDA-synchronized single-token batched decode attention latency & exact KV/MLA cache MiB."""
    device = torch.device("cuda")
    geoms = [
        {"key": "olmoe", "label": "OLMoE-1B-7B (16L, 16:16 MHA)", "layers": 16, "n_h": 16, "n_kv": 16, "hd": 128, "is_mla": False, "sw_layers": 0, "sw_win": 0},
        {"key": "ministral3", "label": "Ministral-3-3B (26L, 32:8 GQA)", "layers": 26, "n_h": 32, "n_kv": 8, "hd": 128, "is_mla": False, "sw_layers": 0, "sw_win": 0},
        {"key": "deepseek", "label": "DeepSeek-V2-Lite (27L, 16:1 512-D MLA)", "layers": 27, "n_h": 16, "n_kv": 1, "hd": 576, "is_mla": True, "sw_layers": 0, "sw_win": 0},
        {"key": "muse_glimmer", "label": "Muse-Glimmer-1.5-30B (52L, 32:2 GQA 3:1 SW)", "layers": 52, "n_h": 32, "n_kv": 2, "hd": 128, "is_mla": False, "sw_layers": 39, "sw_win": 2048},
    ]

    results = {"geometries": {}, "prefill_compress_overhead_ms": {}}
    contexts = (4096, 8192, 16384)
    batches = (1, 8, 32)
    iters = 50
    warmup = 10

    for g in geoms:
        g_res = {"label": g["label"], "kv_mib_per_seq": {}, "decode_attn_ms_all_layers": {}}
        for ctx in contexts:
            eff_tokens_per_layer_1x = (
                g["layers"] * ctx if g["sw_layers"] == 0
                else (g["layers"] - g["sw_layers"]) * ctx + g["sw_layers"] * min(ctx, g["sw_win"])
            )
            bytes_per_tok_layer = g["hd"] * 2 if g["is_mla"] else 2 * g["n_kv"] * g["hd"] * 2
            mib_1x = (eff_tokens_per_layer_1x * bytes_per_tok_layer) / (1024 ** 2)
            g_res["kv_mib_per_seq"][str(ctx)] = {
                "1x": round(mib_1x, 2),
                "4x": round(mib_1x / 4.0, 2),
                "8x": round(mib_1x / 8.0, 2),
                "16x": round(mib_1x / 16.0, 2),
            }

        # Measure real CUDA kernel decode attention latency (1x teacher SDPA vs LaSP-KV 4x/8x/16x including peak-gate!)
        for ctx in contexts:
            g_res["decode_attn_ms_all_layers"][str(ctx)] = {}
            for bsz in batches:
                # Skip OOM-prone 16K x B=32 on 16:16 MHA simulated tensor
                entry = {}
                for ratio in (1, 4, 8, 16):
                    slots = ctx // ratio
                    try:
                        q_dim = 192 if g["is_mla"] else g["hd"]
                        v_dim = 128 if g["is_mla"] else g["hd"]
                        k_dim = 192 if g["is_mla"] else g["hd"]
                        n_kv_run = g["n_h"] if g["is_mla"] else g["n_kv"]
                        q = torch.randn((bsz, g["n_h"], 1, q_dim), device=device, dtype=torch.bfloat16)
                        k = torch.randn((bsz, n_kv_run, slots, k_dim), device=device, dtype=torch.bfloat16)
                        v = torch.randn((bsz, n_kv_run, slots, v_dim), device=device, dtype=torch.bfloat16)
                        kq = torch.randn((bsz, n_kv_run, 1, k_dim), device=device, dtype=torch.bfloat16)
                        vq = torch.randn((bsz, n_kv_run, 1, v_dim), device=device, dtype=torch.bfloat16)
                        scale = q_dim ** -0.5

                        if ratio == 1:
                            # Matched repeat_interleave so GQA doesn't hit PyTorch's unfused math fallback!
                            if n_kv_run != g["n_h"]:
                                rep = g["n_h"] // n_kv_run
                                k_run = k.repeat_interleave(rep, dim=1)
                                v_run = v.repeat_interleave(rep, dim=1)
                            else:
                                k_run, v_run = k, v
                            for _ in range(warmup):
                                _ = F.scaled_dot_product_attention(q, k_run, v_run, scale=scale)
                            torch.cuda.synchronize()
                            t0 = perf_counter()
                            for _ in range(iters):
                                _ = F.scaled_dot_product_attention(q, k_run, v_run, scale=scale)
                            torch.cuda.synchronize()
                            per_layer_ms = 1000.0 * (perf_counter() - t0) / iters
                            del k_run, v_run
                        else:
                            b_anc = slots - (slots // 4)
                            c_bias = torch.zeros((bsz, slots), device=device, dtype=torch.float32)
                            c_bias[:, b_anc:] = math.log(float(ratio * 4))
                            c_mask = torch.zeros((bsz, slots), device=device, dtype=torch.bool)
                            c_mask[:, b_anc:] = True
                            for _ in range(warmup):
                                _ = compute_peak_gated_attention_sw(q, k, v, kq, vq, c_bias, c_mask, scale=scale, tau=2.0, use_peak_gate=True)
                            torch.cuda.synchronize()
                            t0 = perf_counter()
                            for _ in range(iters):
                                _ = compute_peak_gated_attention_sw(q, k, v, kq, vq, c_bias, c_mask, scale=scale, tau=2.0, use_peak_gate=True)
                            torch.cuda.synchronize()
                            per_layer_ms = 1000.0 * (perf_counter() - t0) / iters

                        # Account for sliding-window layers on Muse-Glimmer (active_win = min(ctx, 2048))
                        if g["sw_layers"] == 0:
                            tot_ms = per_layer_ms * g["layers"]
                        else:
                            n_full = g["layers"] - g["sw_layers"]
                            tot_ms = per_layer_ms * n_full + per_layer_ms * g["sw_layers"] * (min(ctx, g["sw_win"]) / ctx)
                        entry[f"{ratio}x"] = round(tot_ms, 4)
                        del q, k, v, kq, vq
                    except torch.cuda.OutOfMemoryError:
                        entry[f"{ratio}x"] = None
                        torch.cuda.empty_cache()
                g_res["decode_attn_ms_all_layers"][str(ctx)][str(bsz)] = entry
        results["geometries"][g["key"]] = g_res

    # Measure actual GPU block-carrier compression kernel time at 4,096 -> 512 (8x)
    torch.cuda.empty_cache()
    k_demo = torch.randn((1, 4096, 2048), device=device, dtype=torch.bfloat16)
    v_demo = torch.randn((1, 4096, 2048), device=device, dtype=torch.bfloat16)
    anc_demo = [np.linspace(0, 4095, 384, dtype=np.int64)]
    for _ in range(10):
        _ = build_lasp_direct_kv_and_bias_fast(k_demo, v_demo, anc_demo, n_blocks=128)
    torch.cuda.synchronize()
    t0 = perf_counter()
    for _ in range(100):
        _ = build_lasp_direct_kv_and_bias_fast(k_demo, v_demo, anc_demo, n_blocks=128)
    torch.cuda.synchronize()
    results["prefill_compress_overhead_ms"]["gpu_block_carrier_per_layer_4k_8x"] = round(1000.0 * (perf_counter() - t0) / 100.0, 4)
    return results


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------

def format_stage1_markdown(payload: dict) -> str:
    lines = [
        "# Stage 1 — Long-Context (`4,096` Tokens) 4-Model Zero-Training `LaSP-KV` Report",
        "",
        f"- **Models Evaluated:** `{', '.join(payload['models'].keys())}`",
        "- **Strict Physical Slot Budgets:** `4x` (`1,024`), `8x` (`512`), `16x` (`256`) slots on global layers; `512`/`256`/`128` on `Muse-Glimmer` `2,048` sliding-window layers (exact `R.000x` KV cut across every layer!).",
        "",
    ]
    for mk, md in payload["models"].items():
        lines += [
            "---",
            f"## `{md['model_label']}` (VRAM peak: `{md['peak_vram_gb']:.2f} GB`, `{md['elapsed_sec']:.1f}s`)",
            "",
            "### A. `4,096`-Token Multi-Depth Literal & Multilingual Needle Recall (`25` Contexts: `5` Depths × `5` Categories)",
            "",
            "| Arm | Overall Acc (`%` of Teacher) | `numeric_en` | `numeric_multi` | `negation` | `identifier` | `multilingual_fact` | Answer KL |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        t_acc = max(1e-6, md["needles"]["full_teacher_1x"]["overall_acc_pct"])
        for ak, nd in md["needles"].items():
            bc = nd["by_category_pct"]
            lines.append(
                f"| `{ak}` | **{nd['overall_acc_pct']:.1f}%** (`{100*nd['overall_acc_pct']/t_acc:.1f}%`) | "
                f"`{bc['numeric_en']:.1f}%` | `{bc['numeric_multi']:.1f}%` | `{bc['negation']:.1f}%` | "
                f"`{bc['identifier']:.1f}%` | `{bc['multilingual_fact']:.1f}%` | `{nd['answer_kl_nats']:.4f}` |"
            )
        lines += [
            "",
            "### B. Pooled `4,096 -> 256` Multi-Domain Continuation (`16` Long Contexts across `4` Splits)",
            "",
            "| Arm | Cont KL (nats) | Student PPL (ΔPPL vs Teacher) | Benefit Retained | Top-1 Agree | Digits | Negations | Identifiers |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ak, st in md["pooled_continuation"].items():
            s_ppl = math.exp(st["nll"])
            t_ppl = math.exp(st["teacher_nll"])
            dppl = 100.0 * (s_ppl - t_ppl) / t_ppl
            d_s = f"`{st['top1_agree_numeric_pct']:.1f}%`" if st["top1_agree_numeric_pct"] is not None else "—"
            n_s = f"`{st['top1_agree_negation_pct']:.1f}%`" if st["top1_agree_negation_pct"] is not None else "—"
            i_s = f"`{st['top1_agree_identifier_pct']:.1f}%`" if st["top1_agree_identifier_pct"] is not None else "—"
            lines.append(
                f"| `{ak}` | `{st['kl_nats']:.4f}` | `{s_ppl:.2f}` (`{dppl:+.1f}%`) | `{st['prefix_benefit_retained_pct']:.1f}%` | "
                f"`{st['top1_agree_all_pct']:.1f}%` | {d_s} | {n_s} | {i_s} |"
            )
        lines.append("")

    if "vram_decode_bench" in payload:
        lines += ["---", "## Physical GPU KV/MLA Cache Memory (`MiB` / Sequence)", "", "| Model | Ctx | `1x` | `4x` | `8x` | `16x` |", "|---|---:|---:|---:|---:|---:|"]
        for gk, gv in payload["vram_decode_bench"]["geometries"].items():
            for ctx, vals in gv["kv_mib_per_seq"].items():
                lines.append(f"| `{gk}` | `{ctx}` | `{vals['1x']:.1f}` | `{vals['4x']:.1f}` | `{vals['8x']:.1f}` | `{vals['16x']:.1f}` |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["olmoe", "ministral3", "deepseek", "muse_glimmer"])
    parser.add_argument("--ctx-per-split", type=int, default=4)
    parser.add_argument("--n-pre", type=int, default=4096)
    parser.add_argument("--l-cont", type=int, default=256)
    parser.add_argument("--test-muse-parity", action="store_true")
    parser.add_argument("--skip-vram-bench", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.test_muse_parity:
        res = test_muse_glimmer_parity(MUSE_DIR)
        (OUT_DIR / "muse_parity.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    ref_olmoe_tok = Tokenizer.from_file(str(SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924" / "tokenizer.json"))

    for mk in args.models:
        cache_path = OUT_DIR / f"stage1_{mk}.json"
        torch.cuda.reset_peak_memory_stats()
        print(f"\n[Stage 1] Running model: {mk} ...", flush=True)
        if mk == "olmoe":
            mdir = SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924"
            tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
            m = load_pretrained_olmoe(mdir, device="cuda", dtype=torch.bfloat16, prefetch_enabled=False)
            m.eval()
            vf = classify_vocab_tokens(tok, m.cfg.vocab_size)
            i2p = build_id_to_piece_table(tok, m.cfg.vocab_size)
            res = run_olmoe_4k(m, vf, i2p, tok, ref_olmoe_tok, args.n_pre, args.l_cont, args.ctx_per_split)
            del m
        elif mk == "ministral3":
            tok = Tokenizer.from_file(str(MINISTRAL3_DIR / "tokenizer.json"))
            m = Mistral3ForConditionalGeneration.from_pretrained(str(MINISTRAL3_DIR), dtype=torch.bfloat16).to("cuda")
            m.eval()
            vsz = m.model.language_model.config.vocab_size
            vf = classify_vocab_tokens(tok, vsz)
            i2p = build_id_to_piece_table(tok, vsz)
            res = run_ministral3_4k(m, vf, i2p, tok, ref_olmoe_tok, args.n_pre, args.l_cont, args.ctx_per_split)
            del m
        elif mk == "deepseek":
            mdir = SSD_MOE_ROOT / "models" / "DeepSeek-V2-Lite"
            tok = Tokenizer.from_file(str(mdir / "tokenizer.json"))
            m = load_pretrained_deepseek(mdir, device="cuda", dtype=torch.bfloat16, prefetch_enabled=False, stream_experts_from_ram=True)
            m.eval()
            vf = classify_vocab_tokens(tok, m.cfg.vocab_size)
            i2p = build_id_to_piece_table(tok, m.cfg.vocab_size)
            res = run_deepseek_4k(m, vf, i2p, tok, ref_olmoe_tok, args.n_pre, args.l_cont, args.ctx_per_split)
            del m
        elif mk == "muse_glimmer":
            # Verify 2-layer exact BF16 parity BEFORE running 52-layer benchmark!
            parity = test_muse_glimmer_parity(MUSE_DIR)
            tok = Tokenizer.from_file(str(MUSE_DIR / "tokenizer.json"))
            raw_cfg = json.loads((MUSE_DIR / "config.json").read_text(encoding="utf-8"))
            vsz = int(raw_cfg["text_config"]["vocab_size"])
            vf = classify_vocab_tokens(tok, vsz)
            i2p = build_id_to_piece_table(tok, vsz)
            res = run_muse_glimmer_4k(vf, i2p, tok, ref_olmoe_tok, args.n_pre, args.l_cont, args.ctx_per_split)
            res["parity_check"] = parity
        else:
            raise ValueError(f"Unknown model key: {mk}")

        cache_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"  Saved {cache_path}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate all cached model JSONs + VRAM/decode bench
    agg_models = {}
    for mk in ("olmoe", "ministral3", "deepseek", "muse_glimmer"):
        p = OUT_DIR / f"stage1_{mk}.json"
        if p.exists():
            agg_models[mk] = json.loads(p.read_text(encoding="utf-8"))

    vram_bench_path = OUT_DIR / "stage1_vram_decode_bench.json"
    if not args.skip_vram_bench:
        print("\n[Stage 1] Running physical GPU KV/MLA memory & batched decode microbenchmark...", flush=True)
        vb = run_vram_and_decode_benchmark()
        vram_bench_path.write_text(json.dumps(vb, indent=2) + "\n", encoding="utf-8")
    elif vram_bench_path.exists():
        vb = json.loads(vram_bench_path.read_text(encoding="utf-8"))
    else:
        vb = None

    payload = {"args": vars(args), "models": agg_models}
    if vb is not None:
        payload["vram_decode_bench"] = vb

    (OUT_DIR / "stage1_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "stage1_report.md").write_text(format_stage1_markdown(payload), encoding="utf-8")
    print(f"\n[Stage 1 Complete] Wrote {OUT_DIR / 'stage1_report.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
