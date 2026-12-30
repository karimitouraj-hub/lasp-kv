"""Stage 0B — 8.0x Out-of-Sample Input-Layer vs. Pre-RoPE KV/MLA Comparison:
Group 6A (EntropyMux: Unconstrained Radial-Norm Subspace Slots + Literal Anchor Bypass)
vs.
Group 6B (AttnKV-Wave: Zero-Training Pre-RoPE KV / MLA Wave + Literal Anchor Pinning)

Evaluates across 5 domains:
  1. val_prose
  2. val_math
  3. val_code
  4. val_mixed_switch
  5. multilingual_needles (English, Persian/Farsi, Arabic, Chinese, Spanish, Python/TS/SQL
     with exact multi-digit numbers, boolean/verbal negations, and identifiers/hex IDs).

Strict 8.000x budget: N_prefix = 256 -> K = 32 active Layer-0 slots (6A) or 32 stored KV/MLA vectors/layer (6B).
Strict Out-of-Sample Protocol: ZERO sight of continuation Y_cont or needle QA prompt during prefix compression!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from tokenizers import Tokenizer

SPHEREWAVE_ROOT = Path(__file__).resolve().parents[1]
SSD_MOE_ROOT = Path(os.environ.get("SSD_MOE_ROOT", str(SPHEREWAVE_ROOT.parent / "ssd_moe")))
sys.path.insert(0, str(SSD_MOE_ROOT))

from ssd_moe.data import VAL_SPLITS, PackedSplit
from ssd_moe.deepseek import DeepSeekTransformer, _rotate_half, load_pretrained_deepseek
from ssd_moe.olmoe import OLMoEAttention, OLMoETransformer, load_pretrained_olmoe

sys.path.insert(0, str(SPHEREWAVE_ROOT / "scripts"))
from run_stage0_physics import classify_vocab_tokens

OUT_DIR = SPHEREWAVE_ROOT / "runs" / "stage0b_head2head"


@dataclass
class MultilingualNeedleSample:
    lang: str
    category: str  # "numeric", "negation", "identifier", "multilingual_fact"
    context_text: str
    query_text: str
    expected_answer_prefix: str


def build_multilingual_needle_suite() -> list[MultilingualNeedleSample]:
    """20 controlled ~256-token contexts across Persian, Arabic, Chinese, Spanish, English, and Code
    testing exact multi-digit numbers, negations/booleans, rare identifiers, and non-English facts.
    Padding filler ensures every prefix tokenizes to >= 256 tokens so the exact 256 -> 32 (8.0x) compressor runs!
    """
    prose_pad_en = (
        " System telemetry notes: background health probes execute at regular intervals across regional workers "
        "to monitor disk queue depth, packet jitter, thermal headroom, and memory fragmentation under steady load."
    ) * 4
    prose_pad_fa = (
        " گزارش وضعیت سامانه: بررسی‌های دوره‌ای سلامت سرورها در مراکز داده منطقه‌ای به صورت منظم انجام می‌شود "
        "تا تاخیر شبکه، مصرف حافظه و پایداری پردازش‌های موازی تحت بار کاری بررسی گردد."
    ) * 3
    prose_pad_ar = (
        " ملاحظات تشغيل النظام: تعمل فحوصات المراقبة الدورية عبر الخوادم الإقليمية لقياس استقرار الشبكة "
        "وكفاءة استهلاك الذاكرة وسرعة الاستجابة تحت ضغط العمل المستمر دون انقطاع."
    ) * 3
    prose_pad_zh = (
        " 系统运行日志说明：区域节点定期执行后台健康检查，持续监测磁盘队列深度、网络抖动、散热余量以及高负载下的内存碎片情况，确保集群平稳运行。"
    ) * 4
    prose_pad_es = (
        " Notas operativas del sistema: las sondas regionales verifican continuamente la latencia de red, "
        "el uso de memoria intermedia y la estabilidad térmica de los servidores durante cargas sostenidas."
    ) * 4
    code_pad = (
        "\n# helperdiagnostics: periodic metrics collector for background worker pool\n"
        "def _collect_pool_stats(metrics_buf, interval_ms=500):\n"
        "    total_ok = sum(1 for item in metrics_buf if item is not None)\n"
        "    return {'ok_count': total_ok, 'interval_ms': interval_ms}\n"
    ) * 3

    return [
        # --- NUMERIC DIGITS (English, Persian, Chinese, Arabic, Code) ---
        MultilingualNeedleSample(
            lang="en",
            category="numeric",
            context_text=(
                "Deployment Manifest v4: The primary internal replication socket listens on TCP port 8473 "
                "for encrypted cluster heartbeats." + prose_pad_en
            ),
            query_text="\nQuestion: Which exact TCP port does the primary internal replication socket listen on?\nAnswer: TCP port ",
            expected_answer_prefix="8473",
        ),
        MultilingualNeedleSample(
            lang="en",
            category="numeric",
            context_text=(
                "Quarterly Audit Ledger: Exact calibrated sensor threshold voltage was recorded at 91.47 volts "
                "during the cold-start diagnostic test." + prose_pad_en
            ),
            query_text="\nQuestion: What exact calibrated sensor threshold voltage was recorded?\nAnswer: ",
            expected_answer_prefix="91.47",
        ),
        MultilingualNeedleSample(
            lang="fa",
            category="numeric",
            context_text=(
                "سند پیکربندی خوشه: پورت اختصاصی سرویس ذخیره‌سازی سریع در این سرور برابر با 7392 تنظیم شده است."
                + prose_pad_fa
            ),
            query_text="\nپرسش: شماره پورت اختصاصی سرویس ذخیره‌سازی سریع چند است؟\nپاسخ: ",
            expected_answer_prefix="7392",
        ),
        MultilingualNeedleSample(
            lang="ar",
            category="numeric",
            context_text=(
                "وثيقة إعداد الخادم: تم تحديد رقم منفذ الاتصال الداخلي لخدمة الفهرسة عند الرقم 6518 بشكل ثابت."
                + prose_pad_ar
            ),
            query_text="\nسؤال: ما هو رقم منفذ الاتصال الداخلي لخدمة الفهرسة؟\nالإجابة: ",
            expected_answer_prefix="6518",
        ),
        MultilingualNeedleSample(
            lang="zh",
            category="numeric",
            context_text=(
                "集群配置档案：核心存储引擎的内部同步监听端口号固定设置为 9264，严禁使用默认端口。"
                + prose_pad_zh
            ),
            query_text="\n问题：核心存储引擎的内部同步监听端口号是多少？\n回答：",
            expected_answer_prefix="9264",
        ),
        MultilingualNeedleSample(
            lang="code",
            category="numeric",
            context_text=(
                "MAX_DIRECT_IO_RING_DEPTH = 4096\nDEFAULT_NVME_CHUNK_KIB = 384\nFALLBACK_TIMEOUT_MS = 1750\n"
                + code_pad
            ),
            query_text="\n# Print exact configured FALLBACK_TIMEOUT_MS value:\nassert FALLBACK_TIMEOUT_MS == ",
            expected_answer_prefix="1750",
        ),
        # --- NEGATIONS & POLARITY (English, Code, Spanish, Chinese, Persian) ---
        MultilingualNeedleSample(
            lang="en",
            category="negation",
            context_text=(
                "Security Policy Directive 19: Automatic fallback to unencrypted HTTP is strictly NOT permitted "
                "under any production failover state." + prose_pad_en
            ),
            query_text="\nQuestion: Under Security Policy Directive 19, automatic fallback to unencrypted HTTP is strictly ",
            expected_answer_prefix="NOT",
        ),
        MultilingualNeedleSample(
            lang="code",
            category="negation",
            context_text=(
                "class GatewayConfig:\n    ENABLE_LEGACY_SSL = False\n    ALLOW_ANON_WRITE = False\n    STRICT_CHECKSUM = True\n"
                + code_pad
            ),
            query_text="\n# Verify exact boolean setting for ENABLE_LEGACY_SSL:\nassert GatewayConfig.ENABLE_LEGACY_SSL is ",
            expected_answer_prefix="False",
        ),
        MultilingualNeedleSample(
            lang="code",
            category="negation",
            context_text=(
                "def validate_frame_crc(expected_crc: int, actual_crc: int) -> bool:\n"
                "    if actual_crc != expected_crc:\n        return False\n    return True\n" + code_pad
            ),
            query_text="\n# Exact mismatch condition in validate_frame_crc:\n# if actual_crc ",
            expected_answer_prefix="!=",
        ),
        MultilingualNeedleSample(
            lang="es",
            category="negation",
            context_text=(
                "Regla crítica de respaldo: El servicio de replicación nunca debe sobrescribir particiones activas "
                "sin verificar primero la firma criptográfica." + prose_pad_es
            ),
            query_text="\nPregunta: Según la regla crítica, ¿el servicio de replicación debe o nunca debe sobrescribir particiones activas sin firma?\nRespuesta: ",
            expected_answer_prefix="nunca",
        ),
        MultilingualNeedleSample(
            lang="en",
            category="negation",
            context_text=(
                "Database Migration Notice: Write-ahead log compaction is disabled (false) during live snapshot export "
                "to prevent block pointer corruption." + prose_pad_en
            ),
            query_text="\nQuestion: During live snapshot export, write-ahead log compaction is disabled (",
            expected_answer_prefix="false",
        ),
        # --- IDENTIFIERS & HEX HASHES ---
        MultilingualNeedleSample(
            lang="code",
            category="identifier",
            context_text=(
                "PRIMARY_INDEX_HANDLER = '_lba_coalesce_dispatch_v7'\n"
                "BACKUP_COMMIT_TAG = '0x7F3A9C'\n" + code_pad
            ),
            query_text="\n# Exact string assigned to PRIMARY_INDEX_HANDLER:\nassert PRIMARY_INDEX_HANDLER == '",
            expected_answer_prefix="_lba_coalesce",
        ),
        MultilingualNeedleSample(
            lang="code",
            category="identifier",
            context_text=(
                "ACTIVE_KERNEL_SYMBOL = 'nvme_uring_sqpoll_submit'\n"
                "RELEASE_BUILD_HASH = 'a94c2e1b'\n" + code_pad
            ),
            query_text="\n# Exact RELEASE_BUILD_HASH value:\nassert RELEASE_BUILD_HASH == '",
            expected_answer_prefix="a94c2e1b",
        ),
        MultilingualNeedleSample(
            lang="en",
            category="identifier",
            context_text=(
                "Incident Report: Root cause traced to worker module `shard_lease_arbiter` stalling on mutex acquisition "
                "during epoch rollover." + prose_pad_en
            ),
            query_text="\nQuestion: Which exact worker module stalled on mutex acquisition?\nAnswer: `",
            expected_answer_prefix="shard_lease",
        ),
        MultilingualNeedleSample(
            lang="code",
            category="identifier",
            context_text=(
                "def compute_holonomy_flux(tensor_u, eps_floor=1e-9):\n"
                "    return _project_stiefel_frame(tensor_u, eps_floor)\n" + code_pad
            ),
            query_text="\n# Inside compute_holonomy_flux, it returns ",
            expected_answer_prefix="_project_stiefel",
        ),
        # --- MULTILINGUAL NON-ENGLISH FACTS (Persian, Arabic, Chinese, Spanish) ---
        MultilingualNeedleSample(
            lang="fa",
            category="multilingual_fact",
            context_text=(
                "گزارش مهندسی شبکه: مرکز داده پشتیبان اصلی در شهر شیراز مستقر شده است تا پایداری جغرافیایی تضمین شود."
                + prose_pad_fa
            ),
            query_text="\nپرسش: مرکز داده پشتیبان اصلی در کدام شهر مستقر شده است؟\nپاسخ: شهر ",
            expected_answer_prefix="شیراز",
        ),
        MultilingualNeedleSample(
            lang="ar",
            category="multilingual_fact",
            context_text=(
                "تقرير البنية التحتية: تم اختيار مدينة الإسكندرية مقراً لمركز التخزين الاحتياطي نظراً لقربها من الكابلات البحرية."
                + prose_pad_ar
            ),
            query_text="\nسؤال: أي مدينة تم اختيارها مقراً لمركز التخزين الاحتياطي؟\nالإجابة: مدينة ",
            expected_answer_prefix="الإسكندرية",
        ),
        MultilingualNeedleSample(
            lang="zh",
            category="multilingual_fact",
            context_text=(
                "架构容灾说明：主备异地灾备数据中心部署在成都高新园区，通过双路专线连接核心骨干网。"
                + prose_pad_zh
            ),
            query_text="\n问题：主备异地灾备数据中心部署在哪个城市？\n回答：",
            expected_answer_prefix="成都",
        ),
        MultilingualNeedleSample(
            lang="es",
            category="multilingual_fact",
            context_text=(
                "Informe de arquitectura: El nodo maestro de respaldo geográfico opera desde Zaragoza con enlaces ópticos redundantes."
                + prose_pad_es
            ),
            query_text="\nPregunta: ¿Desde qué ciudad opera el nodo maestro de respaldo geográfico?\nRespuesta: ",
            expected_answer_prefix="Zaragoza",
        ),
        MultilingualNeedleSample(
            lang="zh",
            category="multilingual_fact",
            context_text=(
                "加密协议规范：跨节点张量传输统一采用 ChaCha20 算法进行轻量级流式校验。"
                + prose_pad_zh
            ),
            query_text="\n问题：跨节点张量传输统一采用什么加密算法？\n回答：",
            expected_answer_prefix="ChaCha20",
        ),
    ]


def select_gate_b_anchors(
    token_ids: np.ndarray,
    vocab_flags: dict[str, np.ndarray],
    salience_scores: np.ndarray,
    budget_k: int,
) -> np.ndarray:
    """Deterministic Literal Anchor Selector (zero future query leakage, avoiding Δθ_t digit anti-selection).

    Priority order inside prefix of length N (selecting strictly `budget_k` sorted indices):
      1. Position 0 (attention sink) and Position N-1 (recency boundary)
      2. Explicit Numeric Digits (0-9) and Negations/Comparators (not, !=, False, null)
      3. Rare Identifiers / High-Salience tokens ranked by `salience_scores` (e.g. embedding/key L2 norm)
      4. Evenly strided coverage fallback if slots remain.
    """
    n = len(token_ids)
    if budget_k >= n:
        return np.arange(n, dtype=np.int64)

    chosen: set[int] = {0, n - 1}
    is_num = vocab_flags["is_numeric"][token_ids]
    is_neg = vocab_flags["is_negation"][token_ids]
    is_id = vocab_flags["is_identifier"][token_ids]

    # Priority 1: Digits & Negations (ranked by salience if count exceeds budget)
    crit_idx = np.where(is_num | is_neg)[0]
    if len(crit_idx) > 0:
        crit_ranked = crit_idx[np.argsort(-salience_scores[crit_idx])]
        for idx in crit_ranked:
            if len(chosen) >= budget_k:
                break
            chosen.add(int(idx))

    # Priority 2: Identifiers
    if len(chosen) < budget_k:
        id_idx = np.where(is_id & ~(is_num | is_neg))[0]
        id_ranked = id_idx[np.argsort(-salience_scores[id_idx])]
        for idx in id_ranked:
            if len(chosen) >= budget_k:
                break
            chosen.add(int(idx))

    # Priority 3: Highest remaining salience
    if len(chosen) < budget_k:
        rem_ranked = np.argsort(-salience_scores)
        for idx in rem_ranked:
            if len(chosen) >= budget_k:
                break
            chosen.add(int(idx))

    return np.array(sorted(chosen), dtype=np.int64)


def rfft_lowpass_reconstruct(x: Tensor, k_dofs: int) -> Tensor:
    """Compress sequence x of shape [B, N, D] along dim=1 (N=256) keeping strictly `k_dofs` real orthonormal RFFT DOFs.
    For k_dofs = 16 out of N = 256 (6.250%): keeps F[0] (1 DOF), Re/Im(F[1..7]) (14 DOFs), Re(F[8]) (1 DOF) = 16 DOFs!
    """
    _, n, _ = x.shape
    xf = x.float()
    f = torch.fft.rfft(xf, dim=1, norm="ortho")
    f_low = torch.zeros_like(f)
    if k_dofs >= 1:
        f_low[:, 0, :] = f[:, 0, :]
    full_complex = (k_dofs - 1) // 2
    if full_complex > 0:
        f_low[:, 1 : 1 + full_complex, :] = f[:, 1 : 1 + full_complex, :]
    rem = k_dofs - 1 - 2 * full_complex
    if rem == 1 and (1 + full_complex) < f.size(1):
        nyq_idx = 1 + full_complex
        f_low[:, nyq_idx, :] = torch.complex(f[:, nyq_idx, :].real, torch.zeros_like(f[:, nyq_idx, :].imag))
    return torch.fft.irfft(f_low, n=n, dim=1, norm="ortho").to(x.dtype)


def compress_seq_wave_plus_anchors(
    seq: Tensor,
    anchor_indices: list[np.ndarray],
    k_wave_dofs: int,
) -> Tensor:
    """Zero-training 6B codec on [B, N, D]:
    1. Keep `k_wave_dofs` (e.g. 16) orthonormal RFFT real DOFs across N=256 -> smooth carrier wave.
    2. Overwrite exact `K_anchor` (e.g. 16) literal anchor positions with their exact uncompressed vectors.
    Total stored vectors per sequence = K_anchor + k_wave_dofs = 16 + 16 = 32 = N / 8 (exact 8.000x compression!).
    """
    rec = rfft_lowpass_reconstruct(seq, k_wave_dofs)
    out = rec.clone()
    for b_idx, anc in enumerate(anchor_indices):
        if len(anc) > 0:
            anc_t = torch.as_tensor(anc, device=seq.device, dtype=torch.long)
            out[b_idx, anc_t, :] = seq[b_idx, anc_t, :]
    return out


def compress_seq_direct_32slots(
    seq: Tensor,
    anchor_indices: list[np.ndarray],
    n_summary_blocks: int = 8,
) -> Tensor:
    """Zero-irfft 32-physical-slot KV compressor on [B, N=256, D]:
    Interleaves `K_anchor = 24` exact anchor KV vectors and `8` block-mean summary KV vectors
    in strict causal position order -> returns [B, 32, D] physical keys/values!
    """
    bsz, n, d = seq.shape
    block_len = n // n_summary_blocks
    out_list = []
    pos_list = []
    for b in range(bsz):
        anc = anchor_indices[b]  # length 24
        anc_set = set(int(x) for x in anc)
        items: list[tuple[float, Tensor]] = []
        for idx in anc:
            items.append((float(idx), seq[b, int(idx), :]))
        for blk in range(n_summary_blocks):
            s0 = blk * block_len
            s1 = s0 + block_len
            non_anc = [t for t in range(s0, s1) if t not in anc_set]
            if non_anc:
                idx_t = torch.tensor(non_anc, device=seq.device, dtype=torch.long)
                vec = seq[b, idx_t, :].float().mean(dim=0).to(seq.dtype)
            else:
                vec = seq[b, s0:s1, :].float().mean(dim=0).to(seq.dtype)
            items.append((s0 + 0.5 * block_len, vec))
        items.sort(key=lambda pair: pair[0])
        out_list.append(torch.stack([pair[1] for pair in items], dim=0))
        pos_list.append(torch.tensor([int(round(pair[0])) for pair in items], device=seq.device, dtype=torch.long))
    return torch.stack(out_list, dim=0), torch.stack(pos_list, dim=0)


# ==============================================================================
# Model-Specific Forward / KV-Intervention Runners (OLMoE & DeepSeek-V2-Lite)
# ==============================================================================

def run_olmoe_embeds(model: OLMoETransformer, embeds: Tensor) -> Tensor:
    """Forward OLMoE from arbitrary Layer-0 embeddings [B, L, D] -> float32 logits [B, L, V]."""
    angles = model._angles(0, embeds.size(1))
    x = embeds
    use_ckpt = torch.is_grad_enabled() and embeds.requires_grad
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            if use_ckpt:
                def _blk_fn(h: Tensor, blk=block, li: int = i) -> Tensor:
                    h = h + blk.self_attn(blk.input_layernorm(h), angles, None, li)
                    ym, _, _, _ = blk.mlp(blk.post_attention_layernorm(h), li, None)
                    return h + ym
                x = checkpoint(_blk_fn, x, use_reentrant=False)
            else:
                x = x + block.self_attn(block.input_layernorm(x), angles, None, i)
                y_mlp, _, _, _ = block.mlp(block.post_attention_layernorm(x), i, None)
                x = x + y_mlp
        normed = model.norm(x)
        logits = F.linear(normed, model.lm_head.weight).float()
    return logits


def run_deepseek_embeds(model: DeepSeekTransformer, embeds: Tensor) -> Tensor:
    """Forward DeepSeek-V2-Lite from arbitrary Layer-0 embeddings [B, L, D] -> float32 logits [B, L, V]."""
    cfg = model.cfg
    device = embeds.device
    if model._gpu_expert_stage is None or model._gpu_expert_stage.device != device:
        model._gpu_expert_stage = torch.empty(
            (cfg.n_routed_experts, cfg.expert_params),
            dtype=model.embed_tokens.weight.dtype,
            device=device,
        )
    cos, sin = model._rope_tables(0, embeds.size(1), device)
    x = embeds
    use_ckpt = torch.is_grad_enabled() and embeds.requires_grad
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            if use_ckpt:
                def _ds_blk(h: Tensor, blk=block, li: int = i) -> Tensor:
                    h = h + blk.self_attn(blk.input_layernorm(h), cos, sin, None, li)
                    xn = blk.post_attention_layernorm(h)
                    if blk.is_moe:
                        ym, _, _, _ = blk.mlp(xn, li - cfg.first_k_dense_replace, None, gpu_stage=model._gpu_expert_stage)
                    else:
                        ym = blk.mlp(xn)
                    return h + ym
                x = checkpoint(_ds_blk, x, use_reentrant=False)
            else:
                x = x + block.self_attn(block.input_layernorm(x), cos, sin, None, i)
                xn = block.post_attention_layernorm(x)
                if block.is_moe:
                    moe_idx = i - cfg.first_k_dense_replace
                    y_mlp, _, _, _ = block.mlp(xn, moe_idx, None, gpu_stage=model._gpu_expert_stage)
                else:
                    y_mlp = block.mlp(xn)
                x = x + y_mlp
        normed = model.norm(x)
        logits = F.linear(normed, model.lm_head.weight).float()
    return logits


@torch.inference_mode()
def run_olmoe_kv_compressed_continuation(
    model: OLMoETransformer,
    prefix_ids: Tensor,
    cont_ids: Tensor,
    mode: str,
    vocab_flags: dict[str, np.ndarray],
) -> Tensor:
    """Run exact 2-phase prefill -> KV compression (on prefix N=256 ONLY) -> unmodified continuation decode!
    Returns float32 logits for continuation predictions: shape [B, L_cont, V] where pos 0 predicts cont_ids[:, 0]
    (from last prefix token) or rather we evaluate logits on cont_ids[:, 1:] given [prefix, cont_ids[:, :-1]],
    PLUS logit at prefix_last predicting cont_ids[:, 0]!
    Wait: to include prediction of cont_ids[:, 0] fairly across BOTH 6A and 6B, we feed `last_prefix_token` as the
    first uncompressed query token of the continuation window (compressing prefix[0 : N_pre] -> wait: if we compress
    prefix[0 : N_pre], then query tokens are `cont_inputs = [prefix[:, -1:], cont_ids[:, :-1]]` of length L_cont!
    Wait: if prefix[:, -1] is ALSO in the compressed prefix, it would appear twice unless compressed prefix is N_pre=256
    and continuation input is cont_ids[:, :-1] predicting cont_ids[:, 1:], OR prefix is 256 tokens and query input is
    [BOS/query_tokens] predicting answer!).
    Let's align 100% identically across ALL arms:
      Prefix compressed = `prefix_ids` [B, 256] (positions 0..255).
      Query sequence fed uncompressed = `query_in_ids` [B, L_q] (positions 256..256+L_q-1),
      predicting `target_ids` [B, L_q] at every query position j = 0..L_q-1!
    """
    bsz, n_pre = prefix_ids.shape
    l_q = cont_ids.size(1)
    total_len = n_pre + l_q
    cos_all, sin_all = model._angles(0, total_len)
    cos_pre, sin_pre = cos_all[:n_pre], sin_all[:n_pre]
    cos_q, sin_q = cos_all[n_pre:], sin_all[n_pre:]

    tok_np = prefix_ids.detach().cpu().numpy()

    # Step 1: Run exact uncompressed prefix forward to obtain authentic per-layer KV states (zero future sight!)
    x_pre = model.embed_tokens(prefix_ids.long())
    x_q = model.embed_tokens(cont_ids.long())

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            attn: OLMoEAttention = block.self_attn
            # Prefix pre-RoPE Q, K, V
            xn_pre = block.input_layernorm(x_pre)
            q_pre = attn.q_norm(attn.q_proj(xn_pre)).view(bsz, n_pre, attn.h, attn.d).transpose(1, 2)
            k_pre_unrot = attn.k_norm(attn.k_proj(xn_pre)).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
            v_pre = attn.v_proj(xn_pre).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)

            q_pre_rot = attn.rotate(q_pre, cos_pre, sin_pre)
            k_pre_rot = attn.rotate(k_pre_unrot, cos_pre, sin_pre)

            # Advance exact prefix hidden state to next layer
            y_pre = F.scaled_dot_product_attention(q_pre_rot, k_pre_rot, v_pre, is_causal=True, enable_gqa=(attn.h != attn.kv))
            x_pre = x_pre + attn.o_proj(y_pre.transpose(1, 2).reshape(bsz, n_pre, -1))
            y_mlp_pre, _, _, _ = block.mlp(block.post_attention_layernorm(x_pre), i, None)
            x_pre = x_pre + y_mlp_pre

            # Now compress this layer's prefix KV states strictly at 8.0x (32 / 256) for query tokens!
            # Flatten heads into feature dim: [B, N_pre, kv * d]
            k_unrot_flat = k_pre_unrot.transpose(1, 2).reshape(bsz, n_pre, -1)
            k_rot_flat = k_pre_rot.transpose(1, 2).reshape(bsz, n_pre, -1)
            v_flat = v_pre.transpose(1, 2).reshape(bsz, n_pre, -1)

            salience = (k_unrot_flat.float().norm(dim=-1) + v_flat.float().norm(dim=-1)).cpu().numpy()

            if mode == "full_1x":
                k_ctx_rot = k_pre_rot
                v_ctx = v_pre
            elif mode == "6B_postrope_no_anchor_8x":
                k_rec = rfft_lowpass_reconstruct(k_rot_flat, k_dofs=32)
                v_rec = rfft_lowpass_reconstruct(v_flat, k_dofs=32)
                k_ctx_rot = k_rec.view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                v_ctx = v_rec.view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
            elif mode == "6B_prerope_no_anchor_8x":
                k_rec_unrot = rfft_lowpass_reconstruct(k_unrot_flat, k_dofs=32).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                v_rec = rfft_lowpass_reconstruct(v_flat, k_dofs=32).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                k_ctx_rot = attn.rotate(k_rec_unrot, cos_pre, sin_pre)
                v_ctx = v_rec
            elif mode == "6B_attnkv_wave_8x":
                anchors = [select_gate_b_anchors(tok_np[b], vocab_flags, salience[b], budget_k=16) for b in range(bsz)]
                k_rec_unrot = compress_seq_wave_plus_anchors(k_unrot_flat, anchors, k_wave_dofs=16).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                v_rec = compress_seq_wave_plus_anchors(v_flat, anchors, k_wave_dofs=16).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                k_ctx_rot = attn.rotate(k_rec_unrot, cos_pre, sin_pre)
                v_ctx = v_rec
            elif mode == "6B_direct_32kv_slots_8x":
                anchors24 = [select_gate_b_anchors(tok_np[b], vocab_flags, salience[b], budget_k=24) for b in range(bsz)]
                k_32_unrot, pos_32 = compress_seq_direct_32slots(k_unrot_flat, anchors24, n_summary_blocks=8)
                v_32, _ = compress_seq_direct_32slots(v_flat, anchors24, n_summary_blocks=8)
                # Gather exact RoPE angles for each of the 32 physical positions!
                # cos_all shape is [total_len, d//2] -> cos_all[pos_32] is [B, 32, d//2]
                cos_32 = cos_all[pos_32].unsqueeze(1)  # [B, 1, 32, d//2]
                sin_32 = sin_all[pos_32].unsqueeze(1)
                k_ctx_rot = attn.rotate(k_32_unrot.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_32, sin_32)
                v_ctx = v_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
            else:
                raise ValueError(f"Unknown OLMoE KV mode: {mode}")

            # Step 2: Advance query sequence x_q attending causally to [compressed_prefix_KV, own_query_KV]!
            xn_q = block.input_layernorm(x_q)
            q_q = attn.rotate(attn.q_norm(attn.q_proj(xn_q)).view(bsz, l_q, attn.h, attn.d).transpose(1, 2), cos_q, sin_q)
            k_q = attn.rotate(attn.k_norm(attn.k_proj(xn_q)).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2), cos_q, sin_q)
            v_q = attn.v_proj(xn_q).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2)

            k_cat = torch.cat([k_ctx_rot, k_q], dim=2)
            v_cat = torch.cat([v_ctx, v_q], dim=2)
            ctx_len = k_ctx_rot.size(2)
            # Causal mask: every query j in 0..l_q-1 attends to ALL ctx_len prefix slots + query slots 0..j
            attn_mask = torch.ones((l_q, ctx_len + l_q), device=x_q.device, dtype=torch.bool)
            attn_mask[:, ctx_len:] = torch.tril(torch.ones((l_q, l_q), device=x_q.device, dtype=torch.bool))
            y_q = F.scaled_dot_product_attention(
                q_q, k_cat, v_cat, attn_mask=attn_mask, enable_gqa=(attn.h != attn.kv)
            )
            x_q = x_q + attn.o_proj(y_q.transpose(1, 2).reshape(bsz, l_q, -1))
            y_mlp_q, _, _, _ = block.mlp(block.post_attention_layernorm(x_q), i, None)
            x_q = x_q + y_mlp_q

        logits_q = F.linear(model.norm(x_q), model.lm_head.weight).float()
    return logits_q


@torch.inference_mode()
def run_deepseek_kv_compressed_continuation(
    model: DeepSeekTransformer,
    prefix_ids: Tensor,
    cont_ids: Tensor,
    mode: str,
    vocab_flags: dict[str, np.ndarray],
) -> Tensor:
    """Exact 2-phase prefill -> MLA latent cache compression (8.0x: 32 / 256 vectors of 576-D [comp_kv, k_pe_unrot])
    -> unmodified continuation decode on frozen DeepSeek-V2-Lite!
    """
    cfg = model.cfg
    device = prefix_ids.device
    if model._gpu_expert_stage is None or model._gpu_expert_stage.device != device:
        model._gpu_expert_stage = torch.empty(
            (cfg.n_routed_experts, cfg.expert_params),
            dtype=model.embed_tokens.weight.dtype,
            device=device,
        )
    bsz, n_pre = prefix_ids.shape
    l_q = cont_ids.size(1)
    total_len = n_pre + l_q
    cos_all, sin_all = model._rope_tables(0, total_len, device)
    cos_pre, sin_pre = cos_all[:n_pre], sin_all[:n_pre]
    cos_q, sin_q = cos_all[n_pre:], sin_all[n_pre:]

    tok_np = prefix_ids.detach().cpu().numpy()
    x_pre = model.embed_tokens(prefix_ids.long())
    x_q = model.embed_tokens(cont_ids.long())
    dr = cfg.qk_rope_head_dim

    def _expand_mla_kv(attn, comp_tensor: Tensor, cos_slice: Tensor, sin_slice: Tensor) -> tuple[Tensor, Tensor]:
        """Expand [B, T, 576] MLA cache + per-pos or shared RoPE tables -> (k_states, v) [B, H, T, D]."""
        t_len = comp_tensor.size(1)
        comp_kv, k_pe_raw = torch.split(comp_tensor, [cfg.kv_lora_rank, dr], dim=-1)
        kv = (
            attn.kv_b_proj(attn.kv_a_layernorm(comp_kv))
            .view(bsz, t_len, cfg.n_heads, cfg.qk_nope_head_dim + cfg.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v_out = torch.split(kv, [cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)
        k_pe = k_pe_raw.view(bsz, t_len, 1, dr).transpose(1, 2)
        k_pe = k_pe.view(bsz, 1, t_len, dr // 2, 2).transpose(4, 3).reshape(bsz, 1, t_len, dr)
        if cos_slice.dim() == 2:
            c = cos_slice.unsqueeze(0).unsqueeze(0).to(k_pe.dtype)
            s = sin_slice.unsqueeze(0).unsqueeze(0).to(k_pe.dtype)
        else:
            c = cos_slice.unsqueeze(1).to(k_pe.dtype)
            s = sin_slice.unsqueeze(1).to(k_pe.dtype)
        k_pe_rot = (k_pe * c) + (_rotate_half(k_pe) * s)
        k_states = torch.cat([k_nope, k_pe_rot.expand(-1, cfg.n_heads, -1, -1)], dim=-1)
        return k_states, v_out

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            attn = block.self_attn
            # 1. Exact uncompressed prefix MLA forward
            xn_pre = block.input_layernorm(x_pre)
            q_pre = attn.q_proj(xn_pre).view(bsz, n_pre, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
            q_nope_p, q_pe_p = torch.split(q_pre, [cfg.qk_nope_head_dim, dr], dim=-1)
            q_pe_p = q_pe_p.view(bsz, cfg.n_heads, n_pre, dr // 2, 2).transpose(4, 3).reshape(bsz, cfg.n_heads, n_pre, dr)
            cp = cos_pre.unsqueeze(0).unsqueeze(0).to(q_pe_p.dtype)
            sp = sin_pre.unsqueeze(0).unsqueeze(0).to(q_pe_p.dtype)
            q_pe_p = (q_pe_p * cp) + (_rotate_half(q_pe_p) * sp)
            q_states_pre = torch.cat([q_nope_p, q_pe_p], dim=-1)

            comp_pre = attn.kv_a_proj_with_mqa(xn_pre)  # [B, N_pre, 576] — THE MLA CACHE!
            k_states_pre, v_pre = _expand_mla_kv(attn, comp_pre, cos_pre, sin_pre)

            scores_p = torch.matmul(q_states_pre, k_states_pre.transpose(-2, -1)) * attn.softmax_scale
            mask_p = torch.triu(torch.full((n_pre, n_pre), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
            aw_p = F.softmax(scores_p.float() + mask_p, dim=-1).to(v_pre.dtype)
            out_p = torch.matmul(aw_p, v_pre).transpose(1, 2).contiguous().view(bsz, n_pre, cfg.n_heads * cfg.v_head_dim)
            x_pre = x_pre + attn.o_proj(out_p)
            xnp_m = block.post_attention_layernorm(x_pre)
            if block.is_moe:
                ym_p, _, _, _ = block.mlp(xnp_m, i - cfg.first_k_dense_replace, None, gpu_stage=model._gpu_expert_stage)
            else:
                ym_p = block.mlp(xnp_m)
            x_pre = x_pre + ym_p

            # 2. Compress the 576-D MLA latent cache strictly at 8.0x (32 / 256)
            salience = comp_pre.float().norm(dim=-1).cpu().numpy()
            if mode == "full_1x":
                k_ctx, v_ctx = k_states_pre, v_pre
            elif mode == "6B_postrope_no_anchor_8x":
                # Post-RoPE K/V compression control
                k_flat = k_states_pre.transpose(1, 2).reshape(bsz, n_pre, -1)
                v_flat = v_pre.transpose(1, 2).reshape(bsz, n_pre, -1)
                k_ctx = rfft_lowpass_reconstruct(k_flat, 32).view(bsz, n_pre, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
                v_ctx = rfft_lowpass_reconstruct(v_flat, 32).view(bsz, n_pre, cfg.n_heads, cfg.v_head_dim).transpose(1, 2)
            elif mode == "6B_prerope_no_anchor_8x":
                comp_rec = rfft_lowpass_reconstruct(comp_pre, k_dofs=32)
                k_ctx, v_ctx = _expand_mla_kv(attn, comp_rec, cos_pre, sin_pre)
            elif mode == "6B_attnkv_wave_8x":
                anchors = [select_gate_b_anchors(tok_np[b], vocab_flags, salience[b], budget_k=16) for b in range(bsz)]
                comp_rec = compress_seq_wave_plus_anchors(comp_pre, anchors, k_wave_dofs=16)
                k_ctx, v_ctx = _expand_mla_kv(attn, comp_rec, cos_pre, sin_pre)
            elif mode == "6B_direct_32kv_slots_8x":
                anchors24 = [select_gate_b_anchors(tok_np[b], vocab_flags, salience[b], budget_k=24) for b in range(bsz)]
                comp_32, pos_32 = compress_seq_direct_32slots(comp_pre, anchors24, n_summary_blocks=8)
                cos_32 = cos_all[pos_32]  # [B, 32, dr]
                sin_32 = sin_all[pos_32]
                k_ctx, v_ctx = _expand_mla_kv(attn, comp_32, cos_32, sin_32)
            else:
                raise ValueError(f"Unknown DeepSeek MLA mode: {mode}")

            # 3. Advance query sequence x_q against [k_ctx, k_q]
            xn_q = block.input_layernorm(x_q)
            q_q = attn.q_proj(xn_q).view(bsz, l_q, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
            q_nope_q, q_pe_q = torch.split(q_q, [cfg.qk_nope_head_dim, dr], dim=-1)
            q_pe_q = q_pe_q.view(bsz, cfg.n_heads, l_q, dr // 2, 2).transpose(4, 3).reshape(bsz, cfg.n_heads, l_q, dr)
            cq = cos_q.unsqueeze(0).unsqueeze(0).to(q_pe_q.dtype)
            sq = sin_q.unsqueeze(0).unsqueeze(0).to(q_pe_q.dtype)
            q_pe_q = (q_pe_q * cq) + (_rotate_half(q_pe_q) * sq)
            q_states_q = torch.cat([q_nope_q, q_pe_q], dim=-1)

            comp_q = attn.kv_a_proj_with_mqa(xn_q)
            k_states_q, v_q = _expand_mla_kv(attn, comp_q, cos_q, sin_q)

            k_cat = torch.cat([k_ctx, k_states_q], dim=2)
            v_cat = torch.cat([v_ctx, v_q], dim=2)
            ctx_len = k_ctx.size(2)

            scores_q = torch.matmul(q_states_q, k_cat.transpose(-2, -1)) * attn.softmax_scale
            mask_q = torch.zeros((l_q, ctx_len + l_q), device=device, dtype=torch.float32)
            mask_q[:, ctx_len:] = torch.triu(torch.full((l_q, l_q), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
            aw_q = F.softmax(scores_q.float() + mask_q, dim=-1).to(v_cat.dtype)
            out_q = torch.matmul(aw_q, v_cat).transpose(1, 2).contiguous().view(bsz, l_q, cfg.n_heads * cfg.v_head_dim)
            x_q = x_q + attn.o_proj(out_q)
            xnq_m = block.post_attention_layernorm(x_q)
            if block.is_moe:
                ym_q, _, _, _ = block.mlp(xnq_m, i - cfg.first_k_dense_replace, None, gpu_stage=model._gpu_expert_stage)
            else:
                ym_q = block.mlp(xnq_m)
            x_q = x_q + ym_q

        logits_q = F.linear(model.norm(x_q), model.lm_head.weight).float()
    return logits_q


# ==============================================================================
# Group 6A — EntropyMux Frozen-Manifold 32-Slot Optimizer (Zero Continuation Leakage)
# ==============================================================================

def build_6a_compressed_prefix_slots(
    *,
    model,
    embed_fn,
    forward_embeds_fn,
    prefix_ids: Tensor,
    vocab_flags: dict[str, np.ndarray],
    n_steps: int,
    lr: float,
    clamp_unit_norm: bool,
) -> Tensor:
    """Construct strictly K = 32 Layer-0 slots from N = 256 prefix tokens (ZERO sight of continuation/query!):
      - 16 exact frozen Layer-0 token embeddings selected by the literal anchor selector (digits, negations, identifiers, salience)
      - 16 trainable continuous multiplexed slots (initialized to block means of non-anchor spans),
        interleaved in exact causal position order!
    Optimizes ONLY the 16 continuous slots per sequence for `n_steps` using strictly internal prefix chunks:
      Teacher logits on X_pre[64:128], X_pre[128:192], X_pre[192:256] (from full X_pre[0:256] forward)
      vs. Student logits when each 64-token chunk immediately follows the 32-slot compressed prefix!
    """
    bsz, n_pre = prefix_ids.shape
    assert n_pre == 256, f"Expected N_pre=256, got {n_pre}"
    device = prefix_ids.device

    with torch.no_grad():
        raw_embeds = embed_fn(prefix_ids.long()).detach()  # [B, 256, D]
        mean_emb_norm = raw_embeds.float().norm(dim=-1).mean().item()
        salience = raw_embeds.float().norm(dim=-1).cpu().numpy()
        tok_np = prefix_ids.detach().cpu().numpy()
        # Full prefix teacher logits kept on CPU so we don't pin ~400 MB FP32 logits in VRAM during autograd!
        teacher_pre_logits_cpu = forward_embeds_fn(model, raw_embeds).detach().cpu()  # [B, 256, V]

    # Build causal interleaved layout of 16 frozen anchors + 16 multiplexed span slots = 32 slots per sample
    anchor_embeds_list = []
    mux_init_list = []
    is_mux_mask_list = []  # boolean mask of length 32 indicating where the 16 mux slots sit

    n_mux = 16
    n_anc = 16
    span_len = n_pre // n_mux  # 16 tokens per mux span

    for b in range(bsz):
        anc = select_gate_b_anchors(tok_np[b], vocab_flags, salience[b], budget_k=n_anc)
        anc_set = set(int(x) for x in anc)
        events: list[tuple[float, str, Tensor]] = []
        for idx in anc:
            events.append((float(idx), "anc", raw_embeds[b, int(idx), :].float()))
        for m in range(n_mux):
            s0 = m * span_len
            s1 = s0 + span_len
            non_anc = [t for t in range(s0, s1) if t not in anc_set]
            if non_anc:
                idx_t = torch.tensor(non_anc, device=device, dtype=torch.long)
                init_v = raw_embeds[b, idx_t, :].float().mean(dim=0)
            else:
                init_v = raw_embeds[b, s0:s1, :].float().mean(dim=0)
            if clamp_unit_norm:
                init_v = init_v / init_v.norm().clamp_min(1e-8) * mean_emb_norm
            events.append((s0 + 0.5 * span_len, "mux", init_v))

        events.sort(key=lambda item: item[0])
        anc_vecs = [ev[2] for ev in events if ev[1] == "anc"]
        mux_vecs = [ev[2] for ev in events if ev[1] == "mux"]
        mask_32 = [ev[1] == "mux" for ev in events]

        anchor_embeds_list.append(torch.stack(anc_vecs, dim=0))
        mux_init_list.append(torch.stack(mux_vecs, dim=0))
        is_mux_mask_list.append(mask_32)

    fixed_anchors = torch.stack(anchor_embeds_list, dim=0)  # [B, 16, D] FP32
    mux_param = torch.nn.Parameter(torch.stack(mux_init_list, dim=0))  # [B, 16, D] FP32
    mux_mask = torch.tensor(is_mux_mask_list, device=device, dtype=torch.bool)  # [B, 32]
    anc_mask = ~mux_mask

    def _assemble_32() -> Tensor:
        z_mux = mux_param
        if clamp_unit_norm:
            z_mux = (z_mux / z_mux.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * mean_emb_norm
        out = torch.empty((bsz, 32, raw_embeds.size(-1)), device=device, dtype=torch.float32)
        out[anc_mask] = fixed_anchors.reshape(-1, raw_embeds.size(-1))
        out[mux_mask] = z_mux.reshape(-1, raw_embeds.size(-1))
        return out.to(raw_embeds.dtype)

    if n_steps <= 0:
        with torch.no_grad():
            return _assemble_32().detach()

    # Freeze all model weights during Layer-0 vector optimization
    req_backup = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW([mux_param], lr=lr, weight_decay=0.0)
    # Four internal prefix chunks: [0:64], [64:128], [128:192], [192:256] (ZERO continuation tokens!)
    slices = [(0, 64), (64, 128), (128, 192), (192, 256)]

    try:
        for step in range(n_steps):
            # Cycle across the 4 internal prefix slices (1 slice per step -> <14.1 GB peak VRAM, zero WDDM paging!)
            s0, s1 = slices[step % 4]
            opt.zero_grad(set_to_none=True)

            comp_32 = _assemble_32()  # [B, 32, D]
            chunk_emb = raw_embeds[:, s0:s1, :]  # [B, 64, D]
            inp_cat = torch.cat([comp_32, chunk_emb], dim=1)  # [B, 96, D]
            stu_logits = forward_embeds_fn(model, inp_cat)[:, 32:, :]  # [B, 64, V]
            tea_logits = teacher_pre_logits_cpu[:, s0:s1, :].to(device, non_blocking=True)  # [B, 64, V]
            log_p_tea = F.log_softmax(tea_logits, dim=-1)
            log_p_stu = F.log_softmax(stu_logits, dim=-1)
            kl = F.kl_div(log_p_stu, log_p_tea, log_target=True, reduction="batchmean") / (s1 - s0)
            kl.backward()
            opt.step()
    finally:
        for p, r in zip(model.parameters(), req_backup):
            p.requires_grad_(r)

    with torch.no_grad():
        return _assemble_32().detach()


# ==============================================================================
# Unified Metrics Evaluation Across Corpus Splits & Multilingual Needles
# ==============================================================================

def score_continuation_arm(
    *,
    stu_logits: Tensor,
    tea_logits: Tensor,
    no_ctx_logits: Tensor,
    target_ids: Tensor,
    vocab_flags: dict[str, np.ndarray],
) -> dict:
    """Compute exact KL(P_tea || P_stu), NLL, Prefix-Benefit Retained %, and Disaggregated Literal Top-1 Match."""
    # Predict target_ids[:, 1:] from positions [:, :-1] so position alignment is identical across all arms
    sl = stu_logits[:, :-1, :].reshape(-1, stu_logits.size(-1))
    tl = tea_logits[:, :-1, :].reshape(-1, tea_logits.size(-1))
    nl = no_ctx_logits[:, :-1, :].reshape(-1, no_ctx_logits.size(-1))
    y = target_ids[:, 1:].reshape(-1).long()

    with torch.no_grad():
        log_pt = F.log_softmax(tl, dim=-1)
        log_ps = F.log_softmax(sl, dim=-1)
        pt = log_pt.exp()
        kl_per_tok = (pt * (log_pt - log_ps)).sum(dim=-1)  # [N_tok]
        mean_kl = float(kl_per_tok.mean().item())

        nll_stu = float(F.cross_entropy(sl, y).item())
        nll_tea = float(F.cross_entropy(tl, y).item())
        nll_no = float(F.cross_entropy(nl, y).item())
        denom = max(1e-6, nll_no - nll_tea)
        benefit_pct = 100.0 * (nll_no - nll_stu) / denom

        tea_top1 = tl.argmax(dim=-1).cpu().numpy()
        stu_top1 = sl.argmax(dim=-1).cpu().numpy()
        y_np = y.cpu().numpy()

    agree_all = float(np.mean(tea_top1 == stu_top1))
    # Stratify by true target token class (Numeric Digits, Negations, Identifiers)
    num_m = vocab_flags["is_numeric"][y_np]
    neg_m = vocab_flags["is_negation"][y_np]
    id_m = vocab_flags["is_identifier"][y_np]

    def _sub_acc(mask: np.ndarray) -> float | None:
        if int(mask.sum()) == 0:
            return None
        return round(100.0 * float(np.mean(tea_top1[mask] == stu_top1[mask])), 2)

    return {
        "kl_nats": round(mean_kl, 4),
        "nll": round(nll_stu, 4),
        "teacher_nll": round(nll_tea, 4),
        "no_prefix_nll": round(nll_no, 4),
        "prefix_benefit_retained_pct": round(benefit_pct, 2),
        "top1_agree_all_pct": round(100.0 * agree_all, 2),
        "top1_agree_numeric_pct": _sub_acc(num_m),
        "top1_agree_negation_pct": _sub_acc(neg_m),
        "top1_agree_identifier_pct": _sub_acc(id_m),
        "counts": {
            "total": int(len(y_np)),
            "numeric": int(num_m.sum()),
            "negation": int(neg_m.sum()),
            "identifier": int(id_m.sum()),
        },
    }


def evaluate_model_head2head(
    *,
    model_key: str,
    model_label: str,
    model,
    forward_embeds_fn,
    kv_cont_fn,
    data_dir: Path,
    tokenizer_path: Path,
    vocab_size: int,
    contexts_per_split: int,
    n_steps_6a: int,
    lr_6a: float,
) -> dict:
    t0 = perf_counter()
    device = next(model.parameters()).device
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_flags = classify_vocab_tokens(tokenizer, vocab_size)

    n_pre = 256
    l_cont = 128
    arm_names = [
        "0_no_prefix",
        "1_token_prune_8x",
        "2_6A_unit_norm_mux_8x",
        "3_6A_entropymux_8x",
        "4_6B_postrope_no_anchor_8x",
        "5_6B_prerope_no_anchor_8x",
        "6_6B_attnkv_wave_8x",
        "7_6B_direct_32kv_slots_8x",
    ]

    split_results: dict[str, dict] = {}
    pooled_logits_stu: dict[str, list[Tensor]] = {a: [] for a in arm_names}
    pooled_logits_tea: list[Tensor] = []
    pooled_logits_no: list[Tensor] = []
    pooled_targets: list[Tensor] = []

    for sp_name in VAL_SPLITS:
        sp_t0 = perf_counter()
        split = PackedSplit(data_dir, sp_name)
        stride = (len(split) - (n_pre + l_cont) - 1) // contexts_per_split
        starts = [i * stride for i in range(contexts_per_split)]

        pre_np = np.stack([split.tokens[s : s + n_pre] for s in starts]).astype(np.int64)
        cont_np = np.stack([split.tokens[s + n_pre : s + n_pre + l_cont] for s in starts]).astype(np.int64)
        pre_gpu = torch.from_numpy(pre_np).to(device)
        cont_gpu = torch.from_numpy(cont_np).to(device)

        with torch.no_grad():
            cont_emb = model.embed_tokens(cont_gpu.long())
            pre_emb = model.embed_tokens(pre_gpu.long())
            tea_logits = kv_cont_fn(model, pre_gpu, cont_gpu, "full_1x", vocab_flags).cpu()
            no_logits = forward_embeds_fn(model, cont_emb).cpu()

            # Arm 1: Discrete Token Pruning 8.0x (keep 32 literal-anchor tokens in causal order)
            sal = pre_emb.float().norm(dim=-1).cpu().numpy()
            pruned_ids = np.stack(
                [pre_np[b, select_gate_b_anchors(pre_np[b], vocab_flags, sal[b], budget_k=32)] for b in range(len(starts))]
            )
            pruned_emb = model.embed_tokens(torch.from_numpy(pruned_ids).to(device).long())
            prune_logits = forward_embeds_fn(model, torch.cat([pruned_emb, cont_emb], dim=1))[:, 32:, :].cpu()

        # Arm 2: 6A Unit-Norm Clamped Control (8.0x = 32 Layer-0 slots)
        slots_unit = build_6a_compressed_prefix_slots(
            model=model,
            embed_fn=model.embed_tokens,
            forward_embeds_fn=forward_embeds_fn,
            prefix_ids=pre_gpu,
            vocab_flags=vocab_flags,
            n_steps=n_steps_6a,
            lr=lr_6a,
            clamp_unit_norm=True,
        )
        with torch.no_grad():
            unit_logits = forward_embeds_fn(model, torch.cat([slots_unit, cont_emb], dim=1))[:, 32:, :].cpu()

        # Arm 3: 6A EntropyMux Unconstrained Radial Norm (8.0x = 32 Layer-0 slots)
        slots_mux = build_6a_compressed_prefix_slots(
            model=model,
            embed_fn=model.embed_tokens,
            forward_embeds_fn=forward_embeds_fn,
            prefix_ids=pre_gpu,
            vocab_flags=vocab_flags,
            n_steps=n_steps_6a,
            lr=lr_6a,
            clamp_unit_norm=False,
        )
        mux_norm_ratio = float(
            (slots_mux.float().norm(dim=-1).mean() / pre_emb.float().norm(dim=-1).mean()).item()
        )
        with torch.no_grad():
            mux_logits = forward_embeds_fn(model, torch.cat([slots_mux, cont_emb], dim=1))[:, 32:, :].cpu()

            # Arms 4..7: 6B Zero-Training Sublayer KV / MLA Arms
            kv_post_logits = kv_cont_fn(model, pre_gpu, cont_gpu, "6B_postrope_no_anchor_8x", vocab_flags).cpu()
            kv_pre_logits = kv_cont_fn(model, pre_gpu, cont_gpu, "6B_prerope_no_anchor_8x", vocab_flags).cpu()
            kv_wave_anc_logits = kv_cont_fn(model, pre_gpu, cont_gpu, "6B_attnkv_wave_8x", vocab_flags).cpu()
            kv_direct32_logits = kv_cont_fn(model, pre_gpu, cont_gpu, "6B_direct_32kv_slots_8x", vocab_flags).cpu()

        arm_map = {
            "0_no_prefix": no_logits,
            "1_token_prune_8x": prune_logits,
            "2_6A_unit_norm_mux_8x": unit_logits,
            "3_6A_entropymux_8x": mux_logits,
            "4_6B_postrope_no_anchor_8x": kv_post_logits,
            "5_6B_prerope_no_anchor_8x": kv_pre_logits,
            "6_6B_attnkv_wave_8x": kv_wave_anc_logits,
            "7_6B_direct_32kv_slots_8x": kv_direct32_logits,
        }

        cont_cpu = cont_gpu.cpu()
        sp_arms = {}
        for a_name, a_log in arm_map.items():
            sp_arms[a_name] = score_continuation_arm(
                stu_logits=a_log,
                tea_logits=tea_logits,
                no_ctx_logits=no_logits,
                target_ids=cont_cpu,
                vocab_flags=vocab_flags,
            )
            pooled_logits_stu[a_name].append(a_log)
        pooled_logits_tea.append(tea_logits)
        pooled_logits_no.append(no_logits)
        pooled_targets.append(cont_cpu)

        split_results[sp_name] = {
            "elapsed_sec": round(perf_counter() - sp_t0, 2),
            "6A_mux_to_embed_norm_ratio": round(mux_norm_ratio, 3),
            "arms": sp_arms,
        }
        print(
            f"  [{model_key}] {sp_name} ({perf_counter() - sp_t0:.1f}s) | "
            f"Prune KL={sp_arms['1_token_prune_8x']['kl_nats']:.3f} | "
            f"6A-Unit KL={sp_arms['2_6A_unit_norm_mux_8x']['kl_nats']:.3f} | "
            f"6A-EntropyMux KL={sp_arms['3_6A_entropymux_8x']['kl_nats']:.3f} (norm={mux_norm_ratio:.2f}x) | "
            f"6B-WaveAnc KL={sp_arms['6_6B_attnkv_wave_8x']['kl_nats']:.3f} | "
            f"6B-Direct32 KL={sp_arms['7_6B_direct_32kv_slots_8x']['kl_nats']:.3f}",
            flush=True,
        )

    # Pooled corpus summary across all 4 splits
    all_tea = torch.cat(pooled_logits_tea, dim=0)
    all_no = torch.cat(pooled_logits_no, dim=0)
    all_tgt = torch.cat(pooled_targets, dim=0)
    pooled_summary = {
        a_name: score_continuation_arm(
            stu_logits=torch.cat(pooled_logits_stu[a_name], dim=0),
            tea_logits=all_tea,
            no_ctx_logits=all_no,
            target_ids=all_tgt,
            vocab_flags=vocab_flags,
        )
        for a_name in arm_names
    }

    # ==========================================================================
    # Domain 5: Multilingual + Exact-Literal Needle Suite (20 Controlled Contexts)
    # ==========================================================================
    nd_t0 = perf_counter()
    needles = build_multilingual_needle_suite()
    pre_rows = []
    q_rows = []
    ans_tok_lists = []
    q_max_len = 0

    pad_id = tokenizer.token_to_id(" ") or 0
    needle_token_inflation: dict[str, list[float]] = {}

    for sample in needles:
        ctx_ids = tokenizer.encode(sample.context_text, add_special_tokens=False).ids
        needle_token_inflation.setdefault(sample.lang, []).append(len(sample.context_text) / max(1, len(ctx_ids)))
        if len(ctx_ids) >= n_pre:
            ctx_256 = ctx_ids[:n_pre]
        else:
            ctx_256 = ctx_ids + [pad_id] * (n_pre - len(ctx_ids))
        # Native BPE boundary alignment: encode full (query + answer) together so leading-space BPE merges match 100%!
        q_clean = sample.query_text.rstrip(" ")
        sep = " " if sample.query_text.endswith(" ") else ""
        full_qa_ids = tokenizer.encode(q_clean + sep + sample.expected_answer_prefix, add_special_tokens=False).ids
        q_prefix_ids = tokenizer.encode(q_clean, add_special_tokens=False).ids
        # Find exact common token prefix length
        common_len = 0
        while (
            common_len < len(q_prefix_ids)
            and common_len < len(full_qa_ids) - 1
            and q_prefix_ids[common_len] == full_qa_ids[common_len]
        ):
            common_len += 1
        q_ids = full_qa_ids[:common_len]
        ans_ids = full_qa_ids[common_len:]
        if not ans_ids or not q_ids:
            raise RuntimeError(f"Token alignment failed for {sample.expected_answer_prefix}")
        full_q = full_qa_ids
        q_max_len = max(q_max_len, len(full_q))
        pre_rows.append(ctx_256)
        q_rows.append((q_ids, ans_ids, full_q))
        ans_tok_lists.append(ans_ids)

    # Pad query+ans batches on the right so we can run batched GPU evaluation cleanly
    n_nd = len(needles)
    pre_nd_gpu = torch.tensor(pre_rows, device=device, dtype=torch.long)  # [20, 256]
    q_padded = np.full((n_nd, q_max_len), pad_id, dtype=np.int64)
    for idx, (_, _, fq) in enumerate(q_rows):
        q_padded[idx, : len(fq)] = fq
    q_nd_gpu = torch.from_numpy(q_padded).to(device)

    # Process in 2 mini-batches of 10 to keep peak autograd VRAM tiny on DeepSeek 15.7B
    nd_arm_logits: dict[str, list[Tensor]] = {a: [] for a in ["full_teacher_1x"] + arm_names}
    for b0 in range(0, n_nd, 10):
        b1 = min(n_nd, b0 + 10)
        p_b = pre_nd_gpu[b0:b1]
        q_b = q_nd_gpu[b0:b1]
        with torch.no_grad():
            q_emb_b = model.embed_tokens(q_b.long())
            p_emb_b = model.embed_tokens(p_b.long())
            tea_b = kv_cont_fn(model, p_b, q_b, "full_1x", vocab_flags).cpu()
            no_b = forward_embeds_fn(model, q_emb_b).cpu()

            sal_b = p_emb_b.float().norm(dim=-1).cpu().numpy()
            p_np_b = p_b.cpu().numpy()
            pr_ids = np.stack(
                [p_np_b[i, select_gate_b_anchors(p_np_b[i], vocab_flags, sal_b[i], budget_k=32)] for i in range(b1 - b0)]
            )
            pr_emb = model.embed_tokens(torch.from_numpy(pr_ids).to(device).long())
            pr_b = forward_embeds_fn(model, torch.cat([pr_emb, q_emb_b], dim=1))[:, 32:, :].cpu()

        su_b = build_6a_compressed_prefix_slots(
            model=model,
            embed_fn=model.embed_tokens,
            forward_embeds_fn=forward_embeds_fn,
            prefix_ids=p_b,
            vocab_flags=vocab_flags,
            n_steps=n_steps_6a,
            lr=lr_6a,
            clamp_unit_norm=True,
        )
        sm_b = build_6a_compressed_prefix_slots(
            model=model,
            embed_fn=model.embed_tokens,
            forward_embeds_fn=forward_embeds_fn,
            prefix_ids=p_b,
            vocab_flags=vocab_flags,
            n_steps=n_steps_6a,
            lr=lr_6a,
            clamp_unit_norm=False,
        )
        with torch.no_grad():
            u_b = forward_embeds_fn(model, torch.cat([su_b, q_emb_b], dim=1))[:, 32:, :].cpu()
            m_b = forward_embeds_fn(model, torch.cat([sm_b, q_emb_b], dim=1))[:, 32:, :].cpu()
            kp_b = kv_cont_fn(model, p_b, q_b, "6B_postrope_no_anchor_8x", vocab_flags).cpu()
            kpr_b = kv_cont_fn(model, p_b, q_b, "6B_prerope_no_anchor_8x", vocab_flags).cpu()
            kwa_b = kv_cont_fn(model, p_b, q_b, "6B_attnkv_wave_8x", vocab_flags).cpu()
            kd32_b = kv_cont_fn(model, p_b, q_b, "6B_direct_32kv_slots_8x", vocab_flags).cpu()

        nd_arm_logits["full_teacher_1x"].append(tea_b)
        nd_arm_logits["0_no_prefix"].append(no_b)
        nd_arm_logits["1_token_prune_8x"].append(pr_b)
        nd_arm_logits["2_6A_unit_norm_mux_8x"].append(u_b)
        nd_arm_logits["3_6A_entropymux_8x"].append(m_b)
        nd_arm_logits["4_6B_postrope_no_anchor_8x"].append(kp_b)
        nd_arm_logits["5_6B_prerope_no_anchor_8x"].append(kpr_b)
        nd_arm_logits["6_6B_attnkv_wave_8x"].append(kwa_b)
        nd_arm_logits["7_6B_direct_32kv_slots_8x"].append(kd32_b)

    nd_cat_logits = {k: torch.cat(v, dim=0) for k, v in nd_arm_logits.items()}
    tea_nd_all = nd_cat_logits["full_teacher_1x"]

    needle_summary: dict[str, dict] = {}
    for a_key, a_log in nd_cat_logits.items():
        by_cat: dict[str, list[float]] = {"numeric": [], "negation": [], "identifier": [], "multilingual_fact": []}
        by_lang: dict[str, list[float]] = {}
        exact_span_hits = []
        tea_agree_hits = []
        ans_kls = []

        for idx, sample in enumerate(needles):
            q_ids, ans_ids, _ = q_rows[idx]
            # Logit at position `len(q_ids) - 1 + j` predicts `ans_ids[j]`!
            start_pos = len(q_ids) - 1
            end_pos = start_pos + len(ans_ids)
            sl_ans = a_log[idx, start_pos:end_pos, :]  # [L_ans, V]
            tl_ans = tea_nd_all[idx, start_pos:end_pos, :]
            ans_t = torch.tensor(ans_ids, dtype=torch.long)

            pred_ids = sl_ans.argmax(dim=-1)
            tea_pred_ids = tl_ans.argmax(dim=-1)
            # First-token & full-span exact match against expected answer tokens (and against uncompressed teacher)
            tok_acc = float((pred_ids == ans_t).float().mean().item())
            tea_match = float((pred_ids == tea_pred_ids).float().mean().item())

            log_pt = F.log_softmax(tl_ans, dim=-1)
            log_ps = F.log_softmax(sl_ans, dim=-1)
            kl_a = float((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).mean().item())

            by_cat[sample.category].append(tok_acc)
            by_lang.setdefault(sample.lang, []).append(tok_acc)
            exact_span_hits.append(tok_acc)
            tea_agree_hits.append(tea_match)
            ans_kls.append(kl_a)

        needle_summary[a_key] = {
            "answer_kl_nats": round(float(np.mean(ans_kls)), 4),
            "overall_answer_tok_acc_pct": round(100.0 * float(np.mean(exact_span_hits)), 2),
            "teacher_argmax_agree_pct": round(100.0 * float(np.mean(tea_agree_hits)), 2),
            "numeric_acc_pct": round(100.0 * float(np.mean(by_cat["numeric"])), 2),
            "negation_acc_pct": round(100.0 * float(np.mean(by_cat["negation"])), 2),
            "identifier_acc_pct": round(100.0 * float(np.mean(by_cat["identifier"])), 2),
            "multilingual_fact_acc_pct": round(100.0 * float(np.mean(by_cat["multilingual_fact"])), 2),
            "by_lang_acc_pct": {lg: round(100.0 * float(np.mean(vs)), 2) for lg, vs in by_lang.items()},
        }

    print(
        f"  [{model_key}] multilingual_needles ({perf_counter() - nd_t0:.1f}s) | "
        f"Teacher Acc={needle_summary['full_teacher_1x']['overall_answer_tok_acc_pct']:.1f}% | "
        f"NoCtx={needle_summary['0_no_prefix']['overall_answer_tok_acc_pct']:.1f}% | "
        f"Prune={needle_summary['1_token_prune_8x']['overall_answer_tok_acc_pct']:.1f}% | "
        f"6A-Unit={needle_summary['2_6A_unit_norm_mux_8x']['overall_answer_tok_acc_pct']:.1f}% | "
        f"6A-EntropyMux={needle_summary['3_6A_entropymux_8x']['overall_answer_tok_acc_pct']:.1f}% | "
        f"6B-WaveAnc={needle_summary['6_6B_attnkv_wave_8x']['overall_answer_tok_acc_pct']:.1f}% | "
        f"6B-Direct32={needle_summary['7_6B_direct_32kv_slots_8x']['overall_answer_tok_acc_pct']:.1f}%",
        flush=True,
    )

    return {
        "model_label": model_label,
        "n_prefix": n_pre,
        "l_continuation": l_cont,
        "contexts_per_split": contexts_per_split,
        "n_steps_6a": n_steps_6a,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": {
            lg: round(float(np.mean(vs)), 2) for lg, vs in needle_token_inflation.items()
        },
        "pooled_corpus": pooled_summary,
        "splits": split_results,
        "multilingual_needles": needle_summary,
    }


def format_stage0b_markdown(results: dict[str, dict], total_sec: float) -> str:
    lines = [
        "# Stage 0B — `8.0x` Out-of-Sample Comparison Report: Group 6A (`EntropyMux`) vs. Group 6B (`AttnKV-Wave`)",
        "",
        f"- **Total Wall-Clock Time:** `{total_sec:.1f}s` (frozen BF16 checkpoints)",
        "- **Strict `8.000x` Budget:** `256` prefix tokens $\\to$ strictly **`32` active Layer-0 slots (`6A`)** or **`32` stored KV/MLA vectors per layer (`6B`)**",
        "- **Zero Continuation Leakage:** Compressors process *only* the `256`-token prefix; evaluated strictly out-of-sample on unseen `128`-token continuations across `4` domains + `20` multilingual & exact-literal needle probes (`English`, `Persian`, `Arabic`, `Chinese`, `Spanish`, `Code`).",
        "",
    ]

    for m_key, m_res in results.items():
        lines += [
            "---",
            "",
            f"## Model: `{m_res['model_label']}` (`{m_res['elapsed_sec']:.1f}s`)",
            "",
            "**Measured Tokenizer Script Density (`chars / token` on Needle Contexts):** "
            + ", ".join(f"`{lg}`: `{cpt:.2f}`" for lg, cpt in m_res["chars_per_token_by_lang"].items()),
            "",
            "### A. Pooled Multi-Domain Continuation (`val_prose` + `val_math` + `val_code` + `val_mixed_switch`)",
            "",
            "| Arm (`32 / 256 = 8.0x`) | Unseen Cont `KL` *(nats, lower=better)* | Prefix Benefit Retained | All Top-1 Agree | **Digit (`0–9`)** Agree | **Negation** Agree | **Identifier** Agree |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for a_name, st in m_res["pooled_corpus"].items():
            d_s = f"`{st['top1_agree_numeric_pct']:.1f}%`" if st["top1_agree_numeric_pct"] is not None else "—"
            n_s = f"`{st['top1_agree_negation_pct']:.1f}%`" if st["top1_agree_negation_pct"] is not None else "—"
            i_s = f"`{st['top1_agree_identifier_pct']:.1f}%`" if st["top1_agree_identifier_pct"] is not None else "—"
            lines.append(
                f"| `{a_name}` | **`{st['kl_nats']:.4f}`** | `{st['prefix_benefit_retained_pct']:.1f}%` | "
                f"`{st['top1_agree_all_pct']:.1f}%` | {d_s} | {n_s} | {i_s} |"
            )

        lines += [
            "",
            "### B. Multilingual + Disaggregated Exact-Needle QA (`20` Contexts: `en`, `fa`, `ar`, `zh`, `es`, `code`)",
            "",
            "| Arm (`32 / 256 = 8.0x`) | Answer `KL` | Overall Answer Acc | Teacher Agree | **Digits (`0–9`)** | **Negations** | **Identifiers** | **Multilingual (`fa/ar/zh/es`)** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a_name, nd in m_res["multilingual_needles"].items():
            lines.append(
                f"| `{a_name}` | `{nd['answer_kl_nats']:.4f}` | **`{nd['overall_answer_tok_acc_pct']:.1f}%`** | "
                f"`{nd['teacher_argmax_agree_pct']:.1f}%` | **`{nd['numeric_acc_pct']:.1f}%`** | "
                f"**`{nd['negation_acc_pct']:.1f}%`** | **`{nd['identifier_acc_pct']:.1f}%`** | "
                f"**`{nd['multilingual_fact_acc_pct']:.1f}%`** |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0B — Group 6A (EntropyMux) vs Group 6B (AttnKV-Wave) 8x Comparison")
    parser.add_argument("--models", nargs="+", default=["olmoe", "deepseek"], choices=["olmoe", "deepseek"])
    parser.add_argument("--contexts-per-split", type=int, default=8)
    parser.add_argument("--steps-6a-olmoe", type=int, default=80)
    parser.add_argument("--steps-6a-deepseek", type=int, default=40)
    parser.add_argument("--lr-6a", type=float, default=0.08)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    results: dict[str, dict] = {}

    if "olmoe" in args.models:
        print("[Stage 0B] Loading frozen OLMoE-1B-7B-0924 (BF16, read-only)...", flush=True)
        olmoe_dir = SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924"
        olmoe = load_pretrained_olmoe(olmoe_dir, device="cuda", dtype=torch.bfloat16, prefetch_enabled=False)
        olmoe.eval()
        results["olmoe"] = evaluate_model_head2head(
            model_key="olmoe",
            model_label="OLMoE-1B-7B-0924 (6.9B, 16L, QK-Norm MHA MoE)",
            model=olmoe,
            forward_embeds_fn=run_olmoe_embeds,
            kv_cont_fn=run_olmoe_kv_compressed_continuation,
            data_dir=SSD_MOE_ROOT / "data" / "packed",
            tokenizer_path=olmoe_dir / "tokenizer.json",
            vocab_size=olmoe.cfg.vocab_size,
            contexts_per_split=args.contexts_per_split,
            n_steps_6a=args.steps_6a_olmoe,
            lr_6a=args.lr_6a,
        )
        del olmoe
        gc.collect()
        torch.cuda.empty_cache()

    if "deepseek" in args.models:
        print("[Stage 0B] Loading frozen DeepSeek-V2-Lite (15.7B BF16, RAM-streamed MLA MoE, read-only)...", flush=True)
        ds_dir = SSD_MOE_ROOT / "models" / "DeepSeek-V2-Lite"
        ds = load_pretrained_deepseek(
            ds_dir,
            device="cuda",
            dtype=torch.bfloat16,
            prefetch_enabled=False,
            stream_experts_from_ram=True,
        )
        ds.eval()
        results["deepseek"] = evaluate_model_head2head(
            model_key="deepseek",
            model_label="DeepSeek-V2-Lite (15.7B, 27L, 512-D MLA + YaRN + Shared Experts)",
            model=ds,
            forward_embeds_fn=run_deepseek_embeds,
            kv_cont_fn=run_deepseek_kv_compressed_continuation,
            data_dir=SSD_MOE_ROOT / "data" / "packed_deepseek",
            tokenizer_path=ds_dir / "tokenizer.json",
            vocab_size=ds.cfg.vocab_size,
            contexts_per_split=args.contexts_per_split,
            n_steps_6a=args.steps_6a_deepseek,
            lr_6a=args.lr_6a,
        )
        del ds
        gc.collect()
        torch.cuda.empty_cache()

    total_sec = perf_counter() - t_start
    json_path = OUT_DIR / "stage0b_report.json"
    md_path = OUT_DIR / "stage0b_report.md"
    json_path.write_text(
        json.dumps({"args": vars(args), "total_elapsed_sec": round(total_sec, 2), "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(format_stage0b_markdown(results, total_sec), encoding="utf-8")
    print(f"\n[Stage 0B Complete in {total_sec:.1f}s]\n  MD:   {md_path}\n  JSON: {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
