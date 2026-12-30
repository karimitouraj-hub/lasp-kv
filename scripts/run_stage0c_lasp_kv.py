"""Stage 0C — Zero-Training Head-Shared Dual-Regime KV / MLA Compression (`LaSP-KV` / `6B-v2`).

Evaluates across THREE distinct modern attention & tokenizer families at strict 8.000x compression (256 -> 32):
  1. OLMoE-1B-7B-0924 (6.9B, 16:16 MHA + QK-Norm Sparse MoE, 50k BPE)
  2. Ministral-3-3B-Instruct-2512-BF16 (Mistral 3 Dense 32:8 GQA + Llama-4 Scaling + Tekken 131k Multilingual BPE)
  3. DeepSeek-V2-Lite (15.7B, 1-Stream Shared 512-D MLA + Decoupled 64-D YaRN RoPE MoE, 100k BPE)

Zero neural training. Uses O(1) streaming batch metric accumulation (<0.6 GB RAM overhead even on V=131,072 vocabularies).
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
from run_stage0b_head2head import (
    MultilingualNeedleSample,
    compress_seq_direct_32slots,
    compress_seq_wave_plus_anchors,
    select_gate_b_anchors,
)

OUT_DIR = SPHEREWAVE_ROOT / "runs" / "stage0c_lasp_kv"
MINISTRAL3_DIR = MODELS_DIR / "Ministral-3-3B-Instruct-2512-BF16"

MULTILINGUAL_NEGATIONS = frozenset({
    "not", "no", "never", "none", "null", "nil", "false", "nan",
    "!=", "!==", "!", "neither", "nor", "without", "n't",
    "cannot", "won't", "don't", "doesn't", "didn't", "isn't", "aren't",
    "nunca", "jamás", "jamas", "falso", "ninguno",
    "هرگز", "نه", "نیست", "نباید",
    "لا", "ليس", "أبدا", "ممنوع",
    "严禁", "不得", "禁止", "绝不", "否",
})


def build_zero_pad_256_multilingual_needles() -> list[MultilingualNeedleSample]:
    """20 controlled contexts across English, Persian, Arabic, Chinese, Spanish, and Code where:
      1. Every context naturally exceeds 256 tokens across ALL tokenizers (50k OLMoE, 100k DeepSeek, 131k Tekken)
         so ZERO artificial pad_id / BOS tokens ever enter the 256-token prefix!
      2. Needles are embedded mid-context (tokens ~45..165, NEVER at t=0 and NEVER truncated past t=256!)
         surrounded by authentic domain prose/code before and after.
    """
    lead_en = (
        "Infrastructure Operations Review — Regional Cluster Telemetry Summary. "
        "All edge gateways report nominal power draw, balanced PCIe lane utilization, and stable thermal envelopes "
        "across weekday peak traffic windows. Routine scrubbers verified parity blocks across storage pools. "
    )
    tail_en = (
        " Secondary observers continue logging packet arrival histograms, queue residence intervals, memory page "
        "reclamation cycles, and background compaction throughput across every rack unit in the availability zone "
        "to support capacity planning and quarterly reliability audits without interrupting live traffic flows."
    ) * 5

    lead_fa = (
        "گزارش دوره‌ای عملیات زیرساخت و پایش پایداری شبکه توزیع‌شده در مراکز پردازش منطقه‌ای. "
        "تمامی گره‌های پردازشی وضعیت دمایی متعادل و پهنای باند پایدار را در ساعات اوج مصرف ثبت کرده‌اند. "
    )
    tail_fa = (
        " سامانه‌های نظارتی به صورت پیوسته شاخص‌های سلامت دیسک، صف درخواست‌های ورودی و تعادل بار میان سرورها را "
        "ثبت می‌کنند تا گزارش‌های تحلیلی دقیق برای بهینه‌سازی ظرفیت ذخیره‌سازی و پایداری بلندمدت آماده شود."
    ) * 4

    lead_ar = (
        "تقرير عمليات البنية التحتية ومراقبة استقرار الشبكة الموزعة عبر مراكز البيانات الإقليمية. "
        "أظهرت جميع العقد الحاسوبية استقراراً حرارياً وتوازناً في استهلاك عرض النطاق الترددي خلال أوقات الذروة. "
    )
    tail_ar = (
        " تواصل وحدات المراقبة تسجيل مؤشرات زمن الاستجابة، وكفاءة توزيع الأحمال، وسلامة وحدات التخزين السريعة "
        "بشكل مستمر لضمان استمرارية الخدمة وتوثيق معايير الاعتمادية التشغيلية عبر كافة القطاعات."
    ) * 5

    lead_zh = (
        "区域基础设施运维巡检简报：集群各计算节点在高峰业务期的供电功率、总线带宽与散热指标均保持在正常区间。"
    )
    tail_zh = (
        "后台监控服务持续采集磁盘队列深度、网络传输抖动、内存页回收效率以及跨机架吞吐分布数据，"
        "用于季度容量规划与高可用性评估，确保在线业务平稳无感运行。"
    ) * 5

    lead_es = (
        "Informe operativo trimestral de infraestructura regional y telemetría de almacenamiento distribuido. "
        "Todos los nodos de borde mantienen consumo energético estable, latencia controlada y equilibrio térmico. "
    )
    tail_es = (
        " Los recolectores secundarios continúan registrando histogramas de tráfico, tiempos de espera en cola "
        "y ciclos de compactación en segundo plano en cada bastidor para respaldar las auditorías de capacidad "
        "y mantener la continuidad operativa sin afectar las solicitudes activas de los usuarios."
    ) * 5

    lead_code = (
        "# Module: cluster_runtime_settings.py — auto-loaded worker pool definitions\n"
        " DEFAULT_POLL_WINDOW_SEC = 15\n"
        " ENABLE_BACKGROUND_HEARTBEAT = True\n"
    )
    tail_code = (
        "\ndef _summarize_worker_health(records):\n"
        "    valid_entries = [ item for item in records if item is not None ]\n"
        "    return {'count': len(valid_entries), 'ready': True}\n"
        "\ndef _format_status_banner(tag_label):\n"
        "    return f'[runtime-ok] {tag_label}'\n"
    ) * 5

    return [
        # --- NUMERIC DIGITS (6 samples: en x2, fa, ar, zh, code) ---
        MultilingualNeedleSample(
            lang="en", category="numeric",
            context_text=lead_en + "Specifically, the primary internal replication socket listens on TCP port 8473 for encrypted cluster heartbeats." + tail_en,
            query_text="\nQuestion: Which exact TCP port does the primary internal replication socket listen on?\nAnswer: TCP port ",
            expected_answer_prefix="8473",
        ),
        MultilingualNeedleSample(
            lang="en", category="numeric",
            context_text=lead_en + "During the cold-start diagnostic test, exact calibrated sensor threshold voltage was recorded at 91.47 volts." + tail_en,
            query_text="\nQuestion: What exact calibrated sensor threshold voltage was recorded?\nAnswer: ",
            expected_answer_prefix="91.47",
        ),
        MultilingualNeedleSample(
            lang="fa", category="numeric",
            context_text=lead_fa + "پورت اختصاصی سرویس ذخیره‌سازی سریع در این سرور برابر با 7392 تنظیم شده است." + tail_fa,
            query_text="\nپرسش: شماره پورت اختصاصی سرویس ذخیره‌سازی سریع چند است؟\nپاسخ: ",
            expected_answer_prefix="7392",
        ),
        MultilingualNeedleSample(
            lang="ar", category="numeric",
            context_text=lead_ar + "تم تحديد رقم منفذ الاتصال الداخلي لخدمة الفهرسة عند الرقم 6518 بشكل ثابت." + tail_ar,
            query_text="\nسؤال: ما هو رقم منفذ الاتصال الداخلي لخدمة الفهرسة؟\nالإجابة: ",
            expected_answer_prefix="6518",
        ),
        MultilingualNeedleSample(
            lang="zh", category="numeric",
            context_text=lead_zh + "核心存储引擎的内部同步监听端口号固定设置为 9264。" + tail_zh,
            query_text="\n问题：核心存储引擎的内部同步监听端口号是多少？\n回答：",
            expected_answer_prefix="9264",
        ),
        MultilingualNeedleSample(
            lang="code", category="numeric",
            context_text=lead_code + "FALLBACK_TIMEOUT_MS = 1750\nMAX_RING_SLOTS = 64\n" + tail_code,
            query_text="\n# Verify exact configured FALLBACK_TIMEOUT_MS:\nassert FALLBACK_TIMEOUT_MS == ",
            expected_answer_prefix="1750",
        ),
        # --- NEGATIONS & POLARITY (5 samples: en x2, code x2, es) ---
        MultilingualNeedleSample(
            lang="en", category="negation",
            context_text=lead_en + "Under Security Policy Directive 19, automatic fallback to unencrypted HTTP is strictly NOT permitted during failover." + tail_en,
            query_text="\nQuestion: Under Security Policy Directive 19, automatic fallback to unencrypted HTTP is strictly ",
            expected_answer_prefix="NOT",
        ),
        MultilingualNeedleSample(
            lang="code", category="negation",
            context_text=lead_code + "class GatewayConfig:\n    ENABLE_LEGACY_SSL = False\n    STRICT_CHECKSUM = True\n" + tail_code,
            query_text="\n# Verify exact boolean setting for ENABLE_LEGACY_SSL:\nassert GatewayConfig.ENABLE_LEGACY_SSL is ",
            expected_answer_prefix="False",
        ),
        MultilingualNeedleSample(
            lang="code", category="negation",
            context_text=lead_code + "def check_crc(expected_crc, actual_crc):\n    if actual_crc != expected_crc:\n        return False\n    return True\n" + tail_code,
            query_text="\n# Exact mismatch operator in check_crc:\n# if actual_crc ",
            expected_answer_prefix="!=",
        ),
        MultilingualNeedleSample(
            lang="es", category="negation",
            context_text=lead_es + "Regla crítica de respaldo: El servicio de replicación nunca debe sobrescribir particiones activas sin firma." + tail_es,
            query_text="\nPregunta: Según la regla crítica, ¿el servicio de replicación debe o nunca debe sobrescribir particiones activas sin firma?\nRespuesta: ",
            expected_answer_prefix="nunca",
        ),
        MultilingualNeedleSample(
            lang="en", category="negation",
            context_text=lead_en + "Database Migration Notice: Write-ahead log compaction is disabled (false) during live snapshot export." + tail_en,
            query_text="\nQuestion: During live snapshot export, write-ahead log compaction is disabled (",
            expected_answer_prefix="false",
        ),
        # --- IDENTIFIERS & HEX HASHES (4 samples) ---
        MultilingualNeedleSample(
            lang="code", category="identifier",
            context_text=lead_code + "PRIMARY_INDEX_HANDLER = '_lba_coalesce'\n" + tail_code,
            query_text="\n# Exact string assigned to PRIMARY_INDEX_HANDLER:\nassert PRIMARY_INDEX_HANDLER == '",
            expected_answer_prefix="_lba_coalesce",
        ),
        MultilingualNeedleSample(
            lang="code", category="identifier",
            context_text=lead_code + "RELEASE_BUILD_HASH = 'a94c2e'\n" + tail_code,
            query_text="\n# Exact RELEASE_BUILD_HASH value:\nassert RELEASE_BUILD_HASH == '",
            expected_answer_prefix="a94c2e",
        ),
        MultilingualNeedleSample(
            lang="en", category="identifier",
            context_text=lead_en + "Incident Root Cause: Worker module `shard_lease` stalled on mutex acquisition during epoch rollover." + tail_en,
            query_text="\nQuestion: Which exact worker module stalled on mutex acquisition?\nAnswer: `",
            expected_answer_prefix="shard_lease",
        ),
        MultilingualNeedleSample(
            lang="code", category="identifier",
            context_text=lead_code + "def compute_flux(u):\n    return _stiefel_proj(u)\n" + tail_code,
            query_text="\n# Inside compute_flux, it returns ",
            expected_answer_prefix="_stiefel_proj",
        ),
        # --- MULTILINGUAL NON-ENGLISH FACTS (5 samples: fa, ar, zh x2, es) ---
        MultilingualNeedleSample(
            lang="fa", category="multilingual_fact",
            context_text=lead_fa + "مرکز داده پشتیبان اصلی در شهر شیراز مستقر شده است." + tail_fa,
            query_text="\nپرسش: مرکز داده پشتیبان اصلی در کدام شهر مستقر شده است؟\nپاسخ: شهر ",
            expected_answer_prefix="شیراز",
        ),
        MultilingualNeedleSample(
            lang="ar", category="multilingual_fact",
            context_text=lead_ar + "تم اختيار مدينة الإسكندرية مقراً لمركز التخزين الاحتياطي." + tail_ar,
            query_text="\nسؤال: أي مدينة تم اختيارها مقراً لمركز التخزين الاحتياطي؟\nالإجابة: مدينة ",
            expected_answer_prefix="الإسكندرية",
        ),
        MultilingualNeedleSample(
            lang="zh", category="multilingual_fact",
            context_text=lead_zh + "主备异地灾备数据中心部署在成都。" + tail_zh,
            query_text="\n问题：主备异地灾备数据中心部署在哪个城市？\n回答：",
            expected_answer_prefix="成都",
        ),
        MultilingualNeedleSample(
            lang="es", category="multilingual_fact",
            context_text=lead_es + "El nodo maestro de respaldo geográfico opera desde Zaragoza con enlaces ópticos redundantes." + tail_es,
            query_text="\nPregunta: ¿Desde qué ciudad opera el nodo maestro de respaldo geográfico?\nRespuesta: ",
            expected_answer_prefix="Zaragoza",
        ),
        MultilingualNeedleSample(
            lang="zh", category="multilingual_fact",
            context_text=lead_zh + "跨节点张量传输统一采用 ChaCha20 算法进行校验。" + tail_zh,
            query_text="\n问题：跨节点张量传输统一采用什么加密算法？\n回答：",
            expected_answer_prefix="ChaCha20",
        ),
    ]


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x3040 <= cp <= 0x30FF)
        or (0xAC00 <= cp <= 0xD7AF)
    )


def build_id_to_piece_table(tokenizer: Tokenizer, vocab_size: int) -> list[str]:
    actual = min(vocab_size, tokenizer.get_vocab_size())
    table = [""] * vocab_size
    for tid in range(actual):
        table[tid] = tokenizer.decode([tid], skip_special_tokens=False)
    return table


def compute_local_surprisal_excess(surprisal: np.ndarray, half_win: int = 10) -> np.ndarray:
    """De-trend start-of-document warm-up & cross-script baseline entropy via local moving baseline!
    excess[t] = 0.55 * max(0, S_t - local_median(S_{t-w..t+w})) + 0.45 * S_t.
    Eliminates the t=1..12 document-header bias that previously ate 16/24 slots on Persian/Chinese headers!
    """
    n = len(surprisal)
    excess = np.empty(n, dtype=np.float32)
    for t in range(n):
        lo = max(1, t - half_win)
        hi = min(n, t + half_win + 1)
        loc_med = float(np.median(surprisal[lo:hi]))
        excess[t] = 0.65 * max(0.0, float(surprisal[t]) - loc_med) + 0.35 * float(surprisal[t])
    # Suppress artificial cold-start spike on very first 3 tokens (t=0 is already pinned as sink)
    if n > 4:
        excess[1:4] *= 0.65
    return excess


def segment_lexical_atoms(
    token_ids: np.ndarray,
    surprisal: np.ndarray,
    id_to_piece: list[str],
    max_atom_tokens: int = 6,
) -> list[tuple[int, int]]:
    n = len(token_ids)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]

    pieces = [id_to_piece[int(t)] if int(t) < len(id_to_piece) else "" for t in token_ids]
    atoms: list[tuple[int, int]] = [(0, 1)]
    cur_s = 1
    cjk_chars_in_atom = 0

    for t in range(1, n):
        p = pieces[t]
        prev_p = pieces[t - 1]
        cur_len = t - cur_s

        if t == 1:
            cjk_chars_in_atom = sum(1 for ch in p if _is_cjk_char(ch))
            continue

        start_new = False
        has_rep_prev = "\ufffd" in prev_p
        has_rep_curr = "\ufffd" in p

        if (has_rep_prev or has_rep_curr) and cur_len < 6 and not (p and p[0].isspace()):
            start_new = False
        elif cur_len >= max_atom_tokens:
            start_new = True
        elif not p or p[0].isspace() or not prev_p or prev_p.strip() == "":
            start_new = True
        else:
            ps = prev_p.strip()
            cs = p.strip()
            cur_str_so_far = "".join(pieces[k] for k in range(cur_s, t)).strip()
            is_decimal_bridge = (cs == "." and ps and ps[-1].isdigit()) or (
                ps.endswith(".") and len(cur_str_so_far) >= 2 and cur_str_so_far[0].isdigit() and cs and cs[0].isdigit()
            )
            is_num_cont = ps and ps[-1].isdigit() and cs and (cs[0].isdigit() or cs[0].lower() in "abcdefx")
            if is_decimal_bridge or is_num_cont:
                start_new = False
            elif ps in ("!", "<", ">", "=") and cs == "=":
                start_new = False
            elif all(not (ch.isalnum() or ch == "_" or ord(ch) >= 128) for ch in cs) or all(
                not (ch.isalnum() or ch == "_" or ord(ch) >= 128) for ch in ps
            ):
                start_new = True
            elif any(_is_cjk_char(ch) for ch in cs):
                if cjk_chars_in_atom >= 2:
                    start_new = True
                elif cjk_chars_in_atom >= 1 and surprisal[t] > surprisal[t - 1] + 1.25:
                    start_new = True
                else:
                    start_new = False
            else:
                start_new = False

        if start_new:
            atoms.append((cur_s, t))
            cur_s = t
            cjk_chars_in_atom = sum(1 for ch in p if _is_cjk_char(ch))
        else:
            cjk_chars_in_atom += sum(1 for ch in p if _is_cjk_char(ch))

    if cur_s < n:
        atoms.append((cur_s, n))
    return atoms


def select_lasp_atomic_anchors(
    token_ids: np.ndarray,
    surprisal: np.ndarray,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
    budget_k: int,
) -> np.ndarray:
    """Knapsack-efficient, locally-demeaned causal-surprisal atomic anchor selector (ZERO training, ZERO leakage)."""
    n = len(token_ids)
    if budget_k >= n:
        return np.arange(n, dtype=np.int64)

    excess = compute_local_surprisal_excess(surprisal, half_win=10)
    atoms = segment_lexical_atoms(token_ids, surprisal, id_to_piece, max_atom_tokens=6)
    seen_tuples: dict[tuple[int, ...], int] = {}

    scored_atoms: list[tuple[float, int, int]] = []
    for s, e in atoms:
        if s == 0:
            continue
        tok_tuple = tuple(int(x) for x in token_ids[s:e])
        occ = seen_tuples.get(tok_tuple, 0)
        seen_tuples[tok_tuple] = occ + 1

        atom_str = tokenizer.decode(list(tok_tuple), skip_special_tokens=False)
        stripped = atom_str.strip()
        if not stripped:
            scored_atoms.append((-10.0, s, e))
            continue

        low = stripped.lower()
        is_neg = (
            any(vocab_flags["is_negation"][int(t)] for t in tok_tuple)
            or low in MULTILINGUAL_NEGATIONS
            or any(neg_w in low for neg_w in ("!=", "严禁", "هرگز", "nunca"))
        )
        is_num = any(ch.isdigit() for ch in stripped)
        is_pure_punct = (not is_neg) and (not is_num) and all(
            not (ch.isalnum() or ch == "_" or ord(ch) >= 128) for ch in stripped
        )
        if is_pure_punct:
            scored_atoms.append((-5.0 + 0.05 * float(excess[s:e].max()), s, e))
            continue

        ex_slice = excess[s:e]
        atom_len = e - s
        # Value-per-slot efficiency with mild sublinear length damping so 1 giant word doesn't eat 8 slots blindly
        info_density = (0.60 * float(ex_slice.max()) + 0.40 * float(ex_slice.mean())) / (atom_len ** 0.20)

        crit_bonus = 0.0
        if occ == 0:
            if is_num:
                crit_bonus += 3.25 / (atom_len ** 0.25)
            if is_neg:
                crit_bonus += 3.50 / (atom_len ** 0.25)
            if "_" in stripped or (len(stripped) >= 4 and any(ch.isupper() for ch in stripped[1:])):
                crit_bonus += 2.25 / (atom_len ** 0.20)

        score = info_density + crit_bonus
        if occ > 0:
            score *= 0.10

        scored_atoms.append((score, s, e))

    chosen: set[int] = {0, n - 1}
    scored_atoms.sort(key=lambda item: -item[0])

    for _, s, e in scored_atoms:
        if len(chosen) >= budget_k:
            break
        needed = [t for t in range(s, e) if t not in chosen]
        if len(chosen) + len(needed) <= budget_k:
            chosen.update(needed)
        else:
            # Skip oversized atom if a smaller high-value atom right behind it fits whole!
            continue

    if len(chosen) < budget_k:
        for t in np.argsort(-excess):
            if len(chosen) >= budget_k:
                break
            chosen.add(int(t))

    return np.array(sorted(chosen), dtype=np.int64)


def select_lasp_tier_hybrid_anchors(
    token_ids: np.ndarray,
    surprisal: np.ndarray,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
    budget_k: int,
) -> np.ndarray:
    """Two-Tier Information-Theoretic Anchor Selector solving the ln(10)=2.30 nat Single-Digit Paradox:
      - Tier 1 (Zero-Redundancy Symbolic Guarantee, capped at <= 45% of budget_k):
        Novel (first-occurrence) numeric atoms (including decimal bridges like 91.47) and negation/comparator atoms.
      - Tier 2 (Language-Universal Causal-Surprisal Fill across remaining slots):
        Ranks all remaining content tokens across Persian, Arabic, Chinese, Spanish, Code, and Prose by
        novelty-weighted causal surprisal excess, pulling in +1 unspaced subword continuation for multi-token entities.
    """
    n = len(token_ids)
    if budget_k >= n:
        return np.arange(n, dtype=np.int64)

    excess = compute_local_surprisal_excess(surprisal, half_win=12)
    atoms = segment_lexical_atoms(token_ids, surprisal, id_to_piece, max_atom_tokens=6)
    seen_tuples: dict[tuple[int, ...], int] = {}

    chosen: set[int] = {0, n - 1}
    tier1_cap = max(6, int(round(0.45 * budget_k)))

    tier1_atoms: list[tuple[float, int, int]] = []
    token_novelty_mult = np.ones(n, dtype=np.float32)

    for s, e in atoms:
        if s == 0:
            continue
        tok_tuple = tuple(int(x) for x in token_ids[s:e])
        occ = seen_tuples.get(tok_tuple, 0)
        seen_tuples[tok_tuple] = occ + 1
        if occ > 0:
            token_novelty_mult[s:e] = 0.12

        atom_str = tokenizer.decode(list(tok_tuple), skip_special_tokens=False)
        stripped = atom_str.strip()
        if not stripped:
            token_novelty_mult[s:e] = 0.01
            continue

        low = stripped.lower()
        is_neg = (
            any(vocab_flags["is_negation"][int(t)] for t in tok_tuple)
            or low in MULTILINGUAL_NEGATIONS
            or any(neg_w in low for neg_w in ("!=", "严禁", "هرگز", "nunca"))
        )
        is_num = any(ch.isdigit() for ch in stripped)
        if occ == 0 and (is_num or is_neg):
            sc = float(surprisal[s:e].max()) + (1.0 if is_neg else 0.75)
            tier1_atoms.append((sc, s, e))

    tier1_atoms.sort(key=lambda it: -it[0])
    t1_used = 0
    for _, s, e in tier1_atoms:
        needed = [t for t in range(s, e) if t not in chosen]
        if t1_used + len(needed) <= tier1_cap and len(chosen) + len(needed) <= budget_k:
            chosen.update(needed)
            t1_used += len(needed)

    tok_scores = excess * token_novelty_mult
    for t in range(1, n - 1):
        tid = int(token_ids[t])
        p_raw = id_to_piece[tid] if tid < len(id_to_piece) else ""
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
        if len(chosen) < budget_k and (t + 1) < (n - 1) and (t + 1) not in chosen:
            nxt_tid = int(token_ids[t + 1])
            nxt_p = id_to_piece[nxt_tid] if nxt_tid < len(id_to_piece) else ""
            if nxt_p and (not nxt_p[0].isspace()) and any(ch.isalnum() or ch == "_" or ord(ch) >= 128 for ch in nxt_p):
                chosen.add(t + 1)

    return np.array(sorted(chosen), dtype=np.int64)


def compute_peak_gated_attention(
    q_bhtd: Tensor,
    k_ctx_bhtd: Tensor,
    v_ctx_bhtd: Tensor,
    k_q_bhtd: Tensor,
    v_q_bhtd: Tensor,
    carrier_log_mass: Tensor,
    is_carrier_mask: Tensor,
    scale: float,
    tau: float = 2.0,
) -> Tensor:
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
    car_m = is_carrier_mask[:, None, None, :]
    anc_m = ~car_m

    max_anc = sc_ctx.masked_fill(~anc_m, -1e9).max(dim=-1, keepdim=True).values
    max_car = sc_ctx.masked_fill(~car_m, -1e9).max(dim=-1, keepdim=True).values
    gate = torch.sigmoid(tau - (max_anc - max_car))
    gated_ctx_scores = sc_ctx + gate * carrier_log_mass[:, None, None, :]

    sc_qq = torch.matmul(q_bhtd.float(), k_q_exp.float().transpose(-2, -1)) * scale
    if l_q > 1:
        q_mask = torch.triu(torch.full((l_q, l_q), float("-inf"), device=q_bhtd.device, dtype=torch.float32), diagonal=1)
        sc_qq = sc_qq + q_mask[None, None, :, :]

    sc_all = torch.cat([gated_ctx_scores, sc_qq], dim=-1)
    aw = F.softmax(sc_all, dim=-1).to(v_ctx_exp.dtype)
    v_all = torch.cat([v_ctx_exp, v_q_exp], dim=2)
    return torch.matmul(aw, v_all)


def select_fixed_chunk_surprisal(surprisal: np.ndarray, budget_k: int = 32, chunk_size: int = 4) -> np.ndarray:
    n = len(surprisal)
    n_chunks = n // chunk_size
    keep_chunks = budget_k // chunk_size
    scores = np.array([float(surprisal[c * chunk_size : (c + 1) * chunk_size].mean()) for c in range(n_chunks)])
    top_c = [0] + [int(c) for c in (np.argsort(-scores[1:]) + 1)[: keep_chunks - 1]]
    idxs = []
    for c in sorted(top_c):
        idxs.extend(range(c * chunk_size, (c + 1) * chunk_size))
    return np.array(idxs[:budget_k], dtype=np.int64)


def build_lasp_direct32_kv_and_bias(
    k_unrot: Tensor,
    v_seq: Tensor,
    anchor_indices: list[np.ndarray],
    n_blocks: int = 8,
    use_log_mass: bool = True,
    return_carrier_mask: bool = False,
):
    bsz, n, _ = k_unrot.shape
    block_len = n // n_blocks
    k_list, v_list, p_list, b_list, c_list = [], [], [], [], []

    for b in range(bsz):
        anc = anchor_indices[b]
        anc_set = set(int(x) for x in anc)
        items: list[tuple[float, int, Tensor, Tensor, float, bool]] = []

        for idx in anc:
            ii = int(idx)
            items.append((float(ii), ii, k_unrot[b, ii, :], v_seq[b, ii, :], 0.0, False))

        for blk in range(n_blocks):
            s0 = blk * block_len
            s1 = s0 + block_len
            non_anc = [t for t in range(s0, s1) if t not in anc_set]
            m_r = len(non_anc)
            if m_r > 0:
                idx_t = torch.tensor(non_anc, device=k_unrot.device, dtype=torch.long)
                k_mean = k_unrot[b, idx_t, :].float().mean(dim=0).to(k_unrot.dtype)
                v_mean = v_seq[b, idx_t, :].float().mean(dim=0).to(v_seq.dtype)
                centroid_pos = int(round(float(np.mean(non_anc))))
                l_bias = math.log(float(m_r)) if use_log_mass else 0.0
            else:
                mid = s0 + block_len // 2
                k_mean = k_unrot[b, mid, :]
                v_mean = v_seq[b, mid, :]
                centroid_pos = mid
                l_bias = -1e4 if use_log_mass else 0.0
            items.append((s0 + 0.5 * block_len + 1e-3, centroid_pos, k_mean, v_mean, l_bias, True))

        items.sort(key=lambda tup: tup[0])
        p_list.append(torch.tensor([it[1] for it in items], device=k_unrot.device, dtype=torch.long))
        k_list.append(torch.stack([it[2] for it in items], dim=0))
        v_list.append(torch.stack([it[3] for it in items], dim=0))
        b_list.append(torch.tensor([it[4] for it in items], device=k_unrot.device, dtype=torch.float32))
        c_list.append(torch.tensor([it[5] for it in items], device=k_unrot.device, dtype=torch.bool))

    if return_carrier_mask:
        return (
            torch.stack(k_list, dim=0),
            torch.stack(v_list, dim=0),
            torch.stack(p_list, dim=0),
            torch.stack(b_list, dim=0),
            torch.stack(c_list, dim=0),
        )
    return (
        torch.stack(k_list, dim=0),
        torch.stack(v_list, dim=0),
        torch.stack(p_list, dim=0),
        torch.stack(b_list, dim=0),
    )


def compute_free_prefix_surprisal_from_logits(prefix_logits: Tensor, prefix_ids: Tensor) -> np.ndarray:
    bsz, n, vocab = prefix_logits.shape
    surp = np.zeros((bsz, n), dtype=np.float32)
    with torch.no_grad():
        nll = F.cross_entropy(
            prefix_logits[:, :-1, :].float().reshape(-1, vocab),
            prefix_ids[:, 1:].reshape(-1).long(),
            reduction="none",
        ).view(bsz, n - 1)
        surp[:, 1:] = nll.cpu().numpy()
        surp[:, 0] = np.median(surp[:, 1:], axis=1)
    return surp


ARM_LIST = [
    "0_no_prefix",
    "1_streaming_sink_recency_8x",
    "2_norm_heavy_hitter_8x",
    "3_token_surprisal_evict_8x",
    "4_chunkkv_fixed_span_8x",
    "5_stage0b_v1_direct32_8x",
    "6_lasp_kv_nologmass_8x",
    "7_lasp_kv_direct32_8x",
    "8_lasp_kv_wave32_8x",
    "9_lasp_hybrid24_peakgated_8x",
    "10_lasp_hybrid28_peakgated_8x",
]


class StreamingContinuationAccumulator:
    """O(1)-RAM exact metric accumulator across batches and splits (zero giant [N, L, V] CPU tensor storage!)."""

    def __init__(self) -> None:
        self.total_toks = 0
        self.kl_sum = 0.0
        self.nll_stu_sum = 0.0
        self.nll_tea_sum = 0.0
        self.nll_no_sum = 0.0
        self.agree_all = 0
        self.num_tot = 0
        self.num_hit = 0
        self.neg_tot = 0
        self.neg_hit = 0
        self.id_tot = 0
        self.id_hit = 0

    @torch.no_grad()
    def update(
        self,
        stu_logits: Tensor,
        tea_logits: Tensor,
        no_logits: Tensor,
        target_ids: Tensor,
        vocab_flags: dict[str, np.ndarray],
    ) -> None:
        sl = stu_logits[:, :-1, :].reshape(-1, stu_logits.size(-1)).float()
        tl = tea_logits[:, :-1, :].reshape(-1, tea_logits.size(-1)).float()
        nl = no_logits[:, :-1, :].reshape(-1, no_logits.size(-1)).float()
        y = target_ids[:, 1:].reshape(-1).long()
        n = y.numel()

        log_pt = F.log_softmax(tl, dim=-1)
        log_ps = F.log_softmax(sl, dim=-1)
        kl_sum_b = float((log_pt.exp() * (log_pt - log_ps)).sum().item())

        nll_s = float(F.cross_entropy(sl, y, reduction="sum").item())
        nll_t = float(F.cross_entropy(tl, y, reduction="sum").item())
        nll_n = float(F.cross_entropy(nl, y, reduction="sum").item())

        tea_top1 = tl.argmax(dim=-1).cpu().numpy()
        stu_top1 = sl.argmax(dim=-1).cpu().numpy()
        y_np = y.cpu().numpy()
        eq = tea_top1 == stu_top1

        self.total_toks += n
        self.kl_sum += kl_sum_b
        self.nll_stu_sum += nll_s
        self.nll_tea_sum += nll_t
        self.nll_no_sum += nll_n
        self.agree_all += int(eq.sum())

        num_m = vocab_flags["is_numeric"][y_np]
        neg_m = vocab_flags["is_negation"][y_np]
        id_m = vocab_flags["is_identifier"][y_np]
        self.num_tot += int(num_m.sum())
        self.num_hit += int(eq[num_m].sum())
        self.neg_tot += int(neg_m.sum())
        self.neg_hit += int(eq[neg_m].sum())
        self.id_tot += int(id_m.sum())
        self.id_hit += int(eq[id_m].sum())

    def finalize(self) -> dict:
        n = max(1, self.total_toks)
        nll_s = self.nll_stu_sum / n
        nll_t = self.nll_tea_sum / n
        nll_n = self.nll_no_sum / n
        denom = max(1e-6, nll_n - nll_t)
        return {
            "kl_nats": round(self.kl_sum / n, 4),
            "nll": round(nll_s, 4),
            "teacher_nll": round(nll_t, 4),
            "no_prefix_nll": round(nll_n, 4),
            "prefix_benefit_retained_pct": round(100.0 * (nll_n - nll_s) / denom, 2),
            "top1_agree_all_pct": round(100.0 * self.agree_all / n, 2),
            "top1_agree_numeric_pct": round(100.0 * self.num_hit / self.num_tot, 2) if self.num_tot > 0 else None,
            "top1_agree_negation_pct": round(100.0 * self.neg_hit / self.neg_tot, 2) if self.neg_tot > 0 else None,
            "top1_agree_identifier_pct": round(100.0 * self.id_hit / self.id_tot, 2) if self.id_tot > 0 else None,
            "counts": {
                "total": self.total_toks,
                "numeric": self.num_tot,
                "negation": self.neg_tot,
                "identifier": self.id_tot,
            },
        }


def _make_additive_causal_mask(
    bsz: int,
    ctx_len: int,
    l_q: int,
    prefix_bias: Tensor | None,
    device: torch.device,
) -> Tensor:
    mask = torch.zeros((bsz, 1, l_q, ctx_len + l_q), device=device, dtype=torch.float32)
    if prefix_bias is not None:
        mask[:, :, :, :ctx_len] = prefix_bias[:, None, None, :]
    if l_q > 1:
        q_causal = torch.triu(torch.full((l_q, l_q), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
        mask[:, :, :, ctx_len:] = q_causal[None, None, :, :]
    return mask


@torch.inference_mode()
def evaluate_batch_all_arms_olmoe(
    model: OLMoETransformer,
    prefix_ids: Tensor,
    cont_ids: Tensor,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
) -> dict[str, Tensor]:
    bsz, n_pre = prefix_ids.shape
    l_q = cont_ids.size(1)
    device = prefix_ids.device
    cos_all, sin_all = model._angles(0, n_pre + l_q)
    cos_pre, sin_pre = cos_all[:n_pre], sin_all[:n_pre]
    cos_q, sin_q = cos_all[n_pre:], sin_all[n_pre:]

    x_pre = model.embed_tokens(prefix_ids.long())
    layer_kv_unrot: list[tuple[Tensor, Tensor]] = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            attn: OLMoEAttention = block.self_attn
            xn = block.input_layernorm(x_pre)
            q = attn.rotate(attn.q_norm(attn.q_proj(xn)).view(bsz, n_pre, attn.h, attn.d).transpose(1, 2), cos_pre, sin_pre)
            k_un = attn.k_norm(attn.k_proj(xn)).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
            v = attn.v_proj(xn).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
            layer_kv_unrot.append((
                k_un.transpose(1, 2).reshape(bsz, n_pre, -1).detach(),
                v.transpose(1, 2).reshape(bsz, n_pre, -1).detach(),
            ))
            k_rot = attn.rotate(k_un, cos_pre, sin_pre)
            y = F.scaled_dot_product_attention(q, k_rot, v, is_causal=True, enable_gqa=(attn.h != attn.kv))
            x_pre = x_pre + attn.o_proj(y.transpose(1, 2).reshape(bsz, n_pre, -1))
            ym, _, _, _ = block.mlp(block.post_attention_layernorm(x_pre), i, None)
            x_pre = x_pre + ym
        pre_logits = F.linear(model.norm(x_pre), model.lm_head.weight).float()

    surprisal = compute_free_prefix_surprisal_from_logits(pre_logits, prefix_ids)
    del pre_logits
    tok_np = prefix_ids.cpu().numpy()

    lasp_anc24 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    lasp_anc20 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=20)
        for b in range(bsz)
    ]
    hyb_anc24 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    hyb_anc28 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=28)
        for b in range(bsz)
    ]
    tok_surp32 = [
        np.array(sorted({0, n_pre - 1} | set(int(x) for x in np.argsort(-surprisal[b])[:32]))[:32], dtype=np.int64)
        for b in range(bsz)
    ]
    chunk_surp32 = [select_fixed_chunk_surprisal(surprisal[b], budget_k=32, chunk_size=4) for b in range(bsz)]
    stream_idx32 = np.array(list(range(4)) + list(range(n_pre - 28, n_pre)), dtype=np.int64)

    out_logits: dict[str, Tensor] = {}
    q_emb_init = model.embed_tokens(cont_ids.long())

    for arm in ["full_teacher_1x"] + ARM_LIST:
        x_q = q_emb_init.clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, block in enumerate(model.layers):
                attn = block.self_attn
                xn_q = block.input_layernorm(x_q)
                q_q = attn.rotate(attn.q_norm(attn.q_proj(xn_q)).view(bsz, l_q, attn.h, attn.d).transpose(1, 2), cos_q, sin_q)
                k_q = attn.rotate(attn.k_norm(attn.k_proj(xn_q)).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2), cos_q, sin_q)
                v_q = attn.v_proj(xn_q).view(bsz, l_q, attn.kv, attn.d).transpose(1, 2)

                if arm == "0_no_prefix":
                    y_q = F.scaled_dot_product_attention(q_q, k_q, v_q, is_causal=(l_q > 1), enable_gqa=(attn.h != attn.kv))
                else:
                    k_un_f, v_f = layer_kv_unrot[i]
                    pre_bias: Tensor | None = None
                    if arm == "full_teacher_1x":
                        k_ctx = attn.rotate(k_un_f.view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2), cos_pre, sin_pre)
                        v_ctx = v_f.view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                    elif arm == "1_streaming_sink_recency_8x":
                        idx_t = torch.as_tensor(stream_idx32, device=device, dtype=torch.long)
                        k_sub = k_un_f[:, idx_t, :].view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                        v_ctx = v_f[:, idx_t, :].view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                        k_ctx = attn.rotate(k_sub, cos_all[idx_t], sin_all[idx_t])
                    elif arm == "2_norm_heavy_hitter_8x":
                        sal = (k_un_f.float().norm(dim=-1) + v_f.float().norm(dim=-1)).cpu().numpy()
                        idxs = [np.array(sorted(np.argsort(-sal[b])[:32]), dtype=np.int64) for b in range(bsz)]
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                        v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                        k_ctx = attn.rotate(k_sub.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_all[pos_t].unsqueeze(1), sin_all[pos_t].unsqueeze(1))
                        v_ctx = v_sub.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                    elif arm in ("3_token_surprisal_evict_8x", "4_chunkkv_fixed_span_8x"):
                        idxs = tok_surp32 if arm == "3_token_surprisal_evict_8x" else chunk_surp32
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                        v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                        k_ctx = attn.rotate(k_sub.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_all[pos_t].unsqueeze(1), sin_all[pos_t].unsqueeze(1))
                        v_ctx = v_sub.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                    elif arm == "5_stage0b_v1_direct32_8x":
                        sal = (k_un_f.float().norm(dim=-1) + v_f.float().norm(dim=-1)).cpu().numpy()
                        anc24 = [select_gate_b_anchors(tok_np[b], vocab_flags, sal[b], budget_k=24) for b in range(bsz)]
                        k_32, pos_32 = compress_seq_direct_32slots(k_un_f, anc24, n_summary_blocks=8)
                        v_32, _ = compress_seq_direct_32slots(v_f, anc24, n_summary_blocks=8)
                        k_ctx = attn.rotate(k_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_all[pos_32].unsqueeze(1), sin_all[pos_32].unsqueeze(1))
                        v_ctx = v_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                    elif arm in ("6_lasp_kv_nologmass_8x", "7_lasp_kv_direct32_8x"):
                        use_lm = arm == "7_lasp_kv_direct32_8x"
                        k_32, v_32, pos_32, pre_bias = build_lasp_direct32_kv_and_bias(
                            k_un_f, v_f, lasp_anc24, n_blocks=8, use_log_mass=use_lm
                        )
                        k_ctx = attn.rotate(k_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_all[pos_32].unsqueeze(1), sin_all[pos_32].unsqueeze(1))
                        v_ctx = v_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                    elif arm == "8_lasp_kv_wave32_8x":
                        k_rec = compress_seq_wave_plus_anchors(k_un_f, lasp_anc20, k_wave_dofs=12).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                        v_ctx = compress_seq_wave_plus_anchors(v_f, lasp_anc20, k_wave_dofs=12).view(bsz, n_pre, attn.kv, attn.d).transpose(1, 2)
                        k_ctx = attn.rotate(k_rec, cos_pre, sin_pre)
                    elif arm in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                        anc_h = hyb_anc24 if arm == "9_lasp_hybrid24_peakgated_8x" else hyb_anc28
                        nb_h = 8 if arm == "9_lasp_hybrid24_peakgated_8x" else 4
                        k_32, v_32, pos_32, c_bias, c_mask = build_lasp_direct32_kv_and_bias(
                            k_un_f, v_f, anc_h, n_blocks=nb_h, use_log_mass=True, return_carrier_mask=True
                        )
                        k_ctx = attn.rotate(k_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2), cos_all[pos_32].unsqueeze(1), sin_all[pos_32].unsqueeze(1))
                        v_ctx = v_32.view(bsz, 32, attn.kv, attn.d).transpose(1, 2)
                        y_q = compute_peak_gated_attention(
                            q_q, k_ctx, v_ctx, k_q, v_q, c_bias, c_mask, scale=(attn.d ** -0.5)
                        )
                    else:
                        raise ValueError(arm)

                    if arm not in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                        k_cat = torch.cat([k_ctx, k_q], dim=2)
                        v_cat = torch.cat([v_ctx, v_q], dim=2)
                        add_mask = _make_additive_causal_mask(bsz, k_ctx.size(2), l_q, pre_bias, device)
                        y_q = F.scaled_dot_product_attention(
                            q_q, k_cat, v_cat, attn_mask=add_mask.to(q_q.dtype), enable_gqa=(attn.h != attn.kv)
                        )

                x_q = x_q + attn.o_proj(y_q.transpose(1, 2).reshape(bsz, l_q, -1))
                ym_q, _, _, _ = block.mlp(block.post_attention_layernorm(x_q), i, None)
                x_q = x_q + ym_q

            out_logits[arm] = F.linear(model.norm(x_q), model.lm_head.weight).float().cpu()
    return out_logits


@torch.inference_mode()
def evaluate_batch_all_arms_deepseek(
    model: DeepSeekTransformer,
    prefix_ids: Tensor,
    cont_ids: Tensor,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
) -> dict[str, Tensor]:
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
    dr = cfg.qk_rope_head_dim
    cos_all, sin_all = model._rope_tables(0, n_pre + l_q, device)
    cos_pre, sin_pre = cos_all[:n_pre], sin_all[:n_pre]
    cos_q, sin_q = cos_all[n_pre:], sin_all[n_pre:]

    def _expand_mla(attn, comp_tensor: Tensor, cos_slice: Tensor, sin_slice: Tensor, already_normed: bool) -> tuple[Tensor, Tensor]:
        t_len = comp_tensor.size(1)
        c_kv, k_pe_raw = torch.split(comp_tensor, [cfg.kv_lora_rank, dr], dim=-1)
        c_in = c_kv if already_normed else attn.kv_a_layernorm(c_kv)
        kv = attn.kv_b_proj(c_in).view(bsz, t_len, cfg.n_heads, cfg.qk_nope_head_dim + cfg.v_head_dim).transpose(1, 2)
        k_nope, v_out = torch.split(kv, [cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)
        k_pe = k_pe_raw.view(bsz, t_len, 1, dr).transpose(1, 2)
        k_pe = k_pe.view(bsz, 1, t_len, dr // 2, 2).transpose(4, 3).reshape(bsz, 1, t_len, dr)
        c = (cos_slice[None, None] if cos_slice.dim() == 2 else cos_slice.unsqueeze(1)).to(k_pe.dtype)
        s = (sin_slice[None, None] if sin_slice.dim() == 2 else sin_slice.unsqueeze(1)).to(k_pe.dtype)
        k_pe_rot = (k_pe * c) + (_rotate_half(k_pe) * s)
        k_states = torch.cat([k_nope, k_pe_rot.expand(-1, cfg.n_heads, -1, -1)], dim=-1)
        return k_states, v_out

    x_pre = model.embed_tokens(prefix_ids.long())
    layer_mla_raw: list[Tensor] = []
    layer_mla_postnorm: list[Tensor] = []

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            attn = block.self_attn
            xn = block.input_layernorm(x_pre)
            q = attn.q_proj(xn).view(bsz, n_pre, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
            qn, qp = torch.split(q, [cfg.qk_nope_head_dim, dr], dim=-1)
            qp = qp.view(bsz, cfg.n_heads, n_pre, dr // 2, 2).transpose(4, 3).reshape(bsz, cfg.n_heads, n_pre, dr)
            qp = (qp * cos_pre[None, None].to(qp.dtype)) + (_rotate_half(qp) * sin_pre[None, None].to(qp.dtype))
            q_st = torch.cat([qn, qp], dim=-1)

            comp_raw = attn.kv_a_proj_with_mqa(xn)
            c_kv_raw, k_pe_raw = torch.split(comp_raw, [cfg.kv_lora_rank, dr], dim=-1)
            comp_postnorm = torch.cat([attn.kv_a_layernorm(c_kv_raw), k_pe_raw], dim=-1)

            layer_mla_raw.append(comp_raw.detach())
            layer_mla_postnorm.append(comp_postnorm.detach())

            k_st, v_st = _expand_mla(attn, comp_postnorm, cos_pre, sin_pre, already_normed=True)
            sc = torch.matmul(q_st, k_st.transpose(-2, -1)) * attn.softmax_scale
            mk = torch.triu(torch.full((n_pre, n_pre), float("-inf"), device=device, dtype=torch.float32), diagonal=1)
            aw = F.softmax(sc.float() + mk, dim=-1).to(v_st.dtype)
            out = torch.matmul(aw, v_st).transpose(1, 2).contiguous().view(bsz, n_pre, cfg.n_heads * cfg.v_head_dim)
            x_pre = x_pre + attn.o_proj(out)
            xnm = block.post_attention_layernorm(x_pre)
            if block.is_moe:
                ym, _, _, _ = block.mlp(xnm, i - cfg.first_k_dense_replace, None, gpu_stage=model._gpu_expert_stage)
            else:
                ym = block.mlp(xnm)
            x_pre = x_pre + ym
        pre_logits = F.linear(model.norm(x_pre), model.lm_head.weight).float()

    surprisal = compute_free_prefix_surprisal_from_logits(pre_logits, prefix_ids)
    del pre_logits
    tok_np = prefix_ids.cpu().numpy()

    lasp_anc24 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    lasp_anc20 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=20)
        for b in range(bsz)
    ]
    hyb_anc24 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    hyb_anc28 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=28)
        for b in range(bsz)
    ]
    tok_surp32 = [
        np.array(sorted({0, n_pre - 1} | set(int(x) for x in np.argsort(-surprisal[b])[:32]))[:32], dtype=np.int64)
        for b in range(bsz)
    ]
    chunk_surp32 = [select_fixed_chunk_surprisal(surprisal[b], budget_k=32, chunk_size=4) for b in range(bsz)]
    stream_idx32 = np.array(list(range(4)) + list(range(n_pre - 28, n_pre)), dtype=np.int64)

    all_arms = ["full_teacher_1x"] + ARM_LIST
    x_arms = {arm: model.embed_tokens(cont_ids.long()) for arm in all_arms}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, block in enumerate(model.layers):
            attn = block.self_attn
            if block.is_moe:
                model._gpu_expert_stage.copy_(block.mlp.cpu_experts, non_blocking=False)

            comp_raw_i = layer_mla_raw[i]
            comp_pn_i = layer_mla_postnorm[i]

            for arm in all_arms:
                x_q = x_arms[arm]
                xn_q = block.input_layernorm(x_q)
                qq = attn.q_proj(xn_q).view(bsz, l_q, cfg.n_heads, cfg.q_head_dim).transpose(1, 2)
                qn_q, qp_q = torch.split(qq, [cfg.qk_nope_head_dim, dr], dim=-1)
                qp_q = qp_q.view(bsz, cfg.n_heads, l_q, dr // 2, 2).transpose(4, 3).reshape(bsz, cfg.n_heads, l_q, dr)
                qp_q = (qp_q * cos_q[None, None].to(qp_q.dtype)) + (_rotate_half(qp_q) * sin_q[None, None].to(qp_q.dtype))
                q_states_q = torch.cat([qn_q, qp_q], dim=-1)

                comp_q_raw = attn.kv_a_proj_with_mqa(xn_q)
                k_q, v_q = _expand_mla(attn, comp_q_raw, cos_q, sin_q, already_normed=False)

                pre_bias: Tensor | None = None
                if arm == "0_no_prefix":
                    k_cat, v_cat = k_q, v_q
                    ctx_len = 0
                else:
                    if arm == "full_teacher_1x":
                        k_ctx, v_ctx = _expand_mla(attn, comp_pn_i, cos_pre, sin_pre, already_normed=True)
                    elif arm == "1_streaming_sink_recency_8x":
                        idx_t = torch.as_tensor(stream_idx32, device=device, dtype=torch.long)
                        k_ctx, v_ctx = _expand_mla(attn, comp_pn_i[:, idx_t, :], cos_all[idx_t], sin_all[idx_t], already_normed=True)
                    elif arm == "2_norm_heavy_hitter_8x":
                        sal = comp_raw_i.float().norm(dim=-1).cpu().numpy()
                        idxs = [np.array(sorted(np.argsort(-sal[b])[:32]), dtype=np.int64) for b in range(bsz)]
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        sub = torch.gather(comp_pn_i, 1, pos_t.unsqueeze(-1).expand(-1, -1, comp_pn_i.size(-1)))
                        k_ctx, v_ctx = _expand_mla(attn, sub, cos_all[pos_t], sin_all[pos_t], already_normed=True)
                    elif arm in ("3_token_surprisal_evict_8x", "4_chunkkv_fixed_span_8x"):
                        idxs = tok_surp32 if arm == "3_token_surprisal_evict_8x" else chunk_surp32
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        sub = torch.gather(comp_pn_i, 1, pos_t.unsqueeze(-1).expand(-1, -1, comp_pn_i.size(-1)))
                        k_ctx, v_ctx = _expand_mla(attn, sub, cos_all[pos_t], sin_all[pos_t], already_normed=True)
                    elif arm == "5_stage0b_v1_direct32_8x":
                        sal = comp_raw_i.float().norm(dim=-1).cpu().numpy()
                        anc24 = [select_gate_b_anchors(tok_np[b], vocab_flags, sal[b], budget_k=24) for b in range(bsz)]
                        c32, pos_32 = compress_seq_direct_32slots(comp_raw_i, anc24, n_summary_blocks=8)
                        k_ctx, v_ctx = _expand_mla(attn, c32, cos_all[pos_32], sin_all[pos_32], already_normed=False)
                    elif arm in ("6_lasp_kv_nologmass_8x", "7_lasp_kv_direct32_8x"):
                        use_lm = arm == "7_lasp_kv_direct32_8x"
                        c32, _, pos_32, pre_bias = build_lasp_direct32_kv_and_bias(
                            comp_pn_i, comp_pn_i, lasp_anc24, n_blocks=8, use_log_mass=use_lm
                        )
                        k_ctx, v_ctx = _expand_mla(attn, c32, cos_all[pos_32], sin_all[pos_32], already_normed=True)
                    elif arm == "8_lasp_kv_wave32_8x":
                        c_rec = compress_seq_wave_plus_anchors(comp_pn_i, lasp_anc20, k_wave_dofs=12)
                        k_ctx, v_ctx = _expand_mla(attn, c_rec, cos_pre, sin_pre, already_normed=True)
                    elif arm in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                        anc_h = hyb_anc24 if arm == "9_lasp_hybrid24_peakgated_8x" else hyb_anc28
                        nb_h = 8 if arm == "9_lasp_hybrid24_peakgated_8x" else 4
                        c32, _, pos_32, c_bias, c_mask = build_lasp_direct32_kv_and_bias(
                            comp_pn_i, comp_pn_i, anc_h, n_blocks=nb_h, use_log_mass=True, return_carrier_mask=True
                        )
                        k_ctx, v_ctx = _expand_mla(attn, c32, cos_all[pos_32], sin_all[pos_32], already_normed=True)
                    else:
                        raise ValueError(arm)

                    k_cat = torch.cat([k_ctx, k_q], dim=2)
                    v_cat = torch.cat([v_ctx, v_q], dim=2)
                    ctx_len = k_ctx.size(2)

                if arm in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                    out_pg = compute_peak_gated_attention(
                        q_states_q, k_ctx, v_ctx, k_q, v_q, c_bias, c_mask, scale=attn.softmax_scale
                    )
                    out_q = out_pg.transpose(1, 2).contiguous().view(bsz, l_q, cfg.n_heads * cfg.v_head_dim)
                else:
                    scores_q = torch.matmul(q_states_q, k_cat.transpose(-2, -1)).float() * attn.softmax_scale
                    add_mask = _make_additive_causal_mask(bsz, ctx_len, l_q, pre_bias, device)
                    aw_q = F.softmax(scores_q + add_mask, dim=-1).to(v_cat.dtype)
                    out_q = torch.matmul(aw_q, v_cat).transpose(1, 2).contiguous().view(bsz, l_q, cfg.n_heads * cfg.v_head_dim)
                x_q = x_q + attn.o_proj(out_q)
                xnq_m = block.post_attention_layernorm(x_q)
                if block.is_moe:
                    mlp = block.mlp
                    flat_x = xnq_m.reshape(-1, cfg.d_model).to(torch.bfloat16)
                    scores_g = F.linear(flat_x.float(), mlp.gate.weight.float()).softmax(dim=-1, dtype=torch.float32)
                    top_vals, top_i = torch.topk(scores_g, cfg.top_k, dim=-1)
                    if cfg.norm_topk_prob:
                        top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-20)
                    else:
                        top_vals = top_vals * cfg.routed_scaling_factor
                    top_w = top_vals.view(-1, cfg.top_k, 1)
                    routed_out = (_grouped(flat_x, model._gpu_expert_stage, top_i.reshape(-1, cfg.top_k)).float() * top_w).sum(dim=1).to(xnq_m.dtype)
                    ym_q = routed_out.view_as(xnq_m) + mlp.shared_experts(xnq_m)
                else:
                    ym_q = block.mlp(xnq_m)
                x_arms[arm] = x_q + ym_q

        out_logits = {
            arm: F.linear(model.norm(x_arms[arm]), model.lm_head.weight).float().cpu()
            for arm in all_arms
        }
    return out_logits


@torch.inference_mode()
def evaluate_batch_all_arms_ministral3(
    model: Mistral3ForConditionalGeneration,
    prefix_ids: Tensor,
    cont_ids: Tensor,
    vocab_flags: dict[str, np.ndarray],
    id_to_piece: list[str],
    tokenizer: Tokenizer,
) -> dict[str, Tensor]:
    lm = model.model.language_model
    bsz, n_pre = prefix_ids.shape
    l_q = cont_ids.size(1)
    device = prefix_ids.device
    total_len = n_pre + l_q

    pos_all = torch.arange(total_len, device=device, dtype=torch.long).unsqueeze(0)
    x_pre = lm.embed_tokens(prefix_ids.long())
    cos_all, sin_all = lm.rotary_emb(x_pre, pos_all)
    cos_pre, sin_pre = cos_all[:, :n_pre, :], sin_all[:, :n_pre, :]
    cos_q, sin_q = cos_all[:, n_pre:, :], sin_all[:, n_pre:, :]

    beta = lm.config.rope_parameters.get("llama_4_scaling_beta")
    orig_max = lm.config.rope_parameters.get("original_max_position_embeddings")
    l4_pre = get_llama_4_attn_scale(pos_all[:, :n_pre], beta, orig_max).to(x_pre.dtype)
    l4_q = get_llama_4_attn_scale(pos_all[:, n_pre:], beta, orig_max).to(x_pre.dtype)

    n_kv = lm.config.num_key_value_heads
    hd = lm.layers[0].self_attn.head_dim

    layer_kv_unrot: list[tuple[Tensor, Tensor]] = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for blk in lm.layers:
            attn = blk.self_attn
            xn = blk.input_layernorm(x_pre)
            q_un = attn.q_proj(xn).view(bsz, n_pre, -1, hd).transpose(1, 2)
            k_un = attn.k_proj(xn).view(bsz, n_pre, n_kv, hd).transpose(1, 2)
            v = attn.v_proj(xn).view(bsz, n_pre, n_kv, hd).transpose(1, 2)
            layer_kv_unrot.append((
                k_un.transpose(1, 2).reshape(bsz, n_pre, -1).detach(),
                v.transpose(1, 2).reshape(bsz, n_pre, -1).detach(),
            ))
            q_rot, k_rot = mistral3_apply_rope(q_un, k_un, cos_pre, sin_pre)
            q_rot = q_rot * l4_pre
            y = F.scaled_dot_product_attention(q_rot, k_rot, v, is_causal=True, scale=attn.scaling, enable_gqa=True)
            x_pre = x_pre + attn.o_proj(y.transpose(1, 2).contiguous().view(bsz, n_pre, -1))
            x_pre = x_pre + blk.mlp(blk.post_attention_layernorm(x_pre))
        pre_logits = model.lm_head(lm.norm(x_pre)).float()

    surprisal = compute_free_prefix_surprisal_from_logits(pre_logits, prefix_ids)
    del pre_logits
    tok_np = prefix_ids.cpu().numpy()

    lasp_anc24 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    lasp_anc20 = [
        select_lasp_atomic_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=20)
        for b in range(bsz)
    ]
    hyb_anc24 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=24)
        for b in range(bsz)
    ]
    hyb_anc28 = [
        select_lasp_tier_hybrid_anchors(tok_np[b], surprisal[b], vocab_flags, id_to_piece, tokenizer, budget_k=28)
        for b in range(bsz)
    ]
    tok_surp32 = [
        np.array(sorted({0, n_pre - 1} | set(int(x) for x in np.argsort(-surprisal[b])[:32]))[:32], dtype=np.int64)
        for b in range(bsz)
    ]
    chunk_surp32 = [select_fixed_chunk_surprisal(surprisal[b], budget_k=32, chunk_size=4) for b in range(bsz)]
    stream_idx32 = np.array(list(range(4)) + list(range(n_pre - 28, n_pre)), dtype=np.int64)

    def _rot_k_only(k_bhtd: Tensor, c_btd: Tensor, s_btd: Tensor) -> Tensor:
        _, k_r = mistral3_apply_rope(k_bhtd, k_bhtd, c_btd, s_btd)
        return k_r

    out_logits: dict[str, Tensor] = {}
    q_emb_init = lm.embed_tokens(cont_ids.long())
    cos_1d = cos_all[0]
    sin_1d = sin_all[0]

    for arm in ["full_teacher_1x"] + ARM_LIST:
        x_q = q_emb_init.clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, blk in enumerate(lm.layers):
                attn = blk.self_attn
                xn_q = blk.input_layernorm(x_q)
                qq_un = attn.q_proj(xn_q).view(bsz, l_q, -1, hd).transpose(1, 2)
                kq_un = attn.k_proj(xn_q).view(bsz, l_q, n_kv, hd).transpose(1, 2)
                vq = attn.v_proj(xn_q).view(bsz, l_q, n_kv, hd).transpose(1, 2)
                q_q, k_q = mistral3_apply_rope(qq_un, kq_un, cos_q, sin_q)
                q_q = q_q * l4_q

                if arm == "0_no_prefix":
                    y_q = F.scaled_dot_product_attention(q_q, k_q, vq, is_causal=(l_q > 1), scale=attn.scaling, enable_gqa=True)
                else:
                    k_un_f, v_f = layer_kv_unrot[i]
                    pre_bias: Tensor | None = None
                    if arm == "full_teacher_1x":
                        k_ctx = _rot_k_only(k_un_f.view(bsz, n_pre, n_kv, hd).transpose(1, 2), cos_pre, sin_pre)
                        v_ctx = v_f.view(bsz, n_pre, n_kv, hd).transpose(1, 2)
                    elif arm == "1_streaming_sink_recency_8x":
                        idx_t = torch.as_tensor(stream_idx32, device=device, dtype=torch.long)
                        k_sub = k_un_f[:, idx_t, :].view(bsz, 32, n_kv, hd).transpose(1, 2)
                        v_ctx = v_f[:, idx_t, :].view(bsz, 32, n_kv, hd).transpose(1, 2)
                        k_ctx = _rot_k_only(k_sub, cos_1d[idx_t].unsqueeze(0), sin_1d[idx_t].unsqueeze(0))
                    elif arm == "2_norm_heavy_hitter_8x":
                        sal = (k_un_f.float().norm(dim=-1) + v_f.float().norm(dim=-1)).cpu().numpy()
                        idxs = [np.array(sorted(np.argsort(-sal[b])[:32]), dtype=np.int64) for b in range(bsz)]
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                        v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                        k_ctx = _rot_k_only(k_sub.view(bsz, 32, n_kv, hd).transpose(1, 2), cos_1d[pos_t], sin_1d[pos_t])
                        v_ctx = v_sub.view(bsz, 32, n_kv, hd).transpose(1, 2)
                    elif arm in ("3_token_surprisal_evict_8x", "4_chunkkv_fixed_span_8x"):
                        idxs = tok_surp32 if arm == "3_token_surprisal_evict_8x" else chunk_surp32
                        pos_t = torch.tensor(np.stack(idxs), device=device, dtype=torch.long)
                        k_sub = torch.gather(k_un_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, k_un_f.size(-1)))
                        v_sub = torch.gather(v_f, 1, pos_t.unsqueeze(-1).expand(-1, -1, v_f.size(-1)))
                        k_ctx = _rot_k_only(k_sub.view(bsz, 32, n_kv, hd).transpose(1, 2), cos_1d[pos_t], sin_1d[pos_t])
                        v_ctx = v_sub.view(bsz, 32, n_kv, hd).transpose(1, 2)
                    elif arm == "5_stage0b_v1_direct32_8x":
                        sal = (k_un_f.float().norm(dim=-1) + v_f.float().norm(dim=-1)).cpu().numpy()
                        anc24 = [select_gate_b_anchors(tok_np[b], vocab_flags, sal[b], budget_k=24) for b in range(bsz)]
                        k_32, pos_32 = compress_seq_direct_32slots(k_un_f, anc24, n_summary_blocks=8)
                        v_32, _ = compress_seq_direct_32slots(v_f, anc24, n_summary_blocks=8)
                        k_ctx = _rot_k_only(k_32.view(bsz, 32, n_kv, hd).transpose(1, 2), cos_1d[pos_32], sin_1d[pos_32])
                        v_ctx = v_32.view(bsz, 32, n_kv, hd).transpose(1, 2)
                    elif arm in ("6_lasp_kv_nologmass_8x", "7_lasp_kv_direct32_8x"):
                        use_lm = arm == "7_lasp_kv_direct32_8x"
                        k_32, v_32, pos_32, pre_bias = build_lasp_direct32_kv_and_bias(
                            k_un_f, v_f, lasp_anc24, n_blocks=8, use_log_mass=use_lm
                        )
                        k_ctx = _rot_k_only(k_32.view(bsz, 32, n_kv, hd).transpose(1, 2), cos_1d[pos_32], sin_1d[pos_32])
                        v_ctx = v_32.view(bsz, 32, n_kv, hd).transpose(1, 2)
                    elif arm == "8_lasp_kv_wave32_8x":
                        k_rec = compress_seq_wave_plus_anchors(k_un_f, lasp_anc20, k_wave_dofs=12).view(bsz, n_pre, n_kv, hd).transpose(1, 2)
                        v_ctx = compress_seq_wave_plus_anchors(v_f, lasp_anc20, k_wave_dofs=12).view(bsz, n_pre, n_kv, hd).transpose(1, 2)
                        k_ctx = _rot_k_only(k_rec, cos_pre, sin_pre)
                    elif arm in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                        anc_h = hyb_anc24 if arm == "9_lasp_hybrid24_peakgated_8x" else hyb_anc28
                        nb_h = 8 if arm == "9_lasp_hybrid24_peakgated_8x" else 4
                        k_32, v_32, pos_32, c_bias, c_mask = build_lasp_direct32_kv_and_bias(
                            k_un_f, v_f, anc_h, n_blocks=nb_h, use_log_mass=True, return_carrier_mask=True
                        )
                        k_ctx = _rot_k_only(k_32.view(bsz, 32, n_kv, hd).transpose(1, 2), cos_1d[pos_32], sin_1d[pos_32])
                        v_ctx = v_32.view(bsz, 32, n_kv, hd).transpose(1, 2)
                        y_q = compute_peak_gated_attention(
                            q_q, k_ctx, v_ctx, k_q, vq, c_bias, c_mask, scale=attn.scaling
                        )
                    else:
                        raise ValueError(arm)

                    if arm not in ("9_lasp_hybrid24_peakgated_8x", "10_lasp_hybrid28_peakgated_8x"):
                        k_cat = torch.cat([k_ctx, k_q], dim=2)
                        v_cat = torch.cat([v_ctx, vq], dim=2)
                        add_mask = _make_additive_causal_mask(bsz, k_ctx.size(2), l_q, pre_bias, device)
                        y_q = F.scaled_dot_product_attention(
                            q_q, k_cat, v_cat, attn_mask=add_mask.to(q_q.dtype), scale=attn.scaling, enable_gqa=True
                        )

                x_q = x_q + attn.o_proj(y_q.transpose(1, 2).contiguous().view(bsz, l_q, -1))
                x_q = x_q + blk.mlp(blk.post_attention_layernorm(x_q))

            out_logits[arm] = model.lm_head(lm.norm(x_q)).float().cpu()
    return out_logits


def _safe_space_token_id(tokenizer: Tokenizer) -> int:
    enc = tokenizer.encode("\n", add_special_tokens=False).ids
    if enc:
        return int(enc[0])
    enc2 = tokenizer.encode(" .", add_special_tokens=False).ids
    return int(enc2[-1])


def build_retokenized_split_sequences(
    source_data_dir: Path,
    source_tokenizer: Tokenizer,
    target_tokenizer: Tokenizer,
    split_name: str,
    contexts_per_split: int,
    n_pre: int,
    l_cont: int,
) -> tuple[np.ndarray, np.ndarray]:
    split = PackedSplit(source_data_dir, split_name)
    total_need = n_pre + l_cont
    raw_win = int(total_need * 2.4)
    stride = (len(split) - raw_win - 1) // contexts_per_split
    pre_list, cont_list = [], []
    pad_id = _safe_space_token_id(target_tokenizer)
    for i in range(contexts_per_split):
        s = i * stride
        txt = source_tokenizer.decode([int(x) for x in split.tokens[s : s + raw_win]], skip_special_tokens=True)
        enc = target_tokenizer.encode(txt, add_special_tokens=False).ids
        if len(enc) < total_need:
            enc = enc + [pad_id] * (total_need - len(enc))
        pre_list.append(enc[:n_pre])
        cont_list.append(enc[n_pre:total_need])
    return np.array(pre_list, dtype=np.int64), np.array(cont_list, dtype=np.int64)


def run_model_stage0c(
    *,
    model_key: str,
    model_label: str,
    model,
    batch_runner_fn,
    tokenizer_path: Path,
    vocab_size: int,
    packed_data_dir: Path | None,
    ref_olmoe_tokenizer: Tokenizer,
    contexts_per_split: int = 16,
    batch_size: int = 8,
) -> dict:
    t0 = perf_counter()
    device = torch.device("cuda")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"  [{model_key}] Building vocab & piece tables (vocab={vocab_size})...", flush=True)
    vocab_flags = classify_vocab_tokens(tokenizer, vocab_size)
    id_to_piece = build_id_to_piece_table(tokenizer, vocab_size)

    n_pre = 256
    l_cont = 128

    pooled_accs = {a: StreamingContinuationAccumulator() for a in ARM_LIST}
    split_reports: dict[str, dict] = {}

    for sp_name in VAL_SPLITS:
        sp_t0 = perf_counter()
        if packed_data_dir is not None:
            split = PackedSplit(packed_data_dir, sp_name)
            stride = (len(split) - (n_pre + l_cont) - 1) // contexts_per_split
            starts = [i * stride for i in range(contexts_per_split)]
            pre_np = np.stack([split.tokens[s : s + n_pre] for s in starts]).astype(np.int64)
            cont_np = np.stack([split.tokens[s + n_pre : s + n_pre + l_cont] for s in starts]).astype(np.int64)
        else:
            pre_np, cont_np = build_retokenized_split_sequences(
                SSD_MOE_ROOT / "data" / "packed",
                ref_olmoe_tokenizer,
                tokenizer,
                sp_name,
                contexts_per_split,
                n_pre,
                l_cont,
            )

        sp_accs = {a: StreamingContinuationAccumulator() for a in ARM_LIST}
        for b0 in range(0, contexts_per_split, batch_size):
            b1 = min(contexts_per_split, b0 + batch_size)
            p_gpu = torch.from_numpy(pre_np[b0:b1]).to(device)
            c_gpu = torch.from_numpy(cont_np[b0:b1]).to(device)
            tgt_b = torch.from_numpy(cont_np[b0:b1])
            b_out = batch_runner_fn(model, p_gpu, c_gpu, vocab_flags, id_to_piece, tokenizer)
            tea_b = b_out["full_teacher_1x"]
            no_b = b_out["0_no_prefix"]
            for a_name in ARM_LIST:
                sp_accs[a_name].update(b_out[a_name], tea_b, no_b, tgt_b, vocab_flags)
                pooled_accs[a_name].update(b_out[a_name], tea_b, no_b, tgt_b, vocab_flags)
            del b_out, tea_b, no_b

        sp_scores = {a: sp_accs[a].finalize() for a in ARM_LIST}
        split_reports[sp_name] = {"elapsed_sec": round(perf_counter() - sp_t0, 2), "arms": sp_scores}
        print(
            f"  [{model_key}] {sp_name} ({perf_counter() - sp_t0:.1f}s) | "
            f"ChunkKV KL={sp_scores['4_chunkkv_fixed_span_8x']['kl_nats']:.3f} | "
            f"6B-v1 KL={sp_scores['5_stage0b_v1_direct32_8x']['kl_nats']:.3f} | "
            f"LaSP-Direct32 KL={sp_scores['7_lasp_kv_direct32_8x']['kl_nats']:.3f} "
            f"(Benefit={sp_scores['7_lasp_kv_direct32_8x']['prefix_benefit_retained_pct']:.1f}%) | "
            f"LaSP-Wave32 KL={sp_scores['8_lasp_kv_wave32_8x']['kl_nats']:.3f}",
            flush=True,
        )

    pooled_summary = {a: pooled_accs[a].finalize() for a in ARM_LIST}

    # Domain 5: Zero-Padding 256-Token Multilingual + Exact-Literal Needles (20 Contexts)
    nd_t0 = perf_counter()
    needles = build_zero_pad_256_multilingual_needles()
    safe_pad_id = _safe_space_token_id(tokenizer)
    pre_rows, q_rows = [], []
    q_max_len = 0
    script_density: dict[str, list[float]] = {}

    for sample in needles:
        ctx_ids = tokenizer.encode(sample.context_text, add_special_tokens=False).ids
        script_density.setdefault(sample.lang, []).append(len(sample.context_text) / max(1, len(ctx_ids)))
        if len(ctx_ids) < n_pre:
            raise RuntimeError(f"Needle ({sample.lang}/{sample.category}) had only {len(ctx_ids)} < {n_pre} tokens!")
        ctx_256 = ctx_ids[:n_pre]

        q_clean = sample.query_text.rstrip(" ")
        sep = " " if sample.query_text.endswith(" ") else ""
        full_qa_ids = tokenizer.encode(q_clean + sep + sample.expected_answer_prefix, add_special_tokens=False).ids
        q_prefix_ids = tokenizer.encode(q_clean, add_special_tokens=False).ids
        common_len = 0
        while (
            common_len < len(q_prefix_ids)
            and common_len < len(full_qa_ids) - 1
            and q_prefix_ids[common_len] == full_qa_ids[common_len]
        ):
            common_len += 1
        q_ids = full_qa_ids[:common_len]
        ans_ids = full_qa_ids[common_len:]
        q_max_len = max(q_max_len, len(full_qa_ids))
        pre_rows.append(ctx_256)
        q_rows.append((q_ids, ans_ids, full_qa_ids))

    n_nd = len(needles)
    pre_nd_np = np.array(pre_rows, dtype=np.int64)
    q_padded = np.full((n_nd, q_max_len), safe_pad_id, dtype=np.int64)
    for idx, (_, _, fq) in enumerate(q_rows):
        q_padded[idx, : len(fq)] = fq

    all_nd_arms = ["full_teacher_1x"] + ARM_LIST
    per_arm_records: dict[str, list[tuple[str, float, float, float]]] = {a: [] for a in all_nd_arms}

    for b0 in range(0, n_nd, batch_size):
        b1 = min(n_nd, b0 + batch_size)
        b_out = batch_runner_fn(
            model,
            torch.from_numpy(pre_nd_np[b0:b1]).to(device),
            torch.from_numpy(q_padded[b0:b1]).to(device),
            vocab_flags,
            id_to_piece,
            tokenizer,
        )
        tea_b = b_out["full_teacher_1x"]
        for local_i, global_idx in enumerate(range(b0, b1)):
            sample = needles[global_idx]
            q_ids, ans_ids, _ = q_rows[global_idx]
            s_pos = len(q_ids) - 1
            e_pos = s_pos + len(ans_ids)
            tl_a = tea_b[local_i, s_pos:e_pos, :].float()
            tea_pred = tl_a.argmax(dim=-1)
            ans_t = torch.tensor(ans_ids, dtype=torch.long)
            lpt = F.log_softmax(tl_a, dim=-1)

            for a_key in all_nd_arms:
                sl_a = b_out[a_key][local_i, s_pos:e_pos, :].float()
                pred = sl_a.argmax(dim=-1)
                acc = float((pred == ans_t).float().mean().item())
                t_ag = float((pred == tea_pred).float().mean().item())
                lps = F.log_softmax(sl_a, dim=-1)
                kl_a = float((lpt.exp() * (lpt - lps)).sum(dim=-1).mean().item())
                per_arm_records[a_key].append((sample.category, acc, t_ag, kl_a))
        del b_out, tea_b

    needle_summary: dict[str, dict] = {}
    for a_key, recs in per_arm_records.items():
        by_cat: dict[str, list[float]] = {"numeric": [], "negation": [], "identifier": [], "multilingual_fact": []}
        all_hits, all_tea_agree, all_kls = [], [], []
        for cat, acc, t_ag, kl_a in recs:
            by_cat[cat].append(acc)
            all_hits.append(acc)
            all_tea_agree.append(t_ag)
            all_kls.append(kl_a)
        needle_summary[a_key] = {
            "answer_kl_nats": round(float(np.mean(all_kls)), 4),
            "overall_acc_pct": round(100.0 * float(np.mean(all_hits)), 2),
            "teacher_agree_pct": round(100.0 * float(np.mean(all_tea_agree)), 2),
            "numeric_acc_pct": round(100.0 * float(np.mean(by_cat["numeric"])), 2),
            "negation_acc_pct": round(100.0 * float(np.mean(by_cat["negation"])), 2),
            "identifier_acc_pct": round(100.0 * float(np.mean(by_cat["identifier"])), 2),
            "multilingual_fact_acc_pct": round(100.0 * float(np.mean(by_cat["multilingual_fact"])), 2),
        }

    t_base = max(1e-6, needle_summary["full_teacher_1x"]["overall_acc_pct"])
    d32 = needle_summary["7_lasp_kv_direct32_8x"]
    pg24 = needle_summary["9_lasp_hybrid24_peakgated_8x"]
    pg28 = needle_summary["10_lasp_hybrid28_peakgated_8x"]
    v1 = needle_summary["5_stage0b_v1_direct32_8x"]
    ckv = needle_summary["4_chunkkv_fixed_span_8x"]
    print(
        f"  [{model_key}] multilingual_needles ({perf_counter() - nd_t0:.1f}s) | "
        f"Teacher={t_base:.1f}% | ChunkKV={ckv['overall_acc_pct']:.1f}% | "
        f"6B-v1={v1['overall_acc_pct']:.1f}% | LaSP-D32={d32['overall_acc_pct']:.1f}% | "
        f"PeakGated24={pg24['overall_acc_pct']:.1f}% | "
        f"PeakGated28={pg28['overall_acc_pct']:.1f}% ({100.0*pg28['overall_acc_pct']/t_base:.1f}% of Teacher! "
        f"Num={pg28['numeric_acc_pct']:.1f}%, Neg={pg28['negation_acc_pct']:.1f}%, "
        f"ID={pg28['identifier_acc_pct']:.1f}%, Multi={pg28['multilingual_fact_acc_pct']:.1f}%)",
        flush=True,
    )

    return {
        "model_label": model_label,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "chars_per_token_by_lang": {lg: round(float(np.mean(v)), 2) for lg, v in script_density.items()},
        "pooled_corpus": pooled_summary,
        "splits": split_reports,
        "multilingual_needles": needle_summary,
    }


def format_stage0c_markdown(results: dict[str, dict], total_sec: float) -> str:
    lines = [
        "# Stage 0C — Zero-Training `LaSP-KV` (`6B-v2`) `8.0x` Benchmark Across `OLMoE-7B`, `Ministral-3-3B` (`Mistral 3 GQA + Tekken`), & `DeepSeek-V2-16B` (`Shared MLA`)",
        "",
        f"- **Total Wall-Clock Time across All 3 Model Families:** `{total_sec:.1f}s` (`0` training steps, frozen BF16 checkpoints)",
        "- **Strict `8.000x` Compression:** `256` prefix tokens $\\to$ **`32` physical GPU KV/MLA slots (`7_lasp_kv_direct32_8x`)** or **`32` stored Anchor+Wave vectors (`8_lasp_kv_wave32_8x`)**",
        "- **Core Innovations Tested:** (1) Language-Universal BPE Word-Atom Locally-Demeaned Free Causal-Surprisal + Novelty Span Anchoring, (2) Post-RMSNorm (`MLA`) Pre-RoPE Partitioned Log-Sum-Exp (`+ln m_r`) Carriers inside a single shared KV/MLA stream.",
        "",
    ]
    for m_key, m_res in results.items():
        t_acc = max(1e-6, m_res["multilingual_needles"]["full_teacher_1x"]["overall_acc_pct"])
        lines += [
            "---",
            "",
            f"## Model: `{m_res['model_label']}` (`{m_res['elapsed_sec']:.1f}s`)",
            "",
            "**Tokenizer Script Density (`chars / token`):** "
            + ", ".join(f"`{lg}`: `{v:.2f}`" for lg, v in m_res["chars_per_token_by_lang"].items()),
            "",
            "### A. Pooled Multi-Domain Continuation (`64` Contexts across `val_prose`, `val_math`, `val_code`, `val_mixed_switch`)",
            "",
            "| Arm (`Strict 32 / 256 = 8.0x`, `0` Training) | Unseen Cont `KL` *(lower=better)* | Prefix Benefit Retained | All Top-1 Agree | **Digits (`0–9`)** | **Negations** | **Identifiers** |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for a_name, st in m_res["pooled_corpus"].items():
            d_s = f"`{st['top1_agree_numeric_pct']:.1f}%`" if st["top1_agree_numeric_pct"] is not None else "—"
            n_s = f"`{st['top1_agree_negation_pct']:.1f}%`" if st["top1_agree_negation_pct"] is not None else "—"
            i_s = f"`{st['top1_agree_identifier_pct']:.1f}%`" if st["top1_agree_identifier_pct"] is not None else "—"
            lines.append(
                f"| `{a_name}` | **`{st['kl_nats']:.4f}`** | **`{st['prefix_benefit_retained_pct']:.1f}%`** | "
                f"`{st['top1_agree_all_pct']:.1f}%` | {d_s} | {n_s} | {i_s} |"
            )

        lines += [
            "",
            "### B. Multilingual & Exact-Literal Needle QA (`20` Zero-Pad Contexts: `English`, `Persian`, `Arabic`, `Chinese`, `Spanish`, `Code`)",
            "",
            "| Arm (`Strict 32 / 256 = 8.0x`) | Answer `KL` | Overall Exact Acc *(`% of 1x Teacher`)* | Teacher Agree | **Digits (`0–9`)** | **Negations** | **Identifiers** | **Multilingual (`fa/ar/zh/es`)** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a_name, nd in m_res["multilingual_needles"].items():
            rel = 100.0 * nd["overall_acc_pct"] / t_acc
            lines.append(
                f"| `{a_name}` | `{nd['answer_kl_nats']:.4f}` | **`{nd['overall_acc_pct']:.1f}%`** *(`{rel:.1f}%`)* | "
                f"`{nd['teacher_agree_pct']:.1f}%` | **`{nd['numeric_acc_pct']:.1f}%`** | "
                f"**`{nd['negation_acc_pct']:.1f}%`** | **`{nd['identifier_acc_pct']:.1f}%`** | "
                f"**`{nd['multilingual_fact_acc_pct']:.1f}%`** |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 0C — Zero-Training LaSP-KV 8.0x 3-Model Benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["olmoe", "ministral3", "deepseek"],
        choices=["olmoe", "ministral3", "deepseek"],
    )
    parser.add_argument("--contexts-per-split", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    ref_olmoe_tok = Tokenizer.from_file(str(SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924" / "tokenizer.json"))
    results: dict[str, dict] = {}

    if "olmoe" in args.models:
        print("[Stage 0C] 1/3 Loading frozen OLMoE-1B-7B-0924 (6.9B MHA+QKNorm MoE)...", flush=True)
        olmoe_dir = SSD_MOE_ROOT / "models" / "OLMoE-1B-7B-0924"
        olmoe = load_pretrained_olmoe(olmoe_dir, device="cuda", dtype=torch.bfloat16, prefetch_enabled=False)
        olmoe.eval()
        results["olmoe"] = run_model_stage0c(
            model_key="olmoe",
            model_label="OLMoE-1B-7B-0924 (6.9B, 16:16 MHA + QK-Norm MoE, 50k BPE)",
            model=olmoe,
            batch_runner_fn=evaluate_batch_all_arms_olmoe,
            tokenizer_path=olmoe_dir / "tokenizer.json",
            vocab_size=olmoe.cfg.vocab_size,
            packed_data_dir=SSD_MOE_ROOT / "data" / "packed",
            ref_olmoe_tokenizer=ref_olmoe_tok,
            contexts_per_split=args.contexts_per_split,
            batch_size=args.batch_size,
        )
        del olmoe
        gc.collect()
        torch.cuda.empty_cache()

    if "ministral3" in args.models:
        print("[Stage 0C] 2/3 Loading frozen Ministral-3-3B-Instruct-2512-BF16 (Mistral 3 Dense 32:8 GQA + Tekken 131k)...", flush=True)
        m3 = Mistral3ForConditionalGeneration.from_pretrained(str(MINISTRAL3_DIR), dtype=torch.bfloat16).to("cuda")
        m3.eval()
        v_sz = m3.model.language_model.config.vocab_size
        results["ministral3"] = run_model_stage0c(
            model_key="ministral3",
            model_label="Ministral-3-3B-Instruct-2512-BF16 (Mistral 3 Dense 32:8 GQA + Llama-4 Scale + Tekken 131k)",
            model=m3,
            batch_runner_fn=evaluate_batch_all_arms_ministral3,
            tokenizer_path=MINISTRAL3_DIR / "tokenizer.json",
            vocab_size=v_sz,
            packed_data_dir=None,
            ref_olmoe_tokenizer=ref_olmoe_tok,
            contexts_per_split=args.contexts_per_split,
            batch_size=args.batch_size,
        )
        del m3
        gc.collect()
        torch.cuda.empty_cache()

    if "deepseek" in args.models:
        print("[Stage 0C] 3/3 Loading frozen DeepSeek-V2-Lite (15.7B 1-Stream Shared 512-D MLA MoE)...", flush=True)
        ds_dir = SSD_MOE_ROOT / "models" / "DeepSeek-V2-Lite"
        ds = load_pretrained_deepseek(
            ds_dir,
            device="cuda",
            dtype=torch.bfloat16,
            prefetch_enabled=False,
            stream_experts_from_ram=True,
        )
        ds.eval()
        results["deepseek"] = run_model_stage0c(
            model_key="deepseek",
            model_label="DeepSeek-V2-Lite (15.7B, 27L, Shared 512-D MLA + YaRN + Shared Experts, 100k BPE)",
            model=ds,
            batch_runner_fn=evaluate_batch_all_arms_deepseek,
            tokenizer_path=ds_dir / "tokenizer.json",
            vocab_size=ds.cfg.vocab_size,
            packed_data_dir=SSD_MOE_ROOT / "data" / "packed_deepseek",
            ref_olmoe_tokenizer=ref_olmoe_tok,
            contexts_per_split=args.contexts_per_split,
            batch_size=args.batch_size,
        )
        del ds
        gc.collect()
        torch.cuda.empty_cache()

    total_sec = perf_counter() - t_start
    json_path = OUT_DIR / "stage0c_lasp_report.json"
    md_path = OUT_DIR / "stage0c_lasp_report.md"
    json_path.write_text(
        json.dumps({"args": vars(args), "total_elapsed_sec": round(total_sec, 2), "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(format_stage0c_markdown(results, total_sec), encoding="utf-8")
    print(f"\n[Stage 0C Complete in {total_sec:.1f}s]\n  MD:   {md_path}\n  JSON: {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
