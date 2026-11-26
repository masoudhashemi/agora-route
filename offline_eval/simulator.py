"""
Synthetic-realistic logged query simulator for offline testing of
Label-Free Online Market Routing for LLM Cascades.

Models realistic statistical properties from the formulation:
- Latent query difficulty z and query-specific latent blind-spot factor b
- Post-answer features phi(x) (cheap model confidence, entropy, length, margin, domain cues)
- Cheap model C (and optional 2nd sample C2 for Adaptive VoI)
- Single same-family teacher P_same (with shared blind spots with C)
- Cross-family K-ensemble teacher P_cross (reduced shared blind spots, K samples)
- Mid-tier target T_mid (~68% acc, correlated errors with C -> inverted-U gain)
- Frontier target T_front (~90% acc, low error -> monotonic gain)
- Log-normal variable token costs k_m(x) with predicted cost k_hat_m(x)
- Benchmark regimes: MMLU-Pro, MATH, MedQA, FinQA, CodeContests (saturated), LiveCodeBench
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class QueryRecord:
    qid: int
    domain: str
    # Latent ground truth properties (NEVER seen by router during training/serving)
    difficulty: float
    c_correct: int          # 1 if C's 1st answer is correct, else 0
    c2_correct: int         # 1 if C's 2nd sample (SC-1) is correct, else 0
    c_agree_c2: int         # 1 if C's 1st and 2nd samples agree, else 0
    t_mid_correct: int      # 1 if mid-tier target T_mid is correct
    t_front_correct: int    # 1 if frontier target T_front is correct
    # Observed post-answer features phi(x)
    features: List[float]   # [1.0, conf, margin, norm_len, entropy, difficulty_cue, extra_noise]
    # Offline teacher targets (label-free, computed once on train/val)
    d_binary_same: float    # Binary disagreement against single same-family teacher
    d_soft_cross: float     # Soft disagreement against K-ensemble cross-family teacher
    u_teacher_cross: float  # Teacher uncertainty (1 - max_y freq_y) from K-ensemble
    t_mid_disagree_p: float    # Unlabeled probe: I[y_T_mid != y_P_maj] (for auto-alpha)
    t_front_disagree_p: float  # Unlabeled probe: I[y_T_front != y_P_maj] (for auto-alpha)
    # Token costs (realized and predicted)
    cost_c: float           # Cost of 1 extra cheap sample (SC-1)
    cost_t_mid: float       # Realized cost of T_mid
    cost_t_front: float     # Realized cost of T_front
    pred_cost_c: float      # Predicted cost of 1 extra cheap sample
    pred_cost_t_mid: float  # Predicted cost of T_mid
    pred_cost_t_front: float  # Predicted cost of T_front
    # Ground-truth conditional error probabilities (for oracle / diagnostic analysis only)
    true_e_c: float
    true_e_mid: float
    true_e_front: float


@dataclass
class DomainConfig:
    name: str
    diff_mean: float        # Mean latent difficulty
    diff_std: float         # Std of latent difficulty
    c_skill: float          # Cheap model skill offset (higher -> higher accuracy)
    p_same_skill: float     # Same-family teacher skill
    p_cross_skill: float    # Cross-family ensemble teacher skill
    t_mid_skill: float      # Mid-tier target skill
    t_front_skill: float    # Frontier target skill
    shared_blind_spot: float  # Shared blind-spot strength between C and same-family teacher
    token_mu: float         # Log-normal mean for token length multiplier
    token_sigma: float      # Log-normal std for token length multiplier
    num_wrong_answers: int  # Effective number of plausible wrong answers (for agreement collision)


DOMAIN_CONFIGS: Dict[str, DomainConfig] = {
    "MMLU-Pro": DomainConfig(
        name="MMLU-Pro",
        diff_mean=0.0, diff_std=1.1,
        c_skill=0.25, p_same_skill=0.95, p_cross_skill=1.55,
        t_mid_skill=0.95, t_front_skill=2.55,
        shared_blind_spot=1.15,
        token_mu=0.0, token_sigma=0.65,
        num_wrong_answers=5,
    ),
    "MATH": DomainConfig(
        name="MATH",
        diff_mean=0.25, diff_std=1.25,
        c_skill=0.10, p_same_skill=0.90, p_cross_skill=1.65,
        t_mid_skill=0.95, t_front_skill=2.75,
        shared_blind_spot=0.90,
        token_mu=0.35, token_sigma=0.75,
        num_wrong_answers=8,
    ),
    "MedQA": DomainConfig(
        name="MedQA",
        diff_mean=-0.35, diff_std=0.95,
        c_skill=0.75, p_same_skill=1.25, p_cross_skill=1.70,
        t_mid_skill=1.15, t_front_skill=2.25,
        shared_blind_spot=0.80,
        token_mu=-0.15, token_sigma=0.50,
        num_wrong_answers=3,
    ),
    "FinQA": DomainConfig(
        name="FinQA",
        diff_mean=-0.10, diff_std=1.05,
        c_skill=0.45, p_same_skill=1.10, p_cross_skill=1.65,
        t_mid_skill=1.10, t_front_skill=2.45,
        shared_blind_spot=0.85,
        token_mu=0.15, token_sigma=0.60,
        num_wrong_answers=6,
    ),
    # Regime C train: hard saturated dataset (~85-88% binary disagreement)
    "CodeContests": DomainConfig(
        name="CodeContests",
        diff_mean=1.45, diff_std=1.0,
        c_skill=-0.75, p_same_skill=0.20, p_cross_skill=1.15,
        t_mid_skill=0.35, t_front_skill=2.05,
        shared_blind_spot=1.05,
        token_mu=0.55, token_sigma=0.70,
        num_wrong_answers=12,
    ),
    # Regime C test: slightly easier than CodeContests, wide difficulty spread
    "LiveCodeBench": DomainConfig(
        name="LiveCodeBench",
        diff_mean=0.45, diff_std=1.25,
        c_skill=-0.15, p_same_skill=0.75, p_cross_skill=1.55,
        t_mid_skill=0.85, t_front_skill=2.45,
        shared_blind_spot=1.00,
        token_mu=0.40, token_sigma=0.70,
        num_wrong_answers=10,
    ),
}


def _sample_answer(rng: random.Random, p_correct: float, n_wrong: int,
                   shared_wrong_id: Optional[int] = None,
                   shared_wrong_prob: float = 0.0) -> int:
    """Return 0 for correct answer, or 1..n_wrong for a wrong answer."""
    if rng.random() < p_correct:
        return 0
    if shared_wrong_id is not None and rng.random() < shared_wrong_prob:
        return shared_wrong_id
    return rng.randint(1, n_wrong)


def generate_domain_dataset(
    domain: str,
    n: int,
    seed: int = 42,
    k_teacher: int = 8,
    cost_c_base: float = 0.08,
    cost_t_mid_base: float = 0.45,
    cost_t_front_base: float = 1.00,
) -> List[QueryRecord]:
    """
    Generate n logged QueryRecords for a given domain.
    """
    cfg = DOMAIN_CONFIGS[domain]
    rng = random.Random(seed)
    records: List[QueryRecord] = []

    for qid in range(n):
        # Latent difficulty z and blind-spot factor b
        z = rng.gauss(cfg.diff_mean, cfg.diff_std)
        # Blind spot: ~15% of queries have a family-specific misconception
        has_blind_spot = 1.0 if rng.random() < 0.16 else 0.0
        blind_shift = has_blind_spot * cfg.shared_blind_spot

        # True correctness probabilities (correlated via z)
        p_c = sigmoid(1.35 * (cfg.c_skill - z) - blind_shift)
        p_t_mid = sigmoid(1.35 * (cfg.t_mid_skill - z) - 0.35 * blind_shift)
        p_t_front = sigmoid(1.35 * (cfg.t_front_skill - z))

        # Same-family teacher shares the blind spot with C
        p_same = sigmoid(1.35 * (cfg.p_same_skill - z) - 0.95 * blind_shift)
        # Cross-family ensemble teacher does NOT share C's blind spot
        p_cross_base = sigmoid(1.35 * (cfg.p_cross_skill - z))

        # Sample answers
        shared_wrong = 1 if has_blind_spot > 0.5 else None
        ans_c1 = _sample_answer(rng, p_c, cfg.num_wrong_answers, shared_wrong, 0.85)
        ans_c2 = _sample_answer(rng, p_c, cfg.num_wrong_answers, shared_wrong, 0.70)
        c_correct = 1 if ans_c1 == 0 else 0
        c2_correct = 1 if ans_c2 == 0 else 0
        c_agree_c2 = 1 if ans_c1 == ans_c2 else 0

        ans_t_mid = _sample_answer(rng, p_t_mid, cfg.num_wrong_answers, shared_wrong, 0.25)
        ans_t_front = _sample_answer(rng, p_t_front, cfg.num_wrong_answers)
        t_mid_correct = 1 if ans_t_mid == 0 else 0
        t_front_correct = 1 if ans_t_front == 0 else 0

        # Single same-family teacher answer
        ans_same = _sample_answer(rng, p_same, cfg.num_wrong_answers, shared_wrong, 0.85)
        d_binary_same = 1.0 if ans_same != ans_c1 else 0.0

        # Cross-family K-ensemble teacher answers (with mild per-member diversity)
        teacher_answers: List[int] = []
        for k_idx in range(k_teacher):
            member_offset = rng.gauss(0.0, 0.25)
            p_k = sigmoid(1.35 * (cfg.p_cross_skill + member_offset - z))
            ans_k = _sample_answer(rng, p_k, cfg.num_wrong_answers)
            teacher_answers.append(ans_k)

        # Soft disagreement d(x) and teacher uncertainty u_P(x) (Eqs. 3 & 4)
        agree_with_c = sum(1 for a in teacher_answers if a == ans_c1) / k_teacher
        d_soft_cross = 1.0 - agree_with_c

        counts: Dict[int, int] = {}
        for a in teacher_answers:
            counts[a] = counts.get(a, 0) + 1
        maj_ans, max_cnt = max(counts.items(), key=lambda kv: kv[1])
        max_freq = max_cnt / k_teacher
        u_teacher_cross = 1.0 - max_freq
        t_mid_disagree_p = 1.0 if ans_t_mid != maj_ans else 0.0
        t_front_disagree_p = 1.0 if ans_t_front != maj_ans else 0.0

        # Variable token length multiplier (positively correlated with difficulty z)
        tok_mult = math.exp(cfg.token_mu + 0.18 * z + rng.gauss(0.0, cfg.token_sigma))
        tok_mult = max(0.25, min(6.0, tok_mult))

        # Predicted token cost has realistic ~15% estimation noise
        pred_mult = tok_mult * math.exp(rng.gauss(0.0, 0.15))
        pred_mult = max(0.25, min(6.0, pred_mult))

        cost_c = cost_c_base * tok_mult
        cost_t_mid = cost_t_mid_base * tok_mult
        cost_t_front = cost_t_front_base * tok_mult

        pred_cost_c = cost_c_base * pred_mult
        pred_cost_t_mid = cost_t_mid_base * pred_mult
        pred_cost_t_front = cost_t_front_base * pred_mult

        # Post-answer features phi(x) observable after running C:
        # 1. C's self-reported confidence (overconfident on blind spots!)
        conf_logit = 1.2 * (cfg.c_skill - z) + 0.85 * blind_shift + rng.gauss(0.0, 0.55)
        conf = sigmoid(conf_logit)
        # 2. Logit margin (correlates with true p_c, less fooled by blind spots)
        margin = 0.9 * (cfg.c_skill - z) - 0.3 * blind_shift + rng.gauss(0.0, 0.65)
        # 3. Output verbosity / normalized log token length of cheap model C
        #    Correlates (~0.70 Spearman) with target length rather than leaking exact tok_mult
        norm_len = 0.72 * math.log(tok_mult) + rng.gauss(0.0, 0.35)
        # 4. Token-level entropy proxy (tracks z even when C is overconfident)
        entropy = sigmoid(0.85 * z + rng.gauss(0.0, 0.55))
        # 5. Hidden-state / reasoning-trace difficulty cue (nonlinear feature: z and z^2 proxy)
        diff_cue = 0.75 * z + rng.gauss(0.0, 0.65)
        # 6. Quadratic difficulty cue (helps linear model capture inverted-U / tail curvature)
        diff_cue_sq = max(-2.0, min(4.0, diff_cue * diff_cue - 1.0))

        features = [1.0, conf, margin, norm_len, entropy, diff_cue, diff_cue_sq]

        records.append(QueryRecord(
            qid=qid,
            domain=domain,
            difficulty=z,
            c_correct=c_correct,
            c2_correct=c2_correct,
            c_agree_c2=c_agree_c2,
            t_mid_correct=t_mid_correct,
            t_front_correct=t_front_correct,
            features=features,
            d_binary_same=d_binary_same,
            d_soft_cross=d_soft_cross,
            u_teacher_cross=u_teacher_cross,
            t_mid_disagree_p=t_mid_disagree_p,
            t_front_disagree_p=t_front_disagree_p,
            cost_c=cost_c,
            cost_t_mid=cost_t_mid,
            cost_t_front=cost_t_front,
            pred_cost_c=pred_cost_c,
            pred_cost_t_mid=pred_cost_t_mid,
            pred_cost_t_front=pred_cost_t_front,
            true_e_c=1.0 - p_c,
            true_e_mid=1.0 - p_t_mid,
            true_e_front=1.0 - p_t_front,
        ))

    return records


def summarize_dataset(records: List[QueryRecord]) -> Dict[str, float]:
    n = len(records)
    return {
        "n": n,
        "acc_c": sum(r.c_correct for r in records) / n,
        "acc_t_mid": sum(r.t_mid_correct for r in records) / n,
        "acc_t_front": sum(r.t_front_correct for r in records) / n,
        "mean_d_binary": sum(r.d_binary_same for r in records) / n,
        "mean_d_soft": sum(r.d_soft_cross for r in records) / n,
        "mean_u_teacher": sum(r.u_teacher_cross for r in records) / n,
        "shared_mistake_rate": sum(
            1 for r in records if r.c_correct == 0 and r.d_binary_same == 0.0
        ) / n,
        "mean_cost_front": sum(r.cost_t_front for r in records) / n,
    }
