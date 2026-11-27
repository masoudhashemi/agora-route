"""
Decision Layer: Online Market Formulations and Baselines (Section 3 & 4.1)

Implements:
1. StaticValidationThreshold: fixed threshold p_0 calibrated on validation split (lower bound)
2. OfflineHindsightOracle: hindsight optimal clearing price p* on the test stream (upper bound)
3. OnlineWalrasianMarket: online cost-weighted tâtonnement (Solution A)
4. OnlineWalrasianVoI: Solution A + Adaptive Value of Information (SC-1 cheap resampling)
5. UniformResampleWalrasian: "Ours + 1 extra" uniform resampling baseline
6. OnlineFisherMarket: online cost-weighted Fisher market with per-domain pacing (Solution B)
   supporting both 2-model cascades and multi-model pools (C, T_mid, T_front)
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
from simulator import QueryRecord


@dataclass
class StepOutcome:
    qid: int
    domain: str
    action: str           # "keep", "resample_keep", "resample_escalate", "escalate", "mid", "front"
    correct: int          # 1 if final routed answer is correct, else 0
    c_correct: int        # cheap model correctness (for repair/damage tracking)
    realized_cost: float  # actual dollar/token cost spent (including resamples)
    price: float          # active clearing price at decision time


def find_optimal_price_for_budget(
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_budget: float,
    uniform_cost: bool = False,
) -> float:
    """
    Find clearing price p* >= 0 such that escalating queries with (v / k_hat > p*)
    (or v > p* if uniform_cost=True) spends <= target_budget on average, as tightly as possible.
    """
    n = len(valuations)
    if n == 0 or target_budget <= 0.0:
        return 1e9

    if uniform_cost:
        ratios = [(v, c) for v, c in zip(valuations, realized_costs)]
    else:
        ratios = [(v / max(kc, 1e-6), c) for v, kc, c in zip(valuations, pred_costs, realized_costs)]

    ratios.sort(key=lambda x: x[0], reverse=True)
    cum_cost = 0.0
    total_budget = target_budget * n
    p_star = 0.0
    for idx, (ratio, c) in enumerate(ratios):
        if ratio <= 0.0:
            p_star = 0.0
            break
        if cum_cost + c > total_budget:
            p_star = ratio
            break
        cum_cost += c
    else:
        p_star = 0.0
    return max(0.0, p_star)


def run_random_routing(
    stream: List[QueryRecord],
    realized_costs: List[float],
    target_corrects: List[int],
    target_budget: float,
    q_init: float,
    eta: float = 0.05,
    online: bool = True,
    seed: int = 42,
) -> List[StepOutcome]:
    """
    Unbiased Random Routing baseline:
    Draws u_t ~ Uniform(0, 1) independently of query features and cost, and escalates iff u_t < q_t.
    - online=False: static i.i.d. Bernoulli(q_init) escalation.
    - online=True: adapts escalation probability q_t in [0, 1] online via projected dual ascent
      on excess spend (spend - target_budget) without any feature or cost weighting.
    """
    import random as _random
    rng = _random.Random(seed)
    p = max(0.0, min(1.0, 1.0 - q_init))
    outcomes: List[StepOutcome] = []
    for rec, kc_real, t_corr in zip(stream, realized_costs, target_corrects):
        q_t = max(0.0, min(1.0, 1.0 - p))
        if rng.random() < q_t:
            spend = kc_real
            corr = t_corr
            act = "escalate"
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))
        if online:
            p = max(0.0, min(1.0, p + eta * (spend - target_budget)))
    return outcomes


def run_static_threshold(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    p_static: float,
    uniform_cost: bool = False,
) -> List[StepOutcome]:
    """Static threshold baseline: never adapts p online."""
    outcomes: List[StepOutcome] = []
    for rec, v, kc_hat, kc_real, t_corr in zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    ):
        score = v if uniform_cost else (v / max(kc_hat, 1e-6))
        if score > p_static:
            outcomes.append(StepOutcome(
                qid=rec.qid, domain=rec.domain, action="escalate",
                correct=t_corr, c_correct=rec.c_correct,
                realized_cost=kc_real, price=p_static,
            ))
        else:
            outcomes.append(StepOutcome(
                qid=rec.qid, domain=rec.domain, action="keep",
                correct=rec.c_correct, c_correct=rec.c_correct,
                realized_cost=0.0, price=p_static,
            ))
    return outcomes


def run_online_walrasian(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float,
    eta: float = 0.08,
    uniform_cost: bool = False,
    decay_power: float = 0.0,
) -> List[StepOutcome]:
    """
    Solution A: Online Cost-Weighted Walrasian Market (Eqs. 7-9).
    Uses constant step size eta (decay_power=0) for non-stationary shift tracking,
    or diminishing eta_t = eta / (1 + t)^decay_power for stationary convergence.
    """
    p = max(0.0, p_init)
    outcomes: List[StepOutcome] = []
    for t, (rec, v, kc_hat, kc_real, t_corr) in enumerate(zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    )):
        if uniform_cost:
            escalate = v > p
        else:
            escalate = (v - p * kc_hat) > 0.0

        if escalate:
            spend = kc_real
            corr = t_corr
            act = "escalate"
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))

        eta_t = eta / ((1.0 + 0.01 * t) ** decay_power) if decay_power > 0.0 else eta
        p = max(0.0, p + eta_t * (spend - target_budget))
    return outcomes


def run_online_walrasian_adaptive(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float,
    eta: float = 0.08,
    ema_rho: float = 0.15,
    cusum_slack: float = 0.20,
    cusum_thresh: float = 3.5,
) -> List[StepOutcome]:
    """
    Fix 3 (Scale-Invariant, EMA-Smoothed, CUSUM-Reset Adaptive Tatonnement):
    - Budget-normalized excess spend g_t = (spend - B) / B (unit/scale invariant)
    - Short EMA smoothing filters single-query token-length spikes
    - Diminishing step size eta_t = eta / sqrt(1 + 0.05 * tau) eliminates stationary oscillation
    - CUSUM change-point detector resets tau <- 0 on sustained shift for fast Regime B tracking
    """
    p = max(0.01, p_init)
    p_scale = max(0.1, p_init)
    ema_g = 0.0
    tau = 0
    s_pos = 0.0
    s_neg = 0.0
    outcomes: List[StepOutcome] = []

    for rec, v, kc_hat, kc_real, t_corr in zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    ):
        if (v - p * kc_hat) > 0.0:
            spend = kc_real
            corr = t_corr
            act = "escalate"
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))

        # Unbiased budget-normalized excess spend (EMA smooths spikes without clipping bias)
        g_t = (spend - target_budget) / max(target_budget, 1e-6)
        ema_g = (1.0 - ema_rho) * ema_g + ema_rho * g_t

        # CUSUM change-point check on normalized spend drift
        s_pos = max(0.0, s_pos + g_t - cusum_slack)
        s_neg = max(0.0, s_neg - g_t - cusum_slack)
        if s_pos > cusum_thresh or s_neg > cusum_thresh:
            tau = 0
            s_pos = 0.0
            s_neg = 0.0
        else:
            tau += 1

        # Dampened, scale-normalized step size (caps effective step to prevent oscillation)
        eta_eff = min(eta, 0.10) / math.sqrt(1.0 + 0.03 * tau)
        p = max(0.0, p + eta_eff * max(p, p_scale) * ema_g)
    return outcomes


def _posterior_after_sc1(e_c: float, m_wrong: float = 4.0) -> Tuple[float, float, float]:
    """
    Label-free Bayesian posterior for 1 extra cheap sample (SC-1).
    Returns: (p_agree, e_c_given_agree, e_c_given_disagree)
    """
    e = max(0.01, min(0.99, e_c))
    p_corr = 1.0 - e
    p_both_corr = p_corr * p_corr
    p_both_same_wrong = (e * e) / m_wrong
    p_agree = p_both_corr + p_both_same_wrong
    e_agree = 1.0 - (p_both_corr / max(p_agree, 1e-9))

    p_disagree = max(1e-9, 1.0 - p_agree)
    # Probability that 1st sample is correct given C1 != C2
    p_c1_corr_given_disagree = (p_corr * e) / p_disagree
    e_disagree = 1.0 - min(0.99, p_c1_corr_given_disagree)
    return p_agree, e_agree, e_disagree


def run_online_walrasian_voi(
    stream: List[QueryRecord],
    p_d_list: List[float],
    u_p_list: List[float],
    alpha: float,
    pred_costs_t: List[float],
    realized_costs_t: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float,
    eta: float = 0.08,
    m_wrong: float = 4.0,
    sc1_calibrator=None,
    latency_overhead: float = 0.0,
    voi_margin: float = 0.0,
) -> List[StepOutcome]:
    """
    Solution A + Adaptive Value of Information (VoI) Extension (Section 3.1).
    Competing actions priced by p^(t):
      1. Keep C: net surplus = 0
      2. Escalate directly to T: net surplus = v_hat - p * k_hat_T
      3. Draw 1 extra cheap sample (SC-1) and re-score:
         expected net surplus = -p * (k_hat_C + latency_overhead)
           + p_agree * max(0, v_agree - p * k_hat_T)
           + (1 - p_agree) * max(0, v_disagree - p * k_hat_T)
    Optional Fix 1:
      - sc1_calibrator: label-free empirical posterior calibrator fitted on val split
      - latency_overhead: fixed sequential round-trip overhead cost for SC-1
      - voi_margin: minimum surplus gain required to trigger SC-1 over direct/keep
    """
    p = max(0.0, p_init)
    outcomes: List[StepOutcome] = []

    for rec, p_d, u_p, kt_hat, kt_real, t_corr in zip(
        stream, p_d_list, u_p_list, pred_costs_t, realized_costs_t, target_corrects
    ):
        v_direct = p_d - alpha * u_p
        s_keep = 0.0
        s_direct = v_direct - p * kt_hat

        if sc1_calibrator is not None:
            p_agree, e_agree, e_disagree = sc1_calibrator.predict(p_d)
        else:
            p_agree, e_agree, e_disagree = _posterior_after_sc1(p_d, m_wrong=m_wrong)

        v_agree = e_agree - alpha * u_p
        v_disagree = e_disagree - alpha * u_p
        s_voi = (
            -p * (rec.pred_cost_c + latency_overhead)
            + p_agree * max(0.0, v_agree - p * kt_hat)
            + (1.0 - p_agree) * max(0.0, v_disagree - p * kt_hat)
        )

        if s_voi > max(s_keep, s_direct) + voi_margin:
            # Execute SC-1: pay cost_c, observe agreement, then decide
            v_post = v_agree if rec.c_agree_c2 == 1 else v_disagree
            if (v_post - p * kt_hat) > 0.0:
                spend = rec.cost_c + kt_real
                corr = t_corr
                act = "resample_escalate"
            else:
                spend = rec.cost_c
                corr = rec.c_correct
                act = "resample_keep"
        elif s_direct > s_keep:
            spend = kt_real
            corr = t_corr
            act = "escalate"
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))
        p = max(0.0, p + eta * (spend - target_budget))
    return outcomes


def run_uniform_resample_walrasian(
    stream: List[QueryRecord],
    p_d_list: List[float],
    u_p_list: List[float],
    alpha: float,
    pred_costs_t: List[float],
    realized_costs_t: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float,
    eta: float = 0.08,
    m_wrong: float = 4.0,
) -> List[StepOutcome]:
    """
    Non-adaptive resampling baseline ("Ours + 1 extra"):
    Pays cost_c on EVERY query to draw SC-1, then uses posterior valuation with Walrasian price.
    """
    p = max(0.0, p_init)
    outcomes: List[StepOutcome] = []

    for rec, p_d, u_p, kt_hat, kt_real, t_corr in zip(
        stream, p_d_list, u_p_list, pred_costs_t, realized_costs_t, target_corrects
    ):
        _, e_agree, e_disagree = _posterior_after_sc1(p_d, m_wrong=m_wrong)
        v_post = (e_agree if rec.c_agree_c2 == 1 else e_disagree) - alpha * u_p
        if (v_post - p * kt_hat) > 0.0:
            spend = rec.cost_c + kt_real
            corr = t_corr
            act = "resample_escalate"
        else:
            spend = rec.cost_c
            corr = rec.c_correct
            act = "resample_keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))
        p = max(0.0, p + eta * (spend - target_budget))
    return outcomes


def run_online_fisher_2model(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    domain_budgets: Dict[str, float],
    global_budget: float,
    p_init: float,
    eta_p: float = 0.04,
    eta_beta: float = 0.06,
    ema_rho: float = 0.15,
) -> List[StepOutcome]:
    """
    Solution B: Online Cost-Weighted Fisher Market for a 2-model cascade (C vs T)
    serving multiple domains with per-domain budget entitlements B_i.
    - Uses unbiased budget-normalized EMA smoothing + diminishing step sizes for
      both global clearing price p_T^(t) and per-domain pacing multipliers beta_i^(t),
      eliminating pacing oscillation on variable-length queries.
    - Decision rule (Eq. 11 with outside option m=0):
        escalate iff beta_i^(t) * v_hat / (p_T^(t) * k_hat) > 1
    """
    p = max(0.05, p_init)
    betas: Dict[str, float] = {d: 1.0 for d in domain_budgets}
    ema_dom: Dict[str, float] = {d: 0.0 for d in domain_budgets}
    dom_steps: Dict[str, int] = {d: 0 for d in domain_budgets}
    ema_p = 0.0
    outcomes: List[StepOutcome] = []

    for t, (rec, v, kc_hat, kc_real, t_corr) in enumerate(zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    )):
        dom = rec.domain
        beta = betas.get(dom, 1.0)
        b_i = domain_budgets.get(dom, global_budget)

        # Bang-per-buck with pacing (Eq. 11)
        bpb = (beta * v) / max(p * kc_hat, 1e-6)
        if bpb > 1.0 and v > 0.0:
            spend = kc_real
            corr = t_corr
            act = "escalate"
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=dom, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p / max(beta, 1e-6),
        ))

        # Unbiased EMA-smoothed global clearing price update
        g_p = (spend - global_budget) / max(global_budget, 1e-6)
        ema_p = (1.0 - ema_rho) * ema_p + ema_rho * g_p
        eta_p_t = eta_p / math.sqrt(1.0 + 0.01 * t)
        p = max(0.02, p + eta_p_t * max(p, 0.1) * ema_p)

        # Unbiased EMA-smoothed multiplicative dual pacing for domain i
        n_d = dom_steps.get(dom, 0)
        g_d = (b_i - spend) / max(b_i, 1e-6)
        ema_d = (1.0 - ema_rho) * ema_dom.get(dom, 0.0) + ema_rho * g_d
        ema_dom[dom] = ema_d
        dom_steps[dom] = n_d + 1
        eta_b_t = eta_beta / math.sqrt(1.0 + 0.015 * n_d)
        delta = max(-0.25, min(0.25, eta_b_t * ema_d))
        betas[dom] = max(0.05, min(20.0, beta * math.exp(delta)))

    return outcomes


def run_online_walrasian_multimodel(
    stream: List[QueryRecord],
    vals_mid: List[float],
    vals_front: List[float],
    budget_mid: float,
    budget_front: float,
    p_mid_init: float = 0.25,
    p_front_init: float = 0.35,
    eta: float = 0.06,
) -> List[StepOutcome]:
    """Solution A for 3-tier cascade (C, T_mid, T_front) with per-model budgets."""
    p_mid = max(0.0, p_mid_init)
    p_front = max(0.0, p_front_init)
    outcomes: List[StepOutcome] = []

    for rec, vm, vf in zip(stream, vals_mid, vals_front):
        s0 = 0.0
        sm = vm - p_mid * rec.pred_cost_t_mid
        sf = vf - p_front * rec.pred_cost_t_front

        if sf >= sm and sf > s0:
            act, corr = "front", rec.t_front_correct
            spend_mid, spend_front = 0.0, rec.cost_t_front
            active_p = p_front
        elif sm > s0:
            act, corr = "mid", rec.t_mid_correct
            spend_mid, spend_front = rec.cost_t_mid, 0.0
            active_p = p_mid
        else:
            act, corr = "keep", rec.c_correct
            spend_mid, spend_front = 0.0, 0.0
            active_p = 0.0

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend_mid + spend_front, price=active_p,
        ))
        p_mid = max(0.0, p_mid + eta * (spend_mid - budget_mid))
        p_front = max(0.0, p_front + eta * (spend_front - budget_front))

    return outcomes


def run_online_fisher_multimodel(
    stream: List[QueryRecord],
    vals_mid: List[float],
    vals_front: List[float],
    domain_budget_shares: Dict[str, float],
    budget_mid: float,
    budget_front: float,
    p_mid_init: float = 0.25,
    p_front_init: float = 0.35,
    eta_p: float = 0.04,
    eta_beta: float = 0.06,
    ema_rho: float = 0.15,
) -> List[StepOutcome]:
    """
    Solution B for 3-tier cascade (C, T_mid, T_front) shared across N domains.
    Uses Walras' Law + unbiased EMA-smoothed diminishing-step pacing.
    """
    p_mid = max(0.02, p_mid_init)
    p_front = max(0.02, p_front_init)
    betas: Dict[str, float] = {d: 1.0 for d in domain_budget_shares}
    ema_dom: Dict[str, float] = {d: 0.0 for d in domain_budget_shares}
    dom_steps: Dict[str, int] = {d: 0 for d in domain_budget_shares}
    ema_mid = 0.0
    ema_front = 0.0
    outcomes: List[StepOutcome] = []

    for t, (rec, vm, vf) in enumerate(zip(stream, vals_mid, vals_front)):
        dom = rec.domain
        beta = betas.get(dom, 1.0)
        s0 = 0.0
        sm = beta * vm - p_mid * rec.pred_cost_t_mid
        sf = beta * vf - p_front * rec.pred_cost_t_front

        if sf >= sm and sf > s0:
            act, corr = "front", rec.t_front_correct
            spend_mid, spend_front = 0.0, rec.cost_t_front
            market_spend = p_front * rec.cost_t_front
            active_p = p_front
        elif sm > s0:
            act, corr = "mid", rec.t_mid_correct
            spend_mid, spend_front = rec.cost_t_mid, 0.0
            market_spend = p_mid * rec.cost_t_mid
            active_p = p_mid
        else:
            act, corr = "keep", rec.c_correct
            spend_mid, spend_front = 0.0, 0.0
            market_spend = 0.0
            active_p = 0.0

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=dom, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend_mid + spend_front, price=active_p,
        ))

        total_supply_value = p_mid * budget_mid + p_front * budget_front
        b_i_market = domain_budget_shares.get(dom, 1.0) * total_supply_value
        n_d = dom_steps.get(dom, 0)
        g_d = (b_i_market - market_spend) / max(total_supply_value, 1e-4)
        ema_d = (1.0 - ema_rho) * ema_dom.get(dom, 0.0) + ema_rho * g_d
        ema_dom[dom] = ema_d
        dom_steps[dom] = n_d + 1
        eta_b_t = eta_beta / math.sqrt(1.0 + 0.015 * n_d)
        delta = max(-0.25, min(0.25, eta_b_t * ema_d))
        betas[dom] = max(0.05, min(20.0, beta * math.exp(delta)))

        eta_p_t = eta_p / math.sqrt(1.0 + 0.01 * t)
        ema_mid = (1.0 - ema_rho) * ema_mid + ema_rho * ((spend_mid - budget_mid) / max(budget_mid, 1e-6))
        ema_front = (1.0 - ema_rho) * ema_front + ema_rho * ((spend_front - budget_front) / max(budget_front, 1e-6))
        p_mid = max(0.02, p_mid + eta_p_t * max(p_mid, 0.1) * ema_mid)
        p_front = max(0.02, p_front + eta_p_t * max(p_front, 0.1) * ema_front)

    return outcomes


def run_online_ql_fisher_2model(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    tenant_budgets: Dict[str, float],
    global_supply: float,
    p_init: float,
    pacing_mode: str = "spend_usd",
    eta_p: float = 0.04,
    eta_beta: float = 0.08,
    p_min: float = 0.0,
    beta_min: float = 1e-3,
    per_tenant_clock: bool = True,
) -> List[StepOutcome]:
    """
    Section 3.3 & Algorithm 1 (Solution C: Online Quasi-Linear Fisher Market):
    - Unified Per-Query Decision Rule (Eq. 14):
        escalate iff beta_g^(t) * v_hat(phi_t) - p_T^(t) * k_hat_T(phi_t) > 0
      with hard upper bound beta_g^(t) in [beta_min, 1.0]!
    - Prevents "budget dumping" on easy traffic: when tenant g underspends B_g,
      beta_g clips at 1.0 rather than inflating > 1, saving unspent API dollars.
    - Supports three pacing modes for testing Section 3.3 / Algorithm 1:
      1. "spend_usd" (Unit-consistent Option B): tracks actual dollar spend k_T(x_t) - B_g
         via shadow price mu_g >= 0, beta_g = 1 / (1 + mu_g).
      2. "spend_eq17_raw" (Literal Eq. 17 diagnostic): uses p_T * k_T - B_g directly to
         test dimensional sensitivity when B_g is given in USD while p_T != 1.
      3. "qleg_log" (Option A, Eq. 16): log-space mirror descent on QL-EG dual, scaling
         tenant share w_g = B_g / global_supply into market units B_g_mkt = w_g * max(p, p_init) * global_supply.
    """
    p = max(p_min, p_init)
    betas: Dict[str, float] = {g: 1.0 for g in tenant_budgets}
    mus: Dict[str, float] = {g: 0.0 for g in tenant_budgets}
    outcomes: List[StepOutcome] = []

    for rec, v, kc_hat, kc_real, t_corr in zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    ):
        g = rec.domain
        beta_g = betas.get(g, 1.0)

        # Unified QL-Fisher decision rule (Eq. 14): m=0 gives 0, m=1 gives beta_g * v - p * k_hat
        if (beta_g * v - p * kc_hat) > 0.0:
            spend = kc_real
            corr = t_corr
            act = "escalate"
            v_realized = v
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"
            v_realized = 0.0

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=g, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))

        # Model clearing price update (Eq. 15, with optional reservation floor p_min)
        p = max(p_min, p + eta_p * (spend - global_supply))

        # Tenant pacing multiplier update (Algorithm 1, Lines 15-18)
        targets = [g] if per_tenant_clock else list(tenant_budgets.keys())
        for tenant in targets:
            is_curr = 1.0 if tenant == g else 0.0
            b_val = tenant_budgets[tenant] if per_tenant_clock else (tenant_budgets[tenant] / max(len(tenant_budgets), 1))
            if pacing_mode == "spend_usd":
                # Unit-consistent Option B: realized USD spend vs USD budget B_g
                mu_new = max(0.0, mus[tenant] + eta_beta * (spend * is_curr - b_val))
                mus[tenant] = mu_new
                betas[tenant] = max(beta_min, min(1.0, 1.0 / (1.0 + mu_new)))
            elif pacing_mode == "spend_eq17_raw":
                # Literal Eq. 17 without unit conversion: p * k - B_g
                mu_new = max(0.0, mus[tenant] + eta_beta * (p * spend * is_curr - b_val))
                mus[tenant] = mu_new
                betas[tenant] = max(beta_min, min(1.0, 1.0 / (1.0 + mu_new)))
            elif pacing_mode == "qleg_log":
                # Option A (Eq. 16): log-space QL-EG update with market-value unit alignment
                b_mkt = b_val * max(p, 0.05)
                grad = b_mkt - betas[tenant] * v_realized * is_curr
                step = max(-0.3, min(0.3, eta_beta * grad))
                betas[tenant] = max(beta_min, min(1.0, betas[tenant] * math.exp(step)))

    return outcomes


def run_online_walrasian_concurrency(
    stream: List[QueryRecord],
    valuations: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float,
    eta: float = 0.05,
    inflight_lag: int = 50,
    optimistic: bool = True,
) -> List[StepOutcome]:
    """
    Section 4.1 (High Concurrency — Optimistic Settlement vs Delayed Settlement):
    When `inflight_lag` queries are concurrently in flight, realized cost k_m*(x_t) only
    becomes known at step t + inflight_lag.
    - Delayed settlement (`optimistic=False`): updates p only when query completes at t + L.
    - Optimistic settlement (`optimistic=True`): updates p immediately upon dispatch using
      predicted cost k_hat_m*(phi_t), then applies residualeta * (k_real - k_hat) at t + L.
    """
    p = max(0.0, p_init)
    outcomes: List[StepOutcome] = []
    # Queue of scheduled completion updates: completion_step -> delta_cost_term
    pending: Dict[int, float] = {}

    for t, (rec, v, kc_hat, kc_real, t_corr) in enumerate(zip(
        stream, valuations, pred_costs, realized_costs, target_corrects
    )):
        # Apply any completions finishing right before step t's dispatch
        if t in pending:
            p = max(0.0, p + eta * pending.pop(t))

        if (v - p * kc_hat) > 0.0:
            spend_real = kc_real
            spend_pred = kc_hat
            corr = t_corr
            act = "escalate"
        else:
            spend_real = 0.0
            spend_pred = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend_real, price=p,
        ))

        comp_t = t + max(1, inflight_lag)
        if optimistic:
            # Immediate optimistic update on dispatch
            p = max(0.0, p + eta * (spend_pred - target_budget))
            # Asynchronous residual correction upon completion
            pending[comp_t] = pending.get(comp_t, 0.0) + (spend_real - spend_pred)
        else:
            # Pure delayed update upon completion
            pending[comp_t] = pending.get(comp_t, 0.0) + (spend_real - target_budget)

    return outcomes


def run_bandit_market_hybrid_2model(
    stream: List[QueryRecord],
    p_d_list: List[float],
    u_p_list: List[float],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    tenant_budgets: Dict[str, float],
    global_supply: float,
    p_init: float,
    alpha_init: float = 0.2,
    feedback_prob: float = 0.10,
    prior_std: float = 0.60,
    obs_std: float = 0.45,
    eta_p: float = 0.04,
    eta_beta: float = 0.08,
    p_min: float = 0.0,
    seed: int = 123,
) -> Tuple[List[StepOutcome], Dict[str, float]]:
    """
    Section 8.2 (Bandit-Market Hybrid, Eq. 20):
    Keeps the QL-Fisher price/pacing loop (p^(t), beta_g^(t)) untouched while maintaining
    a 1D conjugate Gaussian Thompson Sampling posterior over per-domain scalars alpha_g^(t),
    warm-started at alpha_init and updated ONLY when partial online feedback (e.g. unit test
    on `feedback_prob` = 10% of escalated queries) is observed.

    Observation model on verified escalated queries:
      Realized gain g_t = s(x_t) - c(x_t) approx p_hat_D(phi_t) - alpha_g * u_hat_P(phi_t)
      => y_t = p_hat_D(phi_t) - g_t approx alpha_g * u_hat_P(phi_t) + eps_t.
    """
    import random as _random
    rng = _random.Random(seed)

    p = max(p_min, p_init)
    betas: Dict[str, float] = {g: 1.0 for g in tenant_budgets}
    mus_pace: Dict[str, float] = {g: 0.0 for g in tenant_budgets}

    # 1D Gaussian posterior N(alpha_mean[g], 1 / alpha_prec[g]) per domain g
    init_prec = 1.0 / max(prior_std * prior_std, 1e-6)
    obs_var = max(obs_std * obs_std, 1e-6)
    alpha_mean: Dict[str, float] = {g: alpha_init for g in tenant_budgets}
    alpha_prec: Dict[str, float] = {g: init_prec for g in tenant_budgets}

    outcomes: List[StepOutcome] = []

    for rec, p_d, u_p, kc_hat, kc_real, t_corr in zip(
        stream, p_d_list, u_p_list, pred_costs, realized_costs, target_corrects
    ):
        g = rec.domain
        beta_g = betas.get(g, 1.0)

        # Thompson sample alpha_g^(t) from 1D posterior (clamped to [0.0, 3.0])
        std_g = 1.0 / math.sqrt(alpha_prec[g])
        alpha_sample = max(0.0, min(3.0, rng.gauss(alpha_mean[g], std_g)))
        v_hat = p_d - alpha_sample * u_p

        if (beta_g * v_hat - p * kc_hat) > 0.0:
            spend = kc_real
            corr = t_corr
            act = "escalate"
            # Partial online verification (e.g. 10% of escalated queries get unit-tested)
            if rng.random() < feedback_prob and u_p > 0.02:
                realized_gain = float(t_corr - rec.c_correct)
                y_obs = p_d - realized_gain  # noisy observation of alpha_g * u_p
                old_prec = alpha_prec[g]
                new_prec = old_prec + (u_p * u_p) / obs_var
                alpha_mean[g] = max(
                    0.0,
                    min(3.0, (old_prec * alpha_mean[g] + (u_p * y_obs) / obs_var) / new_prec),
                )
                alpha_prec[g] = new_prec
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=g, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))

        # Untouched QL-Fisher Option B dual price & pacing loop
        p = max(p_min, p + eta_p * (spend - global_supply))
        b_val = tenant_budgets[g]
        mu_new = max(0.0, mus_pace[g] + eta_beta * (spend - b_val))
        mus_pace[g] = mu_new
        betas[g] = max(1e-3, min(1.0, 1.0 / (1.0 + mu_new)))

    return outcomes, dict(alpha_mean)


def run_contextual_bwk_2model(
    stream: List[QueryRecord],
    pred_costs: List[float],
    realized_costs: List[float],
    target_corrects: List[int],
    target_budget: float,
    p_init: float = 0.20,
    feedback_prob: float = 0.10,
    ucb_beta: float = 0.60,
    l2_reg: float = 2.0,
    eta_p: float = 0.04,
    seed: int = 123,
) -> List[StepOutcome]:
    """
    Cold-Start Contextual Bandit with Knapsacks (LinUCB-BwK) Baseline:
    Has NO offline two-head prior; must learn a d-dimensional linear gain model
    E[g | phi] = theta^T phi online from scratch using only `feedback_prob` (10%)
    partial online feedback, coupled with dual budget price p^(t).
    """
    import random as _random
    rng = _random.Random(seed)
    d = len(stream[0].features)
    # Maintain A_inv = (lambda I + sum phi phi^T)^{-1} via Sherman-Morrison and b = sum phi * g_real
    A_inv = [[(1.0 / l2_reg if i == j else 0.0) for j in range(d)] for i in range(d)]
    b_vec = [0.0] * d
    theta = [0.0] * d

    p = max(0.0, p_init)
    outcomes: List[StepOutcome] = []

    for rec, kc_hat, kc_real, t_corr in zip(stream, pred_costs, realized_costs, target_corrects):
        phi = rec.features
        # Compute UCB optimistic gain: theta^T phi + ucb_beta * sqrt(phi^T A_inv phi)
        mean_g = sum(theta[j] * phi[j] for j in range(d))
        Ainv_phi = [sum(A_inv[i][j] * phi[j] for j in range(d)) for i in range(d)]
        quad = max(0.0, sum(phi[i] * Ainv_phi[i] for i in range(d)))
        v_ucb = mean_g + ucb_beta * math.sqrt(quad)

        if (v_ucb - p * kc_hat) > 0.0:
            spend = kc_real
            corr = t_corr
            act = "escalate"
            if rng.random() < feedback_prob:
                g_obs = float(t_corr - rec.c_correct)
                # Sherman-Morrison rank-1 update to A_inv
                denom = 1.0 + quad
                for i in range(d):
                    b_vec[i] += phi[i] * g_obs
                    for j in range(d):
                        A_inv[i][j] -= (Ainv_phi[i] * Ainv_phi[j]) / denom
                theta = [sum(A_inv[i][j] * b_vec[j] for j in range(d)) for i in range(d)]
        else:
            spend = 0.0
            corr = rec.c_correct
            act = "keep"

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=rec.domain, action=act,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=p,
        ))
        p = max(0.0, p + eta_p * (spend - target_budget))

    return outcomes


def run_bandit_market_hybrid_specialists(
    stream: List[QueryRecord],
    p_d_list: List[float],
    u_p_list: List[float],
    specialist_corrects: Dict[str, List[int]],
    pred_costs: List[float],
    realized_costs: List[float],
    tenant_budgets: Dict[str, float],
    supply_per_model: Dict[str, float],
    alpha_init: float = 0.80,
    feedback_prob: float = 0.10,
    use_bandit_updates: bool = True,
    eta_p: float = 0.04,
    eta_beta: float = 0.08,
    seed: int = 123,
) -> Tuple[List[StepOutcome], Dict[Tuple[str, str], float]]:
    """
    Section 8.2 (Horizontal Specialization via Bandit-Market Hybrid):
    Routes across M=2 specialist target models (e.g. "T_math_spec", "T_code_spec") plus m=0 ("keep C").
    Both targets start with identical symmetric prior alpha_{g,m}^(0) = alpha_init.
    With 10% online verification feedback, Thompson Sampling over per-(domain, model) scalars
    alpha_{g,m}^(t) learns which model specializes in which domain while QL-Fisher prices/paces budgets.
    """
    import random as _random
    rng = _random.Random(seed)
    models = sorted(supply_per_model.keys())
    prices = {m: 0.20 for m in models}
    betas = {g: 1.0 for g in tenant_budgets}
    mus_pace = {g: 0.0 for g in tenant_budgets}

    alpha_mean: Dict[Tuple[str, str], float] = {
        (g, m): alpha_init for g in tenant_budgets for m in models
    }
    alpha_prec: Dict[Tuple[str, str], float] = {
        (g, m): 1.0 / (0.65 * 0.65) for g in tenant_budgets for m in models
    }
    obs_var = 0.45 * 0.45
    outcomes: List[StepOutcome] = []

    for idx, (rec, p_d, u_p, kc_hat, kc_real) in enumerate(zip(
        stream, p_d_list, u_p_list, pred_costs, realized_costs
    )):
        g = rec.domain
        beta_g = betas[g]

        best_m = "keep"
        best_surplus = 0.0
        for m in models:
            if use_bandit_updates:
                std_gm = 1.0 / math.sqrt(alpha_prec[(g, m)])
                a_gm = max(0.0, min(3.0, rng.gauss(alpha_mean[(g, m)], std_gm)))
            else:
                a_gm = alpha_mean[(g, m)]
            v_gm = p_d - a_gm * u_p
            surplus = beta_g * v_gm - prices[m] * kc_hat
            if surplus > best_surplus:
                best_surplus = surplus
                best_m = m

        if best_m == "keep":
            spend = 0.0
            corr = rec.c_correct
        else:
            spend = kc_real
            corr = specialist_corrects[best_m][idx]
            if use_bandit_updates and rng.random() < feedback_prob and u_p > 0.02:
                realized_gain = float(corr - rec.c_correct)
                y_obs = p_d - realized_gain
                old_p = alpha_prec[(g, best_m)]
                new_p = old_p + (u_p * u_p) / obs_var
                alpha_mean[(g, best_m)] = max(
                    0.0,
                    min(3.0, (old_p * alpha_mean[(g, best_m)] + (u_p * y_obs) / obs_var) / new_p),
                )
                alpha_prec[(g, best_m)] = new_p

        outcomes.append(StepOutcome(
            qid=rec.qid, domain=g, action=best_m,
            correct=corr, c_correct=rec.c_correct,
            realized_cost=spend, price=prices[best_m] if best_m != "keep" else 0.0,
        ))

        for m in models:
            m_spend = spend if best_m == m else 0.0
            prices[m] = max(0.02, prices[m] + eta_p * (m_spend - supply_per_model[m]))

        mu_new = max(0.0, mus_pace[g] + eta_beta * (spend - tenant_budgets[g]))
        mus_pace[g] = mu_new
        betas[g] = max(1e-3, min(1.0, 1.0 / (1.0 + mu_new)))

    return outcomes, dict(alpha_mean)
