"""
Comprehensive Metric Suite (Table 2, Section 4.2)

Implements:
- Efficiency:
  * Cost-Normalized Lift (lift_cost): integral of (Acc(pi, c) - Acc_rand(c)) dc / c_max
  * Oracle-Normalized Lift (NGR): (Acc(pi, c) - Acc_rand(c)) / (Acc_oracle(c) - Acc_rand(c))
  * Cost Savings at Target Quality (CSTQ-delta)
- Risk:
  * Risk-Adjusted Lift under g_gamma = I[g=1] - gamma * I[g=-1]
  * Repair-to-Damage Ratio (RDR = Repairs / Damages)
- Online:
  * Budget Drift: |avg_spend - B| / B
  * Hindsight Regret: Acc(p*) - Acc(p^(t))
- Fairness:
  * Worst-Domain Lift (MinLift = min_i lift_i)
  * Nash Social Welfare (NSW = prod_i u_i^{B_i}, plus log-NSW)
  * Max Envy: max_{i,j} (u_i(x_j)/B_j - u_i(x_i)/B_i)_+
  * Jain's Index: (sum r_i)^2 / (N * sum r_i^2)
- Trade-off:
  * Price of Fairness (PoF)
"""

from __future__ import annotations
import math
from typing import Dict, List, Tuple
from simulator import QueryRecord
from markets import StepOutcome


def summarize_outcomes(outcomes: List[StepOutcome], target_budget: float, gamma: float = 2.0) -> Dict[str, float]:
    n = len(outcomes)
    if n == 0:
        return {}
    acc = sum(o.correct for o in outcomes) / n
    acc_c = sum(o.c_correct for o in outcomes) / n
    avg_cost = sum(o.realized_cost for o in outcomes) / n
    repairs = sum(1 for o in outcomes if o.c_correct == 0 and o.correct == 1)
    damages = sum(1 for o in outcomes if o.c_correct == 1 and o.correct == 0)
    rdr = repairs / max(damages, 1)
    risk_adj_gain = (repairs - gamma * damages) / n
    budget_drift = abs(avg_cost - target_budget) / max(target_budget, 1e-9)
    esc_rate = sum(1 for o in outcomes if o.action in ("escalate", "resample_escalate", "mid", "front")) / n
    resample_rate = sum(1 for o in outcomes if o.action in ("resample_keep", "resample_escalate")) / n
    return {
        "acc": acc,
        "acc_c": acc_c,
        "gain": acc - acc_c,
        "avg_cost": avg_cost,
        "budget_drift": budget_drift,
        "repairs": repairs,
        "damages": damages,
        "rdr": rdr,
        "risk_adj_gain": risk_adj_gain,
        "esc_rate": esc_rate,
        "resample_rate": resample_rate,
    }


def compute_random_baseline_acc(
    records: List[QueryRecord],
    target_corrects: List[int],
    realized_costs: List[float],
    cost_budget: float,
) -> float:
    """Expected accuracy of random escalation at average cost `cost_budget`."""
    n = len(records)
    acc_c = sum(r.c_correct for r in records) / n
    acc_t = sum(target_corrects) / n
    mean_cost_t = sum(realized_costs) / n
    frac = min(1.0, max(0.0, cost_budget / max(mean_cost_t, 1e-9)))
    return acc_c + frac * (acc_t - acc_c)


def compute_oracle_acc_at_cost(
    records: List[QueryRecord],
    target_corrects: List[int],
    realized_costs: List[float],
    cost_budget: float,
) -> float:
    """
    Theoretical oracle accuracy at cost budget `cost_budget`:
    knows exact realized gain g(x) = t_corr - c_corr and exact cost k(x),
    greedily escalates highest g(x) / k(x) queries (exact fractional knapsack).
    """
    n = len(records)
    acc_c = sum(r.c_correct for r in records) / n
    items = []
    for r, tc, kc in zip(records, target_corrects, realized_costs):
        g = tc - r.c_correct
        if g > 0:
            items.append((g / max(kc, 1e-9), g, kc))
    items.sort(key=lambda x: x[0], reverse=True)
    rem_budget = cost_budget * n
    total_gain = 0.0
    for ratio, g, kc in items:
        if rem_budget <= 0.0:
            break
        if kc <= rem_budget:
            total_gain += g
            rem_budget -= kc
        else:
            total_gain += g * (rem_budget / kc)
            rem_budget = 0.0
    return acc_c + total_gain / n


def compute_cost_curve_metrics(
    records: List[QueryRecord],
    target_corrects: List[int],
    realized_costs: List[float],
    curve_points: List[Tuple[float, float]],
    delta: float = 0.02,
) -> Dict[str, float]:
    """
    Given a list of (avg_cost, acc) points sorted by avg_cost, compute:
    - lift_cost: (1 / c_max) * integral_0^{c_max} (Acc(pi, c) - Acc_rand(c)) dc
    - mean_ngr: average Oracle-Normalized Lift (NGR) across interior budget points
    - cstq_delta: 1 - min{Cost(pi) : Acc(pi) >= Acc(T) - delta} / Cost(T)
    """
    n = len(records)
    acc_c = sum(r.c_correct for r in records) / n
    acc_t = sum(target_corrects) / n
    cost_t = sum(realized_costs) / n

    pts = sorted(curve_points, key=lambda x: x[0])
    # Anchor endpoints at (0, acc_c) and (cost_t, acc_t)
    if not pts or pts[0][0] > 1e-6:
        pts = [(0.0, acc_c)] + pts
    c_max = max(p[0] for p in pts)
    if c_max <= 1e-9:
        return {"lift_cost": 0.0, "mean_ngr": 0.0, "cstq_delta": 0.0}

    # Trapezoidal integration of (Acc(pi, c) - Acc_rand(c))
    area = 0.0
    for i in range(1, len(pts)):
        c0, a0 = pts[i - 1]
        c1, a1 = pts[i]
        r0 = compute_random_baseline_acc(records, target_corrects, realized_costs, c0)
        r1 = compute_random_baseline_acc(records, target_corrects, realized_costs, c1)
        area += 0.5 * ((a0 - r0) + (a1 - r1)) * (c1 - c0)
    lift_cost = area / c_max

    # NGR over interior points (10% to 85% of cost_t)
    ngrs = []
    for c, a in pts:
        if 0.08 * cost_t <= c <= 0.85 * cost_t:
            a_rand = compute_random_baseline_acc(records, target_corrects, realized_costs, c)
            a_orac = compute_oracle_acc_at_cost(records, target_corrects, realized_costs, c)
            denom = a_orac - a_rand
            if denom > 1e-6:
                ngrs.append((a - a_rand) / denom)
    mean_ngr = sum(ngrs) / len(ngrs) if ngrs else 0.0

    # CSTQ-delta: linear interpolation to find min cost where Acc >= Acc(T) - delta
    target_acc = acc_t - delta
    min_cost_at_target = cost_t
    for i in range(len(pts)):
        if pts[i][1] >= target_acc:
            if i == 0:
                min_cost_at_target = pts[0][0]
            else:
                c0, a0 = pts[i - 1]
                c1, a1 = pts[i]
                if a1 > a0 + 1e-9:
                    frac = (target_acc - a0) / (a1 - a0)
                    min_cost_at_target = c0 + frac * (c1 - c0)
                else:
                    min_cost_at_target = c1
            break
    cstq = max(0.0, 1.0 - min_cost_at_target / max(cost_t, 1e-9))

    return {
        "lift_cost": lift_cost,
        "mean_ngr": mean_ngr,
        "cstq_delta": cstq,
    }


def compute_fairness_metrics(
    outcomes: List[StepOutcome],
    domain_budgets: Dict[str, float],
    records_by_domain: Dict[str, List[QueryRecord]],
    target_corrects_by_domain: Dict[str, List[int]],
    realized_costs_by_domain: Dict[str, List[float]],
) -> Dict[str, float]:
    """
    Compute multi-domain fairness metrics from Table 2:
    - per_domain_lift, per_domain_spend, per_domain_esc
    - min_lift: min_i lift_i (Worst-Domain Lift)
    - nsw: prod_i u_i^{B_i / sum B} (geometric mean weighted by B_i, using u_i = max(1e-4, gain_i))
    - max_envy: max_{i,j} (u_i(x_j)/B_j - u_i(x_i)/B_i)_+
      where u_i(x_j) is approximated by domain i's utility if given domain j's spend-share allocation
    - jains_index: (sum r_i)^2 / (N * sum r_i^2) where r_i = spend_i / B_i
    """
    by_dom: Dict[str, List[StepOutcome]] = {}
    for o in outcomes:
        by_dom.setdefault(o.domain, []).append(o)

    domains = sorted(by_dom.keys())
    n_dom = len(domains)
    total_b = sum(domain_budgets.get(d, 1.0) for d in domains)

    lifts: Dict[str, float] = {}
    gains: Dict[str, float] = {}
    spends: Dict[str, float] = {}
    spend_ratios: List[float] = []
    esc_rates: Dict[str, float] = {}

    for d in domains:
        ds = by_dom[d]
        acc = sum(o.correct for o in ds) / len(ds)
        acc_c = sum(o.c_correct for o in ds) / len(ds)
        avg_spend = sum(o.realized_cost for o in ds) / len(ds)
        acc_rand = compute_random_baseline_acc(
            records_by_domain[d], target_corrects_by_domain[d], realized_costs_by_domain[d], avg_spend
        )
        # Domain lift: accuracy gain over cheap model (and also over random at same spend)
        gains[d] = acc - acc_c
        lifts[d] = acc - acc_c
        spends[d] = avg_spend
        esc_rates[d] = sum(1 for o in ds if o.action != "keep") / len(ds)
        b_i = max(domain_budgets.get(d, 1.0), 1e-6)
        spend_ratios.append(avg_spend / b_i)

    min_lift = min(lifts.values()) if lifts else 0.0

    # NSW over positive utility u_i = max(1e-4, gain_i)
    log_nsw = 0.0
    for d in domains:
        w = domain_budgets.get(d, 1.0) / max(total_b, 1e-9)
        u_i = max(1e-4, gains[d])
        log_nsw += w * math.log(u_i)
    nsw = math.exp(log_nsw)

    # Jain's fairness index on spend-to-budget ratios r_i = spend_i / B_i
    sum_r = sum(spend_ratios)
    sum_r2 = sum(r * r for r in spend_ratios)
    jains = (sum_r * sum_r) / (n_dom * max(sum_r2, 1e-12)) if n_dom > 0 else 1.0

    # Max Envy: compare spend-normalized utility across domains
    # Using spend allocation x_j: if domain i received domain j's spend rate, its utility scales
    # monotonically with spend; specifically, u_i(x_j)/B_j - u_i(x_i)/B_i
    # With equal budgets B_i = B, envy is directly max_{i,j} (r_j - r_i)_+ * (gain_i / max(r_i, 0.1))
    # More directly: approximate u_i(spend_j) via linear-concave scaling of domain i's achieved gain-per-dollar
    max_envy = 0.0
    for di in domains:
        bi = max(domain_budgets.get(di, 1.0), 1e-6)
        ui_xi = gains[di]
        # Domain i's marginal utility per dollar (from its own achieved gain/spend or baseline potential)
        rate_i = ui_xi / max(spends[di], 0.02)
        for dj in domains:
            bj = max(domain_budgets.get(dj, 1.0), 1e-6)
            # Utility domain i would value domain j's spend bundle at
            ui_xj = min(
                sum(target_corrects_by_domain[di]) / len(target_corrects_by_domain[di])
                - sum(r.c_correct for r in records_by_domain[di]) / len(records_by_domain[di]),
                rate_i * spends[dj],
            )
            envy = max(0.0, (ui_xj / bj) - (ui_xi / bi))
            if envy > max_envy:
                max_envy = envy

    return {
        "min_lift": min_lift,
        "nsw": nsw,
        "log_nsw": log_nsw,
        "jains_index": jains,
        "max_envy": max_envy,
        "mean_gain": sum(gains.values()) / max(n_dom, 1),
        "per_domain_gain": gains,
        "per_domain_spend": spends,
        "per_domain_esc": esc_rates,
    }


def price_of_fairness(lift_walrasian: float, lift_fisher: float) -> float:
    if abs(lift_walrasian) < 1e-9:
        return 0.0
    return (lift_walrasian - lift_fisher) / lift_walrasian
