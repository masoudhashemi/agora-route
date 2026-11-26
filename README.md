# Offline Evaluation Suite: Label-Free Online Market Routing for LLM Cascades

This repository contains a self-contained, zero-dependency Python offline test harness for validating the ideas, market mechanisms, and evaluation metrics proposed in [Label_Free_Online_Market_Routing_Formulation.pdf](Label_Free_Online_Market_Routing_Formulation.pdf).

## Requirements

- **Python 3.10+** (pure Python standard library only — no `numpy`, `scipy`, or `scikit-learn` required).

## How to Run

From the repository root (`c:\Users\smaso\Downloads\routing`):

```powershell
# Run the 11-experiment evaluation suite (21 automated checks)
& "C:\Users\smaso\AppData\Local\Python\bin\python.exe" "offline_eval\run_experiments.py"

# Generate the 5 publication-style SVG Pareto frontier plots in offline_eval/plots/
& "C:\Users\smaso\AppData\Local\Python\bin\python.exe" "offline_eval\generate_plots.py"
```

(Or simply `python offline_eval/run_experiments.py` if `python` points to Python 3.10+ on your `PATH`.)

### Outputs
- Prints the full benchmark tables, stress tests, and automated hypothesis checks (`PASS` / `FAIL`) to stdout.
- Writes the complete markdown report to `offline_eval/results_report.md`.

---

## Repository Structure & What the Code Contains

```text
routing/
├── Label_Free_Online_Market_Routing_Formulation.pdf   # Source technical working note
├── Label_Free_Online_Market_Routing_Formulation.tex   # Updated LaTeX source (with Section 8 & refinements)
├── README.md                                          # This file
├── TODO.md                                            # Pre-live checklist & roadmap before live serving tests
└── offline_eval/
    ├── simulator.py          # Synthetic-realistic logged query & teacher dataset generator
    ├── estimators.py         # Label-free estimation layer & cardinal calibration
    ├── markets.py            # Online Walrasian, Adaptive VoI, Fisher Market, and baselines
    ├── metrics.py            # Table 2 comprehensive evaluation metric suite
    ├── run_experiments.py    # End-to-end experiment runner (11 experiments, 21 checks)
    ├── generate_plots.py     # Zero-dependency SVG Pareto-optimal frontier plot generator
    ├── plots/                # Generated publication-style .svg Pareto figures (1–5)
    └── results_report.md     # Generated markdown report from the latest run
```

### Module Details

#### 1. `offline_eval/simulator.py` — Synthetic Benchmark & Logged Stream Simulator
Generates realistic logged query records (`QueryRecord`) across six benchmark profiles (`MMLU-Pro`, `MATH`, `MedQA`, `FinQA`, `CodeContests`, `LiveCodeBench`):
- **Latent difficulty & blind spots**: Models correlated error probabilities across the cheap model $C$, mid-tier target $T_{\text{mid}}$ (~68% accuracy, inverted-U expected gain), and frontier target $T_{\text{front}}$ (~90% accuracy), plus shared family-specific blind spots.
- **Offline teacher targets (label-free)**:
  - `d_binary_same`: Binary disagreement against a single same-family teacher (reproducing shared blind spots and ~83–88% saturation on `CodeContests`).
  - `d_soft_cross` & `u_teacher_cross`: Soft disagreement $d(x)$ and teacher uncertainty $u_P(x)$ from a cross-family $K$-ensemble teacher (Eqs. 3–4).
- **Resampling & variable costs**: Logs a second cheap sample (`c2_correct`, `c_agree_c2`) for SC-1 Adaptive VoI, along with log-normal realized token costs ($k_m$) and noisy predicted costs ($\hat{k}_m$).

#### 2. `offline_eval/estimators.py` — Estimation Layer (Section 2)
Pure-Python ML & calibration primitives:
- `SoftLogisticRegression`: L2-regularized logistic regression trained via Newton-Raphson / IRLS with soft binary cross-entropy, supporting post-hoc **temperature scaling** (`calibrate_temperature`) and **isotonic calibration** via PAVA (`calibrate_isotonic`).
- `ConfidenceBaseline`: Simple `1 - confidence` uncertainty ranker.
- `BinaryDisagreementEstimator`: Baseline from *Routing Without Labels* trained on single same-family binary disagreement $D(x)$.
- `TwoHeadSoftEstimator`: Decoupled two-head estimator predicting $\hat{p}_D(\phi) \approx e_C(\phi)$ and $\hat{u}_P(\phi) \approx e_P(\phi)$, with zero-retraining target-swappable valuation $\hat{v}_m(\phi) = \hat{p}_D(\phi) - \alpha_m \hat{u}_P(\phi)$ (Eq. 5).
- `SC1EmpiricalCalibrator`: Label-free empirical SC-1 posterior calibrator fitted on the validation split (`P(C1 = C2 | p_hat_D)` and `E[d_soft | p_hat_D, I[C1 != C2]]`).
- `CostPredictorHead`: Lightweight CPU log-linear ridge regression head $\hat{k}_m(\phi)$ (with Duan's smearing correction) trained on post-answer features $\phi(x)$ with zero accuracy labels (Section 2.4).
- `estimate_alpha_label_free`: Label-free auto-calibration of $\alpha_m$ using high-consensus teacher probes ($u_P \le 0.15$).
- `compute_ece`: Expected Calibration Error diagnostic for both heads.

#### 3. `offline_eval/markets.py` — Decision Layer & Market Mechanisms (Section 3 & 4)
- `find_optimal_price_for_budget`: Solves for the validation warm-start price $p^{(0)}$ or the offline hindsight optimal clearing price $p^*$.
- `run_static_threshold`: Static validation threshold / Baseten static-$\lambda$ baseline (lower bound).
- `run_online_walrasian`: **Solution A** — Online cost-weighted Walrasian market with projected dual ascent tâtonnement (Eqs. 7–9), plus a `uniform_cost=True` ablation mode.
- `run_online_walrasian_adaptive`: Scale-invariant, EMA-smoothed, CUSUM change-point-reset adaptive tâtonnement.
- `run_online_walrasian_voi`: **Solution A + Adaptive VoI** — Compares `keep C`, `escalate directly to T`, and `draw 1 extra cheap sample (SC-1) and re-score` using label-free posterior updates (supports `SC1EmpiricalCalibrator`, `latency_overhead`, and `voi_margin`).
- `run_uniform_resample_walrasian`: Non-adaptive `"Ours + 1 extra"` baseline that pays SC-1 on every query.
- `run_online_fisher_2model`: **Solution B** — Online cost-weighted Linear Fisher market ($\beta_g \in (0, \infty)$, "use-it-or-lose-it" for fixed sunk-cost GPU clusters, Eq. 11).
- `run_online_ql_fisher_2model`: **Solution C (Recommended Upgrade)** — Online Quasi-Linear Fisher market ($\beta_g \in (0, 1]$, Algorithm 1, Eqs. 14–17) preventing budget dumping on easy traffic; supports Option A (`qleg_log`), unit-consistent Option B (`spend_usd`), and literal unscaled Eq. 17 diagnostic (`spend_eq17_raw`).
- `run_online_walrasian_concurrency`: **Section 4.1** — High-concurrency serving simulation ($L$ in-flight queries) comparing naive delayed settlement against optimistic settlement ($\hat{k}_m(\phi_t)$ on dispatch + async residual $k_m - \hat{k}_m$ on completion).
- `run_bandit_market_hybrid_2model`, `run_bandit_market_hybrid_specialists`, & `run_contextual_bwk_2model`: **Section 8.2** — Bandit–Market Hybrid (untouched QL-Fisher price/pacing loop + 1D conjugate Gaussian Thompson Sampling on $\alpha_{gm}^{(t)}$ updated on `10%` partial online feedback) vs. cold-start $d$-dimensional Contextual Bandit with Knapsacks (`LinUCB-BwK`).
- `run_online_walrasian_multimodel` & `run_online_fisher_multimodel`: 3-tier model pool (`C`, `T_mid`, `T_front`) extensions enforcing Walras' Law across shared capacities.

#### 4. `offline_eval/metrics.py` — Comprehensive Metric Suite (Section 4.2, Table 2)
- **Efficiency**: Cost-Normalized Lift ($\overline{\text{lift}}_{\text{cost}}$), Oracle-Normalized Lift (`NGR`), Cost Savings at Target Quality (`CSTQ-δ`).
- **Risk**: Risk-Adjusted Gain ($g_\gamma = \mathbb{I}[g=1] - \gamma \mathbb{I}[g=-1]$) and Repair-to-Damage Ratio (`RDR`).
- **Online**: Budget Drift ($|\bar{k} - B|/B$) and Hindsight Regret ($\text{Acc}(p^*) - \text{Acc}(p^{(t)})$).
- **Fairness & Trade-off**: Worst-Domain Lift (`MinLift`), Nash Social Welfare (`NSW`), `Max Envy`, `Jain's Index`, and Price of Fairness (`PoF`).

#### 5. `offline_eval/run_experiments.py` — Experiment Suite
Runs 11 end-to-end experiments and 21 automated checks:
1. **Regime A — Estimation & Target Swapping (5-Seed Mean)**: Stationary i.i.d. evaluation across `MMLU-Pro`, `MATH`, `MedQA`, `FinQA` swapping $\alpha = 1.0$ (mid-tier) and $\alpha = 0.2$ (frontier) without retraining.
2. **Risk Aversion ($\gamma > 1$)**: Sweeps $\gamma \in [0.0, 2.5]$ on noisy mid-tier `MMLU-Pro` measuring RDR and $g_2$.
3. **Cost-Weighted vs. Uniform-Cost & Online Convergence**: 15 random stream permutations on `MATH` comparing Cost-Weighted Walrasian, Uniform-Cost Walrasian, Static Threshold, and Offline Hindsight Oracle $p^*$.
4. **Adaptive VoI (SC-1) Ablation**: Compares Direct Cascade, Uniform "+1 extra", and Adaptive VoI across budgets, plus action breakdown by difficulty region.
5. **Regime B — Abrupt Distribution Shift & Multi-Domain Fairness**:
   - *5a*: Concatenated stream (`MedQA → MATH → LiveCodeBench`) warm-started on `MedQA` only.
   - *5b*: Interleaved 4-domain shared gateway comparing Walrasian vs. Fisher fairness (both 2-model and 3-tier pools).
6. **Regime C — Train-Test Difficulty Mismatch**: Trains on saturated `CodeContests` and streams `LiveCodeBench` to test recovery from binary target saturation.
7. **Stress Tests**: Probes sensitivity to $\alpha_m$ miscalibration and tâtonnement step-size $\eta$ under distribution shift.
8. **Per-Query CPU Cost Predictor Head & Baseten Ablation (Sections 2.4 & 6)**: Trains `CostPredictorHead` $\hat{k}_m(\phi)$ on `LiveCodeBench` and compares `Cost-Only (1/k_hat)`, `Valuation-Only (v_hat)`, and `Joint (v_hat/k_hat)` (including `CSTQ-0.8%`).
9. **Welfare Analysis — Linear Fisher (Sol. B) vs. Quasi-Linear Fisher (Sol. C) (Sections 3.3 & 7)**: Tests budget-dumping prevention on easy tenants (`EasyMedQA`), the global easy-traffic reservation price floor ($p_{\min} > 0$), exact $G=1$ unification with Walrasian, and Eq. 17 dimensional consistency.
10. **High-Concurrency Optimistic Settlement (Section 4.1)**: Compares delayed settlement vs. optimistic settlement ($\hat{k}_m$ + async residual) under $L = 50$ in-flight concurrent queries.
11. **Bandit–Market Hybrid with 10% Partial Online Feedback (Section 8.2)**: Tests day-1 cold-start advantage over `LinUCB-BwK`, online recovery from severe $\alpha_0 = 2.4$ miscalibration, and learning horizontal domain specialists (`T_math_spec` vs. `T_code_spec`) from `10%` verification feedback.

---

## Issues Uncovered by Stress Tests & Label-Free Fixes

Offline stress testing revealed three practical failure modes in naive implementations of the formulation. Each was resolved with a 100% label-free fix and verified in `offline_eval/run_experiments.py`:

### 1. Adaptive VoI Over-Resampling Easy Queries (`Exp 4b`)
- **Issue & Root Cause:** Under an idealized independent-sample Bayesian update (`_posterior_after_sc1`), seeing two cheap samples disagree drives posterior error straight to $e_C^{\text{disagree}} \ge 0.50$ regardless of how small the prior $e_C$ is. When $\hat{k}_C / \hat{k}_T$ is small (`0.08`) and sequential round-trip latency is unpriced, VoI resampled **73.2%** of very easy queries ($\hat{p}_D < 0.12$).
- **Fix:**
  1. **Empirical SC-1 calibration (`SC1EmpiricalCalibrator` in `offline_eval/estimators.py`):** Fits $\Pr(C_1 = C_2 \mid \hat{p}_D)$ and $\mathbb{E}[d_{\text{soft}} \mid \hat{p}_D, \mathbb{I}[C_1 \ne C_2]]$ on the unlabeled validation split using only the offline teacher's soft disagreement $d(x)$.
  2. **Sequential overhead & hysteresis (`run_online_walrasian_voi` in `offline_eval/markets.py`):** Adds `latency_overhead=0.05` to the SC-1 decision cost and a minimum surplus gain margin `voi_margin=0.01`.
- **Verified Impact:** Resampling on Very Easy queries dropped from **73.2% → 15.3%** (now peaking on Borderline at **20.5%** and dropping to **1.5%** on Hard), while still beating both Direct (`0.0701`) and Uniform "+1 extra" (`0.0610`) with $\overline{\text{lift}}_{\text{cost}} = \mathbf{0.0737}$.

### 2. Sensitivity to $\alpha_m$ Miscalibration (`Exp 7a`)
- **Issue & Root Cause:** In $\hat{v}_m(\phi) = \hat{p}_D(\phi) - \alpha_m \hat{u}_P(\phi)$, frontier targets have a wide safe plateau ($\alpha \in [0.0, 0.5]$), but severely overestimating $\alpha_m$ manually (e.g., $\alpha = 2.5$) flips hard-query valuations negative and collapses `NGR` from `0.45 → 0.15`.
- **Fix (`estimate_alpha_label_free` in `offline_eval/estimators.py`):** Probes the candidate target $T_m$ once on a small unlabeled subset (200 validation queries) where the $K$-ensemble teacher has high consensus ($u_P(x) \le 0.15$) and estimates $\hat{\alpha}_m = \gamma \cdot \text{clip}(\hat{e}_m / \hat{e}_P,\; 0,\; 2.0)$ from teacher-target disagreement without ground-truth labels.
- **Verified Impact:** Automatically recovered `alpha_front = 0.297` ($\overline{\text{lift}}_{\text{cost}} = 0.0665$ vs. oracle best `0.0674`, within 1.3%) and `alpha_mid = 0.991` with zero manual tuning.

### 3. Step-Size $\eta$ Oscillation vs. Shift Lag (`Exp 7b`)
- **Issue & Root Cause:** Fixed raw step sizes in $p^{(t+1)} = \max(0, p^{(t)} + \eta (k_{m^*} - B))$ are unit-dependent and trade off slow shift tracking (small $\eta$) against severe price oscillation on variable-length queries (at $\eta = 0.50$, hindsight regret spiked to **+4.38%**).
- **Fix (`run_online_walrasian_adaptive` in `offline_eval/markets.py`):**
  1. Uses **unbiased, budget-normalized** excess spend $g_t = (k_{m^*}(x_t) - B) / B$ smoothed with a short EMA (`ema_rho=0.15`).
  2. Uses a diminishing step size $\eta_t = \min(\eta, 0.10) / \sqrt{1 + 0.03\tau}$ to lock onto $p^*$ during stationary periods.
  3. Runs a **CUSUM change-point detector** on $g_t$ that resets $\tau \leftarrow 0$ whenever sustained shift occurs.
- **Engineering Note on Clipping Bias:** Asymmetrically clipping single-query $g_t$ (e.g., to `[-2.0, 3.0]`) introduced a ~3–4% overspend bias on `LiveCodeBench` where long queries exceed 5× budget; keeping $g_t$ unbiased and relying on the EMA to smooth spikes eliminated the drift bias.
- **Verified Impact:** Across $\eta \in [0.01, 0.50]$ under abrupt shift (`MedQA → MATH → LiveCodeBench`), budget drift stays at **0.0%–1.0%** and hindsight regret stays at **`+0.0029` to `+0.0054`** (an **8×** reduction at $\eta = 0.50$: `+0.0438 → +0.0054`).

### 4. Fisher Market Per-Domain Pacing Oscillation (`Exp 5b`)
- **Issue & Root Cause:** Updating per-domain pacing multipliers $\beta_i^{(t)}$ with a raw fixed step size (`eta_beta = 0.12`) caused $\beta_i^{(t)}$ to bounce on individual long queries, bleeding ~1% accuracy per domain (`PoF` jumped to `4.97%` and `NSW` dipped slightly below Walrasian).
- **Fix (`run_online_fisher_2model` & `run_online_fisher_multimodel` in `offline_eval/markets.py`):** Applied the same unbiased, budget-normalized EMA smoothing + diminishing step sizes to both $p_m^{(t)}$ and $\beta_i^{(t)}$, stabilizing pacing while preserving fair spend equity (`Jain's Index ≈ 1.0`, low `Max Envy`, higher `MinLift` and `NSW`).

### 5. Quasi-Linear Fisher (Solution C) Unit Consistency & Reservation Price Floor (`Exp 9`)
- **Dimensional Consistency in Eq. 17 (`Exp 9c`):** In Eq. 15, $k_m(x_t)$ and $s_m$ are in real dollars/tokens, so $p_m^{(t)}$ has units of `accuracy gain per dollar`. In Eq. 17, $p_{m^*}^{(t)} k_{m^*}(x_t)$ has units of `accuracy gain` rather than USD. When $B_g$ is configured in USD (`0.45`), literal unscaled $p_m k_m - B_g$ (`~0.14 - 0.45 < 0`) never triggers $\mu_g > 0$, leaving $\beta_g \equiv 1$. Tracking actual USD spend directly ($k_{m^*}(x_t)\mathbb{I}[g_t=g] - B_g^{\text{USD}}$, `pacing_mode="spend_usd"`)—or scaling tenant shares by market supply value $w_g \sum_m p_m^{(t)} s_m$—aligns units cleanly.
- **Pay-Per-Token Reservation Floor $p_{m,\min} > 0$ in Eq. 15 (`Exp 9a & 9b`):** With floor `0` in `max(0, p_m + eta_p * (spend - s_m))`, when an easy-traffic tenant saves its budget while other tenants are capped at $B_g$ (or when all tenants get easy traffic simultaneously), aggregate spend drops below $s_m$ and drives $p_m^{(t)} \to 0$, re-inducing budget dumping. Enforcing a small positive API reservation ROI floor $p_{m,\min} > 0$ preserves real-dollar savings on easy traffic.

---

## Bandit–Market Hybrid: How It Works (`Section 8.2` & `Exp 11`)

When partial online verification feedback exists on a small subset of traffic (e.g., unit tests on `10%` of coding queries, schema validation on tool calls, or explicit user accept/reject signals), `run_bandit_market_hybrid_2model` and `run_bandit_market_hybrid_specialists` in `offline_eval/markets.py` combine online bandit learning with the untouched QL-Fisher market loop in $O(1)$ time per query:

1. **1D Conjugate Gaussian Prior per `(domain g, model m)`:**
   Initialize $\alpha_{gm} \sim \mathcal{N}(\mu_{gm}^{(0)}, (\tau_{gm}^{(0)})^{-1})$ at the label-free prior $\mu_{gm}^{(0)} = \gamma e_m / e_P$ with precision $\tau_{gm}^{(0)} = 1 / \sigma_0^2$.
2. **Thompson-Sampled Market Bid (Untouched QL-Fisher Loop):**
   On each arriving query $x_t$ from domain $g$, draw $\tilde{\alpha}_{gm}^{(t)} \sim \mathcal{N}(\mu_{gm}^{(t)}, (\tau_{gm}^{(t)})^{-1})$ (clamped to $[0, 3]$), form $\hat{v}_{gm}^{(t)}(\phi_t) = \hat{p}_D(\phi_t) - \tilde{\alpha}_{gm}^{(t)} \hat{u}_P(\phi_t)$, and run the **exact untouched QL-Fisher decision & dual price/pacing updates** $(p_m^{(t)}, \beta_g^{(t)})$.
3. **Sparse Online Conjugate Update (`10%` Verification):**
   Only when query $x_t$ is escalated ($m^* > 0$) *and* belongs to the verified subset (observing realized accuracy gain $g_t = s(x_t) - c(x_t) \in \{-1, 0, +1\}$), form the residual observation $y_t = \hat{p}_D(\phi_t) - g_t \approx \alpha_{g m^*} \hat{u}_P(\phi_t) + \varepsilon_t$ and update the 1D posterior:
   $$\tau_{g m^*} \leftarrow \tau_{g m^*} + \frac{\hat{u}_P(\phi_t)^2}{\sigma_{\text{obs}}^2}, \qquad \mu_{g m^*} \leftarrow \frac{\tau_{g m^*}^{\text{old}}\mu_{g m^*}^{\text{old}} + \hat{u}_P(\phi_t) y_t / \sigma_{\text{obs}}^2}{\tau_{g m^*}}.$$

**Why it converges fast (`Exp 11`):** Because it updates **1 scalar** per `(domain, model)` instead of a $d$-dimensional feature vector per arm (`LinUCB-BwK`), just ~30–40 verified escalations across 1,000 queries suffice to:
- Eliminate day-1 exploration tax (**+4.5 pts** over cold-start `LinUCB-BwK` on the first 200 queries when warm-started at $\alpha_0 = 0.20$).
- Self-heal from severe prior miscalibration (pulling $\alpha$ from `2.400 → 0.360` and recovering **+4.3 pts** over a frozen miscalibrated market).
- Learn horizontal domain specialists from symmetric priors (`94.9%` specialist match rate and **+11.05 pts** accuracy gain across `MATH` and `LiveCodeBench` at identical spend).

---

## Scope & What Cannot Be Tested Offline Here

This suite validates the **mathematical mechanisms, calibration pipeline, online market dynamics, and trade-offs** on controlled synthetic-realistic data. The following aspects **cannot** be validated without real LLM inference logs or a live serving cluster:

1. **Real Post-Answer Feature Calibration & Shared Blind Spots:** Synthetic features $\phi(x)$ are smooth and low-dimensional. Real LLM hidden states, log-prob entropies, and reasoning traces can have non-Gaussian tails, formatting noise, and sharper family-specific blind spots (e.g., Qwen3-1.7B vs. Qwen3-8B vs. cross-family 70B–120B teachers) that must be checked on real logged datasets (`MMLU-Pro`, `MATH`, `MedQA`, `FinQA`, `CodeContests`, `LiveCodeBench`).
2. **Real SC-1 Cost, Latency & Error Correlation:** Actual `SC-1` resampling performance depends on real decoding temperature, KV-cache prefix reuse (which changes $\hat{k}_C / \hat{k}_T$), TTFT latency SLAs, and whether a cheap model's second sample makes correlated mistakes on the same prompt.
3. **Real Token-Length Predictability:** Here predicted cost $\hat{k}_m(\phi)$ is modeled with ~15% multiplicative noise. On open-ended coding/math generation, actual output length variance can be heavier-tailed and domain-dependent.
4. **Live Cluster Congestion & Latency SLAs (Section 3.3):** **Lyapunov Drift-Plus-Penalty** for GPU queue backpressure, batching throughput, and tail-latency SLAs requires a serving-queue simulator or live cluster load test.
5. **Hard Error-Rate Guarantees (Section 3.3):** **Online Conformal Risk Control** for safety-critical domains (hard error ceilings rather than dollar budgets) is not implemented in this harness and requires domain-specific risk definitions and real error distributions.

---

## Plugging In Real Logged LLM Data

To test on your own logged LLM outputs instead of synthetic data, populate a list of `QueryRecord` objects (defined in `offline_eval/simulator.py`) from your JSONL/CSV logs—filling `features`, `d_soft_cross`, `u_teacher_cross`, realized/predicted token costs, and holdout correctness flags—and pass them directly into `estimators.py`, `markets.py`, and `metrics.py`.
