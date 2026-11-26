# Pre-Live Roadmap & TODO: Label-Free Online Market Routing

## Current Status: Synthetic Offline Suite Complete (`21/21` Checks Passing)

All core mathematical mechanisms, calibration pipelines, market equilibria, stress-test fixes, and hybrid extensions are implemented and verified on synthetic-realistic streams in [`offline_eval/`](offline_eval/) (see [`offline_eval/results_report.md`](offline_eval/results_report.md)):

- [x] **Estimation & Zero-Retrain Target Swapping (`Exp 1, 2, 6, 7a`):** Two-head soft estimator ($\hat{p}_D, \hat{u}_P$, `ECE ≤ 0.029`), $\gamma > 1$ risk aversion, recovery on saturated `CodeContests → LiveCodeBench` (**+34.7%** Mid-Tier lift), and label-free auto-$\alpha_m$ from 200 high-consensus teacher probes.
- [x] **Per-Query CPU Cost Predictor Head (`Exp 3a, 8`):** Log-linear ridge regression $\hat{k}_m(\phi)$ with Duan's smearing (`0.829` Spearman); `Joint` ($\hat{v}/\hat{k}$) beats `Cost-Only` (**+11.3% NGR**) and `Uniform-Cost` (**+12.55 acc pts**).
- [x] **Online Tâtonnement, Shift & Adaptive VoI (`Exp 3b, 4, 5a, 7b`):** Stationary convergence (`-0.0002` regret, `0.26%` drift), abrupt-shift drift control (`30.1% → 0.3%`), EMA+CUSUM step-size stabilization, and empirically calibrated `SC-1` Adaptive VoI.
- [x] **Multi-Tenant Fairness & Anti-Dumping (`Exp 5b, 9`):** Linear Fisher (Sol. B) vs. Quasi-Linear Fisher (Sol. C, Options A & B), `67.2%` API dollar savings on easy tenants, $p_{m,\min} > 0$ reservation ROI floor (`57.1%` global easy-traffic savings), unit-consistent USD pacing, and exact $G=1$ unification with Walrasian.
- [x] **High-Concurrency Optimistic Settlement (`Exp 10`):** Immediate $\hat{k}_m(\phi_t)$ dispatch update + async residual correction under $L = 50$ in-flight queries (**27×** lower bang-bang accuracy regret: `+0.0900 → +0.0033`).
- [x] **Bandit–Market Hybrid (`Exp 11`):** $O(1)$ 1D conjugate Gaussian Thompson Sampling on $\alpha_{gm}^{(t)}$ inside untouched QL-Fisher (`10%` feedback): **+4.5 pts** Day-1 gain over cold-start `LinUCB-BwK`, self-healing from $\alpha_0 = 2.4 \to 0.360$, and `94.9%` specialist routing match rate (**+11.05 pts**).

---

## Remaining Milestones Before Live Serving Tests

### Gate 1: Answer-Equivalence Normalizer for Real Offline Targets $d(x), u_P(x)$
Equations (3)–(4) require checking agreement $\mathbb{I}[\hat{y}_P^{(j)}(x) = \hat{y}_C(x)]$ across cheap and $K$-ensemble teacher outputs without ground-truth labels. Raw string equality fails on verbose/open-ended outputs.

- [ ] **Multiple-choice & short QA (`MMLU-Pro`, `MedQA`):** Implement canonical option-letter / normalized entity extractor.
- [ ] **Mathematical & numerical reasoning (`MATH`, `FinQA`):** Implement `\boxed{...}` parser + SymPy/numeric equivalence tolerance normalizer.
- [ ] **Code generation (`CodeContests`, `LiveCodeBench`):** Implement lightweight synthetic test-input behavioral hashing (or canonical AST normalization) so functionally identical programs map to the same equivalence class $y$.
- [ ] **Free-form chat / open-ended text:** Implement lightweight embedding cosine-threshold or fast NLI bidirectional-entailment clustering over the $K + 1$ candidate responses.
- [ ] **Acceptance Criterion:** Verify on unlabeled holdout samples that $u_P(x)$ does not artificially saturate near `1.0` on easy open-ended prompts due to phrasing differences.

### Gate 2: Real Post-Answer Feature Extractor & Exact USD Cost Accounting
Replace synthetic `features` and `cost_m` in `QueryRecord` with real serving signals from $C$'s forward pass.

- [ ] **Extract post-answer feature vector $\phi(x)$ from $C$:**
  - Token-level confidence stats: mean log-prob, min/p10 token log-prob, mean top-1 vs. top-2 logit margin, and mean predictive entropy.
  - Structural/trace cues: generated token count $\log(1 + T_{\text{out}})$, prompt token count $\log(1 + T_{\text{in}})$, stop-reason indicator (`eos` vs. `max_tokens`), and self-uncertainty lexical markers.
  - *(Optional)* Pooled or PCA-projected last-layer hidden state from $C$ (zero extra GPU overhead).
- [ ] **Wire exact USD token pricing into $k_m(x)$ and $\hat{k}_m(\phi)$:**
  - Compute $k_m(x) = p_{m,\text{in}} T_{\text{in}}(x) + p_{m,\text{out}} T_{m,\text{out}}(x)$ using real provider $/1\text{M}$-token rates.
  - Account for KV-cache / prefix-caching discounts on `SC-1` cheap resamples vs. cold prefill on external target APIs.
- [ ] **Acceptance Criterion:** Fit `TwoHeadSoftEstimator` and `CostPredictorHead` on real $\phi(x)$; verify test-split `ECE < 0.05` on $(\hat{p}_D, \hat{u}_P)$ and Spearman $\ge 0.55$ on $\hat{k}_m(\phi)$.

### Gate 3: Offline Replay on Real Logged LLM Outputs (Must-Pass Before Live Traffic)
Run the unmodified `offline_eval/` market and metric pipeline on real logged model outputs before exposing live users.

- [ ] **Collect offline JSONL logs:** Run cheap model $C$ (twice per query for `SC-1`), cross-family open teacher ensemble $P$ ($K = 5\text{–}8$), mid-tier target $T_{\text{mid}}$, and frontier target $T_{\text{front}}$ on `MMLU-Pro`, `MATH`, `MedQA`, `FinQA`, `CodeContests`, and `LiveCodeBench`.
- [ ] **Write JSONL → `QueryRecord` loader** (e.g., `offline_eval/load_real_logs.py`) and execute Regimes A, B, and C.
- [ ] **Acceptance Criterion:** Confirm positive $\overline{\text{lift}}_{\text{cost}}$ and `CSTQ-δ` over `Confidence` and single-teacher `Binary Disagreement`, `< 2%` online budget drift under Regime B shift, and verified dollar savings from QL-Fisher (Sol. C) over Linear Fisher (Sol. B).

### Gate 4: Production Serving Guardrails & Shadow-Mode Burn-In
Harden the stateful online loop (`Algorithm 1`) for concurrent multi-worker production traffic.

- [ ] **Failure & timeout isolation:** On target API timeouts, rate limits (`429`), or `5xx` errors, fall back cleanly to $\hat{y}_C(x)$ and **skip** updating $p_m^{(t)}, \beta_g^{(t)}, \mu_{gm}^{(t)}$ so outages do not corrupt market prices.
- [ ] **Shared state across router replicas:** Store the $(M + G)$ scalars $(p_m^{(t)}, \beta_g^{(t)}, \mu_g^{(t)})$ and optional bandit posteriors $(\mu_{gm}^{(t)}, \tau_{gm}^{(t)})$ in atomic shared memory / Redis, applying batched `1–5s` optimistic settlement updates (`Section 4.1`).
- [ ] **Observability & alerting:** Log `(qid, tenant, phi, p_d, u_p, k_hat, p_t, beta_g, action, k_real, latency_ms)` per request; alert if $p_m^{(t)}$ hits $p_{m,\min}$ or $p_{m,\max}$ for sustained windows.
- [ ] **Shadow-mode burn-in:** Run the router in shadow mode (scoring and updating $p_m^{(t)}, \beta_g^{(t)}$ using predicted costs without live escalation) for `500–1,000` live queries to verify price stability around $p_m^{(0)}$ before enabling live traffic routing.

### Phase 5: Optional Infrastructure & Safety Extensions (`Section 3.4`)
Only required for specific cluster or compliance regimes:

- [ ] **Lyapunov Drift-Plus-Penalty Queue Toll $Q_m(t)$:** Add virtual queue backpressure onto $p_m^{(t)}$ if serving self-hosted target models on saturated GPU clusters with strict p99 tail-latency SLAs.
- [ ] **Online Conformal Risk Control:** Pair $(\hat{p}_D, \hat{u}_P)$ with online conformal threshold updates if a safety-critical domain requires a hard error-rate ceiling ($\Pr(\text{error}) \le \alpha_{\text{risk}}$) rather than a dollar budget.

---

## Paper Experimental, Baseline & Ablation Checklist

To make the paper submission-ready for a top ML / systems venue (NeurIPS, ICML, ICLR, ACL, MLSys), run and report the following experiments, baselines, ablations, and diagnostic figures on real logged model traces:

### 1. Model Zoo & Benchmark Matrix
- [ ] **Cheap Models ($C$):** Test at least two small models across families (e.g., `Qwen3-1.7B` / `Qwen3-4B` and `Llama-3.2-3B` / `Gemma-3-4B`) to show router generality.
- [ ] **Offline Open Teachers ($P$):**
  - Single same-family teacher ($K = 1$, e.g., `Qwen3-8B`) — baseline.
  - Single strong open teacher with $K = 8$ samples (e.g., `Llama-3.3-70B` or `Qwen3-72B`).
  - Cross-family open ensemble ($K = 4\text{–}8$ distinct open models across Qwen, Llama, Gemma, Mistral/DeepSeek).
- [ ] **Candidate Target Pool ($T_m$):**
  - *Mid-tier targets* (`Qwen3-8B`, `14B`, `32B`, `Llama-3.3-70B`) — tests the inverted-U expected gain regime where $e_T(\phi) \gg 0$.
  - *Frontier API targets* (e.g., `Claude Sonnet/Opus`, `GPT-5 / o3`, `Gemini Pro`, `DeepSeek-R1`) — tests zero-retrain swapping and multi-model pools.
- [ ] **Six Core Benchmarks:** `MMLU-Pro` (general), `MATH-500`/`MATH` (symbolic math), `MedQA` (low-lift domain knowledge), `FinQA` (tabular/numerical), and `CodeContests` (saturated train) $\to$ `LiveCodeBench` (holdout coding test).

### 2. Required Baselines & Oracles
- [ ] **Zero-Training Uncertainty Baselines:** (1) Random routing, (2) Max token probability / mean log-prob (`1 - conf`), (3) Predictive token entropy & logit margin, (4) Cheap-model Self-Consistency (`SC-k`) uncertainty.
- [ ] **Label-Free Routing Baselines:** (5) *Routing Without Labels* (single-teacher binary disagreement $D(x)$, both static $\text{top}_q$ and static validation threshold), (6) *Cost-Only Router* ($1/\hat{k}_m(\phi)$).
- [ ] **Online Bandit Baselines (`Section 8`):** (7) Cold-start Contextual Bandits with Knapsacks (`LinUCB-BwK` and `TS-BwK`) under sparse ($10\%$) and full ($100\%$) verification, (8) *Online Judge Bandit* (using a cheap/open LLM-as-a-judge online, quantifying judge compute overhead + shared blind-spot degradation).
- [ ] **Privileged Supervised & Hindsight Oracles (Upper Bounds):**
  - (9) *Target-Supervised Router* (RouteLLM / HybridLLM / Baseten static-$\lambda$ style) trained directly on ground-truth labels $c(x), s(x)$ of target $T$ — quantifies what $\%$ of supervised routing gain our $100\%$ label-free method captures.
  - (10) *Offline Hindsight Optimal Price $p^*$* (holding $\hat{v}_m, \hat{k}_m$ fixed) and *Exact Realized Knapsack Oracle*.

### 3. Six Main Paper Experiments (Core Tables & Figures)
- [ ] **Main Exp 1 — Stationary Cost–Accuracy Pareto & Zero-Retrain Target Swapping (`Regime A`):**
  - Report $\overline{\text{lift}}_{\text{cost}}$, `NGR`, `CSTQ-1%` / `CSTQ-2%` across all benchmarks on *both* Mid-Tier and Frontier targets using **one frozen two-head estimator** (changing only $\alpha_m$).
  - *Diagnostic Figure:* Plot empirical $\mathbb{E}[g \mid \text{difficulty decile}]$ on Mid-Tier vs. Frontier targets showing the inverted-U gain curve and why binary disagreement fails on mid-tier targets.
- [ ] **Main Exp 2 — Hard-Domain Saturation Recovery (`Regime C: CodeContests → LiveCodeBench`):**
  - Show histogram of predicted bids under binary $D(x)$ (~88% saturation spike) vs. decoupled soft $(\hat{p}_D, \hat{u}_P)$, alongside downstream `LiveCodeBench` cost–accuracy curves.
- [ ] **Main Exp 3 — Online Adaptation Under Distribution Shift (`Regime B`, 20 Permutations + 95% CIs):**
  - Evaluate concatenated (`MedQA → MATH → LiveCodeBench`), diurnal/gradual shift, and interleaved streams.
  - *Trajectory Figure:* Plot live price $p_m^{(t)}$, rolling spend vs. budget $B$, and cumulative regret for Static-$\lambda$ (Baseten baseline) vs. Online Walrasian vs. Hindsight $p^*$.
- [ ] **Main Exp 4 — Multi-Tenant Welfare & Anti-Dumping (`Sol. A Walrasian` vs. `Sol. B Linear Fisher` vs. `Sol. C QL-Fisher`):**
  - Report `Global Lift`, `MinLift`, `NSW`, `Max Envy`, `Jain's Index`, `PoF`, and **Real API Dollar Spend** under (a) tight shared capacity (domain-starvation test) and (b) easy-traffic stretches (budget-dumping test).
- [ ] **Main Exp 5 — Adaptive Value of Information (`SC-1` VoI):**
  - Compare Direct Cascade, Uniform `+1 extra`, and Adaptive VoI across dollar *and* end-to-end latency budgets; plot action breakdown (`keep C`, `SC-1 → keep`, `SC-1 → escalate`, `direct escalate`) across difficulty quantiles.
- [ ] **Main Exp 6 — Bandit–Market Hybrid (`Section 8`):**
  - Plot rolling accuracy / cumulative regret at $0\%, 5\%, 10\%, 25\%, 100\%$ verification rates vs. cold-start `LinUCB-BwK`, miscalibrated prior recovery ($\alpha_0 = 2.4$), and horizontal specialist discovery (`MATH` vs. `Code` specialists).

### 4. Seven Core Ablation Studies (Reviewer Defense)
- [ ] **Ablation 1 — Step-by-Step Contribution Ladder (Waterfall Table):**
  - `Confidence` $\to$ `Binary D (same-family, K=1, static)` $\to$ `+ Cross-family teacher` $\to$ `+ Soft d(x) (K=8)` $\to$ `+ Second head u_P(x)` $\to$ `+ Learned cost head k_hat(phi)` $\to$ `+ Online clearing price p^(t)` $\to$ `+ Adaptive VoI`.
- [ ] **Ablation 2 — Teacher Ensemble Size $K$ & Diversity:**
  - Sweep $K \in \{1, 2, 4, 8, 16\}$ comparing same-family multi-sampling vs. cross-family multi-model ensembles (quantifying SNR gain vs. blind-spot reduction).
- [ ] **Ablation 3 — Cardinal Calibration & "Perceived vs. True Welfare":**
  - Compare uncalibrated logits vs. temperature scaling vs. isotonic regression (`ECE`, Brier score, and `NGR`), empirically validating Section 3.5's boundary condition.
- [ ] **Ablation 4 — Feature Representation $\phi(x)$ & Prefill-Only Mode (`Section 4.1`):**
  - Compare `Confidence-only` vs. `Output logit/length stats` vs. `+ Last-layer hidden state` vs. `Prefill-only activations` (for slow agentic workloads where buffering $C$ is undesirable).
- [ ] **Ablation 5 — Cost Predictor Impact (`Sections 2.4 & 6`):**
  - Compare `Valuation-Only (uniform cost)`, `Cost-Only (1/k_hat)`, `Joint (v_hat / k_hat)`, and `Oracle Realized Cost (v_hat / k_real)`.
- [ ] **Ablation 6 — Sensitivity to $\alpha_m$, Risk Aversion $\gamma$, and Probe Size $N_{\text{probe}}$:**
  - Sweep $\alpha_m \in [0, 2.5]$, plot the `RDR` vs. Accuracy trade-off curve for $\gamma \in [0.5, 3.0]$, and sweep unlabeled high-consensus probe count $N_{\text{probe}} \in \{25, 50, 100, 200, 500\}$ for label-free auto-$\alpha_m$.
- [ ] **Ablation 7 — Online Dynamics, Concurrency & Systems Overhead:**
  - Sweep step size $\eta$ (Naive vs. EMA+CUSUM), compare QL-Fisher Option A (Log-Space QL-EG) vs. Option B (USD Spend Pacing), sweep concurrency lag $L \in \{1, 16, 64, 256\}$ (Delayed vs. Optimistic Settlement), and report **CPU router latency (`ms/query`), RAM footprint, and offline teacher break-even query count**.

### 5. Required Pareto-Optimal Frontier Figures (Visual Centerpieces)
Pareto frontier plots are the primary visual proof of the **First Welfare Theorem** claims in `Section 3.5`:

- [ ] **Pareto Plot 1 — Hero Cost–Accuracy Frontier (`Figure 1` / `Regime A` & `Regime C`):**
  - *Axes:* Realized Average Cost in USD/query (x-axis) vs. Accuracy (y-axis), multi-panel across `MMLU-Pro`, `MATH`, `MedQA`, and `LiveCodeBench` (both Mid-Tier and Frontier targets).
  - *Curves & Points:* Standalone models $(C, T_{\text{mid}}, T_{\text{front}})$ as stars, `Random` diagonal dashed line, `Confidence`, `Binary Disagreement`, `Cost-Only`, **Ours (Online Market + Two-Head Soft)**, `Target-Supervised Router` (privileged reference), and `Exact Knapsack Oracle` (theoretical upper envelope).
  - *Visual Callouts:* Shade the area between `Ours` and `Random` ($\overline{\text{lift}}_{\text{cost}}$) and draw the horizontal dashed `CSTQ-δ` arrow showing `% API cost saved` within `1%` of $T_{\text{front}}$.
- [ ] **Pareto Plot 2 — Multi-Model Pool Hull (`C + T_mid + T_front` + Specialists):**
  - Plot individual standalone models in `(Cost, Accuracy)` space; show that multi-model Walrasian / QL-Fisher routing traces a **strictly concave upper Pareto envelope** sitting *above* the piecewise-linear convex hull of individual models.
- [ ] **Pareto Plot 3 — Adaptive VoI 3-Way Cost & Latency Frontiers:**
  - Two-panel Pareto plot: `(USD Spend vs. Accuracy)` and `(End-to-End p50/p95 Latency vs. Accuracy)` comparing `Direct Cascade`, `Uniform +1 Extra`, and **Adaptive VoI (`SC-1`)**, showing `Uniform +1` is Pareto-dominated at low budgets while `Adaptive VoI` pushes the frontier outward.
- [ ] **Pareto Plot 4 — Efficiency vs. Fairness Frontier (`Price of Fairness` Curve):**
  - *Axes:* Worst-Domain Lift `MinLift` or `NSW` (x-axis) vs. Global Cost-Normalized Lift $\overline{\text{lift}}_{\text{cost}}$ (y-axis) as priority/fairness interpolation varies from pure `Walrasian` (top-left: max global lift, low `MinLift`) to **QL-Fisher** (top-right knee: near-zero global loss, high `MinLift` + dollar savings) vs. `Linear Fisher`.
- [ ] **Pareto Plot 5 — Risk–Accuracy Frontier (`RDR` / Damages vs. Accuracy):**
  - Sweep risk-aversion $\gamma \in [0.0, 3.0]$ on noisy Mid-Tier targets, plotting `Damaged Correct Answers (%)` (x-axis, lower is better) vs. `Net Accuracy` (y-axis), showing $\gamma$ traces a clean risk–return Pareto frontier.
- [ ] **Pareto Plot 6 — Bandit–Market Hybrid Adaptation & Verification-Cost Frontier (`Section 8.2`):**
  - Two-panel plot: **(a) Online Adaptation Trajectory** (Query Index $t$ vs. Cumulative Accuracy comparing Warm-Start Hybrid, Self-Healing $\alpha_0 = 2.4$ Hybrid, Cold-Start `LinUCB-BwK`, and Frozen Market) and **(b) Verification Rate `%` vs. Specialist Accuracy** ($p_{\mathrm{fb}} \in [0\%, 40\%]$ showing a sharp Pareto knee at `5–10%` verification).


