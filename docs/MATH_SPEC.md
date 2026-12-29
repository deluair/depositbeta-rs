# Mathematical Specification — `depositbeta-rs`

**Crate:** `depositbeta-core` / `depositbeta-cli` (Pure Base Rust, `std` only, strict IEEE-754 `f64`)  
**Domain:** Empirical Banking, Monetary Policy Transmission, Deposit Market Power, and Bank Run Solvency  
**Parity Target:** $\le 10^{-9}$ absolute/relative agreement against R (`fixest` / `sandwich`), Stata (`reghdfe`), and Python (`numpy` / `scipy`) across deposit betas, two-way cluster standard errors, mark-to-market losses, and insolvent bank counts.

---

## 1. Notation, Data Structure, and FDIC Call Report Accounting

### 1.1 Unbalanced Bank–Quarter Panel
Let $\mathcal{O} = \{(i_n, t_n)\}_{n=1}^{N}$ denote a panel of $N$ bank–quarter observations indexed by bank $i \in \{1, \dots, N_I\}$ and quarter $t \in \{1, \dots, N_T\}$. Define:
- Outcome vector $\mathbf{y} \in \mathbb{R}^{N}$,
- Covariate matrix $\mathbf{X} \in \mathbb{R}^{N \times K}$ with row $n$ denoted $\mathbf{x}_n^\top \in \mathbb{R}^{1 \times K}$,
- Optional strictly positive analytic weight matrix $\mathbf{W} = \operatorname{diag}(w_1, \dots, w_N) \in \mathbb{R}^{N \times N}$ with $w_n > 0$ ($\mathbf{W} = \mathbf{I}_N$ for unweighted OLS; e.g., $w_n = D_{i_n, t_n - 1}$ for deposit-weighted WLS),
- Fixed-effect incidence matrices $\mathbf{D}_I \in \{0, 1\}^{N \times N_I}$ and $\mathbf{D}_T \in \{0, 1\}^{N \times N_T}$, stacked as $\mathbf{D} = [\mathbf{D}_I \;\; \mathbf{D}_T] \in \{0, 1\}^{N \times (N_I + N_T)}$.

Inner product and induced norm on $\mathbb{R}^N$:
$$\langle \mathbf{u}, \mathbf{v} \rangle_{\mathbf{W}} = \mathbf{u}^\top \mathbf{W} \mathbf{v} = \sum_{n=1}^{N} w_n u_n v_n, \qquad \|\mathbf{u}\|_{\mathbf{W}} = \sqrt{\langle \mathbf{u}, \mathbf{u} \rangle_{\mathbf{W}}}.$$

### 1.2 FDIC Call Report (FFIEC 031/041) Quarterly Flow De-Accumulation
Income-statement items in FDIC Call Reports (`interest_expense` RIAD4073 / RIAD4170, `interest_income` RIAD4107, `net_income` RIAD4340) are reported on a **calendar year-to-date (YTD)** cumulative basis. Let $q(t) \in \{1, 2, 3, 4\}$ denote the calendar quarter of reporting date $t$. Quarterly interest expense is recovered by:
$$IE_{i,t}^{(q)} = \begin{cases}
IE_{i,t}^{\text{YTD}}, & q(t) = 1, \\
IE_{i,t}^{\text{YTD}} - IE_{i,t-1}^{\text{YTD}}, & q(t) \in \{2, 3, 4\} \text{ and } (i, t-1) \in \mathcal{O} \text{ in the same calendar year}.
\end{cases}$$
If $(i, t-1)$ is missing for $q(t) \in \{2, 3, 4\}$, the quarterly flow is undefined and excluded rather than mis-assigned as a multi-quarter total. The annualized quarterly deposit/funding expense rate (in decimal units; multiply by $100$ for percentage points) is:
$$r_{i,t}^{\text{dep}} = 4 \cdot \frac{IE_{i,t}^{(q)}}{\bar{D}_{i,t}}, \qquad \bar{D}_{i,t} = \begin{cases}
\frac{1}{2}(D_{i,t} + D_{i,t-1}), & (i, t-1) \in \mathcal{O} \text{ and } D_{i,t} + D_{i,t-1} > 0, \\
D_{i,t}, & \text{otherwise (when } D_{i,t} > 0\text{)}.
\end{cases}$$
Quarterly changes are $\Delta r_{i,t}^{\text{dep}} = r_{i,t}^{\text{dep}} - r_{i,t-1}^{\text{dep}}$, deposit spread is $s_{i,t} = r_t - r_{i,t}^{\text{dep}}$, and log deposit growth is $\Delta \ln D_{i,t} = \ln D_{i,t} - \ln D_{i,t-1}$.

---

## 2. Branch & Bank Deposit Market Power (HHI)

Following Drechsler, Savov & Schnabl (2017, QJE, Section II), local deposit market concentration is measured from the FDIC Summary of Deposits (SOD).

### 2.1 County-Level Herfindahl–Hirschman Index
For county (or MSA) $c$ in year $\tau$ with active depository institutions $b \in \mathcal{B}_{c,\tau}$ holding local branch deposits $D_{b,c,\tau} \ge 0$ and market total $D_{c,\tau} = \sum_{b \in \mathcal{B}_{c,\tau}} D_{b,c,\tau} > 0$:
$$s_{b,c,\tau} = \frac{D_{b,c,\tau}}{D_{c,\tau}}, \qquad \text{CountyHHI}_{c,\tau} = \sum_{b \in \mathcal{B}_{c,\tau}} s_{b,c,\tau}^2 \in \left[\frac{1}{|\mathcal{B}_{c,\tau}|},\; 1\right].$$
Conversion between the normalized $[0, 1]$ scale (used in DSS 2017 regressions) and the DOJ/FTC $[0, 10{,}000]$ scale (stored in raw FDIC SOD tables):
$$\text{CountyHHI}_{c,\tau} = \frac{\text{CountyHHI}_{c,\tau}^{\text{DOJ}}}{10{,}000}.$$

### 2.2 Deposit-Weighted Bank-Level HHI Exposure
For a multi-branch bank $i$ operating in counties $\mathcal{C}_{i,\tau}$ with total bank SOD deposits $D_{i,\tau}^{\text{SOD}} = \sum_{c \in \mathcal{C}_{i,\tau}} D_{i,c,\tau} > 0$:
$$\omega_{i,c,\tau} = \frac{D_{i,c,\tau}}{D_{i,\tau}^{\text{SOD}}}, \qquad \text{BankHHI}_{i,\tau} = \sum_{c \in \mathcal{C}_{i,\tau}} \omega_{i,c,\tau} \cdot \text{CountyHHI}_{c,\tau} \in (0, 1].$$
When branch-to-bank linkages are unavailable (e.g., matching Call Reports to county-level SOD tables via headquarters state $s(i)$), the deposit-weighted state market HHI proxy is:
$$\text{StateHHI}_{s,\tau} = \frac{\sum_{c \in s} D_{c,\tau} \cdot \text{CountyHHI}_{c,\tau}}{\sum_{c \in s} D_{c,\tau}}.$$
To avoid mechanical simultaneity between contemporaneous rate shocks and branch reallocation, $\text{BankHHI}_{i,\tau}$ may be lagged by one year ($\tau - 1$) or fixed at a pre-cycle baseline year $\tau_0$.

---

## 3. Drechsler, Savov & Schnabl (2017/2021) Deposit-Channel Pass-Through Estimator

### 3.1 Asymmetric Monetary Policy Rate Decomposition
Let $r_t$ denote the quarterly average policy benchmark rate (Effective Federal Funds Rate or 3-month Treasury yield) and $\Delta r_t = r_t - r_{t-1}$ its first difference. Decompose $\Delta r_t$ into hiking and cutting regimes:
$$\Delta r_t^+ = \max(\Delta r_t, 0) \ge 0, \qquad \Delta r_t^- = \min(\Delta r_t, 0) \le 0, \qquad \Delta r_t = \Delta r_t^+ + \Delta r_t^-.$$

**Sign Convention Verification:** Because $\Delta r_t^- \le 0$, a positive slope $\beta^- > 0$ implies that during a $-100\text{ bps}$ rate cut ($\Delta r_t^- = -0.01$), the deposit rate falls by $\beta^- \times 100\text{ bps}$. Hence $\beta^+$ and $\beta^-$ lie on the same $[0, 1]$ pass-through scale:
- $\beta^+ = \beta^-$: symmetric pass-through;
- $\beta^+ < \beta^-$: downward-flexible / upward-sticky deposit pricing (banks pass through rate cuts faster than rate hikes);
- $\gamma^+ < 0$: higher market concentration ($H_{i,t}$) reduces upward pass-through during tightening cycles (DSS 2017 main deposit-channel mechanism).

### 3.2 Canonical Panel Specifications
Let $H_{i,t} \in [0, 1]$ denote bank deposit HHI ($\text{BankHHI}_{i,\tau(t)}$), $L \ge 0$ denote the maximum distributed-lag order (e.g., $L = 0$ contemporaneous or $L = 3$ for 4-quarter cumulative pass-through as in DSS 2021), and $\mathbf{z}_{i,t} \in \mathbb{R}^{K_z}$ denote optional bank–quarter controls (log assets, equity ratio, wholesale share).

#### Specification A — Asymmetric Bank-FE Pass-Through with HHI Interaction
$$\Delta y_{i,t} = \alpha_i + \sum_{\ell=0}^{L} \beta_\ell^+ \Delta r_{t-\ell}^+ + \sum_{\ell=0}^{L} \beta_\ell^- \Delta r_{t-\ell}^- + \sum_{\ell=0}^{L} \gamma_\ell^+ \!\left(\Delta r_{t-\ell}^+ \cdot H_{i,t}\right) + \sum_{\ell=0}^{L} \gamma_\ell^- \!\left(\Delta r_{t-\ell}^- \cdot H_{i,t}\right) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}.$$
- Parameter count (non-FE): $K = 4(L+1) + \mathbf{1}_{\theta} + K_z$ (where $\mathbf{1}_{\theta} = 1$ if $H_{i,t}$ varies within bank and is included as a main effect; omitted automatically if $H_i$ is time-invariant and absorbed by $\alpha_i$).
- Cumulative hike and cut pass-through at concentration level $h \in [0, 1]$:
  $$B^+(h) = \sum_{\ell=0}^{L} (\beta_\ell^+ + \gamma_\ell^+ h), \qquad B^-(h) = \sum_{\ell=0}^{L} (\beta_\ell^- + \gamma_\ell^- h).$$
- Asymmetry wedge at concentration $h$:
  $$\Delta B(h) = B^+(h) - B^-(h) = \mathbf{c}(h)^\top \boldsymbol{\theta}_{\text{all}}, \qquad \operatorname{SE}\!\left(\Delta B(h)\right) = \sqrt{\mathbf{c}(h)^\top \widehat{\mathbf{V}} \mathbf{c}(h)}.$$

#### Specification B — Bank + Quarter Two-Way Fixed Effects (TWFE) Within-Quarter Identification
$$\Delta y_{i,t} = \alpha_i + \lambda_t + \sum_{\ell=0}^{L} \gamma_\ell^+ \!\left(\Delta r_{t-\ell}^+ \cdot H_{i,t}\right) + \sum_{\ell=0}^{L} \gamma_\ell^- \!\left(\Delta r_{t-\ell}^- \cdot H_{i,t}\right) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}.$$
- **Identification Proposition:** For any purely aggregate time series $f_t$ (such as $\Delta r_{t-\ell}^+$ or $\Delta r_{t-\ell}^-$), the stacked vector $\mathbf{f} \in \operatorname{col}(\mathbf{D}_T) \subset \operatorname{col}(\mathbf{D})$, so $\mathbf{M}_{\mathbf{D}} \mathbf{f} = \mathbf{0}$. Thus $\lambda_t$ absorbs all aggregate policy shocks and macro confounders, cleanly identifying the cross-sectional HHI pass-through interactions $\gamma_\ell^+, \gamma_\ell^-$ (or pooled symmetric $\gamma_\ell$ when $\Delta r_{t-\ell} \cdot H_{i,t}$ is used) solely from within-quarter variation across banks with different market power.
- **Bank-Specific Shock Extension:** When each bank faces a bank-varying effective benchmark shock $\Delta r_{i,t}$ (e.g., product-mix weighted benchmark rates across transaction, savings, and time deposits), $\Delta r_{i,t}^+$ and $\Delta r_{i,t}^-$ are not in $\operatorname{col}(\mathbf{D}_T)$ and both $(\beta_\ell^+, \beta_\ell^-)$ and $(\gamma_\ell^+, \gamma_\ell^-)$ are jointly identified alongside $(\alpha_i, \lambda_t)$.

#### Specification C — Symmetric Special Cases
Setting $\beta_\ell^+ = \beta_\ell^- = \beta_\ell$ and $\gamma_\ell^+ = \gamma_\ell^- = \gamma_\ell$ yields the symmetric DSS (2017) regressions:
- Bank FE: $\Delta y_{i,t} = \alpha_i + \sum_{\ell=0}^{L} \beta_\ell \Delta r_{t-\ell} + \sum_{\ell=0}^{L} \gamma_\ell (\Delta r_{t-\ell} \cdot H_{i,t}) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}$.
- Bank + Quarter TWFE: $\Delta y_{i,t} = \alpha_i + \lambda_t + \sum_{\ell=0}^{L} \gamma_\ell (\Delta r_{t-\ell} \cdot H_{i,t}) + \theta H_{i,t} + \mathbf{z}_{i,t}^\top \boldsymbol{\delta} + \varepsilon_{i,t}$.

#### Specification D — Bank-Specific Expense Beta & Deposit Franchise Value (DSS 2021, JF)
For each bank $i$ with $T_i \ge T_{\min}$ valid quarters (DSS 2021 uses $T_{\min} = 20$):
$$\Delta r_{i,t}^{\text{dep}} = \alpha_i + \sum_{\ell=0}^{L} \beta_{i,\ell} \Delta r_{t-\ell} + u_{i,t}, \qquad \hat{\beta}_i^{\text{exp}} = \sum_{\ell=0}^{L} \hat{\beta}_{i,\ell}.$$
Asymmetric bank-level expense betas $\hat{\beta}_i^+ = \sum_{\ell=0}^{L} \hat{\beta}_{i,\ell}^+$ and $\hat{\beta}_i^- = \sum_{\ell=0}^{L} \hat{\beta}_{i,\ell}^-$ are analogously estimated via individual bank OLS. Under the DSS (2021) deposit-franchise model with constant non-interest operating cost rate $c_i \ge 0$, deposit rate sensitivity $\beta_i^{\text{exp}}$, benchmark rate $r$, and effective horizon $H$ (or perpetual discounting when $H = \infty$):
$$v_i^{\text{DF}}(r) = \begin{cases}
\left((1 - \beta_i^{\text{exp}}) r - c_i\right) \cdot \frac{1 - (1 + r)^{-H}}{r}, & H < \infty,\; r > 0, \\
(1 - \beta_i^{\text{exp}}) - \frac{c_i}{r}, & H = \infty,\; r > 0.
\end{cases}$$
The marginal sensitivity of deposit franchise value to an interest-rate shock $\Delta r$ (deposit franchise duration factor) is:
$$D_i^{\text{DF}}(r) = (1 - \beta_i^{\text{exp}}) \cdot T_{\text{eff}}(r, H), \qquad T_{\text{eff}}(r, H) = \begin{cases}
\frac{1 - (1 + r)^{-H}}{r}, & r > 0, \\
H, & r = 0.
\end{cases}$$

---

## 4. Two-Way Fixed Effects via Alternating Projections & Exact DOF

### 4.1 Frisch–Waugh–Lovell (FWL) Reduction
Let $\mathbf{M}_{\mathbf{D}} = \mathbf{I}_N - \mathbf{D} (\mathbf{D}^\top \mathbf{W} \mathbf{D})^{+} \mathbf{D}^\top \mathbf{W}$ be the $\mathbf{W}$-orthogonal projector onto $\operatorname{col}(\mathbf{D})^\perp$. Define demeaned variables $\tilde{\mathbf{y}} = \mathbf{M}_{\mathbf{D}} \mathbf{y} \in \mathbb{R}^N$ and $\tilde{\mathbf{X}} = \mathbf{M}_{\mathbf{D}} \mathbf{X} \in \mathbb{R}^{N \times K}$. By FWL:
$$\hat{\boldsymbol{\beta}} = (\tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}})^{-1} \tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{y}} \in \mathbb{R}^K, \qquad \hat{\mathbf{e}} = \tilde{\mathbf{y}} - \tilde{\mathbf{X}} \hat{\boldsymbol{\beta}} \in \mathbb{R}^N.$$

### 4.2 Iterative Singleton Observation Pruning (Correia 2015)
Observations belonging to a bank $i$ with count $n_i = 1$ or a quarter $t$ with count $n_t = 1$ are perfectly fitted by their fixed effect ($\hat{e}_{i,t} \equiv 0$). Dropping a bank singleton can create a new quarter singleton and vice versa. We iteratively remove singletons until:
$$\min_{i \in \mathcal{I}_{\text{active}}} n_i \ge 2 \quad \text{and} \quad \min_{t \in \mathcal{T}_{\text{active}}} n_t \ge 2$$
(configurable via `drop_singletons: bool`, default `true` matching `reghdfe` and `fixest`). All counts $N$, $N_I$, $N_T$, and cluster sizes $G_I, G_T, G_{I \cap T}$ are computed on the post-pruning sample.

### 4.3 Bipartite Connected Components & Exact Absorbed Degrees of Freedom
Construct the bipartite graph $\mathcal{G} = (V_I \cup V_T, E)$ where $(i, t) \in E \iff (i, t) \in \mathcal{O}$. Let $C \ge 1$ be the number of connected components of $\mathcal{G}$, computed in $O(N \alpha(N_I + N_T))$ time via path-compressed Union-Find (or $O(N)$ BFS). By Abowd, Creecy & Kramarz (2002):
$$K_{\text{FE}} = \operatorname{rank}(\mathbf{D}) = \begin{cases}
N_I + N_T - C, & \text{Bank + Quarter TWFE}, \\
N_I, & \text{Bank FE only}, \\
N_T, & \text{Quarter FE only}, \\
1, & \text{Pooled with intercept}.
\end{cases}$$

### 4.4 Method of Alternating Projections (MAP) & Symmetric Kaczmarz Conjugate Gradient
Define the exact $\mathbf{W}$-orthogonal group-mean operators $\mathbf{P}_I, \mathbf{P}_T : \mathbb{R}^N \to \mathbb{R}^N$:
$$(\mathbf{P}_I \mathbf{v})_n = \frac{\sum_{m : i_m = i_n} w_m v_m}{\sum_{m : i_m = i_n} w_m}, \qquad (\mathbf{P}_T \mathbf{v})_n = \frac{\sum_{m : t_m = t_n} w_m v_m}{\sum_{m : t_m = t_n} w_m},$$
and residual projectors $\mathbf{M}_I = \mathbf{I}_N - \mathbf{P}_I$, $\mathbf{M}_T = \mathbf{I}_N - \mathbf{P}_T$. Each group mean uses Neumaier compensated summation to prevent cancellation drift at $N = 180{,}000$.

#### Algorithm 4.4A — Plain Gauss–Seidel MAP
$$\mathbf{v}^{(m+1)} = \mathbf{M}_T \mathbf{M}_I \mathbf{v}^{(m)}, \qquad \mathbf{v}^{(0)} = \mathbf{v}.$$
Converges linearly at rate $\rho = \cos^2 \theta_F < 1$, where $\theta_F > 0$ is the Friedrichs angle between $\operatorname{col}(\mathbf{D}_I)$ and $\operatorname{col}(\mathbf{D}_T)$.

#### Algorithm 4.4B — Symmetric Kaczmarz Conjugate Gradient (Default)
Define the symmetric positive semidefinite operator in $\langle \cdot, \cdot \rangle_{\mathbf{W}}$:
$$\mathbf{L} = \mathbf{I}_N - \mathbf{M}_I \mathbf{M}_T \mathbf{M}_I.$$
Properties:
1. $\mathbf{L}$ is $\mathbf{W}$-self-adjoint: $(\mathbf{M}_I \mathbf{M}_T \mathbf{M}_I)^* = \mathbf{M}_I \mathbf{M}_T \mathbf{M}_I$.
2. $\mathbf{L} \succeq 0$ since $\langle \mathbf{u}, \mathbf{L}\mathbf{u} \rangle_{\mathbf{W}} = \|\mathbf{u}\|_{\mathbf{W}}^2 - \|\mathbf{M}_T \mathbf{M}_I \mathbf{u}\|_{\mathbf{W}}^2 \ge 0$.
3. $\ker(\mathbf{L}) = \operatorname{col}(\mathbf{D}_I)^\perp \cap \operatorname{col}(\mathbf{D}_T)^\perp = \operatorname{col}(\mathbf{D})^\perp$, and $\operatorname{range}(\mathbf{L}) = \operatorname{col}(\mathbf{D})$.

Therefore, finding $\mathbf{x}^* \in \operatorname{col}(\mathbf{D})$ solving $\mathbf{L}\mathbf{x}^* = \mathbf{L}\mathbf{v}$ via Conjugate Gradient starting from $\mathbf{x}^{(0)} = \mathbf{0}$, $\mathbf{r}^{(0)} = \mathbf{L}\mathbf{v}$, $\mathbf{p}^{(0)} = \mathbf{r}^{(0)}$ stays strictly inside $\operatorname{range}(\mathbf{L})$ where $\mathbf{L}$ is SPD:
$$\begin{aligned}
\mathbf{q}^{(k)} &= \mathbf{p}^{(k)} - \mathbf{M}_I \mathbf{M}_T \mathbf{M}_I \mathbf{p}^{(k)}, \\
\alpha_k &= \frac{\langle \mathbf{r}^{(k)}, \mathbf{r}^{(k)} \rangle_{\mathbf{W}}}{\langle \mathbf{p}^{(k)}, \mathbf{q}^{(k)} \rangle_{\mathbf{W}}}, \\
\mathbf{x}^{(k+1)} &= \mathbf{x}^{(k)} + \alpha_k \mathbf{p}^{(k)}, \qquad \mathbf{r}^{(k+1)} = \mathbf{r}^{(k)} - \alpha_k \mathbf{q}^{(k)}, \\
\beta_k &= \frac{\langle \mathbf{r}^{(k+1)}, \mathbf{r}^{(k+1)} \rangle_{\mathbf{W}}}{\langle \mathbf{r}^{(k)}, \mathbf{r}^{(k)} \rangle_{\mathbf{W}}}, \qquad \mathbf{p}^{(k+1)} = \mathbf{r}^{(k+1)} + \beta_k \mathbf{p}^{(k)}.
\end{aligned}$$
Upon termination, $\tilde{\mathbf{v}} = \mathbf{v} - \mathbf{x}^{(k)} = \mathbf{M}_{\mathbf{D}}\mathbf{v}$ with condition number $\kappa(\mathbf{L}|_{\operatorname{range}(\mathbf{L})}) = \csc^2\theta_F$, improving asymptotic convergence from $\cos^{2k}\theta_F$ to $2\!\left(\frac{1-\sin\theta_F}{1+\sin\theta_F}\right)^k$.

**Convergence Criterion:** If $\|\mathbf{v}\|_\infty = 0$, return $\mathbf{0}$ immediately; otherwise terminate when the true scale-invariant group-mean orthogonality residual satisfies:
$$\max\!\left(\|\mathbf{P}_I \tilde{\mathbf{v}}\|_\infty,\; \|\mathbf{P}_T \tilde{\mathbf{v}}\|_\infty\right) \le \varepsilon_{\text{tol}} \cdot \|\mathbf{v}\|_\infty, \qquad \varepsilon_{\text{tol}} = 10^{-12}.$$
**Collinearity Detection:** Column $j$ of $\mathbf{X}$ is flagged as absorbed/collinear with the fixed effects if $\|\tilde{\mathbf{x}}_j\|_{\mathbf{W}} \le \varepsilon_{\text{collin}} \cdot \|\mathbf{x}_j\|_{\mathbf{W}}$ ($\varepsilon_{\text{collin}} = 10^{-10}$).

### 4.5 Numerically Stable Normal Equations Solver & Goodness of Fit
Form $\mathbf{Z} = \mathbf{W}^{1/2} \tilde{\mathbf{X}} \in \mathbb{R}^{N \times K}$ and $\tilde{\mathbf{y}}_w = \mathbf{W}^{1/2} \tilde{\mathbf{y}} \in \mathbb{R}^N$. Apply overflow-safe unit-norm column equilibration $\mathbf{D}_s = \operatorname{diag}(\|\mathbf{z}_1\|_2^{-1}, \dots, \|\mathbf{z}_K\|_2^{-1})$ so mixed-unit regressors (e.g., bank assets in USD alongside decimal rate changes) cannot trigger false rank deficiency, then compute Householder QR factorization with column pivoting $(\mathbf{Z}\mathbf{D}_s) \boldsymbol{\Pi} = \mathbf{Q} \mathbf{R}$, where $\mathbf{R} \in \mathbb{R}^{K \times K}$ is upper triangular.
- Rank deficiency check: $\mathbf{Z}$ has numerical rank $r < K$ if any column has zero norm or $|R_{jj}| \le \epsilon_{\text{rank}} |R_{11}|$ ($\epsilon_{\text{rank}} = 10^{-11} \sqrt{N}$), returning `DepositbetaError::RankDeficient`.
- Parameter estimate: solve $\mathbf{R} \tilde{\mathbf{z}} = \mathbf{Q}_1^\top \tilde{\mathbf{y}}_w$ via back-substitution and unscale $\hat{\boldsymbol{\beta}} = \mathbf{D}_s \boldsymbol{\Pi} \tilde{\mathbf{z}}$.
- Bread matrix: compute $\mathbf{R}^{-1}$ by upper-triangular inversion, then $\mathbf{B} = (\tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}})^{-1} = \mathbf{D}_s \boldsymbol{\Pi} \mathbf{R}^{-1} (\mathbf{R}^{-1})^\top \boldsymbol{\Pi}^\top \mathbf{D}_s \in \mathbb{R}^{K \times K}$ (guaranteed symmetric positive definite).

Goodness-of-fit statistics (with $\bar{y}_w = \frac{\sum_n w_n y_n}{\sum_n w_n}$):
$$\text{TSS}_{\text{full}} = \sum_{n=1}^{N} w_n (y_n - \bar{y}_w)^2, \qquad \text{TSS}_{\text{within}} = \|\tilde{\mathbf{y}}\|_{\mathbf{W}}^2, \qquad \text{RSS} = \|\hat{\mathbf{e}}\|_{\mathbf{W}}^2,$$
$$R^2_{\text{full}} = 1 - \frac{\text{RSS}}{\text{TSS}_{\text{full}}}, \qquad R^2_{\text{within}} = 1 - \frac{\text{RSS}}{\text{TSS}_{\text{within}}}, \qquad \bar{R}^2_{\text{within}} = 1 - \frac{\text{RSS} / (N - K - K_{\text{FE}})}{\text{TSS}_{\text{within}} / (N - K_{\text{FE}})}.$$

### 4.6 Post-Estimation Fixed-Effect Recovery
Given $\mathbf{u} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$, the fitted fixed-effect vector satisfies $\mathbf{f} = \mathbf{u} - \hat{\mathbf{e}} = \mathbf{D}_I \hat{\boldsymbol{\alpha}} + \mathbf{D}_T \hat{\boldsymbol{\lambda}}$. On each connected component $c \in \{1, \dots, C\}$, impose the identifying normalization $\hat{\lambda}_{t_0(c)} = 0$ for the chronologically first quarter $t_0(c)$ in component $c$ and iterate alternating group projections on $\mathbf{f}$ until $\max_i |\Delta \alpha_i|, \max_t |\Delta \lambda_t| < 10^{-12}$.

---

## 5. Two-Way Cluster-Robust Inference & Hypothesis Testing

### 5.1 Cameron–Gelbach–Miller (2011) / Thompson (2011) Variance Estimator
Define observation-level weighted score vectors $\mathbf{s}_n = w_n \tilde{\mathbf{x}}_n \hat{e}_n \in \mathbb{R}^K$. Aggregate scores within bank clusters ($g = 1, \dots, G_I$), quarter clusters ($h = 1, \dots, G_T$), and intersection cells ($(g, h) \in \mathcal{C}_{I \cap T}$, count $G_{I \cap T}$):
$$\mathbf{u}_g^{(I)} = \sum_{n : i_n = g} \mathbf{s}_n, \qquad \mathbf{u}_h^{(T)} = \sum_{n : t_n = h} \mathbf{s}_n, \qquad \mathbf{u}_{g,h}^{(I \cap T)} = \sum_{n : i_n = g, t_n = h} \mathbf{s}_n.$$
The three unscaled meat matrices in $\mathbb{R}^{K \times K}$ are:
$$\boldsymbol{\Omega}_I = \sum_{g=1}^{G_I} \mathbf{u}_g^{(I)} (\mathbf{u}_g^{(I)})^\top, \qquad \boldsymbol{\Omega}_T = \sum_{h=1}^{G_T} \mathbf{u}_h^{(T)} (\mathbf{u}_h^{(T)})^\top, \qquad \boldsymbol{\Omega}_{I \cap T} = \sum_{(g,h) \in \mathcal{C}_{I \cap T}} \mathbf{u}_{g,h}^{(I \cap T)} (\mathbf{u}_{g,h}^{(I \cap T)})^\top.$$
(In a standard bank–quarter panel with at most one row per $(i, t)$, $G_{I \cap T} = N$ and $\boldsymbol{\Omega}_{I \cap T} = \sum_{n=1}^{N} \mathbf{s}_n \mathbf{s}_n^\top$; in branch–quarter panels with multiple branches per bank–quarter, intersection grouping aggregates all branches of bank $g$ in quarter $h$.)

### 5.2 Exact Small-Sample Degrees-of-Freedom Adjustments
Let $\mathbf{B} = (\tilde{\mathbf{X}}^\top \mathbf{W} \tilde{\mathbf{X}})^{-1} \in \mathbb{R}^{K \times K}$. The general two-way cluster covariance matrix is:
$$\widehat{\mathbf{V}}_{\text{TW}} = q_{\text{dof}} \cdot \mathbf{B} \left( c_I \boldsymbol{\Omega}_I + c_T \boldsymbol{\Omega}_T - c_{I \cap T} \boldsymbol{\Omega}_{I \cap T} \right) \mathbf{B}.$$
We support exact parity with all standard econometric software conventions via two orthogonal configuration axes:

1. **Residual DOF Factor $q_{\text{dof}}$:**
   - `Nested` (default in Stata `reghdfe` and R `fixest` `fixef.K = "nested"`): fixed effects completely nested inside a clustering dimension are NOT penalized in the denominator ($K_{\text{unnested}} = 0$ for Bank + Quarter FE with Bank + Quarter clustering):
     $$q_{\text{dof}} = \frac{N - 1}{N - K - K_{\text{unnested}}}.$$
   - `Full` (`fixest` `fixef.K = "full"`):
     $$q_{\text{dof}} = \frac{N - 1}{N - K - K_{\text{FE}}}.$$
   - `None` (asymptotic): $q_{\text{dof}} = 1$.

2. **Cluster Multiplier $(c_I, c_T, c_{I \cap T})$:**
   - `Conventional` (Stata `reghdfe` default; R `fixest` `cluster.df = "conventional"`):
     $$c_I = \frac{G_I}{G_I - 1}, \qquad c_T = \frac{G_T}{G_T - 1}, \qquad c_{I \cap T} = \frac{G_{I \cap T}}{G_{I \cap T} - 1}.$$
   - `MinCluster` (R `fixest` default `cluster.df = "min"`): letting $G_{\min} = \min(G_I, G_T)$,
     $$c_I = c_T = c_{I \cap T} = \frac{G_{\min}}{G_{\min} - 1}.$$
   - `None` (asymptotic CGM): $c_I = c_T = c_{I \cap T} = 1$.

One-way clustering (`BankOnly` or `QuarterOnly`) sets the omitted dimension and intersection terms to zero: $\widehat{\mathbf{V}}_I = q_{\text{dof}} c_I \mathbf{B} \boldsymbol{\Omega}_I \mathbf{B}$ (with $K_{\text{unnested}} = N_T - C$ if Quarter FE is present under Bank-only clustering).

### 5.3 Positive Semi-Definite (PSD) Spectral Projection
Because $\boldsymbol{\Omega}_{I \cap T}$ is subtracted, $\widehat{\mathbf{V}}_{\text{TW}}$ can exhibit negative eigenvalues in finite samples. Compute the symmetric Jacobi eigendecomposition $\widehat{\mathbf{V}}_{\text{TW}} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$ ($\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_K)$). When `psd_correction = true` and $\min_j \lambda_j < 0$ (Cameron, Gelbach & Miller 2011, Section 2.3):
$$\widehat{\mathbf{V}}_{\text{TW}}^{+} = \mathbf{Q} \operatorname{diag}\!\left(\max(\lambda_1, 0), \dots, \max(\lambda_K, 0)\right) \mathbf{Q}^\top.$$
Both $\lambda_{\min}^{\text{raw}}$ and a boolean `psd_projected` indicator are exposed in the output diagnostics.

### 5.4 $t$-Statistics, Exact $p$-Values, and Wald Asymmetry Tests
- Standard errors: $\operatorname{SE}(\hat{\beta}_j) = \sqrt{(\widehat{\mathbf{V}})_{jj}}$, $t_j = \hat{\beta}_j / \operatorname{SE}(\hat{\beta}_j)$.
- Reference degrees of freedom:
  $$\nu = \begin{cases}
  \min(G_I, G_T) - 1, & \text{Two-way bank + quarter clustering}, \\
  G_I - 1, & \text{One-way bank clustering}, \\
  G_T - 1, & \text{One-way quarter clustering}, \\
  N - K - K_{\text{FE}}, & \text{Homoskedastic / HC1}.
  \end{cases}$$
- Exact two-tailed Student-$t$ $p$-value via the regularized incomplete beta function $I_x(a, b)$:
  $$p_j = I_{\frac{\nu}{\nu + t_j^2}}\!\left(\frac{\nu}{2},\; \frac{1}{2}\right),$$
  evaluated via Lentz's modified continued fraction to relative accuracy $< 10^{-13}$.
- **Wald Linear Hypothesis Test** $H_0: \mathbf{R}\boldsymbol{\beta} = \mathbf{q}$ ($\mathbf{R} \in \mathbb{R}^{m \times K}$, $\operatorname{rank}(\mathbf{R}) = m$):
  $$W = (\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{q})^\top \left(\mathbf{R}\widehat{\mathbf{V}}\mathbf{R}^\top\right)^{-1} (\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{q}), \qquad F = \frac{W}{m},$$
  with exact $F_{m, \nu}$ $p$-value $p_F = I_{\frac{\nu}{\nu + m F}}(\nu/2, m/2)$ and asymptotic $\chi^2_m$ $p$-value $p_{\chi^2} = Q(m/2, W/2)$.
  - **Cumulative Rate-Hike vs Rate-Cut Symmetry Test:** $m = 1$, $H_0: \sum_{\ell=0}^L \beta_\ell^+ - \sum_{\ell=0}^L \beta_\ell^- = 0$.
  - **Joint Lag-by-Lag Symmetry Test:** $m = L + 1$, $H_0: \beta_\ell^+ = \beta_\ell^-$ for all $\ell \in \{0, \dots, L\}$.
  - **HHI Asymmetry Interaction Test:** $H_0: \sum_{\ell=0}^L \gamma_\ell^+ = \sum_{\ell=0}^L \gamma_\ell^-$.

### 5.5 Wild Cluster Bootstrap (Small-$G_T$ Robustness)
Because macro monetary policy panels often have moderate $G_T$ (e.g., $T = 40$ quarters), we also specify the restricted Wild Cluster Bootstrap (Cameron, Gelbach & Miller 2008; MacKinnon, Nielsen & Webb 2023) along the smaller cluster dimension (quarters $h \in \{1, \dots, G_T\}$):
1. Estimate restricted coefficients under $H_0: \mathbf{R}\boldsymbol{\beta} = \mathbf{q}$:
   $$\tilde{\boldsymbol{\beta}}_0 = \hat{\boldsymbol{\beta}} - \mathbf{B}\mathbf{R}^\top (\mathbf{R}\mathbf{B}\mathbf{R}^\top)^{-1}(\mathbf{R}\hat{\boldsymbol{\beta}} - \mathbf{q}), \qquad \tilde{\mathbf{e}}_0 = \tilde{\mathbf{y}} - \tilde{\mathbf{X}}\tilde{\boldsymbol{\beta}}_0.$$
2. For each draw $b \in \{1, \dots, B_{\text{boot}}\}$ (parallelized across `std::thread::scope` with deterministic disjoint `Xoshiro256**` streams), draw i.i.d. quarter weights $v_h^{*(b)}$ from either:
   - **Rademacher:** $\mathbb{P}(v = -1) = \mathbb{P}(v = +1) = 1/2$, or
   - **Webb 6-point:** uniform on $\{-\sqrt{3/2}, -1, -\sqrt{1/2}, +\sqrt{1/2}, +1, +\sqrt{3/2}\}$.
3. Form bootstrap outcome $\tilde{y}_n^{*(b)} = \tilde{\mathbf{x}}_n^\top \tilde{\boldsymbol{\beta}}_0 + v_{t_n}^{*(b)} \tilde{e}_{0,n}$, re-project $\tilde{\mathbf{y}}^{*(b)} \leftarrow \mathbf{M}_{\mathbf{D}}\tilde{\mathbf{y}}^{*(b)}$, compute $\hat{\boldsymbol{\beta}}^{*(b)}$ and studentized Wald statistic $W^{*(b)}$ (or $|t^{*(b)}|$ for $m=1$).
4. Bootstrap $p$-value:
   $$p_{\text{WCB}} = \frac{1 + \sum_{b=1}^{B_{\text{boot}}} \mathbf{1}\!\left(W^{*(b)} \ge W_{\text{obs}}\right)}{B_{\text{boot}} + 1}.$$

---

## 6. Jiang, Matvos, Piskorski & Seru (2023) Mark-to-Market Loss & Uninsured-Deposit Run Solvency Simulator

### 6.1 Bank Balance Sheet Representation
For each bank $i \in \{1, \dots, N_B\}$, total book assets $A_i > 0$ are decomposed into $M_i$ maturity/asset-class buckets $\{A_{i,k}\}_{k=1}^{M_i}$:
$$A_i = C_i + \underbrace{\sum_{k \in \mathcal{K}_i^{\text{HTM}}} A_{i,k}}_{\text{HTM Securities}} + \underbrace{\sum_{k \in \mathcal{K}_i^{\text{AFS}}} A_{i,k}}_{\text{AFS Securities}} + \underbrace{\sum_{k \in \mathcal{K}_i^{\text{Loan}}} A_{i,k}}_{\text{Loans}} + A_i^{\text{Other}},$$
where $C_i \ge 0$ is cash, central bank reserves, and federal funds sold (modified duration $D_{\text{cash}} = 0$). Liabilities and equity satisfy:
$$A_i = D_i^I + D_i^U + W_i^{\text{sec}} + W_i^{\text{unsec}} + E_i,$$
where:
- $D_i^I \ge 0$: FDIC-insured domestic deposits,
- $D_i^U \ge 0$: uninsured domestic (and foreign) deposits,
- $W_i^{\text{sec}} \ge 0$: collateralized/secured wholesale funding (FHLB advances, repurchase agreements),
- $W_i^{\text{unsec}} \ge 0$: other unsecured/subordinated liabilities,
- $E_i > 0$: GAAP book equity (plus optional regulatory CET1 capital $K_i^{\text{CET1}}$ and Tier 1 leverage denominator).

### 6.2 Asset Mark-to-Market Valuation Under Rate Shocks
Let $\Delta r \in \mathbb{R}$ denote a parallel interest-rate shock in decimal units (e.g., $+200\text{ bps} \equiv 0.02$), or let $\Delta r(\tau_k)$ denote a tenor-specific shift from a non-parallel yield-curve scenario (e.g., bull/bear steepener or empirical UST shift). For each bucket $k$ with book value $A_{i,k} \ge 0$, modified duration $D_k \ge 0$, convexity $C_k \in \mathbb{R}$ (allowing negative convexity $C_k < 0$ for agency RMBS/MBS prepayment extension), maturity $T_k > 0$, and baseline yield $y_{0,k} \ge 0$, we define four exact pricing kernels:

1. **First-Order Modified Duration (`ModifiedDuration`):**
   $$L_{i,k}^{(1)}(\Delta r_k) = A_{i,k} \cdot \min\!\left(1,\; D_k \Delta r_k\right).$$
2. **Second-Order Duration + Convexity (`DurationConvexity` — JMPS analytical kernel):**
   $$L_{i,k}^{(2)}(\Delta r_k) = A_{i,k} \cdot \min\!\left(1,\; D_k \Delta r_k - \frac{1}{2} C_k (\Delta r_k)^2\right).$$
   **Convexity Monotonicity Guard:** When $C_k > 0$ and $\Delta r_k > D_k / C_k$, the raw quadratic $D_k \Delta r_k - \frac{1}{2} C_k (\Delta r_k)^2$ bends artificially downward (predicting *smaller* losses at extreme rate hikes). When `enforce_monotone_convexity = true` (default for extreme shocks), the quadratic is clamped at its stationary point $\Delta r_{\text{crit}} = D_k / C_k$ (or exact exponential / coupon repricing is used), while `enforce_monotone_convexity = false` reproduces the exact raw Taylor polynomial for closed-form parity checks.
3. **Exact Zero-Coupon Discounting (`ExactZeroCoupon`):**
   $$L_{i,k}^{\text{ZC}}(\Delta r_k) = A_{i,k} \left[1 - \left(\frac{1 + y_{0,k}}{1 + y_{0,k} + \Delta r_k}\right)^{T_k}\right] \quad \text{for } 1 + y_{0,k} + \Delta r_k > 0.$$
   First and second exact derivatives w.r.t. $\Delta r_k$:
   $$\frac{\partial L_{i,k}^{\text{ZC}}}{\partial \Delta r_k} = A_{i,k} \frac{T_k}{1 + y_{0,k} + \Delta r_k} \left(\frac{1 + y_{0,k}}{1 + y_{0,k} + \Delta r_k}\right)^{T_k} > 0.$$
4. **Exact Par-Coupon Bond Repricing (`ExactParCoupon`):**
   For a semiannual coupon bond ($m = 2$, $n = 2 T_k$ periods, coupon rate $c_k = y_{0,k}$ priced at par at baseline $y_{0,k}$), let $y = y_{0,k} + \Delta r_k$ and $z = 1 + y/2$:
   $$P_k(y) = \begin{cases}
   \frac{c_k}{y}\left(1 - z^{-n}\right) + z^{-n}, & |y| > 10^{-10}, \\
   1 + \frac{n c_k}{2}, & |y| \le 10^{-10},
   \end{cases} \qquad L_{i,k}^{\text{par}}(\Delta r_k) = A_{i,k}\left(1 - P_k(y_{0,k} + \Delta r_k)\right).$$
   Exact analytical derivative for Newton root-finding (for $|y| > 10^{-10}$):
   $$\frac{\partial P_k}{\partial y} = -\frac{c_k}{y^2}(1 - z^{-n}) + \frac{n}{2} z^{-(n+1)} \left(\frac{c_k}{y} - 1\right), \qquad \frac{\partial L_{i,k}^{\text{par}}}{\partial \Delta r_k} = -A_{i,k} \frac{\partial P_k}{\partial y}.$$

### 6.3 Total MTM Losses, AOCI Regimes, and MTM Equity
Summing across buckets with Neumaier compensated summation:
$$L_i^{\text{HTM}}(\Delta r) = \sum_{k \in \mathcal{K}_i^{\text{HTM}}} L_{i,k}, \qquad L_i^{\text{AFS}}(\Delta r) = \sum_{k \in \mathcal{K}_i^{\text{AFS}}} L_{i,k}, \qquad L_i^{\text{Loan}}(\Delta r) = \sum_{k \in \mathcal{K}_i^{\text{Loan}}} L_{i,k},$$
$$L_i^{\text{total}}(\Delta r) = L_i^{\text{HTM}}(\Delta r) + L_i^{\text{AFS}}(\Delta r) + L_i^{\text{Loan}}(\Delta r) + L_i^{\text{Other}}(\Delta r).$$
Marked-to-market total assets, economic equity, and MTM equity-to-asset ratio:
$$\tilde{A}_i(\Delta r) = \max\!\left(0,\; A_i - L_i^{\text{total}}(\Delta r)\right), \qquad \tilde{E}_i(\Delta r) = E_i - L_i^{\text{total}}(\Delta r), \qquad \tilde{e}_i(\Delta r) = \frac{\tilde{E}_i(\Delta r)}{\tilde{A}_i(\Delta r)} \;\;(\tilde{A}_i > 0).$$
**Regulatory Capital & AOCI Opt-Out Treatment:**
- Under US regulatory tailoring (`AociRegime::OptOut`, non-Category I/II banks), unrealized AFS losses are excluded from CET1 until sold:
  $$L_i^{\text{CET1,rec}}(\Delta r) = 0, \qquad L_i^{\text{unrec}}(\Delta r) = L_i^{\text{total}}(\Delta r).$$
- Under Category I/II banks (`AociRegime::IncludedInCapital`), AFS losses flow through AOCI into CET1 immediately while HTM and loan MTM losses remain unrecognized:
  $$L_i^{\text{CET1,rec}}(\Delta r) = L_i^{\text{AFS}}(\Delta r), \qquad L_i^{\text{unrec}}(\Delta r) = L_i^{\text{HTM}}(\Delta r) + L_i^{\text{Loan}}(\Delta r) + L_i^{\text{Other}}(\Delta r).$$
- Post-shock MTM CET1 capital: $\tilde{K}_i^{\text{CET1}}(\Delta r) = K_i^{\text{CET1}} - L_i^{\text{total}}(\Delta r)$ (economic) vs reported CET1 $K_i^{\text{CET1}} - L_i^{\text{CET1,rec}}(\Delta r)$.

### 6.4 Uninsured-Deposit Run Solvency Model (JMPS 2023, Sections 3–5)
Let $s \in [0, 1]$ denote the fraction of uninsured depositors who withdraw $s D_i^U$ at par (JMPS benchmarks: $s = 0.50$ and $s = 1.00$).

#### Fire-Sale Liquidation Cost
The bank meets withdrawals $s D_i^U$ first using cash & reserves $C_i$ at par. Any shortfall $\max(s D_i^U - C_i, 0)$ requires liquidating non-cash MTM assets at fire-sale haircut $\phi \in [0, 1)$ (yielding $1 - \phi$ dollars of cash per dollar of MTM assets liquidated), incurring deadweight MTM loss:
$$\text{FS}_i(s; \phi) = \frac{\phi}{1 - \phi} \max\!\left(s D_i^U - C_i,\; 0\right).$$
When $\phi = 0$ (JMPS 2023 baseline), $\text{FS}_i(s; 0) = 0$.

#### Optional DSS Deposit Franchise Offset (JMPS Section 5 / DSSW 2023)
Remaining non-running deposits $D_i^{\text{stay}}(s) = D_i^I + (1 - s) D_i^U$ retain deposit franchise value with weight $\omega_{\text{DF}} \in [0, 1]$ ($\omega_{\text{DF}} = 0$ for exact pure-asset JMPS baseline):
$$V_i^{\text{DF}}(\Delta r, s) = \omega_{\text{DF}} \cdot \left(D_i^I + (1 - s) D_i^U\right) \cdot \max\!\left(0,\; (1 - \beta_i^{\text{exp}}) \Delta r\right) \cdot T_{\text{eff}}.$$

#### Remaining Assets Available to Insured Depositors & Solvency Ratios
Let $\psi \in \{0, 1\}$ indicate whether collateralized wholesale funding $W_i^{\text{sec}}$ (FHLB advances + repos) is senior to insured deposits ($\psi = 0$: exact JMPS Eq. 2 baseline; $\psi = 1$: FHLB super-lien senior priority):
$$R_i(\Delta r, s) = \tilde{A}_i(\Delta r) + V_i^{\text{DF}}(\Delta r, s) - \psi W_i^{\text{sec}} - s D_i^U - \text{FS}_i(s; \phi).$$

1. **Unconditional MTM Equity Insolvency:**
   $$\mathcal{I}_i^{\text{MTM}}(\Delta r) = \mathbf{1}\!\left\{\tilde{E}_i(\Delta r) + V_i^{\text{DF}}(\Delta r, 0) < 0\right\}.$$
2. **Insured Deposit Coverage Ratio (JMPS Eq. 2–3):**
   $$\text{IDCR}_i(\Delta r, s) = \begin{cases}
   \dfrac{R_i(\Delta r, s)}{D_i^I}, & D_i^I > 0, \\
   +\infty \text{ if } R_i \ge 0 \text{ else } -\infty, & D_i^I = 0.
   \end{cases}$$
   Bank $i$ is **run-insolvent (insured-deposit impaired)** under run fraction $s$ iff:
   $$\mathcal{I}_i^{\text{run}}(\Delta r, s) = \mathbf{1}\!\left\{R_i(\Delta r, s) < D_i^I\right\} \quad \Longleftrightarrow \quad \text{IDCR}_i(\Delta r, s) < 1.$$
3. **Insured Deposit Shortfall (FDIC Deposit Insurance Fund Exposure):**
   $$\text{Shortfall}_i^I(\Delta r, s) = \max\!\left(0,\; D_i^I - R_i(\Delta r, s)\right).$$
4. **Non-Running Uninsured Depositor Recovery & Self-Fulfilling Run Condition:**
   Under National Depositor Preference (12 U.S.C. § 1821(d)(11)), remaining uninsured depositors $(1-s) D_i^U$ hold a residual claim behind $D_i^I$:
   $$\rho_i^{\text{stay}}(\Delta r, s) = \begin{cases}
   \operatorname{clip}_{[0,1]}\!\left(\dfrac{\max(0, R_i(\Delta r, s) - D_i^I)}{(1 - s) D_i^U}\right), & s < 1 \text{ and } D_i^U > 0, \\
   0 \text{ if } R_i < D_i^I \text{ else } 1, & s = 1 \text{ or } D_i^U = 0.
   \end{cases}$$
   A self-fulfilling uninsured run is incentive-compatible whenever $\rho_i^{\text{stay}}(\Delta r, s) < 1$, i.e., $R_i(\Delta r, s) < D_i^I + (1 - s) D_i^U$.

### 6.5 Exact Closed-Form Critical Run Threshold $s_i^*(\Delta r)$
Define the insured-deposit surplus function $h_i(s) = R_i(\Delta r, s) - D_i^I$. Letting
$$f = \omega_{\text{DF}} \cdot \max\!\left(0,\; (1 - \beta_i^{\text{exp}})\Delta r\right) \cdot T_{\text{eff}} \ge 0, \qquad B_0 = \tilde{A}_i(\Delta r) + f(D_i^I + D_i^U) - \psi W_i^{\text{sec}} - D_i^I,$$
we have the exact piecewise-linear representation:
$$h_i(s) = B_0 - (1 + f) s D_i^U - \frac{\phi}{1 - \phi} \max\!\left(s D_i^U - C_i,\; 0\right).$$
For $D_i^U > 0$, let $s_{\text{cash}} = C_i / D_i^U$ and $B_{\text{cash}} = B_0 - (1 + f) C_i$:
- If $B_0 \le 0$: $s_i^*(\Delta r) = 0$ (insured deposits already impaired before any run).
- Else if $B_{\text{cash}} \le 0$: the threshold lies inside the cash-covered region $[0, s_{\text{cash}}]$:
  $$s_i^*(\Delta r) = \frac{B_0}{(1 + f) D_i^U}.$$
- Else ($B_{\text{cash}} > 0$): the threshold lies in the fire-sale region $s > s_{\text{cash}}$:
  $$s_i^*(\Delta r) = \frac{B_0 + \frac{\phi}{1 - \phi} C_i}{\left(\frac{1}{1 - \phi} + f\right) D_i^U}.$$
If $s_i^*(\Delta r) > 1$ (or $D_i^U = 0$ and $B_0 > 0$), insured deposits remain fully covered even under a $100\%$ uninsured run (`None` / safe). Note that at the kink $B_{\text{cash}} = 0 \implies B_0 = (1+f)C_i$, both branches evaluate identically to $C_i / D_i^U$, guaranteeing exact continuity.

### 6.6 Critical Rate-Shock Solvency Threshold $\Delta r_i^*(s)$ via Safeguarded Brent–Newton Root-Finding
For fixed run fraction $s \in [0, 1]$, define the insured-solvency margin as a function of a parallel rate shock $\Delta r \ge 0$:
$$g_i(\Delta r) = R_i(\Delta r, s) - D_i^I.$$
We solve $g_i(\Delta r^*) = 0$ on $[0, \Delta r_{\max}]$ (default $\Delta r_{\max} = 0.25$, i.e., $+2{,}500\text{ bps}$):
1. If $g_i(0) \le 0$, return $\Delta r_i^*(s) = 0$.
2. If $g_i(\Delta r_{\max}) > 0$, return `None` (solvent across the entire shock range).
3. Otherwise $g_i(0) > 0 \ge g_i(\Delta r_{\max})$ forms a strict sign-change bracket $[a, b]$. Apply **safeguarded Brent–Dekker root-finding** (inverse quadratic interpolation / secant / bisection fallback, optionally attempting a Newton–Raphson step $\Delta r_{\text{new}} = \Delta r - g_i(\Delta r)/g_i'(\Delta r)$ whenever $g_i'(\Delta r) < 0$ and $\Delta r_{\text{new}} \in (a, b)$) until:
   $$|b - a| \le 10^{-12} \quad \text{and} \quad |g_i(\Delta r^*)| \le 10^{-12} \max(1, A_i).$$
The identical root-finder applied to $\tilde{E}_i(\Delta r) = 0$ computes the unconditional MTM equity insolvency rate shock $\Delta r_i^{\text{MTM}}$.

### 6.7 Aggregate Rate-Shock $\times$ Run-Fraction Grid Metrics
Across rate-shock grid $\mathcal{G}_r = \{\Delta r_1, \dots, \Delta r_{M_r}\}$ and run-fraction grid $\mathcal{G}_s = \{s_1, \dots, s_{M_s}\}$, aggregate banking-system statistics at each $(\Delta r, s)$ are computed via Neumaier summation across banks (parallelized across `std::thread::scope`):
- Total MTM losses $\sum_i L_i^{\text{total}}(\Delta r)$ and decomposition ($\text{HTM}, \text{AFS}, \text{Loans}$),
- Aggregate unrecognized MTM losses $\sum_i L_i^{\text{unrec}}(\Delta r)$,
- MTM-insolvent bank count $\sum_i \mathcal{I}_i^{\text{MTM}}(\Delta r)$ and asset share $\frac{\sum_i A_i \mathcal{I}_i^{\text{MTM}}}{\sum_i A_i}$,
- Run-insolvent bank count $\sum_i \mathcal{I}_i^{\text{run}}(\Delta r, s)$ and asset share $\frac{\sum_i A_i \mathcal{I}_i^{\text{run}}}{\sum_i A_i}$,
- Aggregate FDIC insured deposit shortfall $\sum_i \text{Shortfall}_i^I(\Delta r, s)$,
- Aggregate uninsured deposits at run-insolvent banks $\sum_i D_i^U \mathcal{I}_i^{\text{run}}(\Delta r, s)$,
- Asset-weighted mean MTM leverage ratio $\frac{\sum_i \tilde{E}_i(\Delta r)}{\sum_i \tilde{A}_i(\Delta r)}$.

---

## 7. Numerical Stability, Edge Cases, and Algorithmic Complexity

### 7.1 Numerical Stability Guarantees
1. **Compensated Summation:** Neumaier summation tracks rounding compensation $c$ across all $N = 180{,}000$ panel reductions, preventing catastrophic loss of precision in demeaning, score aggregation, and multi-trillion-dollar system totals.
2. **Householder QR with Column Pivoting:** Solves the demeaned normal equations with sensitivity $\kappa(\mathbf{W}^{1/2}\tilde{\mathbf{X}})$ rather than $\kappa^2$, never forming unscaled normal equations directly for $\hat{\boldsymbol{\beta}}$.
3. **Jacobi Symmetric Eigendecomposition:** Guaranteed convergence to off-diagonal norm $< 10^{-15}$ for exact $K \times K$ two-way cluster PSD projection.
4. **Special Functions:** Regularized incomplete beta $I_x(a, b)$ uses symmetry reflection $I_x(a,b) = 1 - I_{1-x}(b,a)$ whenever $x > (a+1)/(a+b+2)$ and Lentz's continued fraction with floor $10^{-30}$, matching `scipy.stats.t.sf` and `R::pt` to $< 10^{-13}$.
5. **Strict Finiteness & Zero-Panic Discipline:** Every input vector is checked for `NaN`/`Inf` before computation; zero `unwrap()`/`expect()` calls exist in `depositbeta-core`.

### 7.2 Edge Cases Handled Explicitly
| Edge Case | Mathematical Behavior & Guard |
|---|---|
| Singleton banks or quarters ($n_i = 1$ or $n_t = 1$) | Iteratively pruned when `drop_singletons = true`; exact count reported in `FeDiagnostics`. |
| Disconnected bank–quarter components ($C > 1$) | Exact Union-Find component count $C$; $K_{\text{FE}} = N_I + N_T - C$. |
| Pure time-series regressor under TWFE | Detected by $\|\tilde{\mathbf{x}}_j\|_{\mathbf{W}} / \|\mathbf{x}_j\|_{\mathbf{W}} \le 10^{-10}$; flagged via `RankDeficient` or automatic collinearity drop as configured. |
| Negative eigenvalues in $\widehat{\mathbf{V}}_{\text{TW}}$ | Reported via `min_eigenvalue_raw`; optional Cameron–Gelbach–Miller PSD spectral floor. |
| Single cluster ($G_I \le 1$ or $G_T \le 1$) | Returns `DepositbetaError::InsufficientDegreesOfFreedom` instead of dividing by $G - 1 = 0$. |
| Zero uninsured deposits ($D_i^U = 0$) | $s_i^*(\Delta r) = \text{None}$ if $R_i(\Delta r, 0) \ge D_i^I$, else `Some(0.0)`; zero division impossible. |
| Zero insured deposits ($D_i^I = 0$) | $\text{IDCR}_i = +\infty$ if $R_i \ge 0$, else $-\infty$; shortfall $= 0$. |
| Extreme positive convexity ($C_k \Delta r > D_k$) | Monotonicity clamp prevents spurious negative marginal loss; raw polynomial optional for parity. |
| Missing prior quarter in Q2–Q4 Call Report | Excluded from YTD-to-quarterly differencing; never silently treated as Q1. |

### 7.3 Algorithmic Complexity Summary
Let $N$ = observations, $K$ = regressors, $N_I$ = banks, $N_T$ = quarters, $I_{\text{cg}}$ = CG-MAP iterations (typically $5\text{–}20$), $N_B$ = banks in JMPS simulation, $M$ = asset buckets per bank, $G = M_r \cdot M_s$ = shock-run grid cells, $P$ = CPU threads via `std::thread::scope`.

| Routine | Time Complexity | Space Complexity | Parallelism (`std::thread::scope`) |
|---|---|---|---|
| Singleton pruning + Union-Find $C$ | $O(N \cdot \text{passes})$ | $O(N + N_I + N_T)$ | Sequential ($< 2\text{ ms}$ for $N=180\text{k}$) |
| CG-MAP TWFE demeaning ($K+1$ columns) | $O\!\left(\frac{(K+1) \cdot I_{\text{cg}} \cdot N}{P}\right)$ | $O(N(K+1) + P(N_I+N_T))$ | Across columns $j \in \{0, \dots, K\}$ |
| Householder QR + Bread $\mathbf{B}$ | $O(N K^2 + K^3)$ | $O(N K + K^2)$ | Block / single-pass ($K \le 50$) |
| Two-Way Cluster Meat ($\boldsymbol{\Omega}_I, \boldsymbol{\Omega}_T, \boldsymbol{\Omega}_{I\cap T}$) | $O(N K + (G_I + G_T + G_{I\cap T}) K^2)$ | $O((G_I + G_T) K + K^2)$ | Parallel across cluster dimensions |
| Wild Cluster Bootstrap ($B_{\text{boot}}$ draws) | $O\!\left(\frac{B_{\text{boot}} (N K + G_T K^2)}{P}\right)$ | $O(P(N + K^2))$ | Across bootstrap chunks |
| Branch/Bank HHI aggregation | $O(N_{\text{branch}})$ | $O(N_{\text{county}} + N_{\text{bank}})$ | Hash aggregation |
| JMPS MTM + Run Grid ($N_B$ banks $\times G$ cells) | $O\!\left(\frac{N_B (M M_r + M_r M_s)}{P}\right)$ | $O(N_B M + M_r M_s)$ | Across bank shards / grid points |
| JMPS Critical Shock Root-Finder ($\Delta r_i^*$) | $O\!\left(\frac{N_B M \log(1/\epsilon)}{P}\right)$ | $O(N_B)$ | Across bank shards |

---

## 8. Academic Citations

1. **Drechsler, I., Savov, A., & Schnabl, P. (2017).** "The Deposits Channel of Monetary Policy." *The Quarterly Journal of Economics*, 132(4), 1819–1876.
2. **Drechsler, I., Savov, A., & Schnabl, P. (2021).** "Banking on Deposits: Maturity Transformation without Interest Rate Risk." *The Journal of Finance*, 76(3), 1091–1143.
3. **Drechsler, I., Savov, A., Schnabl, P., & Wang, O. (2023).** "Banking on Uninsured Deposits." *NBER Working Paper No. 31138*.
4. **Jiang, E. X., Matvos, G., Piskorski, T., & Seru, A. (2023).** "Monetary Tightening and U.S. Bank Fragility in 2023: Mark-to-Market Losses and Uninsured Depositor Runs?" *NBER Working Paper No. 31048* (forthcoming / published in *The Journal of Finance*, 2024).
5. **Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011).** "Robust Inference With Multiway Clustering." *Journal of Business & Economic Statistics*, 29(2), 238–249.
6. **Thompson, S. B. (2011).** "Simple Formulas for Standard Errors That Cluster by Both Firm and Time." *Journal of Financial Economics*, 99(1), 1–10.
7. **Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008).** "Bootstrap-Based Improvements for Inference with Clustered Errors." *The Review of Economics and Statistics*, 90(3), 414–427.
8. **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** "Cluster-Robust Inference: A Guide to Empirical Practice." *Journal of Econometrics*, 232(2), 272–299.
9. **Gaure, S. (2013).** "OLS with Multiple High Dimensional Category Variables." *Computational Statistics & Data Analysis*, 66, 8–18.
10. **Correia, S. (2016).** "A Feasible Estimator for Linear Models with Multi-Way Fixed Effects." Working Paper (Duke University / `reghdfe`).
11. **Abowd, J. M., Creecy, R. H., & Kramarz, F. (2002).** "Computing Person and Firm Effects Using Linked Longitudinal Employer-Employee Data." *LEHD Technical Paper TP-2002-06*, U.S. Census Bureau.
12. **Hannan, T. H., & Berger, A. N. (1991).** "The Rigidity of Prices: Evidence from the Banking Industry." *American Economic Review*, 81(4), 938–945.
13. **Neumark, D., & Sharpe, S. A. (1992).** "Market Structure and the Nature of Price Rigidity: Evidence from the Market for Consumer Deposits." *The Quarterly Journal of Economics*, 107(2), 657–680.
