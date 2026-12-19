# Tier 2 — Monte Carlo Dynamics & Algorithmic Physics

> **Milestone Focus:** Upgrade the Markov-chain dynamics *before* micro-optimizing memory layouts. Replace low-acceptance exponential/trigonometric sampling with a **hybrid Creutz / Kennedy–Pendleton heatbath** and **Marsaglia $S^2$ reconstruction**, suppress critical slowing down near $\beta_c$ using **microcanonical overrelaxation**, parallelize observable reductions, and measure **Madras–Sokal integrated autocorrelation times ($\tau_{\text{int}}$)** on raw trajectories.

---

## 1. Physics & Mathematical Intuition

### 1.1 The Single-Link Effective Distribution & the $SU(2)$ Quaternion Miracle

In 4D pure $SU(2)$ Wilson gauge theory, the action is

$$S_W[U] = \beta \sum_{x,\,\mu < \nu} \left(1 - \frac{1}{2}\operatorname{Re}\operatorname{Tr} U_{\mu\nu}(x)\right).$$

Isolating every plaquette touching a single link $U_\mu(s)$ yields the local conditional Boltzmann weight

$$dP\big(U_\mu(s)\big) \propto dU_\mu(s)\,\exp\!\left(\frac{\beta}{2}\operatorname{Re}\operatorname{Tr}\big[U_\mu(s)\,K_\mu(s)\big]\right),$$

where $K_\mu(s) = \sum_{\nu \neq \mu} \big(F_{\mu\nu}(s) + B_{\mu\nu}(s)\big)$ is the sum of the $2(N_d - 1) = 6$ three-link **staples** surrounding $U_\mu(s)$.

For general $SU(N)$ ($N \ge 3$), a sum of group matrices is *not* proportional to a group matrix. $SU(2)$ is special: every element is isomorphic to a unit quaternion $U = u_0 I + i\vec{u}\cdot\vec{\sigma}$ ($\sum_{c=0}^3 u_c^2 = 1$), and real linear combinations of quaternions remain quaternions. Thus $K$ always factorizes as

$$K = a\,V, \qquad a = \|K\| = \sqrt{K_0^2 + K_1^2 + K_2^2 + K_3^2} \ge 0, \qquad V = \frac{K}{a} \in SU(2).$$

Defining the rotated link $W = U V \in SU(2)$ (so $U = W V^\dagger$) and invoking right-invariance of the Haar measure ($dU = dW$) reduces the 4D gauge update to sampling a unit 4-vector $W = (w_0, \vec{w}) \in S^3$:

$$dP(W) \propto \underbrace{\sqrt{1 - w_0^2}\,dw_0\,d\Omega_2}_{\text{Haar measure on } S^3} \exp(k\,w_0), \qquad k \equiv \beta a, \quad w_0 \in [-1, 1].$$

Notice the tug-of-war inside $p(w_0) \propto \sqrt{1 - w_0^2}\,e^{k w_0}$:
- The **Haar geometry factor** $\sqrt{1 - w_0^2}$ vanishes at the north pole $w_0 = +1$ because the equatorial 2-sphere shrinks to a point.
- The **Boltzmann weight** $e^{k w_0}$ peaks sharply at $w_0 = +1$ as $k = \beta a$ grows.

---

### 1.2 Why Creutz Fails at Large $k$ — and How Kennedy–Pendleton Solves It

#### Worked Example 1: Acceptance Collapse of Exponential Inversion

**Creutz's (1980) algorithm** draws $w_0 \in [-1, 1]$ from the pure exponential proposal $q_{\text{C}}(w_0) \propto e^{k w_0}$ by inverse CDF and accepts with probability $\sqrt{1 - w_0^2}$:

- **Strong coupling ($\beta = 0.4$, typical $a \approx 2.0 \implies k = 0.8$):** $e^{k w_0}$ is gentle across $[-1, 1]$, proposing values near the equator where $\sqrt{1 - w_0^2} \approx 1$. Acceptance is high ($\approx 74\%$), and $e^{-2k} = e^{-1.6} \approx 0.202$ is well-conditioned.
- **Deconfinement transition ($\beta_c \approx 2.30$, typical $a \approx 3.8 \implies k \approx 8.7$):** The exponential proposal concentrates within $1 - w_0 \sim 1/k \approx 0.115$ of the north pole ($w_0 \approx 0.885$), where $\sqrt{1 - w_0^2} \approx 0.46$. More than half of all proposals are rejected ($P_{\text{acc}}^{\text{Creutz}}(k) \sim \sqrt{\pi / (2k)} \approx 42\%$).
- **Weak coupling ($\beta = 16$, typical $a \approx 5.7 \implies k \approx 91$):** Acceptance drops to $\sim 13\%$ ($\sim 8$ transcendental `log` rounds per link!), and $e^{-2k} = e^{-182} \approx 8 \times 10^{-80}$ approaches floating-point underflow.

**Kennedy & Pendleton (1985)** cure this by changing variables to distance from the north pole:

$$w_0 = 1 - 2\lambda^2, \qquad \lambda \in [0, 1], \qquad |dw_0| = 4\lambda\,d\lambda.$$

Watch how the troublesome $\sqrt{1 - w_0^2}$ factor splits:

$$\sqrt{1 - w_0^2} = \sqrt{(1 - w_0)(1 + w_0)} = \sqrt{(2\lambda^2)(2 - 2\lambda^2)} = 2\lambda\sqrt{1 - \lambda^2}.$$

Multiplying everything together:

$$\sqrt{1 - w_0^2}\,e^{k w_0}\,|dw_0| = \big(2\lambda\sqrt{1-\lambda^2}\big)\,e^k e^{-2k\lambda^2}\,(4\lambda\,d\lambda) \propto \underbrace{\sqrt{1 - \lambda^2}}_{\text{accept prob}} \cdot \underbrace{\lambda^2 e^{-2k\lambda^2}\,d\lambda}_{\text{Gamma}(3/2)\text{ proposal}}.$$

Setting $z = 2k\lambda^2$ turns the proposal into $z^{1/2} e^{-z}\,dz = \operatorname{Gamma}(\tfrac{3}{2}, 1)$, which is the exact sum of an $\operatorname{Exp}(1)$ variate ($-\ln U_1$) and half a squared standard normal ($\tfrac{1}{2}X^2$):

$$\lambda^2 = -\frac{1}{2k}\left(\ln U_1 + \frac{v_1^2}{s}\ln s\right), \qquad 0 < s = v_1^2 + v_2^2 < 1,$$

using Marsaglia's polar unit-disk draw so not even a single `cos` or `exp` is called! We accept when $U_4^2 + \lambda^2 \le 1$. Because $\langle \lambda^2 \rangle = \frac{3}{4k} \to 0$ at large $k$, the acceptance factor $\sqrt{1 - \lambda^2} \to 1$:
- At $k = 8.7$ ($\beta \approx \beta_c$): **$P_{\text{acc}}^{\text{KP}} \approx 93\%$** (vs. $42\%$ for Creutz).
- At $k = 91$ ($\beta = 16$): **$P_{\text{acc}}^{\text{KP}} \approx 99.6\%$** (vs. $13\%$ for Creutz).
- Conversely, for $k \le 1.5$ (where $\langle \lambda^2 \rangle \ge 0.5$ often overshoots $\lambda^2 > 1$), our hybrid kernel automatically falls back to Creutz, keeping acceptance $\ge 65\%$ across the entire coupling axis $\beta \in [0, \infty)$.

Finally, once $w_0$ is accepted, **Marsaglia's (1972) unit-disk map** reconstructs $\vec{w}$ on the 2-sphere of radius $r = \sqrt{1 - w_0^2}$ via $(w_1, w_2, w_3) = \big(2r u_1\sqrt{1-s},\; 2r u_2\sqrt{1-s},\; r(1 - 2s)\big)$ for $s = u_1^2 + u_2^2 < 1$, removing `sin` and `cos` completely.

---

### 1.3 Critical Slowing Down & Microcanonical Overrelaxation

Even an *exact* single-link heatbath updates only one link in the local staple background of its neighbors. Near the second-order deconfinement transition at $\beta_c(N_t=4) \approx 2.2986$, the spatial correlation length $\xi$ diverges up to the box size $L_s$. Local heatbath updates spread information diffusively like a random walk, requiring

$$\tau_{\text{int}} \propto \xi^z \sim L_s^z, \qquad z_{\text{HB}} \approx 2$$

sweeps to decorrelate global order parameters such as the Polyakov loop $|\bar{L}|$.

**Microcanonical Overrelaxation (Adler 1981; Brown & Woch 1987; Creutz 1987)** suppresses this diffusion by taking the *largest possible deterministic step* on the constant-action surface. Since the local action $-\frac{\beta}{2}\operatorname{Re}\operatorname{Tr}(U K)$ is maximized at $U_{\max} = V^\dagger$, reflecting $U$ across $V^\dagger$ inside $SU(2)$ gives

$$U' = V^\dagger U^\dagger V^\dagger.$$

Applying the $2\times 2$ **Cayley–Hamilton theorem** ($M + M^\dagger = \operatorname{Tr}(M)\,I$ for any $M = U V \in SU(2)$) and multiplying on the right by $V^\dagger$ yields a remarkable geometric identity:

$$U' = 2\,\langle U, V^\dagger \rangle_{\mathbb{R}^4}\,V^\dagger - U = \frac{2\,\langle U, K^\dagger \rangle_{\mathbb{R}^4}}{\|K\|^2}\,K^\dagger - U.$$

Group reflection in $SU(2)$ is literally **4D Householder reflection across $K^\dagger$**—requiring zero square roots, zero RNG draws, and only 12 multiplications, 11 additions, and 1 division!

#### Worked Example 2: Deterministic Leap Across the Constant-Action Sphere

Suppose the local staple sum is aligned with the identity, $K = (4, 0, 0, 0)$ ($\|K\|^2 = 16$, $V^\dagger = I$), and the current link is $U = (\tfrac{3}{5}, \tfrac{4}{5}, 0, 0) \in SU(2)$:
1. **Initial local action term:** $\frac{1}{2}\operatorname{Re}\operatorname{Tr}(U K) = \langle U, K^\dagger \rangle = \frac{3}{5}\cdot 4 = 2.4$.
2. **Overrelaxation reflection:**
   $$U' = \frac{2 \times 2.4}{16}(4, 0, 0, 0) - \left(\frac{3}{5}, \frac{4}{5}, 0, 0\right) = \left(\frac{6}{5} - \frac{3}{5},\; -\frac{4}{5},\; 0,\; 0\right) = \left(\frac{3}{5}, -\frac{4}{5}, 0, 0\right).$$
3. **Check invariants:** $\|U'\|^2 = \frac{9}{25} + \frac{16}{25} = 1$ (exact unitarity), $\langle U', K^\dagger \rangle = 2.4$ (**$\Delta S = 0 \implies 100\%$ Metropolis acceptance**), $(U')' = U$ (involution $\implies |\det J| = 1$, preserving Haar measure), yet the link jumped across chordal distance $\|U' - U\| = \frac{8}{5} = 1.6$!

Because $\Delta S = 0$, pure overrelaxation is **not ergodic**—it explores a single microcanonical energy shell forever. Pairing **`1` heatbath sweep** (to jump between energy shells) with **`N_OR` overrelaxation sweeps** (to propagate fluctuations ballistically across the lattice, driving $z$ toward $\sim 1$) gives an exact, ergodic, rapidly decorrelating Markov chain.

---

## 2. Present State (Tier 1 Baseline) & Its Cons

Before Tier 2, the codebase had four algorithmic and statistical bottlenecks:

1. **Creutz-only heatbath with transcendental hot loop:** Every link update called `std::exp(-2k)`, `std::log`, `std::sin`, and `std::cos`, losing acceptance as $O(1/\sqrt{k})$ at weak coupling.
2. **Severe critical slowing down ($z \approx 2$):** Running pure heatbath (`N_SKIP = 5`, `N_MEAS = 500` $\implies 2{,}500$ sweeps) at $\beta = 2.30$ on $12^3 \times 4$ suffered an integrated autocorrelation time of $\tau_{\text{int}}(|\bar{L}|) \approx 53.7$ sweeps—leaving only $N_{\text{eff}} = N / (2\tau_{\text{int}}) \approx \mathbf{23}$ independent samples (explaining the jagged spikes in the baseline $U_4$ and $\chi_L$ plots).
3. **Single-threaded observable bottleneck:** `measure_plaquette` and `measure_polyakov` ran serially on thread 0, limiting multicore scaling via Amdahl's law whenever measurements were frequent.
4. **Discarded Markov trajectories & unverified bin sizes:** `main.cpp` computed binned jackknife summaries with a guessed `JK_BIN_SIZE = 20` and discarded the raw `(P, L)` time series, making $\tau_{\text{int}}$ verification and multi-histogram reweighting impossible.

---

## 3. What Tier 2 Changes & What to Expect

### Summary of Atomic Commits
1. **`feedd5b` — Hybrid Kennedy–Pendleton + Marsaglia $S^2$ heatbath:** Added `sample_w0_kennedy_pendleton` ($k > 1.5$), `sample_w0_creutz` ($k \le 1.5$), and `sample_sphere_s2` in [`include/su2/kernels.hpp`](../../include/su2/kernels.hpp), verified against exact analytic Bessel moments $\langle w_0 \rangle = I_2(k)/I_1(k)$ and $\langle w_i^2 \rangle = I_2(k)/(k I_1(k))$ in [`tests/test_physics.cpp`](../../tests/test_physics.cpp).
2. **`b1ef31a` — Microcanonical Overrelaxation & Hybrid Schedule:** Added `su2_overrelax`, `overrelax_sweep_parallel`, and `hybrid_step_parallel` (`--n-hb`, `--n-or`, defaulting to `1 HB + 4 OR`), verified for machine-precision global action conservation ($\Delta P < 10^{-13}$) across 25 full-lattice sweeps.
3. **`25e7a17` — Parallel Observables, $\tau_{\text{int}}$, and Raw Time-Series I/O:** Parallelized [`include/su2/observables.hpp`](../../include/su2/observables.hpp) with OpenMP reductions, added Madras–Sokal `integrated_autocorr_time` and `effective_sample_size` in [`include/su2/statistics.hpp`](../../include/su2/statistics.hpp) (tested on white noise and exact AR(1) chains in [`tests/test_statistics.cpp`](../../tests/test_statistics.cpp)), added `tau_P,tau_absL` to scan CSVs, and added `--save-timeseries`.

### Measured Empirical Improvement ($12^3 \times 4$ at $\beta = 2.30$, AMD Ryzen 7 5800H)

| Metric ($12^3 \times 4$, $\beta = 2.30$, $4{,}000$ steps, `skip=1`) | Pure Heatbath (`1 HB + 0 OR`) | Hybrid (`1 HB + 4 OR`) | Improvement |
| :--- | :---: | :---: | :---: |
| $\tau_{\text{int}}(P)$ (in compound steps) | $6.67$ | $2.71$ | **$2.46\times$ fewer steps** |
| $\tau_{\text{int}}(|\bar{L}|)$ (in compound steps) | $53.69$ | $7.43$ | **$7.22\times$ fewer steps** |
| Wall time per compound step (8 cores) | $0.718\text{ ms}$ (1 sweep) | $2.060\text{ ms}$ (5 sweeps) | OR sweep costs **$0.335\text{ ms}$** ($47\%$ of HB) |
| Peak link throughput (12 threads) | $47.71\text{ MLUPS}$ | **$75.19\text{ MLUPS}$** | **$1.58\times$ higher MLUPS** |
| **Wall time per independent $\|\bar{L}\|$ sample** ($2\tau_{\text{int}} T_{\text{step}}$, 8T) | $77.1\text{ ms}$ | **$30.6\text{ ms}$** | **$2.52\times$ net statistical speedup** |
| Measured Binder cumulant $U_4(\beta=2.30)$ | $0.450 \pm 0.019$ | $0.470 \pm 0.013$ | Matches 3D Ising $U_4^* \approx 0.465$ |

### What to Expect as You Scale Further (and Why Tier 3 Is Needed Next)
- **Larger spatial volumes ($L_s = 16, 24$):** Because overrelaxation reduces the dynamical critical exponent $z$, the wall-clock statistical speedup over pure heatbath grows *larger* as $L_s$ increases.
- **Hardware scaling ceiling exposed at 16 threads:** Look closely at the benchmark output when moving from 12 threads to 16 SMT threads on $12^3 \times 4$: throughput *drops* from **$75.2 \to 61.0\text{ MLUPS}$** ($38.5\%$ efficiency). Why? Because every sweep still enters `#pragma omp parallel` **8 separate times** (40 fork/joins per `1 HB + 4 OR` step!) and scatters indirect reads/writes across interleaved AoS `SU2` structs (`fwd`/`bwd` tables + cache-line bouncing). Removing this hardware bottleneck is the exact mission of **Tier 3 (Checkerboard SoA, Single-Region OpenMP, and SIMD)**.

---

## 4. Questions & Exercises

### Conceptual & Analytical Questions
1. **Kennedy–Pendleton Jacobian:** Starting from $p(w_0)\,dw_0 \propto \sqrt{1 - w_0^2}\,e^{k w_0}\,dw_0$ on $[-1, 1]$, carry out the substitution $w_0 = 1 - 2\lambda^2$ explicitly and show why the acceptance ratio is $\sqrt{1 - \lambda^2}$ rather than $\sqrt{1 - w_0^2}$. At what coupling $k$ is the asymptotic approximation $P_{\text{acc}}^{\text{Creutz}}(k) \approx \sqrt{\pi / (2k)}$ equal to $50\%$?
2. **Cayley–Hamilton & Householder Reflection:** Every $M \in SU(2)$ satisfies $M^2 - (\operatorname{Tr} M) M + I = 0$. Substitute $M = U V$ (with $U, V \in SU(2)$), use $M^{-1} = M^\dagger$, and prove component-by-component that $V^\dagger U^\dagger V^\dagger = 2\langle U, V^\dagger \rangle_{\mathbb{R}^4} V^\dagger - U$. Count the floating-point multiplications and additions saved per link compared to two quaternion products.
3. **Why Parity Matters for Overrelaxation:** Suppose you ignored the even/odd checkerboard split and applied `su2_overrelax` to all sites simultaneously in parallel (a Jacobi update) or in lexicographical site order while two threads updated adjacent sites. Would the global Wilson action still be conserved? What happens to detailed balance if you update even sites, then odd sites, in fixed order $\mu = 0, 1, 2, 3$ vs. reversing the order? *(Hint: differentiate **detailed balance** $P(A)T(A\to B) = P(B)T(B\to A)$ from **balance / stationarity** $\sum_A P(A)T(A\to B) = P(B)$.)*

### Hands-On Computational Exercises
4. **Non-Ergodicity of Pure Overrelaxation:** Run `./build/su2_sim` at $\beta = 2.30$ on $8^3 \times 4$ with zero heatbath sweeps (`--n-hb 0 --n-or 5 --Ls 8 --n-beta 1 --beta-min 2.30 --beta-max 2.30 --therm 200 --meas 200 --skip 1 --save-timeseries --mode scan`). Compare the resulting plaquette `P` in `su2_cold_L8.csv` and `su2_hot_L8.csv`. Why do both time series have $\sigma_P = 0$ to 14 decimal places at two completely different values ($P_{\text{cold}} = 1$ and $P_{\text{hot}} \approx 0$)?
5. **Tuning $N_{\text{OR}}(L_s)$ Near Criticality:** Fix $\beta = 2.30$, `Ls = 12`, `--skip 1`, `--meas 4000`, and sweep `--n-or` across $\{0, 1, 2, 4, 8, 12\}$. Plot or tabulate the **net figure of merit** $2\,\tau_{\text{int}}(|\bar{L}|) \times T_{\text{step}}$ (wall-clock milliseconds per independent Polyakov sample). Where is the sweet spot for $L_s = 12$, and how does that optimal $N_{\text{OR}}$ shift when you repeat on $L_s = 16$?
6. **Jackknife Bin-Size Sanity Check:** Using a raw trajectory generated with `--save-timeseries --skip 1 --n-or 0` at $\beta = 2.30$, compute the binned jackknife error $\sigma_{\text{JK}}(|\bar{L}|)$ as a function of bin size $B \in \{1, 2, 5, 10, 20, 50, 100, 200\}$. Verify empirically that $\sigma_{\text{JK}}(B)$ plateaus only once $B \gtrsim 2\tau_{\text{int}}(|\bar{L}|) \approx 107$, and calculate by what factor $B = 1$ underestimates the true statistical uncertainty.
