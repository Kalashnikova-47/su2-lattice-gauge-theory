# Tier 3 — Node-Level HPC & Hardware Sympathy

> **Milestone Focus:** Redesign memory layout, thread orchestration, random-number generation, and SIMD execution around how a modern superscalar multicore CPU actually moves cache lines and executes 256-bit FMA instructions—turning the Tier 2 physics algorithm into a cache-resident, AVX2-vectorized stencil engine peaking at **141.7 MLUPS (57.6 GFLOP/s)** on a single 8-core laptop socket.

---

## 1. Computer Architecture & Stencil Intuition

### 1.1 Cache Lines, Index-Table Bloat, and the L3 Cliff (AoS vs. Checkerboard SoA)

In Tiers 1–2, [`Lattice`](../../include/su2/lattice.hpp) stored links as an interleaved **Array of Structures (AoS)**:

```text
AoS memory: [ U(s=0,mu=0) | U(s=0,mu=1) ]  [ U(s=0,mu=2) | U(s=0,mu=3) ] ...
            |<----- 64B cache line ---->|  |<----- 64B cache line ---->|
```

Each `SU2` quaternion is $4 \times 8 = 32\text{ B}$, so **two different directions share every 64-byte hardware cache line**, and updating even sites (`s = 0, 2, 4, ...` via indirect `even_sites[i]`) touches only one 32-byte half of each cache line per direction while dragging unused neighbors into L1d. Worse still, precomputing 4D neighbor tables (`fwd[vol][4]`, `bwd[vol][4]`, plus `even_sites`/`odd_sites`) costs **$36\text{ B/site}$** on top of the $128\text{ B/site}$ gauge links (**$+28\%$ memory bloat** and 18 scattered indirect pointer gathers per staple).

#### Worked Example 1: Predicting the $24^3 \times 8$ L3-Cache Cliff from `lscpu`

On our target **AMD Ryzen 7 5800H (Zen 3)** processor:
- **L1d:** $32\text{ KiB/core}$ ($256\text{ KiB}$ across 8 cores)
- **L2:** $512\text{ KiB/core}$ ($4\text{ MiB}$ across 8 cores)
- **L3:** **$16.00\text{ MiB}$ shared unified cache**

Consider a $24^3 \times 8$ lattice ($V = 110{,}592$ sites):
1. **Pure $SU(2)$ gauge field:** $110{,}592 \times 4 \times 32\text{ B} = \mathbf{13.50\text{ MiB}}$ — *smaller than the 16 MiB L3 cache!*
2. **Tier 2 AoS working set:** $13.50\text{ MiB} + 3.80\text{ MiB}$ (`fwd`/`bwd`/`parity` tables) $= \mathbf{17.30\text{ MiB}}$ — **overflows the 16 MiB L3 cache into DDR4 DRAM!**
3. **Tier 3 Checkerboard-Split SoA ([`LatticeSoA`](../../include/su2/lattice_soa.hpp)):** Partitions sites by parity $p \in \{0,1\}$, direction $\mu \in \{0..3\}$, and quaternion component $c \in \{0..3\}$ into 32 contiguous 64-byte-aligned planes of length $V/2$, replacing 4D site tables with compact 1D `(y, z, t)` row-shift tables (`n_rows = 24 * 24 * 8 = 4,608` rows $\approx \mathbf{0.11\text{ MiB}}$, zero integer divisions!). Total footprint $= \mathbf{13.61\text{ MiB}}$ — **100% L3-cache resident!**

As verified in Section 3 below, right at $24^3 \times 8$ AoS throughput *drops* as it spills to DRAM while `LatticeSoA` *accelerates* to **134.4 MLUPS ($2.05\times$ faster than AoS)**.

---

### 1.2 Universal Half-$x$ Stencil Geometry & Zero-Gather AVX2 Vectorization

A classic obstacle to SIMD-vectorizing checkerboard lattice QCD is that adjacent sites along $x$ alternate parity (`even, odd, even, odd`), breaking unit-stride vector loads.

`LatticeSoA` solves this by indexing each parity half-lattice along **half-$x$ pencils** $x_h = \lfloor x / 2 \rfloor \in [0, L_x / 2)$ within each row $\text{row}(y,z,t) = y + L_y(z + L_z t)$:

$$h = \text{row}(y,z,t)\cdot\frac{L_x}{2} + x_h, \qquad x = 2x_h + \text{bit}, \qquad \text{bit} = (p + y + z + t) \bmod 2 \in \{0, 1\}.$$

#### Worked Example 2: Why 3 of 4 Axes Become Pure Unit-Stride `vmovupd` Loads

Take an AVX2 4-double vector register (`__m256d`) holding 4 consecutive same-parity sites $x_h \in \{0, 1, 2, 3\}$ on a row with $\text{bit} = 0$ ($x \in \{0, 2, 4, 6\}$):
- **Shifts along $\pm\hat{y}, \pm\hat{z}, \pm\hat{t}$ ($\Delta x = 0$):** Parity flips $p \to 1 - p$, row shifts via `row_fwd`/`row_bwd`, and $x$ does not change—so $x_h' = \lfloor x / 2 \rfloor = x_h$ is **strictly invariant**! All 4 lanes load via a single aligned/unaligned contiguous `vmovupd` with **zero hardware gather (`vgatherdpd`) and zero lane permutes**. (In particular, temporal Polyakov-loop products along $t = 0 \dots L_t - 1$ execute with **100% unshifted unit-stride vector loads**!)
- **Shifts along $+\hat{x}$ ($\Delta x = +1$):** $x' = x + 1 \in \{1, 3, 5, 7\}$. Dividing by 2 gives $x_h' = \lfloor x'/2 \rfloor \in \{0, 1, 2, 3\} = x_h$ when $\text{bit} = 0$, or $\{1, 2, 3, 4\} = x_h + 1$ (still contiguous in memory except for the single wrap lane at $x_h = L_{xh} - 1$!) when $\text{bit} = 1$.
- **Shifts along $-\hat{x}$ ($\Delta x = -1$):** Symmetric—contiguous `x_h` when $\text{bit} = 1$, or contiguous `x_h - 1` (wrapping 1 lane at $x_h = 0$) when $\text{bit} = 0$.

On top of contiguous vector loads, [`kernels_soa.hpp`](../../include/su2/kernels_soa.hpp) applies two arithmetic optimizations:
1. **Fused Dagger Multiplications (`mul_adagb_v4`, `mul_adagbdag_v4`):** Fuses quaternion conjugation signs directly into the FMA trees of $A^\dagger B$ and $A^\dagger B^\dagger$, eliminating standalone sign-flip vector operations.
2. **First-Order Newton–Raphson Unitarity Polish:** Householder overrelaxation is orthogonal, so prior to renormalization $n^2 = \|U'\|^2 = 1 + \epsilon$ with $|\epsilon| < 10^{-14}$. Expanding $n^{-1} = (1 + \epsilon)^{-1/2} = 1 - \tfrac{1}{2}\epsilon + \tfrac{3}{8}\epsilon^2 - \dots$ gives
   $$n^{-1} \approx \frac{3 - n^2}{2},$$
   whose truncation error $\tfrac{3}{8}\epsilon^2 < 10^{-28} \ll 2^{-53}$ is exact to IEEE-754 double precision while replacing non-pipelined 28-cycle `vsqrtpd + vdivpd` instructions with two 4-cycle pipelined vector multiplies/adds!

---

### 1.3 Single-Region OpenMP, NUMA First-Touch & RNG Microarchitecture

1. **40 Fork/Joins $\to$ 1 Persistent Parallel Region:** In Tier 2, a `1 HB + 4 OR` compound step entered `#pragma omp parallel` $5 \times 4 \times 2 = \mathbf{40}$ separate times. [`hybrid_step_soa`](../../include/su2/kernels_soa.hpp) enters `#pragma omp parallel` **once**, synchronizing parity half-sweeps with lightweight `#pragma omp for schedule(static)` barriers so each physical core keeps the exact same `(t, z, y)` slab warm in its private $512\text{ KiB}$ L2 cache across directions and OR sweeps.
2. **NUMA First-Touch Page Placement:** `LatticeSoA` allocates raw 64-byte-aligned virtual pages (`operator new[]`) without zero-filling on thread 0, then immediately runs `cold_start()` under the identical `#pragma omp parallel for schedule(static)` row partition so Linux faults physical DRAM pages onto the local memory controller of the owning core.
3. **Cache-Line-Aligned `xoshiro256++` & Stateless `Philox4x32-10` ([`rng.hpp`](../../include/su2/rng.hpp)):**
   - `std::mt19937_64` carries a bloated **$2{,}504\text{-byte}$ state** per thread (~8% of L1d cache). `Xoshiro256PlusPlus` uses **$32\text{ bytes}$** (`4 x uint64_t`), wrapped in `alignas(64) CacheAlignedRNG` so adjacent threads never false-share a cache line, and converts bits to $(0,1)$ doubles in two shifts/multiplies.
   - `Philox4x32_10` (validated against the Salmon et al. *Random123* Known-Answer Test vector) provides a **stateless counter-based bijection** keyed by `(seed, sweep_mu, site_id)`—guaranteeing **bit-for-bit identical Markov trajectories at 1, 4, or 16 threads**.

---

### 1.4 Worked Example 3: Roofline Model & Floating-Point Chaos in Non-Abelian Dynamics

- **Exact FLOP & Traffic Accounting:**
  - `compute_staple`: 12 quaternion products ($12 \times 28 = 336$ FLOPs) + 6 quaternion adds ($24$ FLOPs) $= \mathbf{360\text{ FLOPs}}$.
  - `su2_overrelax` + polish: $+37\text{ FLOPs} \implies \mathbf{397\text{ FLOPs/link}}$.
  - `su2_heatbath`: $+\sim 85\text{ FLOPs} \implies \mathbf{445\text{ FLOPs/link}}$.
  - Weighted average for `1 HB + 4 OR`: $(445 + 4 \times 397) / 5 = \mathbf{406.6\text{ FLOPs/link}}$.
  - Uncached logical stencil traffic (18 staple reads + 1 link read + 1 link write): $20 \times 32\text{ B} = \mathbf{640\text{ B/link}}$ (arithmetic intensity $I_{\text{uncached}} \approx 0.64\text{ FLOP/B}$). When neighboring spatial planes hit in L2/L3 cache so each unique link streams roughly twice from DRAM, effective DRAM intensity rises to $I_{\text{DRAM}} \approx 2.5\text{--}3.2\text{ FLOP/B}$.
- **IEEE-754 FMA Non-Associativity Meets Yang–Mills Chaos:**
  When verifying [`test_hpc_soa.cpp`](../../tests/test_hpc_soa.cpp), scalar SoA (`Lx = 6`) matched scalar AoS with **`max_err = 0.0` (bit-exact)** over 10 deterministic OR sweeps. With AVX2 enabled (`Lx = 8, 12, 16`), balanced SIMD tree reductions `(q0*q0 - q1*q1) - (q2*q2 + q3*q3)` differ from left-folded scalar evaluation by $\sim 5 \times 10^{-14}$ after 1 sweep. Over 10 sweeps, that $10^{-14}$ perturbation grows exponentially ($\sim 15\times$ per sweep, positive Lyapunov exponent $\lambda_L \approx 2.7$) while **conserving the global Wilson plaquette action to $< 10^{-13}$**! Deterministic lattice Yang–Mills dynamics is a chaotic symplectic/microcanonical flow on the constant-energy manifold (Matinyan, Savvidy 1981).

---

## 2. Present State (Tier 2) & Its Hardware Cons

1. **AoS memory bloat & gather indirection:** $36\text{ B/site}$ of 4D `fwd`/`bwd`/`parity` tables pushed medium lattices ($24^3 \times 8$) out of the 16 MiB L3 cache and prevented SIMD vectorization.
2. **40 OpenMP fork/joins per compound step:** Repeated team teardown/setup degraded strong-scaling efficiency on small/medium volumes.
3. **Heavyweight `mt19937_64` state & thread-count-dependent trajectories:** $2.5\text{ KiB}$ RNG state per thread and `std::uniform_real_distribution` wrapper overhead.
4. **Thread-pinning pitfall under dynamic `omp_set_num_threads`:** Setting `OMP_PROC_BIND=close OMP_PLACES=cores` while resizing OpenMP teams dynamically inside one process packed multiple threads onto the same physical cores in `libgomp`, whereas static team sizing or spread/OS core distribution scales cleanly across all 8 physical cores and 16 SMT threads.

---

## 3. What Tier 3 Changes & Measured Benchmarks

### Summary of Atomic Commits on `feat/tier3-node-hpc`
1. **`197563e` — Fast HPC RNGs:** Added [`rng.hpp`](../../include/su2/rng.hpp) (`Xoshiro256PlusPlus`, `CacheAlignedRNG`, `Philox4x32_10`, `PhiloxSiteStream`) and [`test_rng.cpp`](../../tests/test_rng.cpp).
2. **`1e789d7` — Checkerboard-Split SoA Layout:** Added [`lattice_soa.hpp`](../../include/su2/lattice_soa.hpp) with 64B-aligned parity/direction/component planes, NUMA first-touch initialization, and AoS round-trip + stencil tests in [`test_hpc_soa.cpp`](../../tests/test_hpc_soa.cpp).
3. **`207a6af` — Division-Free AVX2 Kernels, Single-Region OpenMP & Roofline Suite:** Added [`kernels_soa.hpp`](../../include/su2/kernels_soa.hpp), [`observables_soa.hpp`](../../include/su2/observables_soa.hpp), `--layout <soa|aos>`, and `--mode roofline` in [`benchmarks.hpp`](../../include/su2/benchmarks.hpp).

### Table 1: Strong Scaling — Tier 2 AoS vs. Tier 3 SoA+AVX2 ($16^3 \times 4$, `1 HB + 4 OR`, Ryzen 7 5800H)

| Threads | Tier 2 AoS (MLUPS) | Tier 3 SoA+AVX2 (MLUPS) | SoA Sustained GFLOP/s | Logical Stencil GB/s | Speedup vs. AoS |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | $10.52$ | **$19.92$** | $8.10$ | $12.75$ | **$1.89\times$** |
| **2** | $20.06$ | **$37.01$** | $15.05$ | $23.68$ | **$1.85\times$** |
| **4** | $38.24$ | **$67.11$** | $27.29$ | $42.95$ | **$1.76\times$** |
| **8** *(8 cores)* | $71.44$ | **$123.35$** | $50.15$ | $78.94$ | **$1.73\times$** |
| **12** | $74.18$ | **$120.89$** | $49.15$ | $77.37$ | **$1.63\times$** |
| **16** *(16 SMT)* | $87.95$ | **$141.69$** | **$57.61$** | **$90.68$** | **$1.61\times$** |

*(Compared to Tier 1's pure-HB peak of $47.7\text{ MLUPS}$, link-update throughput increased **$2.97\times$**, and combined with Tier 2's Overrelaxation autocorrelation reduction, net statistical sampling speed at $\beta_c$ is **$> 4.5\times$ faster** on the exact same laptop CPU!)*

### Table 2: Cache-Hierarchy to DRAM Volume Sweep (8 Physical Cores, `1 HB + 4 OR`)

| Lattice Volume | Sites | SoA Footprint | AoS Footprint | Primary Memory Tier | AoS (MLUPS) | SoA+AVX2 (MLUPS) | SoA GFLOP/s | Speedup vs. AoS |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **$8^3 \times 4$** | $2{,}048$ | $0.25\text{ MiB}$ | $0.32\text{ MiB}$ | Aggregate L1d / L2 | $67.62$ | **$114.36$** | $46.50$ | **$1.69\times$** |
| **$12^3 \times 4$** | $6{,}912$ | $0.84\text{ MiB}$ | $1.08\text{ MiB}$ | Per-Core L2 ($4\text{ MiB}$) | $72.48$ | **$121.88$** | $49.56$ | **$1.68\times$** |
| **$16^3 \times 4$** | $16{,}384$ | $2.00\text{ MiB}$ | $2.56\text{ MiB}$ | L2 / Shared L3 | $71.20$ | **$122.67$** | $49.88$ | **$1.72\times$** |
| **$20^3 \times 6$** | $48{,}000$ | $5.86\text{ MiB}$ | $7.51\text{ MiB}$ | Shared L3 ($16\text{ MiB}$) | $75.22$ | **$131.55$** | $53.49$ | **$1.75\times$** |
| **$24^3 \times 8$** | $110{,}592$ | **$13.50\text{ MiB}$** | **$17.30\text{ MiB}$** | **L3 Cliff (SoA in L3, AoS spills!)** | $65.42$ | **$134.40$** | **$54.65$** | **$2.05\times$** |
| **$32^3 \times 8$** | $262{,}144$ | $32.00\text{ MiB}$ | $41.00\text{ MiB}$ | Dual-Channel DDR4 DRAM | $37.03$ | **$45.74$** | $18.60$ | **$1.23\times$** |

---

## 4. Questions & Exercises

### Conceptual & Microarchitectural Questions
1. **L3 Cliff Prediction:** Suppose you move this code to an AMD EPYC server node with a $256\text{ MiB}$ L3 cache per CCD. What is the largest symmetric $L^4$ lattice that stays L3-resident under `LatticeSoA` ($128\text{ B/site}$) versus `Lattice` AoS ($164\text{ B/site}$)?
2. **Newton–Raphson Unitarity Bound:** Prove that if $\|U'\|^2 = 1 + \epsilon$ with $|\epsilon| \le 10^{-7}$ (e.g., single-precision FP32), a *single* polish step $\tilde{U} = \frac{3 - \|U'\|^2}{2} U'$ achieves $\big|\|\tilde{U}\|^2 - 1\big| \le \frac{3}{4}\epsilon^2 + O(\epsilon^3) < 10^{-14}$. Why is this faster and just as accurate as `1.0f / sqrtf(norm2)` in mixed-precision GPU LQCD kernels?
3. **SIMD Rejection Divergence:** In [`kernels_soa.hpp`](../../include/su2/kernels_soa.hpp), `overrelax_v4` runs 100% in 4-wide AVX2 registers, whereas `update_parity_mu_heatbath_row` computes the 6-staple sum in AVX2 (`360 FLOPs/site`) and performs the Kennedy–Pendleton scalar `while` loop per lane (`~85 FLOPs/site`). Design a masked SIMD lane-refill strategy (`_mm256_cmp_pd` + `_mm256_blendv_pd`) using `Philox4x32_10` to keep all 4 lanes vectorized during rejection sampling, and estimate the expected speedup for `1 HB + 4 OR` vs. `1 HB + 0 OR`.

### Hands-On HPC Experiments
4. **Reproducing the Cache-to-DRAM Roofline Curve:** Build in Release mode (`make`) and run `./build/su2_sim --mode roofline --out-dir results/raw`. Plot `SoA_MLUPS` and `AoS_MLUPS` from `results/raw/roofline_volumes.csv` against working-set size in MiB on a log-$x$ axis, marking your CPU's L2 and L3 cache boundaries from `lscpu`.
5. **Thread Affinity (`spread` vs. `close`):** Compare fixed-8-thread execution on $24^3 \times 8$:
   - `OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=spread ./build/su2_sim --mode benchmark --bench-ls 24 --Lt 8 --bench-sweeps 30`
   - `OMP_NUM_THREADS=8 OMP_PLACES=threads OMP_PROC_BIND=close ./build/su2_sim --mode benchmark --bench-ls 24 --Lt 8 --bench-sweeps 30`
   Explain the throughput difference in terms of core L2 capacity ($8 \times 512\text{ KiB}$ vs. $4 \times 512\text{ KiB}$) and dual-FMA port contention between SMT siblings.
6. **Measuring the Yang–Mills Lyapunov Exponent:** Modify `test_hpc_soa.cpp` to perturb a single link component on a thermalized $8^4$ `LatticeSoA` by $\delta_0 = 10^{-14}$ (reunitarizing that link), evolve both the unperturbed and perturbed copies for $t = 1 \dots 15$ deterministic `overrelax_sweep_soa` sweeps, and fit $\ln \|\Delta U(t)\|_2 \approx \ln \delta_0 + \lambda_L t$ while verifying $\big|P_{\text{pert}}(t) - P_{\text{orig}}(t)\big| < 10^{-13}$. How does $\lambda_L$ depend on $\beta$ from strong coupling ($\beta = 1.0$) to weak coupling ($\beta = 6.0$)?
