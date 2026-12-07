# Experimental velocity-warp factor sampler

This opt-in extension replaces the harmonic conductivity warp with a per-factor
velocity-field (flow) warp. It is a model change and an experiment, not a promoted
method. The Gibbs composition is otherwise the harmonic runner's, unchanged:
type-specific loadings, gene noise, sharing .2, MGP, exact PX, sufficient
statistics, the stepped-out nugget slice, PyMC NUTS with a full metric, provisional
adaptation, settling, fresh final adaptation, health windows, per-factor rewarming,
checkpoints and exact resume. `VelocityRunner` subclasses the harmonic `Runner`
through its model hooks (`build_targets`, `initial_position`, `prepare_state`,
`fold_report`, `identity_inputs`). Those defaults reproduce the harmonic and flat
runners bit for bit.

## Model for one factor

The collapsed factor conditional is the harmonic one with a different geometry. With
Gibbs pseudo-observations $c_i/u_i$, the conditional is

$$
\frac{c}{u} \sim N\!\left(0,\; v_s R(z) + \operatorname{diag}\!\left(v_n + 1/u\right)\right),
\qquad R_{ij} = \exp\!\left(-\tfrac12 \lVert z_i - z_j\rVert^2\right),
$$

with warped coordinates

$$
z(s) = 13\, A\, \varphi(s), \qquad \varphi = \text{time-one flow of } \dot x = v(x).
$$

$A$ is lower triangular with the harmonic runner's bounded coordinates (tanh,
widths 1.5, 2.5, 1.5). It carries global scale and anisotropy, so the outer GP range
is fixed at one. Each component of the velocity is an mgcv thin-plate regression
spline, `s(x, y, bs = "tp", m = 3)`. Its spectrum is $\lvert\omega\rvert^{-2m}$, which
matches a Matérn tail with $\nu = m - 1 = 2 > 1$. That condition is what makes the
velocity prior insensitive to the basis dimension $k$; with $m = 2$ the prior is not.

The thin-plate null space is split by degree:

- **Constant fields are dropped.** They only translate the tissue, which the
  isotropic paint cannot see.
- **Linear fields are dropped.** Their flow is a linear map, which $A$ already
  carries. Keeping both would create a ridge between them.
- **Quadratic fields (the bending fields) are kept**, with their own proper prior.
  They carry no bending energy, so the thin-plate penalty says nothing about them.

**Bending-field coordinates and prior.** mgcv's own null-space columns have an
internal, design-dependent scaling (about $8.5x^2$ per unit coefficient on the
1,600-cell research design, $9.0x^2$ on the 400-cell fixture), and their $x^2 : xy$ ratio
is not the one rotation invariance needs. The bending fields are therefore written as
the monomials $(x^2,\ \sqrt2\,xy,\ y^2)$ about mgcv's centre, which span the same space.
These are the Frobenius coordinates $(M_{11}, \sqrt2 M_{12}, M_{22})$ of the quadratic
form $x^\top M x$, so an iid normal prior on them is the isotropic Gaussian on symmetric
matrices. That prior is rotation invariant (a rotated frame acts orthogonally on the
coordinates, for each component and across components) and means the same on every
tissue.

Quadratic winds blow up in finite time, so the width is chosen so that prior draws
are defined warps of tissue scale. With the penalized part at $\rho = \log 10^{0.17}$ (400 prior
draws, exact flow, tissue normalized to unit longest side):

| Bending sd | Prior draws that blow up | Largest cell displacement, median / 99% |
|---|---|---|
| 0.25 (default) | 0% | 0.25 / 0.69 tissue widths |
| 0.50 | 1.7% | 0.64 / 4.7 |
| 0.83 (the earlier mgcv-unit setting, "0.1") | 24% | 1.27 / 7.7 |

Research fits had bending coordinates of RMS 0.43 (largest 1.07); the data can pull
coefficients that far, at a prior cost.

Penalized modes are diagonalized by the thin-plate penalty (eigenvalues $p_j$) and
non-centered:

$$
\beta_j = \frac{u_j}{\sqrt{\lambda p_j}}, \qquad u \sim N(0, I), \qquad
\rho = \log\lambda \sim \pi(\rho) \ \text{(see "Prior on } \rho\text{")}.
$$

The NUTS position is
$q = [\log v_s,\ \rho,\ \text{3 affine coordinates},\ u\ (2 \times \text{columns})]$.
A state whose flow is non-finite (blowup, or a path leaving the wind grid), or whose
covariance fails Cholesky, has zero density. The target returns $-\infty$, NUTS
records a divergence, and the count is logged as `invalid_states`.

## Moving the cells: flow modes

The warp is one steady wind blown for unit time, computed fresh from the original
tissue at every likelihood evaluation, integrated by RK4 (`steps`, default 4). The
modes differ only in how cells are carried; gradients are exact in all of them
(hand-derived likelihood gradient, JAX reverse mode through the flow).

- **`grid` (recommended).** The wind is steady, so it is tabulated once per evaluation
  on a large fixed grid, and every cell follows it by cubic B-spline interpolation. The
  table is a fixed linear map of the coefficients, $C = M\beta$. Here $M$ is the
  thin-plate basis at the grid nodes, with the B-spline prefilter folded in, built once
  per run. Each lookup touches 16 grid values.
  - **Smoothness:** the interpolated wind is $C^2$ in $x$, so paths crossing grid
    cells cause no gradient jumps.
  - **No folds:** cells still follow a smooth wind, so the warp is fold-free whatever
    the interpolation error.
  - **Grid edge:** a path whose stencil leaves the grid makes the state undefined
    (rejected). `grid_margin` sets how far past the tissue the grid extends.
- **`cells`.** Every cell follows the exact thin-plate wind. Exact up to RK4, but each
  wind lookup costs one radial evaluation per knot, at every cell and RK stage.
- **`mesh`.** The flow is integrated for the nodes of a regular mesh over the cells'
  bounding box, and cells are read off by fixed barycentric weights. The map is
  piecewise linear: fold-checked by triangle orientation, exact for locally affine
  warps, inaccurate where the warp bends within one triangle.

Accuracy against exact flow with the same RK4 steps, on the research fan fits
(1,600 cells, $k = 40$), in correlation lengths of the warped space (max / median):

| Warp | Mesh 21×21 | Mesh 41×41 | Grid, spacing 1/60, margin 1.5 |
|---|---|---|---|
| Fan 1.0 (fitted) | 0.019 / 0.004 | 0.0027 / 0.001 | $1.2\times10^{-9}$ / $3\times10^{-10}$ |
| Fan 1.4 (fitted) | 0.035 / 0.006 | 0.0051 / 0.002 | $2.5\times10^{-9}$ / $4\times10^{-10}$ |
| Fan 1.4, coefficients ×2 | 0.40 / 0.009 | 0.10 / 0.003 | $4.6\times10^{-9}$ |

At ×2 the exact flow carries a cell 1.01 tissue widths beyond the tissue, so a grid
margin of 1.0 rejects that state; 1.25 or more reproduces it. Grid spacings from 1/30
to 1/120 all give errors below $10^{-7}$ (1/30: $3.6\times10^{-8}$ on fan 1.4,
$6.9\times10^{-8}$ at ×2). Spacing does not change the lookup cost, but it sets the size
of the table $M\beta$, which is formed (and transposed in the adjoint) at every
evaluation and dominates the cost at small $n$. The default is therefore spacing 1/30
with margin 1.5.

Cost of cell positions, value + exact gradient (this machine, 2 cores):

| | 1,600 cells | 15,000 cells |
|---|---|---|
| `cells` | 0.05 + 0.25 s | 0.59 + 2.86 s |
| `mesh` 21×21 | 0.017 + 0.074 s | 0.017 + 0.076 s |
| `grid` 1/60, margin 1.5 | 0.003 + 0.019 s | 0.015 + 0.126 s |

**Where a gradient's time goes** (one target value and gradient, this machine, 1 core;
JAX call overhead 0.004 ms and PyMC's per-gradient bookkeeping 0.03 ms are negligible):

| | 100 cells | 400 cells | 1,600 cells |
|---|---|---|---|
| Full gradient, dense engine | 2.9 ms | 13.8 ms | 192 ms |
| Dominant pieces | flow table and adjoint | inverse, flow adjoint | inverse of $V$ (LAPACK `potri`), Cholesky |

The dense inverse uses `potri`, half the time of solving against the identity, and
the grid defaults to spacing 1/30. Together these gave 1.8× at 100 cells and 1.6× at
1,600, and nothing measurable at 400.

With the torus engine at 15,000 cells, the Woodbury step (forming $\Phi^\top\Phi$ and
back-propagating through it, $O(nR^2)$) is 73–90% of the gradient: 1.1 s at 797
features, 5.5 s at 1,961 on this CPU. Features, flow and everything else together are
about 10–25%.

**Diagnostics** (`velocity_geometry` event, every saved state):
- `flips`: cells (or triangles) whose finite Jacobian determinant is $\le 0$. For
  `grid` and `cells` this is the per-cell Jacobian of the discrete flow map.
- `nonfinite`: cells whose map is undefined.
- `out_of_grid`: cells that left the grid (`grid` only).
- Area-ratio range.
- `approx_error_corr`: for `grid` and `mesh`, the largest gap to exact flow over a
  fixed subset of 256 cells, in correlation lengths.
- `rk_error_corr`: estimated RK4 step error of the exact wind on the same subset (step
  halving, Richardson factor 16/15). With the grid this accurate, RK4 is the larger
  error. It was about $10^{-4}$ correlation lengths on the fitted fans with 4 steps,
  and 0.03 at the ×2 warp, where 8 steps would bring it to 0.002.

## Smoothing: NUTS plus interweaving

NUTS moves $\rho$ jointly with the non-centered $u$. When the data pin some modes
sharply, that parameterization can mix slowly in $\rho$. After each NUTS transition the
runner therefore makes one exact centered Gibbs move. It holds $\beta$ fixed, so the
warp and likelihood are unchanged, and slice-samples

$$
p(\rho \mid \beta) \propto \pi(\rho)\,
\lambda^{r/2} \exp\!\left(-\tfrac{\lambda}{2} \textstyle\sum_j p_j \beta_j^2\right),
$$

then re-expresses $u_j = \beta_j \sqrt{\lambda p_j}$. Here $\pi$ is the target's $\rho$
prior and $r$ is the number of penalized coefficients. This is ancillarity–sufficiency
interweaving (Yu and Meng, 2011). A unit test checks that the composition preserves the
prior, for both priors below.

`bsfm.velocity.smoothing` also provides `RhoFixedView` (the conditional of variance,
affine and $u$ given $\rho$) and `rho_given_u` (an exact slice update of the non-centered
conditional). Together they would make $\rho$ a pure Gibbs block. They are tested but not
wired into the runner: in sandbox comparisons they cut NUTS trajectories 2–4×, but
$\rho$ mixed worse and results flipped between seeds, so there is no robust gain yet.

**Scale of $\lambda$.** The basis is exported with `scale.penalty = FALSE`, so $S$ is the
true thin-plate bending energy $J(v_c)$ of each component. mgcv's default instead
divides $S$ by a design-dependent factor (convenient for `gam`'s optimizer). Under that
default the same function's energy changed about 6× between 400 and 1,600 cells;
with the true energy it changes by about 1% (tested in `test_velocity_basis.py`).
$\lambda$ therefore means the same thing on any tissue, given coordinates normalized
so the tissue's longest side is 1 (as `bsfm.preprocessing` does). The default factor is
recorded in the basis metadata, so earlier values convert exactly:
$\lambda_{\text{true}} = \lambda_{\text{default}}/\text{factor}$. Single-factor LAML fits
($m = 3$, 1,600 cells, factor 2161.5) selected $\log_{10}\lambda_{\text{default}} = 2, 2.5,
3$ and $5$ (the last at the grid edge), which is $-1.33$ to $1.67$ in true units.

### Prior on $\rho$

The default is the penalized-complexity (PC) prior on the wind scale
$\sigma = \lambda^{-1/2}$ (Simpson, Rue, Riebler, Martins and Sørbye, 2017), an exponential
prior $\pi(\sigma) = \theta e^{-\theta\sigma}$. On $\rho$,

$$
\log \pi(\rho) = \log\tfrac{\theta}{2} - \theta e^{-\rho/2} - \tfrac{\rho}{2}.
$$

- **Toward rough winds** ($\rho \to -\infty$), it decays double-exponentially.
- **Toward stiff winds** ($\rho \to +\infty$), it decays only like $e^{-\rho/2}$, so the
  warp shrinks toward none when the data are silent.
- **Calibration:** one statement, $P(\rho < \text{floor}) = \text{probability}$. The default
  is $P(\rho < -3) = 1\%$, giving $\theta = 1.03$ and a prior median of $\rho = 0.79$.

**Why the lower tail matters.** Rough winds are where the sampler struggles. Evidence on
frozen conditionals from a four-factor synthetic run:
- At $\rho = -4$ the conditional is not log-concave: the Hessian has a negative
  curvature direction.
- With $\rho$ held fixed and NUTS adapted at each value (factor 0), the low end needs
  twice the trajectories and is the only place with divergences:

| Fixed $\rho$ | Divergences / 150 | Leapfrogs (median) | Step size |
|---|---|---|---|
| $-4$ | 3 | 127 (cap) | 0.10 |
| $-3$ | 2 | 127 (cap) | 0.14 |
| $-2$ | 0 | 63 | 0.18 |
| $0$ | 0 | 63 | 0.26 |

- In chains where $\rho$ moves, a step size learned at one $\rho$ is used at another.
  Divergences then concentrated below $\rho = -2$: 23–46% of draws there, against 0–5%
  above.

The earlier choice, $\rho \sim N(0.39, 2.5^2)$, put 17% of its mass below $-2$ and 4%
below $-4$. The PC prior puts 6% below $-2$ (versus 17%) and 0.05% below $-4$ (versus 4%).
The normal prior remains available for comparison. The runner logs the prior and the
implied RMS wind speed at its median (`velocity_prior` event).

## Likelihood engines

- `dense`: exact $n \times n$ Cholesky, with the inverse from LAPACK `potri`. This is
  the reference, for small and medium tissues.
- `torus`: Fourier features of the unit squared-exponential kernel on a periodic box.
  - **Box:** follows the warped tissue (soft-max extent, 10% margin, a pad of 4
    correlation lengths), so wrap-around images stay at least 4 correlation lengths
    away.
  - **Frequencies:** integer lattice points $k$, at physical frequency
    $\omega = (2\pi k/P)\,A^{-1}$. $A$ enters only through the spectral weights.
  - **Index set: fixed by the user.** The recipe gives the number of features
    (`"features"`, e.g. 1,200 at 15,000 cells), chosen once and generously. It becomes
    the lowest physical frequencies of the box around the unwarped tissue: the
    half-plane of integer $k$ with the smallest $(k_x/E_x)^2 + (k_y/E_y)^2$, $E$ the
    tissue extent (`torus.index_from_count`). It depends only on the tissue's shape and
    the count, so it is known before the run and never changes: no warmup sizing, no
    resizing, the same set on resume.
  - **Accuracy:** the remaining error is frequency truncation. Every saved state reports
    `captured_variance` $=\phi_i^\top\phi_i$, the share of the kernel's unit variance
    the features represent (the same for every cell; about $1 - e^{-r^2/2}$ for
    `reach` $r$, the smallest frequency left out, in inverse correlation lengths).
    It falls when the outer range gets fine relative to the tissue ($A$ grows) or the
    warp spreads the tissue out.
  - **Alert, never a reaction:** below 0.999 captured (reach about 3.7) the runner emits
    `torus_accuracy_alert` with the factor, sweep and numbers. Nothing in the chain
    changes; more features would be a new run.
  - **What 1,200 features cover:** for a square tissue, 600 frequencies fill a half disc
    of radius about 19.5 in $k$, so reach stays above 3.7 while the box spans at most
    $2\pi\cdot 19.5/3.7 \approx 33$ correlation lengths. With the 10% margin and the pad
    of 4 correlation lengths on each side, that is an outer correlation length of at
    least about 1/23 of the tissue width. Elongated tissues are similar, along each axis.
  - **Likelihood:** Woodbury when features < cells, otherwise $n \times n$, with two
    exact algebras chosen by `"torus_algebra"` (next subsection). `"features"` forms
    $\Phi$ and uses a hand-derived Woodbury gradient, as in the TQFF feature likelihood
    (the $O(nR^2)$ work is $\Phi^\top D^{-1}\Phi$ and $\Phi M^{-1}$). `"structured"`
    never forms $\Phi$.
  - **Dense fallback (CPU runner only):** if the requested count is at least the number
    of cells, `VelocityRunner` uses the exact dense kernel for that tissue. The feature
    runner has no dense path and refuses at start-up.
  - **Coverage certificate:** nearest wrap-around image by k-d tree, $O(n\log n)$.

Accuracy against features on a near-isotropic 600-cell test state (torus minus dense):

| Features | Captured variance | Log-likelihood error | Max gradient error |
|---|---|---|---|
| 201 | 0.9985 (reach 3.4) | $2.2\times10^{-2}$ | $5.4\times10^{-1}$ |
| 401 | 0.999995 (reach 4.75) | $3.5\times10^{-4}$ | $1.8\times10^{-2}$ |

### Structured algebra (`"torus_algebra": "structured"`)

The torus frequencies are integer lattice points $k$ at phases $x_i = 2\pi w_i/P$, and
$\Phi = B\,\mathrm{diag}(a)$ with $B = [1, \cos(k\cdot x), \sin(k\cdot x)]$. Every entry of
$B^\top D^{-1} B$ is a weighted sum at a difference or sum of two lattice frequencies:

$$
\cos_k\cos_l = \tfrac12\,\mathrm{Re}\,[T(k-l) + T(k+l)],\quad
\sin_k\sin_l = \tfrac12\,\mathrm{Re}\,[T(k-l) - T(k+l)],\quad
\cos_k\sin_l = \tfrac12\,\mathrm{Im}\,[T(k+l) - T(k-l)],
$$

with $T(\Delta) = \sum_i d_i\, e^{i\Delta\cdot x_i}$ and $d = 1/D$. The differences and
sums fill a small grid, $(3K_x+1)\times(4K_y+1)$: 58 × 77 for 1,199 features on a
square tissue. The exponential factors by axis, so the whole grid is one product,
$T = E_x^\top\,\mathrm{diag}(d)\,E_y$, costing $n \cdot 58 \cdot 77$ instead of $nR^2$.
This is the Toeplitz-plus-Hankel structure of equispaced Fourier GPs
([Greengard et al., arXiv:2210.10210](https://arxiv.org/abs/2210.10210)). With a grid
this small the sums are evaluated exactly, so no NUFFT and no new dependency are needed.
The $R\times R$ Cholesky and its exact log-determinant are unchanged. Reverse mode runs
through the same small product and an index gather (a scatter-add backward), plus a
hand VJP of the Gaussian core $\tfrac12 b^\top M^{-1}b - \tfrac12\log\det M$, so the
gradient has no $nR^2$ term either. It matches `"features"` to $10^{-12}$ in value and
gradient (`tests/test_velocity_torus.py`).

Log-likelihood and gradient, jitted, this machine (2 CPU threads):

| Cells | Features | Grid | `features` | `structured` | Speedup |
|---|---|---|---|---|---|
| 2,372 | 1,199 | 58 × 77 | 407 ms | 159 ms | 2.6× |
| 15,000 | 799 | 49 × 65 | 751 ms | 142 ms | 5.3× |
| 15,000 | 1,199 | 58 × 77 | 1,826 ms | 270 ms | 6.8× |
| 15,000 | 1,599 | 67 × 89 | 2,513 ms | 445 ms | 5.6× |

After this change the $R^3$ Cholesky and the $M^{-1}$ needed for its gradient dominate.
GPUs run large matrix products far more efficiently than small Cholesky factorizations,
so the GPU speedup will be smaller than on the CPU and must be measured. On a GPU the
scatter-add backward is not bit-deterministic unless
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` is set. The feature runner's paint draws
still form $\Phi$ (once per sweep per factor, not per leapfrog).

## Feature-space Gibbs sweep (`bsfm.velocity.feature`)

For a matched device benchmark use `python -m bsfm.velocity.validate_structured`.
Supply the admitted basis, location NPZ, frozen recipe, and saved numerical probe
states (`q`, `logn`, `u`, `ct`, `penalty`); specify the loading dimensions with
`--genes` and `--types`. It alternates both algebras at identical states, reports
compilation separately, materializes every value/gradient before stopping the
timer, and checks the nugget gradient as well. Additional cell counts are
deterministic computational inputs in the same bounding box, not new recovery
experiments. Equality uses absolute and relative tolerances of `1e-10` and also
reports the stricter absolute-only result. Selected directional finite differences
provide an independent gradient check. Torus truncation diagnostics are separate
from equality of the two algebras; algebra parity does not certify the kernel.

`tests/velocity_structured_gpu_check.py --out OUT` performs a small structured GPU
Gibbs run and a real SIGTERM/resume comparison on private checkpoints. Its shortened
adaptation tests execution and reproducibility only. Start the entire process with
`--xla_gpu_deterministic_ops=true` in `XLA_FLAGS`. It refuses to certify a resume
whose scientific state, adaptation state, or RNG state differs. This check neither
changes existing frozen jobs nor promotes a numerical path to the default.

`VelocityRunner` evaluates the NUTS target in feature space with the torus engine, but
its paint draws, joint paint, orbit moves and saved kernels use the harmonic runner's
dense $n \times n$ covariance. `VelocityFeatureRunner` replaces those four pieces with
the integration branch's device algebra (`bsfm.sampler.gaussian_device`, the kernels
the harmonic `FeatureRunner` uses), applied to the torus features $\Phi$ of the
current warp:

| Gibbs piece | Feature-space version |
|---|---|
| Single paint $\eta_j \mid \cdot$ | `gaussian_device.single_paint` ($R \times R$ Cholesky) |
| Joint paint | `gaussian_device.draw_joint` (canonical feature PCG, actual residual checked) |
| Orbit moves | `harmonic.feature_target.FeatureOrbits` |
| Saved kernels | $\Phi_{\text{cells}}\Phi_{\text{cells}}^\top$ on the bank cells only |

No $n\times n$ matrix is formed in the sweep: memory $O(nR)$, time $O(nR^2)$. The
distributions are exactly those of `VelocityRunner` with the torus engine; only the
linear algebra differs. Tests: the single paint equals the exact paint conditional
(mean and covariance, against dense algebra); zero feature columns leave the joint
draw unchanged and its mean equals the dense joint posterior mean; a run reaches
production and resumes bit-identically with every dense path patched to raise.
`FeatureOrbits` now takes the number of cells from the features instead of the
harmonic PDE, so both targets can use it; the harmonic path is unchanged.

## Running

Build and admit the basis once per prepared root (needs R with mgcv). The basis
files are pinned in the run identity, so a different basis refuses to resume.

```bash
python -m bsfm.velocity.prepare_basis --root ROOT --out ROOT_BASIS --k 40 --m 3
python -m bsfm.velocity.run --root ROOT --out OUT --rule RULE --seed 171 --recipe RECIPE.json
```

The recipe requires an explicit top-level loading-prior choice as well as a
`velocity` block. New recipes must not inherit a prior implicitly:

```json
"loading_prior": "original",
"velocity": {"basis": "ROOT_BASIS", "engine": "dense",
             "rho_prior": {"type": "pc", "floor": -3, "floor_probability": 0.01},
             "quad_sd": 0.25, "steps": 4, "interweave": true,
             "flow": "grid", "grid_spacing": 0.0333, "grid_margin": 1.5}
```

Use `"loading_prior": "nugget_anchored"` for prior A, with the existing fixed
calibration `c0 = 0.5`. This applies the Gaussian hierarchy to
`A = sqrt((1-zeta)/c0) B`, where `B = alpha Lambda`. The implementation reuses
`harmonic.full_prior` for all conjugate loading/local/global shrinkage scales and
the orbit loading precision. The velocity conditional uses
`d/2 (log v_n - log c0) - v_n P/(2 c0)` in place of
`d log alpha - alpha^2 P/2`; its nugget derivative includes both the normalization
and quadratic. The velocity, smoothing, zeta, and log-alpha priors do not change.
Original alpha/PX preserves B, the normalized paint, and zeta and is unchanged.

Prior A additionally requires `nugget_anchored_prior` in the method declaration.
Orbit moves remain an independent `orbit_updates` choice and require their own
`loading_paint_orbits` declaration. Neither choice is promoted by this port.
The prior is part of checkpoint identity: changing it starts a new experiment,
not a continuation. Frozen older recipes reproduce with their original commit;
they must not be edited in place. `test_velocity_loading_prior.py` compares the
loading density and both scale derivatives against harmonic `AlternativeTarget`,
checks runner and orbit energies, and checks rejection of a changed-prior resume.
Feature integration tests exercise both priors through production and exact resume.

For `"flow": "mesh"` replace the grid keys with `"mesh_n"`; `"flow": "cells"` takes no
extra keys. Keys belonging to another mode are refused.
For `"engine": "torus"`, add `"features"` (an integer, e.g. 1200) and `"torus_algebra"`
(`"structured"`, or `"features"` as the reference; same density). The `method_selection`
must declare `velocity_warp` (and `torus_features` for the torus engine) in place of
`harmonic_warp`. Preflight with
`python -m bsfm.method_status --recipe RECIPE.json --model velocity [--torus]`.

For large tissues and GPUs, run the feature-space sweep instead. Same recipe with
`"engine": "torus"`, plus `"numerical_backend": {"platform": "gpu"}` (or `"cpu"`), and
`feature_device_backend` added to the declared experimental components:

```bash
python -m bsfm.velocity.feature --root ROOT --out OUT --rule RULE --seed 171 --recipe RECIPE.json
python -m bsfm.method_status --recipe RECIPE.json --model velocity --torus --feature-backend
```

The platform is part of the run identity, so a run resumes on the platform it began on.
Optional keys, as in the harmonic `FeatureRunner`: `joint_eta_tolerance` (1e-10) and
`joint_eta_maximum_iterations` (500).
HPC runs need a frozen spec and explicit authorization, as for every experiment.

## Status for review

**Base.** This branch (`feature/velocity-warp-gpu`) is built on
`experiment/nugget-anchored-full-20261201` and uses that branch's runner hooks
(`prepare_state`, `make_kernel`, `joint_paint`, `make_orbit`, `saved_geometry`) and its
device algebra. An earlier copy built on `main` (`feature/velocity-warp`) is kept, but
it has no feature-space sweep.

**Scalable to 15k cells, untested on a GPU (highest priority).** With
`VelocityFeatureRunner` nothing in the sweep is $n 	imes n$. It has been run only on
CPU, on small synthetic tissues (256 cells). It still needs GPU runs at 15,000 cells:
time per sweep, memory, joint-paint iteration counts, and whether any
`torus_accuracy_alert` appears at the chosen feature count.

**Settled, with evidence:**
- **Velocity warp:** true-energy penalty, isotropic bending prior, grid flow (fold-free,
  accurate to $10^{-8}$ correlation lengths), exact resume. See the sections above.
- **Sampler:**
  - The sandbox recommends 303 transitions; this is not a universal minimum.
    PyMC updates covariance every transition and changes covariance accumulators
    at its expanding-window boundaries.
  - The PC prior on the wind scale.
  - $\rho$ updated inside NUTS plus the centered interweaving step.
- **Speed:**
  - `potri` inverse, 1/30 grid, hand-derived torus gradient, all measured.
  - Per-call overhead is negligible (JAX 0.004 ms, PyMC 0.03 ms per gradient), so a
    fully jitted target would not help.

**Open, with what would decide them:**
- **Trajectory length on real runs.** With good adaptation the sandbox saw 15–63
  leapfrogs. Run `python -m bsfm.velocity.diagnose` on the first GPU runs: a large
  width ratio under the learned metric indicates residual local anisotropy. It
  cannot alone separate unfinished adaptation from geometry that changes with
  position or Gibbs context. A small ratio at one endpoint does not establish
  that the remaining trajectory length is irreducible.
- **Bending fields.** Keep them with a fixed prior (current), add a learned scale
  (Marra and Wood double penalty), or drop them. Decide with a horseshoe comparison.
- **PC prior calibration** on real tissue ($P(\rho < -3) = 1\%$ is a judgment).
- **NUFFT.** Not needed at these sizes: the structured algebra evaluates the
  difference-grid sums exactly. It would pay only for tens of thousands of features.
- **$\rho$ as a Gibbs block** (`RhoFixedView`, `rho_given_u`, tested, not wired): no
  robust gain in the sandbox.

**Tests and environment.** The velocity tests run in about 3 minutes. Basis tests and
runner tests need R with mgcv and are skipped otherwise. In this sandbox, 37 tests
outside the velocity code fail identically on `main` and on this branch, for missing
packages (`h5py`, BlackJAX 1.3).

## Evidence and its limits

- **Numerical checks:**
  - The basis reproduces mgcv's PredictMat to about $10^{-12}$.
  - The bending energy of a fixed function agrees to 5% across designs (mgcv's
    default scaling differs by more than 2×); old scaled bases are refused.
  - The tabulated wind is exact at grid nodes, matches scipy's cubic B-spline
    evaluation, converges like $h^4$, and has continuous first and second derivatives
    across grid lines.
  - Flow VJPs, the Jacobian diagnostic and target gradients match finite differences.
  - Torus values and gradients match dense with the low-rank path active.
  - The interweaving step preserves the prior.
  - Interrupted runs resume bit-identically (grid and mesh flows).
- **Smoke runs** on a 400-cell, four-factor synthetic root generated from harmonic
  warps (`bsfm.harmonic.prepare`, so this is misspecified for the velocity model):
  - Dense: provisional warmup through production, with no folds and no production
    divergences, at about 1 s per transition.
  - Torus (an earlier, warmup-sized index set at reach 5.0): 12 retained draws, reach
    at least 4.3, coverage at least 6.3, mean acceptance 0.87, no divergences.
- **Single-factor research fits (LAML, outside this repository):**
  - Fan: relative Frobenius covariance error 0.096 (stationary fit 0.594).
  - Swell/shrink bubbles: located with the correct sign; amplitude about 0.6 of
    truth, a smoothing bias on a flat likelihood plateau.
  - Null: no spurious warps at $k = 40$ or $80$.
- **Single-factor NUTS on the research fan data, under the earlier priors** (mgcv-scaled
  $\lambda$, bending sd effectively 0.83, triangle mesh; 1,600 cells, one realization,
  pseudo-observations fixed, research inputs outside this repository): repo target,
  PyMC NUTS (depth cap 6), nugget slice and interweaving, started from the affine-only
  fit (RFrob 0.432). The torus engine fell back to dense, because the fan needs more
  features than cells.
  - Recovery: after 150 warmup and 60 retained draws, the posterior-mean covariance
    has RFrob 0.089, against 0.096 at the LAML optimum.
  - Per-draw spread: RFrob median 0.12, almost entirely from the spatial variance
    $v_s$ (correlation 0.93), which one realization pins only loosely.
  - Smoothing: $\log_{10}\lambda$ 5–95% range 3.7–5.7, matching LAML's flat plateau.
  - Sampler health: no production divergences and no invalid states.
  - Cost: every transition hit the depth cap with acceptance 0.98, about 28 s per
    transition on the dense kernel. Efficiency, not correctness, is the open
    problem at this size.
  - Limits: this is one chain, so it says nothing about between-chain mixing.
- **Not established:**
  - Recovery of the full factor model under MCMC.
  - Mixing of $\rho$ and $A$ over long chains.
  - The calibration of the $\rho$ prior on real tissues.
  - Any advantage over the harmonic runner.

## Optional warm-started adaptation

`adaptation_start` is `identity` (the default, including an omitted key) or
`previous`. The latter must also declare `warm_started_adaptation` in the
experimental method selection. It is not a promoted default.

Provisional adaptation is unchanged. At the start of final adaptation, `previous`
initializes PyMC's FullAdapt covariance from that factor's frozen provisional
covariance, and dual averaging from its averaged step size. New covariance
accumulators are centred at the current state with weight 10, matching PyMC's
identity-start weight. Full-metric learning continues. A factor-specific rewarm
uses that factor's current covariance and averaged step size in the same way.
The inherited initialization is checkpointed so reconstruction and mid-adaptation
resume use the same initial covariance metadata. Frozen production and health
rules are unchanged. Existing frozen jobs remain on their pinned source.

`bsfm.velocity.compare_adaptation` makes a recorded new experiment from an
untouched final-adaptation checkpoint. It verifies checkpoint/events and input
hashes, and rejects changes to the statistical model, settling schedule, algebra,
or other transition settings. Both arms receive exactly the same settled state
and RNG states. This is an explicit experimental fork, not a source-drift resume.

The first comparison holds settling fixed. Compare adaptation and production
cost separately, including rewarms, and use full expression-covariance summaries
for ESS per second and per actual NUTS target evaluation. A single matched pair
cannot establish a universally better warmup. Longer settling or extensions must
be separate comparisons. Do not stop tuning merely because leapfrogs plateau;
local Hessian width ratios are also insufficient as a stopping certificate.
