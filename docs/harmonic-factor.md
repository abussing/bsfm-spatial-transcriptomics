# Experimental harmonic factor sampler

This opt-in extension replaces the SPDE Gaussian warp with the authenticated
harmonic conductivity construction. It does not change the existing production
driver. It is a new model experiment, not a claim of reliable general recovery.

The mathematical source is the supplied `harmonic_collapsed_laml_recovery` /
`collapsed_laml_study/reference` implementation. Geometry is ported directly:
equilateral triangles on radius-1.5 hexagon; identity only on the external
boundary; generic padded TPS basis with proper penalty; two bounded Gaussian
conductivity fields; cap 2 and coefficient cap 12; harmonic FEM and its adjoint.
The effective range/affine map remains `13 W A^T`, with lower triangular A and
the original bounded affine coordinates. There is no extra GP-warp range or
redundant outer-range parameter. Bayesian log precision has N(0,2^2) prior,
matching the A-only joint posterior experiments; this is MCMC, not LAML.

Unchanged factor components are imported from the canonical sampler: type-specific
loadings, gene noise, sharing .2, MGP on alpha*Lambda, exact PX, sufficient
statistics, and the stepped-out nugget slice. The registered L14 rule is retained.
The small-N pilot uses the algebraically equivalent cell-space Cholesky for the
finite-feature likelihood and joint eta draw. Numerical admission checks compare
it to the feature-space likelihood and an independent Gaussian conditional.
The registered nominal ell=.14 rule has spectral variance 4/.14^2, hence SE
length .07. Its frequencies are multiplied by .07 when evaluating the harmonic
reference's unit-SE coordinates z. The flat control retains its legacy nominal
range convention (z=2*s/ell) and its existing range prior. This explicit unit
conversion changes neither the registered quadrature nor the canonical flat kernel.

Order is one Lambda / joint eta / sigma cycle, then MGP, exact PX, random factor
order, collapsed slice/NUTS and eta refresh. No eta draw occurs between slice and
NUTS. Slice updates log nugget variance at fixed spatial variance. The full original
alpha/zeta priors and constant transformation Jacobian are retained. Harmonic NUTS
moves log spatial variance, log precision, bounded affine coordinates, and spline
coefficients jointly. Its low-dimensional full metric uses the installed PyMC
backend already used by the harmonic study, not the old high-dimensional BlackJAX
SPDE kernel. A fixed evaluator cache is invalidated on EVERY changing conditional.

The recipe declares provisional adaptation, Gibbs settling, fresh final adaptation,
then frozen sampling. Same-factor two-window failures trigger per-factor rewarming;
there is no three-rewarms-across-all-factors cancellation. A rewarm starts a new
global retention epoch and a settling interval; earlier epochs remain recorded.
Resource and sweep budgets bound failures. A clean numerical trajectory is not a
convergence certificate. Covariance R-hat, ESS, MCSE, recovery, coverage, folds,
integration work, rewarm time and actual versus exact-plugin covariance are saved.

The fitter only reads observed data, the canonical GPINIT output, indices and the
registered Fourier rule. Truth is in a separate evaluator-only file. A simulation
may be deliberately informative (marker-rich loadings, distinct kernels) without
making those marker assignments or generating warps available to the fitter.
Ordinary paints are used without selecting for favorable fitted recovery.

Entrypoints: `bsfm.harmonic.prepare`, `validate`, `run`, and `score`.
Individual run specifications, source hashes, job IDs and outcomes belong in the
external analysis directory. Source and frozen inputs must match on restart.

Scoring passes an explicitly dimensioned xarray Dataset (chain, draw, probe)
to ArviZ diagnostics, avoiding version-dependent from_dict group conventions.
Multi-chain validation must exercise R-hat, bulk/tail ESS and MCSE; a two-draw
rendering check cannot validate that branch. A reporting-only repair does not
require regenerating the preserved sampler draws.

The read-only profile_target entrypoint times conductivity, FEM forward/adjoint,
Fourier features and dense Gaussian operations at trusted saved states, with
geometry caches invalidated. These CPU timings identify acceleration candidates;
they do not establish a GPU speedup. It never advances or overwrites a chain.

## Optional flat-state initialization

`bsfm.harmonic.initialize` imports a predetermined completed flat checkpoint,
with exact observation, GPINIT, scoring-index and Fourier-rule hashes. It keeps
the joint loading/eta/noise/shrinkage/PX state intact and discards NUTS tuning.
At identity conductivity it first matches the actual flat kernel exactly:
flat `z=2*s/ell` corresponds to harmonic `A=2/(13*ell) I`. An endpoint outside
the bounded affine support fails explicitly rather than being silently clipped.

It then optimizes the affine map and conductivity coefficients against each
factor's existing collapsed conditional. It does not treat estimated eta or a
flat posterior-mean surface as a noise-free observed paint. Spatial/nugget
variances stay fixed at the flat endpoint and rho=0 supplies the same proper
lambda=1 starting penalty used in the earlier single-paint reference fits.
This is conditional starting-value optimization, not LAML smoothing selection.
All deep parameters, including rho and both variances, are free again during
fresh adaptation and Gibbs sampling. Only the start changes; the posterior
target and transition kernels do not. Optimization is bounded by the recipe,
with objective gains, residual gradients, exit status and folded triangles
recorded. Truth is never read to choose an endpoint or an optimized candidate.

`run --initial-state ...` authenticates this NPZ and its sidecar manifest.
Optional `audit_stages` saves coherent states before/after initialization and
adaptation and every ten Gibbs sweeps without consuming random numbers.
`validate_initial` checks exact import, independent restart and input binding.
`initialization_audit` is a separate truth-only evaluator: it tracks covariance
recovery, loading patterns and magnitudes, paints, and normalized factor kernels.
Its truth-replacement counterfactuals use expanded loadings alpha*Lambda to
avoid PX gauge artifacts. They are not an additive or causal error decomposition.
The ordinary multi-chain scorer remains responsible for posterior-mean recovery,
intervals, R-hat, ESS and MCSE. Individual-state audits cannot replace it.

## Read-only factor-basis diagnosis

`bsfm.harmonic.mixing_audit` examines predetermined saved states without changing
any sampler. In expanded coordinates B=alpha*Lambda and f=eta/alpha, a common
orthogonal rotation B -> B R, f -> R^T f preserves every fitted value and has
unit Jacobian. The independent factor GP priors and shrinkage prior generally
change. Pairwise rotation profiles separate their contributions, compare moving
only one block, and optionally integrate the local loading precisions exactly.
A separate precision-system calculation integrates ALL factor paints to evaluate
the observed-data likelihood at fixed kernels and noise. This is a diagnostic,
not a replacement for the existing factor-wise collapsed transition.

A tiny independent dense-Gaussian calculation validates the marginal likelihood;
other gates verify expression invariance, the loading quadratic, reconstruction
of saved feature covariances, and zero change at the identity. Prespecified
states, input hashes, source identity, angles and resources live in an external
run specification. Truth is used only for recovery, label alignment and a
clearly labeled known-kernel control. Density profiles are conditional on the
remaining parameters; they do not measure posterior mass or certify a new MCMC
move. A better truth match alone is never evidence that the sampler should move.

The complementary `basis_profile` evaluator performs bounded optimization of a
shared loading transformation after integrating all paints. It compares fixed
versus integrated local shrinkage, optional spatial-fraction adjustment, and an
explicit known-kernel control. This diagnoses which conditional restrictions
prevent covariance recovery; it does not create posterior samples or replace
the fitter. Kernels, noise, and global shrinkage are held at the saved state.
The objective uses expanded loadings and the existing Beta prior in logit-zeta
coordinates. Analytic gradients are checked by central differences before use.
A crossed oracle diagnostic can replace kernel shape and spatial fraction
separately. These controls distinguish the two contributions to normalized
factor covariance; they cannot be used as fitting starts. Record the observed
Gaussian likelihood separately from loading and spatial-fraction priors.
An explicitly labeled likelihood-only profile can diagnose conditional prior
influence. It drops loading and zeta priors only in that evaluator objective;
it is not a modified sampler, posterior sample, or recommended statistical
model. Compare its likelihood gain and prior penalties to the posterior-density
profile; conditional optimization does not establish full posterior bias.
