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
