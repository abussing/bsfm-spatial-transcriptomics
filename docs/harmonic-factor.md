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


## Experimental exact loading/paint orbit augmentation

**Status: experimental; sampling benefit unproven.** The correctness gates below
do not establish a performance improvement. See the [status register](METHOD_STATUS.md)
for the unfavorable matched pilot, its limitations and mandatory explicit
selection in future launches. The original alpha/PX refresh is a separate move.


An opt-in `orbit_updates` recipe appends one pass over every factor pair and
one scale draw per factor after all collapsed transitions and their paint
refreshes complete. Other Gibbs kernels, harmonic NUTS, priors, features and
rewarm rules are unchanged. Local/global loading precisions remain explicit.
This requires unrestricted zero-mean Gaussian loading columns and full-rank,
zero-mean Gaussian cell paints; it is not valid as written for constrained
loadings, centered/reduced-rank paints, or integrated local precisions.

Use B=Lambda*alpha and F=eta/alpha. A common pair rotation B'=BR, F'=R.T F
preserves every fitted value and has unit Jacobian. With conditional Gaussian
quadratics its angular log density is a*cos(2t)+b*sin(2t)+constant. Draw twice
the angle from von Mises and choose the independent equiprobable pi branch.
A loading/paint scale b'=exp(s)b, f'=exp(-s)f has orbit density proportional to
exp[-(A*exp(2s)+D*exp(-2s))/2+(m-n)*s]. Here m is the number of free physical
loadings across types and n is the full paint dimension. Thus exp(2s) has
GIG((m-n)/2,A,D). This Jacobian is essential. The existing alpha gauge refresh
leaves B,F unchanged and is distinct. Hyperparameters are fixed inside each
conditional move, but all ordinary updates remain active between sweeps.

`orbits` uses covariance Cholesky solves and the complete cell-type loading
precision. No truth, deterministic density maximization, or acceptance tuning
is involved. Degenerate/nonfinite scale quadratics fail explicitly; the code
does not clamp them or introduce a fallback distribution. Recompute all
factor conditional summaries and clear evaluator caches after the block.
The generative covariance must use the new loadings despite invariant Yhat.

`validate_orbits` checks actual saved-state joint density differences using an
independent Gaussian calculation, numerical normalizer/detailed-balance
identities, von Mises branch moments and GIG moments against scalar quadrature.
`validate_continuation` additionally checks full composite checkpoint/restart,
physical-state import and inherited tuning with independent fresh RNG streams.
These are admission gates, not evidence of better covariance inference.

`continue_run` imports only authenticated internal checkpoints into separate
outputs. Both arms reuse the same parent's complete physical state and frozen
NUTS tuning; fresh seeds distinguish chains/arms. Its manifest binds input and
unchanged scientific-module hashes. Original results are not overwritten.
An explicit sweep milestone permits automatic analysis without consuming the
whole continuation cap. Full checkpoints can be archived every 50 sweeps in
addition to the live checkpoint. Recovery policy is unchanged; epoch resets
remain visible. Continuation output is not certified stationary or merged
with historical output. The control arm does not consume orbit draws.

References for group augmentation and collapsed-update ordering:
Hobert & Marchev (2008), https://arxiv.org/abs/0804.0671 ;
van Dyk & Park (2008), https://www.ma.imperial.ac.uk/~dvandyk/Research/08-jasa-pcg.pdf .
Distribution conventions:
https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.geninvgauss.html ;
https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.vonmises.html .

### Saved-state scale attribution

`bsfm.harmonic.scale_audit` verifies the scorer's covariance object directly,
reconstructs physical B=Lambda*alpha and F=eta/alpha, and separates matrix
scale from shape. It reports per-chain, equal-chain, common-suffix and
leave-one-chain-out covariance means. Direct loading-norm, spatial-fraction
and kernel substitutions and nonnegative component reweighting are explicitly
truth-assisted diagnostics, never fitting steps. Noise is included exactly
once and held fixed during substitutions. Recorded orbit moves can be inverted
for descriptive before/after scale traces; this does not identify a causal
source of NUTS failures. Source manifests bind all saved inputs and analysis.

`bsfm.harmonic.paint_laml` supplies a separate matched paint diagnostic, not a
new Gibbs method. It ports the authenticated dense collapsed LAML objective
and candidate/retry/precision rules onto the same canonical harmonic PDE.
Every input paint gets a fresh affine start and independent LAML smoothing
selection. Physical F is not standardized or centered. Declared known
marginal variance and spatial fraction are shared oracle nuisance controls;
the optimizer receives no generating warp or recovery objective. Recomposition
with saved loadings remains a plug-in diagnostic, not calibrated posterior
inference. Source-objective comparisons validate changes to the nuisance scale.

### Post hoc global-shrinkage comparison

`harmonic.shrinkage_audit` extracts authenticated physical scale quadratics and
prior-ratio weights from saved states. Raw sampler column identities govern
cumulative shrinkage; truth alignment is used only for evaluation. Numerical
post hoc references freeze shapes and never become new full-posterior draws.
The harmonic pilot calls `sample_delta_tau` with its actual defaults: shapes
2.1 then 1.5, unit rates, and fixed sharing 0.2. Do not substitute the separate
3.1 hierarchy or an inferred continuous sharing update when auditing these runs.
A proposed independent global Gamma prior must be calibrated from the actual
saved-run settings before recovery scores are considered.

`scale_reference` integrates local precisions analytically and then evaluates
continuous frozen-orbit scale/global-precision references. Cumulative MGP uses
weighted log-domain forward/backward integration; independent Gamma uses a
one-dimensional log-concave marginal and inverse-Gamma/Gamma mixtures. Expanded
domains and resolution checks are required. Quantile intervals are conditional
factor-scale intervals, never full covariance credible intervals. The workflow
`shrinkage_reference_run` compares the same endpoints, reports raw/aligned
identities, and records prior-only quantiles without tuning against truth.

`paint_energy_audit` evaluates authenticated physical paints under fitted,
intended dense and generating covariances at saved states. It reuses the
loading-based permutation/sign alignment, separates loading-norm restoration
from norm-only direction comparison and endpoint oracle scaling, and reports
quadratic, determinant and residual cross terms. Sorted fitted-eigenbasis
energies describe GP compatibility; they do not establish full-posterior
support or prescribe a correction. Generating diagonal terms and all input
identities belong in the external specification.

`scale_zeta_reference` extends the frozen physical-scale reference to integrate
all spatial fractions under the existing Beta prior. It keeps raw factor order,
loading/paint directions and fitted correlations fixed. Local precisions remain
analytically integrated; cumulative-global dependence uses the same log-domain
forward/backward recursion. Feature SVD supplies nonnegative eigenvalues without
jitter or rank truncation. Integrate in logit zeta with the prior Jacobian and
compute the nugget moment directly, avoiding subtraction near one. The covariance
mean requires E[t*zeta] and E[t*(1-zeta)], not products of marginal means.

The `scale_zeta_run` workflow binds checkpoints and previous reference receipts,
checks the spectral formulas against Cholesky and independent low-dimensional
quadrature, and records expanded-domain/refinement sensitivity for normalization,
means and quantiles. Truth is used only after integration for evaluation. Domain
expansion is numerical evidence, not a new support cutoff or a rigorous whole-tail
bound; the fixed-D scale bound cannot be reused after integrating zeta. These
conditional diagnostics do not establish full-posterior bias or mixing and do
not install a new production transition. Resource limits and numerical grids
belong in the external run specification.

`geometry_controls` decomposes the same frozen-orbit marginal into its
Gaussian amplitude evidence and the incoming loading/global-shrinkage factor.
The latter excludes the selected factor's own emission and includes radial
loading volume. Signed derivatives use a common log-nugget/log-ratio measure,
with conditional global-precision weights at each amplitude. Independent finite
differences and reconstruction of the full normalized marginal are required.
`geometry_control_run` supports explicitly labeled fixed-correlation controls
and one externally specified logit-prior sensitivity, without modifying the
production sampler. Recompute outgoing global messages for every substitution;
retain all other factors when assembling covariance. Normal logit priors need
no second logistic Jacobian. Authenticate archived geometry and feature-versus-
dense differences before interpreting geometry controls. These are conditional
sensitivity analyses, not full-posterior odds, calibration or adopted priors.
Archived spline coefficients are meaningful only with their original numerical
basis. If basis reconstruction fails to reproduce a saved warp, do not silently
use the reconstructed coefficients. A saved vertex warp can still support a
fixed-geometry diagnostic after checking mesh interpolation, exterior boundary,
affine coordinates and saved correlation. Record the replay discrepancy; this
does not validate restarting a sampler from those coefficient coordinates.

### Joint expression likelihood and physical-power profiles

`power_likelihood.JointPowerLikelihood` conditions on loading directions, gene
noise and correlations, and integrates all latent paints jointly. It is a
deterministic diagnostic, not a production transition. For each raw factor let
`B=Lambda*alpha`, `r=||B||` (all types and genes together), `D=B/r`,
`S=r^2*zeta=||Lambda||^2*v_s`, `N=r^2*(1-zeta)=||Lambda||^2*v_n`.
Only these two powers per factor vary; type-specific relative magnitudes remain
in D. Original ordering defines the hierarchy. Truth alignment is only labeling.
The correlation supplied to this routine is exactly the inference correlation;
any original smooth-draw diagonal addition belongs inside R, multiplied by S.

For cell i, A_i is its type's gene-by-factor D, U_i=A_i' D_e^-1 A_i,
b_i=A_i' D_e^-1 y_i and t_i=U_i^-1 b_i. This requires full column rank of each
type's noise-weighted loading matrix; Cholesky fails explicitly otherwise.
In factor-major order, Q=blockdiag_k(S_k R_k+N_k I), V=Q+U^-1, where U is
cell-block diagonal (reordered into factor-major order). Exactly:

  log|C_Y| = log|D_e| + log|U| + log|V|,
  y'C_Y^-1y = y'D_e^-1y - sum_i b_i'U_i^-1b_i + t'V^-1t.

Every off-diagonal U_i[k,l] is retained. A fixed orthogonal eigendecomposition
of each R makes changes in Q diagonal, without removing or clipping any modes.
Analytic derivatives and expected information follow from this reduced system.
Rank/conditioning of information must be reported, never hidden by regularization.
`mixing_audit.MarginalPaints` supplies an independent latent-precision reference.
Observation-space dense checks on explicit subsets, full-dimensional determinant
and observation-solve checks, and finite differences test the new implementation.
No sum of single-factor conditional likelihoods equals this marginal target.

#### Induced prior with paints integrated out

Fix sphere directions D_k and geometry/noise/sharing; integrate F, the auxiliary
alpha, all local phi and global delta precisions. B=rD has Lebesgue polar volume
r^(m-1)dr dOmega_D, m=C*G. In rho=log r it contributes r^m d rho. The physical
prior B_gk|phi,tau is Gaussian H/(phi_gk*tau_k), H=(1-sharing)I+sharing*11'.
The original Lambda prior includes alpha^m and the Jacobian Lambda=B/alpha
cancels it. Eta=alpha F cancels the Gaussian paint scale determinant. Therefore
the independent proper expansion-scale prior integrates to one; no log-alpha
penalty remains on these physical coordinates. F's normalized Gaussian density
is integrated into the data likelihood, leaving no frozen-paint energy or r^-n
volume factor.

Let q_gk=D_gk' H^-1 D_gk, phi~Gamma(a_phi,b_phi), tau_k=prod_{j<=k}delta_j.
After analytic phi integration, the B density at rD, up to constants, is

  product_k tau_k^(m/2) product_g
       [b_phi + .5*tau_k*r_k^2*q_gk]^[-(a_phi+C/2)].

For x=log S,y=log N: r^2=S+N, zeta=S/(S+N), and
|d(rho,zeta)/d(x,y)|=.5*zeta*(1-zeta). Thus the induced density with respect
to product_k dlog S_k dlog N_k, conditional on directions, is proportional to

  integral p(delta) product_k {
    (S_k+N_k)^(m/2) * .5*zeta_k^a_zeta*(1-zeta_k)^b_zeta
    * tau_k^(m/2) * product_g
      [b_phi+.5*tau_k*(S_k+N_k)*q_gk]^[-(a_phi+C/2)] } ddelta.

The direction-normalization constant is independent of powers within an endpoint.
It cannot be dropped when comparing direction sets as posterior evidence.
`induced_log_prior` uses the already verified cumulative-precision message
quadrature in T=log tau, including the Gamma log-coordinate Jacobians. All
powers are fixed for this integration. Old frozen-orbit incoming messages W
cannot be reused: they included other fixed expression products and paint laws.
The Gaussian/phi algebra, radial-volume exponent and the MGP message engine
transfer; the old emissions and incoming functions do not.

Evaluation of this density along likelihood-profile nuisance solutions is not
a profile of likelihood plus prior, a marginal posterior or a probability mass.
Numerical domain expansion and refinement are required before interpreting it.
Full refits or a new posterior-integration campaign are outside this diagnostic.


### Normalized eight-power conditional comparison

`power_posterior` and `power_posterior_run` provide a separate diagnostic
integration, using the unchanged all-paint expression likelihood above. No
production prior or transition calls these modules. They integrate every log S
and log N, rather than substituting nuisance optima. Inputs fix directions,
between-type relative loadings, correlations, gene noise and sharing.

The one allowed alternative for a selected factor is a hierarchy on
A=B*sqrt((1-zeta)/c), with c=.5 and unchanged independent Beta(2,2) zeta. Thus
||A||^2=N/c. The transformed loading Lebesgue Jacobian is
((1-zeta)/c)^(m/2). Combining it with B's radial volume changes
(S+N)^(m/2) to (N/c)^(m/2). In the phi-integrated quadratic, replace S+N by
N/c for that factor as well. The coordinate Jacobian remains
.5*zeta*(1-zeta) in product dlog S dlog N; zeta remains S/(S+N).
All other factors retain their original physical loading hierarchy. The
complete joint MGP integral must be recomputed with the changed emission;
no original incoming messages are reused. Original raw ordering defines it.

This gives exactly the specified alternative emission

 (N/c)^(m/2) * .5*zeta^2*(1-zeta)^2 * tau^(m/2)
 * product_g [1.5 + .5*tau*(N/c)*q_g]^(-2.5).

At S=N, N/c=S+N and both complete induced priors agree. At fixed N and every
other power, the entire loading/MGP integral is independent of this factor's S.
The remaining log-prior derivative with respect to log S is exactly 2-4*zeta.
This is a changed statistical prior, not an equivalent coordinate system.
The Gaussian alpha expansion prior still integrates to one. No fixed-paint
energy or inverse radial paint-volume factor is reintroduced.

Calibration c=.5 is fixed by the unchanged Beta prior, not by recovery.
If h=E||B||^2 under the original loading hierarchy, original prior means for
S and N are each h/2. The alternative has E N=c*h=h/2, but
E S=c*h*E[zeta/(1-zeta)]=(.5)*h*2=h. Its prior mean spatial power is TWICE
the original, where moments exist. This is not a globally matched power prior.

The prior quadrature uses the verified nonperiodic MGP message calculation in
a positive, rescaled forward/backward implementation. Its Gamma transition
kernels are never row-normalized. The joint loading-precision integration is
checked against the independent log-domain implementation, finer grids and
expanded domains; numerical domains expand if boundary posterior mass matters.
Gradients integrate each emission's score against its precision marginal.

The eight-log-power integral uses full-support multivariate Student-t mixtures.
Initial numerical modes/Hessians construct proposals only. A pilot adapts
proposal moments; it does not change c or any target. Independent scrambled
Sobol batches use separate scrambles for each equally weighted component.
The correct complete mixture density is in EVERY importance weight. Independent
broadened-proposal batches assess sensitivity. Pilot points are excluded from
the final normalized posterior estimates. Replicate numerical standard errors,
nested effort comparisons, broadening, means, quantiles, tail probabilities,
covariance scores and weight concentration all enter declared accuracy checks.
The evaluation ceiling includes mode, Hessian, pilot and final work. It must
not be exceeded to force a resolved result. Unresolved cases remain labeled.

The posterior-mean covariance is assembled from E[S_k] and E[N_k] directly,
with noise once. RFrob of that matrix is not posterior mean RFrob. All inference
is conditional on the fixed learned directions/geometry/noise and concerns one
dataset. Weighted quadrature nodes are not MCMC draws or independent posterior
samples. A favorable counterfactual does not authorize production adoption.


### Saved-state native geometry diagnostics

`harmonic.native_auth` reconstructs saved states through the unchanged forward
evaluator and records kernel, cell-warp and mesh-determinant errors. Numerical
TPS eigenspaces can change orientation across BLAS implementations/CPU kernels.
The basis must therefore be authenticated against the saved geometry, not merely
rebuilt with the same source. The diagnostic freezes the authenticated basis
arrays; it does not fit an inverse warp or change production code.

`harmonic.native_audit` compares factorwise-collapsed and all-paint-marginal
Gaussian evidence with raw loadings, gene noise, other paints and shrinkage
precisions fixed. Its all-paint reduction first projects gene observations into
the full-rank loading sufficient statistic, then takes an exact Schur complement
over the other fields. The resulting factor observation has a dense noise
covariance. Independent latent-precision likelihoods and posterior moments check
this reduction. End-of-sweep states define valid constructed conditionals, not
replays of unrecorded intermediate transitions.

The original harmonic target uses fixed spline coefficients beta, log smoothing
rho, three unconstrained bounded affine coordinates, and log spatial variance;
log nugget variance is updated separately. Smoothing changes the coefficient
prior, not the forward warp map. There is no rho-dependent rewhitening here.
Prior terms come directly from `FactorTarget.prior`; the integrated eight-power
prior from the separate diagnostic is not a substitute for this conditional.

The normalized fixed-basis coefficient density integrates the original hierarchy
beta | rho ~ N(0, exp(-rho) I), rho ~ N(0,4), with respect to d rho and reports a
density with respect to d beta. The 20-dimensional normalization is retained.
The bounded coefficient and conductivity transformations remain inside the
forward map; beta is the parameter carrying the original Gaussian prior, so no
extra transformation Jacobian is inserted. Affine tanh Jacobians are separate.

Finite native paths and scalar spatial-power profiles are diagnostics, not
geometry optimizations. Candidate/direction selection must not use recovery
truth. Gaussian score variability uses exact moments under the joint latent
posterior, not additional simulation. Score SD units are descriptive. A useful
point, an uphill derivative or a barrier on one path is not a posterior-mass or
global-mixing result. Fold counts are reported explicitly: the current cap-2
production evaluator logs folds but does not impose a determinant rejection.
The diagnostic must not silently add a new support restriction or promote a
folded path to a nonfolding example.


### Frozen conditional exploration across starts and tuning policies

`harmonic.frozen_geometry` uses the unchanged `FactorTarget` and `backend.Kernel`
for a bounded start-by-tuning experiment. The external manifest fixes the
recipient, complete native initial vectors, expected audited target values,
authenticated saved spline basis, independent seeds, transition count and wall
budget. It restores the basis arrays without running its eigenspace constructor.
The released coordinates are log spatial variance, log smoothing precision,
three unconstrained affine coordinates and 20 fixed-basis coefficients. All
conditioning variables and the separate nugget variance remain fixed. This is
not a full Gibbs run or a replacement prior.

The inherited arm restores the actual checkpoint's PyMC sampling state and
reseeds both trajectory and momentum generators, checking that the full metric
and frozen step remain unchanged. Production uses `QuadPotentialFullAdapt`;
its `_cov` is inverse mass (velocity is `_cov @ momentum`). The fresh arm uses
the original adapt_full lifecycle, independently per chain, and freezes before
retention. Both use the existing integrator, target acceptance and depth cap.
The zero-transition gate authenticates targets, gradients, starts and settings.
All initial transitions, energy telemetry and native draws are preserved.
Failures preserve partial evidence and do not trigger replacements or retuning.

`harmonic.frozen_geometry_score` compares the four chains within each tuning
arm with rank Rhat, bulk/tail ESS and MCSE; arms are never pooled. It distinguishes
native-coordinate mixing from covariance-relevant mixing and shows trajectories
from iteration zero. A fixed correlation projection is unbounded and is not a
probability. Scientific recovery is evaluation only and is not a stopping rule.
Covariance means use the joint draw average of spatial variance times R, then
add the unchanged nugget, other factor contributions and observation noise.
RFrob of the mean and mean RFrob are separate. Entry and delta-method MCSE
describe finite Monte Carlo uncertainty conditional on attained exploration;
they do not cover missing modes or statistical bias. A same-algorithm finite
comparison is not an independently certified posterior reference.


### Saved-geometry loading-prior sensitivity

`harmonic.geometry_reweight` integrates log spatial variance at every saved
geometry before importance reweighting. It uses the exact factorwise-collapsed
conditional with raw loadings, local/global shrinkage and nugget variance fixed.
The only comparison is the externally authorized nugget-anchored hierarchy
A = B sqrt((1-zeta)/c0). Its normalized Gaussian density and the transformation
Jacobian give m/2 log(a) - (a-1)(vs+vn) Q/2. The auxiliary log-alpha prior,
Beta prior and native scale transformation remain in both scalar integrands.
This is not the separate eight-power prior with integrated shrinkage.

An SVD of D^-1/2 Phi retains every mode and reduces the production likelihood
to inexpensive scalar evaluations. Independent production-Cholesky targets,
normalized loading densities and quadrature refinements validate the reduction.
The shared fixed-basis coefficient/smoothing and affine priors cancel from the
conditional normalizer ratio only; they remain in the original saved geometry
measure. Expanding quadrature windows and explicit infinite-tail checks must
pass for every reported moment. Failure preserves evidence and stops processing;
there is no support truncation, MCMC, geometry optimization or prior adaptation.

`harmonic.geometry_reweight_score` keeps tuning arms separate and estimates
E_alt[vs R] by weighting the conditional mean variance times each saved R.
It reports geometry-weight concentration separately from Monte Carlo accuracy.
Ratio and paired-effect uncertainty use ordered chain influence functions,
ArviZ mean MCSE and nonoverlapping batch means at fixed lengths 25/50/100.
Original-target reconstruction is checked against direct draws with paired
uncertainty. Chain, start-family, temporal-window and fixed smoothing-band
summaries expose disagreement that weight concentration alone cannot detect.
These calculations cannot repair missing geometry or smoothing exploration.
Nugget power is exactly fixed; no conclusion about full-Gibbs behavior follows.


### Direct alternative frozen-conditional sampling

`harmonic.alternative_geometry` is an explicitly authorized diagnostic, not an
installed production prior. It replaces only the loading contribution by
m/2 (log(vn)-log(c0)) - vn Q/(2 c0), with c0=1/2. This is algebraically the
audited original-plus-density-ratio target, without cancellation at large vs.
All auxiliary-alpha, Beta, geometry, smoothing and native transformation terms
remain. Smoothing stays free in the authenticated fixed basis. No scalar
integration window becomes a sampling bound. The gradient correction is
zeta ((vs+vn)Q-m)/2 in log vs and zero in the other native coordinates.
Focused density, finite-difference and high-precision cancellation checks precede
sampling. The production target, harmonic solver and NUTS kernel are unchanged.

The original frozen-chain lifecycle accepts explicit diagnostic target and
logging callbacks; its default behavior is unchanged. External recipes pin
contexts, starts, new independent seeds and finite budgets. Fresh adaptation
matches the original policy and freezes before retention; partial runs remain
partial, without automatic extension or replacement.

`harmonic.alternative_geometry_score` compares direct retained draws against
authenticated original chains without pooling targets or using importance
weights. It averages each draw's variance times correlation before assembling
factor and expression covariance. Full-cell correlation and the fixed expression
bank have separately labeled mean-matrix and mean-draw recovery. Ordered-chain
rank diagnostics and MCSE, independent-arm differences, start/window comparisons,
visited smoothing bands, energy and complete tuning records accompany the
scientific summaries. A narrower covariance agreement must not be described as
convergence of the entire conditional. Privileged starts are disclosed; truth
is accessed only by post-processing and does not determine sampling decisions.


### Experimental model-wide nugget-anchored loading hierarchy

`harmonic.full_prior` compares explicit original (O) and alternative (A) arms.
It is experimental and does not change the production default. The alternative
puts the existing normalized Gaussian/MGP hierarchy on B sqrt((1-zeta)/c0),
c0=1/2, for every factor. The native Gaussian loading precision and local/global
Gamma rates use vn/c0; the collapsed spatial/nugget target includes its Gaussian
normalizer. Physical orbit quadratics use tau*(1-zeta)/c0. PX preserves B,F,zeta,
so the exact auxiliary prior draw is unchanged. The existing sharing correlation
is fixed, not updated; no integrated MGP message exists in this harmonic runner.
Smoothing, harmonic geometry, factor nugget and observation noise remain free.

The generic runner exposes explicit basis/target/prior-precision hooks whose
defaults reproduce the original implementation. An external spec pins data-only
starts, the numerical basis, independent seeds and identical finite budgets.
Rewarming resets retained epochs under the same existing health policy in both
arms; every earlier draw is preserved but not mixed into the final epoch.
No recovery-dependent extension or restart is authorized by this workflow.

`full_prior_validate` checks independent normalized loading density ratios,
all-factor collapsed targets and gradients including nugget, native Gaussian
draws, sequential local/global Gamma conditionals, physical orbit identities,
PX invariants and exact split-versus-uninterrupted continuation. Truth is absent
from these checks. `full_prior_score` evaluates joint-draw covariance, loading
and paint recovery only afterward. Posterior-mean covariance RFrob is primary;
draw-wise error, mixing/MCSE, powers, nuisance compensation and cost are separate.
Shared data and paired initial states do not imply correlated random streams.


### Saved-draw covariance stability and component-span review

`bsfm.harmonic.full_prior_review` reads completed paired-prior runs without
changing their model or retention policy. It verifies the saved scoring bank,
reconstructs joint-draw components, and compares every chain across all draws,
first/second halves and final quarters. Chain-mean Frobenius distances measure
matrix disagreement independently of scalar recovery scores. The original
1,024 covariance-entry probes plus trace and matrix norm retain their exact
definitions; worst probes are linked to aligned physical powers, geometry,
shrinkage and noise. Transition event sweep counters precede the completed
draw counter by one; divergence-associated retained draws are never filtered.

Four-factor and eight spatial/nugget NNLS reweightings hold observation noise
fixed and are explicitly retrospective truth-based diagnostics. A separate
whole-matrix scale reference includes noise. Error inner-product matrices
expose reinforcement and cancellation and sum to squared total RFrob. These
calculations do not establish convergence or identify causal Gibbs updates.
External manifests pin the analysis source, inputs, output directory and budget;
all tables, windows, plots and retained-state provenance remain outside Git.


### Fixed-smoothing diagnostic

The experimental `fixed_smoothing` runner restricts the existing original or
nugget-anchored full-model conditional to externally declared, per-factor log
spline precisions. The saved native state retains coordinate `q[1]`, but the
NUTS position, gradient and mass matrix omit it (24 rather than 25 dimensions
for the 20-coefficient harmonic construction). The Gaussian coefficient penalty
remains at the fixed precision; its normalizing term and hyperprior become
constants. No geometry, loading, shrinkage, noise, PX, orbit, nugget-slice or
health-policy change accompanies this restriction. Checkpoint and draw writes
assert that the precision has stayed exactly fixed. Resume identity includes
the precision, its provenance hash and the fixed initial factor assignment.

Generating precisions may be supplied for a privileged simulation diagnostic.
Record how the generating coefficient variance and numerical basis establish
those precisions, and freeze any truth-assisted initial factor matching before
adaptation. The runner never reads truth and never realigns precisions during
sampling. This diagnostic changes the posterior, so improvement is not proof
that the NUTS smoothing update itself was defective, nor evidence that real-data
smoothing can be known. A generating precision is not necessarily the best
finite-sample regularizer for a particular realized warp.

`fixed_smoothing_validate` checks the projected full target and derivatives,
unchanged initial non-smoothing coordinates and covariance, exact warmup and
production restart, and fixed-coordinate enforcement on the rewarm path for
both priors. `fixed_smoothing_score` retains the existing covariance/coverage/
mixing and telemetry calculations, adds matched temporal-window and matrix
comparisons against authenticated historical controls, and reports retrospective
component-reallocation oracles separately. No recovery-based extension is made.


### Read-only all-factor power diagnosis

`harmonic.saved_power_diagnosis` reuses the authenticated all-paint expression
likelihood and positive MGP integration for saved full-model states. An external
manifest freezes endpoint selection, truth-assisted correlation/direction
substitutions, raw factor alignment, resource bounds and numerical accuracy
checks. Cumulative shrinkage stays in raw factor order. The alternative prior
applies to every factor; both prior targets integrate all spatial/nugget powers.
No chain, model, sampler update, or production default is changed.

Likelihood profiles let the other powers respond. Their signed loading/shrinkage
and zeta density terms include the declared radial/coordinate Jacobians; these
profiles are not integrated posterior mass. Full-support scrambled importance
integration supplies normalized conditional summaries with independent batch,
half-effort, broadened-proposal, concentration and prior-grid checks. Fixed
budgets may leave particular quantities unresolved; the report identifies them.
Generating substitutions are retrospective controls, not posterior estimates.
The conditional fixes directions, correlations and noise while marginalizing
paints and shrinkage. Comparing it with a changing-conditional chain is not a
valid test of that chain's mixing. An independent sampler comparison would have
to use this exact same conditional and is not part of this analysis.

## Opt-in harmonic GPU numerical backend

`bsfm.harmonic.feature_run` retains the harmonic full-prior model and PyMC
NUTS lifecycle, one conjugate cycle, the nugget slice, MGP/PX, orbit moves,
warmup/rewarm policy, and retained-output schema. Specify the original O or
alternative A prior explicitly. This does not promote either experimental
prior or make a claim about covariance recovery or mixing.

The sparse harmonic FEM forward and adjoint remain on the CPU, on the same
authenticated mesh/basis. TQFF construction, Gaussian factorizations and
likelihood derivatives run in float64 on an explicitly selected JAX device.
GPU requests fail if no GPU is available. With `representation=auto`, the
likelihood factors the smaller of the cell and feature matrices; explicit
`dense` and `feature` modes support crossover benchmarks. The dense reference
is the same finite-feature covariance, not a change to an exact SE kernel.

The joint paint update uses the canonical feature-PCG precision operator and
block preconditioner, with cell-type Gaussian operations batched on device.
It never constructs an nK-by-nK matrix. The distribution is unchanged under
the finite-feature model, up to the declared linear-solve tolerance. The
actual residual is recomputed after the solve and must satisfy the existing
posterior-Mahalanobis RMS error bound (default 1e-10); failure raises an error.
No residual failure is converted to a draw, jitter, or a model alteration.
Gaussian random variates still come from the checkpointed NumPy generator.
The factorization change alters random-number consumption, so CPU and GPU
chains are not expected to be bitwise equal. Restart within a backend is tested.

Orbit paint quadratics use Woodbury feature solves. Routine draw saves form
only the declared scoring covariance submatrix, not a full cell covariance.
Loading/noise/shrinkage/PX draws and NUTS tree building remain unchanged on
the host. No n-by-m feature matrix is returned to the host each leapfrog;
the bridge transfers cell coordinates and their gradients (n-by-2).

Admission workflow: freeze source, inputs and numerical_backend in the
external run-spec; run `feature_validate` against the dense reference. It
checks both priors and changed Gibbs contexts, analytic gradients and finite
differences, independent joint/single Gaussian conditional moments, orbit
quadratics, full-sweep retention and process restart. Then benchmark 400,
1,600, 3,200 and 10,000 cells with the same mesh and L14 rule, reporting initial
compilation separately from synchronized repeated timing, PCG residuals and
device memory. These are numerical/performance gates, not scientific mixing
or real-data validation. Keep the external receipt with the tested environment.
The float64 V100 numerical and restart gates passed for source `416a19e`:
both prior targets and orbit distributions agree with the dense reference,
independent Gaussian conditional moments agree, and interrupted/resumed runs
reproduce the tested arrays exactly. Fixed-mesh L14 benchmarks and a bounded
full-workflow memory check reached 10,000 cells, four factors and 40 genes on
a 16 GB V100. This is numerical/resource validation, not validation of mixing
or recovery. A deliberately under-warmed resource test had divergences;
normal-schedule sampler health must be assessed separately. The automatic
dimension crossover is a heuristic; compare explicit modes for a new workload.

The tested GPU package family is JAX/jaxlib/CUDA12 plugin 0.7.0 with float64
enabled. Keep environment additions isolated and retain their package hashes,
CUDA/cuDNN runtime paths, synchronized timings and allocation measurements in
the external receipt. Account for compilation and distinguish JAX allocation
statistics from total process/device memory. Keep the original CPU backend
available as the finite-feature numerical reference.

Device/timing references:
https://docs.jax.dev/en/latest/async_dispatch.html
https://docs.jax.dev/en/latest/_autosummary/jax.default_device.html


### Canonical reuse and the harmonic interfaces

The harmonic runner is not a replacement implementation of all Gibbs blocks.
The following boundaries identify what is inherited and what needs its own
validation. The original SPDE sampler remains available and unchanged in behavior.

| Calculation | Reused implementation | Harmonic/device boundary and evidence |
| --- | --- | --- |
| Loading and gene-noise draws | `sampler.conjugate` | Same functions; alternative-prior precision is supplied explicitly. Layer 1 tests cover conditional arithmetic, RNG and PX contracts. |
| Local/global shrinkage | `sampler.shrinkage` | Same functions; O and A use their declared loading-prior scale. Full-prior validation checks both models. |
| PX refresh | `sampler.px` | Direct call; physical covariance and signal invariants retained. |
| Factor sufficient statistics | `sampler.factor_statistics.sufficient_statistics` | Direct call on the current residual, loadings and noise. No saved conditional is substituted. |
| Fourier construction and collapsed likelihood | `sampler.finite_features.make_feature_kernel` | `sampler.canonical_fourier` fixes the reference range because harmonic coordinates already contain the affine/range transformation, and restores the conditional-constant density term used by the dense reference. |
| Single paint conditional | `sampler.factor_statistics.sample_single_eta` | Its NumPy arithmetic is translated to JAX in `sampler.gaussian_device.single_paint`; matched-innovation and independent moment tests are required. |
| Joint paint precision, preconditioner and PCG | `sampler.joint_eta_kernels` | Original functions are imported directly. The new device wrapper batches cell-type statistics and K-by-K nugget solves, and verifies the actual final residual. Tests compare its Gaussian law with both the canonical draw and an independent dense conditional. |
| Nugget slice | `sampler.flat_method_audit.slice_one` | Direct call, with harmonic priors supplied by the current target. |
| Harmonic geometry, smoothing and orbit moves | `harmonic.geometry`, target/prior and orbit modules | Retained harmonic-study implementation; these are not inherited SPDE tests. Dense target, adjoint, prior, orbit and full-sweep restart checks remain necessary. |
| NUTS and adaptation | `harmonic.backend` | Retained PyMC NUTS with a dense adapted mass matrix from the harmonic study, not the SPDE runner's BlackJAX backend. Context cache is cleared each transition; sampling state and RNG are checkpointed. No new integrator is implemented. |

The Fourier factory now accepts an opt-in `parameterization="log_variances"`.
The existing default branch retains its original log-alpha/logit-zeta arithmetic.
The new branch supplies the two positive variances directly to the same
likelihood algebra, avoiding loss of a tiny nugget in `1 - sigmoid(logit_zeta)`.
The port provenance table records this extension; historical source identities
and regression fixtures remain unchanged. There is no covariance, prior or
coordinate change in the harmonic model. Both value and analytic-gradient paths
use the same explicit variances. Tests include a log nugget variance of -45.

For small N, the optional dense Gaussian calculation is the same TQFF kernel
and is independently checked against the feature calculation. It is not a
dense nK joint factor draw. `harmonic.feature_backend` is a compatibility import
module; the reusable Gaussian device calculations live in `sampler`.

The stage controller also remains the harmonic runner's controller. It is not
certified merely by the older BlackJAX controller tests. The recipe explicitly
sets provisional adaptation, full-Gibbs settling, final adaptation, window sizes,
cooldown, and resource limits. Rewarming requires consecutive bad windows for
the same factor, retunes that factor, starts a new retention epoch and preserves
the earlier files. A short pilot that ends before two health windows cannot
establish successful recovery from later deterioration. Numerical agreement,
restart, full-Gibbs health, and scientific recovery are separate evidence.

### Matched Fourier-budget experiments

The harmonic rule adapter now delegates registry validation to
`sampler.registry_rule.load_registry_rule`; order is explicit and no longer
hard-coded to L14. The existing L14 arrays and unit-SE convention are unchanged.
`feature_run` accepts per-task model, rule and input directory while preserving
its checkpoint identity and complete-source/input authentication. The anchored
loading prior also has an explicit stationary-flat branch: its range prior is
exactly the original flat prior, and its loading normalization, penalty and
nugget derivative use the same declared anchored hierarchy as harmonic.

`budget_prepare` consumes an external simulation recipe and the authenticated
harmonic basis. It generates ordinary exact-SE paints, separates a fixed
coordinate-selected prediction set, runs canonical data-only GPINIT once per
dataset, and seals hashes before fitting. Generating coefficients and responses
are never selected for favorable recovery. Truth and held-out responses are
excluded from the fitting manifest. Data, start seed, priors and adaptation
schedule are shared across quadrature budgets; each chain adapts independently.

`budget_predict` uses saved joint states and finite-feature Gaussian conditioning
to average held-out smooth-expression conditional means. These are predictions,
not draws of full predictive uncertainty. `budget_score` retains the existing
joint-draw covariance scoring, adds all covariance-probe Rhat/ESS/MCSE, physical
powers, local range-normalized distance and pullback-metric errors, matrix
window comparisons and complete divergence/rewarm locations. Only the declared
latest retention epoch is pooled; divergence-associated states are not filtered.
The scoring bank and finite diagnostic budget must be explicit. Coverage over
correlated entries of one dataset is not repeated-data calibration. Factor
alignment is evaluation only, and covariance remains the primary estimand.
Flat retains its stationary range prior; harmonic retains affine and smoothing
priors. Comparisons concern these declared models, not a pure warp-only ablation.

Feature approximation error is reported, not used as an automatic scientific
stopping gate. Numerical implementation correctness remains required. Agreement
between feature budgets is useful only alongside truth-based recovery and
sampling diagnostics. The numerical budget interface, both prior branches and
held-out conditioning have independent dense-reference tests. GPU restart and
resource tests are required before a new external panel is admitted.
