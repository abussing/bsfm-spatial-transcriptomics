# Conditional covariance scoring

`bsfm.sampler.covariance_scoring` evaluates the fitted gene covariance conditional
on a draw's warp, loadings and scalar parameters. Truth is evaluated conditional
on its supplied warp. The warp-generating prior need not match the fitted prior.
No warp-alignment, factor-label alignment or truth-generated initialization is
required to compare these covariances on the same ordered cells and genes.

## Estimand and ordering

Use cell-major, gene-minor order. Let `B[c,g,k] = alpha[k] * Lambda[c,g,k]`.
For uncentered unit-amplitude factor features `Phi[k]`, define

    S[(i,g),(j,h)] = sum_k B[c_i,g,k] B[c_j,h,k] zeta[k]
                         * dot(Phi[k][i], Phi[k][j])
    A[c,g,h] = sum_k B[c,g,k] B[c,h,k] (1-zeta[k])
    C = P (S + blockdiag_i A[c_i]) P

`P` subtracts the within-type mean for each gene. This is the centered latent
signal covariance, including the factor nugget and excluding independent gene
observation noise. It is not a covariance fitted to one realized eta surface.
For cells of the same type, the centered nugget entry is
`(1[i=j] - 1/n_c) A[c,g,h]`; it is zero between different types.
A singleton type therefore has zero centered covariance.

The implementation stores centered factor features and type-specific effective
loadings, avoiding the much larger gene-expanded design matrix. Its action,
selected entries and mean same-cell blocks all evaluate this same estimand.
`exact_inner` computes the exact Frobenius inner product with factor-pair Gram
matrices. It can be expensive and is an oracle, not a default per-sweep operation.

The caller must authenticate ordered cell/gene identities, type coding, array
hashes and each draw's kernel rule. The constructor verifies dimensions and
finite parameters, not biological identities. `finite_features` takes an explicit
frequency bank, weights and reference range. Truth and fit may use different
feature rules: never replace the truth's rule with the fitted approximation.
Current canonical feature algebra is checked independently in the unit tests.

## Posterior mean recovery and uncertainty

Average covariance operators across retained draws first. Then compute

    relative Frobenius = ||C_mean - C_true||_F / ||C_true||_F
    RB pc_cov = <C_mean,C_true>_F^2 / (||C_mean||_F^2 ||C_true||_F^2)

The second is the historical squared alignment score. It cannot detect a pure
scale error: doubling a covariance leaves pc_cov at one, but produces relative
Frobenius error one. Mean per-draw error is a different quantity.

`probe_recovery` accepts `C_true Z` and `mean_d C_d Z` for common Rademacher probes.
It estimates all needed inner products using the same probes. Ratios are estimates,
not unbiased estimators. Direct squared action differences avoid cancellation in
the error norm. The reported probe jackknife SE describes numerical probe error
only, not MCMC error or posterior uncertainty. Increase independent probes until
this error is small relative to the differences being compared; freeze that budget
and bank for the panel. The historical scorer used an exact numerator and a JAX
probe denominator, so numerical estimates need not be bitwise identical.

`rademacher_probes` keys each probe by its ID and seed, so chunking/resumption does
not change the bank. Callers can process probe batches to bound storage. Retain
or recompute the running sums with draw IDs, evaluation segments and the full
scoring recipe; the scoring module does not silently decide burn-in, thinning,
chain pooling, recovery exclusion or duplicate-draw handling.

`interval_summary` reports equal-tail pointwise credible intervals and their widths
for supplied functional traces. These can include selected covariance entries,
within-type mean-cell blocks and fixed quadratic forms. Coverage is the fraction
of these correlated functionals covering truth in one dataset. It is not a
simultaneous band or repeated-data/SBC calibration. Do not compare raw coverage
without widths or call excellent recovery proof of MCMC convergence.

Keep functional traces by chain and evaluation segment for ESS, MCSE and R-hat.
Save the functional definitions/indices before seeing method outcomes; include
within/between-type, near/far and variance entries so tiny random cross-covariances
do not dominate. Those bank sizes and the convergence-reporting layer belong in
the frozen study plan and are not chosen by this primitive.

## Historical compatibility and tests

The recovered global RB score centers both smooth covariance and nugget.
Some historical coverage helpers instead used centered smooth covariance plus
uncentered nugget for same-cell summaries, and smooth covariance alone for
cross-cell entries. These are different functionals. Preserve their labels if
reproducing old reports; the new primary summaries consistently evaluate `C` above.
Do not silently reinterpret an old coverage percentage as coverage of this `C`.

`tests/test_covariance_scoring.py` builds a fully explicit independent small dense
covariance before applying a dense centering projector. It checks operator actions,
all entries, same-cell blocks and exact inner products, including unordered types
and a singleton. Other checks cover factor permutation/PX scale invariance,
canonical feature agreement, a scale error invisible to pc_cov, posterior-mean
versus per-draw scoring, stable probe batching and interval calculations.

A study's real-data array and generator reconstruction checks, precise differences
from historical recipes and execution receipts belong in its external audit.
These tests do not certify a sampler, initialization, mesh conversion, GPU scoring
performance, convergence or the historical recovery score itself.
