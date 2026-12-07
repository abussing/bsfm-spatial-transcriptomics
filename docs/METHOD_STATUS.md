# Sampler component status and promotion

**A commit, a branch named `main`, or passing numerical tests does not promote a
sampler change.** Main is the source of the method register; it also contains
explicitly experimental code. The historical sampler and the harmonic research
runner are different compositions, even when they reuse verified kernels.

The [machine-readable register](../src/bsfm/method-status.json) owns component
statuses, scope, correctness evidence and evidence of benefit separately. Inspect
it without numerical dependencies with `python -m bsfm.method_status`.

| Component | Status | What that means |
| --- | --- | --- |
| Canonical conjugate algorithms, original alpha/PX refresh, original physical-loading hierarchy | Established, within their documented contracts | Reuse these implementations; this is not a certificate that every composite sampler explores its posterior |
| Harmonic spline/FEM warp and the harmonic runner's schedule | Experimental | Authorized research model and implementation, not an automatic replacement of the historical GP/SPDE sampler |
| Variance-coordinate nugget-slice split | Experimental | Tested candidate; no claim of universal superiority or a remedy for warp-direction failures |
| Nugget-anchored loading prior A | Experimental | Changes the statistical model; must be named separately from numerical/backend changes |
| Pairwise rotations + physical GIG scale draws (`orbit_updates`) | Experimental; benefit unproven | Correctness checks passed, but the available matched pilot does not establish improved inference |
| Harmonic feature/device backend | Experimental integration with scoped numerical validation | Reuses canonical numerical kernels; does not promote the surrounding statistical choices |
| Fixed smoothing | Experimental diagnostic | A restriction for a declared comparison, not the normal fitted model |
| Velocity-field warp and its runner ([details](velocity-factor.md)) | Experimental | New per-factor warp model on the harmonic runner's schedule; numerical and resume checks only, no recovery or mixing evidence under MCMC |
| Torus Fourier-feature engine for the velocity warp | Experimental numerical approximation | Certified per state against frequency truncation; agreement with the dense engine does not validate the statistical recipe |

The [historical architecture decision](decisions/BSFM_SAMPLER_ARCHITECTURE.md)
records the baseline. Its original PX refresh preserves physical B and F. The
optional physical scale move changes B and F inversely and can change covariance;
it is not that PX refresh. The current `orbit_updates` flag enables rotations and
physical scale draws together; their separate benefits have not been isolated.

## Orbit evidence and the carry-forward error

Commit `6a695ce2643a77d92781e087c8d7a6d7d63f6904` introduced an optional,
user-authorized experiment, not an established improvement. At its 200-sweep
matched continuation milestone:

| Measure | Ordinary control | With orbit augmentation |
| --- | ---: | ---: |
| Actual inference covariance RFrob | 0.335480 | 0.467801 |
| Covariance cosine | 0.952514 | 0.894865 |
| Extended diagnostic maximum R-hat | 1.975704 | 2.970410 |
| Retained draws by chain | 200, 200, 200, 200 | 200, 25, 200, 200 |

Both mixing screens failed; a treatment rewarm changed retention. Removing that
chain still gave RFrob 0.461910. Truth-assisted reweighting reached 0.121923 in
the treatment, but that was an oracle diagnostic, not achieved inference.
These observations do not establish that the kernel is biased or intrinsically
harmful. They also do not establish a benefit or justify promotion.

Evidence: external `harmonic-orbit-repair-20261130/reports/sweep-0200/`
`retrieved-results.json`, and `harmonic-scale-audit-20261130/RESULTS_FOR_REVIEW.txt`.
Full draws and reports remain outside Git. This compact comparison is retained
because it determines method status, rather than as an analysis diary.

The later prior comparison retained orbits in both arms, and the GPU and feature
budget experiments inherited that recipe. Those are experiments on that composite;
they do not establish the independent benefit of orbits. Keeping a method fixed
for a comparison is not promotion. Existing frozen jobs and results keep their
original specification and must be described accordingly.

## Outstanding evidence: effect of the optional orbit moves

The user explicitly wants the effect on Gibbs performance measured before these
moves are considered for future defaults. A feature-budget comparison with orbits
enabled throughout does not answer that question. Preserve the running frozen
panel; this record does not authorize or launch an additional sampling batch.

The required comparison is matched orbit-on versus orbit-off, for both flat and
harmonic models. Keep the original alpha/PX refresh, statistical prior, data,
initialization, feature rule, warmup/recovery policy and stopping rules matched.
Use replicated starts/seeds; equal seed labels do not guarantee matched random
trajectories after different kernels consume random numbers. Compare actual
inference-covariance RFrob/cosine and intervals, between-chain matrix disagreement,
R-hat/ESS/MCSE, covariance movement, divergences, leapfrogs and total cost including
rewarm time. Preserve the same retention rules and report their consequences.

Measure the direction and size of the effect rather than presupposing harm or
benefit. The existing flag bundles rotations and physical scale draws, so an
on/off contrast estimates their combined effect. Separate attribution would
require separately validated switches and a rotation-by-scale comparison; it
cannot be inferred from the combined contrast. This evidence remains outstanding.

## Required selection for future harmonic-family runs

The common `harmonic.run.Runner` constructor derives selected components from the
actual model, prior arm, subclass and resolved recipe. It refuses to initialize
without an exact list of its experimental components. This covers its flat
controls, continuations and the full-prior, fixed-smoothing and feature subclasses
where present. The historical `bsfm.sampler.run` interface is unchanged.

Example fragment for the original-prior harmonic CPU runner, with orbits off:

```json
{
  "orbit_updates": false,
  "method_selection": {
    "schema_version": 1,
    "intent": "experiment",
    "baseline_reference": "docs/decisions/BSFM_SAMPLER_ARCHITECTURE.md; pin the comparison source externally",
    "purpose": "Evaluate the declared harmonic replacement against the frozen baseline",
    "experimental_components": [
      "harmonic_runner_schedule", "harmonic_warp", "variance_nugget_split"
    ]
  }
}
```

An enabled orbit flag additionally requires `loading_paint_orbits`. Arm A requires
`nugget_anchored_prior`; the device adapter (harmonic `FeatureRunner` or velocity
`VelocityFeatureRunner`) requires `feature_device_backend`; the velocity torus engine requires `torus_features`;
fixed smoothing requires `fixed_smoothing_diagnostic`. Flat controls omit
`harmonic_warp`. Stale/unknown declarations and truthy non-boolean flags fail.
The error lists missing and unused components. There is no blanket
`allow_experimental` override, and a run cannot label these choices established.

Velocity recipes must explicitly set `loading_prior` to `original` or
`nugget_anchored`. The latter reuses the harmonic A hierarchy in conjugate,
shrinkage and orbit blocks and in the factor conditional; it is not implied by
enabling orbits. Admission verifies that the declared prior and actual target
agree. Existing frozen velocity recipes use their original source commit.
The port's density/gradient and resume tests establish implementation consistency,
not a recovery or mixing advantage; neither A nor orbits is promoted by this change.

Preflight the **resolved recipe**, with its actual model/arm/backend, before
freezing and submitting it:

```
python -m bsfm.method_status --recipe recipe.json --model harmonic --arm A --feature-backend
```

The constructor repeats validation; a CLI declaration cannot override its actual
selection. Each admitted run writes `method-selection.json` and a `method_selection`
event, and includes the register hash and receipt in checkpoint identity. Existing
source/input/config authentication still applies. Old frozen jobs continue with
their original code; do not edit them to retrofit this guard or reset their flags.
Reproducing an old source version does not retroactively make it established.

## Promotion and review discipline

Before a future run, show the baseline, every changed component, its status and
the purpose of retaining it. Reuse prior authorization within its actual scope;
do not invent new approval steps, and do not equate an experiment's authorization
with selection as the future default. A copied declaration remains visible, but
software cannot decide whether its scientific justification is adequate.

Promotion requires a recorded decision linking the implementation and a controlled
comparison to its scope of use. Assess covariance recovery/coverage, mixing,
movement and total cost including rewarms as appropriate to the change; disclose
unresolved diagnostics. Correctness-only or truth-assisted results cannot supply
the scientific-benefit claim. Update the register, the selection/default and the
decision together. Inconclusive work stays experimental. A rejected method stays
documented with its reason and is not launchable through this guard.

Future runner variants must register their additional components and extend the
admission test. The register is initially scoped to this runner family, not a
claim that every historical script has been audited. There is no automated
convergence certificate or automatic promotion rule.

Warm-started velocity adaptation is an opt-in experiment (`adaptation_start:
previous`), registered separately as `warm_started_adaptation`. Identity remains
the default. It reuses a covariance and averaged step size, not old covariance
accumulators; checkpoint and matched-trajectory checks establish implementation
behavior, not improved mixing. See docs/velocity-factor.md.
