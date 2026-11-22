# Indexed, restartable diagnostic sessions

Status: diagnostic session backend and method adapters with bounded CPU replay
evidence. A tiny flat variance-coordinate program also passed actual Delta
allocation cancellation and cross-node restart validation. Existing production
entry points are unchanged; the full statistical study is not yet admitted.

## Contract

A chain is a persistent scientific computation. A scheduler allocation is merely
one period of access to a device. A new allocation must not reset initialization,
RNG, warmup windows, tuning, recovery counters, or production numbering.

`experiment_sessions` freezes a panel specification and manages independent
configuration/chain tasks. Each task has an OS-held writer lock. State, diagnostics
and their hashes are published together as an immutable boundary. A terminated
unpublished write is ignored. The progress index is derived, never restart authority.
The session controller checks the remaining budget before starting each unit;
USR1/TERM/INT request a stop at the next boundary. A hard kill rolls back only the
uncommitted unit. No promise is made to interrupt an in-flight compiled NUTS tree.

The backend must choose units short enough for its allocation, and conservative
cost estimates including compilation, device synchronization, encoding and disk
writes. Leave an explicit flush reserve. A one-hour allocation must not mean one
hour of new transitions. Measure these costs on the destination filesystem/GPU.
Persistent files belong on the project filesystem; node-local scratch is a cache.

## Indexed layout

```
panel/
  experiment.json              # frozen recipes and source/input/environment hashes
  tasks/<configuration>-<chain>/
    commits/000000000000/
      state.bin                 # complete backend state, decoded without pickle
      metrics.json              # diagnostics belonging to this boundary
      receipt.json              # identity, progress, predecessor and file hashes
    commits/000000000001/...
    sessions/<session-id>.json   # allocation ID, wall time, start/end sequence
    index.json                  # replaceable convenience view
    attempts/...                # unpublished writes; never resumed
```

Progress identifies phase, recovery epoch, global sweep, factor, adaptation
step and optional conjugate block/subcycle. A scientific backend must also encode within-sweep block/subcycle position,
factor permutation, every RNG, tuning and adaptation accumulators, and metrics
already emitted. Task IDs bind configuration and chain; scheduler job IDs never
choose seeds. Raw data and geometry should be shared immutable inputs, not copied
once per configuration. Posterior draws need independent immutable records; they
must not be copied cumulatively into every checkpoint.

Inspect a frozen panel (this command neither submits nor runs fits):

```
python -m bsfm.sampler.experiment_sessions /project/panel --csv
```

Each row contains configuration, chain, phase, epoch, sweep, factor, adaptation
step and verified checkpoint identity. A task-level exception is distinguished
from a normal wall-time yield. `review-required.json` prevents blind retries of
an unhandled backend error. Deliberate scientific rewarming belongs in the
backend's explicit recovery phase, governed by the same frozen rule for all arms;
this infrastructure imposes no three-rewarm cancellation policy.

## Scientific backend interface

`run_session(store, backend, seconds=..., reserve_seconds=...)` requires:

- `authenticate(spec, task)`: verify source, environment, inputs, method and recipe.
- `initial()`: bounded initialization returning `Boundary(payload, cursor, metrics)`.
- `decode(payload, cursor)`: validate all state and identity before constructing it.
- `advance(state, cursor)`: one bounded unit returning the next complete boundary.
- `estimate_seconds(state, cursor)`: positive conservative cost of that next unit.

The generic layer validates manifest syntax and hashes. It cannot establish that
an arbitrary backend serialized all scientific state. That is a backend test
obligation. An index entry is not a convergence certificate.

## Incremental BlackJAX warmup

`window_progress.WindowProgress` exposes initial/advance/final operations. Chunks
use the original full-window schedule and root-key split, not freshly restarted
window adaptation. Save/load includes the complete dual-averaging and mass-matrix
accumulators and current position. It binds context/target/chart identity, total
window length and completed steps. Caller bindings must authenticate the actual
conditioning arrays, source version, method and root key. All arrays are hashed.

Incremental runners cover original and variance-coordinate flat NUTS and the
flat nugget-slice split. Diagnostic deep adapters combine original/variance/slice
field updates with an optional fixed reference warp map. The separate physical-W
hyperparameter conditional is retained. Slice holds log spatial variance fixed
while updating log nugget variance; it does not slice zeta at fixed alpha.

`panel_methods` composes the existing exact variance and reference-warp charts,
including their density Jacobians. These are diagnostic candidates, not promotions
to production defaults. The deep slice excludes index 1 from field NUTS, then
uses the existing field/hyper update. Its stepping-out/shrinkage controls are
width 1, max steps 16 and max shrink 256, matching the existing flat diagnostic.
An exhausted slice limit is an explicit error, never a silently accepted sample.

`gibbs_progress` uses the existing conjugate/PX/factor kernels in their original
order, with boundaries after each loading, joint-eta, noise, shrinkage, PX or
complete factor-plus-eta update. Subcycles are explicitly 1, 3 or 9. `session_state`
preserves full Gaussian state, original-coordinate positions, both step sizes,
internal-coordinate masses, all RNGs, program counters and pending warmup bytes.
No factor update is checkpointed between a collapsed transition and its eta draw.

`panel_backend` executes an explicit warmup/settling/evaluation program. It keeps
warmup endpoints and refreshes eta between factors, matching canonical startup.
Initial warmup keys come from initialization; later warmups split the saved master
key once. Warmup and settling never emit retained draws. Completed evaluation
boundaries contain the full sampler state and have `retained=true` in their
metric record; this means preserved for assessment, not certified posterior draws.
Previous draws are not copied into future state payloads.

`panel_run` runs one task from a frozen manifest with a pinned `identity.input_recipe`
(path, bytes, SHA-256). New panels use `bsfm.panel-inputs.v1`: backend, model, ordered factor IDs, files,
dataset recipe, GPU runtime and (for flat) an explicit learned-range prior. Seeds
and stochastic phase schedules live only in task recipes. Legacy full run-input
recipes remain readable. The input recipe uses the ordinary authenticated artifacts;
its digest is `inputs_sha256` and its GPU runtime recipe digest is
`environment_sha256`. Source, packages, ordered inputs and method are authenticated.
It requires a GPU and fails instead of silently falling back to CPU.

```
python -m bsfm.sampler.panel_run /project/panel configuration-chain --seconds 3300 --reserve-seconds 180
```

An optional explicit `recovery={"window": <sweeps>, "warmup_steps": <transitions>}`
uses `panel_recovery` and the existing `run_health.review_windows` guard. Without
that recipe field, no automatic rewarming occurs. Study budgets belong in the
external manifest. The generic controller's unhandled-error marker must not be
removed to continue a scientific chain without an explicit recovery decision.

### Matched per-factor recovery

Only complete Gibbs sweeps enter the health monitor. Require the **same factor
and block** to have mean NUTS acceptance statistic below 0.6 in both consecutive
windows, or divergence fraction above 0.05 in both. The acceptance statistic is
not the literal fraction of transitions that change position. Flat monitors its
single NUTS block; deep monitors field and hyper blocks separately. The existing
1,023-step depth-limit indicator remains an efficiency warning, not a trigger.
All methods currently use maximum doubling depth 10. Individual divergences and
near-stuck transitions remain in diagnostics even when no recovery is triggered.
These thresholds are operational heuristics, not convergence certificates.

After the complete sweep, queue only flagged factors in factor-ID order. For
each, rerun its entire existing adaptation kernel and mandatory eta refresh,
starting from the saved current endpoint. A deep factor rewarms both field and
hyper blocks even if only one triggered; no new block-specific adaptation kernel
is introduced here. Unflagged factors keep their tuning. A queued batch splits
the saved master RNG once, preserves per-factor warmup keys, and checkpoints all
adaptation accumulators. Restarting midway cannot trigger a second rewarm or
repeat completed updates. Every complete recovery increments that factor's
counter. Per-block trigger counts and global tuning epochs are separate.

Clear health windows after tuning changes so one assessment never spans two
tunings. A final scheduled adaptation at the next phase boundary supplies the
retune instead of a redundant recovery. At the last evaluation sweep, report
remaining failures without spending a recovery budget on a run already finished.
The endpoint is **budget-complete**, not automatically healthy or converged.

There is no three-rewarms-total limit, nor a three-rewarms-per-factor limit.
The immutable settling/evaluation sweep budgets never reset or grow on recovery;
each new trigger needs two fresh windows. Thus a finite program has a finite
number of recoveries. Numerical exceptions, nonfinite results, failed conditional
solves, broken identities and slice exhaustion still fail closed and preserve the
last committed state; they are not disguised as ordinary low acceptance.

### Interpretation and accounting

Every evaluation sweep stays indexed, including bad ones. Recovery never rolls
back the chain or erases poor periods. Logs retain warmup histories, final tuning,
trigger windows, per-factor counters, epoch, global sweep and per-unit wall time.
The transaction/session layer separately records persistence and allocation costs.
Warmup and recovery do not count as evaluation sweeps. Report covariance recovery
versus total compute including startup, recovery, failed attempts and persistence.

The adaptive evaluation trace is explicitly tagged
`adaptive_diagnostic_not_certified_posterior`. Merely excluding the warmup steps
does not establish that unrestricted state-triggered readaptation is an ergodic
sampler. Do not concatenate adaptation epochs and label the result stationary ESS,
MCSE, R-hat or calibrated coverage. Within-epoch diagnostics are descriptive and
may be too short. A posterior-quality assessment needs a separately specified,
fixed-length, frozen-tuning continuation with multiple chains; its endpoint and
selection rule must be fixed in advance, not chosen for a clean-looking interval.
Preserve failed chains in the comparison. Good integration is not convergence.

### Meaning of adaptation lengths

Use the installed, pinned BlackJAX `build_schedule`, without hand-editing windows.
For BlackJAX 1.3, a 100-transition window has step-size-only stages 1-15 and 91-100,
with covariance learning at 16-90. A 300-transition window has step-size-only
stages 1-75 and 251-300, with covariance windows 76-100, 101-150 and 151-250.
Step size also adapts during covariance learning. The last stage adjusts step
size to the final learned mass; it is not an extra Gibbs settling period. Chunking
or changing allocations does not restart these stages. Both flat and deep use
existing target acceptance 0.9. Method-specific initial step sizes are unchanged.

Choosing a longer final window provides more covariance observations and a longer
final step-size adjustment; it does not guarantee that later Gibbs conditionals
have the same geometry. Warmup order is the experimental lever, while lengths,
health rules and recovery lengths must be common across paired configurations.

## Evidence and remaining admission checks

`tests/test_experiment_sessions.py` checks interrupted publication, exact toy RNG
continuation, completed-task idempotence, corruption, frozen identity, stale
predecessors, duplicate writers, deadline/signal flags and error-vs-yield handling.

`tests/test_window_progress.py` compares saved/restored warmup against uninterrupted
chunks: exact arrays on the same CPU executable and chunk schedule. It also
compares to the independent old warmup implementation on a synthetic split target
and a small actual BSFM flat conditional in both coordinates. The old scan closes
over context while the new scan accepts context arguments; floating-point compiler
rounding can differ, so that separate comparison uses numerical tolerance.

A bounded Delta GPU check ran an uninterrupted tiny flat variance-coordinate
program, then cancelled a second allocation after warmup step 10 was committed
and before the next chunk was published. A new allocation on another A100 node
resumed that checkpoint and reproduced every final saved state/RNG array exactly,
with each retained sweep present once. Source, fixture and launch identities and
scheduler accounting are preserved in its external frozen validation report.
This checks the restart machinery on that program; it is not an S6 recovery result
or a GPU performance certification of every deep candidate.

These tests do not establish bitwise equality across GPU types, JAX versions or
compiler choices. They do not validate posterior exploration or the entire Gibbs
backend. Before launching a panel:

1. Freeze every method, warmup/recovery budget, chain seed and scoring definition.
2. Authenticate study-specific inputs and scoring. Exercise matched recovery
   epochs and evaluation-segment handling, in addition to restart correctness.
3. Test a real scheduler termination/resubmission on the chosen Delta GPU and
   project filesystem. Include first-compilation overhead and cache identity.
4. Use the same hardware/environment policy across comparable arms; record any
   allowed migration rather than silently calling it exact replay.
5. Pin an authenticated source commit and frozen external input/plan hashes.

A per-analysis catalogue with unresolved fields is a planning aid, not an executable
manifest. Completion of infrastructure alone does not authorize scientific jobs.

Additional CPU tests: `test_gibbs_progress` compares every serialized update and
all RNGs with the independent canonical sweep for 1, 3 and 9 subcycles.
`test_panel_backend` compares uninterrupted and repeatedly resumed full programs
for all three flat methods and exercises the combined deep slice/reference
program through every serialized boundary. `test_panel_methods` checks all six deep chart
combinations against the original density with an independently differentiated
Jacobian, verifies deep slice restart and the physical-W invariant, and reproduces
the existing flat slice tuning. These small fixtures establish mechanics, not
mixing or covariance recovery on S6.

## Covariance scoring primitives

[Conditional covariance scoring](COVARIANCE_SCORING.md) defines the centered
signal estimand, posterior-mean recovery, pointwise interval summaries and
probe uncertainty. Dense-oracle tests cover these primitives. Study adapters must
still authenticate each retained draw, preserve chain/segment identities and
freeze scoring banks before using them to compare the factorial arms.

## Imported simulation inputs

`run_inputs.load_inputs` also accepts an explicit external dataset recipe with
schema `bsfm.imported-benchmark-inputs.v1`, sample name, quadrature order and
`coordinate_system: supplied_normalized`. This chart preserves supplied
normalized `x1,x2` arrays; it does not claim they were produced by the real-data
October-26 transform. The input and mesh declarations must agree. Legacy chart
identities and numerical defaults remain unchanged.

The runtime file closure is `prepared`, `mesh`, `gpinit`, `rule`, `registration`.
All files are pinned by size and SHA-256. The external registration has schema
`bsfm.imported-benchmark-registration.v1` and status
`authenticated_import_not_regenerated`. It binds the dataset recipe, ordered
factor IDs, every artifact hash, full input/geometry identities and seed array
hashes. It records upstream artifact identities and an independent import audit.
This is a separate historical import, not a fabricated current GPINIT certificate.

Prepared NPZ contains exactly the ordinary `ModelInput` arrays. Mesh NPZ contains
the ordinary `WarpGeometry` arrays, including original FEM terms, full projector
and active support. GPINIT NPZ contains only `Lam_seed` and `eta_seed`. The explicit
seed role `loading_eta_only_current_initializer` means the current initializer
performs its existing sigma2 draw, PX refresh, zeta initialization and centered
identity-warp initialization. Historical ranges, warmup settings and tuning are
not imported. The deep target's current fixed paint range and warp/scalar priors
are unchanged. Flat still requires its explicit learned-range prior in the run
recipe. Choosing a quadrature rule is separate from choosing that prior.

Offline recovery must authenticate cell/gene order, response transformation,
mesh/coordinate consistency and the seed's provenance. Preserve original truth
and its feature rule separately for scoring; truth need not enter the runtime
input closure. Do not execute old sampler modules or load an unrestricted pickle
at runtime. Only normalized coordinates with an explicitly declared provenance
are admissible; this interface does not normalize arbitrary source coordinates.

`test_benchmark_inputs` checks file/registration mismatch rejection, seed and
factor-order binding, coordinate/feature choice mismatch, exact numerical parity
with the legacy chart on identical arrays and restoration of the supplied chart.
An imported benchmark's real initialization check is still only an input and
numerical-startup check, not evidence of exploration, recovery or GPU throughput.


## Bounded single-slot scheduler dispatch

`panel_dispatch.py` separates a stdlib-only submission controller from the GPU
worker. An external `bsfm.panel-dispatch.v1` plan pins both clean checkouts, input
manifests, the ordered task list, scheduler resources, total one-hour allocation
budget, per-task cap, storage ceiling and polling interval (at least 60 seconds).
The controller submits only after its previous job has reached a terminal state;
it never queues a second job in its slot. It can adopt a previously submitted job.
Numerical work runs only inside the compute allocation using the original pinned
sampler; controller changes do not change any task identity or checkpoint.

The budget conservatively reserves a whole allocation before calling sbatch,
regardless of early completion. Submission intent is persisted before the call.
An ambiguous response, interrupted submission, or rejection requires review, not
a blind retry. A process lock prevents two controllers publishing the same queue.
`STOP` prevents new submissions without cancelling the active scientific job.
The persistent state and receipts record job IDs, allocation reservations, task
status and checkpoint sequence advances. A task with a review flag is skipped;
two infrastructure/no-progress errors stop the controller. A missing receipt is
an error, not permission to restart warmup.

This is infrastructure for bounded diagnostic work, not evidence of convergence
or permission to exceed a site's queue-use policy. The recipe must select a
permitted queue. Login-side operation only polls accounting and submits jobs;
it does not import numerical libraries or evaluate the sampler. If a site kills
the controller, its state is resumable, but no further jobs are submitted until
it is restarted. The configured lifetime/budget is not a guaranteed completion
time and excludes queue waits.

`test_panel_dispatch` tests clean-yield/completion/review/no-progress decisions,
budget and task caps, persist-before-submit ordering, ambiguous/rejected
submission handling, adopted-job accounting, and a mocked two-job dispatch cycle.
A live GPU handoff remains separate evidence.


## Linear checkpoint validation and storage-only repairs

Each writer lease fully authenticates the receipt chain and historical payloads
once on resume. Subsequent publications check the authenticated current receipt
and absent successor, and validate/hash the newly serialized state and metrics.
Only the lease owner caches the head. The cache is discarded on lease exit and
invalidated before publication, so a failure after atomic rename requires a new
audit. `index.json` remains advisory. External edits to older immutable files are
caught on the next full audit; no concurrent writer is supported. Session receipts
separate initial history validation, numerical advancement, publication, reload,
and final receipt-audit times. Checkpoint frequency and RNG state are unchanged.

A frozen dispatcher may pin a newer storage repair commit while retaining the
original experiment hash and all existing checkpoints. `panel_run` requires a
clean exact execution commit and checks its Git diff against the original commit.
Only the session storage layer, panel launcher, dispatcher, tests and docs may
differ; any other source/runtime change is rejected. Each session records both
commits and changed paths. This narrowly scoped mechanism is not permission to
resume a scientific change under an old identity. Deployments must preserve their
old plans and queue/budget history when replacing a held, obsolete worker.


For regular batch partitions, `panel_run --until-complete` removes the session's
elapsed-time cutoff. The external batch script may omit Slurm's time limit when
the site permits it. The configured phase/sweep endpoint still ends the task;
stop signals yield at the next safe boundary, and numerical errors still require
review. This option does not change the hourly Delta dispatcher. When assigning
independent chains to another cluster, freeze a separate runtime/input identity
and mark those tasks externally owned in the original dispatcher under its lock.
Never resume a checkpoint under an unauthenticated different GPU runtime, and
stratify timing comparisons by hardware/runtime.
