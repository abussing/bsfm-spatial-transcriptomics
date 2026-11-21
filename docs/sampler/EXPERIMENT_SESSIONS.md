# Indexed, restartable diagnostic sessions

Status: persistence and incremental warmup infrastructure, not an admitted
scientific experiment launcher. Existing production entry points are unchanged.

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

Progress identifies phase, recovery epoch, global sweep, factor and adaptation
step. A scientific backend must also encode within-sweep block/subcycle position,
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

Incremental runners currently exist for the canonical split deep kernel and
original/variance-coordinate flat kernels. The original-coordinate boundary
wrapper preserves the internal coordinate adaptation state. The diagnostic
nugget-slice adapter explicitly does not expose inherited joint-NUTS warmup as
slice warmup. Its resumable adapter remains to be implemented. Additional deep
method/transport combinations require their own validated implementations.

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

These tests do not establish bitwise equality across GPU types, JAX versions or
compiler choices. They do not validate posterior exploration or the entire Gibbs
backend. Before launching a panel:

1. Freeze every method, warmup/recovery budget, chain seed and scoring definition.
2. Complete each scientific adapter and test interrupted/resumed actual Gibbs
   state, including mid-warmup and mid-sweep boundaries and metrics uniqueness.
3. Test a real scheduler termination/resubmission on the chosen Delta GPU and
   project filesystem. Include first-compilation overhead and cache identity.
4. Use the same hardware/environment policy across comparable arms; record any
   allowed migration rather than silently calling it exact replay.
5. Pin an authenticated source commit and frozen external input/plan hashes.

A per-analysis catalogue with unresolved fields is a planning aid, not an executable
manifest. Completion of infrastructure alone does not authorize scientific jobs.
