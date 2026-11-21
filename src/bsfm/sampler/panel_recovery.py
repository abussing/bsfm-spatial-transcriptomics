"""Serializable per-factor monitoring for bounded diagnostic programs.

The existing two-window guard is reused. It is not a convergence test.
"""
import numpy as np
from .retained_diagnostics import decode
from .run_health import review_windows


def validate_policy(policy):
    if not isinstance(policy, dict) or set(policy) != {"window", "warmup_steps"}:
        raise ValueError("Explicit recovery window and warmup length required")
    if type(policy["window"]) is not int or policy["window"] < 1:
        raise ValueError("Positive full-sweep health window required")
    if type(policy["warmup_steps"]) is not int or policy["warmup_steps"] < 20:
        raise ValueError("Recovery requires a complete adaptation schedule")
    return policy


def initial_monitor(factors):
    return dict(epoch=0, rows=[], current=[], pending=[],
                factor_rewarms=[0]*factors, block_triggers=[dict(field=0, hyper=0) for _ in range(factors)])


def record_factor(monitor, metrics):
    if metrics.get("stage") != "factor":
        return
    info=decode(metrics["info"])
    ac=np.asarray(info["block_acceptance"], dtype=float)
    dv=np.asarray(info["block_divergent"])
    lf=np.asarray(info["block_leapfrogs"])
    i=metrics["factor"]
    if (type(i) is not int or not 0 <= i < len(monitor["factor_rewarms"])
            or any(row["index"] == i for row in monitor["current"])
            or ac.shape != (2,) or dv.shape != (2,) or lf.shape != (2,)
            or not np.isfinite(ac).all() or not ((ac >= 0)&(ac <= 1)).all()
            or dv.dtype.kind != "b" or lf.dtype.kind not in "iu" or (lf < 0).any()):
        raise ValueError("Invalid or duplicate factor health measurement")
    monitor["current"].append(dict(index=i, acceptance=ac.tolist(),
                                   divergent=dv.tolist(), leapfrogs=lf.tolist()))


def finish_sweep(monitor, policy, *, active_blocks):
    if sorted(row["index"] for row in monitor["current"]) != list(range(len(monitor["factor_rewarms"]))):
        raise ValueError("Cannot review an incomplete Gibbs sweep")
    monitor["rows"].append(dict(factors=monitor["current"]))
    monitor["current"]=[]
    monitor["rows"]=monitor["rows"][-2*policy["window"]:]
    return review_windows(monitor["rows"], window=policy["window"], active_blocks=active_blocks)


def queue_recovery(monitor, flags):
    if monitor["pending"] or not flags:
        raise ValueError("Recovery requires new, nonempty factor flags")
    monitor["pending"]=sorted({flag["factor"]-1 for flag in flags})
    for flag in flags:
        monitor["block_triggers"][flag["factor"]-1][flag["block"]]+=1
    monitor["epoch"]+=1


def clear_windows(monitor):
    # Never compare health windows across a change of tuning. Counters persist.
    monitor["rows"]=[]
    monitor["current"]=[]
