"""Curriculum over the sequence length L (task spec 5; M2b, rules decided by the user 2026-11-04).

Training starts on the lengths of level 0 ({2, 3, 4}); each later level adds one length (6, 8, 12, 16) and the
lengths already learned stay in the mix, drawn uniformly. The curriculum is checked at every periodic evaluation:

    pass      every (rule, L) of the current level has episode accuracy >= criterion on the training split
              (training region, training objects, A3 with the training range of k)
    widen     after `patience` passes in a row (any failed check resets the count), go to the next level
    done      the last level passed `patience` times in a row, then `consolidate_steps` more steps; or `max_steps`

Episode accuracy: an episode is right when every scored answer is right (A1: the whole replay).
Once the last level has passed, the stop step is fixed; later dips do not move it, unless require_pass_at_stop
(M2c): then training stops at the first step >= that step whose latest evaluation passed (a final checkpoint is never
taken during a dip, e.g. one of the whole-model collapses seen in M2b), and still at max_steps at the latest.

A single level (M2c: every length from the start) needs no widening: the curriculum is then only the stop rule.

fail_check (M2e, agreed with the user 2026-11-05): conditions {"rule", "step", "below", optional "lengths"} (one dict
or a list). At the first evaluation at or after its `step`, a condition averages `rule`'s training-split accuracy over
the current level's lengths (only those in `lengths`, if given); below `below`, training stops ("failed") so that the
fallback can be discussed. Each condition is checked once.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CurriculumParams:
    levels: tuple = ((2, 3, 4), (6,), (8,), (12,), (16,))   # lengths added at each level
    criterion: float = 0.9
    patience: int = 3
    consolidate_steps: int = 3000
    max_steps: int = 40000
    require_pass_at_stop: bool = False
    fail_check: tuple | None = None     # conditions; a single dict is accepted

    def __post_init__(self):
        fc = self.fail_check
        if isinstance(fc, dict):
            fc = (fc,)
        if fc is not None:
            fc = tuple({k: v for k, v in c.items() if not k.startswith("_")} for c in fc)
        object.__setattr__(self, "fail_check", fc)

    @classmethod
    def from_dict(cls, d: dict) -> CurriculumParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        if "levels" in kw:
            kw["levels"] = tuple(tuple(int(L) for L in lv) for lv in kw["levels"])
        return cls(**kw)

    def lengths(self, level: int) -> tuple:
        """Lengths trained at `level`: every length added up to it, sorted."""
        return tuple(sorted({L for lv in self.levels[:level + 1] for L in lv}))

    @property
    def last(self) -> int:
        return len(self.levels) - 1


@dataclass
class CurriculumState:
    level: int = 0
    streak: int = 0                      # passes in a row at the current level
    passed_last_at: int | None = None    # step at which the last level passed `patience` times in a row
    events: list = field(default_factory=list)   # {"step", "event", "level", "lengths"}
    last_pass: bool | None = None        # whether the latest evaluation passed (None before the first)
    fail_checked: list = field(default_factory=list)   # indices of the fail_check conditions already checked
    failed: bool = False                 # a fail_check condition found its rule below the threshold

    def to_dict(self) -> dict:
        return {"level": self.level, "streak": self.streak, "passed_last_at": self.passed_last_at,
                "events": list(self.events), "last_pass": self.last_pass, "fail_checked": self.fail_checked,
                "failed": self.failed}

    @classmethod
    def from_dict(cls, d: dict) -> CurriculumState:
        return cls(level=int(d["level"]), streak=int(d["streak"]), passed_last_at=d["passed_last_at"],
                   events=list(d["events"]), last_pass=d.get("last_pass"), fail_checked=_checked(d.get("fail_checked")),
                   failed=d.get("failed", False))


def _checked(v) -> list:
    """fail_checked of a saved state: a list of condition indices (a bool from before the list form: condition 0)."""
    if isinstance(v, bool):
        return [0] if v else []
    return list(v or [])


def check(prm: CurriculumParams, st: CurriculumState, step: int, acc: dict, rules) -> dict:
    """Update st with one evaluation. acc maps (rule, L) -> episode accuracy on the training split; it must cover
    every (rule, L) of the current level. Returns {"pass", "min_acc", "event"} (event: "widen", "last_passed",
    "failed" or None; at a fail_check also "fail_checks": [{"rule", "lengths", "mean", "below", "failed"}])."""
    need = [(r, L) for r in rules for L in prm.lengths(st.level)]
    missing = [c for c in need if c not in acc]
    if missing:
        raise KeyError(f"no training-split accuracy for {missing}")
    min_acc = min(acc[c] for c in need)
    ok = min_acc >= prm.criterion
    st.last_pass = bool(ok)
    st.streak = st.streak + 1 if ok else 0
    event = None
    if st.streak >= prm.patience:
        if st.level < prm.last:
            st.level += 1
            st.streak = 0
            event = "widen"
        elif st.passed_last_at is None:
            st.passed_last_at = int(step)
            event = "last_passed"
    if event is not None:
        st.events.append({"step": int(step), "event": event, "level": st.level,
                          "lengths": list(prm.lengths(st.level))})
    out = {"pass": ok, "min_acc": float(min_acc), "event": event}
    for i, fc in enumerate(prm.fail_check or ()):
        if i in st.fail_checked or step < int(fc["step"]):
            continue
        st.fail_checked.append(i)
        Ls = [L for L in prm.lengths(st.level) if fc.get("lengths") is None or L in fc["lengths"]]
        mean = float(sum(acc[(fc["rule"], L)] for L in Ls) / len(Ls))
        bad = mean < float(fc["below"])
        out.setdefault("fail_checks", []).append({"rule": fc["rule"], "lengths": Ls, "mean": mean,
                                                  "below": float(fc["below"]), "failed": bad})
        if bad:
            st.failed = True
            out["event"] = "failed"
            st.events.append({"step": int(step), "event": "failed", "level": st.level,
                              "lengths": list(prm.lengths(st.level)), "rule": fc["rule"], "checked_lengths": Ls,
                              "mean": mean})
    return out


def done(prm: CurriculumParams, st: CurriculumState, step: int) -> str | None:
    """Why training stops at `step` ("consolidated", "failed" or "max_steps"), or None to go on."""
    if st.failed:
        return "failed"
    if st.passed_last_at is not None and step >= st.passed_last_at + prm.consolidate_steps:
        if not prm.require_pass_at_stop or st.last_pass:
            return "consolidated"
    if step >= prm.max_steps:
        return "max_steps"
    return None
