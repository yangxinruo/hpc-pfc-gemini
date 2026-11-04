"""Curriculum over the sequence length L (task spec 5; M2b, rules decided by the user 2026-11-04).

Training starts on the lengths of level 0 ({2, 3, 4}); each later level adds one length (6, 8, 12, 16) and the
lengths already learned stay in the mix, drawn uniformly. The curriculum is checked at every periodic evaluation:

    pass      every (rule, L) of the current level has episode accuracy >= criterion on the training split
              (training region, training objects, A3 with the training range of k)
    widen     after `patience` passes in a row (any failed check resets the count), go to the next level
    done      the last level passed `patience` times in a row, then `consolidate_steps` more steps; or `max_steps`

Episode accuracy: an episode is right when every scored answer is right (A1: the whole replay).
Once the last level has passed, the stop step is fixed; later dips do not move it.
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

    def to_dict(self) -> dict:
        return {"level": self.level, "streak": self.streak, "passed_last_at": self.passed_last_at,
                "events": list(self.events)}

    @classmethod
    def from_dict(cls, d: dict) -> CurriculumState:
        return cls(level=int(d["level"]), streak=int(d["streak"]), passed_last_at=d["passed_last_at"],
                   events=list(d["events"]))


def check(prm: CurriculumParams, st: CurriculumState, step: int, acc: dict, rules) -> dict:
    """Update st with one evaluation. acc maps (rule, L) -> episode accuracy on the training split; it must cover
    every (rule, L) of the current level. Returns {"pass", "min_acc", "event"} (event: "widen", "last_passed" or
    None)."""
    need = [(r, L) for r in rules for L in prm.lengths(st.level)]
    missing = [c for c in need if c not in acc]
    if missing:
        raise KeyError(f"no training-split accuracy for {missing}")
    min_acc = min(acc[c] for c in need)
    ok = min_acc >= prm.criterion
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
    return {"pass": ok, "min_acc": float(min_acc), "event": event}


def done(prm: CurriculumParams, st: CurriculumState, step: int) -> str | None:
    """Why training stops at `step` ("consolidated" or "max_steps"), or None to go on."""
    if st.passed_last_at is not None and step >= st.passed_last_at + prm.consolidate_steps:
        return "consolidated"
    if step >= prm.max_steps:
        return "max_steps"
    return None
