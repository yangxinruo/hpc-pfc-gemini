"""v3-M4 preparation, part 2: B1, B3, B4 without training PFC (tasks.route_space; handoff 2026-11-15_v3-m4-prep.md).

Two steps, each of which says something on its own:

    collect   the scripted controller (tasks.route_space_oracle) through the complete step() on fresh episodes of
              every (rule, L, delay) of a region. Expected, and checked on every episode: the episode is right (the
              controller's answer label is the task's own), it takes ORACLE_STEPS steps, and when PFC reads r at
              "me", X (, Y) the pointer is exactly on those lattice points (the model's h there is the h of the
              lattice point to rounding). This is the pipeline's ceiling: commands, jumps and timing are right.
    readers   an MLP in the place of PFC's answer. It reads r at the visits of an episode (r = P_r h at the cells
              the pointer was on, as PFC reads it) and names the answer. Trained on episodes of the training region
              only; tested on held-out episodes of the training region and on the test region. It is an upper bound
              for PFC, which also has to hold the earlier r in z. Per source of P_r: the learned ones the v3-M3
              checkpoints were trained with, and the fitted formats of part 1.
              Read styles (as v1.2's stage-B probes, model.exit1_decode):
                  direct     B1: (dx, dy), two heads; B3: X or Y nearer; B4: the direction
                  via_disp   the reader names displacements in sites and the answer is derived from them
                             B3: X - me and Y - me (four heads), the nearer by Manhattan distance, a tie is wrong
                             B4: X - Y (two heads), the direction of its larger axis, equal axes are wrong
              The reader gets the r that matter: B1 r(me), r(X); B3 r(me), r(X), r(Y); B4 r(X), r(Y).
    baselines what needs no r, on the same test episodes: the most frequent answer of the training episodes;
              B3: "the object later on the route is the nearer one"; B4: the heading stored on the landmark answers
              the questions whose X and Y are route neighbours (the others: the most frequent direction among them)

h does not depend on the model's seed (the place fields are fixed and the grid's phase offsets cancel), so one set
of episodes serves every source of P_r, the learned ones of the other seeds included.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.paths import runs_root
from hpcpfc_lab.tasks.route import RouteParams
from hpcpfc_lab.tasks.route_oracle import ControllerParams
from hpcpfc_lab.tasks.route_space import (ME_RULES, ORACLE_STEPS, SPACE_RULES, SpaceParams, answer_offsets,
                                          delays_of, direction_of, disp_max, make_space_batch, manhattan)
from hpcpfc_lab.tasks.route_space_oracle import SpaceOracle, SpaceOraclePFC, run_and_score, visits_read
from hpcpfc_lab.tasks.seq import make_rng

STYLES = {"B1": ("direct",), "B3": ("direct", "via_disp"), "B4": ("direct", "via_disp")}
VISITS = {"B1": (0, 1), "B3": (0, 1, 2), "B4": (1, 2)}        # which of the visits (me, X, Y) a rule's reader gets
KEY = 60                                                       # random stream of the ceiling's episodes
SETS = ("pool", "eval")                                        # the readers' training episodes, the test episodes


@dataclass(frozen=True)
class CeilingParams:
    """train_lengths / eval_lengths: L of the readers' training episodes and of the test episodes (the others are
    reported apart). n_train: training episodes per (rule, L, delay), training region. n_eval: test episodes per
    (rule, L, delay, region). batch_max: episodes per rollout. items: the item set (the objects play no part in r).
    sources: name -> a saved P_r ({"weight": (d_r, N_h) acting on h}) relative to $HPC_PFC_RUNS; each is scaled to
    the RMS `rms` of r over all lattice points and components, as PFC reads it. readers_per, hidden, steps, batch,
    lr: the readers (v3-M2's values). pass_acc: a reader carries over at this test accuracy. h_tol: largest |h - h of
    the lattice point| allowed at a visit."""

    train_lengths: tuple = (2, 3, 4, 6, 8)
    eval_lengths: tuple = (2, 3, 4, 6, 8, 12)
    n_train: int = 2048
    n_eval: int = 512
    batch_max: int = 512
    items: str = "train"
    sources: dict = field(default_factory=dict)
    rms: float = 1.0
    readers_per: int = 2
    hidden: tuple = (256, 256)
    steps: int = 12000
    batch: int = 512
    lr: float = 1e-3
    pass_acc: float = 0.95
    h_tol: float = 1e-9

    @classmethod
    def from_dict(cls, d: dict) -> CeilingParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_") and k != "expect"}
        for k in ("train_lengths", "eval_lengths", "hidden"):
            if k in kw:
                kw[k] = tuple(int(v) for v in kw[k])
        if "sources" in kw:
            kw["sources"] = {k: str(v) for k, v in kw["sources"].items() if not k.startswith("_")}
        return cls(**kw)


# ---- collect: the scripted controller through the model -------------------------------------------------------------

def collect(model, H: torch.Tensor, rp: RouteParams, sp: SpaceParams, cp: ControllerParams, rule: str, lengths,
            region: str, n: int, seed: int, which: str, prm: CeilingParams) -> dict:
    """n episodes per (L, delay) of `rule` in `region`, run with the scripted controller. Returns per-episode arrays
    (L, delay, cells (N, 3) flat lattice index of the visits me, X, Y as the pointer was when PFC read them (B1: the
    third is -1), disp, disp_y, answers, shortcut, me_slot, x_slot, y_slot) and the checks {"n", "correct",
    "cells_right", "h_dev", "steps": (min, max)}."""
    side = model.mec.lattice.side
    E = model.cortex.E.detach().cpu().numpy()
    out = {k: [] for k in ("L", "delay", "cells", "disp", "disp_y", "answers", "shortcut", "me_slot", "x_slot",
                           "y_slot")}
    chk = {"n": 0, "correct": 0, "cells_right": 0, "h_dev": 0.0, "steps": [10 ** 9, -1]}
    for L in lengths:
        for delay in delays_of(rule, rp, sp):
            rng = make_rng(seed, KEY, SPACE_RULES.index(rule), L, delay, list(rp.regions).index(region),
                           SETS.index(which))
            left = int(n)
            while left > 0:
                b = make_space_batch(rule, L, delay, min(left, prm.batch_max), rng, model.cfg.n_items, rp, sp,
                                     region, prm.items, E)
                left -= b.B
                rec, sc = run_and_score(model, SpaceOraclePFC(model, SpaceOracle(b, model, cp)), b, H)
                read = visits_read(b, rec)                                          # (B, n_visit, 2)
                right = (read == b.visit_cells()).all(axis=(1, 2))
                dev = max(float(rec.h_dev[b.t_act - 1 + i].max()) for i in range(b.n_show + 1))
                steps = sc["answer_step"] - b.t_act + 1
                chk["n"] += b.B
                chk["correct"] += int(sc["episode_correct"].sum())
                chk["cells_right"] += int(right.sum())
                chk["h_dev"] = max(chk["h_dev"], dev)
                chk["steps"] = [min(chk["steps"][0], int(steps.min())), max(chk["steps"][1], int(steps.max()))]
                cells = np.full((b.B, 3), -1)
                cells[:, :read.shape[1]] = read[..., 0] * side + read[..., 1]
                for k, v in (("L", np.full(b.B, L)), ("delay", np.full(b.B, delay)), ("cells", cells),
                             ("disp", b.disp), ("disp_y", b.disp_y), ("answers", b.answers),
                             ("shortcut", b.shortcut), ("me_slot", b.me_slot), ("x_slot", b.x_slot),
                             ("y_slot", b.y_slot)):
                    out[k].append(v)
    data = {k: np.concatenate(v) for k, v in out.items()}
    data["rule"], data["region"] = rule, region
    return {"data": data, "check": chk}


def check_passes(chk: dict, rule: str, prm: CeilingParams) -> bool:
    return (chk["correct"] == chk["n"] == chk["cells_right"] and chk["h_dev"] <= prm.h_tol
            and chk["steps"] == [ORACLE_STEPS[rule]] * 2)


# ---- what PFC reads: r at every lattice point, per source -----------------------------------------------------------

def load_r_tables(H: torch.Tensor, prm: CeilingParams) -> dict:
    """Per source: r at every lattice point, (n_pos, d_r) float32, scaled to the RMS prm.rms over all points and
    components (tasks.route_train.setup_exit1's definition); and the scale applied."""
    tables = {}
    for name, rel in prm.sources.items():
        ck = torch.load(runs_root() / rel, weights_only=False)
        R = H @ ck["weight"].to(H.dtype).T
        scale = float(prm.rms) / float(R.pow(2).mean().sqrt())
        tables[name] = {"R": (R * scale).to(torch.float32), "scale": scale, "path": rel}
    return tables


# ---- readers --------------------------------------------------------------------------------------------------------

def reader_targets(rule: str, style: str, data: dict, rp: RouteParams, n_items: int) -> tuple[np.ndarray, tuple]:
    """Labels (N, n_heads) and the class count of each head for a rule's reader."""
    if style not in STYLES.get(rule, ()):
        raise ValueError(f"no read style {style!r} for {rule!r}; expected one of {STYLES.get(rule, ())}")
    mx, my = disp_max(rp)
    off = answer_offsets(n_items, rp)
    shift = np.array([mx, my])
    n_disp = (2 * mx + 1, 2 * my + 1)
    if rule == "B1" or (rule == "B4" and style == "via_disp"):
        return data["disp"] + shift, n_disp
    if rule == "B3" and style == "via_disp":
        return np.concatenate([data["disp"] + shift, data["disp_y"] + shift], axis=1), n_disp + n_disp
    base = off["near"] if rule == "B3" else off["dirs"]                     # B3, B4 "direct"
    return (data["answers"][:, :1] - base), ((2,) if rule == "B3" else (4,))


def derived_correct(rule: str, style: str, pred: np.ndarray, data: dict, rp: RouteParams, n_items: int) -> np.ndarray:
    """Episodes whose answer is right, from the reader's predicted classes pred (N, n_heads)."""
    labels, _ = reader_targets(rule, style, data, rp, n_items)
    if style == "direct":
        return (pred == labels).all(axis=1)
    mx, my = disp_max(rp)
    shift = np.array([mx, my])
    off = answer_offsets(n_items, rp)
    if rule == "B3":
        dx, dy = manhattan(pred[:, :2] - shift), manhattan(pred[:, 2:] - shift)
        said = np.where(dx < dy, 0, np.where(dy < dx, 1, -1))                    # a tie is no answer
        return said == data["answers"][:, 0] - off["near"]
    d = pred - shift                                                             # B4
    said = np.where(np.abs(d[:, 0]) != np.abs(d[:, 1]), direction_of(d), -1)
    return said == data["answers"][:, 0] - off["dirs"]


class AnswerReader(nn.Module):
    """r at a rule's visits, concatenated -> MLP -> one head per answer."""

    def __init__(self, n_in: int, heads: tuple, hidden: tuple):
        super().__init__()
        layers, width = [], n_in
        for hdim in hidden:
            layers += [nn.Linear(width, hdim), nn.ReLU()]
            width = hdim
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(width, n) for n in heads])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        z = self.body(x)
        return [head(z) for head in self.heads]


def features(R: torch.Tensor, data: dict) -> torch.Tensor:
    """(N, n_visit * d_r): r at the visits a rule's reader gets."""
    cells = torch.as_tensor(data["cells"][:, list(VISITS[data["rule"]])])
    return R[cells].flatten(1)


def train_reader(R: torch.Tensor, pool: dict, style: str, rp: RouteParams, n_items: int, prm: CeilingParams,
                 seed: int, steps: int | None = None) -> AnswerReader:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = features(R, pool)
    labels, heads = reader_targets(pool["rule"], style, pool, rp, n_items)
    Y = torch.as_tensor(labels)
    reader = AnswerReader(X.shape[1], heads, prm.hidden)
    opt = torch.optim.Adam(reader.parameters(), lr=prm.lr)
    ce = nn.CrossEntropyLoss()
    for _ in range(prm.steps if steps is None else steps):
        idx = torch.as_tensor(rng.integers(0, len(X), prm.batch))
        logits = reader(X[idx])
        loss = sum(ce(lg, Y[idx, i]) for i, lg in enumerate(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return reader


@torch.no_grad()
def reader_correct(reader: AnswerReader, R: torch.Tensor, data: dict, style: str, rp: RouteParams,
                   n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Per episode: the answer is right; and every head is right (the same thing for style "direct")."""
    pred = torch.stack([lg.argmax(1) for lg in reader(features(R, data))], dim=1).numpy()
    labels, _ = reader_targets(data["rule"], style, data, rp, n_items)
    return derived_correct(data["rule"], style, pred, data, rp, n_items), (pred == labels).all(axis=1)


def subsets(data: dict, prm: CeilingParams) -> dict:
    """Named subsets of test episodes (boolean masks): the trained L, the other L, and within the trained L the
    questions with / without the shortcut (B3, B4) and with "me" on an empty site / on a landmark (B1, B3)."""
    trained = np.isin(data["L"], prm.train_lengths)
    out = {"trained_L": trained, "other_L": ~trained}
    if data["rule"] in ("B3", "B4"):
        out["shortcut"], out["no_shortcut"] = trained & data["shortcut"], trained & ~data["shortcut"]
    if data["rule"] in ME_RULES:
        out["me_empty"], out["me_landmark"] = trained & (data["me_slot"] < 0), trained & (data["me_slot"] >= 0)
    return out


def _acc(ok: np.ndarray, mask: np.ndarray) -> float | None:
    return float(ok[mask].mean()) if mask.any() else None


def run_readers(tables: dict, pools: dict, evals: dict, rp: RouteParams, n_items: int, prm: CeilingParams, log=print,
                steps: int | None = None) -> list[dict]:
    """Per source, rule, read style and reader: accuracy on every subset of the test episodes of both regions.
    pools[rule]: the training episodes (training region); evals[rule][region]: the test episodes."""
    rows = []
    for source, tab in tables.items():
        for rule in pools:
            for style in STYLES[rule]:
                for k in range(prm.readers_per):     # the same seeds for every source: like-for-like readers
                    seed = 1000 * (k + 1) + 10 * SPACE_RULES.index(rule) + STYLES[rule].index(style)
                    reader = train_reader(tab["R"], pools[rule], style, rp, n_items, prm, seed, steps)
                    row = {"source": source, "rule": rule, "style": style, "reader": k}
                    for region, data in evals[rule].items():
                        ok, heads = reader_correct(reader, tab["R"], data, style, rp, n_items)
                        for name, mask in subsets(data, prm).items():
                            row[f"{region}|{name}"] = _acc(ok, mask)
                        row[f"{region}|heads"] = _acc(heads, np.isin(data["L"], prm.train_lengths))
                    rows.append(row)
                    log(f"  {source}, {rule} {style}, reader {k}: " + ", ".join(
                        f"{region} {row[f'{region}|trained_L']:.3f}" for region in evals[rule]))
    return rows


# ---- baselines that need no r ---------------------------------------------------------------------------------------

def baselines(pool: dict, evals: dict, prm: CeilingParams) -> dict:
    """Per region, on the test episodes of the trained L: `majority` (the most frequent answer of the training
    episodes), and the rule's shortcut (`route_order` for B3, `heading` for B4; module docstring), with the share of
    shortcut questions; B1 and B3: the share of episodes whose stop site is empty."""
    rule = pool["rule"]

    def most_frequent(answers: np.ndarray) -> np.ndarray:
        vals, counts = np.unique(answers, axis=0, return_counts=True)
        return vals[counts.argmax()]

    top = most_frequent(pool["answers"])
    out = {}
    for region, data in evals.items():
        use = np.isin(data["L"], prm.train_lengths)
        ans = data["answers"][use]
        res = {"n": int(use.sum()), "majority": float((ans == top).all(axis=1).mean())}
        short = data["shortcut"][use]
        if rule == "B3":
            res["route_order"], res["shortcut_share"] = float(short.mean()), float(short.mean())
        if rule == "B4":
            far = most_frequent(pool["answers"][~pool["shortcut"]])
            res["heading"] = float(np.where(short, True, (ans == far).all(axis=1)).mean())
            res["shortcut_share"] = float(short.mean())
        if rule in ME_RULES:
            res["me_empty_share"] = float((data["me_slot"][use] < 0).mean())
        out[region] = res
    return out


def summarize(rows: list[dict], prm: CeilingParams) -> dict:
    """Per "source|rule|style": the readers' accuracies on the trained L in each region (lowest, mean) and whether
    the source carries over (every reader's test-region accuracy at least pass_acc)."""
    out = {}
    for r in rows:
        e = out.setdefault(f"{r['source']}|{r['rule']}|{r['style']}", {"train": [], "test": []})
        e["train"].append(r["train|trained_L"])
        e["test"].append(r["test|trained_L"])
    for e in out.values():
        e["train_min"], e["test_min"] = min(e["train"]), min(e["test"])
        e["test_mean"] = float(np.mean(e["test"]))
        e["carries"] = bool(e["test_min"] >= prm.pass_acc)
    return out
