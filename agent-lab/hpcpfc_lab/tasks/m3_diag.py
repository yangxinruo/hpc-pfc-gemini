"""Why PFC does not learn B1, B3, B4 in M3 training: a diagnosis without training (2026-11-07).

Seed 0 of M3 training stopped at its fail check (step 10000): B0 and B2 are right, B1, B3 and B4 stay at chance on
every split, the training split included, while PFC's commands agree with the oracle's on 0.999 of query steps. The
oracle answers those rules from the MEC positions of the cells it reads (me at query step 0, then X, then Y); PFC
has exit 1, r = P_r h, of the state it reads at each step. To answer, PFC must

    (1) be able to tell the displacement from two readouts r (the exit-1 code),
    (2) keep the readouts of me (and X) in z until the last query step,
    (3) compute the answer from them, readable by its linear answer head from z at the last query step.

Checks, each on a checkpoint of the run (the start, step000000.pt, and the end, final.pt):

    exit1     (1) with the checkpoint's P_r fixed: model.exit1_decode's MLP probe from r at two or three torus
              positions to the answer, trained in the training region (the M3 exit-1 check with P not learned)
    episodes  PFC's own run on fresh training-split episodes (B2 is a control that PFC does), recording r read at
              every step and z; per episode the readouts at me (query step 0), X and Y (the first later query step
              that reads X's, Y's cell)
    readings  (1) on those episodes: linear and MLP probes from the readouts PFC read at me, X (, Y) to the answer;
              the same probes from another code of those cells (MEC phases: what if exit 1 carried them)
    memory    (2), (3): from z at the last query step, linear and MLP probes for the answer and for the
              displacements (B1 X - me; B3 X - me, Y - me; B4 X - Y), and ridge regressions for each readout
              (R^2 on held-out episodes)
    control   B2, which PFC does: its items are re-embedded every episode (episode embeddings), so z holds the
              answer's embedding row, not its index; a ridge regression from z to that row, then the nearest of the
              room's items (FLOOR included), as PFC's own tied head reads it

Probes train on a fraction of the episodes and are scored on the rest; features are standardized on the training
part. Labels: B1 (dx, dy) + disp_max; B2 the target item; B3 1 when Y is nearer (Manhattan, from me); B4 the side of
X from Y by the larger axis (east, west, north, south).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from hpcpfc_lab.model.exit1_decode import DecodeParams, _direction, h_features, train_and_test
from hpcpfc_lab.model.cortex import special_tokens
from hpcpfc_lab.tasks.m3_train import n_answers_ab
from hpcpfc_lab.tasks.mixed import TOKEN_DIM_AB, episode_embeddings, merge
from hpcpfc_lab.tasks.room import RoomBatch, RoomParams, make_room_batch
from hpcpfc_lab.tasks.rollout import Rollout, rollout, score

DIAG_KEY = 45
READINGS = {"B1": ("me", "X"), "B2": (), "B3": ("me", "X", "Y"), "B4": ("X", "Y")}
EXIT1_TARGETS = ("displacement", "near", "near_disp", "direction", "direction_disp")


@dataclass(frozen=True)
class DiagParams:
    checkpoints: tuple = ("step000000.pt", "final.pt")
    rules: tuple = ("B1", "B2", "B3", "B4")
    split: dict = field(default_factory=lambda: {"region": "train", "items": "all", "embeddings": "episode"})
    sides: tuple = (5, 7, 9)
    n_objects: tuple = (2, 4, 8, 16)
    walks: tuple = (0, 5, 20)
    per_condition: int = 128          # episodes per (n, K, D_walk)
    batch_max: int = 128
    train_frac: float = 0.75
    hidden: tuple = (256,)            # MLP probes; linear probes have none
    probe_steps: int = 3000           # full-batch Adam steps
    probe_lr: float = 1e-2
    probe_wd: float = 1e-4
    ridge_alpha: float = 1.0
    exit1_targets: tuple = EXIT1_TARGETS
    decode: dict = field(default_factory=dict)    # DecodeParams overrides for the exit1 check

    @classmethod
    def from_dict(cls, d: dict) -> DiagParams:
        kw = {k: v for k, v in d.items() if not k.startswith("_")}
        for k in ("checkpoints", "rules", "sides", "n_objects", "walks", "hidden", "exit1_targets"):
            if k in kw:
                kw[k] = tuple(kw[k])
        return cls(**kw)

    def decode_params(self) -> DecodeParams:
        return DecodeParams.from_dict(self.decode)


# ---- (1) exit 1 with the checkpoint's P_r --------------------------------------------------------------------------

def exit1_features(model) -> np.ndarray:
    """r = P_r h at every torus position (n_pos, d_r) with the model's own (trained) exit 1, RMS-normalized."""
    h = torch.as_tensor(h_features(model), dtype=model.exit1.weight.dtype)
    with torch.no_grad():
        r = model.exit1(h).cpu().numpy()
    return r / np.sqrt((r ** 2).mean())


def exit1_check(model, dp: DiagParams, seed: int, log=print) -> list[dict]:
    """exit1_decode's probe on fixed features r (passed as the unbottlenecked input "h"), one row per target."""
    prm = dp.decode_params()
    feats = exit1_features(model)
    rows = []
    for target in dp.exit1_targets:
        row = train_and_test(feats, "h", None, target, prm, model.mec.grid.side, seed)
        row["input"] = "model_r"
        rows.append(row)
        log(f"    exit1 {target:15s} train {row['acc_train']:.3f}  test {row['acc_test']:.3f}"
            + (f"  derived {row['acc_derived_train']:.3f} / {row['acc_derived_test']:.3f}"
               if "acc_derived_train" in row else ""))
    return rows


# ---- PFC's own episodes ---------------------------------------------------------------------------------------

class RecordingPFC:
    """PFC (or an oracle in its place) with a record of exit 1's readout r of the state it reads at each step."""

    def __init__(self, pfc):
        self.pfc = pfc
        self.r: list[np.ndarray] = []
        if hasattr(pfc, "observe"):
            self.observe = pfc.observe

    def __call__(self, st, inp):
        self.r.append(st.r.detach().cpu().numpy().copy())
        return self.pfc(st, inp)


def labels_of(b: RoomBatch) -> tuple[np.ndarray, np.ndarray | None]:
    """Answer labels (B, heads) and displacement labels (B, 2 or 4) + disp_max (None for B2)."""
    m = b.disp_max
    me = b.me
    if b.rule == "B2":
        return b.target[b.T - 1, :, :1].copy(), None
    X = b.local(b.x_cell)
    if b.rule == "B1":
        d = X - me
        return d + m, d + m
    Y = b.local(b.y_cell)
    if b.rule == "B3":
        dX, dY = X - me, Y - me
        near = (np.abs(dX).sum(axis=1) > np.abs(dY).sum(axis=1)).astype(np.int64)
        return near[:, None], np.concatenate([dX, dY], axis=1) + m
    if b.rule == "B4":
        d = X - Y
        return _direction(d[:, 0], d[:, 1])[:, None], d + m
    raise ValueError(f"no labels for rule {b.rule!r}")


def episode_record(b: RoomBatch, ro: Rollout, r: np.ndarray, ok: np.ndarray, E: np.ndarray | None = None,
                   n_cand: int = 25) -> dict:
    """Per-episode arrays of one room batch run alone: readouts at me, X, Y (zeros where not visited), the query
    steps of the visits (-1 none), z at the last query step, labels, PFC's correctness. B2 with the episodes'
    embeddings E (B, V + 3, N_s): the answer's embedding row and the candidates (the room's items, FLOOR included,
    padded with FLOOR to n_cand) with their rows, for the control probe through the embedding."""
    T, tq, B = b.T, b.t_query, b.B
    read_pos = ro.pos[tq - 1:T - 1]                     # (T_q, B, 2): position of the state read at each query step
    rows = np.arange(B)
    flat = lambda pos: pos[:, 0] * b.side + pos[:, 1]
    rec = {"ok": ok.astype(bool), "n": np.full(B, b.n), "K": np.full(B, b.K), "D": np.full(B, b.D_walk),
           "z_ans": ro.z[T - 1].detach().cpu().numpy(), "r_me": r[tq],
           "me_read": (read_pos[0] == b.to_torus(b.me)).all(axis=-1), "p_me": flat(b.to_torus(b.me))}
    for name, cell in (("X", b.x_cell), ("Y", b.y_cell)):
        if (cell < 0).any():
            continue
        hit = (read_pos == b.to_torus(b.local(cell))[None]).all(axis=-1)
        hit[0] = False                                  # query step 0 reads me
        t = np.where(hit.any(axis=0), hit.argmax(axis=0), -1)
        rec[f"t_{name}"] = t
        rec[f"p_{name}"] = flat(b.to_torus(b.local(cell)))
        rec[f"r_{name}"] = np.where((t >= 0)[:, None], r[tq + np.maximum(t, 0), rows], 0.0)
    ans, disp = labels_of(b)
    rec["ans"] = ans
    if disp is not None:
        rec["disp"] = disp
    if E is not None and b.rule == "B2":
        floor = special_tokens(b.n_items)["FLOOR"]
        cand = np.full((B, n_cand), floor)
        for i, cells in enumerate(b.cells):
            u = np.unique(cells)
            cand[i, :len(u)] = u
        rec["e_ans"] = E[rows, ans[:, 0]].astype(np.float32)
        rec["cand"] = cand
        rec["cand_e"] = E[rows[:, None], cand].astype(np.float32)
    return rec


def collect_episodes(model, pfc, rp: RoomParams, dp: DiagParams, rng: np.random.Generator, noise_seed: int,
                     k_scale: float) -> dict[str, dict]:
    """PFC's own run (argmax choices, its noise on) on fresh episodes of each rule over (n, K, D_walk)."""
    n_ans = n_answers_ab(model.cfg, rp)
    E_fixed = model.cortex.E.detach().cpu().numpy()
    region, items = rp.regions[dp.split["region"]], rp.item_sets[dp.split["items"]]
    out = {}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(noise_seed))
        for rule in dp.rules:
            parts = []
            for n in dp.sides:
                for K in dp.n_objects:
                    for D in dp.walks:
                        left = dp.per_condition
                        while left > 0:
                            b = make_room_batch(rule, n, K, D, min(left, dp.batch_max), rng, model.cfg.n_items,
                                                model.mec.grid.side, region, items, rp.query_slack, rp.disp_max)
                            mb = merge([b], None, k_scale, TOKEN_DIM_AB, n_ans)
                            if dp.split["embeddings"] == "episode":
                                mb.E = episode_embeddings(E_fixed, model.cfg.n_items, b.B, rng)
                            rec = RecordingPFC(pfc)
                            ro = rollout(model, rec, mb, labels=False)
                            E = mb.E if mb.E is not None else np.broadcast_to(E_fixed, (b.B,) + E_fixed.shape)
                            parts.append(episode_record(b, ro, np.stack(rec.r), score(ro, mb)["episode_correct"], E,
                                                        max(dp.n_objects) + 1))
                            left -= b.B
            out[rule] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


# ---- probes -------------------------------------------------------------------------------------------------------

def _standardize(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-8
    return (tr - mu) / sd, (te - mu) / sd


def classify(Xtr, Ytr, Xte, Yte, n_classes: list[int], hidden: tuple, dp: DiagParams, seed: int) -> dict:
    """A probe (linear when hidden is empty) with one softmax head per column of Y, trained full-batch with Adam.
    Accuracy of each head and of all heads together, on the training and the held-out part."""
    torch.manual_seed(seed)
    Xtr, Xte = _standardize(np.asarray(Xtr, float), np.asarray(Xte, float))
    xtr, xte = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(Xte, dtype=torch.float32)
    ytr, yte = torch.as_tensor(Ytr, dtype=torch.long), torch.as_tensor(Yte, dtype=torch.long)
    layers, width = [], xtr.shape[1]
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    body = nn.Sequential(*layers)
    heads = nn.ModuleList(nn.Linear(width, c) for c in n_classes)
    params = list(body.parameters()) + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=dp.probe_lr, weight_decay=dp.probe_wd)
    for _ in range(dp.probe_steps):
        z = body(xtr)
        loss = sum(nn.functional.cross_entropy(hd(z), ytr[:, i]) for i, hd in enumerate(heads))
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = {"n_train": len(ytr), "n_test": len(yte), "loss": float(loss.detach())}
    with torch.no_grad():
        for name, x, y in (("train", xtr, ytr), ("test", xte, yte)):
            z = body(x)
            right = torch.stack([hd(z).argmax(dim=1) == y[:, i] for i, hd in enumerate(heads)], dim=1)
            out[f"acc_{name}"] = float(right.all(dim=1).float().mean())
            out[f"acc_{name}_heads"] = right.float().mean(dim=0).tolist()
    return out


def chance(Ytr: np.ndarray, Yte: np.ndarray) -> float:
    """Held-out accuracy of always naming each head's most frequent training label."""
    guess = [np.bincount(Ytr[:, i]).argmax() for i in range(Ytr.shape[1])]
    return float((Yte == np.array(guess)[None]).all(axis=1).mean())


def ridge_predict(Xtr, Ytr, Xte, alpha: float) -> np.ndarray:
    """Predictions on Xte of a ridge regression fitted on standardized inputs."""
    Xtr, Xte = _standardize(np.asarray(Xtr, float), np.asarray(Xte, float))
    mu = Ytr.mean(axis=0)
    A = Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1])
    W = np.linalg.solve(A, Xtr.T @ (Ytr - mu))
    return Xte @ W + mu


def ridge_r2(Xtr, Ytr, Xte, Yte, alpha: float) -> float:
    """Held-out R^2 (pooled over output dims) of a ridge regression on standardized inputs."""
    resid = Yte - ridge_predict(Xtr, Ytr, Xte, alpha)
    return float(1 - (resid ** 2).sum() / ((Yte - Yte.mean(axis=0)) ** 2).sum())


def n_answer_classes(rule: str, disp_max: int, n_vocab: int) -> list[int]:
    m = 2 * disp_max + 1
    return {"B1": [m, m], "B2": [n_vocab], "B3": [2], "B4": [4]}[rule]


def probe_rule(ep: dict, rule: str, dp: DiagParams, disp_max: int, n_vocab: int, rng: np.random.Generator,
               seed: int, alt_feats: dict[str, np.ndarray] | None = None) -> dict:
    """The readings and memory probes on one rule's episodes. alt_feats: other codes of the torus positions
    (name -> (n_pos, d)) for the readings probe at the same cells (e.g. MEC phases: what if exit 1 carried them)."""
    m = 2 * disp_max + 1
    visited = np.ones(len(ep["ok"]), dtype=bool)
    for name in READINGS[rule]:
        if name != "me":
            visited &= ep[f"t_{name}"] >= 0
    perm = rng.permutation(len(visited))
    cut = int(dp.train_frac * len(perm))
    tr, te = np.sort(perm[:cut]), np.sort(perm[cut:])
    ans, n_cls = ep["ans"], n_answer_classes(rule, disp_max, n_vocab)
    out = {"n_episodes": len(visited), "pfc_acc": float(ep["ok"].mean()), "visited": float(visited.mean()),
           "me_read": float(ep["me_read"].mean()), "chance": chance(ans[tr], ans[te])}
    z = ep["z_ans"]
    for kind, hidden in (("linear", ()), ("mlp", dp.hidden)):
        out[f"z_ans_{kind}"] = classify(z[tr], ans[tr], z[te], ans[te], n_cls, hidden, dp, seed)
        if "disp" in ep:
            d = ep["disp"]
            out[f"z_disp_{kind}"] = classify(z[tr], d[tr], z[te], d[te], [m] * d.shape[1], hidden, dp, seed)
            out["chance_disp_heads"] = [chance(d[tr][:, [i]], d[te][:, [i]]) for i in range(d.shape[1])]
    if "e_ans" in ep:          # B2's control: z -> the answer's embedding (ridge), then the nearest candidate
        e = ep["e_ans"].astype(float)
        pred = ridge_predict(z[tr], e[tr], z[te], dp.ridge_alpha)
        out["z_e_ans_r2"] = float(1 - ((e[te] - pred) ** 2).sum() / ((e[te] - e[te].mean(axis=0)) ** 2).sum())
        pick = np.einsum("bcn,bn->bc", ep["cand_e"][te], pred).argmax(axis=1)
        out["z_e_ans_nearest"] = {"acc_test": float((ep["cand"][te][np.arange(len(te)), pick] == ans[te, 0]).mean())}
    for name in READINGS[rule]:
        key = f"r_{name}"
        tv, ev = tr[visited[tr]], te[visited[te]]
        out[f"z_{key}_r2"] = ridge_r2(z[tv], ep[key][tv], z[ev], ep[key][ev], dp.ridge_alpha)
    if READINGS[rule]:
        feats = np.concatenate([ep[f"r_{name}"] for name in READINGS[rule]], axis=1)
        tv, ev = tr[visited[tr]], te[visited[te]]
        out["chance_visited"] = chance(ans[tv], ans[ev])
        for kind, hidden in (("linear", ()), ("mlp", dp.hidden)):
            out[f"readings_ans_{kind}"] = classify(feats[tv], ans[tv], feats[ev], ans[ev], n_cls, hidden, dp, seed)
        for alt, table in (alt_feats or {}).items():
            f = np.concatenate([table[ep[f"p_{name}"]] for name in READINGS[rule]], axis=1)
            for kind, hidden in (("linear", ()), ("mlp", dp.hidden)):
                out[f"readings_{alt}_ans_{kind}"] = classify(f[tv], ans[tv], f[ev], ans[ev], n_cls, hidden, dp, seed)
    return out


def format_rule(rule: str, res: dict) -> list[str]:
    acc = lambda k: f"{res[k]['acc_test']:.3f}" if k in res else "  -  "
    lines = [f"{rule}: {res['n_episodes']} episodes, PFC {res['pfc_acc']:.3f}, X/Y visited {res['visited']:.3f}, "
             f"chance {res['chance']:.3f}",
             f"    z_ans -> answer       linear {acc('z_ans_linear')}  mlp {acc('z_ans_mlp')}",
             f"    z_ans -> displacement linear {acc('z_disp_linear')}  mlp {acc('z_disp_mlp')}"]
    if "z_e_ans_nearest" in res:
        lines.append(f"    z_ans -> answer's embedding R^2 {res['z_e_ans_r2']:.3f}, nearest candidate "
                     f"{res['z_e_ans_nearest']['acc_test']:.3f}")
    r2 = [f"{k[2:-3]} {v:.3f}" for k, v in res.items() if k.startswith("z_r_") and k.endswith("_r2")]
    if r2:
        lines.append("    z_ans -> readouts R^2  " + "  ".join(r2))
    if "readings_ans_linear" in res:
        lines.append(f"    readings -> answer    linear {acc('readings_ans_linear')}  mlp {acc('readings_ans_mlp')}"
                     f"  (chance {res['chance_visited']:.3f})")
    for k in res:
        if k.startswith("readings_") and k.endswith("_ans_linear") and k != "readings_ans_linear":
            alt = k[len("readings_"):-len("_ans_linear")]
            lines.append(f"    {alt} at the cells -> answer  linear {acc(k)}  mlp {acc(f'readings_{alt}_ans_mlp')}")
    return lines


# ---- learnability of a code at PFC's sample size (no PFC) --------------------------------------------------------

def learnability(tables: dict[str, np.ndarray], rules: tuple, dp: DiagParams, rp: RoomParams, n_items: int,
                 side: int, rng: np.random.Generator, seed: int) -> dict:
    """For each code of the torus positions (name -> (n_pos, d), e.g. r = P_r h, MEC phases), linear and MLP probes
    from the code at the cells PFC reads (me, X, Y; READINGS) to the answer, on room episodes drawn as collect_episodes
    draws them (dp's split, sides, K, walks, per_condition) but without running anything: what an ideal reader could
    learn from that many episodes. Returns rule -> {chance, name_linear, name_mlp}."""
    region, items = rp.regions[dp.split["region"]], rp.item_sets[dp.split["items"]]
    out = {}
    for rule in rules:
        names = READINGS[rule]
        pos, ans = {k: [] for k in names}, []
        for n in dp.sides:
            for K in dp.n_objects:
                for D in dp.walks:
                    b = make_room_batch(rule, n, K, D, dp.per_condition, rng, n_items, side, region, items,
                                        rp.query_slack, rp.disp_max)
                    flat = lambda p: p[:, 0] * side + p[:, 1]
                    cells = {"me": b.to_torus(b.me), "X": b.to_torus(b.local(b.x_cell)),
                             "Y": b.to_torus(b.local(b.y_cell)) if (b.y_cell >= 0).all() else None}
                    for k in names:
                        pos[k].append(flat(cells[k]))
                    ans.append(labels_of(b)[0])
        pos = {k: np.concatenate(v) for k, v in pos.items()}
        ans = np.concatenate(ans)
        perm = rng.permutation(len(ans))
        cut = int(dp.train_frac * len(perm))
        tr, te = np.sort(perm[:cut]), np.sort(perm[cut:])
        n_cls = n_answer_classes(rule, rp.disp_max, n_items + 3)
        res = {"n_episodes": len(ans), "chance": chance(ans[tr], ans[te])}
        for name, table in tables.items():
            f = np.concatenate([table[pos[k]] for k in names], axis=1)
            for kind, hidden in (("linear", ()), ("mlp", dp.hidden)):
                res[f"{name}_{kind}"] = classify(f[tr], ans[tr], f[te], ans[te], n_cls, hidden, dp, seed)
        out[rule] = res
    return out
