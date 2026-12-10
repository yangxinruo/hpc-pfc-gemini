"""Materialized V3.5 development questions and an answer key computed from the study maps."""

from dataclasses import asdict, fields, replace
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from . import route, route_context as ctx, route_context_space as cs, route_space as space
from .route_dual_train import dual_rule_delays

TYPES = {t.__name__: t for t in (route.RouteBatch, space.SpaceBatch, ctx.ContextBatch, cs.ContextSpaceBatch)}
LENGTHS = (4, 8, 12)
ORDINARY_N = 24
PAIRED_N = 48
SEED = 1210426


def hash_file(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def encode_group(g):
    """Portable NumPy arrays + JSON scalars, without pickle or Python object arrays."""
    attrs = {"type": type(g).__name__}
    arrays = {}
    for f in fields(g):
        if f.name == "_E_tensor":
            continue
        val = getattr(g, f.name)
        if isinstance(val, np.ndarray):
            arrays[f.name] = val
        elif f.name in ("prm", "ctx_prm"):
            attrs[f.name] = asdict(val)
        else:
            attrs[f.name] = val
    buf = BytesIO()
    np.savez_compressed(buf, header=json.dumps(attrs), **arrays)
    return buf.getvalue()


def decode_group(data):
    with np.load(BytesIO(data), allow_pickle=False) as arr:
        attrs = json.loads(str(arr["header"]))
        cls = TYPES[attrs.pop("type")]
        attrs["prm"] = route.RouteParams.from_dict(attrs["prm"])
        attrs["cols"] = tuple(attrs["cols"])
        if "ctx_prm" in attrs:
            attrs["ctx_prm"] = ctx.ContextParams.from_dict(attrs["ctx_prm"])
        return cls(**attrs, **{k: arr[k] for k in arr.files if k != "header"})


def scene_record(g):
    """Human-readable, model-independent specification of a query and its study history."""
    dual = hasattr(g, "route1")
    routes = [g.route1[0], g.route2[0]] if dual else [g.route[0]]
    items = [g.tokens1[0], g.tokens2[0]] if dual else [g.tokens[0]]
    own = int(g.query_is_e2[0]) if dual else 0
    rec = dict(rule=g.rule, L=g.L, delay_steps=g.D, routes=[p.tolist() for p in routes],
               items=[a.tolist() for a in items], env_ids=g.env_pair[0].tolist() if dual else [],
               query_env_slot=own, walk=g.walk[0].tolist(), n_items=g.n_items)
    for name in ("k", "x_slot", "y_slot", "d", "x_item", "y_item"):
        value = getattr(g, name, None)
        if value is not None:
            rec[name] = int(value[0])
    if g.rule in space.SPACE_RULES:
        rec["x"] = rec.get("x_item") if dual else rec["items"][0][rec["x_slot"]]
        if g.rule != "B1":
            rec["y"] = rec.get("y_item") if dual else rec["items"][0][rec["y_slot"]]
    return rec


def map_answer(rec, scope, prm):
    """Independent answer from raw routes, item IDs and geometry. None = no legal ray target."""
    rule, own = rec["rule"], rec["query_env_slot"]
    sites, items = rec["routes"], rec["items"]
    tokens = items[own]
    if rule == "A1":
        return tokens
    if rule == "A5":
        return tokens[::-1]
    if rule == "A2":
        return [tokens[rec["x_slot"] + 1]]
    if rule == "A3":
        return [tokens[rec["k"]]]
    maps = [dict(zip(map(tuple, path), seq)) for path, seq in zip(sites, items)]
    visible = maps[own]
    if len(maps) == 2 and scope == "any":
        visible = maps[1-own] | visible
    stand = rec["walk"][-1]
    if rule == "B0":
        return [visible.get(tuple(stand), route.none_index(rec["n_items"]))]
    if rule == "B2":
        start = np.array(sites[own][rec["x_slot"]])
        for k in range(1, prm.n_sites):
            item = visible.get(tuple(start + k * route.DIR_VEC[rec["d"]]))
            if item is not None and (len(maps) == 1 or item < rec["n_items"]):
                return [item]
        return None
    # The ordinary split uses unique object IDs across routes; BEGIN/END may repeat.
    positions = {obj: np.array(pos) for path, seq in zip(sites, items) for pos, obj in zip(path, seq)
                 if obj < rec["n_items"]}
    x = positions[rec["x"]]
    offsets = space.answer_offsets(rec["n_items"], prm)
    if rule == "B1":
        dx, dy = x - stand
        mx, my = space.disp_max(prm)
        return [int(offsets["dx"] + mx + dx), int(offsets["dy"] + my + dy)]
    y = positions[rec["y"]]
    if rule == "B3":
        distances = [abs(p - stand).sum() for p in (x, y)]
        if distances[0] == distances[1]:
            raise ValueError("Ambiguous distance comparison")
        return [offsets["near"] + int(np.argmin(distances))]
    dx, dy = x - y
    if abs(dx) == abs(dy):
        raise ValueError("Ambiguous dominant axis")
    direction = ("east" if dx > 0 else "west") if abs(dx) > abs(dy) else ("north" if dy > 0 else "south")
    return [offsets["dirs"] + route.DIRECTIONS.index(direction)]


def conditions():
    for L in LENGTHS:
        for rule in (*route.RULES, *space.SPACE_RULES):
            yield "single", rule, L, "single", ORDINARY_N
            for pairing in (("same_env", "cross_env") if rule in space.SPACE_RULES else ("any",)):
                yield "dual", rule, L, pairing, ORDINARY_N
        yield "ordinary_this", "B2", L, "this", ORDINARY_N
        yield "paired", "B0", L, "both", PAIRED_N
        if L >= 8:
            yield "paired", "B2", L, "both", PAIRED_N


def draw(c, E, suite, rule, L, pairing, delay, idx, rng):
    args = (rule, L, delay, 1, rng, c.model.n_items, c.route)
    kw = dict(region="test", items="train", E=E)
    if suite == "single":
        if rule in space.SPACE_RULES:
            return space.make_space_batch(*args, c.space, **kw)
        far = int(rng.random() < c.route.b2_far_frac) if rule == "B2" else None
        return route.make_route_batch(*args, n_far=far, **kw)
    if rule in space.SPACE_RULES:
        return cs.make_context_space_batch(*args, c.space, c.context, env_set="test", pairing=pairing, **kw)
    scope = "this" if suite in ("paired", "ordinary_this") else "any"
    # Pair B0 intentionally oversamples other-only sites, with controls from the three agreement classes.
    wanted_site = ("other_only", "other_only", "other_only", "shared", "own_only", "empty")[idx % 6]
    for _ in range(1000):
        n_diff = 1 if suite == "paired" else int(rng.random() < c.context.b2_diff_scope_frac)
        g = ctx.make_context_batch(*args, c.context, env_set="test", scope=scope, n_diff=n_diff, **kw)
        if suite != "paired":
            return g
        if rule == "B0":
            if ctx.SITE_CLASSES[g.site_class[0]] == wanted_site:
                return g
        else:
            scene = scene_record(g)
            a, b = (map_answer(scene, s, c.route) for s in ("any", "this"))
            if a is not None and b is not None and a != b:
                return g
    raise RuntimeError(f"Could not draw requested {suite} {rule} L{L} case")


def make_pack(path, config, E):
    questions, seen = [], set()
    scene_count = 0
    with ZipFile(path / "scenes.zip", "w", compression=ZIP_STORED) as z:
        for suite, rule, L, pairing, n in conditions():
            delays = dual_rule_delays(config.route, config.space, rule)
            for i in range(n):
                scene_id = f"{suite}-{rule}-L{L}-{pairing}-{i:03d}"
                entropy = int(digest([SEED, scene_id])[:16], 16)
                rng = np.random.default_rng(entropy)
                # Decouple the delay cycle from B0's six-position site-class cycle.
                delay = delays[(i + i // 6 if suite == "paired" and rule == "B0" else i) % len(delays)]
                g = draw(config, E, suite, rule, L, pairing, delay, i, rng)
                if rule == "B2":
                    # The native generator may redraw its final route after initializing the unused delay walk.
                    last_route = g.route2 if hasattr(g, "route2") else g.route
                    g = replace(g, walk=last_route[:, -1:].copy())
                scene = scene_record(g)
                fingerprint = digest(scene)
                if fingerprint in seen:
                    raise ValueError(f"Duplicate scene {scene_id}")
                seen.add(fingerprint)
                if g.E is None:
                    raise ValueError("Every scene must freeze its own object dictionary")
                name = scene_id + ".npz"
                z.writestr(ZipInfo(name), encode_group(g))
                native_scope = "this" if suite in ("ordinary_this", "paired") else "any"
                expected = map_answer(scene, native_scope, g.prm)
                native = [int(a) for a in g.answers[0] if a >= 0]
                if expected != native:
                    raise ValueError(f"Map disagrees with generator: {scene_id} {expected} vs {native}")
                for scope in (("any", "this") if suite == "paired" else (native_scope,)):
                    target = map_answer(scene, scope, g.prm)
                    q = dict(id=scene_id+"-"+scope, scene=scene_id, fingerprint=fingerprint,
                             noise_seed=int(digest(["noise", SEED, scene_id])[:15], 16), suite=suite,
                             rule=rule, L=L, pairing=pairing, scope=scope, delay=delay, answer=target)
                    if rule == "B0" and hasattr(g, "site_class"):
                        q["site_class"] = ctx.SITE_CLASSES[g.site_class[0]]
                    questions.append(q)
                z.writestr(ZipInfo(scene_id + ".json"), json.dumps(scene))
                scene_count += 1
    key = path / "questions.jsonl"
    key.write_text("".join(json.dumps(q)+"\n" for q in questions))
    manifest = dict(version="v35-common-dev-1", split="development", question_seed=SEED, scenes=scene_count,
                    questions=len(questions), files={f: hash_file(path/f) for f in ("scenes.zip", key.name)},
                    route=asdict(config.route), context=asdict(config.context), space=asdict(config.space),
                    ordinary_per_cell=ORDINARY_N, paired_per_rule_length=PAIRED_N, region="test",
                    dual_env_set="test", item_set="train (resampled vectors)", lengths=LENGTHS)
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def load_question(z, q):
    g = decode_group(z.read(q["scene"] + ".npz"))
    if q["suite"] == "paired":
        token = g.token.copy()
        strict = int(q["scope"] == "this")
        token[g.t_query:, :, ctx.SCOPE_INDEX] = strict
        g = replace(g, token=token, scope=np.array([strict]), answers=np.array([q["answer"]]))
    return g
