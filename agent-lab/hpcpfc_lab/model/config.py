"""Configuration of the v1.1 model (model spec v1.2, appendix B).

Only the fields an implemented milestone uses are here (M0: the HPC side; M1: lesion; M2: the GRU PFC; v2-M0: the
phasor MEC of the v2.0 line, docs/PLAN.md "v2.0 探索线");
the others (exit-1 variants, velocity variants, the sequence scaffold W_vh, the write candidates) are
added when a milestone implements them.

v3-M0 (the v3.x line, docs/PLAN.md "v3.x 探索线"; model specs v3.1 section 8, v3.2 section 6, v3.3 section 9) adds the
CA1 slot layer (memory), the place-cell CA3 (ca3_code) and the headings stored on landmark cells (heading). The
switches of those specs are all fields here, but only their default values are implemented (SWITCHES); any other
specified value is rejected with "not implemented yet". The field defaults that v1.2 and v2.0 use (mec, memory,
ca3_code, phasor_periods) are unchanged, so ModelConfig() is still v1.2 and ModelConfig(mec="phasor") still v2.0; the
defaults of v3.1, v3.2 and v3.3 are the named PRESETS (preset_config).

v3.4-M0 (model spec v3.4 sections 4 and 9) adds the CA1 fields layer (memory = "fields", model.ca1_fields) with its
field_* fields and jump_decode, and the preset "v3.4". The context pathway (spec section 5) and the GRU's write gate
(section 6) are fields here with their "off" values only (SWITCHES); "v3.3" is unchanged.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MEC_KINDS = ("onehot", "phasor")
WRITE_RULES = ("rls", "hebb")
WTA_SCALES = ("module_mean_winner", "none")
LESIONS = ("none", "pfc_alone")
DTYPES = {"float64": torch.float64, "float32": torch.float32}
MEMORY_KINDS = ("linear", "slots", "fields")
CA1_LAYERS = ("slots", "fields")     # the memories made of CA1 cells: PFC reads blank and the headings from them
FIELD_READOUTS = ("logistic", "divisive", "raw")
FIELD_WRITES = ("delta", "rls")
ITEM_CLEANUPS = ("off", "soft", "argmax")
CA3_CODES = ("random", "lattice")
HEADING_KINDS = ("off", "landmark")

# Switches of the v3.x specs: field -> (implemented values, values the specs name but nothing implements yet).
# The last entries are v3.4 / v3.5's: jump back to MEC, context pathway, content query, GRU write gate.
SWITCHES = {
    "slot_mismatch": (("soft",), ("conj",)),
    "slot_gain_source": (("command",), ("pfc",)),
    "slot_key": (("ca3",), ("mec",)),
    "slot_alloc": (("sequential",), ("random",)),
    "slot_full": (("error",), ("lru",)),
    "slot_stale": (("keep",), ("clear", "recency")),
    "slot_jump_miss": (("stay",), ("zero",)),
    "slot_clean": ((False,), (True,)),
    "exit1_source": (("relay", "ca3"), ("ca1", "slots", "none")),
    "exit1_norm": ((False,), (True,)),
    "write_permit": (("task",), ("pfc",)),
    "page": (("off",), ("axis", "realign", "key")),
    "page_source": (("task",), ("pfc",)),
    "clock": (("off",), ("phasor", "ramp")),
    "clock_rewrite": (("stamp",), ("append",)),
    "jump_decode": (("centres", "stored", "stored_rls", "gain_corrected"), ("ridge",)),
    "context": (("off", "gain", "paths"), ()),
    "context_source": (("task", "pfc"), ()),
    "context_code": (("onehot",), ("vector",)),
    "context_query": (("current",), ("all",)),
    "content_query": (("w_columns", "reverse_rls"), ()),
    "content_query_gain": (("off", "prior", "ca3_gate", "ca3_pool", "mult"), ()),
    "pfc_write": ((False, True), ()),
    "lec_cue_relay": ((False, True), ()),
    "mec_target_relay": ((False, True), ()),
}

# Named defaults of each model version as changes to ModelConfig() (v3.2 spec section 1: v3.1 is a switch value of
# v3.2; v3.3 spec section 1: v3.2 is a set of switch values of v3.3; v3.3 spec 4.5: the dense switch; v3.4 spec
# section 1: v3.3 is the switch values memory = "slots", context = "off", pfc_write = False of v3.4; v3.5 spec 4.2 +
# dual-env Stage A M0: v3.5 = v3.4 + context "gain", ca1_copies 8, context_gain_sd 0.5, field_write "rls",
# rls_novelty_tau 0.15, content_query "reverse_rls", content_query_gain "prior", item_cleanup "soft", exit1 "ca3").
PRESETS = {
    "v1.2": {},
    "v2.0": {"mec": "phasor"},
    "v3.1": {"mec": "phasor", "memory": "slots", "ca3_code": "random", "slot_beta_h": 50.0, "slot_tau_h": 0.92,
             "heading": "off", "slot_key_nnz": 0},
    "v3.2": {"mec": "phasor", "memory": "slots", "ca3_code": "lattice", "ca3_margin": 2.0, "slot_beta_h": 57.0,
             "slot_tau_h": 0.93, "heading": "off"},
    "v3.3": {"mec": "phasor", "memory": "slots", "ca3_code": "lattice",
             "phasor_periods": (16.0, 22.6, 32.0, 45.2, 64.0)},
    "v3.3-dense": {"mec": "phasor", "memory": "slots", "ca3_code": "lattice",
                   "phasor_periods": (16.0, 22.6, 32.0, 45.2, 64.0), "slot_beta_h": 122.0, "slot_tau_h": 0.967},
    "v3.4": {"mec": "phasor", "memory": "fields", "ca3_code": "lattice",
             "phasor_periods": (16.0, 22.6, 32.0, 45.2, 64.0)},
    "v3.5": {"mec": "phasor", "memory": "fields", "ca3_code": "lattice",
             "phasor_periods": (16.0, 22.6, 32.0, 45.2, 64.0), "context": "gain", "ca1_copies": 8,
             "context_gain_sd": 0.5, "field_write": "rls", "rls_novelty_tau": 0.15,
             "content_query": "reverse_rls", "content_query_gain": "prior",
             "item_cleanup": "soft", "exit1_source": "ca3"},
}
PRESETS["v3.5.1"] = {**PRESETS["v3.5"], "lec_cue_relay": True, "mec_target_relay": True}


def lattice_axis(spacing: float, offset: float, margin: float, side: int) -> np.ndarray:
    """Coordinates offset + spacing * m (m integer) of the field centres along one axis: those strictly inside
    (-margin, side - 1 + margin) (v3.2 spec 3.1, v3.3 spec 3.1)."""
    lo, hi = -float(margin), side - 1 + float(margin)
    m = np.arange(np.floor((lo - offset) / spacing) - 1, np.ceil((hi - offset) / spacing) + 2)
    t = offset + spacing * m
    return t[(t > lo) & (t < hi)]


@dataclass(frozen=True)
class ModelConfig:
    """Parameters of the HPC side and its interface.

    mec:              "onehot" (v1.2, default): Vector-HaSH's one-hot modules on the torus, with the fields periods,
                      conn_prob, theta, mask, beta_wta, wta_scale; "phasor" (v2.0): the hexagonal phasor grid of
                      model.mec_phasor on the plane, with the phasor_* fields (those six one-hot fields are not used)
    periods, dim:     grid modules (2D torus, one-hot per module); lab 2D defaults
    n_h:              CA3 cells (N_h)
    conn_prob, theta: W_hg mask (Vector-HaSH's prune-with-replacement) and CA3 threshold
    n_s:              sensory cells (N_s)
    n_items:          objects in the vocabulary; BEGIN, END, FLOOR are appended (V + 3 rows of E)
    beta_clean:       inverse temperature of clean(), the modern Hopfield over the rows of E
    beta_clean_bwd:   None: clean's backward pass is the exact gradient of the forward softmax (beta_clean);
                      a number: the forward value stays clean() at beta_clean, the backward pass is the gradient of
                      clean() at this beta (straight-through style surrogate; M2d's backward-beta diagnostic)
    write_rule:       "rls" (online pseudo-inverse) or "hebb" (W <- W + y x^T / |x|^2)
    rls_delta:        RLS starts from P_0 = I / delta
    write_grad:       False: the inputs of a write are detached (spec: the first version needs no
                      gradient through writes); the writes are out of place either way
    d_r:              rank of exit 1, r = P h (learned)
    beta_wta:         inverse temperature of the softmax in the jump WTA's backward pass
    wta_scale:        "module_mean_winner": before that softmax, each module's input is divided by the
                      mean winning value over all scaffold states (agent-lab/handoffs/2026-11-01_v11-m0-hpc-torch.md);
                      "none": raw input. The forward WTA (argmax) does not depend on it.
    dtype:            "float64" (default; RLS accumulates rounding errors in float32) or "float32"
    lesion:           "none" or "pfc_alone" (spec section 6: in the query phase PFC reads x_rec = r = n = 0
                      and its commands have no effect). HPC alone is a fixed driver in place of PFC
                      (hpcpfc_lab.tasks.oracle.HPCAlonePFC), not a lesion of the model.
    blank_tau:        None: off. A number (M3 training, user 2026-11-06): READ reports BLANK where the address is
                      new, x_rec = 0 ("nothing recalled") where the address novelty nu(h) = delta h^T P h / |h|^2 of
                      W_sh (before the step's write) exceeds blank_tau (model spec 6.3; RLS only). Agent's choice
                      of the simplest form; alternatives: a BLANK marker row of E, or nu as an input of PFC.

    PFC (spec 3.7; model.pfc.GRUPFC):
    n_z:              GRU units (N_z)
    d_read:           rank of R_p (reads x_perc) and R_r (reads x_rec)
    noise_sigma:      z_t = GRU(z_{t-1}, input) + sigma eps_t, in training and evaluation; 0 switches it off
    activity_cost:    lambda_z of the loss term lambda_z mean ||z_t||^2
    tie_item_heads:   True: cue logits and item-answer logits are head_beta * E U z (bound to E, decisions
                      2026-11-02); False: plain linear heads over the V + 3 classes
    head_beta:        beta of the tied heads (U is trained, so it only sets U's scale)
    n_scale:          PFC reads n_scale * n; the default N_s makes it ||e||^2, of order 1 (two different
                      items give n = 2 / N_s)

    Phasor MEC and its CA3 (mec = "phasor"; decisions 2026-11-08):
    phasor_periods:   grid periods in cells, smallest first (default 8 .. 32, ratio sqrt 2; the planned fallback 5.7 .. 32 was
                      not needed once CA3 is 10% active, user 2026-11-08)
    phasor_side:      the square of the plane holding the lattice points (60: the 3600 points of v1.2's torus)
    phasor_active:    CA3 threshold theta = the (1 - phasor_active) quantile of W_hg g over all cells and lattice points
                      (W_hg dense Gaussian, no mask), so about this fraction of h is nonzero. Default 10% (user 2026-11-08,
                      after the v2-M0 sweep: at the planned 3% only 84% of lattice points jump back to themselves)
    phasor_ridge:     W_gh = the ridge fit of g from h over all lattice points, regularizer phasor_ridge * trace(H^T H) / N_h

    CA1 slot layer (memory = "slots", v3.x; model.ca1_slots, model spec v3.1 section 4.4). It replaces W_sh, W_hs, RLS,
    nu, W_gh and clean on the readout; it needs mec = "phasor". The slot_* defaults are v3.3's (sparse storage):
    memory:           "linear" (v1.2 / v2.0, default): the fast weights W_sh, W_hs | "slots": one CA1 cell per binding
    n_a:              CA1 cells (a hard capacity: running out raises)
    slot_beta_h, slot_tau_h:  softmax gain and null-slot score of the query by position. v3.3: 16, 0.5 (stored places
                      at least 8 cells apart); every cell stored (stress test only): 122, 0.967; v3.2: 57, 0.93
    slot_beta_x, slot_tau_x:  the same for the query by content (the jump)
    slot_tau_write:   position threshold of a write (overwrite above it, allocate below); None = slot_tau_h
    slot_jump_gain_h: lambda, the gain of the position pathway in the query by content ("jump to the nearest"); 0 = off
    slot_key_nnz:     a stored key K_h keeps at most this many non-zero entries, as indices and values (v3.2 spec 4.1:
                      h is sparse, so a write does not copy an N_a x N_h matrix); a key with more non-zeros raises.
                      0: dense keys (for the random CA3 code, about 40 non-zeros of 400)
    blank_to_pfc:     PFC reads the null weight a_0 of the query by position
    heading:          "landmark" (v3.3 spec section 5): a CA1 cell also stores the entry heading (written when a
                      percept write allocates it) and the departure heading (the real move of the next step), read by
                      the same query by position, 4 more numbers for PFC | "off". Only with memory "slots" or "fields"
    the other switches (slot_mismatch .. clock_rewrite, slot_gain_t, page_periods, page_gain): see SWITCHES and model
                      spec v3.1 section 8; only the defaults are implemented

    CA1 fields layer (memory = "fields", v3.4; model.ca1_fields, model spec v3.4 section 4). One CA1 cell per CA3 cell
    (ModelConfig.ca1_cells = ca3_cells); it needs mec = "phasor" and ca3_code = "lattice". It reads slot_beta_h,
    slot_tau_h, slot_beta_x, slot_tau_x, slot_tau_write (same meaning and values as v3.3), blank_to_pfc and heading;
    n_a, slot_key_nnz, slot_jump_gain_h and the slot_* switches are not used:
    field_readout:    how the raw readout of strength s = |W h / |h|| is passed on, b = f(s): "logistic" (default),
                      sigmoid(slot_beta_h (s - slot_tau_h)) | "divisive", min(1, (1 + c) s / (s + c)) with
                      c = field_div_const (s / (s + c) with field_div_norm False) | "raw", min(s, 1). The two
                      alternatives are controls of check E; their formulas are the agent's (the spec names them only)
    field_div_const, field_div_norm:  c and the scaling to b = 1 at s = 1 of "divisive"
    field_skip_eps:   a write whose error |x - W h / |h|| is at most this is skipped (the content is already there)
    jump_decode:      how a recalled CA1 pattern gets back to MEC: "centres" (default), fixed weights, each cell
                      projects the grid code at its field centre | "stored", the grid state is stored on CA1 -> MEC
                      synapses when a memory is created (v3.3's V_g; exact) | "ridge" is not implemented
    context, context_paths, context_code, context_query, field_conj_gain:  the context pathway (spec section 5),
                      v3.4-M1 / v3.5 ("gain" | "paths")
    content_query_gain, content_query_gain_beta:  environment-gain modulation of reverse-RLS content query (JUMP).
                      "off" (ModelConfig field default for non-v3.5 presets): unmodulated reverse-RLS (blends same-item
                      bindings across envs such as BEGIN/END); "prior" (PRESETS["v3.5"] default, beta = 30.0): weights
                      matched memory keys by exp(beta * rho_env) where rho_env = ||P_gamma k_m||_2 measures the key's
                      alignment with the current environment's CA1 gain vector, cleanly separating multi-env duplicates
                      while keeping unique cross-env carryover landmarks intact (unlike per-cell ca3_gate / ca3_pool);
                      "ca3_gate", "ca3_pool", "mult": ablation / biological-approximation controls
    pfc_write:        True: the GRU has a write-gate head (spec section 6). PFC's write itself (step 2b) acts whenever
                      a controller gives a write gate, as in v3.3
    lec_cue_relay:    Route only the embedded PFC cue through the LEC deep-to-superficial identity (v3.5.1).
    mec_target_relay: Route the decoded jump candidate through the MEC deep-to-superficial identity before fallback.

    Place-cell CA3 (ca3_code = "lattice", v3.2 spec section 3; needs mec = "phasor" and memory "slots" or "fields"):
    ca3_code:         "random" (v2.0, v3.1, default): dense Gaussian W_hg, quantile threshold | "lattice": cell i has a
                      field centre p_i, W_hg[i] = g(p_i) / n_waves and a constant threshold; n_h and phasor_active are
                      not used (the number of cells follows from the centre lattice: ModelConfig.ca3_cells)
    ca3_spacing, ca3_offset:  distance between neighbouring centres and the shift of the centre lattice in x and y
    ca3_margin:       the centre lattice extends this far past the square (v3.3: 4, one field radius; v3.2: 2)
    ca3_theta:        the constant threshold on g(p_i) . g / n_waves
    """

    mec: str = "onehot"
    periods: tuple[int, ...] = (3, 4, 5)
    dim: int = 2
    n_h: int = 400
    conn_prob: float = 0.6
    theta: float = 0.5
    mask: str = "vhash"
    n_s: int = 128
    n_items: int = 100
    beta_clean: float = 20.0
    beta_clean_bwd: float | None = None
    write_rule: str = "rls"
    rls_delta: float = 0.01
    write_grad: bool = False
    d_r: int = 16
    beta_wta: float = 30.0
    wta_scale: str = "module_mean_winner"
    dtype: str = "float64"
    lesion: str = "none"
    blank_tau: float | None = None
    n_z: int = 128
    d_read: int = 32
    noise_sigma: float = 0.05
    activity_cost: float = 1e-4
    tie_item_heads: bool = True
    head_beta: float = 1.0
    n_scale: float = 128.0
    phasor_periods: tuple[float, ...] = (8.0, 11.3, 16.0, 22.6, 32.0)
    phasor_side: int = 60
    phasor_active: float = 0.10
    phasor_ridge: float = 1e-4
    memory: str = "linear"
    n_a: int = 512
    slot_beta_h: float = 16.0
    slot_beta_x: float = 50.0
    slot_tau_h: float = 0.5
    slot_tau_x: float = 0.5
    slot_tau_write: float | None = None
    slot_jump_gain_h: float = 0.0
    slot_key_nnz: int = 24
    blank_to_pfc: bool = True
    heading: str = "landmark"
    slot_mismatch: str = "soft"
    slot_gain_source: str = "command"
    slot_gain_t: float = 0.0
    slot_key: str = "ca3"
    slot_alloc: str = "sequential"
    slot_full: str = "error"
    slot_stale: str = "keep"
    slot_jump_miss: str = "stay"
    slot_clean: bool = False
    exit1_source: str = "relay"
    exit1_norm: bool = False
    write_permit: str = "task"
    page: str = "off"
    page_periods: tuple[float, ...] = (2.0, 3.0, 5.0)
    page_gain: float = 1.0
    page_source: str = "task"
    clock: str = "off"
    clock_rewrite: str = "stamp"
    ca3_code: str = "random"
    ca3_spacing: float = 2.0
    ca3_offset: float = 0.25
    ca3_margin: float = 4.0
    ca3_theta: float = 0.72
    field_readout: str = "logistic"
    field_div_const: float = 0.5
    field_div_norm: bool = True
    field_skip_eps: float = 1e-6
    field_write: str = "delta"
    rls_novelty_tau: float = 0.15
    rls_ridge: float = 1e-10
    ca1_copies: int = 1
    context_gain_sd: float = 0.5
    item_cleanup: str = "off"
    cleanup_beta: float = 50.0
    content_query: str = "w_columns"
    content_query_gain: str = "off"
    content_query_gain_beta: float = 30.0
    blank_strict: bool = False
    blank_strict_beta: float = 50.0
    blank_strict_tau: float = 0.95
    jump_decode: str = "centres"
    context: str = "off"
    context_source: str = "task"
    context_paths: int = 1
    context_code: str = "onehot"
    context_query: str = "current"
    field_conj_gain: float = 0.0
    pfc_write: bool = False
    lec_cue_relay: bool = False
    mec_target_relay: bool = False

    def __post_init__(self):
        object.__setattr__(self, "periods", tuple(int(p) for p in self.periods))
        object.__setattr__(self, "phasor_periods", tuple(float(p) for p in self.phasor_periods))
        object.__setattr__(self, "page_periods", tuple(float(p) for p in self.page_periods))
        if self.mec not in MEC_KINDS:
            raise ValueError(f"unknown mec {self.mec!r}; expected one of {MEC_KINDS}")
        if self.memory not in MEMORY_KINDS:
            raise ValueError(f"unknown memory {self.memory!r}; expected one of {MEMORY_KINDS}")
        if self.ca3_code not in CA3_CODES:
            raise ValueError(f"unknown ca3_code {self.ca3_code!r}; expected one of {CA3_CODES}")
        if self.heading not in HEADING_KINDS:
            raise ValueError(f"unknown heading {self.heading!r}; expected one of {HEADING_KINDS}")
        for name, (implemented, specified) in SWITCHES.items():
            value = getattr(self, name)
            if value in implemented:
                continue
            if value in specified:
                raise ValueError(f"{name} = {value!r} is specified (model spec v3.1 - v3.4) but not implemented yet; "
                                 f"implemented: {implemented}")
            raise ValueError(f"unknown {name} {value!r}; expected one of {implemented + specified}")
        if self.slot_gain_t != 0:
            raise ValueError("slot_gain_t needs the clock, which is not implemented yet")
        if self.memory in CA1_LAYERS and self.mec != "phasor":
            raise ValueError(f"memory {self.memory!r} needs mec 'phasor' (the jump target is normalized pair by pair)")
        if self.ca3_code == "lattice" and (self.mec != "phasor" or self.memory not in CA1_LAYERS):
            raise ValueError("ca3_code 'lattice' needs mec 'phasor' and memory 'slots' or 'fields' (it has no W_gh "
                             "for the linear memory's jump)")
        if self.memory == "fields" and self.ca3_code != "lattice":
            raise ValueError("memory 'fields' needs ca3_code 'lattice' (one CA1 cell per place cell of CA3; the jump "
                             "goes back to MEC through the cells' field centres)")
        if self.field_readout not in FIELD_READOUTS:
            raise ValueError(f"unknown field_readout {self.field_readout!r}; expected one of {FIELD_READOUTS}")
        if self.field_write not in FIELD_WRITES:
            raise ValueError(f"unknown field_write {self.field_write!r}; expected one of {FIELD_WRITES}")
        if self.item_cleanup not in ITEM_CLEANUPS:
            raise ValueError(f"unknown item_cleanup {self.item_cleanup!r}; expected one of {ITEM_CLEANUPS}")
        if self.ca1_copies < 1:
            raise ValueError("need ca1_copies >= 1")
        if self.context_gain_sd < 0 or self.rls_ridge < 0 or self.cleanup_beta <= 0 or self.blank_strict_beta <= 0:
            raise ValueError("need context_gain_sd >= 0, rls_ridge >= 0, cleanup_beta > 0 and blank_strict_beta > 0")
        if not 0.0 <= self.rls_novelty_tau <= 1.0:
            raise ValueError(f"need 0 <= rls_novelty_tau <= 1, got {self.rls_novelty_tau}")
        if self.jump_decode == "stored_rls" and self.field_write != "rls":
            raise ValueError("jump_decode 'stored_rls' needs field_write 'rls'")
        if self.content_query == "reverse_rls" and self.field_write != "rls":
            raise ValueError("content_query 'reverse_rls' needs field_write 'rls'")
        if self.content_query_gain != "off" and self.content_query != "reverse_rls":
            raise ValueError("content_query_gain requires content_query 'reverse_rls'")
        if self.content_query_gain_beta <= 0:
            raise ValueError("need content_query_gain_beta > 0")
        if self.field_div_const <= 0 or self.field_skip_eps < 0:
            raise ValueError("need field_div_const > 0 and field_skip_eps >= 0")
        if self.field_conj_gain != 0:
            raise ValueError("field_conj_gain is specified (model spec v3.4 section 5.4) but not implemented yet")
        if self.context_paths < 1:
            raise ValueError("need context_paths >= 1")
        if self.context_source == "pfc" and (self.memory != "fields" or self.context not in ("gain", "paths")):
            raise ValueError("context_source 'pfc' needs memory 'fields' and context 'gain' or 'paths'")
        if self.pfc_write and self.memory not in CA1_LAYERS:
            raise ValueError("pfc_write requires memory 'slots' or 'fields'")
        if (self.lec_cue_relay or self.mec_target_relay) and self.memory != "fields":
            raise ValueError("EC relays require memory 'fields'")
        if self.n_a < 1 or self.slot_key_nnz < 0:
            raise ValueError("need n_a >= 1 and slot_key_nnz >= 0")
        if min(self.slot_beta_h, self.slot_beta_x) <= 0 or self.slot_jump_gain_h < 0:
            raise ValueError("need slot_beta_h, slot_beta_x > 0 and slot_jump_gain_h >= 0")
        if self.ca3_spacing <= 0 or self.ca3_margin < 0:
            raise ValueError("need ca3_spacing > 0 and ca3_margin >= 0")
        if not self.phasor_periods or min(self.phasor_periods) <= 0:
            raise ValueError(f"phasor_periods must be positive, got {self.phasor_periods}")
        if not 0 < self.phasor_active < 1 or self.phasor_ridge < 0 or self.phasor_side < 1:
            raise ValueError("need 0 < phasor_active < 1, phasor_ridge >= 0, phasor_side >= 1")
        if self.dim != 2:
            raise ValueError(f"the v1.1 MEC is 2D, got dim {self.dim}")
        if self.write_rule not in WRITE_RULES:
            raise ValueError(f"unknown write_rule {self.write_rule!r}; expected one of {WRITE_RULES}")
        if self.wta_scale not in WTA_SCALES:
            raise ValueError(f"unknown wta_scale {self.wta_scale!r}; expected one of {WTA_SCALES}")
        if self.dtype not in DTYPES:
            raise ValueError(f"unknown dtype {self.dtype!r}; expected one of {tuple(DTYPES)}")
        if self.lesion not in LESIONS:
            raise ValueError(f"unknown lesion {self.lesion!r}; expected one of {LESIONS}")
        if self.beta_clean_bwd is not None and self.beta_clean_bwd <= 0:
            raise ValueError(f"beta_clean_bwd must be > 0 or None, got {self.beta_clean_bwd}")
        if self.blank_tau is not None and (self.write_rule != "rls" or self.blank_tau <= 0):
            raise ValueError("blank_tau needs write_rule 'rls' and a value > 0 (or None)")
        if self.noise_sigma < 0 or self.activity_cost < 0:
            raise ValueError("noise_sigma and activity_cost must be >= 0")

    @property
    def n_vocab(self) -> int:
        """Rows of E: the objects plus BEGIN, END, FLOOR."""
        return self.n_items + 3

    @property
    def torch_dtype(self) -> torch.dtype:
        return DTYPES[self.dtype]

    @property
    def ca3_cells(self) -> int:
        """N_h: n_h for the random code; for the lattice code the number of field centres (1156 for v3.3's defaults,
        1024 for v3.2's), which follows from ca3_spacing, ca3_offset, ca3_margin and phasor_side."""
        if self.ca3_code != "lattice":
            return self.n_h
        return len(lattice_axis(self.ca3_spacing, self.ca3_offset, self.ca3_margin, self.phasor_side)) ** 2

    @property
    def has_ca1_layer(self) -> bool:
        """The memory is a layer of CA1 cells ("slots" or "fields"): PFC reads the blank signal and the headings."""
        return self.memory in CA1_LAYERS

    @property
    def ca1_cells(self) -> int:
        """N_a: n_a for the slot layer; for the fields layer ca1_copies per CA3 cell. 0 without CA1 cells."""
        if self.memory == "fields":
            return self.ca3_cells * self.ca1_copies
        return self.n_a if self.memory == "slots" else 0

    @property
    def tau_write(self) -> float:
        """Position threshold of a slot write, and the strength below which a fields write creates a memory:
        slot_tau_write, or slot_tau_h when it is None."""
        return self.slot_tau_h if self.slot_tau_write is None else self.slot_tau_write

    @property
    def n_hpc_scalars(self) -> int:
        """Numbers PFC reads from CA1 besides x_rec and r: the mismatch n; with a layer of CA1 cells (memory "slots"
        or "fields") also the blank signal a_0 (blank_to_pfc), the headings (heading "landmark", 4 numbers), and
        optionally the strict blank signal a_0^strict (blank_strict)."""
        if not self.has_ca1_layer:
            return 1
        return 1 + int(self.blank_to_pfc) + int(self.blank_strict) + (4 if self.heading == "landmark" else 0)

    def replace(self, **changes) -> ModelConfig:
        return dataclasses.replace(self, **changes)


def preset_config(name: str, **changes) -> ModelConfig:
    """Return a named model preset with optional overrides."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    return ModelConfig(**{**PRESETS[name], **changes})


def model_config_from_dict(data: dict, source: str = "config") -> ModelConfig:
    """Build a ModelConfig from a dict. Keys starting with '_' (comments) are ignored."""
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    kwargs = {k: v for k, v in data.items() if not k.startswith("_")}
    unknown = set(kwargs) - fields
    if unknown:
        raise ValueError(f"unknown model config keys in {source}: {sorted(unknown)}")
    return ModelConfig(**kwargs)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
