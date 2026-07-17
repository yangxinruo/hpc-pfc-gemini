"""No-training ceiling for the k-hop loop (level 2A, PLAN.md step 3). THE 命门.

This is the level-2 analogue of scripts/sanity_check.py: run the retrieval loop
with NO learned parameters, so any accuracy comes purely from the memory +
attention + feedback maths, and any *failure* is a construction/indexing bug, not
a training bug. Get this table before writing a line of training code -- it is
the ceiling every trained number is measured against, and it is falsifiable now.

The oracle loop, per step t (no learned W_q, no MLP):

    q_t      = e_t                         # current node embedding IS the query
    r_t, a_t = attend(q_t, keys, values)   # the same attend() the model will use
    selected = succ_half(r_t) if succ else pred_half(r_t)   # rule picks the half
    logits_t = selected @ E.T              # decode; answer = logits_{k-1}
    e_{t+1}  = Phi(selected, logits_t)      # feedback map

Feedback maps (the level's first-class axis; see level2_arch / PLAN.md):

    perfect : e_{t+1} = E[z_{t+1}]                 # oracle cheat -- checks indexing only
    raw     : e_{t+1} = selected                    # F0-like: feed the retrieved vector back
    soft    : e_{t+1} = softmax(logits_t / tau) @ E # F1: vocabulary projection
    hard    : e_{t+1} = E[argmax logits_t]          # F2: snap to the nearest embedding

Prediction to check by eye:
  * `perfect` is ~100% for every k and d -- it only exercises the loop indexing.
  * `hard` decays roughly as (single-hop fidelity)^k: one wrong snap derails the
    rest of the chain. Flat at large d (fidelity ~1), steep at small d.
  * `raw`/`soft` feed an off-manifold vector back; whether the drift stays inside
    the content-matching basin is the empirical question this table answers.

Run: `.venv/bin/python -m scripts.sanity_check_k`
"""

import torch

from src.memory import attend, make_memory, split_value
from src.task import RULE_SUCC, make_rng
from src.task_k import make_batch_k

# --- Config: everything that defines the sweep lives here. ---
N = 20
L = 10
B = 4000
SEED = 0
K_TABLE = (1, 2, 3, 4, 5, 6)            # rows of the main table
D_MAIN = 32                             # d for the feedback-comparison table
D_SWEEP = (8, 16, 32, 64)               # capacity sweep
FEEDBACKS = ("perfect", "raw", "soft", "hard")
TAU = 1.0                               # soft-projection temperature


@torch.no_grad()
def oracle_rollout(N, L, d, k, feedback, tau, B, seed):
    """Run the untrained k-hop loop on a fixed-k batch.

    Returns (final_answer_accuracy, mean_attention_peak_alignment). The peak
    alignment is the fraction of (trial, step) pairs whose attention argmax lands
    on pos(z_t) -- it decays too once the fed-back query drifts off the manifold.
    """
    gen = make_rng(seed)
    E = torch.randn(N, d, generator=gen)
    batch = make_batch_k(N, L, B, gen, k=k)
    keys, values = make_memory(batch.sequences, E)          # [B,L,d], [B,L,2d]

    sign = torch.where(batch.rules == RULE_SUCC, 1, -1)     # [B]
    is_succ = (batch.rules == RULE_SUCC).unsqueeze(-1)      # [B,1]

    e = E[batch.hop_items[:, 0]]                            # [B,d] = E[z_0]
    peak_hits = []
    logits = None
    for t in range(k):
        r, a = attend(e, keys, values)                     # [B,2d], [B,L]
        pred_half, succ_half = split_value(r)              # [B,d], [B,d]
        selected = torch.where(is_succ, succ_half, pred_half)
        logits = selected @ E.T                            # [B,N]

        target_pos = batch.item_pos + sign * t             # pos(z_t)
        peak_hits.append((a.argmax(-1) == target_pos).float())

        if t < k - 1:                                      # produce e_{t+1}
            if feedback == "perfect":
                e = E[batch.hop_items[:, t + 1]]
            elif feedback == "raw":
                e = selected
            elif feedback == "soft":
                e = torch.softmax(logits / tau, dim=-1) @ E
            elif feedback == "hard":
                e = E[logits.argmax(-1)]
            else:
                raise ValueError(f"unknown feedback: {feedback!r}")

    acc = (logits.argmax(-1) == batch.answers).float().mean().item()
    peak = torch.stack(peak_hits).mean().item()
    return acc, peak


def main() -> int:
    print(f"N={N}  L={L}  trials={B}  seed={SEED}   (nothing is trained)")
    print(f"chance level = 1/N = {1 / N:.1%}   tau(soft)={TAU}\n")

    # --- Table A: feedback comparison at d = D_MAIN ---
    print(f"[A] final-answer accuracy by k and feedback map   (d={D_MAIN})")
    print("      k " + "".join(f"{fb:>12s}" for fb in FEEDBACKS))
    perfect_col = []
    for k in K_TABLE:
        cells = []
        for fb in FEEDBACKS:
            acc, _ = oracle_rollout(N, L, D_MAIN, k, fb, TAU, B, SEED)
            cells.append(acc)
            if fb == "perfect":
                perfect_col.append(acc)
        print(f"    {k:3d}   " + "".join(f"{c:11.4%} " for c in cells))

    # Attention peak alignment: shows the query drifting off z_t for soft feedback.
    print(f"\n[A'] mean attention-peak-on-z_t by k   (d={D_MAIN}, perfect vs raw)")
    print("      k   " + f"{'perfect':>12s}{'raw':>12s}")
    for k in K_TABLE:
        _, pk_perfect = oracle_rollout(N, L, D_MAIN, k, "perfect", TAU, B, SEED)
        _, pk_raw = oracle_rollout(N, L, D_MAIN, k, "raw", TAU, B, SEED)
        print(f"    {k:3d}   {pk_perfect:11.4%} {pk_raw:11.4%}")

    # --- Table B: capacity sweep, decay ∝ per-hop fidelity ---
    for fb in ("hard", "raw"):
        print(f"\n[B] final-answer accuracy(d, k) for feedback='{fb}'  "
              f"(decay steepens as d shrinks)")
        print("      d " + "".join(f"{'k=' + str(k):>10s}" for k in K_TABLE))
        for d in D_SWEEP:
            cells = [oracle_rollout(N, L, d, k, fb, TAU, B, SEED)[0] for k in K_TABLE]
            print(f"    {d:3d}   " + "".join(f"{c:9.3%} " for c in cells))

    # --- PASS gate: the perfect column must be ~100% (loop indexing is correct) ---
    ok = all(p > 0.999 for p in perfect_col)
    print()
    if ok:
        print("PASS -- perfect-feedback column is ~100% for all k: the loop indexing is "
              "correct.\n         The raw/soft/hard decay is the level-2 ceiling; read it, "
              "then train.")
    else:
        print(f"FAIL -- perfect-feedback column dropped below 100% ({perfect_col}). "
              "The loop indexing is wrong; fix before doing anything else.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
