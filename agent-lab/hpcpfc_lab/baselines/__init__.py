"""Generic memory baselines without HPC for the v3.x route tasks (direction 3 of 2026-11-18, "comparison training").

Networks that see only what the world gives (the task token, the object seen, the real move) and learn the answers of
the six route tasks of v3-M3 (A1, A2, A3, A5, B0, B2) from scratch, on the episodes of the main network and of
"PFC alone", so that the three can be compared episode by episode. Plan agreed with the user 2026-11-18:

    flexibility axis    longer routes: trained on L <= 8, tested up to L = 24
    baselines           a causal Transformer (two position codes: sinusoidal, rotary) and a DNC
    resources           matched on trainable parameters (about 130 thousand, the main network's PFC; and about 1
                        million, PFC alone's 512 units); the DNC gets as many memory slots as CA1 has cells (16, and 32
                        for the longer routes), 128 numbers each
    inputs              the raw per-step input (inputs.py)

Modules: inputs (encoding, answer head, loss), transformer, dnc, train (configuration, training loop, evaluation).
"""
