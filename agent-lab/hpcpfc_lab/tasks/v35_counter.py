"""Finite binary tapes. Symbols 0 and 1 are item IDs, in physical LSB-first order."""

import numpy as np


def integer_tape(number, bits, begin, end):
    """Encode an integer independently of the counter transition table."""
    if bits < 1 or not 0 <= number < 2 ** bits:
        raise ValueError("number must fit in the requested tape width")
    digits = [int(c) for c in format(number, f"0{bits}b")[::-1]]
    return np.array([begin, *digits, end], dtype=np.int64)


def straight_path(origin, bits, gap):
    offsets = np.arange(bits + 2) * gap
    return np.asarray(origin) + np.stack((offsets, np.zeros_like(offsets)), axis=-1)
