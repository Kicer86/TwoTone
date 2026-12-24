"""Experimental M1 measurements only. No matcher or mux decisions live here."""

import numpy as np


def calibrate(aligned: list[int], negatives: list[int]) -> dict[str, float] | None:
    """Fit on supported calibration pairs only. Reserve the nearest negative as a veto."""
    if len(aligned) < 3 or not negatives:
        return None
    median = float(np.median(aligned))
    cap = min(negatives) - 1
    if median > cap:
        return None
    current = median + 2 * float(np.std(aligned))
    mad = median + 2 * 1.4826 * float(np.median(np.abs(np.asarray(aligned) - median)))
    return {"current": current, "mad": mad, "capped": min(cap, mad), "negative_limit": cap}


def rank(scores: list[int | None], expected: int, clip_size: int | None = None) -> str:
    if scores[expected] is None:
        return "unsupported"
    best = min(value for value in scores if value is not None)
    if scores.count(best) > 1:
        return "tie"
    winner = scores.index(best)
    if clip_size and winner // clip_size != expected // clip_size:
        return "other"
    delta = abs(winner - expected)
    return "correct" if delta == 0 else "adjacent" if delta == 1 else "other"


def sequence_scores(matrix: list[list[int | None]], count: int) -> list[list[int | None]]:
    """Fixed-rate control. Sum three consecutive scores only within one fixture shot."""
    starts = [i for i in range(len(matrix)) if i % count < count - 2]

    def distance(i: int, j: int) -> int | None:
        total = 0
        for offset in range(3):
            value = matrix[i + offset][j + offset]
            if value is None:
                return None
            total += value
        return total

    return [[distance(i, j) for j in starts] for i in starts]
