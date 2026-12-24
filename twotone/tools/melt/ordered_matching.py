"""Sparse, monotone image correspondences before any global time fit."""

from dataclasses import dataclass
from itertools import chain
from typing import NamedTuple

Pair = tuple[int, int]
Run = tuple[Pair, ...]


class Candidate(NamedTuple):
    left: int
    right: int
    distance: int


class Discovery(NamedTuple):
    runs: tuple[Run, ...] = ()
    alternative: Run = ()

    @property
    def pairs(self) -> list[Pair]:
        return list(chain.from_iterable(self.runs))


@dataclass(slots=True)
class _Path:
    pair: Pair
    score: float
    rate: float | None
    previous: "_Path | None" = None

    def runs(self) -> tuple[Run, ...]:
        groups: list[Run] = []
        run = []
        node: _Path | None = self
        while node:
            run.append(node.pair)
            if node.rate is None:
                groups.append(tuple(reversed(run)))
                run = []
            node = node.previous
        return tuple(reversed(groups))


def discover(candidates: list[Candidate]) -> Discovery:
    """Keep the two best prefixes per vertex. Leading and trailing skips are free.

    Score in units of one supported picture. An edit costs more than a
    single perfect picture can earn, but two coherent pictures can pay for
    it. Cap extension costs so even a long intermission can be crossed.
    """
    left = {t: i for i, t in enumerate(sorted({c.left for c in candidates}))}
    right = {t: i for i, t in enumerate(sorted({c.right for c in candidates}))}
    paths: list[_Path] = []
    # Fenwick tree for the best older prefix strictly before a given
    # right timestamp. A burst of competing matches cannot evict it.
    older: dict[int, _Path] = {}
    for l, r, distance in sorted(candidates):
        reward = 2 - distance / 128
        best = [_Path((l, r), reward, None)]
        # Bound predecessor work even on feature films with thousands of cuts.
        predecessors = paths[-256:]
        index = right[r]
        while index:
            if index in older:
                predecessors.append(older[index])
            index -= index & -index
        for prev in predecessors:
            a, b = prev.pair
            dx, dy = l - a, r - b
            if min(dx, dy) <= 0:
                continue
            skipped = left[l] - left[a] + right[r] - right[b] - 2
            penalty = min(0.6, 0.2 + 0.04 * skipped) if skipped else 0
            rate = dy / dx
            # Allow sampling jitter. A changed local rate is
            # a possible run boundary, never proof of a new playback speed.
            error = abs(dy - (prev.rate or 1) * dx)
            tolerance = 100 + (0.05 if prev.rate else 0.35) * max(dx, dy)
            coherent = error <= tolerance
            bonus = 1 - error / tolerance if coherent else -2.1
            score = prev.score + reward + bonus - penalty
            if len(best) < 2 or score > best[-1].score:
                best.append(_Path((l, r), score, rate if coherent else None, prev))
                best.sort(key=lambda path: -path.score)
                del best[2:]
        for path in best:
            if len(paths) >= 256:
                expired = paths[-256]
                index = right[expired.pair[1]] + 1
                while index <= len(right):
                    if index not in older or expired.score > older[index].score:
                        older[index] = expired
                    index += index & -index
            paths.append(path)

    if not paths:
        return Discovery()
    # A newly opened run needs a second supporting image to count.
    paths = [p for p in paths if p.rate is not None or p.previous is None]
    paths.sort(key=lambda path: -path.score)
    winner = paths[0]
    runs = winner.runs()
    if len(paths) > 1 and winner.score - paths[1].score <= 0.5:
        return Discovery(runs, tuple(chain.from_iterable(paths[1].runs())))
    return Discovery(runs)
