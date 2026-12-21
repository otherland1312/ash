"""Hand-written baseline navigator: BFS on the on-screen walkable grid.

The game only shows a 9 x 10 window of 16x16 tiles (player at [4, 4]). Each
step: BFS over walkable cells in that window, pick the reachable cell that
scores best (closest to the goal direction, fewest previous visits), take the
first step of the path towards it. This is the "Claude + path search" baseline
navigator from the handover, minus Claude.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from .emu import GameBoy

PLAYER = (4, 4)
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}  # (drow, dcol)
REPEL_STEPS = 0xD0DB  # wRepelRemainingSteps


def bfs(grid: np.ndarray, start=PLAYER) -> dict[tuple[int, int], str]:
    """Map each reachable cell to the first move on a shortest path to it."""
    first: dict[tuple[int, int], str] = {start: ""}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for move, (dr, dc) in MOVES.items():
            n = (r + dr, c + dc)
            if 0 <= n[0] < grid.shape[0] and 0 <= n[1] < grid.shape[1] and grid[n] and n not in first:
                first[n] = first[(r, c)] or move
                q.append(n)
    return first


def walk(
    gb: GameBoy,
    score: Callable[[int, int, int], float],
    done: Callable[[GameBoy], bool],
    max_steps: int = 400,
    repel: bool = True,
) -> tuple[bool, int]:
    """Greedy-BFS walk. `score(map_id, x, y)` is lower = better (global coords).

    Returns (reached, steps)."""
    visits: dict[tuple[int, int, int], int] = {}
    for step in range(max_steps):
        if done(gb):
            return True, step
        s = gb.state()
        if s.text_open:
            gb.step("b")
            continue
        if repel:
            gb.pyboy.memory[REPEL_STEPS] = 0xFF
        visits[s.pos] = visits.get(s.pos, 0) + 1
        reach = bfs(gb.walkable())
        best, best_move = None, None
        for (r, c), move in reach.items():
            if not move:
                continue
            x, y = s.x + c - PLAYER[1], s.y + r - PLAYER[0]
            v = score(s.map_id, x, y) + 2.0 * visits.get((s.map_id, x, y), 0)
            if best is None or v < best:
                best, best_move = v, move
        gb.step(best_move or np.random.choice(list(MOVES)))
    return done(gb), max_steps
