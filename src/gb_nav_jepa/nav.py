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


def explore(
    gb: GameBoy,
    score: Callable[[int, int, int], float] | None,
    done: Callable[[GameBoy], bool],
    max_steps: int = 3000,
    repel: bool = True,
    debug: bool = False,
) -> tuple[bool, int]:
    """Frontier exploration for mazes (setup tool, privileged like walk()).

    Remembers every tile seen on screen (per map, local coords). Target: the frontier tile
    (known walkable, next to an unseen tile) with the lowest `score`; walks there by BFS over
    the remembered tiles. Dead ends get fully seen, drop off the frontier, and are left behind.
    """
    known: dict[tuple[int, int, int], bool] = {}
    blocked: set[tuple[int, int, int]] = set()
    bumps: dict[tuple[int, int, int], int] = {}
    for step in range(max_steps):
        if done(gb):
            return True, step
        if gb.pyboy.memory[0xD730] & 0x20:  # input locked (e.g. just after a warp): wait
            gb.pyboy.tick(4, True, False)
            continue
        s = gb.state()
        if s.text_open:
            gb.step("b")
            continue
        if repel:
            gb.pyboy.memory[REPEL_STEPS] = 0xFF
        m, x0, y0 = s.pos
        grid = gb.walkable()
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                t = (m, x0 + c - PLAYER[1], y0 + r - PLAYER[0])
                known[t] = bool(grid[r, c]) and t not in blocked
        # BFS over remembered walkable tiles of this map
        first = {(x0, y0): ""}
        q = deque([(x0, y0)])
        while q:
            x, y = q.popleft()
            for move, (dr, dc) in MOVES.items():
                n = (x + dc, y + dr)
                if n not in first and known.get((m, *n), False):
                    first[n] = first[(x, y)] or move
                    q.append(n)

        def frontier(t):
            return any((m, t[0] + dc, t[1] + dr) not in known for dr, dc in MOVES.values())

        cands = [t for t in first if first[t] and frontier(t)] or [t for t in first if first[t]]
        if not cands:
            gb.step(np.random.choice(list(MOVES)))
            continue
        # score None: plain coverage, nearest frontier tile first (BFS order = path length)
        best = cands[0] if score is None else min(cands, key=lambda t: score(m, *t))
        move = first[best]
        if debug:
            print(f"  {s.pos} -> target {best} move {move} cands {len(cands)}")
        gb.step(move)
        if gb.state().pos == s.pos and not gb.state().text_open:  # bumped twice: that tile is not walkable
            dr, dc = MOVES[move]
            t = (m, x0 + dc, y0 + dr)
            bumps[t] = bumps.get(t, 0) + 1
            if bumps[t] >= 2:
                blocked.add(t)
    return done(gb), max_steps
