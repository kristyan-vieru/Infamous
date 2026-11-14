#!/usr/bin/env python3
"""Optimal A* solver for The Braided River Run."""

from __future__ import annotations

import heapq
import os
import sys
from typing import Dict, List, Optional, Tuple

from environment import (
    FORD,
    SWAMP,
    WALL,
    WATER,
    Valley,
    is_bridge,
    load_map,
    simulate,
)


def solve(valley: Valley) -> str:
    """Find the minimum-time valid action sequence from start to goal."""
    H, W = valley.height, valley.width
    sr, sc = valley.start
    gr, gc = valley.goal
    period = valley.tide_period
    tide_low = valley.tide_low

    # Map bridge letters ('A'..'Z') to bit indices
    bridges = sorted(valley.bridges)
    bridge_bit: Dict[str, int] = {b: 1 << i for i, b in enumerate(bridges)}

    init_mask = 0
    for b in valley.initial_open:
        init_mask |= bridge_bit[b]

    # Precompute cell properties for fast inner-loop lookup
    # Cell types: 0 = blocked, 1 = normal/winch, 2 = ford, 3 = bridge
    cell_type = [[0] * W for _ in range(H)]
    cell_bridge_mask = [[0] * W for _ in range(H)]
    cell_winch_mask = [[0] * W for _ in range(H)]

    for r in range(H):
        for c in range(W):
            ch = valley.cell(r, c)
            if ch in (WALL, WATER):
                cell_type[r][c] = 0
            elif ch == FORD:
                cell_type[r][c] = 2
            elif is_bridge(ch):
                cell_type[r][c] = 3
                cell_bridge_mask[r][c] = bridge_bit[ch]
            else:
                cell_type[r][c] = 1
                if ch in valley.winches:
                    wmask = 0
                    for b in valley.winches[ch]:
                        wmask |= bridge_bit[b]
                    cell_winch_mask[r][c] = wmask

    # Precompute valid neighbors and their exact step durations: (action_idx, nr, nc, cost)
    # Actions: 0='U', 1='D', 2='L', 3='R', 4='W'
    ACTION_CHARS = ("U", "D", "L", "R", "W")
    DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
    neighbors: List[List[List[Tuple[int, int, int, int]]]] = [
        [[] for _ in range(W)] for _ in range(H)
    ]

    for r in range(H):
        for c in range(W):
            if cell_type[r][c] == 0:
                continue
            h_curr = valley.heights[r][c]
            for act_idx, (dr, dc) in enumerate(DIRS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and cell_type[nr][nc] != 0:
                    base = valley.swamp_cost if valley.cell(nr, nc) == SWAMP else 1
                    climb = valley.heights[nr][nc] - h_curr
                    cost = base + (valley.climb_cost * climb if climb > 0 else 0)
                    neighbors[r][c].append((act_idx, nr, nc, cost))
            # Wait action ('W') is always an option on passable cells
            neighbors[r][c].append((4, r, c, 1))

    # A* Search
    # State key: (r, c, tide_phase, bridge_mask)
    start_state = (sr, sc, 0, init_mask)
    dist: Dict[Tuple[int, int, int, int], int] = {start_state: 0}
    parent: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], int]] = {}

    h0 = abs(sr - gr) + abs(sc - gc)
    # Heap entries: (f_score, g_score, r, c, phase, mask)
    pq: List[Tuple[int, int, int, int, int, int]] = [(h0, 0, sr, sc, 0, init_mask)]

    goal_state: Optional[Tuple[int, int, int, int]] = None

    while pq:
        f, g, r, c, phase, mask = heapq.heappop(pq)
        state = (r, c, phase, mask)

        if g > dist.get(state, 10**9):
            continue

        if r == gr and c == gc:
            goal_state = state
            break

        for act_idx, nr, nc, cost in neighbors[r][c]:
            ng = g + cost
            nphase = ng % period
            ctype = cell_type[nr][nc]

            if ctype == 2:  # Ford: requires low tide at arrival time
                if nphase >= tide_low:
                    continue
                nmask = mask
            elif ctype == 3:  # Bridge: requires bridge to be down
                if not (mask & cell_bridge_mask[nr][nc]):
                    continue
                nmask = mask
            else:
                # Toggle winches ONLY when moving onto a new cell (not waiting)
                if act_idx != 4:
                    nmask = mask ^ cell_winch_mask[nr][nc]
                else:
                    nmask = mask

            nstate = (nr, nc, nphase, nmask)
            if ng < dist.get(nstate, 10**9):
                dist[nstate] = ng
                parent[nstate] = (state, act_idx)
                nh = abs(nr - gr) + abs(nc - gc)
                heapq.heappush(pq, (ng + nh, ng, nr, nc, nphase, nmask))

    if goal_state is None:
        raise RuntimeError("No valid path found from start to goal.")

    # Reconstruct route
    actions: List[str] = []
    curr = goal_state
    while curr in parent:
        prev, act_idx = parent[curr]
        actions.append(ACTION_CHARS[act_idx])
        curr = prev
    actions.reverse()
    return "".join(actions)


def main() -> int:
    map_file = "test-input.txt"
    out_file = "solution.txt"

    if not os.path.isfile(map_file):
        here = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(here, map_file)
        if os.path.isfile(candidate):
            map_file = candidate

    valley = load_map(map_file)
    route = solve(valley)

    # Verify solution using the official simulator before writing
    trace = simulate(valley, route)
    minutes = trace[-1][0]
    print(f"Solved {map_file}: {minutes} minutes ({len(route)} actions)")

    with open(out_file, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(route + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())