# =============================================================================
# CO2: Implement and analyze graph/state-space search algorithms
# Project: Warehouse Robot Task Scheduler
# Topic: BFS, DFS, A* (with heuristic) for path planning in the warehouse grid
# =============================================================================
# CO2 requires us to:
# - Implement BFS, DFS, and A* search on the warehouse grid
# - Design admissible heuristics (Manhattan distance)
# - Empirically compare time/space trade-offs
# =============================================================================

import heapq                  # For A* priority queue
import time                   # For empirical timing comparisons
from collections import deque # For BFS queue

# ── Warehouse grid (shared across CO files) ───────────────────────────────────
# 0 = passable cell, 1 = obstacle
GRID = [
    [0, 0, 1, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
]
ROWS, COLS = len(GRID), len(GRID[0])

# ── Get valid neighbours (up/down/left/right, no obstacles) ──────────────────
def get_neighbours(pos: tuple) -> list:
    """
    Return all passable neighbours of 'pos' on the warehouse grid.
    Moves: up, down, left, right (no diagonals).
    """
    r, c = pos
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # N, S, W, E
    neighbours = []
    for dr, dc in directions:
        nr, nc = r + dr, c + dc
        # Stay in bounds and avoid obstacles
        if 0 <= nr < ROWS and 0 <= nc < COLS and GRID[nr][nc] == 0:
            neighbours.append((nr, nc))
    return neighbours

# ── Heuristic: Manhattan distance (admissible for grid with no diagonals) ────
def manhattan(a: tuple, b: tuple) -> int:
    """
    Manhattan distance between cells a and b.
    Admissible because each step costs 1 and we never over-estimate.
    Consistent because h(n) ≤ cost(n,n') + h(n') for any neighbour n'.
    """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# ── Reconstruct path from 'came_from' dict ───────────────────────────────────
def reconstruct_path(came_from: dict, start: tuple, goal: tuple) -> list:
    """Walk backwards through the parent-pointer dict to build the path."""
    path = []
    node = goal
    while node != start:
        path.append(node)
        node = came_from[node]
    path.append(start)
    path.reverse()
    return path

# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 1 – BFS (Breadth-First Search)
# Guarantees shortest path (fewest hops) on an unweighted grid.
# Space: O(V)  |  Time: O(V + E)
# ─────────────────────────────────────────────────────────────────────────────
def bfs(start: tuple, goal: tuple):
    """
    BFS explores level by level.
    Optimal on unweighted grids (all edges cost 1).
    Returns (path, nodes_expanded).
    """
    frontier = deque([start])          # FIFO queue
    came_from = {start: None}          # parent pointers
    nodes_expanded = 0

    while frontier:
        current = frontier.popleft()
        nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes_expanded

        for neighbour in get_neighbours(current):
            if neighbour not in came_from:   # Not yet visited
                came_from[neighbour] = current
                frontier.append(neighbour)

    return None, nodes_expanded   # No path found


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 2 – DFS (Depth-First Search)
# Used by the backtracking scheduler; may not find shortest path.
# Space: O(depth)  |  Time: O(V + E) worst case
# ─────────────────────────────────────────────────────────────────────────────
def dfs(start: tuple, goal: tuple):
    """
    DFS dives deep before backtracking.
    NOT guaranteed to be optimal; may find a longer path.
    Used by the backtracking schedule search in CO3.
    Returns (path, nodes_expanded).
    """
    stack = [(start, [start])]         # (current_node, path_so_far)
    visited = set()
    nodes_expanded = 0

    while stack:
        current, path = stack.pop()    # LIFO: go deep first

        if current in visited:
            continue
        visited.add(current)
        nodes_expanded += 1

        if current == goal:
            return path, nodes_expanded

        for neighbour in get_neighbours(current):
            if neighbour not in visited:
                stack.append((neighbour, path + [neighbour]))

    return None, nodes_expanded


# ─────────────────────────────────────────────────────────────────────────────
# Algorithm 3 – A* Search
# Optimal and complete; uses f(n) = g(n) + h(n)
# g(n) = cost from start, h(n) = Manhattan heuristic
# ─────────────────────────────────────────────────────────────────────────────
def astar(start: tuple, goal: tuple):
    """
    A* expands the node with lowest f = g + h first.
    Optimal when heuristic is admissible (Manhattan distance qualifies).
    Returns (path, nodes_expanded).
    """
    # Priority queue entries: (f_score, g_score, node)
    open_set = [(manhattan(start, goal), 0, start)]
    came_from = {}
    g_score = {start: 0}              # Actual cost from start to node
    nodes_expanded = 0

    while open_set:
        f, g, current = heapq.heappop(open_set)
        nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes_expanded

        for neighbour in get_neighbours(current):
            tentative_g = g + 1       # Each step costs 1

            if tentative_g < g_score.get(neighbour, float('inf')):
                # Found a better path to neighbour
                g_score[neighbour]   = tentative_g
                came_from[neighbour] = current
                f_score = tentative_g + manhattan(neighbour, goal)
                heapq.heappush(open_set, (f_score, tentative_g, neighbour))

    return None, nodes_expanded


# ─────────────────────────────────────────────────────────────────────────────
# Greedy Best-First Search (uses only heuristic, ignores path cost)
# Fast but NOT guaranteed to be optimal
# ─────────────────────────────────────────────────────────────────────────────
def greedy(start: tuple, goal: tuple):
    """
    Greedy Best-First expands node with smallest h(n).
    Fast but may not find the shortest path.
    """
    open_set = [(manhattan(start, goal), start)]
    came_from = {start: None}
    nodes_expanded = 0

    while open_set:
        _, current = heapq.heappop(open_set)
        nodes_expanded += 1

        if current == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, nodes_expanded

        for neighbour in get_neighbours(current):
            if neighbour not in came_from:
                came_from[neighbour] = current
                heapq.heappush(open_set, (manhattan(neighbour, goal), neighbour))

    return None, nodes_expanded


# ── Empirical comparison runner ───────────────────────────────────────────────
def compare_algorithms(start: tuple, goal: tuple):
    """
    Run all four algorithms on the same start→goal pair,
    print path, path length, nodes expanded, and wall-clock time.
    """
    algorithms = {
        'BFS'    : bfs,
        'DFS'    : dfs,
        'A*'     : astar,
        'Greedy' : greedy,
    }

    print(f"\n{'Algorithm':<10} {'Path Len':>9} {'Nodes Expanded':>16} {'Time (µs)':>11}")
    print("-" * 50)

    for name, algo in algorithms.items():
        t0 = time.perf_counter()
        path, expanded = algo(start, goal)
        t1 = time.perf_counter()
        elapsed_us = (t1 - t0) * 1_000_000

        length = len(path) if path else -1
        print(f"{name:<10} {length:>9} {expanded:>16} {elapsed_us:>11.2f}")

    print()
    # Show A* path visually
    path, _ = astar(start, goal)
    if path:
        print(f"A* path from {start} to {goal}: {path}")
        _visualise_path(path, start, goal)


def _visualise_path(path: list, start: tuple, goal: tuple):
    """Print a simple ASCII visualisation of the A* path on the grid."""
    path_set = set(path)
    print("\nGrid (S=start, G=goal, *=path, #=obstacle):")
    for r in range(ROWS):
        row_str = ''
        for c in range(COLS):
            cell = (r, c)
            if cell == start:
                row_str += 'S '
            elif cell == goal:
                row_str += 'G '
            elif GRID[r][c] == 1:
                row_str += '# '
            elif cell in path_set:
                row_str += '* '
            else:
                row_str += '. '
        print(" ", row_str)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("CO2 – Graph/State-Space Search Algorithms")
    print("=" * 60)

    # Test case 1: Robot R1 navigating from top-left to bottom-right
    print("\n[Test 1] R1: (0,0) → (4,4)")
    compare_algorithms(start=(0, 0), goal=(4, 4))

    # Test case 2: Short delivery across the middle
    print("[Test 2] R2: (2,2) → (0,4)")
    compare_algorithms(start=(2, 2), goal=(0, 4))