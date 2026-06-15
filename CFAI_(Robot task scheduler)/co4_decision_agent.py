# =============================================================================
# CO4: Design decision-making agents for sequential/adversarial settings
# Project: Warehouse Robot Task Scheduler
# Topic: Minimax + Alpha-Beta Pruning + Utility-Based Preference Logic
# =============================================================================
# CO4 requires us to:
# - Design a decision-making agent using minimax / alpha-beta pruning
# - Implement utility-based policy selection
# - Analyse performance and failure modes under bounded computation
# - Apply SOFT constraints (minimise travel distance, prefer high priority tasks)
# =============================================================================

import math

# ── Utility weights (preference logic) ───────────────────────────────────────
# These define the agent's "soft" preferences when choosing tasks.
# Higher weight = stronger preference for that criterion.
UTILITY_WEIGHTS = {
    'priority' : 10,    # Prefer high-priority tasks
    'deadline'  : 8,    # Prefer tasks with closer deadlines
    'distance'  : -5,   # Penalise longer travel distance (SOFT constraint)
    'battery'   : 3,    # Prefer robots with higher battery
}

# ── Priority numeric mapping ──────────────────────────────────────────────────
PRIORITY_SCORE = {'high': 3, 'medium': 2, 'low': 1}

# ── Manhattan distance helper ─────────────────────────────────────────────────
def manhattan(a: tuple, b: tuple) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ── Utility function: score a (robot, task) assignment ───────────────────────
def utility(robot_id: str, task_id: str,
            robots: dict, tasks: dict) -> float:
    """
    Compute utility of assigning a specific robot to a specific task.
    Combines priority, deadline urgency, travel distance, and battery.
    This drives the agent's preference logic (CO4: utility-based policy).
    """
    robot = robots[robot_id]
    task  = tasks[task_id]

    pri_score  = PRIORITY_SCORE.get(task['priority'], 1)
    # Deadline urgency: 100 - remaining time (closer deadline → higher urgency)
    deadline_urgency = max(0, 100 - task['deadline'])
    # Travel distance from robot's current location to task pickup
    dist = manhattan(robot['location'], task['pickup'])
    bat  = robot['battery']

    score = (
        UTILITY_WEIGHTS['priority'] * pri_score +
        UTILITY_WEIGHTS['deadline']  * deadline_urgency +
        UTILITY_WEIGHTS['distance']  * dist +
        UTILITY_WEIGHTS['battery']   * (bat / 100)
    )
    return round(score, 2)


# ── Game state for Minimax ────────────────────────────────────────────────────
# We model scheduling as a two-player game:
#   MAX player = Scheduler (tries to maximise total utility)
#   MIN player = Environment/Adversary (disrupts: congestion, battery drain)
#
# State = (remaining_tasks, robot_batteries, scheduler_utility_so_far)

class SchedulingGame:
    """
    Models the scheduling problem as an adversarial sequential game.
    - Scheduler (MAX) assigns tasks to robots to maximise utility.
    - Environment (MIN) drains battery or blocks paths to minimise utility.
    """

    def __init__(self, robots: dict, tasks: dict):
        # Copy data so we don't modify the originals
        self.robots = {r: dict(v) for r, v in robots.items()}
        self.tasks  = {t: dict(v) for t, v in tasks.items()}

    def get_scheduler_moves(self, remaining_tasks: list) -> list:
        """
        MAX player's moves: all possible (robot, task) assignments
        where the robot has enough battery (> 20%).
        """
        moves = []
        for robot_id, robot in self.robots.items():
            if robot['battery'] <= 20:
                continue   # Robot too low to act
            for task_id in remaining_tasks:
                moves.append((robot_id, task_id))
        return moves

    def get_adversary_moves(self) -> list:
        """
        MIN player's moves: the environment can drain any robot's battery by 15%
        or do nothing ('pass').
        """
        moves = [('drain', r) for r in self.robots] + [('pass', None)]
        return moves

    def apply_scheduler_move(self, robot_id: str, task_id: str) -> float:
        """Apply an assignment and return its utility score."""
        return utility(robot_id, task_id, self.robots, self.tasks)

    def apply_adversary_move(self, action: str, robot_id: str):
        """Apply an environment disruption (drain battery by 15%)."""
        if action == 'drain' and robot_id:
            self.robots[robot_id]['battery'] = max(
                0, self.robots[robot_id]['battery'] - 15)


# ── Minimax with Alpha-Beta Pruning ──────────────────────────────────────────
nodes_visited = 0   # Track tree size for performance analysis

def minimax(game: SchedulingGame, remaining_tasks: list,
            depth: int, alpha: float, beta: float,
            is_maximising: bool) -> float:
    """
    Minimax search with alpha-beta pruning.
    - MAX (scheduler) picks assignment with highest utility.
    - MIN (adversary/environment) picks action with lowest utility.
    - Alpha-beta prunes branches that cannot affect the final decision.
    - Depth limit bounds computation (CO4: bounded computation analysis).

    Returns the minimax utility value from this state.
    """
    global nodes_visited
    nodes_visited += 1

    # ── Terminal conditions ───────────────────────────────────────────────────
    if depth == 0 or not remaining_tasks:
        # Leaf node: evaluate using sum of utilities for remaining tasks
        total = sum(
            max(
                (utility(r, t, game.robots, game.tasks)
                 for r in game.robots if game.robots[r]['battery'] > 20),
                default=0
            )
            for t in remaining_tasks
        )
        return total

    if is_maximising:
        # ── MAX player: scheduler picks the best assignment ───────────────
        best_val = -math.inf
        for robot_id, task_id in game.get_scheduler_moves(remaining_tasks):
            u = game.apply_scheduler_move(robot_id, task_id)
            new_remaining = [t for t in remaining_tasks if t != task_id]

            # Recurse into MIN node
            val = u + minimax(game, new_remaining, depth - 1,
                              alpha, beta, False)
            best_val = max(best_val, val)
            alpha = max(alpha, best_val)

            # Alpha-Beta pruning: stop if MIN can already do worse for MAX
            if beta <= alpha:
                print(f"    [PRUNE] β={beta:.1f} ≤ α={alpha:.1f} → branch cut")
                break

        return best_val

    else:
        # ── MIN player: environment applies worst disruption ──────────────
        worst_val = math.inf
        for action, robot_id in game.get_adversary_moves():
            # Save battery level before adversary acts
            saved = game.robots[robot_id]['battery'] if robot_id else None
            game.apply_adversary_move(action, robot_id)

            val = minimax(game, remaining_tasks, depth - 1,
                          alpha, beta, True)
            worst_val = min(worst_val, val)
            beta = min(beta, worst_val)

            # Restore battery (undo adversary move)
            if robot_id and saved is not None:
                game.robots[robot_id]['battery'] = saved

            if beta <= alpha:
                print(f"    [PRUNE] β={beta:.1f} ≤ α={alpha:.1f} → branch cut")
                break

        return worst_val


# ── Greedy utility policy (baseline comparison) ──────────────────────────────
def greedy_utility_policy(robots: dict, tasks: dict) -> list:
    """
    Simple greedy: always assign the unassigned task with the highest utility
    to its best available robot.
    Serves as the non-adversarial baseline (CO4: compare policies).
    """
    assignment = []
    assigned_tasks = set()
    robot_loads = {r: 0 for r in robots}

    while len(assigned_tasks) < len(tasks):
        best_score  = -math.inf
        best_pair   = None

        for robot_id, robot in robots.items():
            if robot['battery'] <= 20 or robot_loads[robot_id] >= 2:
                continue
            for task_id in tasks:
                if task_id in assigned_tasks:
                    continue
                score = utility(robot_id, task_id, robots, tasks)
                if score > best_score:
                    best_score = score
                    best_pair  = (robot_id, task_id)

        if best_pair is None:
            print("  No more valid assignments possible (all robots low-battery/full).")
            break

        robot_id, task_id = best_pair
        assignment.append((robot_id, task_id, best_score))
        assigned_tasks.add(task_id)
        robot_loads[robot_id] += 1

    return assignment


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("CO4 – Adversarial Decision Making + Utility-Based Policy")
    print("=" * 60)

    ROBOTS = {
        'R1': {'battery': 100, 'location': (0, 0), 'max_load': 2},
        'R2': {'battery': 55,  'location': (2, 2), 'max_load': 2},
        'R3': {'battery': 15,  'location': (4, 4), 'max_load': 2},
    }
    TASKS = {
        'T1': {'pickup': (0, 1), 'dropoff': (3, 3), 'priority': 'high',   'deadline': 30},
        'T2': {'pickup': (1, 3), 'dropoff': (4, 1), 'priority': 'medium', 'deadline': 50},
        'T3': {'pickup': (2, 0), 'dropoff': (0, 4), 'priority': 'low',    'deadline': 80},
        'T4': {'pickup': (3, 2), 'dropoff': (1, 4), 'priority': 'high',   'deadline': 20},
    }

    # ── 1. Greedy Baseline ───────────────────────────────────────────────────
    print("\n── Greedy Utility Policy (Baseline) ─────────────────────────────")
    greedy_plan = greedy_utility_policy(ROBOTS, TASKS)
    total_greedy = 0
    for robot_id, task_id, score in greedy_plan:
        print(f"  {robot_id} ← {task_id}  (utility = {score})")
        total_greedy += score
    print(f"  Total Greedy Utility : {total_greedy:.2f}")

    # ── 2. Minimax with Alpha-Beta ───────────────────────────────────────────
    print("\n── Minimax + Alpha-Beta (Adversarial Scheduler) ─────────────────")
    game = SchedulingGame(ROBOTS, TASKS)
    remaining = list(TASKS.keys())

    nodes_visited = 0
    best_minimax_val = minimax(
        game, remaining,
        depth=3,                 # Depth 3 → bounded computation
        alpha=-math.inf,
        beta=math.inf,
        is_maximising=True
    )

    print(f"\n  Best minimax value  : {best_minimax_val:.2f}")
    print(f"  Tree nodes visited  : {nodes_visited}")
    print(f"  (Depth limited to 3 to bound computation)")

    # ── 3. Utility score table ───────────────────────────────────────────────
    print("\n── Utility Score Matrix (robot × task) ──────────────────────────")
    header = f"{'':5}" + "".join(f"{t:>8}" for t in TASKS)
    print(header)
    for robot_id in ROBOTS:
        row = f"{robot_id:<5}"
        for task_id in TASKS:
            score = utility(robot_id, task_id, ROBOTS, TASKS)
            row += f"{score:>8.1f}"
        print(row)

    # ── 4. Failure mode analysis ─────────────────────────────────────────────
    print("\n── Failure Mode Analysis ────────────────────────────────────────")
    print("  R3 battery = 15% → EXCLUDED from all assignments (hard constraint).")
    print("  If R1 battery also drops to ≤20%, only R2 remains → bottleneck.")
    print("  Minimax depth limit of 3 may miss deep adversarial strategies.")