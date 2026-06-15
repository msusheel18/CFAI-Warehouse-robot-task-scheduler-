# =============================================================================
# CO3: Model and solve Constraint Satisfaction Problems (CSP)
# Project: Warehouse Robot Task Scheduler
# Topic: Backtracking search with MRV, Degree, LCV heuristics for scheduling
# =============================================================================
# CO3 requires us to:
# - Model task-assignment as a CSP (variables, domains, constraints)
# - Implement backtracking with arc-consistency pruning
# - Apply MRV (Minimum Remaining Values) and LCV (Least Constraining Value)
# - Evaluate solution quality (tasks scheduled vs. constraints violated)
# =============================================================================

# ── Problem Setup ─────────────────────────────────────────────────────────────
# VARIABLES : Tasks that need to be assigned to robots
# DOMAINS   : Each task can be assigned to any robot that satisfies constraints
# CONSTRAINTS:
#   1. Max load     – a robot can carry at most 2 tasks simultaneously
#   2. Battery      – robot battery must be > 20% to accept a task
#   3. No collision – two robots cannot be at the same grid cell at the same time

# ── Robot and Task definitions (lightweight, for CSP focus) ──────────────────
ROBOTS = {
    'R1': {'battery': 100, 'location': (0, 0), 'max_load': 2},
    'R2': {'battery': 55,  'location': (2, 2), 'max_load': 2},
    'R3': {'battery': 15,  'location': (4, 4), 'max_load': 2},  # LOW battery
}

TASKS = {
    'T1': {'pickup': (0, 1), 'dropoff': (3, 3), 'priority': 'high',   'deadline': 30},
    'T2': {'pickup': (1, 3), 'dropoff': (4, 1), 'priority': 'medium', 'deadline': 50},
    'T3': {'pickup': (2, 0), 'dropoff': (0, 4), 'priority': 'low',    'deadline': 80},
    'T4': {'pickup': (3, 2), 'dropoff': (1, 4), 'priority': 'high',   'deadline': 20},
}

# Initial domain for every task = any robot (we prune during backtracking)
def build_initial_domains() -> dict:
    """Each task starts with all robots as possible assignees."""
    return {task_id: list(ROBOTS.keys()) for task_id in TASKS}


# ── Constraint Functions ──────────────────────────────────────────────────────

def constraint_battery(robot_id: str) -> bool:
    """
    Battery constraint: robot must have > 20% battery.
    A robot with ≤ 20% must go charge before accepting tasks.
    """
    return ROBOTS[robot_id]['battery'] > 20

def constraint_max_load(robot_id: str, assignment: dict) -> bool:
    """
    Load constraint: count how many tasks are already assigned to this robot.
    A robot cannot exceed its max_load (default 2).
    """
    current_load = sum(1 for r in assignment.values() if r == robot_id)
    return current_load < ROBOTS[robot_id]['max_load']

def constraint_no_collision(task_id: str, robot_id: str, assignment: dict) -> bool:
    """
    Collision constraint: no two robots can pick up from the SAME cell at t=0.
    (Simplified: check that no other assigned task has same pickup location.)
    """
    my_pickup = TASKS[task_id]['pickup']
    for other_task, other_robot in assignment.items():
        if other_robot == robot_id:
            continue  # Same robot is fine
        if TASKS[other_task]['pickup'] == my_pickup:
            return False  # Different robot at same pickup → collision
    return True

def is_consistent(task_id: str, robot_id: str, assignment: dict) -> bool:
    """
    Check ALL constraints for assigning robot_id to task_id given current assignment.
    Returns True only if every constraint passes.
    """
    checks = {
        'battery'      : constraint_battery(robot_id),
        'max_load'     : constraint_max_load(robot_id, assignment),
        'no_collision' : constraint_no_collision(task_id, robot_id, assignment),
    }
    failing = [name for name, passed in checks.items() if not passed]
    if failing:
        print(f"    ✗ {robot_id}←{task_id} fails: {failing}")
    return len(failing) == 0


# ── Heuristic 1: MRV (Minimum Remaining Values) ──────────────────────────────
def select_unassigned_variable(domains: dict, assignment: dict) -> str:
    """
    MRV heuristic: pick the unassigned task whose domain is smallest.
    Smaller domain = most constrained = should be decided first to detect
    failures early and avoid wasted work.
    """
    unassigned = [t for t in TASKS if t not in assignment]
    # Sort by domain size ascending (most constrained first)
    return min(unassigned, key=lambda t: len(domains[t]))


# ── Heuristic 2: LCV (Least Constraining Value) ──────────────────────────────
def order_domain_values(task_id: str, domains: dict, assignment: dict) -> list:
    """
    LCV heuristic: order robot choices by how many options they LEAVE for others.
    Prefer the robot assignment that eliminates the fewest options for remaining tasks.
    This maximises flexibility going forward.
    """
    def count_remaining_options(robot_id: str) -> int:
        """Temporarily assign robot_id and count valid options left for others."""
        temp_assignment = {**assignment, task_id: robot_id}
        total = 0
        for other_task in TASKS:
            if other_task in temp_assignment:
                continue  # Already assigned
            for other_robot in domains[other_task]:
                if is_consistent(other_task, other_robot, temp_assignment):
                    total += 1
        return total

    # Sort: more remaining options = try this robot first (least constraining)
    return sorted(domains[task_id], key=count_remaining_options, reverse=True)


# ── Forward Checking: prune domains after each assignment ────────────────────
def forward_check(task_id: str, robot_id: str, domains: dict, assignment: dict) -> dict:
    """
    After assigning robot_id to task_id, remove values from other domains
    that now violate constraints.  Returns updated domains (or None if any domain empties).
    """
    new_domains = {t: list(v) for t, v in domains.items()}  # Deep copy

    for other_task in TASKS:
        if other_task in assignment or other_task == task_id:
            continue
        temp_assignment = {**assignment, task_id: robot_id}
        # Keep only robots that are still consistent for other_task
        new_domains[other_task] = [
            r for r in new_domains[other_task]
            if is_consistent(other_task, r, temp_assignment)
        ]
        if len(new_domains[other_task]) == 0:
            print(f"    ⚠ Forward check: domain of {other_task} is empty → prune branch")
            return None   # Domain wipe-out: backtrack immediately

    return new_domains


# ── Core Backtracking Search ──────────────────────────────────────────────────
nodes_explored = 0   # Global counter to measure efficiency

def backtrack(assignment: dict, domains: dict) -> dict:
    """
    Recursive backtracking CSP solver.
    - Selects next variable using MRV
    - Orders values using LCV
    - Prunes future domains with Forward Checking
    - Backtracks on failure
    """
    global nodes_explored

    # Base case: all tasks assigned
    if len(assignment) == len(TASKS):
        return assignment

    # MRV: pick the most constrained unassigned task
    task_id = select_unassigned_variable(domains, assignment)
    print(f"\n  [MRV] Trying task {task_id}  (domain size: {len(domains[task_id])})")

    # LCV: order robots from least to most constraining
    ordered_robots = order_domain_values(task_id, domains, assignment)
    print(f"  [LCV] Robot order: {ordered_robots}")

    for robot_id in ordered_robots:
        nodes_explored += 1
        print(f"  → Trying {robot_id} for {task_id} …")

        if is_consistent(task_id, robot_id, assignment):
            # Assign and forward-check
            assignment[task_id] = robot_id
            new_domains = forward_check(task_id, robot_id, domains, assignment)

            if new_domains is not None:
                result = backtrack(assignment, new_domains)
                if result is not None:
                    return result   # Solution found!

            # Backtrack: undo assignment
            print(f"  ← Backtracking: removing {task_id}={robot_id}")
            del assignment[task_id]

    return None   # No valid assignment found from this state


# ── Evaluate solution quality ─────────────────────────────────────────────────
def evaluate_solution(assignment: dict):
    """
    Report how well the final schedule satisfies all constraints.
    Counts: tasks scheduled, load per robot, battery violations.
    """
    print("\n── Solution Quality Report ──────────────────────────────────────")
    robot_loads = {r: 0 for r in ROBOTS}
    for task_id, robot_id in assignment.items():
        robot_loads[robot_id] += 1

    for robot_id, load in robot_loads.items():
        bat = ROBOTS[robot_id]['battery']
        print(f"  {robot_id}: {load} task(s) | battery={bat}% | "
              f"{'⚠ LOW' if bat <= 20 else 'OK'}")

    violations = sum(1 for r in assignment.values() if ROBOTS[r]['battery'] <= 20)
    print(f"\n  Tasks scheduled : {len(assignment)} / {len(TASKS)}")
    print(f"  Battery violations : {violations}")
    print(f"  Nodes explored  : {nodes_explored}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("CO3 – CSP with Backtracking, MRV & LCV Heuristics")
    print("=" * 60)
    print(f"\nTasks   : {list(TASKS.keys())}")
    print(f"Robots  : {list(ROBOTS.keys())}")
    print(f"Domains : each task can be assigned to any robot initially\n")

    domains    = build_initial_domains()
    assignment = {}

    print("── Running Backtracking CSP Solver ──────────────────────────────")
    solution = backtrack(assignment, domains)

    if solution:
        print("\n✔ Solution Found!")
        for task_id, robot_id in sorted(solution.items()):
            print(f"  {task_id} → {robot_id}  "
                  f"(pickup {TASKS[task_id]['pickup']} → drop {TASKS[task_id]['dropoff']})")
        evaluate_solution(solution)
    else:
        print("\n✗ No valid assignment found — all branches exhausted.")