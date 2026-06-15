# =============================================================================
# CO1: Formulate real-world tasks as AI problems
# Project: Warehouse Robot Task Scheduler
# Topic: Environment Representation & State Space using Python data structures
# =============================================================================
# CO1 requires us to:
# - Represent the warehouse as an AI problem (state, actions, transitions, goals)
# - Use Python lists, dicts, and classes with traceable reasoning
# =============================================================================

# ── Warehouse grid layout (5x5 map) ──────────────────────────────────────────
# Each cell is either: 'F' = Free, 'O' = Obstacle, 'C' = Charging Station
WAREHOUSE_GRID = [
    ['F', 'F', 'O', 'F', 'F'],
    ['F', 'O', 'F', 'F', 'F'],
    ['F', 'F', 'F', 'O', 'F'],
    ['F', 'F', 'O', 'F', 'F'],
    ['C', 'F', 'F', 'F', 'F'],   # (4,0) is the charging station
]

# ── Robot class: represents a single robot's full state ──────────────────────
class Robot:
    """
    Represents one warehouse robot.
    State includes: ID, current location, battery, status, and assigned task.
    """

    # Possible statuses a robot can be in
    STATUSES = ['idle', 'moving', 'picking', 'delivering', 'charging']

    def __init__(self, robot_id: str, location: tuple, battery: int = 100):
        self.robot_id  = robot_id          # Unique identifier, e.g. "R1"
        self.location  = location          # (row, col) on the warehouse grid
        self.battery   = battery           # Battery % (0–100)
        self.status    = 'idle'            # Current activity
        self.task      = None              # Currently assigned Task object

    def assign_task(self, task):
        """Assign a pending task to this robot and update its status."""
        self.task   = task
        self.status = 'moving'
        task.status = 'assigned'
        print(f"  [ASSIGN] {self.robot_id} → Task {task.task_id} "
              f"(pickup {task.pickup}, drop {task.dropoff})")

    def update_battery(self, delta: int):
        """Decrease (or increase when charging) battery by delta percent."""
        self.battery = max(0, min(100, self.battery + delta))

    def state_snapshot(self) -> dict:
        """Return a dictionary snapshot of this robot's current state."""
        return {
            'robot_id': self.robot_id,
            'location': self.location,
            'battery' : self.battery,
            'status'  : self.status,
            'task'    : self.task.task_id if self.task else None,
        }

    def __repr__(self):
        return (f"Robot({self.robot_id}, loc={self.location}, "
                f"bat={self.battery}%, status={self.status})")


# ── Task class: represents a warehouse delivery job ──────────────────────────
class Task:
    """
    A pending warehouse delivery task.
    Tracks pickup point, dropoff point, priority, and current status.
    """

    PRIORITIES = ['low', 'medium', 'high']

    def __init__(self, task_id: str, pickup: tuple, dropoff: tuple,
                 priority: str = 'medium', deadline: int = 60):
        self.task_id  = task_id        # Unique task ID, e.g. "T1"
        self.pickup   = pickup         # (row, col) where item must be picked
        self.dropoff  = dropoff        # (row, col) where item must be dropped
        self.priority = priority       # 'low' | 'medium' | 'high'
        self.deadline = deadline       # Time units until task expires
        self.status   = 'pending'      # pending → assigned → completed

    def __repr__(self):
        return (f"Task({self.task_id}, {self.pickup}→{self.dropoff}, "
                f"pri={self.priority}, deadline={self.deadline})")


# ── WarehouseState class: the complete world state at any moment ──────────────
class WarehouseState:
    """
    The full AI problem state:
      - robots    : dict of robot_id → Robot
      - tasks     : dict of task_id  → Task
      - traffic   : set of (row,col) positions currently congested
      - time_step : current simulation clock tick
    This acts as the 'state space node' in our AI search formulation.
    """

    def __init__(self):
        self.robots    = {}   # robot_id → Robot
        self.tasks     = {}   # task_id  → Task
        self.traffic   = set()  # congested grid cells
        self.time_step = 0

    # ── Helpers to build the environment ────────────────────────────────────
    def add_robot(self, robot: Robot):
        self.robots[robot.robot_id] = robot

    def add_task(self, task: Task):
        self.tasks[task.task_id] = task

    def add_congestion(self, cell: tuple):
        """Mark a grid cell as congested (no robot should move through it)."""
        self.traffic.add(cell)

    # ── Transition function: advance one time step ───────────────────────────
    def tick(self):
        """
        One world-time transition:
        - Drain battery of moving robots
        - Charge robots that are at the charging station
        - Decrement task deadlines
        """
        self.time_step += 1
        CHARGING_STATION = (4, 0)

        for robot in self.robots.values():
            if robot.status == 'moving':
                robot.update_battery(-5)        # Moving drains 5% per tick
            elif robot.location == CHARGING_STATION:
                robot.update_battery(+20)       # Charging station refills 20%
                robot.status = 'charging'

        for task in self.tasks.values():
            if task.status == 'pending':
                task.deadline -= 1              # Deadlines count down

    # ── Goal test: are all tasks completed? ──────────────────────────────────
    def goal_reached(self) -> bool:
        """Goal state: every task has been completed."""
        return all(t.status == 'completed' for t in self.tasks.values())

    # ── Full state snapshot for tracing ─────────────────────────────────────
    def snapshot(self) -> dict:
        """Return a serializable snapshot of the entire world state."""
        return {
            'time_step': self.time_step,
            'traffic'  : list(self.traffic),
            'robots'   : {rid: r.state_snapshot() for rid, r in self.robots.items()},
            'tasks'    : {tid: t.status for tid, t in self.tasks.items()},
        }

    def __repr__(self):
        pending = sum(1 for t in self.tasks.values() if t.status == 'pending')
        return f"WarehouseState(t={self.time_step}, pending_tasks={pending})"


# ── Demo: build the initial state and print it ───────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("CO1 – Environment Representation & State Space")
    print("=" * 60)

    # Create warehouse world
    world = WarehouseState()

    # Add 3 robots with different starting locations and battery levels
    world.add_robot(Robot('R1', location=(0, 0), battery=100))
    world.add_robot(Robot('R2', location=(2, 2), battery=75))
    world.add_robot(Robot('R3', location=(4, 4), battery=40))

    # Add 4 pending delivery tasks
    world.add_task(Task('T1', pickup=(0,1), dropoff=(3,3), priority='high',   deadline=30))
    world.add_task(Task('T2', pickup=(1,3), dropoff=(4,1), priority='medium', deadline=50))
    world.add_task(Task('T3', pickup=(2,0), dropoff=(0,4), priority='low',    deadline=80))
    world.add_task(Task('T4', pickup=(3,2), dropoff=(1,4), priority='high',   deadline=20))

    # Mark a congested zone
    world.add_congestion((1, 1))
    world.add_congestion((3, 0))

    # Print initial state
    print("\n── Initial World Snapshot ──")
    import pprint
    pprint.pprint(world.snapshot())

    # Assign a task to robot R1 to show state transition
    print("\n── Assigning task T1 to R1 ──")
    world.robots['R1'].assign_task(world.tasks['T1'])

    # Simulate 2 ticks
    print("\n── Simulating 2 time ticks ──")
    world.tick()
    world.tick()

    print("\n── State after 2 ticks ──")
    pprint.pprint(world.snapshot())

    # Show goal check
    print(f"\n── Goal Reached? {world.goal_reached()} ──")
    print("\nGrid layout (F=Free, O=Obstacle, C=Charging):")
    for row in WAREHOUSE_GRID:
        print("  ", row)