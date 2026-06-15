# =============================================================================
# CO5: Apply reasoning under uncertainty using Bayesian networks & Markov models
# Project: Warehouse Robot Task Scheduler
# Topic: Bottleneck Diagnosis using Bayesian inference + Markov state transitions
# =============================================================================
# CO5 requires us to:
# - Model dependencies between warehouse variables using Bayesian Network
# - Use Markov models for tracking robot state transitions over time
# - Perform variable elimination / message-passing style inference
# - Update beliefs about hidden factors (congestion, battery failure)
# Note: No statistics overlap — pure algorithmic inference only
# =============================================================================

import random
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# PART A: BAYESIAN NETWORK – Bottleneck Diagnosis
# ─────────────────────────────────────────────────────────────────────────────
#
# Network structure (directed acyclic graph):
#
#   Congestion ──┐
#                ▼
#   Battery ────► Delay ────► MissedDeadline
#
# Nodes:
#   Congestion      : Is a grid zone congested?           {True, False}
#   LowBattery      : Is the robot's battery critically low? {True, False}
#   Delay           : Is the robot delayed?               {True, False}
#   MissedDeadline  : Did the task miss its deadline?     {True, False}
#
# We store Conditional Probability Tables (CPTs) as nested dicts.
# P(node | parents) → probability of node=True given parent values

# ── CPTs (Conditional Probability Tables) ────────────────────────────────────

# P(Congestion) – prior, no parents
CPT_CONGESTION = {
    True : 0.30,   # 30% chance the zone is congested
    False: 0.70,
}

# P(LowBattery) – prior, no parents
CPT_LOW_BATTERY = {
    True : 0.25,   # 25% chance robot has dangerously low battery
    False: 0.75,
}

# P(Delay | Congestion, LowBattery)
# Key: (Congestion=T/F, LowBattery=T/F) → P(Delay=True)
CPT_DELAY = {
    (True,  True ): 0.95,   # Both congested AND low battery → almost certain delay
    (True,  False): 0.70,   # Only congested → likely delay
    (False, True ): 0.80,   # Only low battery → high delay probability
    (False, False): 0.10,   # Neither → small delay chance
}

# P(MissedDeadline | Delay)
CPT_MISSED_DEADLINE = {
    True : 0.85,   # If delayed → 85% chance deadline is missed
    False: 0.05,   # If not delayed → only 5% chance of missing deadline
}


# ── Enumerate all joint states for full joint inference ──────────────────────
def enumerate_joint() -> list:
    """
    Enumerate all 2^4 = 16 combinations of the four binary variables.
    Each entry is a dict representing one world state and its joint probability.
    This is the exhaustive (exact) inference approach.
    """
    joint = []
    for cong in [True, False]:
        for bat in [True, False]:
            for delay in [True, False]:
                for missed in [True, False]:
                    # Joint probability = product of all CPT entries
                    p = (
                        CPT_CONGESTION[cong] *
                        CPT_LOW_BATTERY[bat] *
                        CPT_DELAY[(cong, bat)] * (1 if delay
                            else (1 - CPT_DELAY[(cong, bat)])) *
                        CPT_MISSED_DEADLINE[delay] * (1 if missed
                            else (1 - CPT_MISSED_DEADLINE[delay]))
                    )
                    joint.append({
                        'Congestion'     : cong,
                        'LowBattery'     : bat,
                        'Delay'          : delay,
                        'MissedDeadline' : missed,
                        'prob'           : p,
                    })
    return joint


def query_bayesian(evidence: dict, query_var: str) -> dict:
    """
    Variable-Elimination style exact inference.
    Given evidence (observed variables), compute P(query_var | evidence).

    Example: P(Delay=True | Congestion=True, LowBattery=False)

    Steps:
    1. Enumerate all joint states.
    2. Filter to states consistent with evidence.
    3. Sum probabilities for each query value.
    4. Normalise to get posterior probabilities.
    """
    joint = enumerate_joint()

    # Filter joint table to states consistent with evidence
    consistent = [
        row for row in joint
        if all(row[var] == val for var, val in evidence.items())
    ]

    # Sum probabilities for each value of the query variable
    totals = defaultdict(float)
    for row in consistent:
        totals[row[query_var]] += row['prob']

    # Normalise
    normaliser = sum(totals.values())
    if normaliser == 0:
        return {True: 0.0, False: 0.0}
    return {val: prob / normaliser for val, prob in totals.items()}


# ─────────────────────────────────────────────────────────────────────────────
# PART B: MARKOV MODEL – Robot State Transitions
# ─────────────────────────────────────────────────────────────────────────────
#
# A robot moves through states: idle → moving → picking → delivering → idle
# Or:  any state → charging → idle (if battery is low)
#
# Transition matrix: P(next_state | current_state)
# Row = current state, Column = next state

ROBOT_STATES = ['idle', 'moving', 'picking', 'delivering', 'charging']

# Transition probabilities (each row sums to 1.0)
TRANSITION_MATRIX = {
    'idle'       : {'idle': 0.10, 'moving': 0.80, 'picking': 0.00, 'delivering': 0.00, 'charging': 0.10},
    'moving'     : {'idle': 0.05, 'moving': 0.30, 'picking': 0.60, 'delivering': 0.00, 'charging': 0.05},
    'picking'    : {'idle': 0.00, 'moving': 0.00, 'picking': 0.20, 'delivering': 0.75, 'charging': 0.05},
    'delivering' : {'idle': 0.70, 'moving': 0.10, 'picking': 0.00, 'delivering': 0.15, 'charging': 0.05},
    'charging'   : {'idle': 0.60, 'moving': 0.30, 'picking': 0.00, 'delivering': 0.00, 'charging': 0.10},
}

def markov_next_state(current_state: str) -> str:
    """
    Sample the next robot state using the Markov transition probabilities.
    Uses weighted random sampling (algorithmic, no statistics library needed).
    """
    transitions = TRANSITION_MATRIX[current_state]
    rand = random.random()   # Uniform sample in [0,1)
    cumulative = 0.0
    for next_state, prob in transitions.items():
        cumulative += prob
        if rand < cumulative:
            return next_state
    return list(transitions.keys())[-1]   # Fallback (shouldn't reach here)


def simulate_markov_chain(start_state: str, steps: int) -> list:
    """
    Simulate a robot's state trajectory over 'steps' time ticks.
    Returns a list of states visited.
    """
    trajectory = [start_state]
    current = start_state
    for _ in range(steps):
        current = markov_next_state(current)
        trajectory.append(current)
    return trajectory


def stationary_distribution(steps: int = 10000) -> dict:
    """
    Estimate the long-run stationary distribution by simulating a long chain.
    The stationary distribution π satisfies π = π × T (Markov steady state).
    We estimate it empirically without matrix algebra.
    """
    counts = defaultdict(int)
    state  = 'idle'
    for _ in range(steps):
        state = markov_next_state(state)
        counts[state] += 1
    total = sum(counts.values())
    return {s: counts[s] / total for s in ROBOT_STATES}


# ── Forward Algorithm: belief tracking over time ──────────────────────────────
def forward_algorithm(observations: list, init_state: str) -> list:
    """
    Message-passing / forward algorithm:
    Track P(state_t | observations_0..t) over time.
    Here 'observations' are noisy battery readings: 'low' or 'ok'.

    Emission probabilities: P(observation | state)
    """
    # P(battery_reading | robot_state)
    emission = {
        'idle'       : {'ok': 0.90, 'low': 0.10},
        'moving'     : {'ok': 0.70, 'low': 0.30},
        'picking'    : {'ok': 0.65, 'low': 0.35},
        'delivering' : {'ok': 0.60, 'low': 0.40},
        'charging'   : {'ok': 0.95, 'low': 0.05},
    }

    # Start: uniform prior except we know init_state
    belief = {s: (1.0 if s == init_state else 0.0) for s in ROBOT_STATES}
    history = [dict(belief)]

    for obs in observations:
        new_belief = {}
        for next_s in ROBOT_STATES:
            # Sum over all previous states: P(next_s) = Σ P(s) * P(next_s|s)
            predicted = sum(
                belief[s] * TRANSITION_MATRIX[s][next_s]
                for s in ROBOT_STATES
            )
            # Update with observation likelihood
            new_belief[next_s] = predicted * emission[next_s].get(obs, 0.0)

        # Normalise
        total = sum(new_belief.values())
        if total > 0:
            new_belief = {s: v / total for s, v in new_belief.items()}
        belief = new_belief
        history.append(dict(belief))

    return history


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    random.seed(42)   # Reproducible simulation

    print("=" * 60)
    print("CO5 – Reasoning Under Uncertainty")
    print("       Bayesian Inference + Markov Models")
    print("=" * 60)

    # ── PART A: Bayesian Inference ────────────────────────────────────────────
    print("\n── PART A: Bayesian Network Queries ─────────────────────────────")

    # Query 1: What is P(Delay | Congestion=True)?
    ev1 = {'Congestion': True}
    res1 = query_bayesian(ev1, 'Delay')
    print(f"\nP(Delay | Congestion=True)")
    print(f"  P(Delay=True)  = {res1[True]:.3f}")
    print(f"  P(Delay=False) = {res1[False]:.3f}")

    # Query 2: P(MissedDeadline | Congestion=True, LowBattery=True)?
    ev2 = {'Congestion': True, 'LowBattery': True}
    res2 = query_bayesian(ev2, 'MissedDeadline')
    print(f"\nP(MissedDeadline | Congestion=True, LowBattery=True)")
    print(f"  P(Missed=True)  = {res2[True]:.3f}")
    print(f"  P(Missed=False) = {res2[False]:.3f}")

    # Query 3: P(LowBattery | MissedDeadline=True) — diagnostic query
    ev3 = {'MissedDeadline': True}
    res3 = query_bayesian(ev3, 'LowBattery')
    print(f"\nP(LowBattery | MissedDeadline=True)  [Diagnostic]")
    print(f"  P(LowBattery=True)  = {res3[True]:.3f}")
    print(f"  P(LowBattery=False) = {res3[False]:.3f}")

    # ── PART B: Markov Simulation ─────────────────────────────────────────────
    print("\n── PART B: Markov State Transition Simulation ────────────────────")

    traj = simulate_markov_chain('idle', steps=15)
    print(f"\nR1 trajectory (15 steps):")
    print("  " + " → ".join(traj))

    print("\nEstimated long-run stationary distribution (10,000 steps):")
    stat = stationary_distribution(10000)
    for state, prob in sorted(stat.items(), key=lambda x: -x[1]):
        bar = '█' * int(prob * 40)
        print(f"  {state:<12}: {prob:.3f}  {bar}")

    # ── PART C: Forward Algorithm (Belief Tracking) ───────────────────────────
    print("\n── PART C: Forward Algorithm – Belief Tracking ──────────────────")
    observations = ['ok', 'ok', 'low', 'low', 'ok']   # Battery sensor readings
    print(f"Observations (battery sensor): {observations}")
    history = forward_algorithm(observations, init_state='idle')

    print("\nBelief state evolution:")
    print(f"{'Step':<5}" + "".join(f"{s:>12}" for s in ROBOT_STATES))
    for step, belief in enumerate(history):
        row = f"{step:<5}" + "".join(f"{belief[s]:>12.3f}" for s in ROBOT_STATES)
        print(row)