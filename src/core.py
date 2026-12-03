"""Small helper: decide which busy stations send extra cars to which free stations."""
import numpy as np
from scipy.optimize import linprog


def plan_moves(over, spare, dist, max_km=10.0):
    """over[i] = kWh station i cannot serve, spare[j] = kWh station j can still serve.
    Returns x[i, j] = kWh moved from i to j (move as much as possible, shortest distance first)."""
    n = len(over)
    x = np.zeros((n, n))
    pairs = [(i, j) for i in np.where(over > 1e-6)[0] for j in np.where(spare > 1e-6)[0]
             if i != j and dist[i, j] <= max_km]
    if not pairs:
        return x
    c = np.array([dist[i, j] - 1000 for i, j in pairs])   # big bonus for moving, small cost for distance
    A = np.zeros((2 * n, len(pairs)))
    for k, (i, j) in enumerate(pairs):
        A[i, k] = 1          # cannot move more than station i overflows
        A[n + j, k] = 1      # cannot send more than station j has spare
    res = linprog(c, A_ub=A, b_ub=np.concatenate([over, spare]), bounds=(0, None), method="highs")
    if res.success:
        for k, (i, j) in enumerate(pairs):
            x[i, j] = res.x[k]
    return x


def apply_plan(x, real_over, real_spare):
    """Recourse step: a plan made from forecasts is corrected when the real demand is known."""
    x = x * np.minimum(1, real_over / np.maximum(x.sum(1), 1e-9))[:, None]
    x = x * np.minimum(1, real_spare / np.maximum(x.sum(0), 1e-9))[None, :]
    return x
