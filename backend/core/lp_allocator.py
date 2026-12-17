import numpy as np
from scipy.optimize import linprog


# Finds the weights that maximize expected return within the cap and risk limit using linear programming.
def allocate(mu, sigma, cap, risk_limit):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    k = len(mu)
    if k == 0:
        return np.array([]), "no candidates"
    # Solves the allocation with the return negated because linprog only minimizes.
    res = linprog(
        c=-mu,
        A_ub=np.vstack([np.ones(k), sigma]),
        b_ub=np.array([1.0, risk_limit]),
        bounds=[(0.0, cap)] * k,
        method="highs",
    )
    if not res.success:
        return np.zeros(k), res.message
    # Clips the weights to their bounds and zeroes negligible ones.
    w = np.clip(res.x, 0.0, cap)
    w[w < 1e-6] = 0.0
    return w, "optimal"