import numpy as np
from . import config


# Measures how often the regime switched recently and how long the current one has held.
def regime_stability(path, window=None):
    window = window or config.REGIME_WINDOW
    path = np.asarray(path)
    tail = path[-window:]
    switches = int((tail[1:] != tail[:-1]).sum()) if len(tail) > 1 else 0
    run = 1
    for i in range(len(path) - 2, -1, -1):
        if path[i] != path[-1]:
            break
        run += 1
    return switches, run


# Checks the model-trust rules for a stock and records a reason for every rule that fails.
def check_stock(n, n_rows, switches, run, min_n, regime_max_switches,
                regime_min_run, p_up=None, min_p_up=0.0):
    reasons = []
    if n_rows < config.CSP_MIN_ROWS:
        reasons.append(f"Only {n_rows} rows of history (need {config.CSP_MIN_ROWS})")
    if n < min_n:
        reasons.append(f"Only {n} similar past days (need {min_n})")
    if switches > regime_max_switches:
        reasons.append(f"Regime unstable: {switches} switches in last {config.REGIME_WINDOW} days")
    if run < regime_min_run:
        reasons.append(f"Regime only held {run} day(s) (need {regime_min_run})")
    if p_up is not None and p_up < min_p_up:
        reasons.append(f"P(up) {p_up:.0%} below minimum {min_p_up:.0%}")
    return (len(reasons) == 0), reasons


# Lists every portfolio rule a report breaks for the chosen risk profile.
def eligibility_reasons(report, profile):
    r = report
    reasons = []
    if r["signal"] not in profile["signals"]:
        reasons.append(f"Signal {r['signal']} is not allowed for this risk profile")
    if r["mu"] <= 0:
        reasons.append("Expected return is not positive")
    if r["p_up"] < profile["min_p_up"]:
        reasons.append(f"P(up) {r['p_up']:.0%} is below {profile['min_p_up']:.0%}")
    if profile.get("avoid_bear") and r["regime"] in ("Bear", "Uncertain"):
        reasons.append(f"{r['regime']} regime is not allowed for this risk profile")
    return reasons


# Treats a stock as eligible only when it breaks no portfolio rule.
def eligible(report, profile):
    return not eligibility_reasons(report, profile)


# Searches by backtracking for the largest candidate set within the name and sector limits.
def select_portfolio(candidates, max_names, per_sector):
    best = []

    # Explores taking or skipping each candidate and prunes branches that cannot beat the best set.
    def bt(i, chosen, counts):
        nonlocal best
        if len(chosen) > len(best):
            best = list(chosen)
        if len(chosen) == max_names or i == len(candidates):
            return
        if len(chosen) + (len(candidates) - i) <= len(best):
            return
        c = candidates[i]
        sec = config.sector_of(c["ticker"])
        if counts.get(sec, 0) < per_sector:
            counts[sec] = counts.get(sec, 0) + 1
            chosen.append(c)
            bt(i + 1, chosen, counts)
            chosen.pop()
            counts[sec] -= 1
        if len(best) < max_names:
            bt(i + 1, chosen, counts)

    bt(0, [], {})
    return best