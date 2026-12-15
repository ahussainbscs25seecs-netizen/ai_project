<<<<<<< HEAD
"""
thresholds.py - signal mapper (FR11).  A rule layer on the Bayes outputs,
NOT a model.   NO SIGNAL | BUY | HOLD | SELL

NO SIGNAL means "the model has no basis to judge" (CSP failed). It is
different from HOLD ("nothing to do").  SELL means exit/avoid, never short.
"""
from . import config

BUY, SELL, HOLD, NO_SIGNAL = "BUY", "SELL", "HOLD", "NO_SIGNAL"
LABELS = {BUY: "BUY", SELL: "SELL", HOLD: "HOLD", NO_SIGNAL: "NO SIGNAL"}
=======
"""thresholds.py - signal mapper (FR11), a rule layer on the Bayes outputs."""
from . import config

BUY, SELL, HOLD = "BUY", "SELL", "HOLD"
LABELS = {BUY: "BUY", SELL: "SELL", HOLD: "HOLD"}
>>>>>>> c265a25 (Uploaded MOdel necessary files and folders)


def map_signal(csp_ok, p_up, mu, buy_p=None, sell_p=None):
    buy_p = config.BUY_P_UP if buy_p is None else buy_p
    sell_p = config.SELL_P_UP if sell_p is None else sell_p
    if not csp_ok:
<<<<<<< HEAD
        return NO_SIGNAL
=======
        return HOLD
>>>>>>> c265a25 (Uploaded MOdel necessary files and folders)
    if p_up >= buy_p and mu > 0:
        return BUY
    # a "Down" day can still have a small positive return, so SELL needs mu < 0
    if p_up <= sell_p and mu < 0:
        return SELL
    return HOLD


def strength(mu, sigma):
    """Risk-adjusted score used to rank signals against each other."""
<<<<<<< HEAD
    return float(mu / sigma) if sigma and sigma > 0 else 0.0
=======
    return float(mu / sigma) if sigma and sigma > 0 else 0.0
>>>>>>> c265a25 (Uploaded MOdel necessary files and folders)
