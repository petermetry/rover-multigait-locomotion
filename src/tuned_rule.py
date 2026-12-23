"""The slip rule with free thresholds that figures.py tunes on the training soils."""

import numpy as np


def tuned(p):
    return lambda e: _rule(e, *p)


def _rule(e, up, sl1, crawl, sl2, back, down):
    """Same structure as the hand rule with six free thresholds; a gait never slips below `back` deg are ignored."""
    a, s, sl = e.mode.copy(), e.hist[:, 0], e.slope[:, e.i]
    w = (a == 0) & ((s > up) | (sl > sl1))
    c = ((a == 1) | w) & ((s > crawl) & (a == 1) | (sl > sl2))
    a = np.where(w, 1, a)
    a = np.where(c, 2, a)
    return np.where((a > 0) & (sl < back) & (s < down), 0, a)
