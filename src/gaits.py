"""Quasi-static performance of three locomotion modes of a 4-wheel rover with an active suspension.

rolling        all wheels drive continuously; slip follows from drawbar pull = downslope weight
wheel-walking  two wheels are locked and act as anchors while the suspension pushes the other two forward
crawling       one wheel moves at a time, three stay locked, then the body shifts forward

A locked wheel does not rotate, so all soil under it is sheared by the same distance d.  Its thrust grows with
d as 1-exp(-d/K); the ground lost per stroke is d, the price of an anchored gait is time and suspension work.
"""

import numpy as np
from terramechanics import *

MODES = ["rolling", "wheel-walking", "crawling"]
MASS_W = 240.0  # rover weight on its planet [N]
STROKE, V_ROLL = 0.20, 0.10  # suspension stroke [m], rolling speed [m/s]
T_CYC = [None, 9.0, 22.0]  # seconds for a full gait cycle that advances the rover by one stroke
P_BASE, ETA, P_SUSP = (
    18.0,
    0.55,
    14.0,
)  # avionics [W], drive efficiency, suspension actuator power [W]
SLOPES = np.linspace(-10, 35, 19)


def locked(w, soil, W, d):
    """Horizontal thrust of a locked wheel sheared by d, with sinkage from vertical equilibrium (no rotation)."""
    r, b = w.r, w.b
    k = (soil["kc"] / b + soil["kphi"]) * r ** soil["n"]

    def F(t1):
        th = np.linspace(-0.6 * t1, t1, 80)
        sig = k * np.clip(np.cos(th) - np.cos(t1), 0, None) ** soil["n"]
        tau = (soil["c"] * (sig > 0) + sig * np.tan(np.radians(soil["phi"]))) * (
            1 - np.exp(-d / soil["K"])
        )
        f = lambda y: np.trapezoid(y, th) * r * b
        return f(sig * np.cos(th)), f(tau * np.cos(th) - 0.25 * sig * np.sin(np.clip(th, 0, None)))

    g = lambda t: F(t)[0] - W
    if g(1.4) < 0:
        return 0.0
    return F(brentq(g, 1e-3, 1.4))[1]


def rolling_resistance(w, soil, W):
    """Towed resistance of a free-rolling wheel: compaction work at zero drive torque, from the drawbar pull at very low slip."""
    return max(0.0, -w.equilibrium(soil, 0.005, W)[1]) + 0.02 * W


def performance(soil, slopes=SLOPES):
    """Per mode and slope: progress ratio (1 = no loss), speed [m/s], energy per metre [J/m]; speed 0 where the mode cannot climb."""
    w = Wheel(W=MASS_W / 4)
    D = np.concatenate([[0], np.geomspace(5e-4, 0.19, 24)])
    R = np.zeros((3, len(slopes), 3))
    s, tq = w.slip_curve(soil, slopes)
    for i, a in enumerate(np.radians(slopes)):
        N, need = MASS_W * np.cos(a), MASS_W * np.sin(a)
        if s[i] < 0.94:
            v = V_ROLL * (1 - s[i])
            P = P_BASE + 4 * max(tq[i], 0.05) * V_ROLL / w.r / ETA
            R[0, i] = 1 - s[i], v, P / v
        for m, (na, share) in (
            (1, (2, 0.56)),
            (2, (3, 0.80)),
        ):  # anchored wheels and the share of the load they carry
            Wa, Wm = share * N / na, (1 - share) * N / (4 - na)
            H = np.array([na * locked(w, soil, Wa, d) for d in D])
            req = max(need, 0) + (4 - na) * rolling_resistance(w, soil, Wm)
            if H.max() > req:
                d = np.interp(req, np.maximum.accumulate(H), D)
                strokes = 4 / (4 - na)
                prog = STROKE - strokes * d
                if prog > 0.02:
                    v = prog / T_CYC[m]
                    R[m, i] = (
                        prog / STROKE,
                        v,
                        (
                            P_BASE
                            + P_SUSP
                            + (6 if m == 2 else 0)
                            + max(need, 0) * STROKE / T_CYC[m] / 0.35
                        )
                        / v,
                    )
    return R


def bank(n, seed):
    rng = np.random.default_rng(seed)
    return np.array([performance(random_soil(rng)) for _ in range(n)])
