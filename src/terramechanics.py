"""Rigid-wheel terramechanics (Bekker pressure-sinkage, Janosi-Hanamoto shear, Wong-Reece
stress distribution).  Gives the steady slip a wheel needs to climb a slope in a given soil."""

import numpy as np
from scipy.optimize import brentq

# n [-], kc [N/m^(n+1)], kphi [N/m^(n+2)], c [Pa], phi [deg], K [m]
SOILS = {
    "lunar nominal": dict(n=1.0, kc=1.4e3, kphi=820e3, c=170.0, phi=35.0, K=0.018),
    "loose ejecta": dict(n=1.0, kc=0.5e3, kphi=260e3, c=60.0, phi=31.0, K=0.022),
    "dry sand": dict(n=1.1, kc=0.99e3, kphi=1528.43e3, c=1040.0, phi=28.0, K=0.016),
    "compact regolith": dict(n=1.0, kc=2.5e3, kphi=2200e3, c=600.0, phi=40.0, K=0.012),
}


class Wheel:
    def __init__(self, r=0.125, b=0.11, W=60.0, a0=0.4, a1=0.15, m=80):
        self.r, self.b, self.W, self.a0, self.a1, self.m = r, b, W, a0, a1, m

    def forces(self, soil, s, th1):
        """Vertical force, drawbar pull and torque for slip s in (0,1) and entry angle th1."""
        r, b = self.r, self.b
        p = {k: soil[k] for k in soil}
        thm = (self.a0 + self.a1 * s) * th1
        th = np.linspace(0, th1, self.m)
        k = (p["kc"] / b + p["kphi"]) * r ** p["n"]
        front = np.clip(np.cos(th) - np.cos(th1), 0, None) ** p["n"]
        te = th1 - th / max(thm, 1e-9) * (th1 - thm)
        rear = np.clip(np.cos(te) - np.cos(th1), 0, None) ** p["n"]
        sig = k * np.where(th >= thm, front, rear)
        j = r * ((th1 - th) - (1 - s) * (np.sin(th1) - np.sin(th)))
        tau = (p["c"] * (sig > 0) + sig * np.tan(np.radians(p["phi"]))) * (
            1 - np.exp(-np.clip(j, 0, None) / p["K"])
        )
        f = lambda y: np.trapezoid(y, th) * r * b
        return (
            f(sig * np.cos(th) + tau * np.sin(th)),
            f(tau * np.cos(th) - sig * np.sin(th)),
            f(tau) * r,
        )

    def equilibrium(self, soil, s, W):
        g = lambda t: self.forces(soil, s, t)[0] - W
        if g(1.5) < 0:
            return 1.5, *self.forces(soil, s, 1.5)[1:]
        t = brentq(g, 1e-3, 1.5, xtol=1e-6)
        return t, *self.forces(soil, s, t)[1:]

    def slip_curve(self, soil, slopes_deg, smax=0.95):
        """Slip at which drawbar pull balances the downslope weight; smax where the wheel digs in."""
        S = np.concatenate([np.linspace(0.005, 0.2, 14), np.linspace(0.25, smax, 14)])
        out, trq = [], []
        for a in np.radians(slopes_deg):
            W = self.W * np.cos(a)
            need = self.W * np.sin(a)
            if a < 0:
                need = max(need, -0.15 * self.W)
            E = [self.equilibrium(soil, s, W) for s in S]
            dp = np.array([e[1] for e in E])
            tq = np.array([e[2] for e in E])
            k = np.argmax(dp >= need) if (dp >= need).any() else -1
            if k == -1:
                out.append(smax)
                trq.append(tq[-1])
            elif k == 0:
                out.append(S[0])
                trq.append(tq[0])
            else:
                f = (need - dp[k - 1]) / (dp[k] - dp[k - 1])
                out.append(S[k - 1] + f * (S[k] - S[k - 1]))
                trq.append(tq[k - 1] + f * (tq[k] - tq[k - 1]))
        return np.array(out), np.array(trq)


def random_soil(rng):
    """Family used for pre-training: spans loose ejecta to compact regolith."""
    return dict(
        n=rng.uniform(0.9, 1.15),
        kc=np.exp(rng.uniform(np.log(4e2), np.log(3e3))),
        kphi=np.exp(rng.uniform(np.log(2.2e5), np.log(2.4e6))),
        c=np.exp(rng.uniform(np.log(50), np.log(1.1e3))),
        phi=rng.uniform(28, 41),
        K=rng.uniform(0.01, 0.025),
    )
