"""Terrain traverse as a decision problem: every 0.5 m the rover picks a mode.  Soil is hidden, slope is measured."""

import numpy as np
from gaits import *

DS, NSEG, T_SW, E_SW = 0.5, 200, 25.0, 900.0
W_T, W_E, STUCK_T = (
    1.0,
    1 / 60.0,
    900.0,
)  # cost = seconds + energy/60 J; getting stuck costs 900 s and a forced crawl
COST0 = 100.0  # scale so that costs per step are of order 1
NF = 17


class Traverse:
    def __init__(self, B, n, seed, cue=0.7):
        r = np.random.default_rng(seed)
        self.B, self.n, self.r = B, n, r
        k = r.integers(len(B), size=(n, 12))
        L = r.integers(12, 50, size=(n, 12)).cumsum(1)
        self.soil = np.stack(
            [k[np.arange(n), np.minimum((L <= i).sum(1), 11)] for i in range(NSEG + 6)], 1
        )
        x = np.arange(NSEG + 6) * DS
        self.slope = np.full((n, NSEG + 6), 7.0)
        for lam in (9, 23, 60):
            self.slope += r.uniform(2, 6, (n, 1)) * np.sin(
                2 * np.pi * x / lam + r.uniform(0, 6.3, (n, 1))
            )
        self.slope = np.clip(self.slope, -8, 28)
        self.strong = np.argsort(np.argsort(B[:, 0, :, 0].sum(1))) / len(
            B
        )  # 0 weakest .. 1 strongest soil
        lab = (self.strong[self.soil] * 3).astype(int).clip(0, 2)
        flip = r.random(lab.shape) > cue
        self.cue = np.where(flip, r.integers(0, 3, lab.shape), lab)
        self.i, self.mode, self.hist = 0, np.zeros(n, int), np.zeros((n, 6))
        self.cost = np.zeros((n, 3))
        self.stuck = np.zeros(n)
        self.sw = np.zeros(n)
        self.used = np.zeros((n, 3))
        self.hist[:, 0] = 0.15

    def table(self, soil, slope):
        u = np.clip((slope - SLOPES[0]) / (SLOPES[1] - SLOPES[0]), 0, len(SLOPES) - 1.001)
        j = u.astype(int)
        f = (u - j)[:, None, None]
        T = self.B[soil]
        k = np.arange(len(soil))
        a, b = T[k, :, j], T[k, :, j + 1]
        ok = (a[..., 1:2] > 0) & (b[..., 1:2] > 0)
        return np.where(ok, a * (1 - f) + b * f, 0.0)

    def costs(self, i):
        """Cost of each mode over segment i (s, J) and whether it gets stuck."""
        T = self.table(self.soil[:, i], self.slope[:, i])
        v, e = T[..., 1], T[..., 2]
        st = v < 0.0025
        t = np.where(st, 0, DS / np.maximum(v, 1e-3))
        E = np.where(st, 0, DS * e)
        tc, ec = DS / 0.0055, DS * 38 / 0.0055
        return np.where(st, STUCK_T + tc, t), np.where(st, STUCK_T * 25 + ec, E), st, T[..., 0]

    def obs(self):
        i = self.i
        r = self.r
        f = np.zeros((self.n, NF))
        f[:, 0] = self.slope[:, i] / 15
        f[:, 1:3] = (self.slope[:, i + 1 : i + 5 : 2] + r.normal(0, 1.0, (self.n, 2))) / 15
        f[np.arange(self.n), 3 + self.cue[:, i]] = 1
        f[np.arange(self.n), 6 + self.mode] = 1
        f[:, 9:15] = self.hist
        f[:, 15] = self.cue[:, max(0, i - 3) : i + 1].mean(1) - 1
        f[:, 16] = self.cue[:, i + 1 : i + 4].mean(1) - 1
        return f.astype(np.float32)

    def step(self, a):
        t, E, st, pr = self.costs(self.i)
        k = np.arange(self.n)
        sw = a != self.mode
        t, E, st, pr = t[k, a] + T_SW * sw, E[k, a] + E_SW * sw, st[k, a], pr[k, a]
        ms = np.clip(1 - pr + 0.05 * self.r.normal(size=self.n), 0, 1)
        h = self.hist
        h[:, 3:5] = h[:, 0:2]
        h[:, 0], h[:, 1] = ms, self.slope[:, self.i] / 15
        h[:, 2] = a
        h[:, 5] = 0.8 * h[:, 5] + 0.2 * (ms - 0.012 * self.slope[:, self.i])
        c = t * W_T + E * W_E
        self.cost += np.stack([c, t, E], 1)
        self.stuck += st
        self.sw += sw
        self.used[k, a] += 1
        self.mode = a
        self.i += 1
        return -c / COST0, self.i >= NSEG


def rollout(policy, B, n, seed, cue=0.7):
    e = Traverse(B, n, seed, cue)
    while e.i < NSEG:
        e.step(policy(e))
    return dict(
        cost=e.cost[:, 0],
        time_h=e.cost[:, 1] / 3600,
        energy_kJ=e.cost[:, 2] / 1000,
        stuck=e.stuck,
        switches=e.sw,
        share=e.used / NSEG,
    )


def fixed(m):
    return lambda e: np.full(e.n, m)


def rule(e, up=0.45, down=0.18):
    """Engineering rule: leave rolling when slip is high, return when the slope is gentle again; crawl if walking also slips."""
    a, s, sl = e.mode.copy(), e.hist[:, 0], e.slope[:, e.i]
    a = np.where((a == 0) & ((s > up) | (sl > 17)), 1, a)
    a = np.where((a == 1) & (s > 0.6), 2, a)
    return np.where((a > 0) & (sl < 6) & (s < down + 0.3), 0, a)


def oracle(B, n, seed, cue=0.7):
    """Dynamic programming with full knowledge of soil and slope: the lowest cost any policy could reach."""
    e = Traverse(B, n, seed, cue)
    C = []
    for i in range(NSEG):
        t, E, st, _ = e.costs(i)
        C.append(t * W_T + E * W_E)
    SW = T_SW * W_T + E_SW * W_E
    V = np.zeros((n, 3))
    P = []
    for i in reversed(range(NSEG)):
        Q = C[i] + V
        best = Q.min(1, keepdims=True) + SW
        P.append(np.where(Q <= best, np.arange(3), Q.argmin(1)[:, None]))
        V = np.minimum(Q, best)
    P = P[::-1]
    return rollout(lambda e: P[e.i][np.arange(e.n), e.mode], B, n, seed, cue)
