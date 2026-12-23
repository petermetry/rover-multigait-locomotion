"""The three gaits on the same slope (../figures/three_gaits.gif) and one traverse with the learned policy (../figures/traverse.gif)."""

import json, sys, torch
from plotstyle import *
from run import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
col = [C["blue"], C["orange"], C["green"]]
R_W, BASE, BAND = 0.125, 0.75, 0.20


class Rover:
    """Side view of a four-wheel rover.  The far wheels are drawn paler; a locked wheel is filled dark."""

    def __init__(self, ax, c, k=1.0):
        self.k = k
        self.legs = [ax.plot([], [], color="#666", lw=2.2, zorder=3)[0] for _ in range(4)]
        self.wh = [ax.fill([0], [0], fc="w", ec="k", lw=1.1, zorder=z)[0] for z in (4, 4, 6, 6)]
        self.sp = [ax.plot([], [], color="k", lw=0.8, zorder=z)[0] for z in (4, 4, 6, 6)]
        self.body = ax.fill([0], [0], fc=c, ec="k", lw=0.9, zorder=5)[0]

    def put(self, xw, phi, lock, T, o):
        """xw, phi, lock: position along the slope, rotation and state of the wheels far-rear, far-front, near-rear, near-front."""
        k, xb = self.k, np.mean(xw)
        q = np.array(
            [
                [-0.33, 0.30],
                [0.33, 0.30],
                [0.33, 0.46],
                [0.16, 0.46],
                [0.16, 0.66],
                [0.10, 0.66],
                [0.10, 0.46],
                [-0.33, 0.46],
            ]
        )
        self.body.set_xy((q * k + [xb, 0]) @ T.T + o)
        t = np.linspace(0, 2 * np.pi, 30)
        for i in range(4):
            far = (
                np.array([0.10, 0.05]) * k * (i < 2)
            )  # the far side is shifted a little so that it can be seen
            c = np.array([xw[i], R_W * k]) + far
            self.wh[i].set_xy((c + R_W * k * np.c_[np.cos(t), np.sin(t)]) @ T.T + o)
            self.wh[i].set_facecolor(
                ("#555" if i > 1 else "#999") if lock[i] else ("w" if i > 1 else "#E4E4E4")
            )
            a = phi[i] + np.array([0, np.pi / 2])
            e = 0.85 * R_W * k * np.c_[np.cos(a), np.sin(a)]
            self.sp[i].set_data(
                *(np.r_[c - e[:1], c + e[:1], [[np.nan] * 2], c - e[1:], c + e[1:]] @ T.T + o).T
            )
            self.legs[i].set_data(
                *(
                    np.array([c, [xb + (0.28 if i % 2 else -0.28) * k + far[0], 0.38 * k + far[1]]])
                    @ T.T
                    + o
                ).T
            )


def wheels(mode, t, ratio, v):
    """Wheel positions, rotations and locks at time t.  The model fixes the stroke, the cycle time and the slide d of the anchors."""
    x0 = np.array([0.0, BASE, 0.0, BASE])
    if mode == 0:
        return x0 + v * t, np.full(4, -V_ROLL * t / R_W), np.zeros(4, bool)
    n = 2 if mode == 1 else 4
    d = STROKE * (1 - ratio) / n
    group = (
        np.array([0, 1, 0, 1]) if mode == 1 else np.array([1, 0, 3, 2])
    )  # the turn in which each wheel moves
    c, f = divmod(t / T_CYC[mode], 1.0)
    turn, u = int(f * n), f * n % 1
    u = 0.5 - 0.5 * np.cos(np.pi * u)
    done = (group < turn).astype(float) + (group == turn) * u  # share of the own stroke
    slid = turn + u - done  # strokes spent as an anchor
    x = x0 + c * STROKE * ratio + done * (STROKE - d) - slid * d
    return x, -(c + done) * STROKE / R_W, group != turn


def three_gaits(slope=10.0, name="loose ejecta", tmax=170, n=170):
    P_ = performance(SOILS[name], np.array([slope]))[:, 0]
    print(
        name,
        slope,
        "deg: progress ratio, speed [cm/s], energy [kJ/m]",
        [(round(a, 2), round(100 * b, 2), round(e / 1000, 2)) for a, b, e in P_],
    )
    fig = plt.figure(figsize=(8.0, 4.8), dpi=100)
    g = fig.add_gridspec(3, 2, width_ratios=(2.1, 1))
    A, B = [fig.add_subplot(g[i, 0]) for i in range(3)], fig.add_subplot(g[:, 1])
    a = np.radians(slope)
    T = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    RV, tx, ln = [], [], []
    for i, ax in enumerate(A):
        g_ = np.array([[-0.6, 0], [3.4, 0]]) @ T.T
        ax.fill_between(g_[:, 0], g_[:, 1], -1, color="#E3DACB", lw=0)
        for m in np.arange(0, 3.3, 0.5):
            p = np.array([m, 0]) @ T.T
            ax.plot([p[0], p[0] + 0.05 * np.sin(a)], [p[1], p[1] - 0.06], color="k", lw=0.8)
        ax.set(xlim=(-0.45, 3.1), ylim=(-0.12, 1.12), aspect="equal")
        noaxis(ax)
        ax.set_title(MODES[i], color=col[i], fontsize=9.5)
        RV.append(Rover(ax, col[i]))
        tx.append(ax.text(0.0, 0.93, "", transform=ax.transAxes, fontsize=8.5, va="top"))
        ln.append(B.plot([], [], color=col[i], ls=LS[i])[0])
    ts = np.linspace(0, tmax, n)
    X = np.array(
        [[wheels(m, t, P_[m, 0], P_[m, 1])[0].mean() - BASE / 2 for t in ts] for m in range(3)]
    )
    B.set(
        xlim=(0, tmax),
        ylim=(0, 1.15 * X.max()),
        xlabel="time [s]",
        ylabel="distance [m]",
        title=f"{name}, {slope:.0f} deg uphill",
    )
    [
        B.text(tmax, X[m, -1] + 0.04, MODES[m], color=col[m], fontsize=8, ha="right", va="bottom")
        for m in range(3)
    ]

    def draw(k):
        for m in range(3):
            x, ph, lk = wheels(m, ts[k], P_[m, 0], P_[m, 1])
            RV[m].put(x, ph, lk, T, np.zeros(2))
            tx[m].set_text(
                "wheels spin, no progress"
                if P_[m, 1] == 0
                else f"{100 * P_[m, 1]:.1f} cm/s, {P_[m, 2] / 1000:.1f} kJ per metre"
            )
            ln[m].set_data(ts[: k + 1], X[m, : k + 1])

    return fig, draw, n


def traverse():
    Z, R = np.load(f"{OUT}/banks.npz"), json.load(open(f"{OUT}/results.json"))
    from tuned_rule import tuned

    te, q = Z["test"], net()
    q.load_state_dict(torch.load(f"{OUT}/dqn_seed0.pt"))
    S = {}
    for l, p in (
        ("tuned rule", tuned(R["results"]["tuned rule"]["thresholds"])),
        ("learned policy", greedy(q)),
    ):
        e, M, K, D = Traverse(te, 40, 4), [], [np.zeros((40, 3))], []
        while e.i < NSEG:
            M.append(p(e))
            e.step(M[-1])
            K.append(e.cost.copy())
            D.append(e.stuck.copy())
        S[l] = np.array(M), np.array(K)[..., 0] / 1000, np.array(D)
    M = S["learned policy"][0]
    k = int(
        np.argsort(
            [len(np.unique(M[:, j])) * 100 + (np.diff(M[:, j]) != 0).sum() for j in range(40)]
        )[-6]
    )
    e = Traverse(te, 40, 4)
    x = np.arange(NSEG) * DS
    sl = e.slope[k, :NSEG]
    z = np.r_[0, np.cumsum(np.tan(np.radians(sl[:-1])) * DS)]
    fig = plt.figure(figsize=(8.0, 4.3), dpi=100)
    g = fig.add_gridspec(2, 1, height_ratios=(1.5, 1))
    A, B = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    st, cut = (
        e.strong[e.soil[k, :NSEG]],
        np.r_[0, np.nonzero(np.diff(e.soil[k, :NSEG]))[0] + 1, NSEG - 1],
    )
    for u, v in zip(cut, cut[1:]):
        A.fill_between(
            x[u : v + 1],
            z[u : v + 1],
            z.min() - 5,
            color=plt.get_cmap("YlOrBr_r")(0.12 + 0.8 * st[u]),
            lw=0,
        )
    A.set(
        xlim=(0, 100),
        ylim=(z.min() - 5, z.max() + 6),
        ylabel="height [m]",
        title="Learned policy on hidden soil (dark = weak).  Blue: rolling, orange: wheel-walking, green: crawling",
        aspect="equal",
    )
    A.set_ylim(z.min() - 4, z.max() + 7)
    trail = [A.plot([], [], color=col[m], lw=3, zorder=4)[0] for m in range(3)]
    RV = Rover(A, col[0], 4.5)
    ln = [
        B.plot([], [], color=c, ls=s, label=l)[0]
        for l, c, s in (("tuned rule", C["grey"], "--"), ("learned policy", C["blue"], "-"))
    ]
    B.set(
        xlim=(0, 100),
        ylim=(0, 1.05 * max(S[l][1][-1, k] for l in S)),
        xlabel="distance [m]",
        ylabel="cost so far [1000 s]",
        title="Cost: time and energy together",
    )
    B.legend(loc="upper left")
    note = A.text(0.005, 0.95, "", transform=A.transAxes, va="top", fontsize=8.5)
    print("traverse", k, {l: (S[l][1][-1, k].round(2), S[l][2][-1, k]) for l in S})

    def draw(i):
        m = M[: i + 1, k]
        for j in range(3):
            trail[j].set_data(x[: i + 1], np.where(m == j, z[: i + 1], np.nan))
        a = np.radians(sl[i])
        T = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        RV.body.set_facecolor(col[m[-1]])
        RV.put(
            np.array([-0.5, 0.5, -0.5, 0.5]) * BASE * 4.5,
            np.full(4, -x[i] * 1.7),
            (
                [False] * 4
                if m[-1] == 0
                else [True, False, True, False] if m[-1] == 1 else [True, True, True, False]
            ),
            T,
            np.array([x[i], z[i]]),
        )
        for h, l in zip(ln, S):
            h.set_data(x[: i + 1], S[l][1][1 : i + 2, k])
        note.set_text(
            f"{MODES[m[-1]]}, slope {sl[i]:.0f} deg, stuck {S['learned policy'][2][i, k]:.0f} times so far"
        )

    return fig, draw, NSEG


if __name__ == "__main__":
    for name, f in (("three_gaits", three_gaits), ("traverse", traverse)):
        fig, draw, n = f()
        movie(f"{F}/{name}.gif", fig, draw, n, fps=14, colors=64)
        plt.close(fig)
