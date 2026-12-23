"""One cycle of wheel-walking and of crawling, and the motion of every wheel.  Writes ../figures/steps.png."""

from animate import *

P_ = performance(SOILS["loose ejecta"], np.array([10.0]))[:, 0]
fig = plt.figure(figsize=(7.2, 4.9))
g = fig.add_gridspec(3, 15, height_ratios=(1, 1, 1.6))
for r, (m, n) in enumerate(((1, 2), (2, 4))):
    for j in range(n + 1):
        a = fig.add_subplot(g[r, 3 * j : 3 * j + 3])
        x, ph, lk = wheels(m, (j + (0.5 if j < n else -1e-3)) / n * T_CYC[m], P_[m, 0], P_[m, 1])
        a.fill_between([-0.2, 1.22], 0, -0.12, color="#E3DACB", lw=0)
        a.axvline(0, color=C["grey"], ls=":", lw=0.8, zorder=0)
        Rover(a, col[m]).put(x, ph, lk if j < n else np.ones(4, bool), np.eye(2), np.zeros(2))
        a.set(xlim=(-0.2, 1.22), ylim=(-0.12, 0.92), aspect="equal")
        noaxis(a)
        a.set_title(f"push {j + 1}" if j < n else "end of cycle", fontsize=8)
        j == 0 and (a.set_ylabel(MODES[m], color=col[m], fontsize=8.5), letter(a, "ab"[r]))
a = fig.add_subplot(g[0, 9:])
noaxis(a)
a.text(
    0.12,
    0.5,
    "white wheel: moves\ndark wheel: locked, acts as an anchor\npale wheel: far side",
    va="center",
    fontsize=8.5,
    linespacing=1.5,
    transform=a.transAxes,
)
for m in range(3):
    a = fig.add_subplot(g[2, 5 * m : 5 * m + 5])
    t = np.linspace(0, 45, 900)
    X = np.array([wheels(m, q, P_[m, 0], P_[m, 1])[0] - [0, BASE, 0, BASE] for q in t])
    for w, (l, s, c) in enumerate(
        (
            ("far rear", ":", C["grey"]),
            ("far front", "-.", C["orange"]),
            ("near rear", "--", C["green"]),
            ("near front", "-", C["blue"]),
        )
    ):
        a.plot(t, 100 * X[:, w], ls=s, color=c, label=l)
    a.set(
        xlim=(0, 45),
        ylim=(-6, 75),
        xlabel="time [s]",
        title=f"{MODES[m]}: {100 * P_[m, 1]:.1f} cm/s",
    )
    a.title.set_color(col[m])
    m == 0 and a.set_ylabel("wheel moved by [cm]")
    letter(a, "cde"[m])
    m == 0 and a.legend(fontsize=7.5, loc="upper left")
    print(
        MODES[m],
        "after 45 s",
        (100 * X[-1]).round(1),
        "ratio",
        P_[m, 0].round(2),
        "slide per push",
        round(100 * STROKE * (1 - P_[m, 0]) / max(2 * m, 1), 2),
        "cm",
    )
fig.savefig(f"{F}/steps.png")
