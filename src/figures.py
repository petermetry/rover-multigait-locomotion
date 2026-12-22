"""Tunes the slip rule on the training soils (a fair opponent for the learned policy), then draws the figures."""

import itertools, json, torch
from plotstyle import *
from run import *

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
Z = np.load(f"{OUT}/banks.npz")
tr, te = Z["train"], Z["test"]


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


if "tuned rule" not in R["results"]:
    rng = np.random.default_rng(0)
    best = (1e9, None)
    lo, hi = np.array([0.15, 5, 0.2, 12, 2, 0.15]), np.array([0.7, 20, 0.8, 28, 14, 0.7])
    mu, sd = (lo + hi) / 2, (hi - lo) / 3
    for it in range(14):  # cross-entropy search, as many rollouts as the network's validation used
        W = np.clip(mu + sd * rng.normal(size=(40, 6)), lo, hi)
        J = [rollout(tuned(w), tr, 150, 100 + it)["cost"].mean() for w in W]
        o = np.argsort(J)[:8]
        mu, sd = W[o].mean(0), W[o].std(0) + 0.01 * (hi - lo)
    r = rollout(tuned(mu), te, 600, 9)
    R["results"]["tuned rule"] = {
        **{k: float(np.mean(v)) for k, v in r.items() if k != "share"},
        "cost_se": float(r["cost"].std() / np.sqrt(600)),
        "never_stuck": float((r["stuck"] == 0).mean()),
        "share": r["share"].mean(0).tolist(),
        "thresholds": mu.tolist(),
    }
    Q = []
    for s in range(3):
        q = net()
        q.load_state_dict(torch.load(f"{OUT}/dqn_seed{s}.pt"))
        Q.append(q)
    for c in R["cue"]:
        R["cue"][c]["tuned rule"] = float(rollout(tuned(mu), te, 400, 21, float(c))["cost"].mean())
    a, b = rollout(greedy(Q[0]), te, 600, 9)["cost"], r["cost"]
    R["paired"] = dict(
        mean=float((b - a).mean()),
        ci=float(1.96 * (b - a).std() / np.sqrt(600)),
        wins=float((a < b).mean()),
    )
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
    print(mu, R["results"]["tuned rule"], R["paired"], R["cue"])

col = [C["blue"], C["orange"], C["green"]]
D = Z["named"]
names = list(SOILS)
fig, ax = plt.subplots(2, len(names), figsize=(7.2, 3.9), sharex=True, sharey="row")
for j, n in enumerate(names):
    for m in range(3):
        v, e = D[j, m, :, 1], D[j, m, :, 2]
        ok = v > 0.0025
        ax[0, j].plot(SLOPES[ok], 100 * v[ok], color=col[m], ls=LS[m], label=MODES[m])
        ax[1, j].plot(SLOPES[ok], e[ok] / 1000, color=col[m], ls=LS[m])
        if ok.any() and not ok.all():
            ax[0, j].plot(SLOPES[ok][-1], 100 * v[ok][-1], "x", color=col[m], ms=5)
    ax[0, j].set_title(n)
    ax[1, j].set_xlabel("slope [deg]")
ax[0, 0].set(
    ylabel="speed [cm/s]", yscale="log", yticks=[0.3, 1, 3, 10], yticklabels=["0.3", "1", "3", "10"]
)
ax[1, 0].set(
    ylabel="energy [kJ/m]",
    yscale="log",
    yticks=[0.3, 1, 3, 10],
    yticklabels=["0.3", "1", "3", "10"],
)
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
fig.savefig(f"{F}/gaits.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), width_ratios=(1.25, 1, 1))
K = [
    "always wheel-walking",
    "always crawling",
    "slip threshold rule",
    "tuned rule",
    "learned policy",
    "perfect knowledge",
]
lab = ["always walk", "always crawl", "hand rule", "tuned rule", "learned", "perfect\nknowledge"]
r = R["results"]
for i, k in enumerate(K):
    c = C["blue"] if "learned" in k else C["light"] if "perfect" not in k else "#444"
    ax[0].barh(
        -i,
        r[k]["cost"] / 1000,
        xerr=1.96 * r[k]["cost_se"] / 1000,
        color=c,
        height=0.65,
        error_kw=dict(lw=1, capsize=2),
    )
ax[0].plot(np.array(r["learned policy"]["seeds"]) / 1000, [-4] * 3, "o", color="w", mec="k", ms=3.5)
ax[0].set(
    yticks=-np.arange(6),
    yticklabels=lab,
    xlabel="cost per 100 m traverse [1000 s]",
    title="Cost on 60 unseen soils",
)
b = np.zeros(6)
for m in range(3):
    v = np.array([r[k]["share"][m] for k in K]) * 100
    ax[1].barh(
        -np.arange(6),
        v,
        left=b,
        color=col[m],
        height=0.65,
        hatch=["", "///", "..."][m],
        edgecolor="w",
        lw=0.4,
        label=MODES[m],
    )
    b += v
ax[1].set(yticks=[], xlabel="share of the distance [%]", title="Gaits used")
fig.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=3)
x = [float(c) * 100 for c in R["cue"]]
for k, c, mk, l in (
    ("rule", C["grey"], "s", "hand rule"),
    ("tuned rule", C["orange"], "^", "tuned rule"),
    ("learned", C["blue"], "o", "learned"),
    ("oracle", "#444", "D", "perfect knowledge"),
):
    y = [v[k] / 1000 for v in R["cue"].values()]
    ax[2].plot(x, y, marker=mk, color=c)
    ax[2].text(
        *{"learned": (42, y[-1] - 1.6), "tuned rule": (42, y[0] + 0.5)}.get(l, (0, y[0] + 0.5)),
        l,
        color=c,
        fontsize=8,
    )
ax[2].set(
    xlabel="soil seen correctly by camera [%]",
    ylabel="cost [1000 s]",
    title="Value of a visual cue",
    ylim=(0, 21),
)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/policies.png")
plt.close(fig)

q = net()
q.load_state_dict(torch.load(f"{OUT}/dqn_seed0.pt"))
fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.4), sharex=True, height_ratios=(1.2, 0.6, 1))
e = Traverse(te, 40, 4)
pol = greedy(q)
M, CC = [], [np.zeros(40)]
while e.i < NSEG:
    M.append(pol(e))
    e.step(M[-1])
    CC.append(e.cost[:, 0].copy())
o = Traverse(te, 40, 4)
k = int(
    np.argsort(
        [
            len(np.unique(np.array(M)[:, j])) * 100 + (np.diff(np.array(M)[:, j]) != 0).sum()
            for j in range(40)
        ]
    )[-6]
)
x = np.arange(NSEG) * DS
ax[0].plot(x, o.slope[k, :NSEG], color="#444")
ax[0].fill_between(x, o.slope[k, :NSEG], -8, color=C["light"], alpha=0.4, lw=0)
ax[0].set(ylabel="slope [deg]", title="Slope along one traverse", ylim=(-8, 30))
ax[1].imshow(
    o.strong[o.soil[k, :NSEG]][None],
    cmap="YlOrBr_r",
    vmin=0,
    vmax=1,
    aspect="auto",
    extent=(0, 100, 0, 1),
)
ax[1].set(yticks=[], title="Soil strength, unknown to the rover (dark = weak)")


def modes(p, s):
    z = Traverse(te, 40, 4)
    m = []
    [(m.append(p(z)), z.step(m[-1])) for _ in range(NSEG)]
    return np.array(m)[:, k]


th = R["results"]["tuned rule"]["thresholds"]
for j, (l, m) in enumerate((("tuned rule", modes(tuned(th), 4)), ("learned", np.array(M)[:, k]))):
    cut = np.r_[0, np.nonzero(np.diff(m))[0] + 1, NSEG]
    for u, v in zip(cut, cut[1:]):
        ax[2].barh(
            -j,
            (v - u) * DS,
            left=u * DS,
            height=0.7,
            color=col[m[u]],
            hatch=["", "///", "..."][m[u]],
            edgecolor="w",
            lw=0.4,
        )
ax[2].legend(
    [plt.Rectangle((0, 0), 1, 1, fc=col[g], hatch=["", "///", "..."][g], ec="w") for g in range(3)],
    MODES,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.42),
    ncol=3,
)
ax[2].set(
    yticks=[0, -1],
    yticklabels=["tuned rule", "learned"],
    xlabel="distance [m]",
    title="Gait chosen",
    ylim=(-1.6, 0.6),
)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/traverse.png")
