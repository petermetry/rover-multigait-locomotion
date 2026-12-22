import json, os, time, torch, torch.nn as nn
from env import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
torch.set_num_threads(1)
net = lambda: nn.Sequential(
    nn.Linear(NF, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 3)
)


def greedy(q):
    return lambda e: q(torch.from_numpy(e.obs())).argmax(1).numpy()


def dqn(B, seed, episodes=700, n=64, gam=0.96):
    """Double DQN with n-step=1 targets, learning from 64 parallel traverses at a time."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q, tq = net(), net()
    tq.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), 1e-3)
    N = 200000
    O, O2, A, R = (
        np.zeros((N, NF), np.float32),
        np.zeros((N, NF), np.float32),
        np.zeros(N, np.int64),
        np.zeros(N, np.float32),
    )
    D = np.zeros(N, np.float32)
    p, full, hist, best = 0, 0, [], (1e9, None)
    for ep in range(episodes):
        eps = max(0.03, 0.6 * (1 - ep / (0.5 * episodes)))
        e = Traverse(B, n, rng.integers(2**31), rng.uniform(0.5, 0.9))
        o = e.obs()
        stick = rng.integers(3, size=n)
        while e.i < NSEG:
            with torch.no_grad():
                a = q(torch.from_numpy(o)).argmax(1).numpy()
            stick = np.where(rng.random(n) < 0.2, rng.integers(3, size=n), stick)
            a = np.where(rng.random(n) < eps, stick, a)
            r, d = e.step(a)
            o2 = e.obs()
            k = (p + np.arange(n)) % N
            O[k], O2[k], A[k], R[k], D[k] = o, o2, a, np.clip(r, -20, 0), d
            p += n
            full = min(N, full + n)
            o = o2
            if full > 5000 and e.i % 4 == 0:
                k = rng.integers(full, size=512)
                s, s2, a_, r_, d_ = (torch.from_numpy(x[k]) for x in (O, O2, A, R, D))
                with torch.no_grad():
                    y = r_ + gam * (1 - d_) * tq(s2).gather(1, q(s2).argmax(1, keepdim=True))[:, 0]
                l = nn.functional.smooth_l1_loss(q(s).gather(1, a_[:, None])[:, 0], y)
                opt.zero_grad()
                l.backward()
                opt.step()
                for a1, b1 in zip(tq.parameters(), q.parameters()):
                    a1.data.lerp_(b1.data, 0.01)
        if ep % 20 == 19:
            c = float(rollout(greedy(q), B, 200, 555)["cost"].mean())
            hist.append((ep + 1, c))
            if c < best[0]:
                best = (c, {k: v.clone() for k, v in q.state_dict().items()})
    q.load_state_dict(best[1])
    return q, hist


if __name__ == "__main__":
    t = time.time()
    f = f"{OUT}/banks.npz"
    if not os.path.exists(f):
        np.savez_compressed(
            f,
            train=bank(80, 1),
            test=bank(60, 2),
            named=np.array([performance(s) for s in SOILS.values()]),
        )
    Z = np.load(f)
    tr, te = Z["train"], Z["test"]
    print("banks", round(time.time() - t), flush=True)
    H, Q = {}, []
    for s in range(3):
        q, H[s] = dqn(tr, s)
        Q.append(q)
        torch.save(q.state_dict(), f"{OUT}/dqn_seed{s}.pt")
        print(s, H[s][-1], min(x[1] for x in H[s]), round(time.time() - t), flush=True)
    st = lambda r: {
        **{k: float(np.mean(v)) for k, v in r.items() if k != "share"},
        "cost_se": float(r["cost"].std() / np.sqrt(len(r["cost"]))),
        "never_stuck": float((r["stuck"] == 0).mean()),
        "share": r["share"].mean(0).tolist(),
    }
    POL = {
        "always rolling": fixed(0),
        "always wheel-walking": fixed(1),
        "always crawling": fixed(2),
        "slip threshold rule": rule,
        "learned policy": greedy(Q[0]),
    }
    R = {k: st(rollout(p, te, 600, 9)) for k, p in POL.items()}
    R["perfect knowledge"] = st(oracle(te, 600, 9))
    R["learned policy"]["seeds"] = [float(rollout(greedy(q), te, 600, 9)["cost"].mean()) for q in Q]
    cue = {
        str(c): {
            k: float(rollout(p, te, 400, 21, c)["cost"].mean())
            for k, p in (("rule", rule), ("learned", greedy(Q[0])))
        }
        | {"oracle": float(oracle(te, 400, 21, c)["cost"].mean())}
        for c in (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
    }
    json.dump(dict(results=R, cue=cue, hist=H), open(f"{OUT}/results.json", "w"), indent=1)
    [
        print(
            "%-22s" % k,
            {a: round(b, 2) for a, b in v.items() if isinstance(b, float)},
            np.round(v["share"], 2),
        )
        for k, v in R.items()
    ]
    print(R["learned policy"]["seeds"], cue, round(time.time() - t))
