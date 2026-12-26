"""One demand forecast shared by every policy, so no policy wins by knowing more.

Gradient boosting predicts demand 1-4 days ahead, relative to the product's 14-day average. It is trained only
on training stores and on days before SPLIT, and its features use nothing later than the evening of the forecast,
except the calendar and the planned discount/promotion of the target day, which a retailer sets itself.

    python -m restock.forecast        # -> data/ready.npz
"""
import os

import numpy as np

from .data import DATA

SPLIT = 60                                  # days 0-59 train, 60-96 test
HORIZON = 4


def rolling(D, t, w):
    return D[:, t - w + 1:t + 1].mean(1)


def features(p, t, h):
    """features for predicting day t+h, known on the evening of day t"""
    D, u, n = p["demand"], t + h, len(p["demand"])
    scale = rolling(D, t, 14) + 0.05
    same_day = (D[:, u - 7] + D[:, u - 14 if u >= 14 else u - 7]) / 2
    f = [rolling(D, t, 1) / scale, rolling(D, t, 3) / scale, rolling(D, t, 7) / scale, same_day / scale,
         D[:, t - 13:t + 1].std(1) / scale, scale,
         p["discount"][:, u], p["discount"][:, t - 13:t + 1].mean(1), p["discount"][:, t],
         p["holiday"][:, u], p["activity"][:, u], p["activity"][:, t - 13:t + 1].mean(1),
         np.full(n, p["dow"][u]), p["cat"] % 997]
    return np.stack(f, 1).astype(np.float32), scale


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor

    z = np.load(os.path.join(DATA, "panel.npz"))
    p = {k: z[k] for k in z.files}
    D = p["demand"]
    N, T = D.shape
    rng = np.random.default_rng(0)
    stores = np.unique(p["store"])
    test = np.isin(p["store"], rng.choice(stores, int(0.2 * len(stores)), replace=False))   # whole stores held out
    F = np.zeros((N, T, HORIZON), np.float32)
    for h in range(1, HORIZON + 1):
        X, Y = [], []
        for t in range(14, SPLIT - h):
            s = rng.choice(np.flatnonzero(~test), 9000, replace=False)
            f, scale = features(p, t, h)
            X.append(f[s])
            Y.append((D[s, t + h] / scale[s]).clip(0, 6))
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
        m.fit(np.concatenate(X), np.concatenate(Y))
        for t in range(14, T - h):
            f, scale = features(p, t, h)
            F[:, t, h - 1] = m.predict(f).clip(0) * scale
        ts = range(SPLIT, T - h)
        mae = np.mean([np.abs(F[test, t, h - 1] - D[test, t + h]).mean() for t in ts])
        naive = np.mean([np.abs(rolling(D, t, 7)[test] - D[test, t + h]).mean() for t in ts])
        print(f"{h} day(s) ahead: held-out error {mae:.3f}, 7-day average {naive:.3f}")
    base = np.stack([D[:, max(0, t - 13):max(t + 1, 14)].mean(1) for t in range(T)], 1) + 0.05
    sd = np.stack([D[:, max(0, t - 13):t + 1].std(1) for t in range(T)], 1)
    np.savez(os.path.join(DATA, "ready.npz"), demand=D, forecast=F, base=base.astype(np.float32),
             sd=sd.astype(np.float32), test=test, discount=p["discount"], dow=p["dow"], store=p["store"],
             product=p["product"], dates=p["dates"])


if __name__ == "__main__":
    main()
