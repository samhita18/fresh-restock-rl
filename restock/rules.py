"""The ordering rules RL has to beat. Each is grid-searched on training stores and days.

All of them load each product up to  forecast demand until the next delivery + safety stock,  and differ in
when they send the truck:
    fixed_days      every R days
    minimum_order   when the order is big enough
    lost_sales      when the sales expected to be lost by waiting one more day outweigh the fee
"""
import itertools
import math

import numpy as np

from .env import TRAIN_WINDOW, Config, score, simulate

_cdf = np.vectorize(lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))), otypes=[float])


def order_up_to(env, cover, safety):
    """units needed to cover the lead time plus `cover` more days"""
    f = env.forecast()
    need = f[..., 0] + f[..., 1] + min(cover, 1) * f[..., 2] + min(max(cover - 1, 0), 1) * f[..., 3] \
        + max(cover - 2, 0) * f.mean(2)
    need = need + safety * env.sd() * math.sqrt(1 + cover)
    return np.maximum(need - env.stock.sum(2) - env.transit, 0)


def fixed_days(R, cover, safety):
    return lambda env: (env.since >= R - 1, order_up_to(env, cover, safety))


def minimum_order(size, cover, safety):
    def policy(env):
        q = order_up_to(env, cover, safety)
        return q.sum(1) > size * env.base().sum(1), q
    return policy


def lost_sales(ratio, cover, safety):
    def policy(env):
        f, sd = env.forecast(), 1.4 * env.sd() + 0.05
        left = env.stock.sum(2) + env.transit - f[..., 0] - f[..., 1]
        u = (f[..., 2] - left) / sd
        lost = sd * (u * _cdf(u) + np.exp(-u * u / 2) / math.sqrt(2 * math.pi))
        return env.cfg.margin * lost.sum(1) > ratio * env.fee, order_up_to(env, cover, safety)
    return policy


# wide enough that no rule's best setting sits on the edge of its range (checked by tests/test_results.py)
COVER, SAFETY = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3, 3.5], [-1, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4]
RULES = {
    "fixed_days": (fixed_days, [[1, 2, 3, 4, 5], COVER, SAFETY]),
    "minimum_order": (minimum_order, [[0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2, 2.3, 2.6, 3, 3.5], COVER, SAFETY]),
    "lost_sales": (lost_sales, [[0.3, 0.6, 1, 1.5, 2, 2.6, 3.2, 4, 5, 6.5, 8, 11, 15], COVER, SAFETY]),
}
NAMES = {"fixed_days": "Fixed delivery days", "minimum_order": "Minimum order size",
         "lost_sales": "Expected lost sales", "rl": "RL agent (PPO)"}


def tune(panel, cfg=Config()):
    """best parameters of each rule on the training stores: {name: (params, train profit)}"""
    out = {}
    for name, (make, grid) in RULES.items():
        runs = ((score(simulate(make(*p), panel, panel.train_groups[:300], *TRAIN_WINDOW, cfg))["profit"], p)
                for p in itertools.product(*grid))
        best = max(runs, key=lambda r: r[0])
        out[name] = (best[1], best[0])
    return out
