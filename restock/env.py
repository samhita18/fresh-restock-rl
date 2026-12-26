"""The decision problem: a store restocks K fresh products that share one paid delivery.

Every evening: 1) send a truck or not (fixed fee), 2) how much of each product to load.
The truck arrives two mornings later. Stock spoils after `shelf_life` days on the shelf.

    profit = margin x units sold - unit cost x units spoiled - holding cost - truck fees

Many stores are simulated at once as numpy arrays of shape (stores, K).
"""
import os
from dataclasses import dataclass

import numpy as np

from .data import DATA, ROOT  # noqa: F401 (ROOT is re-exported)

K = 8                                       # products per truck
LEAD = 2                                    # days from order to shelf


@dataclass(frozen=True)
class Config:
    """Money is in units of the selling price. These are assumptions: the dataset has no costs."""
    shelf_life: int = 5
    margin: float = 0.4                     # price 1.0, unit cost 0.6
    holding: float = 0.005                  # per unit per day
    fee: float = 0.15                       # truck fee, as a share of the store's average daily sales
    freshest_first: float = 0.5             # share of customers who take the freshest item, not the oldest


class Panel:
    """Demand, forecasts and features for every product and day, plus the groups of K products that share a truck."""

    def __init__(self, path=os.path.join(DATA, "ready.npz")):
        z = np.load(path)
        for k in z.files:
            setattr(self, k, z[k])
        rng = np.random.default_rng(1)
        groups = []
        for s in np.unique(self.store):
            i = rng.permutation(np.flatnonzero(self.store == s))
            groups += [i[k:k + K] for k in range(0, len(i) - K + 1, K)]
        groups = np.array(groups)
        held_out = self.test[groups[:, 0]]
        self.train_groups, self.test_groups = groups[~held_out], groups[held_out]


class RestockEnv:
    def __init__(self, panel, cfg=Config()):
        self.p, self.cfg = panel, cfg

    def reset(self, groups, day):
        """groups: (n, K) product rows; day: first evening, one number or one per store"""
        self.g = groups
        n = len(groups)
        self.t = np.broadcast_to(np.asarray(day), (n,)).copy()
        base = self.base()
        self.stock = np.zeros((n, K, self.cfg.shelf_life), np.float32)      # [..., age], age 0 = arrived this morning
        self.stock[..., 0] = base
        self.transit = base.copy()                                          # arrives tomorrow morning
        self.since = np.zeros(n, np.float32)                                # days since the last truck was sent
        self.fee = self.cfg.fee * base.sum(1)
        self.sold, self.spoiled, self.demand, self.fees = (np.zeros(n) for _ in range(4))
        self.profit, self.trucks, self.days = np.zeros(n), np.zeros(n), 0
        return self

    # what a policy may look at ---------------------------------------------------------------
    def _at(self, a, t=None):
        return a[self.g, (self.t if t is None else t)[:, None]]

    def base(self):     return self._at(self.p.base)          # 14-day average demand
    def sd(self):       return self._at(self.p.sd)
    def forecast(self): return self._at(self.p.forecast)      # (n, K, 4): the next 4 days
    def share(self):
        b = self.base()
        return b / b.sum(1, keepdims=True)

    def observe(self):
        b = self.base()[..., None]
        week = self.p.dow[self.t] * 2 * np.pi / 7
        store = np.stack([np.sin(week), np.cos(week), np.minimum(self.since, 7) / 4], 1)
        arrival = np.minimum(self.t + LEAD, self.p.demand.shape[1] - 1)
        return np.concatenate([
            self.stock / b, self.transit[..., None] / b, self.forecast() / b, self.sd()[..., None] / b, np.log(b),
            self._at(self.p.demand)[..., None] / b, self._at(self.p.discount)[..., None],
            self._at(self.p.discount, arrival)[..., None], np.repeat(store[:, None], K, 1),
            self.share()[..., None] * K], 2).astype(np.float32)

    # one day ---------------------------------------------------------------------------------
    def step(self, send, load):
        """send: (n,) bool; load: (n, K) units, ignored where no truck is sent. Returns the day's profit per store."""
        c = self.cfg
        send = np.asarray(send, bool)
        load = np.maximum(load, 0) * send[:, None]
        self.t = self.t + 1
        stock = np.concatenate([self.transit[..., None], self.stock[..., :-1]], 2)
        self.transit = load.astype(np.float32)
        demand = self._at(self.p.demand)
        sold = np.zeros_like(demand)
        for ages, want in ((range(c.shelf_life), demand * c.freshest_first),
                           (range(c.shelf_life - 1, -1, -1), None)):
            left = demand - sold if want is None else want.copy()
            for a in ages:
                take = np.minimum(stock[..., a], left)
                stock[..., a] -= take
                left -= take
                sold += take
        spoiled = stock[..., -1].copy()     # last day of shelf life is over
        stock[..., -1] = 0
        self.stock = stock
        fee = self.fee * send
        profit = (c.margin * sold - (1 - c.margin) * spoiled - c.holding * stock.sum(2)).sum(1) - fee
        self.since = np.where(send, 0, self.since + 1).astype(np.float32)
        self.last = dict(demand=demand, sold=sold, spoiled=spoiled, profit=profit)
        self.sold += sold.sum(1); self.spoiled += spoiled.sum(1); self.demand += demand.sum(1)
        self.fees += fee; self.profit += profit; self.trucks += send; self.days += 1
        return profit


def simulate(policy, panel, groups, start, days, cfg=Config()):
    env = RestockEnv(panel, cfg).reset(groups, start)
    for _ in range(days):
        env.step(*policy(env))
    return env


def score(env):
    d = env.demand.sum()
    return dict(profit=env.profit.sum() / d, service=env.sold.sum() / d,
                waste=env.spoiled.sum() / (env.sold.sum() + env.spoiled.sum()),
                trucks_per_week=7 * env.trucks.mean() / env.days)


SPLIT_DAY = 60
TRAIN_WINDOW = (16, 40)                     # (first evening, days) used to tune rules and pick checkpoints
TEST_WINDOW = (60, 33)
