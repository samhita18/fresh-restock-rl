"""The trained agent, in plain numpy, so serving it does not need PyTorch.

A small network reads each product, a store summary pools all K products, and two heads decide:
send the truck (yes/no) and the load of each product. Training (ppo.py) uses the same architecture in PyTorch.
"""
import numpy as np


def _dense(x, w, name):
    return x @ w[name + ".weight"].T + w[name + ".bias"]


def start_point(obs, m):
    """units (relative to average demand) that would cover about two days beyond the lead time"""
    return obs[..., m + 1] + obs[..., m + 2] + 2 * obs[..., m + 3] - obs[..., :m + 1].sum(-1)


class Agent:
    def __init__(self, weights):
        self.w = dict(np.load(weights)) if isinstance(weights, str) else weights

    def decide(self, obs, share, m):
        """returns P(send truck) per store and load per product, relative to its average demand"""
        w = self.w
        h = np.tanh(_dense(np.tanh(_dense(obs, w, "item.0")), w, "item.2"))
        pooled = np.concatenate([(h * share[..., None]).sum(1), h.max(1)], 1)
        c = np.tanh(_dense(pooled, w, "store.0"))
        both = np.concatenate([h, np.repeat(c[:, None], h.shape[1], 1)], 2)
        load = start_point(obs, m) + _dense(np.tanh(_dense(both, w, "load.0")), w, "load.2")[..., 0]
        return 1 / (1 + np.exp(-_dense(c, w, "send")[:, 0])), np.maximum(load, 0)

    def __call__(self, env):
        p, load = self.decide(env.observe(), env.share(), env.cfg.shelf_life)
        return p > 0.5, load * env.base()
