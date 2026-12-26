"""Train the agent with PPO (proximal policy optimisation).

    python -m restock.ppo --seed 0
    python -m restock.ppo --seed 0 --fee 0.3 --tag fee0.3
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

from .env import ROOT, SPLIT_DAY, TRAIN_WINDOW, Config, Panel, RestockEnv, score, simulate
from .policy import Agent, start_point

GAMMA, LAMBDA, CLIP, EPOCHS, BATCH = 0.97, 0.95, 0.2, 4, 1024
STORES, DAYS = 512, 28                      # parallel stores and days per update


class Net(nn.Module):
    def __init__(self, dim, m, width=96):
        super().__init__()
        self.m = m
        self.item = nn.Sequential(nn.Linear(dim, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.store = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh())
        self.load = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.send, self.value = nn.Linear(width, 1), nn.Linear(width, 1)
        self.log_std = nn.Parameter(torch.tensor(-1.0))
        self.load[-1].weight.data *= 0.01   # start close to a sensible order, then learn the rest
        self.send.weight.data *= 0.01

    def pool(self, obs, share):
        h = self.item(obs)
        return h, self.store(torch.cat([(h * share[..., None]).sum(1), h.max(1).values], 1))

    def policy(self, obs, share):
        h, c = self.pool(obs, share)
        load = self.load(torch.cat([h, c[:, None].expand(-1, h.shape[1], -1)], 2))[..., 0]
        return start_point(obs, self.m) + load, self.send(c)[:, 0]

    def critic(self, obs, share):
        return self.value(self.pool(obs, share)[1])[:, 0]

    def log_prob(self, obs, share, send, load):
        mean, logit = self.policy(obs, share)
        lp_load = (-(load - mean) ** 2 / 2 / self.log_std.exp() ** 2 - self.log_std).sum(1)
        return -fn.binary_cross_entropy_with_logits(logit, send, reduction="none") + send * lp_load, logit

    def weights(self):
        return {k: v.detach().numpy().copy() for k, v in self.state_dict().items()}


def advantages(reward, value):
    """generalised advantage estimation; the last value stands in for all days after the window"""
    adv, g = torch.zeros_like(reward), 0.0
    for t in range(len(reward) - 1, -1, -1):
        g = reward[t] + GAMMA * value[t + 1] - value[t] + GAMMA * LAMBDA * g
        adv[t] = g
    return adv


def collect(env, panel, actor, critic, rng):
    groups = panel.train_groups[rng.integers(0, len(panel.train_groups), STORES)]
    env.reset(groups, rng.integers(14, SPLIT_DAY - DAYS - 1, STORES))
    scale = env.base().sum(1)
    log = [[] for _ in range(5)]
    for _ in range(DAYS):
        obs, share = torch.from_numpy(env.observe()), torch.from_numpy(env.share().astype(np.float32))
        mean, logit = actor.policy(obs, share)
        load = mean + actor.log_std.exp() * torch.randn_like(mean)
        send = (torch.rand(STORES) < logit.sigmoid()).float()
        r = env.step(send.numpy() > 0, load.clamp(min=0).numpy() * env.base()) / scale
        for l, v in zip(log, (obs, share, send, load, torch.from_numpy(r.astype(np.float32)))):
            l.append(v)
    log[0].append(torch.from_numpy(env.observe())); log[1].append(torch.from_numpy(env.share().astype(np.float32)))
    obs, share, send, load, reward = map(torch.stack, log)
    value = critic.critic(obs.flatten(0, 1), share.flatten(0, 1)).reshape(DAYS + 1, STORES)
    adv = advantages(reward, value)
    ret = (adv + value[:-1]).flatten()
    adv = adv.flatten()
    return (obs[:-1].flatten(0, 1), share[:-1].flatten(0, 1), send.flatten(), load.flatten(0, 1),
            (adv - adv.mean()) / adv.std(), ret)


def train(panel, cfg, seed, updates, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = RestockEnv(panel, cfg)
    dim = env.reset(panel.train_groups[:2], 20).observe().shape[-1]
    actor, critic = Net(dim, cfg.shelf_life), Net(dim, cfg.shelf_life)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()])
    best, curve, t0 = -9, [], time.time()
    for it in range(updates):
        left = 1 - it / updates
        opt.param_groups[0]["lr"] = 6e-4 * left + 2e-5
        with torch.no_grad():
            obs, share, send, load, adv, ret = collect(env, panel, actor, critic, rng)
            old = actor.log_prob(obs, share, send, load)[0]
        for _ in range(EPOCHS):
            for i in torch.randperm(len(send)).split(BATCH):
                lp, logit = actor.log_prob(obs[i], share[i], send[i], load[i])
                ratio = (lp - old[i]).clamp(-5, 5).exp()
                gain = torch.min(ratio * adv[i], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[i]).mean()
                entropy = torch.distributions.Bernoulli(logits=logit).entropy().mean()
                loss = -gain - 0.005 * left * entropy + 0.5 * ((critic.critic(obs[i], share[i]) - ret[i]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt.step()
        if (it + 1) % 10 == 0 or it + 1 == updates:       # keep the best checkpoint, judged on TRAINING stores
            s = score(simulate(Agent(actor.weights()), panel, panel.train_groups[:300], *TRAIN_WINDOW, cfg))
            curve.append([it + 1, s["profit"]])
            if s["profit"] > best:
                best = s["profit"]
                np.savez(out + ".npz", **{k: v for k, v in actor.weights().items() if not k.startswith(("value", "log_std"))})
            print(f"{it + 1:4d} {time.time() - t0:5.0f}s  " + "  ".join(f"{k} {v:.4f}" for k, v in s.items()), flush=True)
    json.dump(dict(seed=seed, train_profit=best, curve=curve), open(out + ".json", "w"))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--updates", type=int, default=160)
    a.add_argument("--tag", default="default", help="name of the cost setting")
    a.add_argument("--threads", type=int, default=1)
    for k in ("fee", "margin", "shelf_life"):
        a.add_argument("--" + k, type=type(getattr(Config, k)), default=getattr(Config, k))
    a = a.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    train(Panel(), Config(fee=a.fee, margin=a.margin, shelf_life=a.shelf_life), a.seed, a.updates,
          os.path.join(ROOT, "models", f"{a.tag}_s{a.seed}"))
