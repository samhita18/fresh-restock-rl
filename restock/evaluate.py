"""Score the trained agents and the tuned rules on held-out stores and later days.

    python -m restock.evaluate        # -> results/results.json, results/results.md, figures, data/demo.npz
"""
import glob
import json
import os

import numpy as np

from .env import ROOT, TEST_WINDOW, Config, Panel, score, simulate
from .policy import Agent
from .rules import NAMES, RULES, tune

SETTINGS = {
    "default": ("Default costs", Config()),
    "cheap_truck": ("Truck fee halved", Config(fee=0.075)),
    "expensive_truck": ("Truck fee doubled", Config(fee=0.3)),
    "short_life": ("Shelf life 3 days, not 5", Config(shelf_life=3)),
    "low_margin": ("Margin 25%, not 40%", Config(margin=0.25)),
}
OUT = os.path.join(ROOT, "results")


def gap(a, b, store_of, n=2000):
    """profit of a minus b per unit of demand, with a 95% interval from resampling whole stores"""
    ids, ix = np.unique(store_of, return_inverse=True)
    diff = np.bincount(ix, a.profit - b.profit)
    dem = np.bincount(ix, a.demand)
    r = np.random.default_rng(0).integers(0, len(ids), (n, len(ids)))
    boot = diff[r].sum(1) / dem[r].sum(1)
    return dict(diff=diff.sum() / dem.sum(), percent=100 * (a.profit.sum() / b.profit.sum() - 1),
                ci=np.percentile(boot, [2.5, 97.5]).tolist(), stores_better=float((diff > 0).mean()))


def mixed(when, load):
    """send trucks when one policy says so, but load what the other one would"""
    return lambda env: (when(env)[0], load(env)[1])


def main():
    p = Panel()
    te = p.test_groups
    store_of = p.store[te[:, 0]]
    run = lambda policy, cfg=Config(): simulate(policy, p, te, *TEST_WINDOW, cfg)
    res = dict(train_groups=len(p.train_groups), test_groups=len(te), test_stores=len(np.unique(store_of)),
               products=int(p.demand.shape[0]), settings={})
    for tag, (label, cfg) in SETTINGS.items():
        files = sorted(glob.glob(os.path.join(ROOT, "models", f"{tag}_s*.npz")))
        if not files:
            continue
        rules = tune(p, cfg)
        sims = {n: run(RULES[n][0](*prm), cfg) for n, (prm, _) in rules.items()}
        agents = [run(Agent(f), cfg) for f in files]
        res["settings"][tag] = dict(
            label=label, seeds=len(files),
            rules={n: dict(params=rules[n][0], train_profit=rules[n][1], **score(s)) for n, s in sims.items()},
            rl=[score(a) for a in agents],
            rl_train_profit=[json.load(open(f[:-4] + ".json"))["train_profit"] for f in files],
            vs={n: [gap(a, s, store_of) for a in agents] for n, s in sims.items()})
        if tag != "default":
            continue
        # the seed that ships in the API is the one with the best TRAINING profit
        pick = int(np.argmax(res["settings"][tag]["rl_train_profit"]))
        best_rule = max(rules, key=lambda n: rules[n][1])
        agent, rule = Agent(files[pick]), RULES[best_rule][0](*rules[best_rule][0])
        res["shipped"] = dict(model=os.path.basename(files[pick]), seed=pick, best_rule=best_rule, params=rules[best_rule][0])
        res["where_from"] = {
            "RL timing, rule loads": gap(run(mixed(agent, rule)), sims[best_rule], store_of),
            "Rule timing, RL loads": gap(run(mixed(rule, agent)), sims[best_rule], store_of),
            "RL timing and loads": gap(agents[pick], sims[best_rule], store_of)}
        # what the best rule would earn if it knew the future exactly
        real, D = p.forecast, p.demand
        T = D.shape[1]
        p.forecast = np.stack([D[:, np.minimum(np.arange(T) + h, T - 1)] for h in range(1, 5)], 2)
        perfect = tune(p, cfg)
        top = max(perfect, key=lambda n: perfect[n][1])
        res["perfect_forecast"] = dict(rule=top, **score(run(RULES[top][0](*perfect[top][0]), cfg)))
        p.forecast = real
        export_demo(p, files[pick], rules, best_rule)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "results.md"), "w").write(table(res))
    figure(res)
    print(table(res))


def export_demo(p, model, rules, best_rule, n=12):
    """a small slice of held-out stores, so the API and dashboard run without the full download"""
    ids, first = np.unique(p.store[p.test_groups[:, 0]], return_index=True)
    pick = np.random.default_rng(0).choice(first, n, replace=False)       # random stores, not hand-picked ones
    g = p.test_groups[np.sort(pick)]
    rows = g.reshape(-1)
    np.savez_compressed(os.path.join(ROOT, "api", "demo.npz"),
                        **{k: getattr(p, k)[rows] for k in ("demand", "forecast", "base", "sd", "discount", "store", "product", "test")},
                        dow=p.dow, dates=p.dates)
    np.savez(os.path.join(ROOT, "api", "agent.npz"), **np.load(model))
    json.dump(dict(rules={k: v[0] for k, v in rules.items()}, best_rule=best_rule), open(os.path.join(ROOT, "api", "rules.json"), "w"))


def table(res):
    d = res["settings"]["default"]
    f = lambda s, k: np.mean([x[k] for x in s])
    L = ["| Policy | Profit per unit of demand | Demand served | Spoiled | Trucks per week |", "|---|---|---|---|---|"]
    for n, s in d["rules"].items():
        L.append(f"| {NAMES[n]} | {s['profit']:.4f} | {s['service']:.1%} | {s['waste']:.1%} | {s['trucks_per_week']:.2f} |")
    r = d["rl"]
    L.append(f"| **RL agent, mean of {len(r)} seeds** | **{f(r, 'profit'):.4f}** ± {np.std([x['profit'] for x in r], ddof=1):.4f} | {f(r, 'service'):.1%} | {f(r, 'waste'):.1%} | {f(r, 'trucks_per_week'):.2f} |")
    if "perfect_forecast" in res:
        s = res["perfect_forecast"]
        L.append(f"| _Best rule if it knew the future_ | _{s['profit']:.4f}_ | _{s['service']:.1%}_ | _{s['waste']:.1%}_ | _{s['trucks_per_week']:.2f}_ |")
    L += ["", "| RL compared with | Extra profit, mean (range over seeds) | Seeds whose 95% interval is above 0 | Stores where RL earns more |", "|---|---|---|---|"]
    for n, v in d["vs"].items():
        pc = [x["percent"] for x in v]
        L.append(f"| {NAMES[n]} | {np.mean(pc):+.1f}% ({min(pc):+.1f}% to {max(pc):+.1f}%) | {sum(x['ci'][0] > 0 for x in v)} of {len(v)} | {np.mean([x['stores_better'] for x in v]):.0%} |")
    L += ["", "| Cost setting | " + " | ".join("vs " + NAMES[n].lower() for n in d["vs"]) + " |", "|---|" + "---|" * len(d["vs"])]
    for s in res["settings"].values():
        L.append(f"| {s['label']} ({s['seeds']} seed{'s' * (s['seeds'] > 1)}) | " + " | ".join(f"{np.mean([x['percent'] for x in v]):+.1f}%" for v in s["vs"].values()) + " |")
    if "where_from" in res:
        L += ["", f"| Swap test (against {NAMES[res['shipped']['best_rule']].lower()}, shipped agent) | Extra profit | 95% interval, profit per unit |", "|---|---|---|"]
        for k, v in res["where_from"].items():
            L.append(f"| {k} | {v['percent']:+.1f}% | {v['ci'][0]:+.4f} to {v['ci'][1]:+.4f} |")
    return "\n".join(L) + "\n"


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = res["settings"]["default"]
    names = list(d["rules"]) + ["rl"]
    val = [d["rules"][n]["profit"] for n in d["rules"]] + [np.mean([x["profit"] for x in d["rl"]])]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh([NAMES[n] for n in names][::-1], val[::-1], color=["#1f7a4d"] + ["#b8bfb5"] * (len(names) - 1), height=0.6)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.set_xlim(0, max(val) * 1.14)
    ax.set_xlabel("Profit per unit of demand, held-out stores")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "profit.png"), dpi=160)

    fig, ax = plt.subplots(figsize=(7, 3))
    for f in sorted(glob.glob(os.path.join(ROOT, "models", "default_s*.json"))):
        c = np.array(json.load(open(f))["curve"])
        ax.plot(c[:, 0], c[:, 1], color="#1f7a4d", lw=1.2, alpha=0.7, label="RL seeds" if f.endswith("s0.json") else None)
    best = max(d["rules"].values(), key=lambda r: r["train_profit"])
    ax.axhline(best["train_profit"], color="#555", ls="--", lw=1, label="Best tuned rule")
    ax.set_xlabel("PPO updates"); ax.set_ylabel("Profit per unit\n(training stores)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "learning_curve.png"), dpi=160)


if __name__ == "__main__":
    main()
