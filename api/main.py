"""Restocking service: replay held-out stores, or ask for tonight's decision.

    uvicorn api.main:app --port 8000        # dashboard at /, API docs at /docs
"""
import json
import os

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from restock.env import K, LEAD, TEST_WINDOW, Config, Panel, RestockEnv
from restock.policy import Agent
from restock.rules import NAMES, RULES

HERE = os.path.dirname(__file__)
CFG = Config()
panel = Panel(os.path.join(HERE, "demo.npz"))
groups = np.arange(len(panel.store)).reshape(-1, K)
agent = Agent(os.path.join(HERE, "agent.npz"))
_r = json.load(open(os.path.join(HERE, "rules.json")))
policies = {"rl": agent, **{n: RULES[n][0](*p) for n, p in _r["rules"].items()}}
app = FastAPI(title="Fresh restock RL", description="Decides when to send a delivery truck to a store and what to load.")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/meta")
def meta():
    start, days = TEST_WINDOW
    return dict(stores=[dict(id=i, store=int(panel.store[g[0]]), products=[int(x) for x in panel.product[g]]) for i, g in enumerate(groups)],
                policies=[dict(id=k, name=NAMES[k]) for k in policies], best_rule=_r["best_rule"],
                shelf_life=CFG.shelf_life, margin=CFG.margin, lead_days=LEAD, first_day=str(panel.dates[start + 1]), days=days)


@app.get("/api/replay")
def replay(store: int, policy: str):
    """run one policy on one held-out store, day by day"""
    if policy not in policies:
        raise HTTPException(404, f"unknown policy, choose from {list(policies)}")
    if not 0 <= store < len(groups):
        raise HTTPException(404, f"store must be 0 to {len(groups) - 1}")
    start, days = TEST_WINDOW
    env = RestockEnv(panel, CFG).reset(groups[store:store + 1], start)
    out = []
    for _ in range(days):
        send, load = policies[policy](env)
        sent = bool(send[0])
        fee = float(env.fee[0]) * sent
        profit = float(env.step(send, load)[0])
        x = env.last
        r = lambda a: [round(float(v), 2) for v in a[0]]
        # the truck is ordered the evening before this day's sales; its fee is charged to this day
        out.append(dict(date=str(panel.dates[env.t[0]]), truck=sent, load=r(env.transit[..., None].sum(2)), demand=r(x["demand"]),
                        sold=r(x["sold"]), spoiled=r(x["spoiled"]), stock=r(env.stock.sum(2)), fee=round(fee, 2), profit=round(profit, 3)))
    d = env.demand[0]
    return dict(days=out, summary=dict(profit=float(env.profit[0]), served=float(env.sold[0] / d), spoiled=float(env.spoiled[0]),
                                       lost=float(d - env.sold[0]), trucks=int(env.trucks[0])))


class Item(BaseModel):
    stock_by_age: list[float] = Field(description=f"units on the shelf by age in days, newest first ({CFG.shelf_life} values)",
                                      min_length=CFG.shelf_life, max_length=CFG.shelf_life)
    in_transit: float = Field(0, ge=0, description="units arriving tomorrow morning")
    forecast: list[float] = Field(description="expected demand for the next 4 days", min_length=4, max_length=4)
    average_demand: float = Field(gt=0, description="average daily demand over the last 14 days")
    demand_sd: float = Field(ge=0, description="standard deviation of daily demand over the last 14 days")
    demand_today: float = Field(ge=0)
    discount_today: float = Field(1, gt=0, le=1, description="1 = full price, 0.9 = 10% off")
    discount_on_arrival: float = Field(1, gt=0, le=1)


class Evening(BaseModel):
    weekday: int = Field(ge=0, le=6, description="0 = Monday")
    days_since_truck: int = Field(ge=0)
    items: list[Item] = Field(min_length=K, max_length=K, description=f"exactly {K} products, as in training")


@app.post("/api/decide")
def decide(e: Evening):
    """tonight's decision for a store: send a truck or not, and how much of each product to load"""
    b = np.array([i.average_demand for i in e.items], np.float32)
    share = b / b.sum()
    w = e.weekday * 2 * np.pi / 7
    obs = np.array([[*(np.array(i.stock_by_age) / i.average_demand), i.in_transit / i.average_demand,
                     *(np.array(i.forecast) / i.average_demand), i.demand_sd / i.average_demand, np.log(i.average_demand),
                     i.demand_today / i.average_demand, i.discount_today, i.discount_on_arrival,
                     np.sin(w), np.cos(w), min(e.days_since_truck, 7) / 4, share[k] * K] for k, i in enumerate(e.items)], np.float32)[None]
    p, load = agent.decide(obs, share[None], CFG.shelf_life)
    send = bool(p[0] > 0.5)
    return dict(send_truck=send, confidence=round(float(max(p[0], 1 - p[0])), 3),
                load=[round(float(x), 2) if send else 0.0 for x in load[0] * b])


if os.path.isdir(os.path.join(HERE, "static")):
    app.mount("/", StaticFiles(directory=os.path.join(HERE, "static"), html=True), name="dashboard")
