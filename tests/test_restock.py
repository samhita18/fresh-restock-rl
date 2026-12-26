"""These run on the small demo slice in api/, so no download is needed."""
import os

import numpy as np
import pytest

from restock.env import K, Config, Panel, RestockEnv
from restock.forecast import features
from restock.policy import Agent
from restock.rules import fixed_days, lost_sales, minimum_order

API = os.path.join(os.path.dirname(__file__), "..", "api")


@pytest.fixture(scope="module")
def panel():
    return Panel(os.path.join(API, "demo.npz"))


def groups(p):
    return np.arange(len(p.store)).reshape(-1, K)


def random_policy(rng):
    return lambda env: (rng.random(len(env.g)) < 0.5, rng.random(env.g.shape) * 4 * env.base())


def test_every_unit_is_sold_spoiled_or_still_there(panel):
    rng, env = np.random.default_rng(0), RestockEnv(panel).reset(groups(panel), 60)
    held = env.stock.sum(2) + env.transit
    act = random_policy(rng)
    for _ in range(30):
        send, load = act(env)
        env.step(send, load)
        now = env.stock.sum(2) + env.transit
        np.testing.assert_allclose(held + load * send[:, None], now + env.last["sold"] + env.last["spoiled"], rtol=1e-4)
        assert (env.stock >= 0).all() and (env.last["sold"] <= env.last["demand"] + 1e-5).all()
        held = now


def test_profit_adds_up(panel):
    c = Config()
    env = RestockEnv(panel, c).reset(groups(panel), 60)
    act, holding = random_policy(np.random.default_rng(1)), 0
    for _ in range(20):
        env.step(*act(env))
        holding += c.holding * env.stock.sum((1, 2))
    np.testing.assert_allclose(env.profit, c.margin * env.sold - (1 - c.margin) * env.spoiled - holding - env.fees, rtol=1e-4)
    np.testing.assert_allclose(env.fees, env.fee * env.trucks, rtol=1e-5)


def test_truck_arrives_two_mornings_later_and_unsold_stock_spoils_on_time(panel):
    env = RestockEnv(panel, Config(shelf_life=3)).reset(groups(panel), 60)
    env.p = type("P", (), dict(vars(panel), demand=np.zeros_like(panel.demand)))()    # nobody buys anything
    env.stock[:] = 0; env.transit[:] = 0
    n, one = len(env.g), np.ones(env.g.shape)
    env.step(np.ones(n, bool), one)
    assert env.stock.sum() == 0
    spoiled = []
    for _ in range(4):
        env.step(np.zeros(n, bool), one)
        spoiled.append(env.last["spoiled"].sum())
    assert spoiled == [0, 0, one.sum(), 0]                     # on the shelf for exactly 3 days


def test_policies_cannot_see_the_future(panel):
    """changing demand after today must not change today's decision or features"""
    t, g = 70, groups(panel)
    other = Panel(os.path.join(API, "demo.npz"))
    other.demand = other.demand.copy(); other.demand[:, t + 1:] *= 7
    for act in (Agent(os.path.join(API, "agent.npz")), fixed_days(3, 2, 0), minimum_order(2, 2, 0), lost_sales(2, 2, 0)):
        a, b = (act(RestockEnv(p).reset(g, t)) for p in (panel, other))
        np.testing.assert_array_equal(a[0], b[0]); np.testing.assert_allclose(a[1], b[1])
    extra = dict(holiday=np.zeros_like(panel.demand), activity=np.zeros_like(panel.demand), cat=panel.product, dow=panel.dow, discount=panel.discount)
    np.testing.assert_array_equal(features(dict(extra, demand=panel.demand), t, 2)[0], features(dict(extra, demand=other.demand), t, 2)[0])


def test_demo_stores_were_held_out(panel):
    assert panel.test.all()


def test_numpy_agent_matches_the_pytorch_one(panel):
    torch = pytest.importorskip("torch")
    from restock.ppo import Net
    env = RestockEnv(panel).reset(groups(panel), 60)
    obs, share = env.observe(), env.share().astype(np.float32)
    net = Net(obs.shape[-1], env.cfg.shelf_life)
    load, logit = net.policy(torch.from_numpy(obs), torch.from_numpy(share))
    p, q = Agent(net.weights()).decide(obs, share, env.cfg.shelf_life)
    np.testing.assert_allclose(p, logit.sigmoid().detach().numpy(), atol=1e-5)
    np.testing.assert_allclose(q, load.clamp(min=0).detach().numpy(), atol=1e-4)


def test_api_decision_matches_the_simulator(panel):
    testclient = pytest.importorskip("fastapi.testclient")
    from api.main import agent, app
    client = testclient.TestClient(app)
    env = RestockEnv(panel).reset(groups(panel)[:1], 65)
    g, t = env.g[0], 65
    items = [dict(stock_by_age=env.stock[0, k].tolist(), in_transit=float(env.transit[0, k]), forecast=panel.forecast[i, t].tolist(),
                  average_demand=float(panel.base[i, t]), demand_sd=float(panel.sd[i, t]), demand_today=float(panel.demand[i, t]),
                  discount_today=float(panel.discount[i, t]), discount_on_arrival=float(panel.discount[i, t + 2])) for k, i in enumerate(g)]
    r = client.post("/api/decide", json=dict(weekday=int(panel.dow[t]), days_since_truck=0, items=items))
    assert r.status_code == 200, r.text
    send, load = agent(env)
    assert r.json()["send_truck"] == bool(send[0])
    if send[0]:
        np.testing.assert_allclose(r.json()["load"], load[0], atol=0.01)
    assert client.post("/api/decide", json=dict(weekday=9, days_since_truck=0, items=items)).status_code == 422
    assert client.get("/api/replay?store=99&policy=rl").status_code == 404
    assert len(client.get("/api/replay?store=0&policy=rl").json()["days"]) == 33
