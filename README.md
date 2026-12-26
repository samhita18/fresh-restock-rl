# Fresh restock RL

A reinforcement-learning agent that restocks fresh groceries. Every evening, for each store, it decides whether to
pay for a delivery truck and how much of each product to load. Load too much and food spoils; too little and
customers find an empty shelf.

On **122 stores and 33 days it never saw in training**, the agent (PPO) earns **6.5% more profit than fixed delivery
days** and **1.1% more than the strongest ordering rule I could tune**, ahead in all 5 training runs.

Demand is real: [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), daily sales of
fresh products in 898 stores. The store itself is simulated and its costs are assumptions, listed below.

![Dashboard: the agent and a rule on the same store, day by day](docs/dashboard.png)

## Run the dashboard

No download or training needed; a small sample of held-out stores and the trained agent are included.

```bash
pip install -r requirements.txt
uvicorn api.main:app --port 8000        # http://localhost:8000, API docs at /docs
```

Or with Docker: `docker build -t fresh-restock . && docker run -p 8000:8000 fresh-restock`

`POST /api/decide` takes a store's current stock and forecasts and returns tonight's decision.

## The problem

| | |
|---|---|
| **State** | for each of 8 products: units on the shelf by age, units on the way, 4-day forecast, recent demand, discounts; for the store: weekday, days since the last truck |
| **Action** | send a truck or not, and the load of each product |
| **Reward** | margin on units sold − cost of units spoiled − holding cost − truck fee |
| **Delay** | a truck sent tonight arrives two mornings later |

**Why RL?** With one product and no truck fee, I found that PPO only ties a well-tuned order-up-to rule, so RL isn't
worth it there. Sharing one paid truck changes that: whether to send it depends on all 8 products at once, and
tonight's load changes when the next truck is needed.

## Results

| Policy | Profit per unit of demand | Demand served | Spoiled | Trucks per week |
|---|---|---|---|---|
| Fixed delivery days | 0.2625 | 86.2% | 4.8% | 2.33 |
| Minimum order size | 0.2748 | 89.2% | 3.8% | 2.56 |
| Expected lost sales | 0.2765 | 89.0% | 3.9% | 2.42 |
| **RL agent, mean of 5 seeds** | **0.2795** ± 0.0012 | 90.0% | 3.3% | 2.63 |
| _Best rule if it knew the future_ | _0.3343_ | _98.9%_ | _0.2%_ | _2.57_ |

![Profit by policy](results/profit.png)

| RL compared with | Extra profit, mean (range over seeds) | Seeds whose 95% interval is above 0 | Stores where RL earns more |
|---|---|---|---|
| Fixed delivery days | +6.5% (+6.0% to +7.0%) | 5 of 5 | 98% |
| Minimum order size | +1.7% (+1.3% to +2.2%) | 5 of 5 | 79% |
| Expected lost sales | +1.1% (+0.6% to +1.6%) | 5 of 5 | 70% |

The interval resamples whole stores. Each rule is tuned by grid search on training stores, and uses the same
demand forecast as the agent. A test checks that no rule's best setting sits on the edge of its search range.

**When does it pay off?** Rules retuned and the agent retrained for each setting:

| Cost setting | vs fixed delivery days | vs minimum order size | vs expected lost sales |
|---|---|---|---|
| Default costs (5 seeds) | +6.5% | +1.7% | +1.1% |
| Truck fee halved (1 seed) | -0.1% | +0.5% | -0.0% |
| Truck fee doubled (1 seed) | +9.9% | +3.5% | +2.7% |
| Shelf life 3 days, not 5 (1 seed) | +5.1% | +5.3% | +5.4% |
| Margin 25%, not 40% (1 seed) | +10.2% | +4.0% | +3.4% |

RL helps most when mistakes are expensive. **When trucks are cheap it gives no real gain**: you can simply send one
often, and a fixed schedule does as well.

**Where does the gain come from?** Swapping one half of the agent into the best rule:

| Swap test (against expected lost sales, shipped agent) | Extra profit | 95% interval, profit per unit |
|---|---|---|
| RL timing, rule loads | +0.7% | +0.0010 to +0.0030 |
| Rule timing, RL loads | +0.9% | +0.0012 to +0.0035 |
| RL timing and loads | +1.6% | +0.0034 to +0.0055 |

Both halves matter, timing and loads, and they add up.

**What is left?** A rule that knew future demand exactly would earn 0.334. Most of the remaining gap is forecast
error, so a better forecast is worth more than a better policy from here.

## How it works

1. **Recover demand** (`restock/data.py`). Sales understate demand when the shelf is empty. The dataset marks
   out-of-stock hours, so I scale each day's sales by the share of normal trade that falls in in-stock hours, and keep the
   12,669 products that were rarely out of stock.
2. **Forecast** (`restock/forecast.py`). Gradient boosting, 1 to 4 days ahead, about 8% more accurate than a 7-day average.
3. **Simulate** (`restock/env.py`). Hundreds of stores at once in numpy, with stock tracked by age.
4. **Train** (`restock/ppo.py`). PPO written from scratch in PyTorch. One small network reads each product, pools the 8
   into a store summary, then decides the truck (yes/no) and each load. It starts from a sensible order and learns corrections.
5. **Serve** (`api/`, `web/`). The trained network runs in plain numpy, so the service needs no PyTorch. FastAPI + React.

**No leakage:** 20% of stores are held out completely. The forecast, the rules and the agent all train on days 1–60 of
the other stores, and everything is scored on days 61–94. Checkpoints are chosen on training stores.

## Assumptions and limits

- **Costs are assumed**, because the dataset has none: 40% margin, 5-day shelf life, 2-day delivery, a truck fee of 15% of
  the store's average daily sales, and half of customers picking the freshest item.
- **It has only been tested in simulation.** Demand doesn't react to empty shelves or freshness.
- Every policy sees true daily demand, even for days its own simulated shelf ran out. A real store would have to estimate it.
- Future discounts are treated as known, since the retailer plans them.
- The other cost settings have one training run each, so treat those numbers as less certain.
- 97 days of data in one season; no yearly pattern can be learned.

## Reproduce

```bash
pip install -r requirements-train.txt
python -m restock.data                  # downloads ~115 MB, builds the demand panel
python -m restock.forecast
python scripts/train_all.py --jobs 2    # 9 agents, about 1 hour on 2 CPU cores
python -m restock.evaluate              # tables, figures and the dashboard's data
python -m pytest
cd web && npm ci && npm run build       # only if you change the dashboard
```

## Data and licence

Code: MIT. Demand data: FreshRetailNet-50K by Dingdong-Inc, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
([paper](https://arxiv.org/abs/2505.16319)). `api/demo.npz` holds a processed sample of it.
