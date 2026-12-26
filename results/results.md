| Policy | Profit per unit of demand | Demand served | Spoiled | Trucks per week |
|---|---|---|---|---|
| Fixed delivery days | 0.2625 | 86.2% | 4.8% | 2.33 |
| Minimum order size | 0.2748 | 89.2% | 3.8% | 2.56 |
| Expected lost sales | 0.2765 | 89.0% | 3.9% | 2.42 |
| **RL agent, mean of 5 seeds** | **0.2795** ± 0.0012 | 90.0% | 3.3% | 2.63 |
| _Best rule if it knew the future_ | _0.3343_ | _98.9%_ | _0.2%_ | _2.57_ |

| RL compared with | Extra profit, mean (range over seeds) | Seeds whose 95% interval is above 0 | Stores where RL earns more |
|---|---|---|---|
| Fixed delivery days | +6.5% (+6.0% to +7.0%) | 5 of 5 | 98% |
| Minimum order size | +1.7% (+1.3% to +2.2%) | 5 of 5 | 79% |
| Expected lost sales | +1.1% (+0.6% to +1.6%) | 5 of 5 | 70% |

| Cost setting | vs fixed delivery days | vs minimum order size | vs expected lost sales |
|---|---|---|---|
| Default costs (5 seeds) | +6.5% | +1.7% | +1.1% |
| Truck fee halved (1 seed) | -0.1% | +0.5% | -0.0% |
| Truck fee doubled (1 seed) | +9.9% | +3.5% | +2.7% |
| Shelf life 3 days, not 5 (1 seed) | +5.1% | +5.3% | +5.4% |
| Margin 25%, not 40% (1 seed) | +10.2% | +4.0% | +3.4% |

| Swap test (against expected lost sales, shipped agent) | Extra profit | 95% interval, profit per unit |
|---|---|---|
| RL timing, rule loads | +0.7% | +0.0010 to +0.0030 |
| Rule timing, RL loads | +0.9% | +0.0012 to +0.0035 |
| RL timing and loads | +1.6% | +0.0034 to +0.0055 |
