"""Train every agent in the README: 5 seeds at the default costs, then one agent per other cost setting.

    python scripts/train_all.py --jobs 2        # about 1 hour on 2 CPU cores
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

RUNS = [f"--seed {s}" for s in range(5)] + [
    "--fee 0.075 --tag cheap_truck --updates 120",
    "--fee 0.3 --tag expensive_truck --updates 120",
    "--shelf_life 3 --tag short_life --updates 120",
    "--margin 0.25 --tag low_margin --updates 120",
]
a = argparse.ArgumentParser()
a.add_argument("--jobs", type=int, default=2)
with ThreadPoolExecutor(a.parse_args().jobs) as pool:
    list(pool.map(lambda r: subprocess.run([sys.executable, "-m", "restock.ppo", *r.split()], check=True), RUNS))
