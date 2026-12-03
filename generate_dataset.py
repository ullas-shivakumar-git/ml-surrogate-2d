"""
Generate the training data: many random street-canyon CFD runs.

Each sample stores
  inputs : solid mask, traffic source map, wind speed       (what a planner controls)
  outputs: time-averaged u, v (wind) and C (pollution)      (what CFD computes)

Usage:
    python generate_dataset.py --n 500 --workers 14
Runs in parallel on CPU cores. Roughly 20-40 s per case per core.
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from lbm_solver import random_case, simulate


def run_one(seed):
    rng = np.random.default_rng(seed)
    case = random_case(rng)
    t0 = time.time()
    out = simulate(case["solid"], case["source"], case["wind"])
    if out is None:
        return None
    u, v, c = out
    return {"seed": seed, "solid": case["solid"], "source": case["source"],
            "wind": case["wind"], "u": u, "v": v, "c": c,
            "cfd_seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="number of CFD cases")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--out", default=str(Path(__file__).with_name("data") / "canyons.npz"))
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed0, args.seed0 + args.n))
    results, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, seeds), 1):
            if r is not None:
                results.append(r)
            if k % 10 == 0 or k == args.n:
                el = time.time() - t0
                print(f"{k}/{args.n} cases done, {len(results)} ok, "
                      f"{el / 60:.1f} min elapsed, ~{el / k * (args.n - k) / 60:.1f} min left",
                      flush=True)

    results.sort(key=lambda r: r["seed"])
    stack = lambda key, dt: np.stack([r[key] for r in results]).astype(dt)
    np.savez_compressed(
        args.out,
        seed=np.array([r["seed"] for r in results]),
        solid=stack("solid", bool), source=stack("source", np.float32),
        wind=np.array([r["wind"] for r in results], np.float32),
        u=stack("u", np.float32), v=stack("v", np.float32), c=stack("c", np.float32),
        cfd_seconds=np.array([r["cfd_seconds"] for r in results], np.float32),
    )
    print(f"Saved {len(results)} cases to {args.out} "
          f"({len(seeds) - len(results)} unstable runs discarded)")


if __name__ == "__main__":
    main()
