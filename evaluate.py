"""
Honest scorecard: compare the AI surrogate with real CFD on held-out test cases
the network has never seen.

Usage:
    python evaluate.py
Writes results/metrics.json, results/comparison.png, results/learning_curve.png
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from surrogate import UNet, load_dataset, make_inputs, split_indices, targets_to_physical

HERE = Path(__file__).parent


def main():
    d = load_dataset(HERE / "data" / "canyons.npz")
    ck = torch.load(HERE / "models" / "unet_best.pt", weights_only=False)
    model = UNet(base=ck["base"])
    model.load_state_dict(ck["state"])
    model.eval()

    _, _, te = split_indices(len(d["wind"]))
    X = torch.from_numpy(make_inputs(d["solid"][te], d["source"][te], d["wind"][te]))

    # --- Speed: AI vs CFD
    with torch.no_grad():
        model(X[:1])  # warm-up
        t0 = time.time()
        pred = model(X).numpy()
        ai_ms = (time.time() - t0) / len(te) * 1000
    cfd_s = float(np.median(d["cfd_seconds"]))

    pred = pred * ck["std"] + ck["mean"]
    pu, pv, pc = targets_to_physical(pred, d["wind"][te])
    tu, tv, tc = d["u"][te], d["v"][te], d["c"][te]
    fluid = ~d["solid"][te]

    def rel_l2(p, t):
        """Relative error over air cells: 0.10 means 10% error overall."""
        e = [np.linalg.norm((p[i] - t[i])[fluid[i]]) / (np.linalg.norm(t[i][fluid[i]]) + 1e-12)
             for i in range(len(t))]
        return float(np.mean(e)), float(np.max(e))

    # Street-level exposure: mean concentration in the 3 cells above the road,
    # inside streets only (where people walk) - the number a planner would use
    street_true, street_pred = [], []
    for i in range(len(te)):
        lvl = np.zeros_like(fluid[i]); lvl[:, 1:4] = True
        in_street = d["source"][te][i].max(axis=1) > 0
        sel = lvl & fluid[i] & in_street[:, None]
        street_true.append(tc[i][sel].mean()); street_pred.append(pc[i][sel].mean())
    street_true, street_pred = np.array(street_true), np.array(street_pred)
    street_err = np.abs(street_pred - street_true) / street_true

    m = {
        "test_cases": int(len(te)),
        "wind_u_rel_error_mean_max": rel_l2(pu, tu),
        "wind_v_rel_error_mean_max": rel_l2(pv, tv),
        "pollution_rel_error_mean_max": rel_l2(pc, tc),
        "street_level_exposure_error_median": float(np.median(street_err)),
        "street_level_exposure_error_worst": float(street_err.max()),
        "street_level_exposure_correlation": float(np.corrcoef(street_true, street_pred)[0, 1]),
        "cfd_seconds_per_case_median": cfd_s,
        "ai_milliseconds_per_case": ai_ms,
        "speedup_x": cfd_s * 1000 / ai_ms,
    }
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(m, open(HERE / "results" / "metrics.json", "w"), indent=1)
    for k, v in m.items():
        print(f"{k:42s} {v}")

    # --- Figure: CFD vs AI for the best, median and worst test cases
    e = np.array([np.linalg.norm((pc[i] - tc[i])[fluid[i]]) / np.linalg.norm(tc[i][fluid[i]])
                  for i in range(len(te))])
    order = np.argsort(e)
    picks = [("best", order[0]), ("typical", order[len(order) // 2]), ("worst", order[-1])]
    fig, ax = plt.subplots(len(picks), 3, figsize=(16, 2.6 * len(picks)), constrained_layout=True)
    for r, (name, i) in enumerate(picks):
        s = d["solid"][te][i]
        vmax = tc[i].max()
        for c_, (title, field, cmap, lim) in enumerate([
                (f"CFD (truth) - {name} case", tc[i], "magma", (0, vmax)),
                (f"AI prediction  (error {e[i] * 100:.0f}%)", pc[i], "magma", (0, vmax)),
                ("AI minus CFD", pc[i] - tc[i], "RdBu_r", (-vmax / 3, vmax / 3))]):
            im = ax[r, c_].imshow(np.ma.masked_where(s, field).T, origin="lower",
                                  cmap=cmap, vmin=lim[0], vmax=lim[1])
            ax[r, c_].imshow(np.ma.masked_where(~s, s).T, origin="lower", cmap="Greys",
                             vmin=0, vmax=1.5)
            ax[r, c_].set_title(title, fontsize=10)
            ax[r, c_].set_yticks([])
            fig.colorbar(im, ax=ax[r, c_], shrink=0.8)
    fig.suptitle(f"Pollution: CFD {cfd_s:.0f} s per case vs AI {ai_ms:.1f} ms per case "
                 f"(~{m['speedup_x']:,.0f}x faster)")
    fig.savefig(HERE / "results" / "comparison.png", dpi=100)

    # --- Learning curve + street-level scatter
    h = json.load(open(HERE / "models" / "history.json"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    ax[0].semilogy([x["epoch"] for x in h], [x["train"] for x in h], label="train")
    ax[0].semilogy([x["epoch"] for x in h], [x["val"] for x in h], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("error (normalised MSE)")
    ax[0].set_title("Learning curve"); ax[0].legend()
    lim = [0, max(street_true.max(), street_pred.max()) * 1.05]
    ax[1].scatter(street_true, street_pred, s=18)
    ax[1].plot(lim, lim, "k--", lw=1, label="perfect")
    ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("CFD street-level pollution"); ax[1].set_ylabel("AI street-level pollution")
    ax[1].set_title(f"Street-level exposure, test cases (r = {m['street_level_exposure_correlation']:.3f})")
    ax[1].legend()
    fig.savefig(HERE / "results" / "learning_curve.png", dpi=100)
    print("Saved figures to", HERE / "results")


if __name__ == "__main__":
    main()
