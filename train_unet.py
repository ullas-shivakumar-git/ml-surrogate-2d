"""
Train the U-Net surrogate on the CFD dataset.

Usage:
    python train_unet.py --epochs 120
Runs on CPU (or a GPU automatically, e.g. on Google Colab). Saves the best
model (lowest validation error) to models/unet_best.pt.

Train / validation / test:
  * train      (80%): the network learns from these
  * validation (10%): checked every epoch to pick the best model and catch overfitting
  * test       (10%): never touched here; used only in evaluate.py for an honest score
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from surrogate import UNet, load_dataset, make_inputs, make_targets, split_indices

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "canyons.npz"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=24, help="U-Net width")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_dataset(args.data)
    X = make_inputs(d["solid"], d["source"], d["wind"])
    Y = make_targets(d["u"], d["v"], d["c"], d["wind"])
    fluid = (~d["solid"]).astype(np.float32)[:, None]   # only score cells with air

    tr, va, _ = split_indices(len(X))
    # Standardise each output channel with training-set statistics
    mean = Y[tr].mean(axis=(0, 2, 3), keepdims=True)
    std = Y[tr].std(axis=(0, 2, 3), keepdims=True) + 1e-8
    Yn = (Y - mean) / std

    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    Xt, Yt, Mt = T(X), T(Yn), T(fluid)
    model = UNet(base=args.base).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{len(tr)} train / {len(va)} val cases | U-Net with {n_params / 1e6:.2f} M parameters | {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * int(np.ceil(len(tr) / args.batch)))

    def masked_mse(pred, y, m):
        return (((pred - y) ** 2) * m).sum() / (m.sum() * pred.shape[1])

    (HERE / "models").mkdir(exist_ok=True)
    best, history, t0 = float("inf"), [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(tr)
        tl = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            x, y, m = Xt[b].to(dev), Yt[b].to(dev), Mt[b].to(dev)
            loss = masked_mse(model(x), y, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = sum(masked_mse(model(Xt[va[i:i + 32]].to(dev)), Yt[va[i:i + 32]].to(dev),
                                Mt[va[i:i + 32]].to(dev)).item() * len(va[i:i + 32])
                     for i in range(0, len(va), 32)) / len(va)
        tl /= len(tr)
        history.append({"epoch": ep, "train": tl, "val": vl})
        flag = ""
        if vl < best:
            best = vl
            torch.save({"state": model.state_dict(), "mean": mean, "std": std,
                        "base": args.base}, HERE / "models" / "unet_best.pt")
            flag = "  <- best so far, saved"
        if ep == 1 or ep % 5 == 0 or flag:
            print(f"epoch {ep:3d} | train {tl:.4f} | val {vl:.4f} | "
                  f"{(time.time() - t0) / 60:.1f} min{flag}", flush=True)

    json.dump(history, open(HERE / "models" / "history.json", "w"), indent=1)
    print(f"Done. Best validation loss {best:.4f} (1.0 = no better than guessing the average)")


if __name__ == "__main__":
    main()
