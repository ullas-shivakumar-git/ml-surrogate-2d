# Step 1: A 2D AI surrogate for street-canyon pollution

Can a neural network learn to imitate a CFD simulation? This folder tests
that for free, on a laptop, before spending money on 3D Bengaluru models.

```
 random street layouts ──► CFD solver (≈1 min each) ──► 500 examples
                                                          │
                     new layout ──► trained U-Net ◄───────┘  (learns the pattern)
                                       │
                                       ▼
                      wind + pollution map in milliseconds
```

## Files

| File | What it does |
|---|---|
| `lbm_solver.py` | The CFD solver (lattice Boltzmann wind + pollutant transport). Run it alone to simulate and plot one case → `demo_single_case.png` |
| `generate_dataset.py` | Runs hundreds of random layouts in parallel → `data/canyons.npz` |
| `surrogate.py` | Data preparation (with physics scaling) and the U-Net model |
| `train_unet.py` | Trains the network → `models/unet_best.pt` |
| `evaluate.py` | Scores the AI against CFD on unseen test cases → `results/` |

## How to run

The Python environment lives outside OneDrive (so OneDrive doesn't sync
thousands of package files): `C:\Users\ullas\venvs\city-surrogate`.

```powershell
cd "C:\Users\ullas\OneDrive\Desktop\Research\City Planning\ml_surrogate_2d"
$py = "C:\Users\ullas\venvs\city-surrogate\Scripts\python.exe"

& $py lbm_solver.py                          # 1 case, ~1 min, makes a picture
& $py generate_dataset.py --n 500 --workers 14   # ~45-60 min on 16 cores
& $py train_unet.py --epochs 120             # CPU training
& $py evaluate.py                            # the scorecard
```

Keep the laptop plugged in and stop it from sleeping during long runs.
To recreate the environment elsewhere: `pip install -r requirements.txt`.

## What to look at in `results/`

* `metrics.json`: errors on test cases and the speed-up.
  * `pollution_rel_error`: overall error of the pollution map (0.10 = 10%).
  * `street_level_exposure_error`: error in the number a planner cares about,
    the pollution where people walk.
  * `speedup_x`: how many times faster the AI is than CFD.
* `comparison.png`: CFD vs AI vs difference for the best, typical and **worst**
  test case. Always look at the worst one.
* `learning_curve.png`: if validation error rises while training error keeps
  falling, the model is memorising (overfitting) rather than learning.

## Ideas to experiment with (each one teaches something)

1. **Less data:** train on 100 cases instead of 400. How fast does accuracy drop?
   This tells you how many expensive 3D CFD runs you would need later.
2. **Out-of-range test:** generate cases with taller buildings (edit the
   height range in `random_case`) and evaluate without retraining. This shows
   the main weakness of surrogates: they fail outside their training data.
3. **Remove the physics scaling** in `make_targets` (predict raw C). Does it get worse?
4. **Smaller/larger network:** `--base 16` vs `--base 32`.

## Honest limits

* 2D slice, low Reynolds number (~100), lattice units. Real city flow is 3D and
  turbulent. The *method* transfers to the real problem; these *numbers* do not.
* The surrogate is only as good as the CFD it learned from, and that CFD has not
  been validated against measurements. That comes later, with OpenFOAM and
  real sensor data.

## Next steps after this works

* Replace `lbm_solver.py` with OpenFOAM (`simpleFoam` + `scalarTransportFoam`)
  and repeat the same pipeline, still in 2D.
* Move to 3D blocks from OpenStreetMap (e.g. Silk Board) with a graph neural
  network or neural operator.
