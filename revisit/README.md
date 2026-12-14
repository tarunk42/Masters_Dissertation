# Code

Code for generating TopoChip-style surface patterns for a requested attachment of two bacteria. Results are summarised in the [main README](../README.md).

## Layout

| Path | Purpose |
|---|---|
| `baseline/` | Baselines (DCGAN, cGAN, VAE) at 64×64 under one evaluation protocol |
| `patterns/` | Builds the dataset, renders patterns at a fixed scale, and trains the network that predicts attachment |
| `gen/` | The 128×128 generators (DCGAN, cGAN, cVAE, cWGAN-GP), training and evaluation |
| `modal_app.py` | Optional launcher for cloud GPUs on [Modal](https://modal.com) |

## Data

- 2,176 binary designs; 2,100 have a value for bacteria A, 2,167 for B, and 2,092 for both.
- Each design repeats every 100, 200 or 280 pixels. `patterns/build.py` stores one exact repeat per design, so the original pattern can be rebuilt without loss.
- Models see a 640-pixel window, averaged down to 128×128. Its starting point is random during training, because a repeating surface has no fixed origin.
- 15% of designs (325) are held out for testing; 312 of them have both values.

`build.py` needs the original full-size 4×4 pattern images, which are not included in this repository.

## Running it

From the repository root, with Python 3.12, PyTorch 2.8, torchvision, torch-fidelity, NumPy, pandas, SciPy and Pillow:

```bash
# 1. Build the dataset
python -m revisit.patterns.build --raw <4x4 image folder> --labels . --out cells.npz

# 2. Train the attachment predictor (3 seeds)
python -m revisit.patterns.regressor --data cells.npz --out runs/regressor --seeds 0,1,2

# 3. Train a generator: dcgan, cgan, vae or cwgan
python -m revisit.gen.train --model cwgan --seed 0 --data cells.npz --regressor runs/regressor --out runs/cwgan_s0
```

Training resumes from the last checkpoint if it is interrupted.

## Evaluation

- **FID / KID:** 5,000 generated patterns against the 1,780 training designs. Used only to compare models within this study.
- **Match to target:** the attachment predictor, never used to train a generator, reads each generated pattern and its prediction is compared with the request.
- **Unseen targets:** the same check using the attachment values of held-out designs.
- **Variety:** the share of real designs that are the nearest match of at least one generated pattern. Approximate.

For GANs, results use an exponential moving average of the generator weights.
