# Generative Modeling for Conditioned Biomaterial Topography: A Generative Adversarial Network based Approach

**Author:** Tarun Kashyap  
**Status:** work in progress, last updated December 2026

This branch continues work that began as my MSc dissertation at the University of Nottingham. The dissertation and its code are on the [`main`](https://github.com/tarunk42/Masters_Dissertation/tree/main) branch; this page covers only the new experiments.

## Contents

1. [Introduction](#introduction)
2. [Recent developments](#recent-developments)
3. [Data](#data)
4. [Experiments](#experiments)
5. [What we have learned](#what-we-have-learned)
6. [Limitations](#limitations)
7. [Next steps](#next-steps)
8. [Code](#code)
9. [References](#references)

---

## Introduction

Bacteria that settle on catheters, implants and other medical devices can form biofilms, a common cause of device-related infection. One way to discourage them is to change the surface's shape rather than its chemistry. Patterns of micrometre-scale pillars can strongly alter how many bacteria attach: in one large screen, the best patterns reduced colonisation by up to 15 times compared with a flat surface [1].

The difficulty is choosing the pattern. Screens such as the TopoChip test thousands of designs at once [3], but the space of possible shapes is far larger than any chip can hold. Most machine learning in this area works in one direction: given a pattern, predict the response. This project works in the other:

> **Given a target attachment value for each of two bacteria, can a model generate a new pattern predicted to produce it?**

Three things make this harder than ordinary image generation:

- **The patterns repeat.** A surface is one small tile repeated many times, and the size of that tile matters. Resizing or cropping the images can destroy this information.
- **The target is a pair of continuous numbers,** not a category such as "low" or "high".
- **Looking right is not enough.** A generated pattern also has to carry the requested response, so this needs its own test.

The experiments below address these in turn: a representation that keeps scale and repetition, an independent model that reads attachment from a pattern, and generators compared under one evaluation.

---

## Recent developments

Two recent papers co-authored by Dr. Grazziela Figueredo are especially relevant. Both use the same 2,176-design topography library.

| Paper | What it does | How this project relates |
|---|---|---|
| **Romero et al., 2025** [1], *Nature Communications* (first shared as a preprint in 2020) | Measures how bacteria attach to all 2,176 designs, and uses machine learning to find rules for patterns that resist biofilms. It links the effect in *Pseudomonas aeruginosa* to a lubricant the bacteria produce when confined. | Shows that attachment can be predicted from shape. This project uses the same idea as a check on generated patterns. |
| **Dong et al., 2026** [2], *DF-ACBlurGAN* (arXiv preprint) | Generates repeating patterns for a chosen response class. It estimates the repeat size from the image's frequencies and rebuilds the tile to keep the repetition consistent. | The closest related work. It uses discrete classes and names continuous conditioning as a future direction, which is the setting studied here, with two bacteria at once. |

Earlier work on the same library showed that topography also affects how human immune cells attach and develop [4].

---

## Data

The dataset has 2,176 black-and-white designs, each with an attachment value for bacteria A, bacteria B or both. The patterns match the published TopoChip library [3].

| | Count |
|---|---|
| Designs | 2,176 |
| With a value for A / B / both | 2,100 / 2,167 / 2,092 |
| Repeat size: 100 / 200 / 280 pixels | 742 / 748 / 686 |
| Used for training / testing (both values present) | 1,780 / 312 |

**Which bacteria are A and B?** The dataset does not name them. We assume that A is *Pseudomonas aeruginosa* and B is *Staphylococcus aureus*, based on a count. A published screen of the same library left out 77 designs for the first species and 10 for the second because their signal was too weak [1]. That leaves 2,099 and 2,166 of the 2,176 designs, each within one of our 2,100 and 2,167. This is our inference and has not been confirmed, so the rest of this page uses A and B.

**How patterns are represented.** Each design is stored as one exact repeating tile. Tiling it reproduces the original image pixel for pixel, for all 2,176 designs. Models see a window of fixed physical size, reduced to 128×128 pixels, so small patterns look small and the repetition stays visible. The window starts at a random position during training, which adds variety without changing the surface.

**The two targets are related.** Their correlation is 0.78, so a design that suits one bacterium often suits the other. Repeat size matters more for B, explaining about 24% of its variation against 3% for A.

---

## Experiments

### 1. Can attachment be read from the pattern?

A small convolutional network was trained to predict both values from a pattern, then tested on 312 designs it had never seen.

| Predictor | R² for A | R² for B |
|---|---|---|
| Repeat size only | 0.03 | 0.22 |
| Repeat size + covered area (straight line) | 0.70 | 0.59 |
| Repeat size + covered area (curve per repeat size) | 0.80 | 0.73 |
| **Convolutional network** (3 seeds) | **0.88 ± 0.00** | **0.82 ± 0.01** |

Attachment can be predicted well. Most of the signal comes from how much of the surface is covered, and the network finds a smaller amount beyond that. This network is later used to check generated patterns; it is never used to train a generator.

### 2. Baselines at 64×64

Three standard models were trained under identical conditions: an unconditional DCGAN, and a conditional GAN and VAE given the value for A. This experiment used a single crop of each design, before the tile representation was built.

![FID during training for three baselines at 64×64, one line per seed](revisit/figures/fid_64_seeds.png)
*Image quality during training (FID, lower is better). Each line is one seed.*

All six GAN runs collapsed at some point between epochs 700 and 900, producing near-identical images. Some recovered, so the final score depended largely on chance. The VAE was stable but stopped improving early.

### 3. Baselines at 128×128 with the new representation

The same model types were retrained on the fixed-scale windows, with both bacteria as targets for the conditional models. None of the GANs collapsed. The conditional GAN was clearly the best of the three, but its discriminator still overpowered the generator and progress stalled after about 300 epochs.

### 4. Conditional WGAN-GP

The conditional GAN's loss was replaced with a Wasserstein loss and gradient penalty [5, 6]. The generator and data stayed the same; the discriminator became a critic without batch normalisation, updated five times per generator step.

| Model (1,000 epochs, 3 seeds) | FID ↓ | KID ↓ | Match to target, R² (A / B) ↑ | Match on unseen targets, R² (A / B) ↑ |
|---|---|---|---|---|
| DCGAN (no target) | 232 ± 34 | 0.171 | – | – |
| Conditional VAE | 259 ± 48 | 0.214 | below 0 | below 0 |
| Conditional GAN | 175 ± 4 | 0.102 | 0.73 / 0.75 | 0.73 / 0.77 |
| **Conditional WGAN-GP** | **128 ± 2** | **0.083** | **0.85 / 0.81** | **0.84 / 0.81** |

*FID [7] and KID [8] compare 5,000 generated patterns with the training designs. "Match to target" compares the requested values with what the network from Experiment 1 reads in the generated pattern. "Unseen targets" uses values from held-out designs.*

![FID during training for four models at 128×128](revisit/figures/fid_128.png)
*Mean over 3 seeds; shaded bands show one standard deviation.*

![Patterns generated by the conditional GAN and the conditional WGAN-GP](revisit/figures/samples.png)
*Generated patterns. Requested attachment increases from the top row to the bottom row.*

The WGAN-GP improved image quality and followed the targets more closely, with very little difference between seeds. Its match to target is close to the predictor's own accuracy on real designs, so this check has little room left to show further gains.

### 5. Does longer training help?

Training all three WGAN-GP runs for 500 more epochs made no meaningful difference: FID went from 128 to 129, and shapes did not become sharper. The remaining limits come from the model design, not training time.

---

## What we have learned

1. **Representation matters.** Keeping the scale and repetition preserves information that attachment depends on, especially for B.
2. **The training objective matters.** Changing the loss and critic gave a large, consistent gain with the same generator.
3. **Continuous targets work.** The model follows requested values for two bacteria at once, including pairs it was not trained on.
4. **Covered area is a strong shortcut.** A generator can get close to a target simply by filling more or less of the surface, so matching the target does not prove it has learned useful shapes.

---

## Limitations

- **Predicted, not measured.** Generated patterns have not been tested in a laboratory.
- **Shapes are too rounded.** The sharp polygons and thin bars of real designs are not reproduced yet.
- **Variety is limited.** Generated samples resemble about 27% of the training designs, against 86% for real samples. This measure is approximate.
- **Novelty is unchecked.** We have not yet confirmed that generated patterns are new rather than close copies.
- **FID is an imperfect guide.** It was built for photographs, so it is used only to compare models within the same experiment. Scores at 64×64 and 128×128 are not comparable with each other, or with other papers.
- **The VAE was not tuned.** Two of its three runs at 128×128 were unstable, so it may do better with different settings.

---

## Next steps

1. Separate the effect of shape from covered area and repeat size.
2. Improve the generator to produce sharper and more varied shapes.
3. Check whether generated patterns are new.
4. Tune the main settings, then confirm the best model with new seeds.

---

## Code

Everything is in [`revisit/`](revisit/), and its [README](revisit/README.md) explains how to run it.

| Folder | Contents |
|---|---|
| `revisit/baseline/` | Experiment 2 |
| `revisit/patterns/` | Tile extraction, rendering and the attachment predictor (Experiment 1) |
| `revisit/gen/` | 128×128 generators and evaluation (Experiments 3 to 5) |

---

## References

1. Romero, M., Luckett, J., Dubern, J.-F., Figueredo, G. P., et al. (2025). Combinatorial discovery of microtopographical landscapes that resist biofilm formation through quorum sensing mediated autolubrication. *Nature Communications*, 16, 5295. [doi:10.1038/s41467-025-60567-x](https://doi.org/10.1038/s41467-025-60567-x). Preprint (2020): [doi:10.1101/2020.10.10.328146](https://doi.org/10.1101/2020.10.10.328146)
2. Dong, R., Chen, X., Alexander, M. R., Sivakumar, K., Omidvar, R., Winkler, D. A., & Figueredo, G. (2026). DF-ACBlurGAN: Structure-aware conditional generation of internally repeated patterns for biomaterial microtopography design. [arXiv:2603.28776](https://arxiv.org/abs/2603.28776)
3. Unadkat, H. V., Hulsman, M., Cornelissen, K., et al. (2011). An algorithm-based topographical biomaterials library to instruct cell fate. *PNAS*, 108(40), 16565–16570. [doi:10.1073/pnas.1109861108](https://doi.org/10.1073/pnas.1109861108)
4. Vassey, M. J., Figueredo, G. P., Scurr, D. J., et al. (2020). Immune modulation by design: Using topography to control human monocyte attachment and macrophage differentiation. *Advanced Science*, 7, 1903392. [doi:10.1002/advs.201903392](https://doi.org/10.1002/advs.201903392)
5. Arjovsky, M., Chintala, S., & Bottou, L. (2017). Wasserstein GAN. [arXiv:1701.07875](https://arxiv.org/abs/1701.07875)
6. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved training of Wasserstein GANs. [arXiv:1704.00028](https://arxiv.org/abs/1704.00028)
7. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
8. Bińkowski, M., Sutherland, D. J., Arbel, M., & Gretton, A. (2018). Demystifying MMD GANs. [arXiv:1801.01401](https://arxiv.org/abs/1801.01401)
