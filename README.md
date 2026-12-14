# Comparing GAN and Diffusion Models on Fashion-MNIST

CS271 final project by James Jian and Aaron Dang, San José State University.

## Research question

When trained under the documented configurations on Fashion-MNIST, how do a vanilla GAN and a small DDPM compare in image quality, sample variation, training behavior, and computational cost?

## Implementation

- Fully connected GAN with a 100-dimensional latent vector, trained for 10 epochs.
- Time-conditioned convolutional DDPM noise predictor, trained for 10 initial epochs and 10 additional epochs, with 300 diffusion steps.
- A separate classifier trained on real Fashion-MNIST images for 3 epochs. Its 128-dimensional features support the evaluation.
- Pixel statistics, average pairwise Euclidean distances, feature-mean distance, and a stabilized Fréchet distance using the custom CNN features.

Both generators use 28×28 grayscale images normalized to [-1, 1], batch size 128, and Adam with learning rate 0.0002. The notebook specifies each model's optimizer betas and architecture. Labels train the classifier; both generators are unconditional.

## Files

| File | Purpose |
| --- | --- |
| `CS271_FinalProject.ipynb` | Experiment source and original saved outputs, followed by an added results-export cell |
| `paper/CS271_FinalProject.pdf` | Uploaded paper draft; replace with the final corrected PDF before submission |
| `requirements.txt` | Direct package dependencies for a new environment |
| `results/reported_metrics.json` | Rounded results transcribed from the original notebook outputs |
| `results/figures/` | Five figures extracted directly from original notebook outputs |

The paper draft still contains a placeholder repository URL and an editing instruction in the Figure 2 caption. Correct those in the LaTeX source and replace the PDF.

## Run in Google Colab

1. Download or open `CS271_FinalProject.ipynb` from this repository. In Colab, use **File → Upload notebook**, or select this repository under the **GitHub** tab of the notebook picker.
2. Select **Runtime → Change runtime type → T4 GPU**, or an available CUDA GPU.
3. Check the environment cell. If a dependency is missing, install the packages listed in `requirements.txt`. Keep an already working Colab PyTorch/Torchvision pair together.
4. Select **Runtime → Restart session and run all**. Execute the entire notebook in order, including the intermediate sampling and dataset inspection cells. Those steps consume random numbers and are part of the original execution sequence.
5. Check the saved outputs and the final `results/metrics.json`. Run the final export cell to retain the CNN checkpoint, evaluation images/features, loss histories, and exact installed package list.
6. Download generated `.pt` files and the `results/` folder before the Colab session ends. Download the notebook again to retain the new outputs.

The initial diffusion sampling cells demonstrate the original clipped sampler. The final evaluation uses `sample_diffusion_images_corrected`, which applies posterior variance and clips only after the full reverse process. Execute both sections in order to follow the recorded experiment.

## Run locally

Use a Python environment supported by the PyTorch/Torchvision releases installed on your machine. Install a compatible pair from the official instructions at https://pytorch.org/get-started/locally/ if CUDA-specific installation is needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab CS271_FinalProject.ipynb
```

On Windows, activate with `.venv\Scripts\activate` in place of the Unix activation command. The notebook automatically uses CPU if CUDA is unavailable. CPU execution can take substantially longer than the recorded GPU run.

The requirements file lists dependencies without claiming an exact historical lockfile. The uploaded notebook records Python 3.13.18, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130, and a Tesla T4. Original NumPy, SciPy, and Matplotlib versions were not recorded. The final export cell captures the actual package versions and `pip freeze` for a new run. Compatibility and a complete fresh-kernel run remain to be verified in Colab.

## Data and evaluation protocol

Fashion-MNIST is downloaded automatically through `torchvision.datasets.FashionMNIST` into `./data`. Network access is needed on the first run. Dataset source: https://github.com/zalandoresearch/fashion-mnist

- Both generative models and the feature CNN train on the 60,000-image training split.
- Classifier accuracy is evaluated on the separate 10,000-image test split.
- The reported real-image reference for generative metrics is the **first 1,000 training images**, as selected in the notebook's `evaluation_loader` cell.
- Each generator contributes 1,000 images to the final evaluation.
- Pairwise distances use the first 200 images in each group.
- The final Fréchet calculation adds `1e-6` to covariance diagonals.

The GAN evaluation cell initially generates 1,024 images because its batch-size calculation counts batches rather than images. The following cell trims the tensor to exactly 1,000 before metrics are computed. Both cells must run. This preparation preserves that original code and its recorded outputs.

## Recorded results

| Measurement | Real | GAN | Diffusion |
| --- | ---: | ---: | ---: |
| Mean pixel value | 0.2829 | 0.2742 | 0.3760 |
| Pixel standard deviation | 0.3531 | 0.3410 | 0.3516 |
| Mean pairwise pixel distance | 11.4099 | 10.4630 | 12.0722 |
| Mean pairwise feature distance | 33.8059 | 25.0615 | 21.8014 |
| Distance from real feature mean | — | 5.0639 | 9.1540 |
| Custom CNN Fréchet distance | — | 90.4200 | 269.1455 |

The CNN reached 90.23% test accuracy. Recorded GAN training took about 2.95 minutes. Diffusion training took about 6.96 minutes for 20 total epochs, and generating its 1,000 evaluation images took about 0.50 minutes. GAN sampling time was not separately measured.

The GAN outputs were closer to the real reference according to the selected CNN-based distances. Diffusion outputs had more pixel variation and less feature-space spread. Artifacts are one possible explanation for that difference. These measurements alone do not establish its cause.

![Comparison extracted from the submitted notebook](results/figures/real_gan_diffusion_comparison.png)

## Reproducibility and limitations

This repository includes source and saved notebook outputs. Trained weights and the original evaluation tensors were not supplied with the notebook and are not included here. Running the notebook regenerates them. The added final export cell also saves the trained CNN and feature tensors, which were missing from the original checkpoint exports.

A fresh run starts with seed 42, but exact numerical equality is not guaranteed across package versions, hardware, CUDA kernels, or different cell execution histories. The uploaded notebook has saved outputs with cleared execution counters, so its historical execution sequence cannot be independently established. Reported values are preserved as a reference, not a claim that a new run was performed during repository preparation.

The models differ in architecture, parameter count, epochs, and total training time. Results describe these specific configurations. There is one reported seed, with no repeated-run uncertainty estimates. Pairwise distance measures spread, and does not directly measure category coverage. The CNN Fréchet distance uses a custom feature space and is not numerically comparable with standard Inception FID. Generative precision/recall, targeted edge tests, and latent-representation probes are not implemented in this notebook.

## Checkpoints produced by a run

| Output | Contents |
| --- | --- |
| `fashion_mnist_vanilla_gan_baseline.pt` | GAN weights, loss histories, settings, and training time |
| `vanilla_gan_generated_evaluation_images.pt` | 1,000 GAN evaluation images after trimming |
| `diffusion_generated_evaluation_images.pt` | 1,000 final diffusion evaluation images |
| `fashion_mnist_diffusion_experiment.pt` | Denoiser and optimizer state, schedule settings, losses, timings, and selected final metrics |
| `results/feature_extractor.pt` | CNN weights and configuration from the added export cell |
| `results/evaluation_tensors.pt` | All three evaluation image sets and their features |
| `results/metrics.json` | New-run measurements and loss histories |
| `results/environment.json` | New-run Python, platform, and package versions |
| `results/requirements-freeze.txt` | Complete installed package list for the new run |

Large generated tensors and checkpoints are ignored by `.gitignore`. If distributing the original run's weights, obtain them from its Colab session and attach them as a GitHub Release with instructions identifying the exact files. Source-based reproduction can retrain from scratch.

## References

- Fashion-MNIST, Xiao, Rasul, and Vollgraf (2017): https://arxiv.org/abs/1708.07747
- Generative Adversarial Nets, Goodfellow et al. (2014): https://proceedings.neurips.cc/paper_files/paper/2014/hash/f033ed80deb0234979a61f95710dbe25-Abstract.html
- Denoising Diffusion Probabilistic Models, Ho, Jain, and Abbeel (2020): https://arxiv.org/abs/2006.11239
- GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium, Heusel et al. (2017), introducing FID: https://arxiv.org/abs/1706.08500
