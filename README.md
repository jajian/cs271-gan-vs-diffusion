# Comparing GAN and Diffusion Models on Fashion-MNIST

CS271 final project by James Jian and Aaron Dang, San José State University.

## Research question

When trained under the documented configurations on Fashion-MNIST, how does a vanilla GAN and a small DDPM compare in image quality, sample variation, training behavior, and computational cost?

## Implementation

- Fully connected GAN with a 100-dimensional latent vector, trained for 10 epochs.
- Time-conditioned convolutional DDPM noise predictor, trained for 10 initial epochs and 10 additional epochs, with 300 diffusion steps.
- A separate classifier trained on real Fashion-MNIST images for 3 epochs. Its 128-dimensional features support the evaluation.
- Pixel statistics, average pairwise Euclidean distances, feature-mean distance, and a stabilized Fréchet distance using the custom CNN features.

Both generators use 28×28 grayscale images normalized to [-1, 1], batch size 128, and Adam with learning rate 0.0002. 

## Files

| File | Purpose |
| --- | --- |
| `CS271_FinalProject.ipynb` | Experiment source and original saved outputs|
| `requirements.txt` | Direct package dependencies for a new environment |

## Run in Google Colab

1. Download or open `CS271_FinalProject.ipynb` from this repository. In Colab, use **File → Upload notebook**, or select this repository under the **GitHub** tab of the notebook picker.
2. Select **Runtime → Change runtime type → T4 GPU**, or an available CUDA GPU.
3. Check the environment cell. If a dependency is missing, install the packages listed in `requirements.txt`. 
4. Select **Runtime → Restart session and run all**. Execute the entire notebook in order

The initial diffusion sampling cells demonstrate the original clipped sampler. The final evaluation uses `sample_diffusion_images_corrected`, which applies posterior variance and clips only after the full reverse process. Execute both sections in order to follow the recorded experiment.


## Recorded results

| Measurement | Real | GAN | Diffusion |
| --- | ---: | ---: | ---: |
| Mean pixel value | 0.2829 | 0.2742 | 0.3760 |
| Pixel standard deviation | 0.3531 | 0.3410 | 0.3516 |
| Mean pairwise pixel distance | 11.4099 | 10.4630 | 12.0722 |
| Mean pairwise feature distance | 33.8059 | 25.0615 | 21.8014 |
| Distance from real feature mean | — | 5.0639 | 9.1540 |
| Custom CNN Fréchet distance | — | 90.4200 | 269.1455 |




