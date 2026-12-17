# U-Net vs Atomap for atomic-column localisation in In₂Se₃ STEM images

**AI/ML for Microscopy Hackathon 3 (Dec 15–17, 2026) · Challenge 1.20: Accurate Interatomic Distance Measurement in STEM Images of Quintuple-Layer Materials**

Team: Nastaran Pourshab

## Summary

A U-Net locates atomic columns in noisy simulated HAADF-STEM images of β-In₂Se₃ far more accurately than Atomap (2D Gaussian fitting), and measures in-plane, out-of-plane and van der Waals (vdW) gap distances to within about 2 pm.

| Metric (95 test images, ~8,300 columns) | U-Net | Atomap (tuned) |
| --- | --- | --- |
| Recall / precision | 1.000 / 0.999 | 0.907 / 0.960 |
| Position error (mean ± std) | 2.33 ± 1.34 pm | 8.17 ± 7.70 pm |
| In-plane distance, mean abs. error | 1.77 pm | 5.95 pm |
| Out-of-plane distance, mean abs. error | 1.58 pm | 8.38 pm |
| vdW-gap distance, mean abs. error | 1.75 pm | 12.99 pm |
| vdW-gap bias | +0.10 pm | +11.90 pm |
| Time per image | 0.09 s | ~1.3 s |

The U-Net stays at 2–3 pm error across the full electron-dose range, while Atomap's error roughly doubles at low dose. No Atomap setting (12 tested on validation data) combines high recall with low error.

## Method

1. **Data.** 1,000 simulated images (256 × 256 px, 0.0992 Å/px; 100 clean, 900 high-noise), split 805/100/95 (train/validation/test), stratified by noise level and thickness.
2. **U-Net.** A 3-level U-Net maps each image to a heat-map with a Gaussian (σ = 1.5 px) at every true column. Trained with MSE loss, Adam and a cosine schedule on random 128 × 128 patches with rotation and flip augmentation; the best validation checkpoint is kept.
3. **Sub-pixel positions.** Heat-maps are averaged over 8 flips and rotations; each peak above 0.3 is refined by a weighted centroid in a 5 × 5 window.
4. **Baseline.** Atomap (peak finding → centre of mass → 2D Gaussian), with peak separation and pre-smoothing tuned on validation images.
5. **Evaluation.** Identical for both methods: Hungarian matching within 0.5 Å, columns within 1 Å of the border excluded; in-plane, out-of-plane and vdW-gap neighbour pairs built from the ground-truth layer labels.

## Files

| File | Contents |
| --- | --- |
| `microscopy-hackathon-V4-clean.ipynb` | full pipeline with outputs: data loading, training, prediction, Atomap baseline and tuning, evaluation, figures |
| `unet_best.pt` | trained U-Net weights (PyTorch) |
| `results_per_image.csv` | per-image results for both methods |
| `split.csv` | train/validation/test assignment of every image |
| `requirements.txt` | Python packages |

## How to run

1. Get the challenge dataset (`datasets_In2Se3`, folder `N1000_clean10_low0_high90`) from the organisers. It is not included here.
2. Install the packages: `pip install -r requirements.txt`
3. Open the notebook and run all cells. On Kaggle or Colab, use a GPU; the notebook finds the dataset under `/kaggle/input` automatically, or set the environment variable `DATA_ROOT` to the folder containing `labels.csv`.

Training takes about 10 minutes on a single GPU. To skip training, load the saved weights:

```python
model = UNet().to(DEV)
model.load_state_dict(torch.load("unet_best.pt", map_location=DEV))
```

## Limitations

Results are on simulated data only; edge columns are excluded; only In₂Se₃ was tested. Next steps: experimental images, transfer to Bi₂Te₃, and a sub-pixel offset head.

## Acknowledgements

Dataset and challenge by the AI/ML for Microscopy Hackathon 3 organisers. Atomap: Nord et al., *Advanced Structural and Chemical Imaging* 3, 9 (2017).
