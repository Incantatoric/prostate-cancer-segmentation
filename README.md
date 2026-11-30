# Prostate Cancer Segmentation on MRI (PI-CAI)

A deep-learning pipeline that outlines clinically significant prostate cancer (csPCa) on prostate MRI. A 2.5D dual-encoder U-Net reads T2-weighted and ADC scans through separate encoders and fuses them at the bottleneck, optionally with cross-attention. It is trained and evaluated on the public [PI-CAI](https://pi-cai.grand-challenge.org/) dataset.

Team project for Georgia Tech's graduate Deep Learning course (CS 7643), spring 2026.

![T2 MRI slice, expert lesion outline, and model prediction](experiments/2026-04_unet25d_grid_search/runs/run_lr0.0003_focal0.25_wd0.0001_fcb32_noattn/best_prediction.png)
*Best-case test slice (slice Dice 0.93). Across the whole test set, the best model scores Dice 0.59.*

## Results

Thirteen configurations (learning rate, network width, cross-attention on or off, focal-loss α) were trained and scored on a held-out test set of 48 patients, half of them with csPCa.

| Model | Test Dice | Test sensitivity |
|---|---|---|
| **Width 32, no cross-attention (best)** | **0.590** | **0.615** |
| Same settings, with cross-attention | 0.493 | 0.493 |
| Best model with cross-attention (width 32, lr 5e-4) | 0.508 | 0.481 |

Removing the cross-attention block gave the best model: at otherwise identical settings, test Dice rose from 0.493 to 0.590. The same model was also the best run on validation, so the choice does not depend on the test set.

The full results table, per-epoch training logs, learning curves, the data split and the best checkpoint (50 MB) are in [`experiments/2026-04_unet25d_grid_search`](experiments/2026-04_unet25d_grid_search/).

## Repository guide

| Branch or folder | Contents |
|---|---|
| `main` | Latest pipeline: strict, shift and adaptive preprocessing, the 2.5D U-Net, a 2D U-Net, training and evaluation scripts |
| `feat/unet-cross-attention` | The exact code behind the results above (commit [`8f28127`](https://github.com/Incantatoric/prostate-cancer-segmentation/commit/8f28127)), including the grid-search and fusion-ablation scripts |
| `experiments/` | Archived outputs of the final experiments |
| Other branches | Development history, kept unchanged |

## Data

The dataset is not included. Extract the [PI-CAI public training and development images](https://zenodo.org/records/6624726) (CC BY-NC 4.0) into `images/` (one folder per patient), and copy three folders from [picai_labels](https://github.com/DIAGNijmegen/picai_labels) into `labels/`:

| `labels/` folder | Path in picai_labels |
|---|---|
| `resampled/` | `csPCa_lesion_delineations/human_expert/resampled` |
| `Bosma22b/` | `anatomical_delineations/whole_gland/AI/Bosma22b` |
| `Yuan23/` | `anatomical_delineations/zonal_pz_tz/AI/Yuan23` |

Then set `IS_ONE_DRIVE = False` in `utils/loader.py` so the loader reads these local folders.

## Team

This was a team project, and each member's work is visible in the commit history. This repository mirrors the original team repository, [Njenkins37/prostate_neural_network](https://github.com/Njenkins37/prostate_neural_network), with every branch and its full history. It also adds the experiment outputs that were never committed there.

My contributions:

- Data pipeline: MRI loading with ADC-to-T2 spatial alignment, strict and shift gland-centred cropping, class-balanced patient splits
- The 2.5D dual-encoder U-Net pipeline, from preprocessing through training
- The cross-attention ablation (`use_attention`), the grid search and the run analysis

---

## 1. Project Structure
```text
.
├── config/
│   ├── dataset.yaml            # Master configuration for data & pipeline
│   └── default.yaml
├── experiments/                # Archived results, training logs and best checkpoint
├── models/
│   ├── blocks.py               # Custom NN modules (CrossAttention, DoubleConv)
│   ├── unet2_5d.py             # Master architecture
│   └── weights/                # Saved .pth weights and CSV logs
├── scripts/
│   ├── analyze_runs.py         # Automated evaluation & metric plotting
│   ├── generate_splits.py      # Train/Val/Test manifest generator
│   ├── preprocess_dataset.py   # CoM Centering and spatial resampling
│   └── preprocess_negatives.py # Healthy patient extraction
├── trainer/
│   ├── dataset.py              # PyTorch 2.5D DataLoader with Z-Score normalization
│   ├── losses.py               # Combined Focal + Dice Loss for severe imbalance
│   └── train.py                # AMP-optimized training loop with Early Stopping
└── utils/
    ├── loader.py               # Robust percentile normalization and ITK resampling
    └── viewer.py
```

---

## 2. Getting Started
1. Clone the repository locally.
2. Create a virtual environment: `python -m venv .venv`
3. Activate the environment:
   * **Mac/Linux:** `source .venv/bin/activate` 
   * **Windows:** `.venv\Scripts\activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Install the project locally: `pip install -e .`

---

## 3. Configuration (`config/dataset.yaml`)
All hyperparameters for data preprocessing and ML splitting are centralized in `config/dataset.yaml`. Adjust the `strategy` and `balancing` modes here before running the pipeline.

```yaml
dataset:
  crop_size: 128
  strategy: "strict"  # Options: "strict", "shift"

balancing:
  mode: "auto_balance" # Options: "auto_balance", "clinical_override"
  clinical_negative_cases: [] 

splits:
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  random_seed: 42
```

---

## 4. Preprocessing Pipeline (`scripts/preprocess_dataset.py`)
To solve the spatial variance in MRI scans, we center the prostate and extract normalized physical tensors across T2 and ADC modalities.

### Key Design Decisions:
* **Anatomical Centering:** We use the AI-generated Whole Gland mask (**Bosma22b**) to calculate the Center of Mass (CoM). This ensures the crop is centered on the organ, not just the tumor, providing consistent anatomical context.
* **Dynamic Resolution:** Controlled via `crop_size` in the YAML (Default 128x128). At ~0.5mm/pixel, a 128 crop safely encapsulates the average prostate (~40-50mm) plus a healthy margin.
* **Registration:** ADC images (lower resolution) are resampled into the T2 reference space before cropping to ensure 1:1 pixel alignment for the Cross-Attention bottleneck.

### Crop Strategies:
We provide two modes to facilitate ablation studies on spatial alignment:
1.  **Strict (Default):** Rejects any patient where the bounding box clips the tumor. 
    * *Use case:* When absolute anatomical centering is required.
2.  **Shift:** If a tumor is clipped, the script recalculates the CoM based on the tumor and shifts the box.
    * *Use case:* Maximizing training data and testing robustness to off-center anatomy.

```mermaid
graph LR
    A[Raw T2 & ADC Scans] --> B[Resample ADC to T2 Physical Space]
    B --> C{Crop centered on Prostate Gland}
    C -->|Success: Tumor Inside| D[Save Clean Case]
    C -->|Fail: Tumor Clipped| E{Strategy == Shift?}
    E -->|No| F[REJECT: Strict Mode]
    E -->|Yes| G[Shift Center to Tumor CoM]
    G --> H{Does Tumor Fit Now?}
    H -->|Yes| I[Save Shifted Case]
    H -->|No| J[REJECT: Tumor too massive]
```

**To run the extractor and generate the PyTorch splits:**
```bash
python scripts/preprocess_dataset.py
python scripts/generate_splits.py
```

### Alternative: Adaptive Prostate-BBox Cropping (`scripts/preprocess_adaptive.py`)
A second preprocessor produces tensors using a per-case adaptive bounding box around the prostate (and any lesion) instead of a fixed cookie-cutter crop. Positives and negatives are processed in a single pass, and gland/zone masks are persisted alongside `lesion` for downstream experiments.

Output drops into `data/processed_tensors_adaptive_<crop_size>/` and an inventory at `data/processed_inventory_adaptive_<crop_size>.json` — the same naming convention as the strict/shift pipeline, so the trainer and evaluator pick it up automatically once `strategy: "adaptive"` is set in `config/dataset.yaml`.

```bash
# config/dataset.yaml -> strategy: "adaptive"
python scripts/preprocess_adaptive.py --output_size 128 --padding 16
python scripts/generate_splits.py
python trainer/train.py --lr 1e-3 --batch_size 64
```

`preprocess_negatives.py` is **not** needed for this strategy — `preprocess_adaptive.py` handles both classes.

---

## 5. Model Architecture & Training
This project utilizes a custom **2.5D Dual-Encoder U-Net**. 
Instead of concatenating T2 and ADC scans blindly at the input, the network uses two separate encoder branches to extract modality-specific features. These features are then fused at the bottleneck using a `CrossAttentionBlock`, allowing the network to dynamically weigh T2 spatial resolution against ADC cellular density.

### Hardware Optimization (AMP)
The training engine (`trainer/train.py`) is fully optimized for modern GPUs using **Automatic Mixed Precision (AMP)** via `torch.amp.autocast`. 
* **FP16 Stability:** Attention energy matrices are explicitly shielded from PyTorch's native `.autocast` using a nested float32 context to prevent dot-product saturation and `NaN` gradient explosions.
* **Loss Function:** We utilize a custom `CombinedFocalDiceLoss`. Focal Loss forces gradient updates on hard-to-predict tumor pixels, while Dice Loss guarantees morphological spatial overlap, entirely ignoring the massive class imbalance of the healthy background.

**To execute a training run:**
```bash
# Example: Training with learning rate 1e-3
python trainer/train.py --lr 1e-3 --batch_size 64
```

---

## 6. Evaluation & Visualization
Instead of manual evaluations, use the automated analysis script. It aggregates all trained weights, pairs them with their CSV logs, computes the global **Dice Similarity Coefficient** and **Sensitivity (Recall)**, and plots both the learning curves and a 3-panel visual prediction.

**To analyze all runs on the Test set:**
```bash
python scripts/analyze_runs.py --split test
```
*(Outputs structured folders with metrics and PNGs to the `results/` directory)*

---

## 7. Future Work
* **N4ITK Bias Field Correction:** To flatten low-frequency magnetic field inhomogeneities across different MRI scanner vendors.
* **Elastic Deformations & Augmentations:** Introduce physical warping, affine translations, and Gaussian noise to the `PICAI25DDataset` to aggressively combat spatial memorization and improve generalizability.
* **Spatial Dropout:** Implement `nn.Dropout2d` to drop entire feature channels, preventing channel co-adaptation between the T2 and ADC encoders.
* MLFlow, Optuna, incorporating all the hyperparameters including strategies and data-level hyperparameters.