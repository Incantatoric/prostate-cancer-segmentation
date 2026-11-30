# 2.5D U-Net grid search and attention ablation (April 2026)

Archived outputs of the project's final experiments: 13 trained configurations, their test metrics, training curves, the data split, and the checkpoint of the best model. Nothing here is needed to run the code.

## Provenance

| | |
|---|---|
| Code | Commit [`8f28127`](https://github.com/Incantatoric/prostate-cancer-segmentation/commit/8f28127) on branch `feat/unet-cross-attention` (`scripts/grid_search.py`, `trainer/train.py`, `scripts/analyze_runs.py`) |
| Data | PI-CAI public dataset, T2W + ADC, `strict` 128 × 128 crops centred on the prostate gland |
| Split | 218 / 46 / 48 patients (train / val / test), half csPCa-positive in each split, random seed 42 (`splits/`) |
| Training | Batch 64, AdamW, ReduceLROnPlateau, early stopping (patience 7), up to 50 epochs, combined focal + Dice loss |

## Results (test split, 48 patients)

Global Dice and sensitivity over all test slices, computed by `scripts/analyze_runs.py --split test` on each run's best checkpoint. "Width" is the channel count of the first encoder level (32 → widths 32/64/128/256).

| Run (`runs/run_<name>`) | LR | Width | Cross-attention | Focal α | Test Dice | Test sensitivity |
|---|---|---|---|---|---|---|
| **`lr0.0003_focal0.25_wd0.0001_fcb32_noattn`** | 3e-4 | 32 | no | 0.25 | **0.590** | **0.615** |
| `lr0.0003_focal0.25_wd0.0001_fcb64_noattn` | 3e-4 | 64 | no | 0.25 | 0.553 | 0.532 |
| `lr0.0005_focal0.25_wd0.0001_fcb64_noattn` | 5e-4 | 64 | no | 0.25 | 0.549 | 0.515 |
| `lr0.0005_focal0.25_wd0.0001_fcb32_attn` | 5e-4 | 32 | yes | 0.25 | 0.508 | 0.481 |
| `lr0.0003_focal0.25_wd0.0001_fcb32_attn` | 3e-4 | 32 | yes | 0.25 | 0.493 | 0.493 |
| `lr0.0003_focal0.25_wd0.0001_fcb48_attn` | 3e-4 | 48 | yes | 0.25 | 0.453 | 0.540 |
| `lr_0.0005` | 5e-4 | 64 | yes | — | 0.438 | 0.504 |
| `lr_0.0003` | 3e-4 | 64 | yes | — | 0.427 | 0.520 |
| `lr0.0005_focal0.25_wd0.0001_fcb64_attn` | 5e-4 | 64 | yes | 0.25 | 0.386 | 0.496 |
| `lr0.0005_focal0.4_attn` | 5e-4 | 64 | yes | 0.4 | 0.384 | 0.366 |
| `lr0.0005_focal0.25_wd0.0001_fcb48_attn` | 5e-4 | 48 | yes | 0.25 | 0.373 | 0.302 |
| `lr_0.001` | 1e-3 | 64 | yes | — | 0.366 | 0.321 |
| `lr0.0003_focal0.25_wd0.0001_fcb48_noattn` | 3e-4 | 48 | no | 0.25 | 0.168 | 0.893 |

Weight decay is 1e-4 wherever the run name includes `wd0.0001`. "—" marks early runs whose names don't record the loss settings.

**Findings**

- The best model has no cross-attention. At otherwise identical settings, removing the attention block raised test Dice from 0.493 to 0.590.
- The best model is also the best run on validation (Dice 0.423, see `grid_search/`), so the choice does not depend on the test set.
- The width-48 model without attention collapsed into over-segmentation: it found most lesion pixels (sensitivity 0.89) but marked far too much tissue (Dice 0.17).

`grid_search/` holds the per-trial validation and test metrics written during the search. A few configurations were retrained afterwards, so some test numbers there differ from the table above, which reflects the final checkpoints.

## Best model

`best_model/unet25d_lr0.0003_focal0.25_wd0.0001_fcb32_noattn_best.pth` is a PyTorch `state_dict` with 13.0 M parameters (50 MB). It loads with the model code on both `main` and commit `8f28127`:

```python
import torch
from models.unet2_5d import UNet2_5D

model = UNet2_5D(in_channels=3, n_classes=1, features=[32, 64, 128, 256], use_attention=False)
state = torch.load(
    "experiments/2026-04_unet25d_grid_search/best_model/"
    "unet25d_lr0.0003_focal0.25_wd0.0001_fcb32_noattn_best.pth",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state)
model.eval()

# t2, adc: tensors of shape (batch, 3, 128, 128), i.e. slices z-1, z, z+1
logits, _ = model(t2, adc)
mask = torch.sigmoid(logits) > 0.5
```

The other 12 checkpoints were not kept. They can be retrained from commit `8f28127` with the settings above. Training is not seeded, so a rerun gives close but not identical numbers.

## Contents

| Folder | Contents |
|---|---|
| `runs/run_<name>/` | `metrics_summary.log` (test metrics), `learning_curve.png`, `best_prediction.png` |
| `training_logs/` | Per-epoch train loss, validation loss and learning rate for each run |
| `grid_search/` | Grid-search summaries (CSV and JSON) with per-trial validation and test metrics |
| `splits/` | Patient-level split manifest and preprocessing inventory used by these runs |
| `best_model/` | Checkpoint of the best run |
