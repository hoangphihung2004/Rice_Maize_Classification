# Rice & Maize Variety Classification — Baselines (`baselines/`)

Standardized pure single-task image classification baseline pipeline for **Rice (93 varieties)** and **Maize (224 varieties)** across the whole growth period, designed for **Marimo (Linux GPU)** training and **OpenCV / Jetson** deployment parity.

## Key Design

* **100% Config-Driven:** All parameters (`dataset_name`, `backbone`, `image_size`, `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `monitor`, `early_stopping`, `cache_mode`, auto-download, HF artifact upload) live in `config/train_config.json` and `config/artifact_upload_config.json` — run directly with `python main.py` (no CLI flags required).
* **Dual-Dataset Support (`"rice"` & `"maize"`):**
  * **Rice (93 classes, `360×480` PNG):** 8,895 official train → ~7,116 train / ~1,779 val (stratified 80:20, `seed=42`) + **2,275 official test** (100% untouched).
  * **Maize (224 classes, `409×342` PNG):** 4,307 official train → ~3,446 train / ~861 val (stratified 80:20, `seed=42`) + **1,292 official test** (100% untouched). Safe minority-class handling (`n_val = max(1, min(n - 1, round(n * val_ratio)))`) guarantees `>= 1` train and `>= 1` val sample per class (Maize class `227`: 3 train / 1 val).
* **Automatic Marimo Dataset Setup:** When `auto_download: true` and `/marimo/Rice_Maze_Dataset/<dataset_name>/{train,test}` is missing, automatically downloads and extracts `wgsr_rice.zip` or `wgsm_maize.zip` from `hoangphihung442004/Rice_Maze_Dataset` (with `snapshot_download` fallback).
* **Jetson-Safe Preprocessing:** OpenCV (`cv2.imdecode` → `BGR2RGB` → `cv2.resize(224, 224, INTER_LINEAR)`) + standard `torchvision.transforms.Compose` (`ToTensor` + ImageNet `Normalize`).
* **RAM Image Cache:** `cache_mode="ram"` preloads all `224×224 uint8` RGB images once (~1.68 GB RAM for Rice, ~0.84 GB RAM for Maize).
* **Monitoring:** 2 modes (`"loss"` or `"accuracy"`) with `EarlyStopping` and best checkpointing (`checkpoint/<dataset_name>/<model_name>/image_best.pt`).
* **Metrics & Complexity:** Accuracy, Macro & Weighted Precision/Recall/F1/ROC-AUC (OvR), mAP (Macro), Confusion Matrices (Best Val & Test), per-class Test CSV, classification report, `Total/Trainable Params (M)`, `GFLOPs` (`2 × MACs / 1e9` via `thop` on deepcopy), `Model Size (MB)`, `Training Time (s)`, `Inference Time (ms/sample)`, `Throughput (FPS)`.
* **Parallel-Safe Hugging Face Artifact Upload:** Zips source code and active run results (`checkpoint/<dataset_name>/<model_name>/`) and uploads to branch **`baseline`** of `hoangphihung442004/Results_Rice_Maize` at:
  * `rice/Rice_<Backbone>_<YYYYMMDD_HHMMSS>.zip`
  * `maize/Maize_<Backbone>_<YYYYMMDD_HHMMSS>.zip`

## Reference Benchmarks (*Img2Variety*, Plant Phenomics 2026)

| Dataset | Classes | Best CNN Baseline (CE) | Img2Variety SOTA (DenseNet121 + GMMA + ACE) |
| :--- | :---: | :---: | :---: |
| **Rice** | 93 | DenseNet121: **74.95%** Acc (Macro-F1: 73.40%) | **88.66%** Acc (Macro-F1: **88.34%**) |
| **Maize** | 224 | VGG19 / DenseNet121: **46.05% / 42.88%** Acc (DenseNet121 Macro-F1: 41.64%) | **79.95%** Acc (Macro-F1: **78.62%**) |

## Usage on Marimo (Linux GPU)

```bash
cd /marimo/Rice_Maize_Classification/baselines
pip install --upgrade pip
pip install -r requirements.txt
nohup python main.py > main.log 2>&1 &
tail -n +1 -f main.log
```

To switch between **Rice** and **Maize** (or change backbone), edit `config/train_config.json`:
* Rice: `"dataset_name": "rice"`, `"num_classes": 93`, `"backbone": "DenseNet121"`
* Maize: `"dataset_name": "maize"`, `"num_classes": 224`, `"backbone": "DenseNet121"`

## Available Backbones (`MODEL_REGISTRY`)

`MobileNetV2`, `MobileNetV3Small`, `EfficientNetB0`, `ResNet18`, `ResNet50`, `DenseNet121`, `DenseNet201`, `ConvNeXtTiny`, `SwinTiny`, `ViTBase16`, `MobileViTXXS`, `MobileViTXS`, `MobileViTv2_050`, `MobileViTv2_075`, `MambaOutFemto`, `MambaOutTiny`, `MambaVisionT`.
