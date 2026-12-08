# Rice & Maize Variety Classification (Whole Growth Period)

Image-based intraspecific crop variety identification across the whole growth period for **Rice (93 varieties, 11,170 images)** and **Maize (224 varieties, 5,599 images)**, benchmarked against *Img2Variety* (Plant Phenomics 8, 2026, 100151).

## Resources

* **Dataset (Hugging Face):** https://huggingface.co/datasets/hoangphihung442004/Rice_Maze_Dataset
  * `rice/` (`wgsr_rice.zip`): 93 classes — 8,895 official train / 2,275 official test (`360×480` PNG).
  * `maize/` (`wgsm_maize.zip`): 224 classes — 4,307 official train / 1,292 official test (`409×342` PNG).
* **Experiment Results (Hugging Face):** https://huggingface.co/datasets/hoangphihung442004/Results_Rice_Maize
  * Baseline artifacts are uploaded to branch `baseline` under `rice/` and `maize/`.

## Branch Organization

* `main`: Clean repository scaffold (`.gitignore`, documentation).
* `baselines`: Standardized single-task baseline training & evaluation pipeline for both **Rice** and **Maize** (Official Holdout Split preserving 100% original `test/` + stratified 80:20 `train`/`val` from original `train/`, OpenCV Jetson-safe preprocessing, RAM image cache, 17 pretrained backbones, automatic HF dataset download & artifact zip upload).
