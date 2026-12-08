import json
import logging
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field, model_validator


logger = logging.getLogger(__name__)

DEFAULT_IMAGE_CACHE_ROOT = "/marimo/image_cache"
VALID_CACHE_MODES = ("ram", "disk", "none")
VALID_MONITOR_MODES = ("loss", "accuracy")
VALID_DATASETS = ("rice", "maize")

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "rice": {
        "display_name": "Rice",
        "num_classes": 93,
        "zip_filename": "wgsr_rice.zip",
        "subdir": "rice",
    },
    "maize": {
        "display_name": "Maize",
        "num_classes": 224,
        "zip_filename": "wgsm_maize.zip",
        "subdir": "maize",
    },
}


class ImageFeaturesConfig(BaseModel):
    """Input image preprocessing parameters."""

    image_size: int = Field(
        default=224,
        gt=0,
        description="Target square width and height (ImageNet standard: 224).",
    )


class ModelConfig(BaseModel):
    """Backbone selection parameters."""

    backbone: str = Field(
        default="DenseNet121",
        description="Backbone class name registered in baselines.models.MODEL_REGISTRY.",
    )
    pretrained: bool = Field(
        default=True,
        description="Whether to load ImageNet pretrained weights.",
    )
    num_classes: Optional[int] = Field(
        default=93,
        gt=1,
        description="Number of target variety classes (93 for rice, 224 for maize; null auto-resolves from dataset_name).",
    )


class SplitterConfig(BaseModel):
    """Official Holdout Split settings (100% original test/ + stratified train/val from original train/)."""

    dataset_name: Literal["rice", "maize"] = Field(
        default="rice",
        description="Active crop dataset: 'rice' (93 classes) or 'maize' (224 classes).",
    )
    dataset_root: str = Field(
        default="/marimo/Rice_Maze_Dataset",
        description="Root directory containing 'rice/' and 'maize/' dataset folders on Marimo.",
    )
    dataset_path: Optional[str] = Field(
        default=None,
        description="Optional explicit override path to the dataset folder containing train/ and test/. Defaults to <dataset_root>/<dataset_name>.",
    )
    hf_repo_id: str = Field(
        default="hoangphihung442004/Rice_Maze_Dataset",
        description="Hugging Face dataset repository ID for auto-download when local data is absent.",
    )
    auto_download: bool = Field(
        default=True,
        description="Automatically download & extract wgsr_rice.zip / wgsm_maize.zip from Hugging Face if missing locally.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for reproducible per-class stratified train/val split from original train/.",
    )
    val_ratio: float = Field(
        default=0.2,
        gt=0.0,
        lt=1.0,
        description="Validation ratio carved per class from the official train/ split (default: 0.2 -> 80% train / 20% val).",
    )
    use_existing_splits: bool = Field(
        default=True,
        description="Load pre-generated fixed split manifests under <dataset_path>/splits/ if present.",
    )
    save_results: bool = Field(
        default=True,
        description="Whether to export split manifests (CSV, JSONL, class_names.json, summary.json).",
    )

    @property
    def resolved_dataset_path(self) -> Path:
        if self.dataset_path:
            return Path(self.dataset_path)
        return Path(self.dataset_root) / DATASET_SPECS[self.dataset_name]["subdir"]

    @property
    def display_name(self) -> str:
        return str(DATASET_SPECS[self.dataset_name]["display_name"])

    @property
    def expected_num_classes(self) -> int:
        return int(DATASET_SPECS[self.dataset_name]["num_classes"])

    @property
    def zip_filename(self) -> str:
        return str(DATASET_SPECS[self.dataset_name]["zip_filename"])


class ImageTrainConfig(BaseModel):
    """Unified training configuration for Rice (93-class) and Maize (224-class) variety classification."""

    seed: int = Field(
        default=42,
        ge=0,
        description="Random seed for weight initialization, augmentation, DataLoader shuffling, and cuDNN determinism.",
    )
    epochs: int = Field(default=100, gt=0, description="Maximum training epochs.")
    batch_size: int = Field(default=32, gt=0, description="Mini-batch size.")
    dataloader_workers: int = Field(
        default=-1,
        ge=-1,
        description="Number of DataLoader workers (-1 selects automatically).",
    )
    prefetch_factor: Optional[int] = Field(
        default=None,
        description="Prefetch factor per DataLoader worker (None uses PyTorch default).",
    )
    learning_rate: float = Field(default=1e-4, gt=0.0, description="AdamW initial learning rate.")
    weight_decay: float = Field(default=1e-4, ge=0.0, description="Weight decay for AdamW optimizer.")
    ckpt_dir: str = Field(default="checkpoint/", description="Base directory to save checkpoints and logs.")
    monitor: Literal["loss", "accuracy"] = Field(
        default="loss",
        description="Validation metric to monitor for best checkpoint & early stopping: 'loss' or 'accuracy'.",
    )
    early_stopping: bool = Field(default=True, description="Enable/disable EarlyStopping.")
    patience: int = Field(default=15, gt=0, description="Early stopping patience epochs.")
    delta: float = Field(default=0.0, ge=0.0, description="Minimum improvement threshold for early stopping.")
    cache_mode: Literal["ram", "disk", "none"] = Field(
        default="ram",
        description="Image cache mode: 'ram' (uint8 RGB in memory), 'disk' (.pkl cache), or 'none'.",
    )
    image_cache_dir: str = Field(
        default=DEFAULT_IMAGE_CACHE_ROOT,
        description="Root directory for disk cache when cache_mode='disk'.",
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset_splitter: SplitterConfig = Field(default_factory=SplitterConfig)
    image_features: ImageFeaturesConfig = Field(default_factory=ImageFeaturesConfig)

    @model_validator(mode="after")
    def sync_num_classes_with_dataset(self) -> "ImageTrainConfig":
        expected = self.dataset_splitter.expected_num_classes
        known_counts = {spec["num_classes"] for spec in DATASET_SPECS.values()}
        if self.model.num_classes is None:
            self.model.num_classes = expected
        elif self.model.num_classes != expected:
            if self.model.num_classes in known_counts and self.dataset_splitter.dataset_path is None:
                logger.warning(
                    f"model.num_classes={self.model.num_classes} does not match dataset_name="
                    f"'{self.dataset_splitter.dataset_name}' (expected {expected}). "
                    f"Auto-updating model.num_classes -> {expected}."
                )
                self.model.num_classes = expected
            elif self.dataset_splitter.dataset_path is None:
                raise ValueError(
                    f"model.num_classes={self.model.num_classes} is invalid for dataset_name="
                    f"'{self.dataset_splitter.dataset_name}' (expected {expected})."
                )
        return self

    @classmethod
    def from_json(cls, path: str = "config/train_config.json") -> "ImageTrainConfig":
        logger.info(f"Loading training configuration from JSON: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


TrainConfig = ImageTrainConfig
