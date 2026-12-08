import copy
import json
import logging
import os
import random
import sys
from pathlib import Path

# Enable high-performance Hugging Face Xet transfers before huggingface_hub/timm is imported
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

# Ensure baselines root is in sys.path
project_root = str(Path(__file__).resolve().parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import torch
import torch.optim as optim

from config import ArtifactUploadConfig, TrainConfig
from dataset import CropVarietyImageDataLoader
from models import MODEL_REGISTRY, ImageModel
from tasks import ImageTrainer
from utils import upload_artifact_if_enabled

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_backbone_config(config: TrainConfig) -> None:
    backbone_name = config.model.backbone
    if backbone_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown backbone '{backbone_name}'. Available backbones: {available}.")


def build_backbone(config: TrainConfig, num_classes: int):
    validate_backbone_config(config)
    backbone_cls = MODEL_REGISTRY[config.model.backbone]
    return backbone_cls(classes_num=num_classes, pretrained=config.model.pretrained)


def write_runtime_config(config: TrainConfig, output_path: str) -> str:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config.model_dump(), f, indent=2)
    return str(path)


def run_training(
    config: TrainConfig,
    train_config_path: str,
    device: torch.device,
) -> tuple[str, str]:
    seed_everything(config.seed)

    loader_manager = CropVarietyImageDataLoader(
        batch_size=config.batch_size,
        dataloader_workers=config.dataloader_workers,
        prefetch_factor=config.prefetch_factor,
        cache_mode=config.cache_mode,
        image_cache_dir=config.image_cache_dir,
        image_size=config.image_features.image_size,
        seed=config.seed,
        splitter_config=config.dataset_splitter,
    )

    if config.model.num_classes != loader_manager.num_classes:
        logger.warning(
            f"Syncing config.model.num_classes ({config.model.num_classes}) -> "
            f"discovered dataset classes ({loader_manager.num_classes})."
        )
        config.model.num_classes = loader_manager.num_classes

    train_loader = loader_manager.get_dataloader(split="train", shuffle=True, drop_last=False)
    val_loader = loader_manager.get_dataloader(split="val", shuffle=False)
    test_loader = loader_manager.get_dataloader(split="test", shuffle=False)

    # Re-seed right before backbone construction so classifier head weight init is identical across runs
    seed_everything(config.seed)
    backbone = build_backbone(config, num_classes=loader_manager.num_classes)
    model = ImageModel(backbone=backbone).to(device)
    model_name = model.get_name()

    base_dir = config.ckpt_dir if config.ckpt_dir else "checkpoint"
    run_ckpt_dir = os.path.join(base_dir, config.dataset_splitter.dataset_name, model_name)
    runtime_cfg_path = write_runtime_config(config, os.path.join(run_ckpt_dir, "train_config.json"))

    optimizer = optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
    )

    trainer = ImageTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        config=config,
        device=device,
        class_names=loader_manager.class_names,
        optimizer=optimizer,
        train_config_path=runtime_cfg_path,
        split_dir=loader_manager.split_dir,
    )
    trainer.fit()

    return trainer.ckpt_dir, model_name


def main() -> None:
    train_config_path = "config/train_config.json"
    artifact_upload_config_path = "config/artifact_upload_config.json"

    config = TrainConfig.from_json(train_config_path)
    validate_backbone_config(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("==================================================")
    logger.info("Launching Rice / Maize Variety Baseline Training:")
    logger.info(f"  - Dataset:          {config.dataset_splitter.display_name} ({config.dataset_splitter.dataset_name}, {config.model.num_classes} classes)")
    logger.info(f"  - Dataset Path:     {config.dataset_splitter.resolved_dataset_path} (auto_download={config.dataset_splitter.auto_download})")
    logger.info(f"  - Split Protocol:   Official test untouched | train/val stratified ({int(round((1 - config.dataset_splitter.val_ratio) * 100))}:{int(round(config.dataset_splitter.val_ratio * 100))}, seed={config.dataset_splitter.seed})")
    logger.info(f"  - Device:           {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ({device})")
    logger.info(f"  - Seed (Train/Data):{config.seed} / {config.dataset_splitter.seed} (cuDNN deterministic=True)")
    logger.info(f"  - Backbone:         {config.model.backbone} (pretrained={config.model.pretrained})")
    logger.info(f"  - Image Size:       {config.image_features.image_size}x{config.image_features.image_size} (OpenCV INTER_LINEAR)")
    logger.info(f"  - Cache Mode:       {config.cache_mode}")
    logger.info(f"  - Epochs / Batch:   {config.epochs} / {config.batch_size}")
    logger.info(f"  - Optimizer / LR:   Adam / {config.learning_rate}")
    logger.info(f"  - Monitor Metric:   {config.monitor} (early_stopping={config.early_stopping}, patience={config.patience})")
    logger.info("==================================================")

    _, active_model_name = run_training(
        config=copy.deepcopy(config),
        train_config_path=train_config_path,
        device=device,
    )

    artifact_upload_config = ArtifactUploadConfig.from_json(artifact_upload_config_path)
    upload_artifact_if_enabled(
        upload_config=artifact_upload_config,
        config=config,
        active_model_name=active_model_name,
    )
    logger.info("Baseline training pipeline finished successfully!")


if __name__ == "__main__":
    main()
