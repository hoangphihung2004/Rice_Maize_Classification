import logging
import os
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from config import ArtifactUploadConfig, TrainConfig

logger = logging.getLogger(__name__)

EXCLUDED_ZIP_DIRS = {
    ".git",
    ".idea",
    ".vscode",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "ENV",
    "Rice_Maze_Dataset",
}
EXCLUDED_ZIP_SUFFIXES = {".pdf", ".zip", ".tar", ".gz", ".pyc", ".pyo"}


def safe_filename_part(value: str) -> str:
    safe_chars = [c if (c.isascii() and (c.isalnum() or c in ("-", "_", "."))) else "_" for c in str(value)]
    return "".join(safe_chars).strip("._-") or "unknown"


def build_artifact_filename(
    config: TrainConfig,
    timestamp: str,
    suffix: str = ".zip",
) -> str:
    """
    Build concise parallel-safe artifact filename with short dataset tag + backbone + timestamp.
    Examples:
      - Rice_DenseNet121_20261208_154500.zip
      - Maize_DenseNet121_20261208_154500.zip
    """
    suffix = suffix if suffix.startswith(".") else f".{suffix}"
    parts = [
        config.dataset_splitter.display_name,
        config.model.backbone,
        timestamp,
    ]
    stem = "_".join(safe_filename_part(p) for p in parts)
    return f"{stem}{suffix}"


def build_path_in_repo(config: TrainConfig, artifact_filename: str) -> str:
    """Place Rice runs under rice/ and Maize runs under maize/ to avoid cross-dataset clutter."""
    dataset_folder = safe_filename_part(config.dataset_splitter.dataset_name)
    return f"{dataset_folder}/{artifact_filename}"


def zip_source_and_results(
    source_dir: str,
    zip_path: str,
    dataset_name: str,
    active_model_name: str,
) -> Path:
    """
    Zip BOTH source code (baselines/, README.md, .gitignore) AND the checkpoints/results
    produced by the current run (checkpoint/<dataset_name>/<active_model_name>/).
    Strictly excludes Rice_Maze_Dataset/, .git/, __pycache__/, .venv/, *.pdf, *.zip.
    """
    source_path = Path(source_dir).resolve()
    output_path = Path(zip_path).resolve()

    if not source_path.is_dir():
        raise FileNotFoundError(f"Artifact source_dir not found: '{source_path}'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    file_count = 0

    logger.info("==================================================")
    logger.info(f"Creating artifact zip (source code + results) from: '{source_path}'")
    logger.info(f"Output zip path:                                     '{output_path}'")
    logger.info("==================================================")

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_path.rglob("*")):
            if not file_path.is_file():
                continue

            resolved_file = file_path.resolve()
            if resolved_file == output_path:
                continue

            rel_parts = file_path.relative_to(source_path).parts
            if any(part in EXCLUDED_ZIP_DIRS for part in rel_parts):
                continue
            if file_path.suffix.lower() in EXCLUDED_ZIP_SUFFIXES:
                continue

            # Filter checkpoint/ so we only pack the active dataset + active model run
            if "checkpoint" in rel_parts:
                ckpt_idx = rel_parts.index("checkpoint")
                sub_parts = rel_parts[ckpt_idx + 1 :]
                if len(sub_parts) < 2:
                    continue
                if sub_parts[0] != dataset_name or sub_parts[1] != active_model_name:
                    continue

            zf.write(resolved_file, arcname=file_path.relative_to(source_path).as_posix())
            file_count += 1

    size_mb = output_path.stat().st_size / (1024 ** 2)
    logger.info(f"Artifact zip created successfully: {file_count:,} files | {size_mb:.2f} MB -> '{output_path}'")
    return output_path


def upload_artifact_if_enabled(
    upload_config: ArtifactUploadConfig,
    config: TrainConfig,
    active_model_name: str,
) -> Optional[Path]:
    if not upload_config.enabled:
        logger.info("Artifact upload is disabled. Skipping Hugging Face upload.")
        return None

    if not upload_config.repo_id:
        raise ValueError("artifact_upload.repo_id must be set when artifact_upload.enabled is true.")

    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except ImportError:
            token = None
    if not token:
        raise EnvironmentError(
            "HF_TOKEN environment variable must be set or Hugging Face CLI login must be active for upload."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact_filename = build_artifact_filename(config=config, timestamp=timestamp, suffix=".zip")
    path_in_repo = build_path_in_repo(config=config, artifact_filename=artifact_filename)

    output_zip_path = Path(upload_config.zip_path).with_name(artifact_filename)
    artifact_zip = zip_source_and_results(
        source_dir=upload_config.source_dir,
        zip_path=str(output_zip_path),
        dataset_name=config.dataset_splitter.dataset_name,
        active_model_name=active_model_name,
    )

    revision = upload_config.revision or "baseline"
    if upload_config.create_repo:
        api.create_repo(
            repo_id=upload_config.repo_id,
            repo_type=upload_config.repo_type,
            exist_ok=True,
        )
        if revision != "main":
            api.create_branch(
                repo_id=upload_config.repo_id,
                repo_type=upload_config.repo_type,
                branch=revision,
                exist_ok=True,
            )

    logger.info("==================================================")
    logger.info(f"Uploading artifact to Hugging Face repo: '{upload_config.repo_id}'")
    logger.info(f"  - Repo type:    '{upload_config.repo_type}'")
    logger.info(f"  - Branch:       '{revision}'")
    logger.info(f"  - Path in repo: '{path_in_repo}'")
    logger.info("==================================================")

    api.upload_file(
        path_or_fileobj=str(artifact_zip),
        path_in_repo=path_in_repo,
        repo_id=upload_config.repo_id,
        repo_type=upload_config.repo_type,
        revision=revision,
        commit_message=f"Upload {path_in_repo}",
    )
    logger.info(f"Successfully uploaded '{path_in_repo}' to '{upload_config.repo_id}@{revision}'.")
    return artifact_zip
