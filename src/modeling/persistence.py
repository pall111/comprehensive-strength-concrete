"""
Model persistence utilities.

Save and load trained model pipelines using joblib for efficient
serialization of sklearn objects and numpy arrays.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib

from src.modeling.config import MODELS_DIR

logger = logging.getLogger(__name__)


def save_model(
    pipeline: Any,
    model_name: str,
    output_dir: Optional[Union[str, Path]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a trained model pipeline to disk.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted sklearn Pipeline to save.
    model_name : str
        Name used for the output filename.
    output_dir : str or Path, optional
        Directory to save model. Defaults to config.MODELS_DIR.
    metadata : dict, optional
        Additional metadata to save alongside the model
        (e.g., metrics, params, feature names).

    Returns
    -------
    Path
        Path to the saved model file.
    """
    if output_dir is None:
        output_dir = Path(MODELS_DIR)
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save pipeline
    model_path = output_dir / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)
    logger.info("Model saved: %s", model_path)

    # Save metadata if provided
    if metadata:
        meta_path = output_dir / f"{model_name}_metadata.joblib"
        joblib.dump(metadata, meta_path)
        logger.info("Metadata saved: %s", meta_path)

    return model_path


def load_model(
    model_name: str,
    model_dir: Optional[Union[str, Path]] = None,
) -> Any:
    """Load a saved model pipeline from disk.

    Parameters
    ----------
    model_name : str
        Name of the model (without extension).
    model_dir : str or Path, optional
        Directory containing saved models. Defaults to config.MODELS_DIR.

    Returns
    -------
    Pipeline
        Loaded sklearn Pipeline.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    """
    if model_dir is None:
        model_dir = Path(MODELS_DIR)
    else:
        model_dir = Path(model_dir)

    model_path = model_dir / f"{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    pipeline = joblib.load(model_path)
    logger.info("Model loaded: %s", model_path)
    return pipeline


def load_model_metadata(
    model_name: str,
    model_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load model metadata from disk.

    Parameters
    ----------
    model_name : str
        Name of the model (without extension).
    model_dir : str or Path, optional
        Directory containing saved models.

    Returns
    -------
    dict
        Model metadata.

    Raises
    ------
    FileNotFoundError
        If the metadata file does not exist.
    """
    if model_dir is None:
        model_dir = Path(MODELS_DIR)
    else:
        model_dir = Path(model_dir)

    meta_path = model_dir / f"{model_name}_metadata.joblib"

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    metadata = joblib.load(meta_path)
    logger.info("Metadata loaded: %s", meta_path)
    return metadata


def save_all_models(
    trained_models: Dict[str, Dict[str, Any]],
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Path]:
    """Save all trained models from a training run.

    Parameters
    ----------
    trained_models : dict
        Output from :func:`train_all_models`.
    output_dir : str or Path, optional
        Output directory.

    Returns
    -------
    dict
        Mapping of model_name -> saved file path.
    """
    saved_paths: Dict[str, Path] = {}

    for name, model_data in trained_models.items():
        if "error" in model_data:
            logger.warning("Skipping %s (failed during training).", name)
            continue

        metadata = {
            "tuning_results": model_data.get("tuning_results"),
            "cv_results": model_data.get("cv_results"),
        }

        path = save_model(
            pipeline=model_data["pipeline"],
            model_name=name,
            output_dir=output_dir,
            metadata=metadata,
        )
        saved_paths[name] = path

    logger.info("Saved %d models to %s", len(saved_paths), output_dir or MODELS_DIR)
    return saved_paths
