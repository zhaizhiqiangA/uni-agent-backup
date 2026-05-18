"""Dataset utilities for the blackbox SWE-agent recipe.

Lightweight wrapper around parquet loading — no preprocessing.
Parquet files are produced by ``examples/data_preprocess/`` scripts with the
canonical fields already in place (``prompt``, ``agent_name``,
``extra_info.tools_kwargs``).  Field mapping to the blackbox framework's
expected keys (``raw_prompt``, ``tools_kwargs``) happens at the point of use,
matching the white-box pattern in ``examples/agent_interaction/parallel_infer.py``.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _remap_image_to_local(image_name: str) -> str:
    """Convert a remote-registry SWE-bench image name to a local name.

    Remote: ``<registry>/sweb.eval.x86_64.<repo>_1776_<id>:<tag>``
    Local:  ``sweb.eval.x86_64.<repo>__<id>:latest``

    If the image name does not match the remote-registry pattern, return as-is.
    """
    # Remote names contain a registry prefix (e.g. "xxx.cr.volces.com/...")
    # and use "_1776_" where local names use "__".
    parts = image_name.split("/")
    # Take the last component (strip registry namespace)
    basename = parts[-1] if len(parts) > 1 else image_name
    # Replace _1776_ with __ to get local naming convention
    basename = basename.replace("_1776_", "__")
    # Always use :latest tag for local images
    if ":" in basename:
        basename = basename.rsplit(":", 1)[0]
    return f"{basename}:latest"


def _remap_sample_images(sample: dict[str, Any]) -> dict[str, Any]:
    """Remap remote image names in tools_kwargs.env.image to local names."""
    extra_info = sample.get("extra_info")
    if not extra_info:
        return sample
    tools_kwargs = extra_info.get("tools_kwargs", {})
    env = tools_kwargs.get("env", {})
    image = env.get("image")
    if not image:
        return sample
    local_image = _remap_image_to_local(image)
    if local_image != image:
        logger.debug("Remapping image: %s -> %s", image, local_image)
        env["image"] = local_image
    return sample


def load_swe_dataset(
    data_path: str | list[str],
    max_samples: int = -1,
) -> list[dict[str, Any]]:
    """Load SWE dataset from parquet file(s).

    Mirrors the white-box flow (``examples/agent_interaction/parallel_infer.py``):
    load parquet → truncate → return raw samples.  No field preprocessing.

    Remote-registry image names (e.g. from vefaas deployment) are automatically
    remapped to local image names so that pre-built sandbox images are used.

    Parameters
    ----------
    data_path:
        Path or list of paths to parquet files.
    max_samples:
        Maximum number of samples to return. ``-1`` means no limit.
    """
    from datasets import load_dataset

    if isinstance(data_path, list):
        paths = [os.path.expanduser(p) for p in data_path]
    else:
        paths = os.path.expanduser(data_path)

    logger.info("Loading dataset from: %s", data_path)
    samples = load_dataset("parquet", data_files=paths, split="train").to_list()

    for i, sample in enumerate(samples):
        samples[i] = _remap_sample_images(sample)

    if max_samples > 0:
        samples = samples[:max_samples]
        logger.info("Using first %d samples (max_samples=%d)", len(samples), max_samples)

    logger.info("Loaded %d samples from %s", len(samples), data_path)
    return samples
