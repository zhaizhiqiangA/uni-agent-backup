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


def load_swe_dataset(
    data_path: str | list[str],
    max_samples: int = -1,
) -> list[dict[str, Any]]:
    """Load SWE dataset from parquet file(s).

    Mirrors the white-box flow (``examples/agent_interaction/parallel_infer.py``):
    load parquet → truncate → return raw samples.  No field preprocessing.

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

    if max_samples > 0:
        samples = samples[:max_samples]
        logger.info("Using first %d samples (max_samples=%d)", len(samples), max_samples)

    logger.info("Loaded %d samples from %s", len(samples), data_path)
    return samples
