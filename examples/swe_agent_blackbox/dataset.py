"""Dataset utilities for the blackbox SWE-agent recipe.

Provides lightweight helpers for loading and preprocessing SWE data.
Does not inherit from any base class — only field mapping and normalization.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def preprocess_swe_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Normalize a single SWE dataset sample for the blackbox flow.

    - Builds ``raw_prompt`` from ``prompt`` if not already present.
    - Hoists ``tools_kwargs`` from ``extra_info`` to top level.
    - Merges ``data_source`` and ``reward_model`` into ``tools_kwargs``
      so they are forwarded to ``agent_runner`` via the framework.
    """
    # Build raw_prompt
    if "raw_prompt" not in sample:
        prompt = sample.get("prompt")
        if isinstance(prompt, list):
            sample["raw_prompt"] = prompt
        elif isinstance(prompt, str):
            sample["raw_prompt"] = [{"role": "user", "content": prompt}]
        else:
            sample["raw_prompt"] = [{"role": "user", "content": str(prompt)}]

    # Hoist tools_kwargs from extra_info
    extra_info = sample.get("extra_info") or {}
    tools_kwargs = extra_info.get("tools_kwargs", {})

    # Merge data_source and reward_model into tools_kwargs
    data_source = sample.get("data_source", "unknown")
    reward_model = sample.get("reward_model", {})
    if isinstance(tools_kwargs, dict):
        tools_kwargs.setdefault("data_source", data_source)
        tools_kwargs.setdefault("reward_model", reward_model)
    else:
        tools_kwargs = {
            "data_source": data_source,
            "reward_model": reward_model,
        }

    sample["tools_kwargs"] = tools_kwargs
    sample["agent_name"] = "tool_agent"

    return sample


def load_swe_dataset(
    data_path: str | list[str],
    max_samples: int = -1,
) -> list[dict[str, Any]]:
    """Load and preprocess SWE dataset from parquet file(s).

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

    ds = load_dataset("parquet", data_files=paths, split="train")
    samples = ds.to_list()
    samples = [preprocess_swe_sample(s) for s in samples]

    if max_samples > 0:
        samples = samples[:max_samples]

    logger.info("Loaded %d samples from %s", len(samples), data_path)
    return samples
