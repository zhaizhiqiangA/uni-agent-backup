"""Reward evaluation for the blackbox SWE-agent recipe.

The reward_fn retrieves env from session store (set by agent_runner),
runs SWE-bench or R2E-Gym evaluation, closes the env, and returns scores.

Evaluation logic references the white-box SWEBenchRewardSpec and
R2EGymRewardSpec implementations, adapted for the blackbox calling pattern.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any

from uni_agent.blackbox.framework.types import SessionRewardContext
from uni_agent.interaction.env import AgentEnv
from uni_agent.utils import auto_await

from examples.swe_agent_blackbox._helpers import pop_session

logger = logging.getLogger(__name__)


# =====================================================================
# Main reward function (called by the framework)
# =====================================================================


async def reward_fn(ctx: SessionRewardContext) -> list[float]:
    """Score trajectories by evaluating the agent's submission in the sandbox.

    For each trajectory, retrieves the env + submission from session store,
    runs the appropriate evaluation, and closes the env.
    """
    scores: list[float] = []
    for trajectory in ctx.trajectories:
        entry = pop_session(trajectory.session_id)
        if entry is None:
            logger.warning("No session entry for trajectory %s", trajectory.session_id)
            scores.append(0.0)
            continue

        env: AgentEnv = entry["env"]
        submission: str = entry["submission"]
        metadata: dict = entry["metadata"]

        try:
            score = await _compute_swe_score(
                env=env,
                data_source=metadata.get("data_source", "unknown"),
                reward_model=metadata.get("reward_model", {}),
                submission=submission,
            )
            scores.append(score)
        except Exception as e:
            logger.error("Failed to evaluate: %s", e)
            scores.append(0.0)
        finally:
            try:
                await env.close()
            except Exception:
                pass

    return scores


# =====================================================================
# Score dispatch
# =====================================================================


async def _compute_swe_score(
    env: AgentEnv,
    data_source: str,
    reward_model: dict,
    submission: str,
) -> float:
    """Dispatch to the appropriate evaluation function based on data_source."""
    eval_timeout = int(__import__("os").environ.get("SWE_AGENT_EVAL_TIMEOUT", "600"))

    if data_source == "swe_bench":
        result = await _eval_swe_bench(env, reward_model, eval_timeout)
    elif data_source == "r2e_gym":
        result = await _eval_r2e_gym(env, reward_model, eval_timeout)
    else:
        logger.warning("Unknown data_source: %s", data_source)
        return 0.0

    resolved = result.get("resolved", False)
    eval_report = result.get("eval_report", {})
    logger.info(f"Eval report: {eval_report}")
    return 1.0 if resolved else 0.0


# =====================================================================
# SWE-bench evaluation
# References: uni_agent.reward.swe_bench.SWEBenchRewardSpec
# =====================================================================


def _make_eval_script_list(instance, specs, env_name, repo_directory, base_commit, test_patch):
    """Build the bash eval script commands.

    Delegates to the white-box implementation at
    ``uni_agent.reward.swe_bench._make_eval_script_list``.
    """
    from uni_agent.reward.swe_bench import _make_eval_script_list as _whitebox_make_eval_script_list

    return _whitebox_make_eval_script_list(instance, specs, env_name, repo_directory, base_commit, test_patch)


@auto_await
async def _eval_swe_bench(env: AgentEnv, reward_model: dict, eval_timeout: int) -> dict:
    """Run SWE-bench evaluation in the sandbox env.

    Logic references white-box SWEBenchRewardSpec.compute_reward().
    """
    from swebench.harness.constants import (
        END_TEST_OUTPUT,
        FAIL_ONLY_REPOS,
        MAP_REPO_VERSION_TO_SPECS,
        START_TEST_OUTPUT,
        EvalType,
        ResolvedStatus,
    )
    from swebench.harness.grading import get_eval_tests_report, get_resolution_status
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER

    result: dict[str, Any] = {
        "eval_completed": False,
        "eval_execution_time": None,
        "eval_report": None,
        "resolved": False,
    }

    metadata = reward_model.get("ground_truth", reward_model)
    instance = metadata

    try:
        repo = instance["repo"]
        version = instance.get("version")
        specs = MAP_REPO_VERSION_TO_SPECS[repo][version]
        env_name = "testbed"
        repo_directory = f"/{env_name}"
        base_commit = instance["base_commit"]
        test_patch = instance["test_patch"]

        eval_script_list = _make_eval_script_list(
            instance=instance,
            specs=specs,
            env_name=env_name,
            repo_directory=repo_directory,
            base_commit=base_commit,
            test_patch=test_patch,
        )
        eval_script = "\n".join(["#!/bin/bash", "set -uxo pipefail"] + eval_script_list) + "\n"

        eval_script_container = Path(f"/tmp/eval_script_{uuid.uuid4()}.sh")
        await env.write_file(eval_script_container, eval_script)

        execution_t0 = time.perf_counter()
        output = await env.communicate(f"bash {eval_script_container}", timeout=eval_timeout, check="ignore")
        execution_time = time.perf_counter() - execution_t0

        result["eval_completed"] = True
        result["eval_execution_time"] = execution_time

        output = re.sub(r"\x1b\[[0-9;]*m|\r", "", output)

        # Parse evaluation results
        eval_report = _get_swe_bench_eval_report(output, instance)
        result["eval_report"] = eval_report
        result["resolved"] = eval_report["resolved"]

    except Exception as e:
        logger.error("Failed to evaluate: %s", e)

    return result


def _get_swe_bench_eval_report(eval_output: str, instance: dict) -> dict:
    """Parse SWE-bench eval output.

    References: ``uni_agent.reward.swe_bench.SWEBenchRewardSpec._get_eval_report``.
    Cannot directly call: white-box uses instance methods (self._get_logs_eval, self.metadata).
    """
    from swebench.harness.constants import (
        END_TEST_OUTPUT,
        FAIL_ONLY_REPOS,
        START_TEST_OUTPUT,
        EvalType,
        ResolvedStatus,
    )
    from swebench.harness.grading import get_eval_tests_report, get_resolution_status
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER

    eval_report: dict[str, Any] = {
        "resolved": False,
        "found_eval_status": False,
        "test_status": None,
    }

    repo = instance["repo"]
    log_parser = MAP_REPO_TO_PARSER[repo]

    if START_TEST_OUTPUT in eval_output and END_TEST_OUTPUT in eval_output:
        test_content = eval_output.split(START_TEST_OUTPUT)[1].split(END_TEST_OUTPUT)[0]
        status_map = log_parser(test_content, None)
        eval_report["found_eval_status"] = True

        eval_ref = {
            "instance_id": instance["instance_id"],
            "FAIL_TO_PASS": json.loads(instance.get("FAIL_TO_PASS", "[]")),
            "PASS_TO_PASS": json.loads(instance.get("PASS_TO_PASS", "[]")),
        }
        eval_type = EvalType.FAIL_ONLY if repo in FAIL_ONLY_REPOS else EvalType.PASS_AND_FAIL
        report = get_eval_tests_report(status_map, eval_ref, eval_type=eval_type)
        eval_report["test_status"] = report
        if get_resolution_status(report) == ResolvedStatus.FULL.value:
            eval_report["resolved"] = True

    return eval_report


# =====================================================================
# R2E-Gym evaluation
# References: uni_agent.reward.r2e_gym.R2EGymRewardSpec
#   - compute_reward() -> _eval_r2e_gym()
#   - _get_eval_report() -> _get_r2e_gym_eval_report()
# Cannot directly call: white-box uses instance methods (self.metadata, self.env).
# =====================================================================


@auto_await
async def _eval_r2e_gym(env: AgentEnv, reward_model: dict, eval_timeout: int) -> dict:
    """Run R2E-Gym evaluation in the sandbox env.

    Logic references white-box R2EGymRewardSpec.compute_reward().
    """
    from r2egym.repo_analysis.execution_log_parser import decolor_dict_keys, parse_log_fn

    result: dict[str, Any] = {
        "eval_completed": False,
        "eval_execution_time": None,
        "eval_report": None,
        "resolved": False,
    }

    metadata = reward_model.get("ground_truth", reward_model)

    try:
        eval_script_container = "/root/run_tests.sh"
        execution_t0 = time.perf_counter()
        output = await env.communicate(f"bash {eval_script_container}", timeout=eval_timeout, check="ignore")
        execution_time = time.perf_counter() - execution_t0

        result["eval_completed"] = True
        result["eval_execution_time"] = execution_time

        output = re.sub(r"\x1b\[[0-9;]*m|\r", "", output)

        # Parse evaluation results
        eval_report = _get_r2e_gym_eval_report(output, metadata)
        result["eval_report"] = eval_report
        result["resolved"] = eval_report["resolved"]

    except Exception as e:
        logger.error("Failed to evaluate: %s", e)

    return result


def _get_r2e_gym_eval_report(eval_output: str, metadata: dict) -> dict:
    """Parse R2E-Gym eval output.

    References: ``uni_agent.reward.r2e_gym.R2EGymRewardSpec._get_eval_report``.
    Cannot directly call: white-box uses instance methods (self._get_logs_eval, self.metadata).
    """
    from r2egym.repo_analysis.execution_log_parser import decolor_dict_keys, parse_log_fn

    eval_report: dict[str, Any] = {
        "resolved": False,
        "found_eval_status": False,
        "test_status": None,
    }

    repo = metadata["repo"]
    parsed_status = parse_log_fn(repo)(eval_output)
    parsed_status = decolor_dict_keys(parsed_status)

    if parsed_status:
        eval_report["found_eval_status"] = True

    expected_json = metadata["expected_output_json"]
    expected_status = json.loads(expected_json)
    expected_status = decolor_dict_keys(expected_status)

    parsed_status = {k.split(" - ")[0]: parsed_status[k] for k in sorted(parsed_status.keys())}
    expected_status = {k.split(" - ")[0]: expected_status[k] for k in sorted(expected_status.keys())}
    eval_report["test_status"] = {
        "parsed_status": parsed_status,
        "expected_status": expected_status,
    }

    if len(parsed_status) != len(expected_status):
        eval_report["resolved"] = False
    else:
        match = True
        for k in parsed_status.keys():
            if not k:
                continue
            if k not in expected_status:
                match = False
                break
            if parsed_status[k] != expected_status[k]:
                match = False
                break
        eval_report["resolved"] = match

    return eval_report
