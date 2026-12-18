#!/usr/bin/env python3

from pathlib import Path
from typing import TYPE_CHECKING

from minisweagent.config import get_config_from_spec
from minisweagent.run.benchmarks.swebench import get_sb_environment

if TYPE_CHECKING or __package__:
    from .update_outputs_local import replay_trajectory
else:
    from update_outputs_local import replay_trajectory


def update_trajectory() -> None:
    env = get_sb_environment(
        get_config_from_spec("benchmarks/swebench.yaml"), {"instance_id": "swe-agent__test-repo-1"}
    )
    replay_trajectory(Path(__file__).with_name("github_issue.traj.json"), env)


if __name__ == "__main__":
    update_trajectory()
