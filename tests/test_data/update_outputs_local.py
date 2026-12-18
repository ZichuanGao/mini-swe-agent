#!/usr/bin/env python3

import json
from pathlib import Path

from minisweagent import Environment
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.test_models import DeterministicModel, make_output
from minisweagent.models.utils.actions_text import parse_regex_actions


def replay_trajectory(path: Path, env: Environment) -> None:
    trajectory = json.loads(path.read_text())
    outputs = []
    for message in trajectory[2:]:
        if message["role"] == "assistant":
            content = message["content"]
            actions = parse_regex_actions(
                content, action_regex=r"```mswea_bash_command\s*\n(.*?)\n```", format_error_template="{{ error }}"
            )
            outputs.append(make_output(content, actions, cost=0))
    agent = DefaultAgent(
        DeterministicModel(outputs=outputs, cost_per_call=0),
        env,
        system_template="{{ prompt }}",
        instance_template="{{ task }}",
    )
    if agent.run(trajectory[1]["content"], prompt=trajectory[0]["content"]).get("exit_status") != "Submitted":
        raise RuntimeError("Trajectory replay did not submit a solution")
    for original, replayed in zip(trajectory, agent.messages, strict=True):
        original["content"] = replayed["content"]
    path.write_text(json.dumps(trajectory, indent=2))


def update_trajectory() -> None:
    replay_trajectory(Path(__file__).with_name("local.traj.json"), LocalEnvironment())


if __name__ == "__main__":
    update_trajectory()
