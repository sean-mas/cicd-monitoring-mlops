"""CLAUDE.md stays true: it must name every CLI command and every published port."""

import re

from taxi_mlops import cli, config

CLAUDE_MD = (config.PROJECT_ROOT / "CLAUDE.md").read_text()
COMPOSE = (config.PROJECT_ROOT / "docker-compose.yaml").read_text()


def test_every_cli_command_is_documented():
    missing = [n for n in cli.cli.commands if f"taxi-mlops {n}" not in CLAUDE_MD]
    assert not missing, f"Add these commands to CLAUDE.md: {missing}"


def test_every_published_port_is_documented():
    ports = re.findall(r'"127\.0\.0\.1:(?:\$\{\w+:-)?(\d+)\}?:\d+"', COMPOSE)
    assert len(ports) == 5
    missing = [p for p in ports if p not in CLAUDE_MD]
    assert not missing, f"Add these ports to CLAUDE.md: {missing}"
