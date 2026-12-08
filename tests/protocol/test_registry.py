"""Experiment declarations are discovered, validated and ordered by priority."""

from pathlib import Path

import pytest

from src.protocol import load_experiments


def declare(directory: Path, name: str, priority: int, declared_name: str | None = None) -> None:
    (directory / f"{name}.py").write_text(
        "from src.protocol import Condition, Experiment\n"
        f"EXPERIMENT = Experiment({declared_name or name!r}, 'question', ('E1',), {priority},\n"
        "                        (Condition('inaturalist'),), {0.0: 2, 1.0: 2})\n")


def test_experiments_are_found_and_ordered_by_priority(tmp_path: Path) -> None:
    declare(tmp_path, "second", 2)
    declare(tmp_path, "first_b", 1)
    declare(tmp_path, "first_a", 1)
    (tmp_path / "_helpers.py").write_text("raise RuntimeError('never imported')\n")
    names = [experiment.name for experiment in load_experiments(tmp_path)]
    assert names == ["first_a", "first_b", "second"]


def test_every_problem_is_reported_together(tmp_path: Path) -> None:
    declare(tmp_path, "renamed", 1, declared_name="other")
    (tmp_path / "empty.py").write_text("VALUE = 1\n")
    (tmp_path / "broken.py").write_text("from src.protocol import Experiment\nEXPERIMENT = Experiment('broken', 'q', ('Z1',), 1, (), {})\n")
    with pytest.raises(ValueError) as error:
        load_experiments(tmp_path)
    message = str(error.value)
    assert "renamed.py" in message and "empty.py" in message and "broken.py" in message
