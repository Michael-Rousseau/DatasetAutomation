import logging

import pytest

from dataset_automation.cli.colmap_command import StepTimes


def test_a_step_is_logged_when_it_starts_and_when_it_ends(
    caplog: pytest.LogCaptureFixture,
) -> None:
    times = StepTimes()

    with caplog.at_level(logging.INFO), times.step("matching neighbours"):
        logging.getLogger("elsewhere").info("working")

    messages = [record.getMessage() for record in caplog.records]
    assert messages[0] == "matching neighbours…"
    assert messages[1] == "working"
    assert messages[2].startswith("matching neighbours: ")


def test_a_step_run_twice_adds_up_under_one_name() -> None:
    times = StepTimes({"feature extraction": 10.0})

    with times.step("exports"):
        pass
    with times.step("exports"):
        pass

    assert list(times.seconds) == ["feature extraction", "exports"]
    assert times.seconds["feature extraction"] == 10.0


def test_a_failed_step_is_not_counted() -> None:
    times = StepTimes()

    with pytest.raises(RuntimeError), times.step("placing the removed images"):
        raise RuntimeError("COLMAP failed")

    assert times.seconds == {}
