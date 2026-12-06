import numpy as np
import pytest

from dataset_automation.mapping.seafloor import fit_seafloor


def tilted_floor(count: int = 400) -> np.ndarray:
    """Points on the plane z = 0.1 x, with a few far ones that must not tilt the fit."""
    random = np.random.default_rng(0)
    xy = random.uniform(-5, 5, size=(count, 2))
    points = np.column_stack([xy, 0.1 * xy[:, 0]])
    points[:10, 2] += 3.0
    return points


def cameras_along_x(height: float = 2.0) -> np.ndarray:
    x = np.linspace(-4, 4, 20)
    return np.column_stack([x, np.zeros_like(x), 0.1 * x + height])


def test_normal_is_the_plane_s_and_points_to_the_cameras() -> None:
    seafloor = fit_seafloor(tilted_floor(), cameras_along_x())

    expected = np.array([-0.1, 0.0, 1.0]) / np.linalg.norm([-0.1, 0.0, 1.0])
    np.testing.assert_allclose(seafloor.normal, expected, atol=1e-3)


def test_cameras_below_the_points_flip_the_normal() -> None:
    seafloor = fit_seafloor(tilted_floor(), cameras_along_x(height=-2.0))

    assert seafloor.normal[2] < 0


def test_map_runs_along_the_trajectory() -> None:
    seafloor = fit_seafloor(tilted_floor(), cameras_along_x())

    on_map = seafloor.on_map(cameras_along_x())

    assert abs(seafloor.across[0]) == pytest.approx(1 / np.sqrt(1.01), abs=1e-3)
    assert np.ptp(on_map[:, 1]) < 1e-6
    assert seafloor.height(cameras_along_x()) == pytest.approx(
        np.full(20, 2.0 / np.sqrt(1.01)), abs=1e-3
    )


def test_a_point_of_the_map_lies_on_the_plane() -> None:
    seafloor = fit_seafloor(tilted_floor(), cameras_along_x())

    point = seafloor.point(np.array([1.5]), np.array([-2.0]))

    assert seafloor.height(point) == pytest.approx([0.0], abs=1e-9)
    np.testing.assert_allclose(seafloor.on_map(point), [[1.5, -2.0]], atol=1e-9)


def test_too_few_points_are_refused() -> None:
    with pytest.raises(ValueError):
        fit_seafloor(np.zeros((2, 3)), cameras_along_x())
