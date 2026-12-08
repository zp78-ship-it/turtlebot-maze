"""Tests for numerical AR4 inverse kinematics."""

import math
from pathlib import Path

import numpy as np
import pytest

from twin_tools import dh, kdb
from twin_tools.ik import (
    GRIPPER_OFFSET_M,
    grasp_rotation,
    grasp_to_flange,
    solve_pose,
)

FIX = Path(__file__).parent / "fixtures" / "kdb"

ROWS = [
    dh.DH(math.radians(t), math.radians(a), d / 1000, x / 1000)
    for t, a, d, x in [
        (0, -90, 150, 50),
        (90, 0, 0, 280),
        (-90, 90, 0, 0),
        (0, -90, 240, 0),
        (0, 90, 0, 0),
        (0, 0, 35, 0),
    ]
]


@pytest.fixture
def fixture_kdb():
    kdb.use(FIX)
    kdb.clear()
    yield
    kdb.use(None)
    kdb.clear()


def test_grasp_target_accounts_for_tool_offset():
    position = np.array([0.3, 0.0, 0.0125])
    rotation = grasp_rotation(0.0)
    target = grasp_to_flange(position, rotation)

    assert target[:3, 3] == pytest.approx(
        position - rotation @ np.array([0.0, 0.0, GRIPPER_OFFSET_M])
    )
    assert target[:3, 3] == pytest.approx([0.3, 0.0, 0.054575])
    assert target[:3, :3] == pytest.approx(rotation)


def test_grasp_rotation_is_orthonormal():
    rotation = grasp_rotation(2.311)
    assert rotation.T @ rotation == pytest.approx(np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_solver_recovers_a_forward_kinematics_pose():
    known_q = np.deg2rad([10, -10, 15, 20, 25, -15])
    target = dh.frames(ROWS, known_q)[-1]

    lower = np.full(6, -math.pi)
    upper = np.full(6, math.pi)

    result = solve_pose(
        target[:3, 3], target[:3, :3],
        ROWS, lower, upper,
        initial_q=known_q + np.deg2rad([2, -2, 2, -2, 2, -2]),
        restarts=0,
    )

    assert result.success
    assert result.position_error < 0.001
    assert result.orientation_error < 0.02
    assert np.all(result.q >= lower)
    assert np.all(result.q <= upper)


def test_solver_rejects_invalid_joint_limits():
    with pytest.raises(ValueError, match="lower joint limit"):
        solve_pose(
            np.zeros(3), np.eye(3), ROWS,
            np.ones(6), np.zeros(6), restarts=0,
        )
