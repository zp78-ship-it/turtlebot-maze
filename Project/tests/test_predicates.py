import numpy as np
import pytest

from twin_tools.predicates import on, inside, holding, gripper_empty

IDENTITY = np.array([0., 0., 0., 0., 0., 0., 1.])
REST = np.zeros(6)


def pose(x, y, z):
    return np.array([x, y, z, 0., 0., 0., 1.])


def test_cube_on_table_at_rest():
    assert on(pose(0.3, 0.0, 0.0125), REST)


def test_cube_not_on_table_when_moving():
    velocity = np.array([0.1, 0., 0., 0., 0., 0.])
    assert not on(pose(0.3, 0.0, 0.0125), velocity)


def test_cube_not_on_table_when_lifted():
    assert not on(pose(0.3, 0.0, 0.1), REST)


def test_inside_box_at_rest():
    assert inside(
        pose(0.3, 0.2, 0.0165),
        REST,
        pose(0.3, 0.2, 0.0),
    )


def test_cube_outside_box():
    assert not inside(
        pose(0.36, 0.2, 0.0165),
        REST,
        pose(0.3, 0.2, 0.0),
    )


def test_cube_above_box_rim():
    assert not inside(
        pose(0.3, 0.2, 0.10),
        REST,
        pose(0.3, 0.2, 0.0),
    )


def test_inside_requires_cube_at_rest():
    moving = np.array([0.1, 0., 0., 0., 0., 0.])
    assert not inside(
        pose(0.3, 0.2, 0.0165),
        moving,
        pose(0.3, 0.2, 0.0),
    )


def test_invalid_quaternion_is_rejected():
    with pytest.raises(ValueError):
        on(np.array([0., 0., 0., 0., 0., 0., 0.]), REST)


def test_invalid_velocity_is_rejected():
    with pytest.raises(ValueError):
        on(pose(0.3, 0., 0.0125), np.zeros(3))


def test_holding_when_both_jaws_contact_lifted_cube():
    cube = pose(0.0, 0.0, 0.10)
    jaw1 = pose(0.0279305, 0.0, 0.10)
    jaw2 = pose(-0.0279305, 0.0, 0.10)

    assert holding(cube, jaw1, jaw2)


def test_not_holding_when_jaws_are_too_far_apart():
    cube = pose(0.0, 0.0, 0.10)
    jaw1 = pose(0.04, 0.0, 0.10)
    jaw2 = pose(-0.04, 0.0, 0.10)

    assert not holding(cube, jaw1, jaw2)


def test_gripper_empty_when_both_jaws_are_clear():
    cube = pose(0.0, 0.0, 0.10)
    jaw1 = pose(0.06, 0.0, 0.10)
    jaw2 = pose(-0.06, 0.0, 0.10)

    assert gripper_empty(cube, jaw1, jaw2)


def test_gripper_not_empty_when_jaws_contact_cube():
    cube = pose(0.0, 0.0, 0.10)
    jaw1 = pose(0.0279305, 0.0, 0.10)
    jaw2 = pose(-0.0279305, 0.0, 0.10)

    assert not gripper_empty(cube, jaw1, jaw2)


def test_newton_gripper_orientation_recognizes_aligned_grasp():
    """Newton's initial jaw quaternion must map the closing axis onto world Z."""
    q = np.array([0., -0.707107, 0., -0.707107])
    cube = np.array([0.3, 0.0, 0.20, 0., 0., 0., 1.])
    offset = 0.0125 + 0.0154305

    jaw1 = np.array([0.3, 0.0, 0.20 - offset, *q])
    jaw2 = np.array([0.3, 0.0, 0.20 + offset, *q])

    assert holding(cube, jaw1, jaw2)
    assert not gripper_empty(cube, jaw1, jaw2)


def test_newton_gripper_orientation_recognizes_separated_jaws():
    q = np.array([0., -0.707107, 0., -0.707107])
    cube = np.array([0.3, 0.0, 0.20, 0., 0., 0., 1.])
    offset = 0.0125 + 0.0154305

    jaw1 = np.array([0.3, 0.0, 0.20 - offset - 0.02, *q])
    jaw2 = np.array([0.3, 0.0, 0.20 + offset + 0.02, *q])

    assert not holding(cube, jaw1, jaw2)
    assert gripper_empty(cube, jaw1, jaw2)
