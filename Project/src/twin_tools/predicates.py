"""Shared geometric predicates for the AR4 pick-and-place task.

Pose format: [x, y, z, qx, qy, qz, qw].
Velocity format: [vx, vy, vz, wx, wy, wz].
Lengths are metres. Quaternions use Warp/Newton xyzw ordering.
"""

import numpy as np

from .task import (
    CUBE_EDGE,
    TABLE_Z,
    BOX_INNER,
    BOX_WALL_HEIGHT,
)

CUBE_HALF = CUBE_EDGE / 2.0
JAW_HALF = np.array([0.0154305, 0.01715, 0.015675])
CONTACT_TOL = 0.002
TABLE_TOL = 0.003
WALL_TOL = 0.001
REST_SPEED = 0.05


def _pose(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must be a finite 7-element [xyz, xyzw] array")

    q = pose[3:]
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("pose quaternion must be nonzero")

    return pose[:3], q / norm


def _rotation(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _corners(center, rotation, half):
    signs = np.array([
        [-1, -1, -1], [-1, -1, 1],
        [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1],
        [1, 1, -1], [1, 1, 1],
    ])
    return center + (signs * half) @ rotation.T


def _cube_corners(cube_pose):
    center, q = _pose(cube_pose)
    return _corners(center, _rotation(q), np.full(3, CUBE_HALF))


def _speed_is_low(velocity):
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (6,) or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity must be a finite 6-element array")
    return np.linalg.norm(velocity[:3]) < REST_SPEED


def on(cube_pose, cube_velocity, table_z=TABLE_Z):
    """Cube rests on the table: bottom within 3 mm and linear speed < 0.05 m/s."""
    bottom = _cube_corners(cube_pose)[:, 2].min()
    return abs(bottom - table_z) <= TABLE_TOL and _speed_is_low(cube_velocity)


def _jaw_frame(jaw_pose, jaw_number):
    """Orient local X toward the closing direction; inner face is at +X."""
    center, q = _pose(jaw_pose)
    rotation = _rotation(q)

    if jaw_number == 1:
        # JAW1 closes toward -body-local-X.
        rotation = rotation @ np.diag([-1.0, -1.0, 1.0])
    elif jaw_number != 2:
        raise ValueError("jaw_number must be 1 or 2")

    return center, rotation


def _cube_in_frame(corners, center, rotation):
    return (corners - center) @ rotation


def holding(
    cube_pose,
    jaw1_pose,
    jaw2_pose,
    table_z=TABLE_Z,
):
    """Both jaw inner faces touch the cube within 2 mm; cube is lifted."""
    corners = _cube_corners(cube_pose)
    cube_center, _ = _pose(cube_pose)

    if corners[:, 2].min() < table_z + 0.01:
        return False

    for number, jaw_pose in ((1, jaw1_pose), (2, jaw2_pose)):
        center, rotation = _jaw_frame(jaw_pose, number)
        local = _cube_in_frame(corners, center, rotation)

        # Cube must be within 2 mm of the jaw's inner X face.
        gap = local[:, 0].min() - JAW_HALF[0]
        if gap < -CONTACT_TOL or gap > CONTACT_TOL:
            return False

        # Cube centre must lie over the jaw's inner face in Y and Z.
        center_local = (cube_center - center) @ rotation
        if abs(center_local[1]) > JAW_HALF[1]:
            return False
        if abs(center_local[2]) > JAW_HALF[2]:
            return False

    return True


def inside(
    cube_pose,
    cube_velocity,
    box_pose,
):
    """Cube footprint fits inside the box; bottom below rim and at rest."""
    corners = _cube_corners(cube_pose)
    box_center, box_q = _pose(box_pose)
    box_rotation = _rotation(box_q)

    local = (corners - box_center) @ box_rotation

    inner_half = BOX_INNER / 2.0
    if np.any(np.abs(local[:, 0]) > inner_half + WALL_TOL):
        return False
    if np.any(np.abs(local[:, 1]) > inner_half + WALL_TOL):
        return False

    if local[:, 2].min() >= BOX_WALL_HEIGHT:
        return False

    return _speed_is_low(cube_velocity)


def gripper_empty(cube_pose, jaw1_pose, jaw2_pose):
    """True when each jaw is separated from the cube by >2 mm on a jaw axis."""
    corners = _cube_corners(cube_pose)

    for number, jaw_pose in ((1, jaw1_pose), (2, jaw2_pose)):
        center, rotation = _jaw_frame(jaw_pose, number)
        local = _cube_in_frame(corners, center, rotation)

        separated = False
        for axis in range(3):
            gap_positive = local[:, axis].min() - JAW_HALF[axis]
            gap_negative = -JAW_HALF[axis] - local[:, axis].max()

            if gap_positive > CONTACT_TOL or gap_negative > CONTACT_TOL:
                separated = True
                break

        if not separated:
            return False

    return True
