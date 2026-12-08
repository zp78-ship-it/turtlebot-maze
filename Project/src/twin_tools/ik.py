"""Numerical inverse kinematics for the AR4, using kDB DH data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dh
from .kdb import si

GRIPPER_OFFSET_M = 0.042075


@dataclass
class IKResult:
    q: np.ndarray
    position_error: float
    orientation_error: float
    success: bool
    iterations: int


def rotation_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """World-frame axis-angle error taking current orientation toward target."""
    R = target @ current.T
    cosine = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)
    v = np.array([R[2, 1] - R[1, 2],
                  R[0, 2] - R[2, 0],
                  R[1, 0] - R[0, 1]])

    if angle < 1e-8:
        return 0.5 * v
    if np.pi - angle < 1e-5:
        values, vectors = np.linalg.eigh((R + np.eye(3)) / 2.0)
        axis = vectors[:, np.argmax(values)]
        return angle * axis
    return angle * v / (2.0 * np.sin(angle))


def grasp_rotation(yaw: float) -> np.ndarray:
    """Top-down grasp orientation; local Z points downward."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [c, s, 0.0],
        [s, -c, 0.0],
        [0.0, 0.0, -1.0],
    ])


def grasp_to_flange(position: np.ndarray, rotation: np.ndarray,
                    offset: float = GRIPPER_OFFSET_M) -> np.ndarray:
    """Convert a desired grasp-frame pose to the frame-6 flange pose."""
    target = np.eye(4)
    target[:3, :3] = rotation
    target[:3, 3] = np.asarray(position, dtype=float) - (
        rotation @ np.array([0.0, 0.0, offset])
    )
    return target


def solve_pose(
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    rows: list[dh.DH],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    initial_q: np.ndarray | None = None,
    restarts: int = 64,
    seed: int = 42,
    position_tolerance: float = 0.001,
    orientation_tolerance: float = 0.02,
    max_iterations: int = 350,
) -> IKResult:
    """Solve a frame-6 target pose with bounded damped least squares."""
    target_position = np.asarray(target_position, dtype=float)
    target_rotation = np.asarray(target_rotation, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if len(rows) != 6 or lower.shape != (6,) or upper.shape != (6,):
        raise ValueError("AR4 IK requires six DH rows and six joint limits")
    if np.any(lower >= upper):
        raise ValueError("Each lower joint limit must be below its upper limit")
    if target_position.shape != (3,) or target_rotation.shape != (3, 3):
        raise ValueError("Target must contain a 3D position and 3x3 rotation")
    if not np.all(np.isfinite(target_position)) or not np.all(np.isfinite(target_rotation)):
        raise ValueError("Target pose must contain finite values")
    if not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-5):
        raise ValueError("Target rotation must be orthonormal")
    if not np.isclose(np.linalg.det(target_rotation), 1.0, atol=1e-5):
        raise ValueError("Target rotation must have determinant +1")

    rng = np.random.default_rng(seed)
    starts = []
    if initial_q is not None:
        initial_q = np.asarray(initial_q, dtype=float)
        if initial_q.shape != (6,):
            raise ValueError("initial_q must contain six joint angles")
        starts.append(np.clip(initial_q, lower, upper))
    starts.append((lower + upper) / 2.0)
    starts.extend(rng.uniform(lower, upper) for _ in range(restarts))

    best_score = float("inf")
    best = None
    total_iterations = 0

    for start in starts:
        q = start.copy()
        damping = 0.03

        for iteration in range(max_iterations):
            total_iterations += 1
            frames = dh.frames(rows, q)
            current = frames[-1]
            ep = target_position - current[:3, 3]
            er = rotation_error(target_rotation, current[:3, :3])
            pos_error = float(np.linalg.norm(ep))
            rot_error = float(np.linalg.norm(er))
            score = float(np.hypot(pos_error / 0.15, rot_error))

            if score < best_score:
                best_score = score
                best = IKResult(q.copy(), pos_error, rot_error, False,
                                total_iterations)

            if pos_error <= position_tolerance and rot_error <= orientation_tolerance:
                return IKResult(q.copy(), pos_error, rot_error, True,
                                total_iterations)

            J = np.zeros((6, 6))
            for j, (origin, axis) in enumerate(dh.axes(frames)):
                J[:3, j] = np.cross(axis, current[:3, 3] - origin)
                J[3:, j] = axis

            # Scale translation and rotation to comparable numerical magnitudes.
            weighted_J = J.copy()
            weighted_error = np.concatenate((ep / 0.15, er))
            weighted_J[:3] /= 0.15

            lhs = weighted_J.T @ weighted_J + damping**2 * np.eye(6)
            delta = np.linalg.solve(lhs, weighted_J.T @ weighted_error)

            norm = np.linalg.norm(delta)
            if norm > 0.15:
                delta *= 0.15 / norm

            accepted = False
            for scale in (1.0, 0.5, 0.25, 0.1):
                candidate = np.clip(q + scale * delta, lower, upper)
                candidate_T = dh.frames(rows, candidate)[-1]
                candidate_ep = target_position - candidate_T[:3, 3]
                candidate_er = rotation_error(
                    target_rotation, candidate_T[:3, :3]
                )
                candidate_score = float(np.hypot(
                    np.linalg.norm(candidate_ep) / 0.15,
                    np.linalg.norm(candidate_er),
                ))

                if candidate_score < score:
                    q = candidate
                    damping = max(0.003, damping * 0.8)
                    accepted = True
                    break

            if not accepted:
                damping = min(1.0, damping * 2.0)

    assert best is not None
    best.iterations = total_iterations
    return best


def solve_grasp(
    position: np.ndarray,
    yaw: float,
    *,
    initial_q: np.ndarray | None = None,
    restarts: int = 64,
    seed: int = 42,
) -> IKResult:
    """Solve a top-down cube grasp using the project's six kDB joint pages."""
    pages = [f"joints/j{i}.md" for i in range(1, 7)]
    rows = [dh.row(page) for page in pages]
    lower = np.array([si(page, "lower_limit") for page in pages])
    upper = np.array([si(page, "upper_limit") for page in pages])

    rotation = grasp_rotation(yaw)
    target = grasp_to_flange(position, rotation)

    return solve_pose(
        target[:3, 3], target[:3, :3], rows, lower, upper,
        initial_q=initial_q, restarts=restarts, seed=seed,
    )
