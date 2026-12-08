"""Batched Newton environment for the AR4 pick task."""

import math

import newton
import numpy as np
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv

from twin.build import build
from twin.scene import add_scene
from twin_tools import predicates
from twin_tools.task import (
    ACTION_TIMEOUT_S,
    CUBE_EDGE,
    HOLD_S,
    sample_placements,
)


OBS_DIM = 37
ACT_DIM = 7
CONTROL_HZ = 50
PHYSICS_DT = 0.001
PHYSICS_STEPS = 20
JAW_RAMP_STEPS = 100
JAW_STROKE = 0.012
GRIPPER_OFFSET_M = 0.042075
HOLD_STEPS = round(HOLD_S * CONTROL_HZ)
MAX_EPISODE_STEPS = round(ACTION_TIMEOUT_S * CONTROL_HZ)

HOME_Q = np.array(
    [0.0, 0.3271, 0.5784, 0.0, -0.9055, 0.0],
    dtype=np.float32,
)
JOINT_LOWER = np.deg2rad(
    [-170.0, -42.0, -89.0, -165.0, -105.0, -155.0]
).astype(np.float32)
JOINT_UPPER = np.deg2rad(
    [170.0, 90.0, 52.0, 165.0, 105.0, 155.0]
).astype(np.float32)


def _assign(array, values):
    if hasattr(array, "assign"):
        array.assign(values)
    else:
        array[...] = values


def _rotate_vector(quat, vector):
    """Rotate vector using quaternion [x, y, z, w]."""
    q = np.asarray(quat, dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64)
    t = 2.0 * np.cross(q[:3], v)
    return v + q[3] * t + np.cross(q[:3], t)


class PickEnv(VecEnv):
    """Vectorized AR4 pick environment using Newton's CPU solver."""

    def __init__(self, num_envs=2, seed=123, device="cpu"):
        self.num_envs = int(num_envs)
        self.num_actions = ACT_DIM
        self.max_episode_length = MAX_EPISODE_STEPS
        self.cfg = {
            "name": "AR4 pick environment",
            "physics": "Newton SolverMuJoCo CPU",
            "physics_dt": PHYSICS_DT,
            "control_hz": CONTROL_HZ,
            "observation_dim": OBS_DIM,
            "action_dim": ACT_DIM,
            "num_envs": self.num_envs,
        }
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        source = newton.ModelBuilder()
        build(source)
        self.scene = add_scene(source)

        batch = newton.ModelBuilder()
        batch.replicate(source, self.num_envs)
        self.model = batch.finalize(device=str(self.device))

        self.body_indices = {}
        self.joint_indices = {}
        self.q_starts = {}
        self.qd_starts = {}

        body_world = np.asarray(self.model.body_world)
        joint_world = np.asarray(self.model.joint_world)
        q_starts = np.asarray(self.model.joint_q_start)
        qd_starts = np.asarray(self.model.joint_qd_start)

        for world in range(self.num_envs):
            self.body_indices[world] = {
                label: i
                for i, (label, w) in enumerate(
                    zip(self.model.body_label, body_world)
                )
                if int(w) == world
            }
            self.joint_indices[world] = {
                label: i
                for i, (label, w) in enumerate(
                    zip(self.model.joint_label, joint_world)
                )
                if int(w) == world
            }
            self.q_starts[world] = {}
            self.qd_starts[world] = {}
            for label, i in self.joint_indices[world].items():
                self.q_starts[world][label] = int(q_starts[i])
                self.qd_starts[world][label] = int(qd_starts[i])

        self._configure_gains()

        self.states = [self.model.state(), self.model.state()]
        self.state_index = 0
        self.control = self.model.control()
        self.collision = newton.CollisionPipeline(self.model)
        self.contacts = self.collision.contacts()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            separate_worlds=True,
            use_mujoco_cpu=True,
            cone="elliptic",
            impratio=10,
            nconmax=128,
            njmax=256,
        )

        self.velocity_limits = np.asarray(
            self.model.joint_velocity_limit
        ).copy()

        self.target_q = np.zeros(22 * self.num_envs, dtype=np.float32)
        self.last_action = np.zeros(
            (self.num_envs, ACT_DIM), dtype=np.float32
        )
        self.hold_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._jaw_targets = np.zeros(
            (self.num_envs, 2), dtype=np.float32
        )
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        self.reset()

    @property
    def state(self):
        return self.states[self.state_index]

    def _configure_gains(self):
        ke = np.asarray(self.model.joint_target_ke).copy()
        kd = np.asarray(self.model.joint_target_kd).copy()
        modes = np.asarray(self.model.joint_target_mode).copy()

        arm_ke = np.array(
            [100, 500, 200, 80, 8.8, 170], dtype=np.float32
        )
        arm_kd = np.array(
            [5, 31.25, 10, 2.6666667, 0.44, 4.25],
            dtype=np.float32,
        )

        for world in range(self.num_envs):
            for j, label in enumerate(
                ("J1", "J2", "J3", "J4", "J5", "J6")
            ):
                qd = self.qd_starts[world][label]
                ke[qd] = arm_ke[j]
                kd[qd] = arm_kd[j]
                modes[qd] = int(newton.JointTargetMode.POSITION)

            for label in ("JAW1", "JAW2"):
                qd = self.qd_starts[world][label]
                ke[qd] = 20000.0
                kd[qd] = 400.0
                modes[qd] = int(newton.JointTargetMode.POSITION)

        _assign(self.model.joint_target_ke, ke)
        _assign(self.model.joint_target_kd, kd)
        _assign(self.model.joint_target_mode, modes)

    def _write_state(self, state, q, qd):
        _assign(state.joint_q, q)
        _assign(state.joint_qd, qd)
        newton.eval_fk(
            self.model, state.joint_q, state.joint_qd, state
        )

    def _reset_worlds(self, worlds):
        worlds = [int(w) for w in worlds]
        if not worlds:
            return

        # Start from the latest complete state so other worlds are preserved.
        q = self.state.joint_q.numpy().copy()
        qd = self.state.joint_qd.numpy().copy()

        cube_placements, box_placements = sample_placements(
            self.rng, len(worlds)
        )

        for sample_index, world in enumerate(worlds):
            js = self.q_starts[world]
            vs = self.qd_starts[world]

            arm_q = HOME_Q + self.rng.uniform(
                -0.1, 0.1, size=6
            ).astype(np.float32)
            arm_q = np.clip(arm_q, JOINT_LOWER, JOINT_UPPER)

            for j, label in enumerate(
                ("J1", "J2", "J3", "J4", "J5", "J6")
            ):
                q[js[label]] = arm_q[j]
                qd[vs[label]] = 0.0
                self.target_q[js[label]] = arm_q[j]

            for label in ("JAW1", "JAW2"):
                q[js[label]] = JAW_STROKE
                qd[vs[label]] = 0.0
                self.target_q[js[label]] = JAW_STROKE

            cx, cy, yaw = cube_placements[sample_index]
            bx, by = box_placements[sample_index]

            cube_q = np.array(
                [
                    cx, cy, CUBE_EDGE / 2.0,
                    0.0, 0.0,
                    math.sin(yaw / 2.0), math.cos(yaw / 2.0),
                ],
                dtype=np.float32,
            )
            box_q = np.array(
                [bx, by, 0.0, 0.0, 0.0, 0.0, 1.0],
                dtype=np.float32,
            )

            cube_start = js["cube_free_joint"]
            box_start = js["box_free_joint"]
            q[cube_start:cube_start + 7] = cube_q
            q[box_start:box_start + 7] = box_q

            cube_qd_start = vs["cube_free_joint"]
            box_qd_start = vs["box_free_joint"]
            qd[cube_qd_start:cube_qd_start + 6] = 0.0
            qd[box_qd_start:box_qd_start + 6] = 0.0

            self._jaw_targets[world, :] = JAW_STROKE
            self.last_action[world, :] = 0.0
            self.hold_steps[world] = 0
            self.episode_length_buf[world] = 0

        # Keep ping-pong buffers synchronized after a partial reset.
        for state in self.states:
            self._write_state(state, q, qd)

        # Keep controller targets aligned with the reset joint positions.
        _assign(self.control.joint_target_q, self.target_q)
        _assign(
            self.control.joint_target_qd,
            np.zeros_like(self.control.joint_target_qd.numpy()),
        )

    def reset(self):
        self._reset_worlds(range(self.num_envs))
        return self.get_observations()

    def get_observations(self):
        state = self.state
        q = state.joint_q.numpy()
        qd = state.joint_qd.numpy()
        body_q = state.body_q.numpy()

        observations = np.zeros(
            (self.num_envs, OBS_DIM), dtype=np.float32
        )

        for world in range(self.num_envs):
            js = self.q_starts[world]
            vs = self.qd_starts[world]
            bs = self.body_indices[world]

            arm_pos = np.array(
                [q[js[f"J{i}"]] for i in range(1, 7)],
                dtype=np.float32,
            )
            arm_vel = np.array(
                [qd[vs[f"J{i}"]] for i in range(1, 7)],
                dtype=np.float32,
            )
            jaw_opening = q[js["JAW1"]] + q[js["JAW2"]]

            flange = body_q[bs["link6"]]
            grasp_pos = flange[:3] + _rotate_vector(
                flange[3:7], [0.0, 0.0, GRIPPER_OFFSET_M]
            )

            cube_pose = body_q[bs["cube"]]
            box_pose = body_q[bs["box"]]

            observations[world] = np.concatenate(
                [
                    arm_pos,
                    arm_vel,
                    np.array([jaw_opening], dtype=np.float32),
                    grasp_pos.astype(np.float32),
                    flange[3:7].astype(np.float32),
                    cube_pose[:3].astype(np.float32),
                    cube_pose[3:7].astype(np.float32),
                    box_pose[:3].astype(np.float32),
                    self.last_action[world],
                ]
            )

        tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        )
        return TensorDict(
            {"policy": tensor}, batch_size=[self.num_envs]
        )

    def step(self, actions):
        actions = torch.as_tensor(
            actions, dtype=torch.float32
        ).detach().cpu().numpy()
        actions = np.clip(actions, -1.0, 1.0)

        previous_actions = self.last_action.copy()
        action_rate = np.sum(
            (actions - previous_actions) ** 2, axis=1
        )
        self.last_action[:] = actions

        # Arm targets advance once per 50 Hz control step.
        for world in range(self.num_envs):
            js = self.q_starts[world]
            vs = self.qd_starts[world]

            for j, label in enumerate(
                ("J1", "J2", "J3", "J4", "J5", "J6")
            ):
                qi = js[label]
                vmax = self.velocity_limits[vs[label]]
                self.target_q[qi] += (
                    actions[world, j] * vmax / CONTROL_HZ
                )
                self.target_q[qi] = np.clip(
                    self.target_q[qi],
                    JOINT_LOWER[j],
                    JOINT_UPPER[j],
                )

        # Jaw travel is ramped over 100 physics substeps.
        jaw_increment = JAW_STROKE / JAW_RAMP_STEPS

        for _ in range(PHYSICS_STEPS):
            for world in range(self.num_envs):
                direction = 1.0 if actions[world, 6] >= 0.0 else -1.0
                self._jaw_targets[world] = np.clip(
                    self._jaw_targets[world]
                    + direction * jaw_increment,
                    0.0,
                    JAW_STROKE,
                )
                for label in ("JAW1", "JAW2"):
                    self.target_q[self.q_starts[world][label]] = (
                        self._jaw_targets[world, 0]
                    )

            _assign(self.control.joint_target_q, self.target_q)
            _assign(
                self.control.joint_target_qd,
                np.zeros(20 * self.num_envs, dtype=np.float32),
            )

            current = self.state
            next_index = 1 - self.state_index
            next_state = self.states[next_index]

            self.collision.collide(current, self.contacts)
            self.solver.step(
                current,
                next_state,
                self.control,
                self.contacts,
                PHYSICS_DT,
            )
            self.state_index = next_index

        self.episode_length_buf += 1

        # Evaluate reward and terminal conditions on the post-step state.
        state = self.state
        joint_q = state.joint_q.numpy()
        joint_qd = state.joint_qd.numpy()
        body_q = state.body_q.numpy()
        body_qd = state.body_qd.numpy()

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)
        escaped = np.zeros(self.num_envs, dtype=bool)
        invalid = np.zeros(self.num_envs, dtype=bool)
        holding_flags = np.zeros(self.num_envs, dtype=bool)
        lifted_flags = np.zeros(self.num_envs, dtype=bool)
        reaching_values = np.zeros(self.num_envs, dtype=np.float32)

        for world in range(self.num_envs):
            bs = self.body_indices[world]
            js = self.q_starts[world]
            vs = self.qd_starts[world]

            cube_pose = np.asarray(body_q[bs["cube"]], dtype=np.float64)
            cube_velocity = np.asarray(
                body_qd[bs["cube"]], dtype=np.float64
            )
            jaw1_pose = np.asarray(body_q[bs["jaw1"]], dtype=np.float64)
            jaw2_pose = np.asarray(body_q[bs["jaw2"]], dtype=np.float64)
            flange = np.asarray(body_q[bs["link6"]], dtype=np.float64)

            arm_vel = np.array(
                [joint_qd[vs[f"J{i}"]] for i in range(1, 7)]
            )
            jaw_vel = np.array(
                [joint_qd[vs["JAW1"]], joint_qd[vs["JAW2"]]]
            )
            joint_velocity_penalty = float(
                np.sum(arm_vel ** 2) + np.sum(jaw_vel ** 2)
            )

            box_pose = np.asarray(
                body_q[bs["box"]], dtype=np.float64
            )
            box_velocity = np.asarray(
                body_qd[bs["box"]], dtype=np.float64
            )
            flange = np.asarray(
                body_q[bs["link6"]], dtype=np.float64
            )
            world_joint_q = np.array(
                [joint_q[js[label]] for label in (
                    "J1", "J2", "J3", "J4", "J5", "J6",
                    "JAW1", "JAW2",
                )],
                dtype=np.float64,
            )
            world_joint_qd = np.array(
                [joint_qd[vs[label]] for label in (
                    "J1", "J2", "J3", "J4", "J5", "J6",
                    "JAW1", "JAW2",
                )],
                dtype=np.float64,
            )
            finite_values = np.concatenate(
                [
                    world_joint_q,
                    world_joint_qd,
                    cube_pose,
                    cube_velocity,
                    box_pose,
                    box_velocity,
                    jaw1_pose,
                    jaw2_pose,
                    flange,
                ]
            )
            if not np.all(np.isfinite(finite_values)):
                invalid[world] = True
                continue

            grasp_pos = flange[:3] + _rotate_vector(
                flange[3:7], [0.0, 0.0, GRIPPER_OFFSET_M]
            )
            distance = float(
                np.linalg.norm(grasp_pos - cube_pose[:3])
            )
            reaching = 1.0 - math.tanh(distance / 0.1)

            corners = predicates._cube_corners(cube_pose)
            lifted = bool(
                corners[:, 2].min() > 0.04
            )
            is_holding = bool(
                predicates.holding(
                    cube_pose, jaw1_pose, jaw2_pose
                )
            )

            self.hold_steps[world] = (
                self.hold_steps[world] + 1 if is_holding else 0
            )
            success[world] = self.hold_steps[world] >= HOLD_STEPS
            escaped[world] = (
                np.linalg.norm(cube_pose[:3]) > 1.0
            )

            reward = (
                reaching
                + 15.0 * float(lifted)
                + 20.0 * float(is_holding)
                - 1e-4 * float(action_rate[world])
                - 1e-4 * joint_velocity_penalty
            ) * (1.0 / CONTROL_HZ)

            rewards[world] = reward
            holding_flags[world] = is_holding
            lifted_flags[world] = lifted
            reaching_values[world] = reaching

        timeout = (
            self.episode_length_buf.cpu().numpy()
            >= MAX_EPISODE_STEPS
        )
        dones_np = success | timeout | escaped | invalid
        timeouts_np = success | timeout

        reward_tensor = torch.as_tensor(
            rewards, dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(
            dones_np, dtype=torch.bool, device=self.device
        )
        timeouts = torch.as_tensor(
            timeouts_np, dtype=torch.bool, device=self.device
        )

        # Reset only completed worlds, after recording their terminal result.
        completed = np.flatnonzero(dones_np)
        if len(completed):
            self._reset_worlds(completed)

        obs = self.get_observations()
        extras = {
            "time_outs": timeouts,
            "log": {
                "reward": float(np.mean(rewards)),
                "success": float(np.mean(success)),
                "holding": float(np.mean(holding_flags)),
                "lifted": float(np.mean(lifted_flags)),
                "reaching": float(np.mean(reaching_values)),
                "timeout": float(np.mean(timeout)),
                "escaped": float(np.mean(escaped)),
                "invalid": float(np.mean(invalid)),
            },
        }

        return obs, reward_tensor, dones, extras
