"""AR4 six-axis Newton digital twin.

Uses provisional FreeCAD prototype meshes and kDB DH/joint parameters.
Mesh geometry is approximate, not manufacturer-accurate.
"""

from pathlib import Path

import numpy as np
import trimesh
import warp as wp
import newton

from twin_tools import dh
from twin_tools.kdb import si


ROOT = Path(__file__).resolve().parents[1]


def pose(matrix):
    q = wp.quat_from_matrix(
        wp.mat33(*[float(x) for x in matrix[:3, :3].flatten()])
    )
    return wp.transform(
        tuple(float(x) for x in matrix[:3, 3]), q
    )


def load_link_mesh(number, frame):
    """Load STL, convert mm to m, and express vertices in the DH link frame."""
    path = ROOT / "cad" / f"link-{number}.stl"
    if not path.exists():
        raise FileNotFoundError(path)

    mesh = trimesh.load(str(path), force="mesh")
    if mesh.is_empty:
        raise ValueError(f"Empty STL: {path}")

    # Use the original STL triangles; avoid SciPy-dependent convex hulls.
    vertices = np.asarray(mesh.vertices, dtype=np.float64) / 1000.0

    # STL vertices are already expressed in this link's local DH frame.

    return newton.Mesh(
        vertices=vertices.astype(np.float32),
        indices=np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
        compute_inertia=True,
        is_solid=True,
    )



def add_gripper(builder, parent, xform):
    """Add simplified SG1 gripper with two prismatic jaw proxies."""
    page = "grippers/sg1.md"
    density = si("materials/aluminum.md", "density")
    stroke = si(page, "jaw_stroke")
    force = si(page, "jaw_force")
    speed = si(page, "jaw_speed")
    cfg = newton.ModelBuilder.ShapeConfig(density=density)

    world = builder.body_q[parent] if parent >= 0 else wp.transform_identity()
    at = lambda x, z: wp.transform((x, 0.0, z), wp.quat_identity())
    base_xform = wp.transform_multiply(world, xform)

    base = builder.add_link(xform=base_xform, label="gripper_base")
    builder.add_shape_box(
        base, xform=at(0.0, 0.0132),
        hx=0.030, hy=0.0189, hz=0.0132, cfg=cfg,
    )
    builder.add_joint_fixed(
        parent, base, parent_xform=xform, label="gripper_mount"
    )

    hx, hy, hz = 0.0154305, 0.01715, 0.015675
    closed_gap = 0.010

    for number, side in ((1, 1.0), (2, -1.0)):
        rest = at(side * (closed_gap / 2.0 + hx), 0.0264 + hz)
        jaw = builder.add_link(
            xform=wp.transform_multiply(base_xform, rest),
            label=f"jaw{number}",
        )
        builder.add_shape_box(jaw, hx=hx, hy=hy, hz=hz, cfg=cfg)
        builder.add_joint_prismatic(
            base, jaw, parent_xform=rest, axis=(side, 0.0, 0.0),
            limit_lower=0.0, limit_upper=stroke,
            effort_limit=force, velocity_limit=speed,
            target_ke=2000.0, target_kd=40.0,
            actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
            label=f"JAW{number}",
        )

    return wp.transform_multiply(base_xform, at(0.0, 0.0264 + hz))


def filter_shape_range(builder, start, end):
    """Disable collisions between every pair of shapes in [start, end)."""
    for shape_a in range(start, end):
        for shape_b in range(shape_a + 1, end):
            builder.add_shape_collision_filter_pair(shape_a, shape_b)


def build_gripper(builder: newton.ModelBuilder):
    """Build the gripper alone for the course validator."""
    shape_start = builder.shape_count
    grasp = add_gripper(builder, -1, wp.transform_identity())
    filter_shape_range(builder, shape_start, builder.shape_count)
    builder.add_articulation(list(range(builder.joint_count)))
    return grasp


def build(builder: newton.ModelBuilder) -> None:
    pages = [f"joints/j{n}.md" for n in range(1, 7)]
    rows = [dh.row(page) for page in pages]
    frames = dh.frames(rows, [0.0] * 6)

    density = si("materials/aluminum.md", "density")
    cfg = newton.ModelBuilder.ShapeConfig(density=density)

    robot_shape_start = builder.shape_count
    parent = -1

    for n in range(1, 7):
        frame = frames[n]

        link = builder.add_link(
            xform=pose(frame),
            label=f"link{n}",
        )

        mesh = load_link_mesh(n, frame)

        builder.add_shape_mesh(
            link,
            mesh=mesh,
            cfg=cfg,
            label=f"AR4_link_{n}_collision",
        )

        parent_frame = frames[n - 1]
        child_xform = pose(np.linalg.inv(frame) @ parent_frame)

        builder.add_joint_revolute(
            parent,
            link,
            parent_xform=pose(np.eye(4)),
            child_xform=child_xform,
            axis=(0.0, 0.0, 1.0),
            limit_lower=si(pages[n - 1], "lower_limit"),
            limit_upper=si(pages[n - 1], "upper_limit"),
            effort_limit=si(pages[n - 1], "effort_limit"),
            velocity_limit=si(pages[n - 1], "velocity_limit"),
            target_ke=100.0,
            target_kd=10.0,
            actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
            label=f"J{n}",
        )

        parent = link

    add_gripper(builder, parent, wp.transform_identity())

    filter_shape_range(builder, robot_shape_start, builder.shape_count)
    builder.add_articulation(list(range(builder.joint_count)))
