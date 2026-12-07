"""Newton pick-and-place scene: table, cube, and movable box.

All dimensions and masses come from twin_tools.task, except the box
floor thickness (4 mm), which is an explicit prototype assumption.
"""
import warp as wp
import newton

from twin_tools import task


BOX_FLOOR_THICKNESS = 0.004  # m; prototype assumption, not specified by course


def add_scene(
    builder: newton.ModelBuilder,
    *,
    cube_xy=(0.30, 0.00),
    box_xy=(0.30, 0.20),
):
    """Add the table, dynamic cube, and dynamic box to an existing builder.

    Returns body indices and initial object poses. Object positions use
    the course convention: box_pos is the center of its bottom face.
    """
    cfg = newton.ModelBuilder.ShapeConfig(
        mu=task.CUBE_FRICTION,
        ke=1.0 / (0.002 ** 2),
        kd=2.0 / 0.002,
    )

    # Table top is the plane z = TABLE_Z.
    builder.add_shape_plane(
        plane=(0.0, 0.0, 1.0, -task.TABLE_Z),
        width=2.0,
        length=2.0,
        cfg=cfg,
        label="table",
    )

    # Dynamic cube: its bottom face starts on the table.
    cube_center = (
        float(cube_xy[0]),
        float(cube_xy[1]),
        task.TABLE_Z + task.CUBE_EDGE / 2,
    )
    cube = builder.add_body(
        xform=wp.transform(cube_center, wp.quat_identity()),
        label="cube",
    )
    h = task.CUBE_EDGE / 2
    cube_cfg = newton.ModelBuilder.ShapeConfig(
        density=task.CUBE_MASS / task.CUBE_EDGE**3,
        mu=task.CUBE_FRICTION,
        ke=1.0 / (0.002 ** 2),
        kd=2.0 / 0.002,
    )
    builder.add_shape_box(
        cube, hx=h, hy=h, hz=h, cfg=cube_cfg, label="cube_collision"
    )

    # Box dimensions. Its outer footprint includes both walls.
    inner = task.BOX_INNER
    wall = task.BOX_WALL_THICKNESS
    outer_half = inner / 2 + wall
    floor_t = BOX_FLOOR_THICKNESS
    wall_h = task.BOX_WALL_HEIGHT - floor_t

    # Four walls plus floor plate; density is chosen so their combined
    # geometric volume gives the specified total box mass.
    floor_volume = (2 * outer_half) ** 2 * floor_t
    x_wall_volume = 2 * wall * (2 * outer_half) * wall_h
    y_wall_volume = 2 * inner * wall * wall_h
    box_volume = floor_volume + x_wall_volume + y_wall_volume
    box_density = task.BOX_MASS / box_volume

    box_center = (
        float(box_xy[0]),
        float(box_xy[1]),
        task.TABLE_Z,
    )
    box = builder.add_body(
        xform=wp.transform(box_center, wp.quat_identity()),
        label="box",
    )
    box_cfg = newton.ModelBuilder.ShapeConfig(
        density=box_density,
        mu=task.CUBE_FRICTION,
        ke=1.0 / (0.002 ** 2),
        kd=2.0 / 0.002,
    )

    # Floor plate: bottom face lies at TABLE_Z.
    builder.add_shape_box(
        box,
        xform=wp.transform((0.0, 0.0, floor_t / 2), wp.quat_identity()),
        hx=outer_half,
        hy=outer_half,
        hz=floor_t / 2,
        cfg=box_cfg,
        label="box_floor",
    )

    # X walls span the full outer Y dimension.
    wall_z = floor_t + wall_h / 2
    for side in (-1.0, 1.0):
        builder.add_shape_box(
            box,
            xform=wp.transform(
                (side * (inner / 2 + wall / 2), 0.0, wall_z),
                wp.quat_identity(),
            ),
            hx=wall / 2,
            hy=outer_half,
            hz=wall_h / 2,
            cfg=box_cfg,
            label=f"box_x_wall_{'neg' if side < 0 else 'pos'}",
        )

        # Y walls fit between the X walls, avoiding overlapping corner mass.
        builder.add_shape_box(
            box,
            xform=wp.transform(
                (0.0, side * (inner / 2 + wall / 2), wall_z),
                wp.quat_identity(),
            ),
            hx=inner / 2,
            hy=wall / 2,
            hz=wall_h / 2,
            cfg=box_cfg,
            label=f"box_y_wall_{'neg' if side < 0 else 'pos'}",
        )


    return {
        "cube": cube,
        "box": box,
        "cube_pos": cube_center,
        "box_pos": box_center,
        "box_density": box_density,
        "box_volume": box_volume,
    }
