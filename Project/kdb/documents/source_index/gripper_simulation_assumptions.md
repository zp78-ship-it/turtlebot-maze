# AR4 SG1 Newton Gripper Simulation Assumptions

Target: Annin Robotics AR4 SG1 servo gripper.

## Geometry
Source: Official Annin AR4-Servo-Gripper-CAD.zip.
The base and jaw bounding-box measurements are recorded in
gripper_measurements.txt.

Newton uses simplified box collision proxies. These are not exact
STEP collision geometry.

## Operating assumptions — NOT manufacturer specifications
- Jaw stroke: 0.012 m (12 mm), provisional task-compatible value.
- Jaw force: 20 N, provisional simulation value.
- Jaw speed: 0.05 m/s, provisional simulation value.
- Material density: 2700 kg/m^3, generic aluminum assumption.

These values are selected only to exercise the pick-and-place simulation.
Replace them when verified SG1 operating specifications are available.
