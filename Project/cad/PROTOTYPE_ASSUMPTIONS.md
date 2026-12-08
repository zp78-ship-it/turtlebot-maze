# AR4 Digital Twin — Prototype Assumptions

Date: 2026-12-04
Target: Annin Robotics AR4 MK4

## Kinematic source
Official Annin standard DH workbook:
AR4 kinematic model (standard DH).xlsm
Sheet1, rows 13–18.

## Provisional length-unit assumption
The workbook's DH length values are treated as millimetres
for the prototype only.

This unit interpretation and the workbook's MK4 applicability
have not been independently confirmed.

## Standard DH parameters

| Joint | theta offset (deg) | alpha (deg) | a (mm) | d (mm) |
|---|---:|---:|---:|---:|
| J1 | 0 | -90 | 169.77 | 64.2 |
| J2 | -90 | 0 | 0 | 305 |
| J3 | 180 | 90 | 0 | 0 |
| J4 | 0 | -90 | 222.63 | 0 |
| J5 | 0 | 90 | 0 | 0 |
| J6 | 0 | 0 | 41 | 0 |

## Important modeling constraints
- J5 is a rotary kinematic axis actuated through a linear actuator.
- Do not treat the J5 actuator as an ordinary geared rotary motor.
- Do not represent approximate CAD solids as manufacturer-accurate parts.
- Keep unresolved motor and driver specifications marked provisional.
- Update this record when revision-specific dimensions are verified.

## Prototype status
DH geometry: provisional.
Structural link geometry: not yet completed.
Mechanical assembly: not yet completed.
Newton simulation: not yet completed.
