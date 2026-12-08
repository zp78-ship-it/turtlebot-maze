---
type: Link
title: Link 1
generated:
  by: "AR4 digital-twin project"
  at: "2026-12-07T22:30:35-05:00"
material: ../materials/aluminum.md
quantities:
  proxy_cylinder_radius: {value: 18, unit: mm, formula: "18"}
  proxy_housing_radius: {value: 22, unit: mm, formula: "22"}
  proxy_joint_radius: {value: 25, unit: mm, formula: "25"}
  proxy_cylinder_length: {value: 181.503423935, unit: mm, formula: "((/joints/j1.md#dh_a) ** 2 + (/joints/j1.md#dh_d) ** 2) ** 0.5"}
  mass: {value: 0.675534, unit: kg, formula: "250197.83 * /materials/aluminum.md#density / 1000000000"}
---
Estimated from prototype CAD volume (250197.83 mm^3).
Approximate geometry and assumed density; not manufacturer-verified.

The proxy cylinder, housing, and joint-sphere dimensions are project visualization assumptions, not manufacturer dimensions. See ../documents/source_index/cad_proxy_geometry.md.
