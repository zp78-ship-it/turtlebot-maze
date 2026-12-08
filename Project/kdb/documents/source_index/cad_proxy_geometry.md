# CAD proxy geometry assumptions

These dimensions are project-created visualization assumptions. They are
not manufacturer dimensions and are not claimed to reproduce the physical
AR4 link housings.

- Link cylinder radius: 18 mm
- Coincident-joint housing sphere radius: 22 mm
- Joint-end sphere radius: 25 mm

The cylinder length for link N is calculated from the corresponding DH
translation components using sqrt(a^2 + d^2). A zero length means no
cylinder is created for that link.

These proxy dimensions are used only to create traceable, dimension-driven
placeholder solids for the digital twin. Replace them when verified CAD
geometry becomes available.
