# FEniCSx-3D-Linear-Elasticity
3D linear elastic finite element analysis of a cantilever beam under self-weight using FEniCSx, including von Mises stress visualization, Euler-Bernoulli beam theory comparison, and displacement error analysis.

# FEniCSx 3D Linear Elasticity

## Overview

Three-dimensional finite element analysis of a linear elastic cantilever beam subjected to self-weight using FEniCSx.

The implementation is adapted from the FEniCSx tutorial and extended to include comparison with Euler-Bernoulli beam theory, displacement error analysis, and additional visualization capabilities.

## Problem Definition

- Three-dimensional cantilever beam
- Beam length: L = 1.0
- Square cross section: W = 0.2
- Lamé parameters: lambda = 1.25, mu = 1.0
- Density: rho = 1.0
- Fixed left boundary
- Gravitational body force
- Traction-free remaining boundaries

## Numerical Implementation

- Three-dimensional linear elasticity
- Small-strain formulation
- First-order hexahedral finite elements
- Geometry-dependent mesh resolution
- PETSc linear solver with LU factorization
- Displacement field computation
- Von Mises stress computation

## Analytical Comparison and Error Analysis

- Euler-Bernoulli beam theory
- Comparison of vertical displacement fields
- L2 displacement error
- Maximum nodal displacement error
- Analytical and numerical centerline deflection curves
- Absolute displacement error plots

The beam-theory solution is used as an approximate analytical reference for the three-dimensional elasticity model.

## Visualization

- Undeformed and deformed configurations
- Von Mises stress distribution
- Numerical and analytical displacement comparison
- Displacement error visualization
- XDMF/HDF5 export for ParaView

## Dependencies

- FEniCSx (DOLFINx)
- UFL
- NumPy
- MPI4Py
- PETSc
- PyVista
- Matplotlib

## Usage

Run in a configured FEniCSx environment using a single process:

```bash
python fenicsx_3d_linear_elasticity_cantilever.py
```

## Simulation Results

### Deformed Configuration
![Deflection](deflection.png)

### Von Mises Stress
![Stress](stress.png)

### Numerical and Analytical Comparison
![Comparison](comparison_error.png)

### Displacement Error
![Absolute Error](disp_vs_abs_error.png)

### Centerline Deflection
![Deflection Comparison](scale_plot.png)

## References

Dokken, J. S.
The Equations of Linear Elasticity: Implementation.
The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter2/linearelasticity_code.html

Original tutorial license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
