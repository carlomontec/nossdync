# nossdync

**Non-Smooth Structural Dynamics with Contacts** — a high-performance Rust library and CLI for time-step integration of elastodynamic systems with set-valued and regularized frictional-unilateral contact.

Authored by **Dr. Carlo Monjaraz-Tec** under the Apache-2.0 License.

> **Development Note**: This codebase is developed with AI-assisted coding via **Gemini 4 Neon** in **Antigravity**.

## Scientific Foundation & Positioning

`nossdync` is inspired by and endorses [`NLstep`](https://github.com/maltekrack/NLstep) (Krack & Gross; [ResearchGate #419250189](https://www.researchgate.net/publication/419250189_NLstep_-_an_Open_Source_tool_for_simulating_structural_dynamic_contact_problems)) and builds directly on the massless-boundary Component Mode Synthesis formulation introduced in Monjaraz-Tec, Gross, & Krack (2022). Implemented as a self-contained, open-source Apache-2.0 Rust toolchain with no MATLAB runtime or proprietary solver dependencies, `nossdync` pairs directly with open-source CalculiX (`CalculiX-CrunchiX-MultiSolver`, `CalculiX-GraphiX-GLFW`, `calculix-mcp-rs`) while providing zero-allocation time integration, multi-threaded parameter sweeps, declarative JSON case execution, and upcoming Python/MCP interfaces.

## Overview

`nossdync` provides two complementary time-integration frameworks:

1. **Non-smooth leapfrog (`integrate_leapfrog`)**: Semi-explicit leapfrog scheme for reduced-order mechanical models with **massless contact boundaries** and **set-valued 3D Signorini–Coulomb contact** conditions. Eliminating mass at the contact interface suppresses spurious high-frequency oscillations caused by elastic wave reflections at reduced boundaries, enabling accurate energy conservation and sharp stick–slip–liftoff transitions without penalty tuning or restitution coefficients.
2. **Generalized-$\alpha$ / HHT / Newmark (`integrate_gen_alpha`)**: Implicit equilibrium-averaged Newmark family with analytical-Jacobian Newton–Raphson for general linear/nonlinear systems (including singular mass matrices and non-symmetric damping/stiffness), local nonlinear elements (`CubicSpring`, `UnilateralPenalty`, and `PenaltyContact3D` with elastic-Coulomb stick–slip predictor–corrector), and `rayon` parallel parameter sweeps (`run_parallel_sweep`).

### Architecture

- `crates/nossdync-core`: Zero-allocation leapfrog integrator, Delassus operator assembly, 3D Signorini–Coulomb contact solvers (Projected Gauss–Seidel & Projected Jacobi), Generalized-$\alpha$ nonlinear integrator, local nonlinear elements, `rayon` parallel sweeps, sparse matrix layer with pluggable `SparseFactorization` / `GeneralizedEigensolver` traits (`SparseLdltBackend` with RCM ordering + `ShiftInvertLanczosSolver`), Massless-Boundary Component Mode Synthesis (`CmsRom`), CalculiX FE import (`.inp`, `.msh`, `.nam`, `.dof`, `.sti`, `.mas`, and `CalculiX-CrunchiX-MultiSolver` JSON), and `.frd` export for `CalculiX-GraphiX-GLFW`.
- `crates/nossdync-cli`: Command-line benchmark and simulation runner.
- *Planned*: External solver bindings (`faer`, MUMPS, MKL PARDISO, `arpack-ng`), Python bindings (`PyO3`), and an MCP server interface.

## Building & Testing

```bash
cargo test --workspace
cargo run --release -p nossdync-cli
cargo run --release -p nossdync-cli -- run examples/cantilever_beam/case.json
```

## References

1. Krack, M., & Gross, J. *NLstep — an Open Source tool for simulating structural dynamic contact problems.* https://github.com/maltekrack/NLstep ([ResearchGate](https://www.researchgate.net/publication/419250189_NLstep_-_an_Open_Source_tool_for_simulating_structural_dynamic_contact_problems))
2. Monjaraz-Tec, C. D., Gross, J., & Krack, M. (2022). *A massless boundary component mode synthesis method for elastodynamic contact problems.* Computers & Structures, 260, 106698. https://doi.org/10.1016/j.compstruc.2021.106698
3. Acary, V., & Brogliato, B. (2008). *Numerical Methods for Nonsmooth Dynamical Systems: Applications in Mechanics and Electronics.* Springer.
4. Chung, J., & Hulbert, G. M. (1993). *A time integration algorithm for structural dynamics with improved numerical dissipation: the generalized-$\alpha$ method.* Journal of Applied Mechanics, 60(2), 371–375.
5. Géradin, M., & Rixen, D. J. (2015). *Mechanical Vibrations: Theory and Application to Structural Dynamics* (3rd ed.). Wiley.
