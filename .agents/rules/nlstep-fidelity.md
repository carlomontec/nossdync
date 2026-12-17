---
trigger: always_on
---

# NLstep Algorithmic Fidelity & 1-to-1 Parity Rule

For the current phase of `nossdync`, strictly replicate the published numerical algorithms of **`NLstep`** (Krack & Gross) and **Monjaraz-Tec, Gross, & Krack (2022)**:

1. **No Algorithmic Deviations or Unrequested Extensions**:
   - **CMS**: Use **MacNeal's massless-boundary Component Mode Synthesis** (free-interface normal modes + static residual flexibility $G_{\text{res},bb}$ with inertia relief for rigid-body modes). Do not introduce ad-hoc fixed-interface or boundary-mass-lumping heuristics.
   - **Time Integration**: Use the exact **non-smooth leapfrog** scheme (massless-boundary staggered half-step velocity grid with implicit 3D Signorini–Coulomb contact at integer time levels) and **Generalized-$\alpha$** scheme from `NLstep`.
   - **Contact Solvers**: Use the exact **3D Signorini–Coulomb** PGS / PJOR fixed-point projections.
2. **1-to-1 Numerical Result Parity**:
   - For identical FE inputs, boundary conditions, contact parameters, and solver tolerances, `nossdync` must produce **1-to-1 matching results** (reduced matrices, eigenfrequencies, displacements, contact reactions, and stick–slip–liftoff transitions) with `NLstep`.
   - Never substitute alternative discretizations or approximations without explicit user approval.
