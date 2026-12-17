pub mod frd;
pub mod inp;
pub mod json;
pub mod matrix;

use std::collections::HashSet;
use std::path::Path;

use crate::cms::{build_massless_boundary_cms, CmsConfig, CmsRom, ContactNodeSpec};
use crate::error::NossdyncError;
use crate::sparse::{CscMatrix, GeneralizedEigensolver, SparseSolverBackend};

use inp::{parse_inp_file, CalculixMesh};
use json::parse_multisolver_json_file;
use matrix::{parse_dof_file, parse_matrix_file, DofId, DofMap};

/// Assembled CalculiX finite-element model ready for Dirichlet elimination,
/// massless-boundary CMS reduction, and `.frd` export.
#[derive(Debug, Clone)]
pub struct CalculixFeModel {
    pub mesh: CalculixMesh,
    pub dof_map: DofMap,
    pub k: CscMatrix,
    pub m: CscMatrix,
    pub d: Option<CscMatrix>,
}

impl CalculixFeModel {
    /// Loads a CalculiX FE model from `.inp`/`.msh`, `.dof`, `.sti`, and `.mas` files.
    pub fn from_files(
        inp_path: &Path,
        dof_path: &Path,
        sti_path: &Path,
        mas_path: &Path,
    ) -> Result<Self, NossdyncError> {
        let mesh = parse_inp_file(inp_path)?;
        let dof_map = parse_dof_file(dof_path)?;
        let k = parse_matrix_file(sti_path, Some(&dof_map))?;
        let m = parse_matrix_file(mas_path, Some(&dof_map))?;
        Ok(Self {
            mesh,
            dof_map,
            k,
            m,
            d: None,
        })
    }

    /// Loads a CalculiX FE model from a `CalculiX-CrunchiX-MultiSolver` JSON export.
    pub fn from_json_file(json_path: &Path) -> Result<Self, NossdyncError> {
        parse_multisolver_json_file(json_path)
    }

    /// Eliminates DOFs constrained by `*BOUNDARY` in `self.mesh`, returning a new
    /// `CalculixFeModel` with reduced active `dof_map`, `k`, `m`, and `d`.
    pub fn eliminate_dirichlet_dofs(&self) -> Result<Self, NossdyncError> {
        let mut constrained = HashSet::new();
        for bc in &self.mesh.boundaries {
            let nodes = self.mesh.resolve_nset_or_node(&bc.target)?;
            for nid in nodes {
                for dof in bc.first_dof..=bc.last_dof {
                    constrained.insert(DofId { node: nid, dof });
                }
            }
        }

        if constrained.is_empty() {
            return Ok(self.clone());
        }

        let mut active_indices = Vec::with_capacity(self.dof_map.len());
        let mut active_dofs = Vec::with_capacity(self.dof_map.len());
        for (idx, &dof_id) in self.dof_map.dofs.iter().enumerate() {
            if !constrained.contains(&dof_id) {
                active_indices.push(idx);
                active_dofs.push(dof_id);
            }
        }

        let k = self.k.submatrix(&active_indices, &active_indices);
        let m = self.m.submatrix(&active_indices, &active_indices);
        let d = self
            .d
            .as_ref()
            .map(|mat| mat.submatrix(&active_indices, &active_indices));

        Ok(Self {
            mesh: self.mesh.clone(),
            dof_map: DofMap::from_dofs(active_dofs),
            k,
            m,
            d,
        })
    }

    /// Builds a `CmsRom` for the specified contact nodes using pluggable sparse solver and eigensolver backends.
    pub fn build_cms_rom<B, E>(
        &self,
        contacts: &[ContactNodeSpec],
        config: &CmsConfig,
        backend: &B,
        eigensolver: &E,
    ) -> Result<CmsRom, NossdyncError>
    where
        B: SparseSolverBackend,
        E: GeneralizedEigensolver,
    {
        let mut boundary_dofs = Vec::with_capacity(3 * contacts.len());
        for spec in contacts {
            let [ix, iy, iz] = self
                .dof_map
                .node_translation_dofs(spec.node_id)
                .ok_or_else(|| {
                    NossdyncError::MissingEntity(format!(
                        "contact node {} does not have all 3 translational DOFs (1, 2, 3) in DofMap",
                        spec.node_id
                    ))
                })?;
            boundary_dofs.push(ix);
            boundary_dofs.push(iy);
            boundary_dofs.push(iz);
        }

        build_massless_boundary_cms(
            &self.k,
            &self.m,
            &boundary_dofs,
            contacts,
            config,
            backend,
            eigensolver,
        )
    }
}
