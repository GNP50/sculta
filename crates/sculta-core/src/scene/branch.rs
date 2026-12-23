//! Evaluating independent statements side by side.
//!
//! Each statement runs in a [`Scene::branch`]: an empty scene with this one's settings, given only
//! the parts the statement reads. [`Scene::merge`] then replays what each one did, in script order,
//! and [`OpIds`] renames the operation ids so that the scene ends up exactly as if the statements
//! had run one after the other.

use super::{CachedPart, Scene, SceneMeta};
use crate::mesh::PolyMesh;
use std::collections::HashMap;
use std::sync::Arc;

/// A part with everything the scene knows about it. Cheap to clone.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct PartEntry(Arc<CachedPart>);

impl PartEntry {
    pub fn mesh(&self) -> &Arc<PolyMesh> {
        &self.0.mesh
    }

    pub fn is_same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// What a statement did to its branch besides storing its part.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct BranchEffects {
    pub ops_used: u32,
    scalar: Option<f64>,
    consumed: Vec<String>,
    notes: Vec<String>,
    warnings: Vec<String>,
    seam_warnings: Vec<String>,
    boolean_approximate: bool,
}

/// Operation ids of a run of branches.
///
/// While they run, branch `i` numbers its operations from [`OpIds::first`]`(base, i)`, so that ids
/// compare as they would in a sequential run. That holds for the ids a statement takes from the
/// scene's counter; booleans on many tools go past them, and a sequential run would then reuse
/// those numbers. A statement that reads such a mesh needs the real numbers, see [`Renumber`].
#[doc(hidden)]
pub struct OpIds {
    base: u32,
    /// The scene's counter when each statement starts in a sequential run.
    real: Vec<u32>,
}

impl OpIds {
    /// Ids set aside for one statement.
    pub const STRIDE: u32 = 1 << 16;

    /// Counter branch `i` starts from, or `None` when the ids would run out.
    pub fn first(base: u32, i: usize) -> Option<u32> {
        u32::try_from(i)
            .ok()?
            .checked_mul(Self::STRIDE)?
            .checked_add(base)
            .filter(|&first| first < u32::MAX / 2)
    }

    /// `used` holds how many ids each statement takes from the counter.
    pub fn new(base: u32, used: impl IntoIterator<Item = u32>) -> Self {
        let mut real = vec![base];
        for n in used {
            real.push(real[real.len() - 1] + n);
        }
        Self { base, real }
    }

    /// The scene's counter when statement `i` starts in a sequential run.
    pub fn real_first(&self, i: usize) -> u32 {
        self.real[i]
    }

    /// Statement that made `id` and its position among the ids of that statement, from 1.
    /// `None` for an id older than the run.
    pub fn split(base: u32, id: u32) -> Option<(usize, u32)> {
        let offset = id.checked_sub(base)?.checked_sub(1)?;
        Some(((offset / Self::STRIDE) as usize, offset % Self::STRIDE + 1))
    }
}

/// Renames operation ids in meshes. A mesh held in several places stays shared.
#[doc(hidden)]
pub struct Renumber {
    rename: Rename,
    /// Renamed copies by address. The original is kept so that its address is not reused.
    done: HashMap<*const PolyMesh, (Arc<PolyMesh>, Arc<PolyMesh>)>,
    /// Id given to each id met.
    seen: HashMap<u32, u32>,
}

enum Rename {
    ToReal(OpIds),
    /// Ids above `real` are the statement's own. The others came from what it read.
    FromReal {
        real: u32,
        first: u32,
        read: HashMap<u32, u32>,
    },
}

impl Rename {
    fn get(&self, id: u32) -> u32 {
        match self {
            Self::ToReal(ids) => match OpIds::split(ids.base, id) {
                Some((i, n)) => ids.real[i] + n,
                None => id,
            },
            Self::FromReal { real, first, read } => match id.checked_sub(*real) {
                None | Some(0) => read.get(&id).copied().unwrap_or(id),
                Some(n) => first + n,
            },
        }
    }
}

impl Renumber {
    /// From the ids of a run of branches to those of a sequential run.
    pub fn to_real(ids: OpIds) -> Self {
        Self::new(Rename::ToReal(ids))
    }

    /// Undo `self` in what statement `i` made out of meshes renamed by it.
    #[must_use]
    pub fn back(self, i: usize) -> Self {
        let Rename::ToReal(ids) = &self.rename else {
            return self;
        };
        let first = ids.base + i as u32 * OpIds::STRIDE;
        let real = ids.real[i];
        // Ids that become the same number are interchangeable.
        let read = self.seen.iter().map(|(&id, &now)| (now, id)).collect();
        Self::new(Rename::FromReal { real, first, read })
    }

    fn new(rename: Rename) -> Self {
        Self {
            rename,
            done: HashMap::new(),
            seen: HashMap::new(),
        }
    }

    pub fn mesh(&mut self, mut mesh: Arc<PolyMesh>) -> Arc<PolyMesh> {
        let mut last = None;
        let mut same = true;
        for f in &mesh.faces {
            if last != Some(f.op_id) {
                last = Some(f.op_id);
                let rename = &self.rename;
                let now = *self.seen.entry(f.op_id).or_insert_with(|| rename.get(f.op_id));
                same &= now == f.op_id;
            }
        }
        if same {
            return mesh;
        }
        let rename = |mesh: &mut PolyMesh| {
            let mut last = None;
            for f in &mut mesh.faces {
                let now = match last {
                    Some((id, now)) if id == f.op_id => now,
                    _ => self.seen[&f.op_id],
                };
                last = Some((f.op_id, now));
                f.op_id = now;
            }
        };
        if let Some(only) = Arc::get_mut(&mut mesh) {
            rename(only);
            return mesh;
        }
        if let Some((_, renamed)) = self.done.get(&Arc::as_ptr(&mesh)) {
            return Arc::clone(renamed);
        }
        let mut copy = PolyMesh::clone(&mesh);
        rename(&mut copy);
        let renamed = Arc::new(copy);
        self.done
            .insert(Arc::as_ptr(&mesh), (mesh, Arc::clone(&renamed)));
        renamed
    }

    #[must_use]
    pub fn part(&mut self, entry: PartEntry) -> PartEntry {
        let part = match Arc::try_unwrap(entry.0) {
            Ok(mut part) => {
                part.mesh = self.mesh(part.mesh);
                part
            }
            Err(shared) => {
                let mesh = self.mesh(Arc::clone(&shared.mesh));
                if Arc::ptr_eq(&mesh, &shared.mesh) {
                    return PartEntry(shared);
                }
                CachedPart {
                    mesh,
                    inv: shared.inv.clone(),
                    certs: shared.certs,
                    checks: Arc::clone(&shared.checks),
                    content: shared.content,
                }
            }
        };
        PartEntry(Arc::new(part))
    }
}

impl Scene {
    /// Whether statements can run in branches of this scene: a branch does not carry in-memory
    /// assets, and circular primitives report to the scene while a chord tolerance is set.
    #[doc(hidden)]
    pub fn can_branch(&self) -> bool {
        self.assets.is_empty() && self.meta.chord_tol.is_none()
    }

    #[doc(hidden)]
    pub fn op_counter(&self) -> u32 {
        self.op_counter
    }

    /// Whether [`Scene::set_part`] refuses `name` because an instance has it.
    #[doc(hidden)]
    pub fn is_instance_name(&self, name: &str) -> bool {
        self.instance_set_with_node(name).is_some()
    }

    /// Empty scene with this one's settings whose operations are numbered from `first_op`.
    #[doc(hidden)]
    #[must_use]
    pub fn branch(&self, first_op: u32) -> Self {
        Self {
            meta: Box::new(SceneMeta {
                fs_import_roots: self.meta.fs_import_roots.clone(),
                script_dir: self.meta.script_dir.clone(),
                ..SceneMeta::default()
            }),
            op_counter: first_op,
            unit: self.unit,
            export_settings: self.export_settings.clone(),
            strict_manifold: self.strict_manifold,
            boolean_approximate: self.boolean_approximate,
            allow_fs_import: self.allow_fs_import,
            fs_import_root: self.fs_import_root.clone(),
            max_faces_per_part: self.max_faces_per_part,
            max_statements: self.max_statements,
            op_cache: self.op_cache.clone(),
            ..Self::new()
        }
    }

    #[doc(hidden)]
    pub fn part_entry(&self, name: &str) -> Option<PartEntry> {
        self.parts.get(name).cloned().map(PartEntry)
    }

    /// Give a branch a part to read.
    #[doc(hidden)]
    pub fn adopt_part(&mut self, name: &str, entry: PartEntry) {
        self.part_order.push(name.to_string());
        self.parts.insert(name.to_string(), entry.0);
    }

    /// Close a branch that assigned `target` and started from `first_op`.
    #[doc(hidden)]
    pub fn into_effects(self, target: &str, first_op: u32) -> BranchEffects {
        BranchEffects {
            ops_used: self.op_counter - first_op,
            scalar: self.meta.scalars.get(target).copied(),
            consumed: self.meta.consumed_operands.into_iter().collect(),
            notes: self.query_notes,
            warnings: self.eval_warnings,
            seam_warnings: self.subsurf_seam_warnings,
            boolean_approximate: self.boolean_approximate,
        }
    }

    /// Replay a finished branch: `part` is the part it stored as `target`, if any.
    #[doc(hidden)]
    pub fn merge(
        &mut self,
        target: &str,
        part: Option<PartEntry>,
        effects: BranchEffects,
        renumber: &mut Renumber,
    ) {
        if let Some(entry) = part {
            self.insert_entry(target.to_string(), renumber.part(entry).0);
        }
        if let Some(value) = effects.scalar {
            self.set_scalar(target, value);
        }
        for name in &effects.consumed {
            self.mark_consumed_operand(name);
        }
        self.query_notes.extend(effects.notes);
        self.eval_warnings.extend(effects.warnings);
        self.subsurf_seam_warnings.extend(effects.seam_warnings);
        self.boolean_approximate |= effects.boolean_approximate;
        self.op_counter += effects.ops_used;
    }

    /// Account for a part that a later branch of the same run replaced.
    #[doc(hidden)]
    pub fn merge_replaced(&mut self) {
        self.revision += 1;
    }
}
