//! Bounded cache of expensive modeling operations for long-lived sessions.
//!
//! An agent refining a model sends the same script again and again with small edits. Operation
//! ids keep growing between those runs, so the inputs are never bit-identical; but an id is only
//! a label, compared for equality and order. Keys therefore use the position of an id among the
//! ids of the inputs, or its distance from the scene's operation counter when it is newer than
//! that, and a hit renames the ids of the stored result to the current ones: the mesh is exactly
//! the one a fresh computation returns.
//!
//! Off by default. [`crate::Scene::enable_op_cache`] turns it on.

use crate::boolean::OverlapCheck;
use crate::mesh::{GeomHasher, PolyMesh};
use crate::scene::PartChecks;
use crate::spatial::ContactKind;
use crate::MeshInvariants;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

type Certs = Option<(bool, bool)>;
type Checks = (Option<OverlapCheck>, Option<OverlapCheck>);

/// Inputs that mix more operations than this are not worth a key.
const MAX_IDS: usize = 512;
/// Part verdicts kept (a few hundred bytes each).
const MAX_PARTS: usize = 256;
/// Contact results kept (under 100 bytes each).
const MAX_CONTACTS: usize = 4096;

/// Builds the key of one operation from everything its result depends on.
pub struct OpKeyBuilder {
    hash: GeomHasher,
    ids: Vec<u32>,
    ok: bool,
}

/// Key of an operation, with the operation ids found in its inputs in order of appearance.
pub struct OpKey {
    hash: u128,
    ids: Vec<u32>,
    base: u32,
}

impl OpKey {
    pub(crate) fn hash(&self) -> u128 {
        self.hash
    }
}

impl Default for OpKeyBuilder {
    fn default() -> Self {
        Self {
            hash: GeomHasher::new(),
            ids: Vec::new(),
            ok: true,
        }
    }
}

impl std::fmt::Write for OpKeyBuilder {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.text(s);
        Ok(())
    }
}

impl OpKeyBuilder {
    #[inline]
    pub fn word(&mut self, x: u64) {
        self.hash.word(x);
    }

    pub fn text(&mut self, s: &str) {
        self.word(s.len() as u64);
        for chunk in s.as_bytes().chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.word(u64::from_le_bytes(b));
        }
    }

    pub fn debug(&mut self, value: &impl std::fmt::Debug) {
        let _ = write!(self, "{value:?}");
    }

    pub(crate) fn op_id(&mut self, id: u32) -> u64 {
        // Neighbouring faces mostly come from the same operation: look from the latest id back.
        if let Some(i) = self.ids.iter().rposition(|&x| x == id) {
            return i as u64;
        }
        if self.ids.len() == MAX_IDS {
            self.ok = false;
            return 0;
        }
        self.ids.push(id);
        (self.ids.len() - 1) as u64
    }

    pub fn mesh(&mut self, mesh: &PolyMesh) {
        self.ok &= mesh.hash_content(self);
    }

    /// `base` is the scene's operation counter. `None` when the inputs hold something the key
    /// does not cover.
    pub(crate) fn finish(mut self, base: u32) -> Option<OpKey> {
        // The ids' relative order, and which one is the "no operation" id 0.
        let mut order: Vec<usize> = (0..self.ids.len()).collect();
        order.sort_unstable_by_key(|&i| self.ids[i]);
        for i in order {
            let id = self.ids[i];
            self.hash.word(((i as u64) << 1) | u64::from(id == 0));
            self.hash.word(u64::from(id.saturating_sub(base)));
        }
        self.ok.then(|| OpKey {
            hash: self.hash.finish(),
            ids: self.ids,
            base,
        })
    }
}

#[derive(Debug)]
struct OpEntry {
    mesh: PolyMesh,
    certs: Certs,
    checks: Checks,
    notes: Vec<String>,
    /// Ids of the inputs, the scene's operation counter before the call and how far it moved it.
    ids: Vec<u32>,
    base: u32,
    used: u32,
    bytes: usize,
    last_use: u64,
}

/// What a part's strict validation and invariant pass found, valid for one mesh content.
#[derive(Debug, Clone)]
pub(crate) struct PartVerdict {
    pub(crate) inv: MeshInvariants,
    pub(crate) certs: (bool, bool),
    pub(crate) checks: Arc<PartChecks>,
}

/// Two part contents, grazing ratio and absolute tolerance.
type ContactKey = (u128, u128, u64, Option<u64>);

#[derive(Debug, Default)]
pub(crate) struct OpCache {
    ops: HashMap<u128, OpEntry>,
    parts: HashMap<u128, PartVerdict>,
    contacts: HashMap<ContactKey, (ContactKind, f64)>,
    budget: usize,
    bytes: usize,
    clock: u64,
}

/// A stored result with ids renamed for the current scene.
pub(crate) struct OpHit {
    pub(crate) mesh: PolyMesh,
    pub(crate) certs: Certs,
    pub(crate) checks: Checks,
    pub(crate) notes: Vec<String>,
    pub(crate) used: u32,
}

impl OpCache {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            ..Self::default()
        }
    }

    pub(crate) fn get(&mut self, key: &OpKey) -> Option<OpHit> {
        self.clock += 1;
        let e = self.ops.get_mut(&key.hash)?;
        e.last_use = self.clock;
        let mut mesh = e.mesh.clone();
        let mut last = (u32::MAX, 0);
        for f in &mut mesh.faces {
            if f.op_id != last.0 {
                let id = f.op_id;
                let now = if id > e.base {
                    key.base.checked_add(id - e.base)?
                } else {
                    key.ids[e.ids.iter().position(|&x| x == id)?]
                };
                last = (id, now);
            }
            f.op_id = last.1;
        }
        Some(OpHit {
            mesh,
            certs: e.certs,
            checks: e.checks,
            notes: e.notes.clone(),
            used: e.used,
        })
    }

    pub(crate) fn put(
        &mut self,
        key: OpKey,
        (mesh, certs, checks): (&PolyMesh, Certs, Checks),
        notes: &[String],
        used: u32,
    ) {
        let bytes = mesh.heap_bytes();
        // Every id of the result must be new or one of the inputs'.
        let known = |id: u32| id > key.base || key.ids.contains(&id);
        let mut last = None;
        let ids_ok = mesh.faces.iter().all(|f| {
            last == Some(f.op_id) || {
                last = Some(f.op_id);
                known(f.op_id)
            }
        });
        if bytes > self.budget / 2 || !ids_ok {
            return;
        }
        self.clock += 1;
        let entry = OpEntry {
            mesh: mesh.clone(),
            certs,
            checks,
            notes: notes.to_vec(),
            ids: key.ids,
            base: key.base,
            used,
            bytes,
            last_use: self.clock,
        };
        self.bytes += bytes;
        if let Some(old) = self.ops.insert(key.hash, entry) {
            self.bytes -= old.bytes;
        }
        while self.bytes > self.budget {
            let Some((&oldest, _)) = self.ops.iter().min_by_key(|(_, e)| e.last_use) else {
                break;
            };
            if let Some(old) = self.ops.remove(&oldest) {
                self.bytes -= old.bytes;
            }
        }
    }

    pub(crate) fn contact(&self, key: &ContactKey) -> Option<(ContactKind, f64)> {
        self.contacts.get(key).copied()
    }

    pub(crate) fn put_contact(&mut self, key: ContactKey, found: (ContactKind, f64)) {
        if self.contacts.len() >= MAX_CONTACTS {
            self.contacts.clear();
        }
        self.contacts.insert(key, found);
    }

    pub(crate) fn part(&self, key: &OpKey) -> Option<PartVerdict> {
        self.parts.get(&key.hash).cloned()
    }

    pub(crate) fn put_part(&mut self, key: &OpKey, verdict: PartVerdict) {
        if self.parts.len() >= MAX_PARTS {
            self.parts.clear();
        }
        self.parts.insert(key.hash, verdict);
    }
}
