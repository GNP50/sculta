//! Polyhedral B-Rep mesh with double-precision vertices, half-edge adjacency queries,
//! persistent topological lineage, and semantic face tags.

use crate::sorting::SharedSort as _;
use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::{Aabb, Vec3};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub type LineageId = u64;

/// A glTF image kept as its encoded PNG or JPEG bytes (never decoded), with the sampler it was
/// read with. Clones share the bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Texture {
    pub name: String,
    /// `image/png` or `image/jpeg`, the two image formats glTF 2.0 core allows.
    pub mime: &'static str,
    pub data: Arc<[u8]>,
    /// glTF sampler `[magFilter, minFilter, wrapS, wrapT]`; `0` means the field is not set.
    pub sampler: [u16; 4],
}

/// An immutable semantic face tag. Clones share one allocation, so copying a mesh does not copy
/// every face's tag strings. Serialized as a plain string.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tag(std::sync::Arc<str>);

impl Tag {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::ops::Deref for Tag {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl std::borrow::Borrow<str> for Tag {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for Tag {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl std::fmt::Display for Tag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for Tag {
    fn from(s: &str) -> Self {
        Tag(s.into())
    }
}

impl From<String> for Tag {
    fn from(s: String) -> Self {
        Tag(s.into())
    }
}

impl From<&String> for Tag {
    fn from(s: &String) -> Self {
        Tag(s.as_str().into())
    }
}

impl From<&Tag> for Tag {
    fn from(t: &Tag) -> Self {
        t.clone()
    }
}

impl PartialEq<str> for Tag {
    fn eq(&self, other: &str) -> bool {
        &*self.0 == other
    }
}

impl PartialEq<&str> for Tag {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl PartialEq<String> for Tag {
    fn eq(&self, other: &String) -> bool {
        &*self.0 == other.as_str()
    }
}

impl Serialize for Tag {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for Tag {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d).map(Tag::from)
    }
}

#[inline]
fn default_emissive_strength() -> f32 {
    1.0
}

#[inline]
fn default_ior() -> f32 {
    1.5
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub name: String,
    /// Display sRGB `[r, g, b]` plus linear `alpha` in `0.0..=1.0`.
    /// Converted to linear RGB on glTF 2.0 `baseColorFactor` export.
    pub color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Display sRGB emissive color `[r, g, b]` in `0.0..=1.0` (all zeros = non-emissive).
    #[serde(default)]
    pub emissive: [f32; 3],
    /// Emissive intensity multiplier (`>= 0.0`, default `1.0`; emits `KHR_materials_emissive_strength` when `!= 1.0`).
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    /// Optical transmission factor `0.0..=1.0` (`KHR_materials_transmission`) for glass/water.
    #[serde(default)]
    pub transmission: f32,
    /// Index of refraction (`1.0..=3.0`, default `1.5`; emits `KHR_materials_ior` when `!= 1.5`).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Render both sides of faces (emits glTF `doubleSided: true`).
    #[serde(default)]
    pub double_sided: bool,
    /// glTF `baseColorTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
    #[serde(skip)]
    pub base_color_tex: Option<Texture>,
    /// glTF `emissiveTexture`, sampled with the faces' `uvs` (`TEXCOORD_0`).
    #[serde(skip)]
    pub emissive_tex: Option<Texture>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".into(),
            color: [0.78, 0.80, 0.84, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            transmission: 0.0,
            ior: 1.5,
            double_sided: false,
            base_color_tex: None,
            emissive_tex: None,
        }
    }
}

/// Where a part's exported glTF node origin (pivot) sits. Geometry is written relative to the
/// pivot and the node is translated to it, so the part lands in the same world position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Pivot {
    /// World origin: vertices stay in world space and the node has no translation (legacy behaviour).
    #[default]
    Origin,
    /// Bounding-box centre.
    Center,
    /// Bounding-box bottom centre (centre in X/Y, minimum Z): the usual engine "BottomCenter" pivot.
    Base,
    /// Explicit point in model coordinates (for example a hinge axis).
    Point([f64; 3]),
}

impl Pivot {
    /// Parse a named pivot mode: `origin`, `center`/`centre`, or `base`/`bottom`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "origin" | "world" => Ok(Pivot::Origin),
            "center" | "centre" => Ok(Pivot::Center),
            "base" | "bottom" => Ok(Pivot::Base),
            other => Err(format!(
                "unknown pivot '{other}' (expected origin, center, base, or a point (x,y,z))"
            )),
        }
    }

    /// Resolve the pivot to a point in model coordinates for `mesh`.
    pub fn resolve(&self, mesh: &PolyMesh) -> Vec3 {
        self.resolve_bounds(|| mesh.aabb())
    }

    pub(crate) fn resolve_bounds(&self, bounds: impl FnOnce() -> Aabb) -> Vec3 {
        match *self {
            Pivot::Origin => Vec3::ZERO,
            Pivot::Point(p) => Vec3::new(p[0], p[1], p[2]),
            Pivot::Center | Pivot::Base => {
                let bb = bounds();
                if !bb.is_valid() {
                    return Vec3::ZERO;
                }
                let c = (bb.min + bb.max) * 0.5;
                if *self == Pivot::Base {
                    Vec3::new(c.x, c.y, bb.min.z)
                } else {
                    c
                }
            }
        }
    }

    /// Short label used in diagnostics and glTF extras.
    pub fn label(&self) -> String {
        match *self {
            Pivot::Origin => "origin".into(),
            Pivot::Center => "center".into(),
            Pivot::Base => "base".into(),
            Pivot::Point(p) => format!("({}, {}, {})", p[0], p[1], p[2]),
        }
    }
}

/// Per-face-range normal smoothing policy recorded in [`MeshRenderMeta::smooth_spans`] when
/// heterogeneous meshes are merged via [`PolyMesh::append_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmoothSpan {
    /// Exclusive upper face index covered by this span (spans are strictly ascending and
    /// partition `0..faces.len()`).
    pub face_end: usize,
    pub smooth_angle_deg: Option<f64>,
    pub weighted_normals: bool,
}

impl SmoothSpan {
    #[inline]
    fn same_policy(
        a: (Option<f64>, bool),
        b: (Option<f64>, bool),
    ) -> bool {
        a.1 == b.1
            && match (a.0, b.0) {
                (None, None) => true,
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
                _ => false,
            }
    }
}

/// Optional rendering & decal metadata boxed on [`PolyMesh`] so intermediate CSG primitives
/// pay only 8 bytes and zero heap allocations when unused.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshRenderMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangent_mode: Option<TangentMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decal_anchors: Vec<DecalAnchor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smooth_spans: Vec<SmoothSpan>,
}
/// Tangent-frame generation policy for glTF 2.0 `TANGENT` (`VEC4`) export.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TangentMode {
    /// MikkTSpace-style UV-derivative tangent frame weighted by corner opening angle.
    Mikk,
    /// Analytic circumferential/radial spun-metal tangent frame (`T = normalize(axis × (p - origin))`
    /// orthogonalized against `N`) around `(origin, axis)`.
    Radial { origin: Vec3, axis: Vec3 },
}

/// Oriented bounding-box (OBB) projection frame for compositing high-DPI 2D decals
/// (e.g. from Clipen) onto 3D surfaces at render or texture-bake time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecalAnchor {
    pub name: String,
    /// Anchor center on/near the target surface in model coordinates.
    pub origin: Vec3,
    /// Outward unit surface normal (`+Z` of the decal frame; projection shoots along `-normal`).
    pub normal: Vec3,
    /// Unit artwork "up" vector (`+Y` of the 2D decal, orthogonal to `normal`).
    pub up: Vec3,
    /// `[width, height, depth]` of the projection OBB in model units.
    pub size: [f64; 3],
    /// Optional compositor preset or tag (e.g. `"silkscreen"`, `"foil_sticker"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
}

impl DecalAnchor {
    /// Construct a validated, orthonormalized [`DecalAnchor`].
    ///
    /// # Errors
    /// Returns an error if `name` is empty, coordinates/dimensions are non-finite or non-positive,
    /// `normal` is zero-length, or an explicit `up` vector is parallel to `normal`.
    pub fn try_new(
        name: impl Into<String>,
        origin: Vec3,
        normal: Vec3,
        up: Option<Vec3>,
        size: [f64; 3],
        mode: Option<String>,
    ) -> Result<Self, String> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err("decal_anchor: name must not be empty".into());
        }
        if !origin.is_finite()
            || !normal.is_finite()
            || !size.iter().all(|x| x.is_finite() && *x > 1e-9)
        {
            return Err(format!(
                "decal_anchor '{name}': origin, normal, and positive size=[w,h,d] must be finite"
            ));
        }
        let n_len = normal.len();
        if n_len <= 1e-12 {
            return Err(format!(
                "decal_anchor '{name}': normal vector must be non-zero"
            ));
        }
        let n = normal / n_len;
        let u = if let Some(u_raw) = up {
            if !u_raw.is_finite() || u_raw.len_sq() <= 1e-18 {
                return Err(format!(
                    "decal_anchor '{name}': up vector must be finite and non-zero"
                ));
            }
            let proj = u_raw - n * n.dot(u_raw);
            let pl = proj.len();
            if pl <= 1e-9 {
                return Err(format!(
                    "decal_anchor '{name}': up vector ({:.3},{:.3},{:.3}) cannot be parallel to normal ({:.3},{:.3},{:.3})",
                    u_raw.x, u_raw.y, u_raw.z, n.x, n.y, n.z
                ));
            }
            proj / pl
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Ok(Self {
            name,
            origin,
            normal: n,
            up: u,
            size,
            mode: mode.filter(|s| !s.trim().is_empty()),
        })
    }

    /// Right-handed artwork `+X` basis vector (`right × up == normal`).
    #[inline]
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.up.cross(self.normal).normalized()
    }

    #[inline]
    #[must_use]
    pub fn translated(&self, delta: Vec3) -> Self {
        let mut out = self.clone();
        out.origin += delta;
        out
    }

    #[must_use]
    pub fn rotated_mat3(&self, m: &[[f64; 3]; 3]) -> Self {
        let n = self.normal.mul_mat3(m).normalized();
        let u_raw = self.up.mul_mat3(m);
        let u_proj = u_raw - n * n.dot(u_raw);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: self.origin.mul_mat3(m),
            normal: n,
            up: u,
            size: self.size,
            mode: self.mode.clone(),
        }
    }

    #[must_use]
    pub fn scaled(&self, s: Vec3) -> Self {
        let r0 = self.right();
        let scale_vec = |v: Vec3| Vec3::new(v.x * s.x, v.y * s.y, v.z * s.z);
        let sx_r = scale_vec(r0).len().max(1e-12);
        let sy_u = scale_vec(self.up).len().max(1e-12);
        let sz_n = scale_vec(self.normal).len().max(1e-12);

        // Surface normal transforms by inverse-transpose (reflecting across negative axes).
        let n = self.normal.scaled_normal(s);
        let u_sc = scale_vec(self.up);
        let u_proj = u_sc - n * n.dot(u_sc);
        let u = if u_proj.len_sq() > 1e-18 {
            u_proj.normalized()
        } else {
            let seed = if n.z.abs() > 0.9 { Vec3::Y } else { Vec3::Z };
            (seed - n * n.dot(seed)).normalized()
        };
        Self {
            name: self.name.clone(),
            origin: scale_vec(self.origin),
            normal: n,
            up: u,
            size: [
                self.size[0] * sx_r,
                self.size[1] * sy_u,
                self.size[2] * sz_n,
            ],
            mode: self.mode.clone(),
        }
    }

    /// Serialize this anchor into glTF 2.0 JSON coordinates (scaled to metres, and rotated to Y-up when `yup`).
    #[must_use]
    pub fn to_gltf_json(
        &self,
        yup: bool,
        meters_per_unit: f64,
        part: Option<&str>,
    ) -> serde_json::Value {
        let conv = |v: Vec3| -> [f64; 3] {
            if yup {
                [v.x, v.z, -v.y]
            } else {
                [v.x, v.y, v.z]
            }
        };
        let r = self.right();
        let mut obj = serde_json::json!({
            "name": self.name,
            "origin": conv(self.origin * meters_per_unit),
            "right": conv(r),
            "up": conv(self.up),
            "normal": conv(self.normal),
            "size": [
                self.size[0] * meters_per_unit,
                self.size[1] * meters_per_unit,
                self.size[2] * meters_per_unit,
            ],
        });
        if let Some(p) = part {
            obj["part"] = serde_json::json!(p);
        }
        if let Some(ref m) = self.mode {
            obj["mode"] = serde_json::json!(m);
        }
        obj
    }
}

impl Material {
    /// True when the material uses alpha blending (`color[3] < 1.0`).
    #[inline]
    pub fn is_alpha_blended(&self) -> bool {
        self.color[3] < 1.0 - 1e-4
    }

    /// True when any emissive channel is non-zero with positive strength.
    #[inline]
    pub fn has_emissive(&self) -> bool {
        self.emissive_strength > 1e-4
            && (self.emissive[0] > 1e-6 || self.emissive[1] > 1e-6 || self.emissive[2] > 1e-6)
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Face {
    pub verts: SmallVec<[usize; 4]>,
    pub lineage: LineageId,
    pub tags: SmallVec<[Tag; 2]>,
    pub op_id: u32,
    #[serde(default)]
    pub mat_id: u16,
    #[serde(default)]
    pub uvs: Vec<[f32; 2]>,
    #[serde(default)]
    pub colors: Vec<[f32; 4]>,
    #[serde(default)]
    pub surface: Option<SurfaceRef>,
}

// Field-for-field the derived clone, but the vertex list is copied as one slice instead of
// element by element through `Extend`: whole-mesh copies are dominated by face clones.
impl Clone for Face {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            verts: SmallVec::from_slice(&self.verts),
            lineage: self.lineage,
            tags: if self.tags.is_empty() { SmallVec::new() } else { self.tags.clone() },
            op_id: self.op_id,
            mat_id: self.mat_id,
            uvs: if self.uvs.is_empty() { Vec::new() } else { self.uvs.clone() },
            colors: if self.colors.is_empty() { Vec::new() } else { self.colors.clone() },
            surface: self.surface,
        }
    }
}

impl Face {
    pub fn new(verts: impl Into<SmallVec<[usize; 4]>>, lineage: LineageId, op_id: u32) -> Self {
        Self {
            verts: verts.into(),
            lineage,
            tags: SmallVec::new(),
            op_id,
            mat_id: 0,
            uvs: Vec::new(),
            colors: Vec::new(),
            surface: None,
        }
    }

    pub fn with_tag(mut self, tag: impl Into<Tag>) -> Self {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
        self
    }

    pub fn add_tag(&mut self, tag: impl Into<Tag>) {
        let t = tag.into();
        if !self.tags.iter().any(|x| x == &t) {
            self.tags.push(t);
        }
    }

    pub fn has_tag(&self, tag: &str) -> bool {
        self.tags.iter().any(|t| t == tag)
    }
}

/// Canonical undirected edge key (min_v, max_v).
#[inline]
pub fn edge_key(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Adjacency index computed on demand for O(1) topological queries.
#[derive(Debug, Clone)]
pub struct EdgeAdjacency {
    /// Undirected edge -> list of incident face indices.
    pub edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>>,
    /// Directed half-edge (u, v) -> count of faces using it in that direction.
    pub directed_counts: HashMap<(usize, usize), usize>,
}

/// Non-mutating plan for joining two adjacent triangles into one convex quad.
///
/// The shared diagonal's endpoints sit at indices `0` and `2` of [`Self::verts`]
/// and [`Self::corners`]. Each corner address `(face_index, corner_index)` indexes
/// into [`PolyMesh::faces`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarTriangleJoin {
    pub faces: [usize; 2],
    pub verts: [usize; 4],
    pub corners: [(usize, usize); 4],
}

/// Undirected edge -> incident faces as one flat table: entries `(higher vertex, face)` bucketed by
/// the edge's lower vertex. Same content as [`EdgeAdjacency::edge_faces`] without hashing.
struct EdgeFaceTable {
    ptr: Vec<u32>,
    entries: Vec<(u32, u32)>,
}

impl EdgeFaceTable {
    fn build(mesh: &PolyMesh) -> Self {
        let edges = || {
            mesh.faces.iter().enumerate().flat_map(|(fi, f)| {
                let n = f.verts.len();
                (0..n).filter_map(move |i| {
                    let (u, v) = (f.verts[i], f.verts[(i + 1) % n]);
                    (u != v).then(|| (u.min(v), u.max(v) as u32, fi as u32))
                })
            })
        };
        let nv = mesh.verts.len();
        let mut ptr = vec![0u32; nv + 1];
        for (lo, _, _) in edges() {
            ptr[lo + 1] += 1;
        }
        for i in 0..nv {
            ptr[i + 1] += ptr[i];
        }
        let mut fill = ptr.clone();
        let mut entries = vec![(0u32, 0u32); ptr[nv] as usize];
        for (lo, hi, fi) in edges() {
            entries[fill[lo] as usize] = (hi, fi);
            fill[lo] += 1;
        }
        // Ordering by `(higher vertex, face)` keeps each edge's faces in face order.
        for w in ptr.windows(2) {
            entries[w[0] as usize..w[1] as usize].sort_unstable();
        }
        Self { ptr, entries }
    }

    /// `(higher vertex, face)` entries of edge `(u, v)`, in face order.
    fn faces_of(&self, u: usize, v: usize) -> &[(u32, u32)] {
        let (lo, hi) = (u.min(v), u.max(v) as u32);
        let bucket = &self.entries[self.ptr[lo] as usize..self.ptr[lo + 1] as usize];
        let start = bucket.partition_point(|e| e.0 < hi);
        let len = bucket[start..].iter().take_while(|e| e.0 == hi).count();
        &bucket[start..start + len]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolyMesh {
    pub verts: Vec<Vec3>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub materials: Vec<Material>,
    #[serde(default)]
    pub smooth_angle_deg: Option<f64>,
    #[serde(default)]
    pub weighted_normals: bool,
    /// Per-part export pivot; `None` falls back to the scene's export default.
    #[serde(default)]
    pub pivot: Option<Pivot>,
    /// Optional explicit tangent-frame policy and named OBB decal projection frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_meta: Option<Box<MeshRenderMeta>>,
    #[serde(default)]
    pub surfaces: Vec<AnalyticSurface>,
    /// Number of bodies requested by multi-point placements or non-union patterns.
    /// This local lint hint is cleared when separate meshes are combined.
    #[serde(skip)]
    pub placement_count: usize,
    next_lineage: LineageId,
    /// Geometry fingerprint (see [`PolyMesh::geometry_fingerprint`]) of the state in which this
    /// mesh was last proven free of self-intersections. Any later edit of `verts` or of a face's
    /// vertex list changes the fingerprint and so voids the certificate automatically; it is
    /// never serialized.
    #[serde(skip)]
    si_cert: Option<u128>,
    /// Geometry fingerprint of the state in which this mesh was last proven a closed, consistently
    /// oriented 2-manifold (every edge used twice in opposite directions, one closed fan around every
    /// vertex, no face repeating a vertex). Lets [`crate::MeshInvariants::compute`] skip the edge
    /// and vertex-fan passes. Voided by any edit, like `si_cert`; never serialized.
    #[serde(skip)]
    manifold_cert: Option<u128>,
}

/// Two-lane multiply-rotate hasher for [`PolyMesh::geometry_fingerprint`] (deterministic,
/// platform-independent, no dependency). Not cryptographic: it guards against accidental reuse
/// of a certificate after an edit, not against adversarially crafted collisions.
pub(crate) struct GeomHasher {
    a: u64,
    b: u64,
}

impl GeomHasher {
    pub(crate) fn new() -> Self {
        Self { a: 0x243F_6A88_85A3_08D3, b: 0x1319_8A2E_0370_7344 }
    }

    #[inline]
    pub(crate) fn word(&mut self, x: u64) {
        self.a = (self.a.rotate_left(23) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.b = (self.b ^ x.rotate_left(31)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29);
    }

    pub(crate) fn finish(self) -> u128 {
        let fmix = |mut k: u64| {
            k ^= k >> 33;
            k = k.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            k ^= k >> 33;
            k = k.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            k ^ (k >> 33)
        };
        let (a, b) = (fmix(self.a ^ self.b.rotate_left(17)), fmix(self.b ^ self.a));
        (u128::from(a) << 64) | u128::from(b)
    }
}

impl Default for PolyMesh {
    fn default() -> Self {
        Self::new()
    }
}

/// Default auto-smooth dihedral threshold in degrees (keeps 45°/60°/90° hard edges crisp
/// while smoothly shading curved primitives, multi-segment bevels, and organic surfaces).
pub const DEFAULT_SMOOTH_ANGLE_DEG: f64 = 35.0;

impl PolyMesh {
    /// Feed every field to an operation-cache key. `false` when the mesh holds data too large to
    /// be worth hashing (embedded images). Lists all fields so a new one cannot be forgotten.
    pub(crate) fn hash_content(&self, key: &mut crate::op_cache::OpKeyBuilder) -> bool {
        let Self {
            verts,
            faces,
            materials,
            smooth_angle_deg,
            weighted_normals,
            pivot,
            render_meta,
            surfaces,
            placement_count,
            next_lineage,
            si_cert,
            manifold_cert,
        } = self;
        key.word(verts.len() as u64);
        for v in verts {
            key.word(v.x.to_bits());
            key.word(v.y.to_bits());
            key.word(v.z.to_bits());
        }
        key.word(faces.len() as u64);
        let mut last_tags: Option<&[Tag]> = None;
        for f in faces {
            let Face {
                verts,
                lineage,
                tags,
                op_id,
                mat_id,
                uvs,
                colors,
                surface,
            } = f;
            key.word(verts.len() as u64 | (uvs.len() as u64) << 20 | (colors.len() as u64) << 40);
            for &v in verts {
                key.word(v as u64);
            }
            key.word(*lineage);
            let op = key.op_id(*op_id);
            let same_tags = last_tags == Some(tags.as_slice());
            key.word(op | u64::from(*mat_id) << 32 | u64::from(same_tags) << 63);
            if !same_tags {
                key.word(tags.len() as u64);
                for t in tags {
                    key.text(t.as_str());
                }
                last_tags = Some(tags);
            }
            for [u, v] in uvs {
                key.word(u64::from(u.to_bits()) << 32 | u64::from(v.to_bits()));
            }
            for [r, g, b, a] in colors {
                key.word(u64::from(r.to_bits()) << 32 | u64::from(g.to_bits()));
                key.word(u64::from(b.to_bits()) << 32 | u64::from(a.to_bits()));
            }
            key.word(surface.map_or(u64::MAX, |s| u64::from(s.id) << 1 | u64::from(s.same_sense)));
        }
        key.debug(&(smooth_angle_deg, weighted_normals, pivot, render_meta));
        key.debug(&(placement_count, next_lineage, si_cert, manifold_cert));
        key.word(surfaces.len() as u64);
        for s in surfaces {
            s.hash_content(key);
        }
        if materials
            .iter()
            .any(|m| m.base_color_tex.is_some() || m.emissive_tex.is_some()) {
            return false;
        }
        key.debug(materials);
        true
    }

    /// Approximate heap size, to bound caches.
    pub(crate) fn heap_bytes(&self) -> usize {
        use std::mem::size_of;
        let per_face = |f: &Face| f.uvs.len() * size_of::<[f32; 2]>() + f.colors.len() * size_of::<[f32; 4]>();
        self.verts.len() * size_of::<Vec3>()
            + self.faces.len() * size_of::<Face>()
            + self.faces.iter().map(per_face).sum::<usize>()
            + self.surfaces.len() * size_of::<AnalyticSurface>()
            + self.materials.len() * size_of::<Material>()
    }

    /// Take over the certificates of `other`, which must have the same geometry.
    pub(crate) fn copy_certificates(&mut self, other: (Option<u128>, Option<u128>)) {
        (self.si_cert, self.manifold_cert) = other;
    }

    pub(crate) fn raw_certificates(&self) -> (Option<u128>, Option<u128>) {
        (self.si_cert, self.manifold_cert)
    }

    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            smooth_angle_deg: Some(DEFAULT_SMOOTH_ANGLE_DEG),
            weighted_normals: true,
            pivot: None,
            render_meta: None,
            surfaces: Vec::new(),
            placement_count: 1,
            next_lineage: 1,
            si_cert: None,
            manifold_cert: None,
        }
    }

    /// Per-face-range normal smoothing spans, non-empty only when heterogeneous parts were merged.
    #[inline]
    #[must_use]
    pub fn smooth_spans(&self) -> &[SmoothSpan] {
        self.render_meta
            .as_deref()
            .map_or(&[], |m| m.smooth_spans.as_slice())
    }

    /// True if any face in this mesh uses smooth shading (`smooth_angle_deg.is_some()`).
    #[inline]
    #[must_use]
    pub fn has_any_smooth(&self) -> bool {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            self.smooth_angle_deg.is_some()
        } else {
            spans.iter().any(|s| s.smooth_angle_deg.is_some())
        }
    }

    /// Return `(smooth_angle_deg, weighted_normals)` for face index `fi`.
    #[inline]
    #[must_use]
    pub fn face_smooth_policy(&self, fi: usize) -> (Option<f64>, bool) {
        let spans = self.smooth_spans();
        if spans.is_empty() {
            return (self.smooth_angle_deg, self.weighted_normals);
        }
        let idx = spans.partition_point(|s| s.face_end <= fi);
        spans
            .get(idx)
            .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                (s.smooth_angle_deg, s.weighted_normals)
            })
    }

    /// Replace any heterogeneous per-part smoothing spans (e.g. after remapping faces).
    pub fn set_smooth_spans(&mut self, spans: Vec<SmoothSpan>) {
        if spans.is_empty() {
            if let Some(meta) = self.render_meta.as_deref_mut() {
                meta.smooth_spans.clear();
            }
            return;
        }
        self.render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .smooth_spans = spans;
    }

    /// Explicit tangent-frame generation mode, if configured.
    #[inline]
    #[must_use]
    pub fn tangent_mode(&self) -> Option<TangentMode> {
        self.render_meta.as_ref().and_then(|m| m.tangent_mode)
    }

    /// Set or clear the explicit tangent-frame generation mode.
    pub fn set_tangent_mode(&mut self, mode: Option<TangentMode>) {
        match mode {
            Some(tm) => {
                self.render_meta
                    .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
                    .tangent_mode = Some(tm);
            }
            None => {
                if let Some(ref mut meta) = self.render_meta {
                    meta.tangent_mode = None;
                    if meta.decal_anchors.is_empty() {
                        self.render_meta = None;
                    }
                }
            }
        }
    }

    /// Attached oriented bounding-box (OBB) decal projection frames.
    #[inline]
    #[must_use]
    pub fn decal_anchors(&self) -> &[DecalAnchor] {
        self.render_meta
            .as_ref()
            .map_or(&[], |m| m.decal_anchors.as_slice())
    }

    /// Infer a revolution `(origin, axis)` from this mesh's active analytic quadric surfaces
    /// (falling back to `(aabb.center(), +Z)` when no revolved surface is tagged).
    #[must_use]
    pub fn infer_radial_axis(&self) -> (Vec3, Vec3) {
        for f in &self.faces {
            if let Some(sr) = f.surface {
                if let Some(&surf) = self.surfaces.get(sr.id as usize) {
                    match surf {
                        AnalyticSurface::Cylinder { origin, axis, .. }
                        | AnalyticSurface::Cone { origin, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (origin, axis.normalized());
                            }
                        }
                        AnalyticSurface::Torus { center, axis, .. } => {
                            if axis.len_sq() > 1e-12 {
                                return (center, axis.normalized());
                            }
                        }
                        AnalyticSurface::Plane { .. } | AnalyticSurface::Sphere { .. } => {}
                    }
                }
            }
        }
        let c = if self.verts.is_empty() {
            Vec3::ZERO
        } else {
            self.aabb().center()
        };
        (c, Vec3::Z)
    }

    /// Attach or replace a named [`DecalAnchor`] on this mesh.
    pub fn add_decal_anchor(&mut self, anchor: DecalAnchor) {
        let anchors = &mut self
            .render_meta
            .get_or_insert_with(|| Box::new(MeshRenderMeta::default()))
            .decal_anchors;
        if let Some(existing) = anchors.iter_mut().find(|a| a.name == anchor.name) {
            *existing = anchor;
        } else {
            anchors.push(anchor);
        }
    }

    /// Plan deterministic, disjoint, angle-limited joins of adjacent selected triangles into
    /// convex quads without mutating this mesh.
    ///
    /// Two selected triangles sharing a manifold edge are eligible when they have the same
    /// `mat_id`, compatible corner UVs across the shared edge (both empty or matching within
    /// `1e-6`), opposite directed edge winding, a convex quad boundary, and a dihedral angle
    /// strictly less than `max_angle_rad`.
    ///
    /// # Errors
    /// Returns an error if `max_angle_rad` is negative or non-finite, or if any face index in
    /// `faces` is out of range.
    pub fn planar_triangle_joins(
        &self,
        faces: &[usize],
        max_angle_rad: f64,
    ) -> Result<Vec<PlanarTriangleJoin>, String> {
        if !max_angle_rad.is_finite() || max_angle_rad < 0.0 {
            return Err(format!(
                "planar_triangle_joins: max_angle_rad must be finite and >= 0 (got {max_angle_rad})"
            ));
        }
        let nf = self.faces.len();
        let mut selected = vec![false; nf];
        for &fi in faces {
            if fi >= nf {
                return Err(format!(
                    "planar_triangle_joins: face index {fi} out of range (mesh has {nf} faces)"
                ));
            }
            selected[fi] = true;
        }
        if max_angle_rad == 0.0 || faces.len() < 2 {
            return Ok(Vec::new());
        }

        let adj = self.build_adjacency();
        let mut candidates: Vec<(f64, PlanarTriangleJoin)> = Vec::new();
        for inc in adj.edge_faces.values() {
            if inc.len() != 2 {
                continue;
            }
            let (f0, f1) = if inc[0] < inc[1] {
                (inc[0], inc[1])
            } else {
                (inc[1], inc[0])
            };
            if !selected[f0] || !selected[f1] {
                continue;
            }
            let face0 = &self.faces[f0];
            let face1 = &self.faces[f1];
            if face0.verts.len() != 3 || face1.verts.len() != 3 || face0.mat_id != face1.mat_id {
                continue;
            }
            let t0 = [face0.verts[0], face0.verts[1], face0.verts[2]];
            let t1 = [face1.verts[0], face1.verts[1], face1.verts[2]];
            if t0.iter().chain(&t1).any(|&vi| vi >= self.verts.len()) {
                continue;
            }
            let uv_buf: Option<[[f32; 2]; 6]> = match (face0.uvs.len(), face1.uvs.len()) {
                (0, 0) => None,
                (3, 3) => Some([
                    face0.uvs[0],
                    face0.uvs[1],
                    face0.uvs[2],
                    face1.uvs[0],
                    face1.uvs[1],
                    face1.uvs[2],
                ]),
                _ => continue,
            };
            let Some((qv, qc)) = crate::import::merge_glb_quad_tris(
                &self.verts,
                uv_buf.as_ref().map(|b| b.as_slice()),
                t0,
                [0, 1, 2],
                t1,
                [3, 4, 5],
            ) else {
                continue;
            };
            let n0 = (self.verts[t0[1]] - self.verts[t0[0]])
                .cross(self.verts[t0[2]] - self.verts[t0[0]])
                .normalized();
            let n1 = (self.verts[t1[1]] - self.verts[t1[0]])
                .cross(self.verts[t1[2]] - self.verts[t1[0]])
                .normalized();
            let angle = n0.dot(n1).clamp(-1.0, 1.0).acos();
            if !angle.is_finite() || angle >= max_angle_rad {
                continue;
            }
            let corners = qc.map(|idx| if idx < 3 { (f0, idx) } else { (f1, idx - 3) });
            candidates.push((
                angle,
                PlanarTriangleJoin {
                    faces: [f0, f1],
                    verts: qv,
                    corners,
                },
            ));
        }

        candidates.sort_shared_by(|(a0, p0), (a1, p1)| {
            a0.total_cmp(a1)
                .then_with(|| p0.faces.cmp(&p1.faces))
                .then_with(|| p0.verts.cmp(&p1.verts))
        });

        let mut used = vec![false; nf];
        let mut plans = Vec::new();
        for (_, plan) in candidates {
            let [f0, f1] = plan.faces;
            if used[f0] || used[f1] {
                continue;
            }
            used[f0] = true;
            used[f1] = true;
            plans.push(plan);
        }
        Ok(plans)
    }

    /// 128-bit fingerprint of everything the self-intersection check reads: vertex positions
    /// (exact bits) and every face's vertex list in order. O(V + corners), no allocation.
    pub fn geometry_fingerprint(&self) -> u128 {
        let mut h = GeomHasher::new();
        h.word(self.verts.len() as u64);
        for v in &self.verts {
            h.word(v.x.to_bits());
            h.word(v.y.to_bits());
            h.word(v.z.to_bits());
        }
        h.word(self.faces.len() as u64);
        for f in &self.faces {
            h.word(f.verts.len() as u64 | 1 << 63);
            for &vi in &f.verts {
                h.word(vi as u64);
            }
        }
        h.finish()
    }

    /// True if this exact geometry was proven free of self-intersections (by the full check or
    /// incrementally by a boolean from a certified operand). Costs one fingerprint pass.
    pub fn self_intersection_certified(&self) -> bool {
        self.si_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// True if this exact geometry was proven a closed, consistently oriented 2-manifold without
    /// pinched vertices (see `manifold_cert`). Costs one fingerprint pass.
    pub fn manifold_certified(&self) -> bool {
        self.manifold_cert.is_some_and(|c| c == self.geometry_fingerprint())
    }

    /// `(self_intersection_certified(), manifold_certified())` for one fingerprint pass.
    pub(crate) fn certificates(&self) -> (bool, bool) {
        if self.si_cert.is_none() && self.manifold_cert.is_none() {
            return (false, false);
        }
        let fp = self.geometry_fingerprint();
        (self.si_cert == Some(fp), self.manifold_cert == Some(fp))
    }

    /// Record the certificates just proven for the current geometry (one fingerprint pass); only
    /// the checks that prove them call this. A `false` leaves that certificate as it was: a stale
    /// one never matches the fingerprint.
    #[doc(hidden)]
    pub fn add_certificates(&mut self, self_intersection_free: bool, manifold: bool) {
        if !self_intersection_free && !manifold {
            return;
        }
        let fp = self.geometry_fingerprint();
        if self_intersection_free {
            self.si_cert = Some(fp);
        }
        if manifold {
            self.manifold_cert = Some(fp);
        }
    }

    /// True if no face lists a vertex twice (from face `from` on). With an edge-manifold,
    /// pinch-free proof this rules out the one case the boolean proofs and
    /// [`crate::MeshInvariants::compute`] judge differently: a face using an edge twice.
    pub(crate) fn faces_have_distinct_verts(&self, from: usize) -> bool {
        self.faces[from.min(self.faces.len())..].iter().all(|f| {
            let v = &f.verts;
            match v.len() {
                0..=2 => false,
                3 => v[0] != v[1] && v[1] != v[2] && v[0] != v[2],
                n => (1..n).all(|i| !v[..i].contains(&v[i])),
            }
        })
    }

    /// Append an exact [`AnalyticSurface`] entry to this mesh's surface table and return its ID.
    #[inline]
    pub fn add_surface(&mut self, surf: AnalyticSurface) -> u32 {
        let id = self.surfaces.len() as u32;
        self.surfaces.push(surf);
        id
    }

    /// Clear all analytic surface metadata (e.g. after nonlinear deformation or remeshing).
    pub fn clear_surfaces(&mut self) {
        self.surfaces.clear();
        for f in &mut self.faces {
            f.surface = None;
        }
    }

    /// Compute per-face-corner shading normals in flat contiguous buffers `(normals, face_offsets)`
    /// where face `fi`'s corner normals occupy `&normals[face_offsets[fi]..face_offsets[fi + 1]]`.
    pub fn compute_corner_normals_flat(&self) -> (Vec<Vec3>, Vec<usize>) {
        let nf = self.faces.len();
        let mut face_offsets: Vec<usize> = Vec::with_capacity(nf + 1);
        let mut total_corners = 0usize;
        face_offsets.push(0);
        for f in &self.faces {
            total_corners += f.verts.len();
            face_offsets.push(total_corners);
        }

        let face_n: Vec<Vec3> = (0..nf).map(|fi| self.face_normal(fi)).collect();
        let any_degen = face_n.iter().any(|n| n.len_sq() <= 1e-18);

        let spans = self.smooth_spans();
        if !self.has_any_smooth() && !any_degen {
            let mut flat = Vec::with_capacity(total_corners);
            for (fi, f) in self.faces.iter().enumerate() {
                let n = face_n[fi];
                for _ in 0..f.verts.len() {
                    flat.push(n);
                }
            }
            return (flat, face_offsets);
        }

        let has_spans = !spans.is_empty();
        let (face_cos_thresh, face_weighted, face_span_id, any_weighted, any_smooth): (
            Vec<Option<f64>>,
            Vec<bool>,
            Vec<usize>,
            bool,
            bool,
        ) = if has_spans {
            let mut f_ct = Vec::with_capacity(nf);
            let mut f_wt = Vec::with_capacity(nf);
            let mut f_sid = Vec::with_capacity(nf);
            let mut any_w = false;
            let mut any_s = false;
            let mut si = 0usize;
            for fi in 0..nf {
                while si < spans.len() && fi >= spans[si].face_end {
                    si += 1;
                }
                let (ang, wt) = spans
                    .get(si)
                    .map_or((self.smooth_angle_deg, self.weighted_normals), |s| {
                        (s.smooth_angle_deg, s.weighted_normals)
                    });
                let ct = ang.map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
                if ct.is_some() {
                    any_s = true;
                    if wt {
                        any_w = true;
                    }
                }
                f_ct.push(ct);
                f_wt.push(wt);
                f_sid.push(si);
            }
            (f_ct, f_wt, f_sid, any_w, any_s)
        } else {
            let ct = self
                .smooth_angle_deg
                .map(|deg| deg.clamp(0.0, 180.0).to_radians().cos());
            let wt = self.weighted_normals;
            (
                vec![ct; nf],
                vec![wt; nf],
                vec![0usize; nf],
                wt && ct.is_some(),
                ct.is_some(),
            )
        };

        let raw_area: Vec<f64> = if any_weighted || any_degen {
            (0..nf).map(|fi| self.face_area(fi).max(1e-12)).collect()
        } else {
            vec![1.0; nf]
        };
        let is_bevel_face: Vec<bool> = if any_weighted {
            self.faces
                .iter()
                .map(|f| f.has_tag("bevel") || f.has_tag("bevel_corner"))
                .collect()
        } else {
            vec![false; nf]
        };

        // Group edge-connected coplanar faces (`dihedral < ~0.08°`) with matching bevel-ness and
        // smoothing span so boolean triangulation into uneven sliver triangles never skews planar
        // CAD shading normals.
        let (face_eff_n, face_eff_area): (Vec<Vec3>, Vec<f64>) =
            if any_weighted && any_smooth && nf > 0 {
                let edges = EdgeFaceTable::build(self);
                let mut cid = vec![usize::MAX; nf];
                let mut c_area: Vec<f64> = Vec::new();
                let mut c_nrm: Vec<Vec3> = Vec::new();
                let mut queue: Vec<usize> = Vec::new();
                for seed in 0..nf {
                    if cid[seed] != usize::MAX {
                        continue;
                    }
                    let id = c_area.len();
                    cid[seed] = id;
                    let n_seed = face_n[seed];
                    if !face_weighted[seed]
                        || face_cos_thresh[seed].is_none()
                        || n_seed.len_sq() <= 1e-18
                    {
                        c_area.push(raw_area[seed]);
                        c_nrm.push(if n_seed.len_sq() <= 1e-18 {
                            Vec3::ZERO
                        } else {
                            n_seed
                        });
                        continue;
                    }
                    let bev_seed = is_bevel_face[seed];
                    let sid_seed = face_span_id[seed];
                    let mut sum_a = 0.0;
                    let mut sum_n = Vec3::ZERO;
                    queue.clear();
                    queue.push(seed);
                    while let Some(cur) = queue.pop() {
                        let a = raw_area[cur];
                        sum_a += a;
                        sum_n += face_n[cur] * a;
                        let verts = &self.faces[cur].verts;
                        let m = verts.len();
                        for i in 0..m {
                            for &(_, nb) in edges.faces_of(verts[i], verts[(i + 1) % m]) {
                                let nb = nb as usize;
                                if cid[nb] == usize::MAX
                                    && face_span_id[nb] == sid_seed
                                    && is_bevel_face[nb] == bev_seed
                                    && face_n[nb].len_sq() > 1e-18
                                    && n_seed.dot(face_n[nb]) >= 1.0 - 1e-6
                                {
                                    cid[nb] = id;
                                    queue.push(nb);
                                }
                            }
                        }
                    }
                    c_area.push(sum_a.max(1e-12));
                    c_nrm.push(if sum_n.len_sq() > 1e-18 {
                        sum_n.normalized()
                    } else {
                        n_seed
                    });
                }
                let eff_n = (0..nf).map(|fi| c_nrm[cid[fi]]).collect();
                let eff_a = (0..nf).map(|fi| c_area[cid[fi]]).collect();
                (eff_n, eff_a)
            } else {
                (face_n, raw_area.clone())
            };

        // Flat CSR vertex -> incident `(face_idx, global_corner_idx)` table (2 allocations vs V Vecs).
        let nv = self.verts.len();
        let mut v_ptr = vec![0u32; nv + 1];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < nv {
                    v_ptr[vi + 1] += 1;
                }
            }
        }
        for i in 0..nv {
            v_ptr[i + 1] += v_ptr[i];
        }
        let mut v_fill = v_ptr.clone();
        let mut v_inc: Vec<(u32, u32)> = vec![(0, 0); v_ptr[nv] as usize];
        for (fi, f) in self.faces.iter().enumerate() {
            let base = face_offsets[fi];
            for (ci, &vi) in f.verts.iter().enumerate() {
                if vi < nv {
                    let slot = v_fill[vi] as usize;
                    v_inc[slot] = (fi as u32, (base + ci) as u32);
                    v_fill[vi] += 1;
                }
            }
        }

        // Precompute `(area * opening_angle) * face_eff_n` once per corner instead of `valence` times!
        let mut corner_weighted_n = vec![Vec3::ZERO; total_corners];
        let mut fn_valid = vec![false; nf];
        for (fi, f) in self.faces.iter().enumerate() {
            let fn0 = face_eff_n[fi];
            if fn0.len_sq() <= 1e-18 {
                continue;
            }
            fn_valid[fi] = true;
            if face_cos_thresh[fi].is_some() {
                let base = face_offsets[fi];
                let k = f.verts.len();
                let w_base = if face_weighted[fi] {
                    face_eff_area[fi]
                } else {
                    1.0
                };
                for ci in 0..k {
                    let mut w = w_base;
                    if k >= 3 {
                        let p = self.verts[f.verts[ci]];
                        let prev = self.verts[f.verts[(ci + k - 1) % k]];
                        let next = self.verts[f.verts[(ci + 1) % k]];
                        let e1 = (prev - p).normalized();
                        let e2 = (next - p).normalized();
                        let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
                        w *= ang;
                    }
                    corner_weighted_n[base + ci] = fn0 * w;
                }
            }
        }

        let incident_fallback = |vi: usize| -> Vec3 {
            let mut acc = Vec3::ZERO;
            if vi < nv {
                for &(nfi_u32, _) in &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize] {
                    let nfi = nfi_u32 as usize;
                    if fn_valid[nfi] {
                        acc += face_eff_n[nfi] * raw_area[nfi];
                    }
                }
            }
            acc
        };

        let mut flat = Vec::with_capacity(total_corners);
        for (fi, f) in self.faces.iter().enumerate() {
            let fn0 = face_eff_n[fi];
            let fn0_valid = fn_valid[fi];
            let ct_opt = face_cos_thresh[fi];
            let wt_here = face_weighted[fi];
            let sid_here = face_span_id[fi];
            for &vi in &f.verts {
                let mut acc = Vec3::ZERO;
                if let Some(ct) = ct_opt {
                    let thresh = ct - 1e-6;
                    if fn0_valid && vi < nv {
                        let inc = &v_inc[v_ptr[vi] as usize..v_ptr[vi + 1] as usize];
                        let (mut max_primary_area, mut max_any_area) = (0.0f64, 0.0f64);
                        if wt_here {
                            for &(nfi_u32, _) in inc {
                                let nfi = nfi_u32 as usize;
                                if fn_valid[nfi]
                                    && (!has_spans || face_span_id[nfi] == sid_here)
                                    && fn0.dot(face_eff_n[nfi]) >= thresh
                                {
                                    let a = face_eff_area[nfi];
                                    max_any_area = max_any_area.max(a);
                                    if !is_bevel_face[nfi] {
                                        max_primary_area = max_primary_area.max(a);
                                    }
                                }
                            }
                        }
                        for &(nfi_u32, ngci_u32) in inc {
                            let nfi = nfi_u32 as usize;
                            if fn_valid[nfi]
                                && (!has_spans || face_span_id[nfi] == sid_here)
                                && fn0.dot(face_eff_n[nfi]) >= thresh
                            {
                                if wt_here {
                                    // G1 fillet-rail & dominant CAD plane normal locking:
                                    // Primary (non-bevel) CAD planes never absorb chord error from
                                    // `bevel` strips or micro-chamfers >= 16x smaller in coplanar area,
                                    // while adjacent fillet rail corners snap cleanly to the primary plane.
                                    if max_primary_area > 0.0 {
                                        if is_bevel_face[nfi]
                                            || face_eff_area[nfi] * 16.0 < max_primary_area
                                        {
                                            continue;
                                        }
                                    } else if face_eff_area[nfi] * 16.0 < max_any_area {
                                        continue;
                                    }
                                }
                                acc += corner_weighted_n[ngci_u32 as usize];
                            }
                        }
                    }
                } else if fn0_valid {
                    acc = fn0;
                }

                let n = if acc.len_sq() > 1e-18 {
                    acc.normalized()
                } else if fn0_valid {
                    fn0.normalized()
                } else {
                    // Degenerate/collinear sliver face: inherit unit normal from incident valid faces
                    let fb = incident_fallback(vi);
                    if fb.len_sq() > 1e-18 {
                        fb.normalized()
                    } else {
                        let mut face_fb = Vec3::ZERO;
                        for &ovi in &f.verts {
                            face_fb += incident_fallback(ovi);
                        }
                        if face_fb.len_sq() > 1e-18 {
                            face_fb.normalized()
                        } else {
                            Vec3::Z
                        }
                    }
                };
                flat.push(n);
            }
        }
        (flat, face_offsets)
    }

    /// Compute per-face-corner shading normals respecting `smooth_angle_deg` and `weighted_normals`.
    /// When `smooth_angle_deg` is `None`, returns flat face normals with guaranteed unit-length
    /// fallback from incident non-degenerate faces on collinear/micro-sliver faces.
    pub fn compute_corner_normals(&self) -> Vec<Vec<Vec3>> {
        let (flat, offsets) = self.compute_corner_normals_flat();
        (0..self.faces.len())
            .map(|fi| flat[offsets[fi]..offsets[fi + 1]].to_vec())
            .collect()
    }

    /// Triangulate face `fi` returning local corner index triples `[ci0, ci1, ci2]` into `faces[fi].verts`
    /// with zero heap allocations for triangles and quads and zero HashMaps for n-gons.
    pub fn triangulate_face_corners(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([0, 1, 2]);
            return out;
        }
        if n == 4 {
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let normal = self.face_normal(fi);
            let split02_ok = (v1 - v0).cross(v2 - v0).dot(normal) >= 0.0
                && (v2 - v0).cross(v3 - v0).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([0, 1, 2]);
                out.push([0, 2, 3]);
            } else {
                out.push([1, 2, 3]);
                out.push([1, 3, 0]);
            }
            return out;
        }
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];
        let mut pts2d: SmallVec<[(f64, f64); 16]> = SmallVec::with_capacity(n);
        for &vi in fv {
            let d = self.verts[vi] - origin;
            pts2d.push((d.dot(u_axis), d.dot(v_axis)));
        }
        let mut poly: SmallVec<[usize; 16]> = (0..n).collect();
        let mut guard = n * n + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = pts2d[prev];
                let b = pts2d[curr];
                let c = pts2d[next];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let (v_prev, v_curr, v_next) = (fv[prev], fv[curr], fv[next]);
                let mut any_inside = false;
                for &cj in &poly[..m] {
                    let vj = fv[cj];
                    if vj == v_prev || vj == v_curr || vj == v_next {
                        continue;
                    }
                    if point_in_tri_2d(pts2d[cj], a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    /// Register a PBR material on this mesh (deduplicating by name/params) and return its material slot index.
    pub fn add_material(&mut self, mat: Material) -> u16 {
        if let Some(pos) = self.materials.iter().position(|m| m == &mat) {
            return pos as u16;
        }
        let idx = self.materials.len() as u16;
        self.materials.push(mat);
        idx
    }

    /// Assign a PBR material to faces matching `selector`.
    pub fn assign_material_selector(
        &mut self,
        mat: Material,
        selector: &crate::selector::FaceSelector,
    ) {
        let is_all = matches!(selector, crate::selector::FaceSelector::All);
        if !is_all && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let selected = selector.select(self);
        let id = self.add_material(mat);
        for fi in selected {
            self.faces[fi].mat_id = id;
        }
    }

    /// Assign a PBR material to all faces, or only faces matching `tag_filter`
    /// (parsed as a [`crate::selector::FaceSelector`] so semantic selectors like `"sides"`,
    /// `"all"`, `"top"`, `"z>0"`, as well as arbitrary face tags, all work uniformly).
    pub fn assign_material(&mut self, mat: Material, tag_filter: Option<&str>) {
        if let Some(filter) = tag_filter {
            if let Ok(sel) = crate::selector::FaceSelector::parse_simple(filter) {
                self.assign_material_selector(mat, &sel);
                return;
            }
        }
        // Ensure slot 0 exists if we're assigning a subset of faces so untagged faces keep default
        if tag_filter.is_some() && self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        let id = self.add_material(mat);
        for f in &mut self.faces {
            if tag_filter.is_none_or(|t| f.has_tag(t)) {
                f.mat_id = id;
            }
        }
    }

    pub fn alloc_lineage(&mut self) -> LineageId {
        let id = self.next_lineage;
        self.next_lineage += 1;
        id
    }

    pub fn add_vert(&mut self, p: Vec3) -> usize {
        let idx = self.verts.len();
        self.verts.push(p);
        idx
    }

    pub fn add_face(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        tag: Option<&str>,
    ) -> usize {
        let lid = self.alloc_lineage();
        let mut f = Face::new(verts, lid, op_id);
        if let Some(t) = tag {
            f.add_tag(t);
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn add_face_with_tags(
        &mut self,
        verts: impl Into<SmallVec<[usize; 4]>>,
        op_id: u32,
        lineage: Option<LineageId>,
        tags: &[Tag],
    ) -> usize {
        let lid = lineage.unwrap_or_else(|| self.alloc_lineage());
        let mut f = Face::new(verts, lid, op_id);
        for t in tags {
            f.add_tag(t.clone());
        }
        let idx = self.faces.len();
        self.faces.push(f);
        idx
    }

    pub fn tag_all_faces(&mut self, tag: &str) {
        let tag = Tag::from(tag);
        for f in &mut self.faces {
            f.add_tag(&tag);
        }
    }

    pub fn aabb(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for &v in &self.verts {
            bb.include(v);
        }
        bb
    }

    /// Origin-shifted Newell's method for translation-invariant, robust polygon normal.
    pub fn face_normal(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        if n < 3 {
            return Vec3::ZERO;
        }
        let origin = self.verts[fv[0]];
        if n == 3 {
            let e1 = self.verts[fv[1]] - origin;
            let e2 = self.verts[fv[2]] - origin;
            return e1.cross(e2).normalized();
        }
        let mut norm = Vec3::ZERO;
        for i in 0..n {
            let a = self.verts[fv[i]] - origin;
            let b = self.verts[fv[(i + 1) % n]] - origin;
            norm.x += (a.y - b.y) * (a.z + b.z);
            norm.y += (a.z - b.z) * (a.x + b.x);
            norm.z += (a.x - b.x) * (a.y + b.y);
        }
        norm.normalized()
    }

    pub fn face_area(&self, fi: usize) -> f64 {
        let fv = &self.faces[fi].verts;
        if fv.len() < 3 {
            return 0.0;
        }
        let mut area_vec = Vec3::ZERO;
        let v0 = self.verts[fv[0]];
        for i in 1..(fv.len() - 1) {
            let e1 = self.verts[fv[i]] - v0;
            let e2 = self.verts[fv[i + 1]] - v0;
            area_vec += e1.cross(e2);
        }
        0.5 * area_vec.len()
    }

    pub fn face_centroid(&self, fi: usize) -> Vec3 {
        let fv = &self.faces[fi].verts;
        if fv.is_empty() {
            return Vec3::ZERO;
        }
        let mut sum = Vec3::ZERO;
        for &vi in fv {
            sum += self.verts[vi];
        }
        sum / (fv.len() as f64)
    }

    pub fn build_adjacency(&self) -> EdgeAdjacency {
        let mut edge_faces: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
        let mut directed_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u == v {
                    continue;
                }
                edge_faces.entry(edge_key(u, v)).or_default().push(fi);
                *directed_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        EdgeAdjacency {
            edge_faces,
            directed_counts,
        }
    }

    /// Dihedral angle (in radians, 0 = coplanar, pi/2 = 90deg corner) between two incident faces.
    pub fn dihedral_angle(&self, f0: usize, f1: usize) -> f64 {
        let n0 = self.face_normal(f0);
        let n1 = self.face_normal(f1);
        let d = n0.dot(n1).clamp(-1.0, 1.0);
        d.acos()
    }

    /// Triangulate a single face using fan (for convex) or ear-clipping (for concave n-gons).
    pub fn triangulate_face(&self, fi: usize) -> SmallVec<[[usize; 3]; 2]> {
        let fv = &self.faces[fi].verts;
        let n = fv.len();
        let mut out = SmallVec::new();
        if n < 3 {
            return out;
        }
        if n == 3 {
            out.push([fv[0], fv[1], fv[2]]);
            return out;
        }
        if n == 4 {
            // For concave quads, only one diagonal stays inside the face; check signed triangle
            // orientations against the Newell face normal before choosing the shorter diagonal.
            let v0 = self.verts[fv[0]];
            let v1 = self.verts[fv[1]];
            let v2 = self.verts[fv[2]];
            let v3 = self.verts[fv[3]];
            let normal = self.face_normal(fi);
            let split02_ok = (v1 - v0).cross(v2 - v0).dot(normal) >= 0.0
                && (v2 - v0).cross(v3 - v0).dot(normal) >= 0.0;
            let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
            let use_02 = match (split02_ok, split13_ok) {
                (true, false) => true,
                (false, true) => false,
                _ => (v0 - v2).len_sq() <= (v1 - v3).len_sq(),
            };
            if use_02 {
                out.push([fv[0], fv[1], fv[2]]);
                out.push([fv[0], fv[2], fv[3]]);
            } else {
                out.push([fv[1], fv[2], fv[3]]);
                out.push([fv[1], fv[3], fv[0]]);
            }
            return out;
        }

        // General ear-clipping projected onto face normal plane
        let normal = self.face_normal(fi);
        if normal.len_sq() < 1e-18 {
            return out;
        }
        let u_axis = if normal.x.abs() < 0.9 {
            normal.cross(Vec3::X).normalized()
        } else {
            normal.cross(Vec3::Y).normalized()
        };
        let v_axis = normal.cross(u_axis).normalized();
        let origin = self.verts[fv[0]];

        let proj = |vi: usize| -> (f64, f64) {
            let d = self.verts[vi] - origin;
            (d.dot(u_axis), d.dot(v_axis))
        };

        let mut poly: Vec<usize> = fv.iter().copied().collect();
        let mut guard = poly.len() * poly.len() + 10;
        while poly.len() > 3 && guard > 0 {
            guard -= 1;
            let m = poly.len();
            let mut clipped = false;
            for i in 0..m {
                let prev = poly[(i + m - 1) % m];
                let curr = poly[i];
                let next = poly[(i + 1) % m];
                let a = proj(prev);
                let b = proj(curr);
                let c = proj(next);
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross <= 1e-12 {
                    continue;
                }
                let mut any_inside = false;
                for &vj in &poly[..m] {
                    if vj == prev || vj == curr || vj == next {
                        continue;
                    }
                    if point_in_tri_2d(proj(vj), a, b, c) {
                        any_inside = true;
                        break;
                    }
                }
                if !any_inside {
                    out.push([prev, curr, next]);
                    poly.remove(i);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                // Fallback fan if polygon is slightly non-planar
                for i in 1..(poly.len() - 1) {
                    out.push([poly[0], poly[i], poly[i + 1]]);
                }
                poly.clear();
                break;
            }
        }
        if poly.len() == 3 {
            out.push([poly[0], poly[1], poly[2]]);
        }
        out
    }

    pub fn triangulated(&self) -> PolyMesh {
        let mut out = PolyMesh::new();
        out.verts = self.verts.clone();
        out.materials = self.materials.clone();
        out.smooth_angle_deg = self.smooth_angle_deg;
        out.weighted_normals = self.weighted_normals;
        out.pivot = self.pivot;
        out.render_meta = self.render_meta.clone();
        out.surfaces = self.surfaces.clone();
        out.next_lineage = self.next_lineage;
        let has_spans = !self.smooth_spans().is_empty();
        let mut new_spans: Vec<SmoothSpan> = Vec::new();
        for (fi, f) in self.faces.iter().enumerate() {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_colors = f.colors.len() == f.verts.len();
            if has_uvs || has_colors {
                for [ca, cb, cc] in self.triangulate_face_corners(fi) {
                    let tri = [f.verts[ca], f.verts[cb], f.verts[cc]];
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    if has_uvs {
                        nf.uvs = vec![f.uvs[ca], f.uvs[cb], f.uvs[cc]];
                    }
                    if has_colors {
                        nf.colors = vec![f.colors[ca], f.colors[cb], f.colors[cc]];
                    }
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            } else {
                for tri in self.triangulate_face(fi) {
                    let mut nf = Face::new(SmallVec::from_slice(&tri), f.lineage, f.op_id);
                    nf.tags = f.tags.clone();
                    nf.mat_id = f.mat_id;
                    nf.surface = f.surface;
                    out.faces.push(nf);
                }
            }
            if has_spans && !out.faces.is_empty() {
                let (ang, wt) = self.face_smooth_policy(fi);
                let end = out.faces.len();
                if let Some(last) = new_spans.last_mut() {
                    if SmoothSpan::same_policy((last.smooth_angle_deg, last.weighted_normals), (ang, wt)) {
                        last.face_end = end;
                    } else {
                        new_spans.push(SmoothSpan {
                            face_end: end,
                            smooth_angle_deg: ang,
                            weighted_normals: wt,
                        });
                    }
                } else {
                    new_spans.push(SmoothSpan {
                        face_end: end,
                        smooth_angle_deg: ang,
                        weighted_normals: wt,
                    });
                }
            }
        }
        if has_spans {
            out.set_smooth_spans(new_spans);
        }
        out
    }

    pub fn translate(&mut self, delta: Vec3) {
        let had_mf = self.manifold_certified();
        for v in &mut self.verts {
            *v += delta;
        }
        for s in &mut self.surfaces {
            *s = s.translated(delta);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin + delta,
                    axis,
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.translated(delta);
            }
        }
        if had_mf && self.verts.iter().all(|v| v.is_finite()) {
            self.add_certificates(false, true);
        }
    }

    pub fn scale(&mut self, s: Vec3) {
        for v in &mut self.verts {
            v.x *= s.x;
            v.y *= s.y;
            v.z *= s.z;
        }
        if !self.surfaces.is_empty() {
            let mut valid = Vec::with_capacity(self.surfaces.len());
            for surf in &mut self.surfaces {
                if let Some(next) = surf.scaled(s) {
                    *surf = next;
                    valid.push(true);
                } else {
                    valid.push(false);
                }
            }
            if valid.iter().any(|&ok| !ok) {
                for f in &mut self.faces {
                    if let Some(sr) = f.surface {
                        if !valid.get(sr.id as usize).copied().unwrap_or(false) {
                            f.surface = None;
                        }
                    }
                }
            }
        }
        // Flip vertex winding if odd number of negative scale axes. Note: `AnalyticSurface::scaled`
        // preserves outward canonical normals across reflections, so `SurfaceRef::same_sense` stays
        // unchanged when reversing vertex order here.
        if s.x * s.y * s.z < 0.0 {
            for f in &mut self.faces {
                f.verts.reverse();
                if f.uvs.len() == f.verts.len() {
                    f.uvs.reverse();
                }
                if f.colors.len() == f.verts.len() {
                    f.colors.reverse();
                }
            }
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let scaled_orig = Vec3::new(origin.x * s.x, origin.y * s.y, origin.z * s.z);
                let scaled_axis = Vec3::new(axis.x * s.x, axis.y * s.y, axis.z * s.z);
                if scaled_axis.len_sq() > 1e-18 {
                    meta.tangent_mode = Some(TangentMode::Radial {
                        origin: scaled_orig,
                        axis: scaled_axis.normalized(),
                    });
                }
            }
            for a in &mut meta.decal_anchors {
                *a = a.scaled(s);
            }
        }
    }

    pub fn rotate_deg(&mut self, rx: f64, ry: f64, rz: f64) {
        let had_mf = self.manifold_certified();
        let m = Vec3::euler_xyz_deg_matrix(rx, ry, rz);
        for v in &mut self.verts {
            *v = v.mul_mat3(&m);
        }
        for s in &mut self.surfaces {
            *s = s.rotated_mat3(&m);
        }
        if let Some(ref mut meta) = self.render_meta {
            if let Some(TangentMode::Radial { origin, axis }) = meta.tangent_mode {
                let rot_ax = axis.mul_mat3(&m);
                meta.tangent_mode = Some(TangentMode::Radial {
                    origin: origin.mul_mat3(&m),
                    axis: if rot_ax.len_sq() > 1e-18 {
                        rot_ax.normalized()
                    } else {
                        axis
                    },
                });
            }
            for a in &mut meta.decal_anchors {
                *a = a.rotated_mat3(&m);
            }
        }
        if had_mf && self.verts.iter().all(|v| v.is_finite()) {
            self.add_certificates(false, true);
        }
    }

    pub fn flip_winding(&mut self) {
        for f in &mut self.faces {
            f.verts.reverse();
            if f.uvs.len() == f.verts.len() {
                f.uvs.reverse();
            }
            if f.colors.len() == f.verts.len() {
                f.colors.reverse();
            }
            if let Some(sr) = f.surface {
                f.surface = Some(sr.flipped());
            }
        }
    }

    pub fn signed_volume(&self) -> f64 {
        let origin = self.verts.first().copied().unwrap_or(Vec3::ZERO);
        let mut vol6 = 0.0;
        for fi in 0..self.faces.len() {
            for [a, b, c] in self.triangulate_face(fi) {
                let va = self.verts[a] - origin;
                let vb = self.verts[b] - origin;
                let vc = self.verts[c] - origin;
                vol6 += va.dot(vb.cross(vc));
            }
        }
        vol6 / 6.0
    }

    pub fn ensure_outward_winding(&mut self) -> bool {
        if self.signed_volume() < 0.0 {
            self.flip_winding();
            true
        } else {
            false
        }
    }

    /// Weld vertices within `tol` using a deterministic X-sorted sweep with a lazy Y/Z index,
    /// drop degenerate faces, and compact vertices.
    pub fn weld_and_clean(&mut self, tol: f64) {
        let nv = self.verts.len();
        if nv == 0 {
            return;
        }
        let WeldRemap {
            verts: new_verts,
            remap,
            ..
        } = weld_remap(&self.verts, tol);
        self.verts = new_verts;
        let mut clean_faces: Vec<Face> = Vec::with_capacity(self.faces.len());
        for mut f in self.faces.drain(..) {
            let has_uvs = f.uvs.len() == f.verts.len();
            let has_colors = f.colors.len() == f.verts.len();
            let mut dedup: SmallVec<[usize; 4]> = SmallVec::new();
            let mut dedup_uvs: Vec<[f32; 2]> = Vec::with_capacity(f.uvs.len());
            let mut dedup_colors: Vec<[f32; 4]> = Vec::with_capacity(f.colors.len());
            for (idx, &vi) in f.verts.iter().enumerate() {
                let nvi = remap[vi];
                if dedup.last().copied() != Some(nvi) {
                    dedup.push(nvi);
                    if has_uvs {
                        dedup_uvs.push(f.uvs[idx]);
                    }
                    if has_colors {
                        dedup_colors.push(f.colors[idx]);
                    }
                }
            }
            if dedup.len() > 1 && dedup.first() == dedup.last() {
                dedup.pop();
                if has_uvs {
                    dedup_uvs.pop();
                }
                if has_colors {
                    dedup_colors.pop();
                }
            }
            if dedup.len() < 3 {
                continue;
            }
            f.verts = dedup;
            if has_uvs {
                f.uvs = dedup_uvs;
            }
            if has_colors {
                f.colors = dedup_colors;
            }
            let v0 = self.verts[f.verts[0]];
            let mut area2 = Vec3::ZERO;
            for k in 1..(f.verts.len() - 1) {
                area2 += (self.verts[f.verts[k]] - v0).cross(self.verts[f.verts[k + 1]] - v0);
            }
            if area2.len_sq() > 1e-24 {
                clean_faces.push(f);
            }
        }
        self.faces = clean_faces;
        self.compact_unused_verts();
    }

    pub fn compact_unused_verts(&mut self) {
        let mut used = vec![false; self.verts.len()];
        for f in &self.faces {
            for &vi in &f.verts {
                if vi < used.len() {
                    used[vi] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut remap = vec![usize::MAX; self.verts.len()];
        let mut new_verts = Vec::with_capacity(self.verts.len());
        for (i, &u) in used.iter().enumerate() {
            if u {
                remap[i] = new_verts.len();
                new_verts.push(self.verts[i]);
            }
        }
        self.verts = new_verts;
        for f in &mut self.faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }
    }

    /// Merge another mesh's geometry, materials, and analytic surfaces into self (disjoint append, no boolean).
    pub fn append_mesh(&mut self, other: &PolyMesh) {
        let base_faces = self.faces.len();
        let other_faces = other.faces.len();
        if other_faces > 0 {
            self.placement_count = 1;
            if base_faces == 0 {
                self.smooth_angle_deg = other.smooth_angle_deg;
                self.weighted_normals = other.weighted_normals;
                let other_spans = other.smooth_spans();
                if !other_spans.is_empty() {
                    self.set_smooth_spans(other_spans.to_vec());
                }
            } else {
                let self_has_spans = !self.smooth_spans().is_empty();
                let other_has_spans = !other.smooth_spans().is_empty();
                let diff_policy = !SmoothSpan::same_policy(
                    (self.smooth_angle_deg, self.weighted_normals),
                    (other.smooth_angle_deg, other.weighted_normals),
                );
                if self_has_spans || other_has_spans || diff_policy {
                    let mut spans = if self_has_spans {
                        self.smooth_spans().to_vec()
                    } else {
                        vec![SmoothSpan {
                            face_end: base_faces,
                            smooth_angle_deg: self.smooth_angle_deg,
                            weighted_normals: self.weighted_normals,
                        }]
                    };
                    let push_coalesced = |spans: &mut Vec<SmoothSpan>, span: SmoothSpan| {
                        if let Some(last) = spans.last_mut() {
                            if SmoothSpan::same_policy(
                                (last.smooth_angle_deg, last.weighted_normals),
                                (span.smooth_angle_deg, span.weighted_normals),
                            ) {
                                last.face_end = span.face_end;
                                return;
                            }
                        }
                        spans.push(span);
                    };
                    if other_has_spans {
                        for s in other.smooth_spans() {
                            push_coalesced(
                                &mut spans,
                                SmoothSpan {
                                    face_end: base_faces + s.face_end,
                                    smooth_angle_deg: s.smooth_angle_deg,
                                    weighted_normals: s.weighted_normals,
                                },
                            );
                        }
                    } else {
                        push_coalesced(
                            &mut spans,
                            SmoothSpan {
                                face_end: base_faces + other_faces,
                                smooth_angle_deg: other.smooth_angle_deg,
                                weighted_normals: other.weighted_normals,
                            },
                        );
                    }
                    self.set_smooth_spans(spans);
                }
            }
        }
        let offset = self.verts.len();
        self.verts.extend_from_slice(&other.verts);
        let surf_offset = self.surfaces.len() as u32;
        self.surfaces.extend_from_slice(&other.surfaces);
        let default_other_mat = if other.materials.is_empty()
            && !self.materials.is_empty()
            && !other.faces.is_empty()
        {
            Some(self.add_material(Material::default()))
        } else {
            None
        };
        let mat_remap: Vec<u16> = if other.materials.is_empty() {
            Vec::new()
        } else {
            if self.materials.is_empty() && !self.faces.is_empty() {
                self.materials.push(Material::default());
            }
            other
                .materials
                .iter()
                .map(|m| self.add_material(m.clone()))
                .collect()
        };
        for f in &other.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += offset;
            }
            if !mat_remap.is_empty() {
                nf.mat_id = mat_remap.get(nf.mat_id as usize).copied().unwrap_or(0);
            } else if let Some(def_id) = default_other_mat {
                nf.mat_id = def_id;
            }
            if let Some(sr) = nf.surface {
                nf.surface = Some(SurfaceRef::new(sr.id + surf_offset, sr.same_sense));
            }
            nf.lineage = self.alloc_lineage();
            self.faces.push(nf);
        }
        if self.tangent_mode().is_none() {
            if let Some(tm) = other.tangent_mode() {
                self.set_tangent_mode(Some(tm));
            }
        }
        for anchor in other.decal_anchors() {
            self.add_decal_anchor(anchor.clone());
        }
    }

    pub fn tag_histogram(&self) -> BTreeMap<String, usize> {
        // Faces mostly share a handful of interned tag strings: count by string pointer in a short
        // list first, then merge equal strings held by different allocations by name. Past the
        // list's size the remaining tags are counted by name directly.
        const PTR_SLOTS: usize = 32;
        let mut by_ptr: Vec<(&str, usize)> = Vec::new();
        let mut by_name: BTreeMap<&str, usize> = BTreeMap::new();
        for f in &self.faces {
            for t in &f.tags {
                let s = t.as_str();
                if let Some((_, c)) = by_ptr.iter_mut().find(|(k, _)| std::ptr::eq(*k, s)) {
                    *c += 1;
                } else if by_ptr.len() < PTR_SLOTS {
                    by_ptr.push((s, 1));
                } else {
                    *by_name.entry(s).or_insert(0) += 1;
                }
            }
        }
        for (s, c) in by_ptr {
            *by_name.entry(s).or_insert(0) += c;
        }
        let mut histogram = BTreeMap::new();
        for (t, c) in by_name {
            histogram.insert(t.to_string(), c);
        }
        histogram
    }
}

struct WeldRemap {
    verts: Vec<Vec3>,
    remap: Vec<usize>,
    #[cfg(test)]
    index_attempts: usize,
    #[cfg(test)]
    indexed_at: Option<usize>,
}

// Long enough that ordinary sweeps never pay the index's hashing cost.
const WELD_SCAN_WINDOW: usize = 2048;

struct WeldIndex {
    h: f64,
    heads: HashMap<(i64, i64), usize>,
    prev: Vec<usize>,
    last_x: f64,
}

impl WeldIndex {
    fn new(verts: &[Vec3], tol: f64, reps: &[Vec3]) -> Option<Self> {
        let h = 4.0 * tol;
        if !tol.is_finite() || tol <= 0.0 || !(tol * tol).is_normal() || !h.is_finite() {
            return None;
        }
        // Four-tolerance cells retain rounded matches; bounded quotients limit division error to 2^-13.
        let limit = (1u64 << 40) as f64;
        if !verts.iter().all(|p| {
            let y = p.y / h;
            let z = p.z / h;
            p.is_finite() && y.is_finite() && z.is_finite() && y.abs() <= limit && z.abs() <= limit
        }) {
            return None;
        }
        let mut index = Self {
            h,
            heads: HashMap::with_capacity(reps.len()),
            prev: Vec::with_capacity(reps.len()),
            last_x: reps.last().map_or(f64::NEG_INFINITY, |p| p.x),
        };
        for (i, &p) in reps.iter().enumerate() {
            index.insert(p, i);
        }
        Some(index)
    }

    fn key(&self, p: Vec3) -> (i64, i64) {
        ((p.y / self.h).floor() as i64, (p.z / self.h).floor() as i64)
    }

    fn insert(&mut self, p: Vec3, i: usize) {
        debug_assert_eq!(self.prev.len(), i);
        let previous = self.heads.insert(self.key(p), i).unwrap_or(usize::MAX);
        self.prev.push(previous);
        self.last_x = p.x;
    }

    fn find(&self, p: Vec3, reps: &[Vec3], tol: f64, tol_sq: f64) -> Option<usize> {
        if p.x - self.last_x > tol {
            return None;
        }
        let (y, z) = self.key(p);
        let mut found: Option<usize> = None;
        for dy in -1..=1 {
            for dz in -1..=1 {
                let mut k = self
                    .heads
                    .get(&(y + dy, z + dz))
                    .copied()
                    .unwrap_or(usize::MAX);
                while k != usize::MAX {
                    let q = reps[k];
                    if p.x - q.x > tol {
                        break;
                    }
                    if (p - q).len_sq() <= tol_sq {
                        // The latest emitted representative wins, not the first bucket visited.
                        found = Some(found.map_or(k, |best| best.max(k)));
                        break;
                    }
                    k = self.prev[k];
                }
            }
        }
        found
    }
}

fn weld_remap(verts: &[Vec3], tol: f64) -> WeldRemap {
    let nv = verts.len();
    let tol_sq = tol * tol;
    // Inline `x` into sort key so 99% of sort comparisons avoid indirect `verts[idx]` cache misses.
    let mut order: Vec<(f64, u32)> = verts
        .iter()
        .enumerate()
        .map(|(i, v)| (v.x, i as u32))
        .collect();
    order.sort_unstable_by(|&(ax, ai), &(bx, bi)| {
        ax.total_cmp(&bx).then_with(|| {
            let va = verts[ai as usize];
            let vb = verts[bi as usize];
            va.y.total_cmp(&vb.y)
                .then_with(|| va.z.total_cmp(&vb.z))
                .then_with(|| ai.cmp(&bi))
        })
    });

    let mut remap: Vec<usize> = vec![0; nv];
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(nv);
    let mut index: Option<WeldIndex> = None;
    let mut may_index = true;
    #[cfg(test)]
    let mut index_attempts = 0;
    #[cfg(test)]
    let mut indexed_at = None;
    for &(_, orig_u32) in &order {
        let orig_i = orig_u32 as usize;
        let p = verts[orig_i];
        let mut found = None;
        if let Some(index) = &index {
            found = index.find(p, &new_verts, tol, tol_sq);
        } else {
            let start = new_verts.len();
            let mut k = start;
            while k > 0 {
                k -= 1;
                let q = new_verts[k];
                if p.x - q.x > tol {
                    break;
                }
                if (p - q).len_sq() <= tol_sq {
                    found = Some(k);
                    break;
                }
            }
            if found.is_none() && may_index && start - k >= WELD_SCAN_WINDOW {
                may_index = false;
                #[cfg(test)]
                {
                    index_attempts += 1;
                }
                index = WeldIndex::new(verts, tol, &new_verts);
                if index.is_some() {
                    #[cfg(test)]
                    {
                        indexed_at = Some(new_verts.len());
                    }
                }
            }
        }
        if let Some(ni) = found {
            remap[orig_i] = ni;
        } else {
            let ni = new_verts.len();
            new_verts.push(p);
            if let Some(index) = &mut index {
                index.insert(p, ni);
            }
            remap[orig_i] = ni;
        }
    }
    WeldRemap {
        verts: new_verts,
        remap,
        #[cfg(test)]
        index_attempts,
        #[cfg(test)]
        indexed_at,
    }
}
fn point_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let s1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let s2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let s3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    s1 >= -1e-12 && s2 >= -1e-12 && s3 >= -1e-12
}

#[cfg(test)]
mod weld_tests;
