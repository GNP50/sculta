//! Automatic post-operation topological & geometric invariant checker.

use crate::sorting::SharedSort as _;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use std::fmt;

/// Smallest `volume / surface_area^1.5` a solid may have; see [`MeshInvariants::compactness`].
pub(crate) const MIN_COMPACTNESS: f64 = 1e-9;

#[inline]
pub(crate) fn dsu_find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let gp = parent[parent[x as usize] as usize];
        parent[x as usize] = gp;
        x = gp;
    }
    x
}

#[inline]
pub(crate) fn dsu_union(parent: &mut [u32], a: u32, b: u32) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra != rb {
        parent[rb as usize] = ra;
    }
}

pub struct DisplayVolume(pub f64);

impl fmt::Display for DisplayVolume {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let value = self.0;
        if f.sign_plus() && value.is_sign_positive() {
            f.write_str("+")?;
        }
        if value != 0.0 && value.abs() < 0.001 {
            write!(f, "{value:.2e}")
        } else if value != 0.0 && value.abs() < 0.01 {
            write!(f, "{value:.5}")
        } else {
            write!(f, "{value:.3}")
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshInvariants {
    pub verts: usize,
    pub edges: usize,
    pub faces: usize,
    pub tris: usize,
    pub euler: i64,
    pub genus: i64,
    pub watertight: bool,
    pub consistent_winding: bool,
    pub non_manifold_edges: usize,
    #[serde(default)]
    pub non_manifold_verts: usize,
    pub boundary_edges: usize,
    pub degenerate_faces: usize,
    pub nan_verts: usize,
    pub components: usize,
    pub signed_volume: f64,
    pub volume: f64,
    #[serde(default)]
    pub surface_area: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub tags: BTreeMap<String, usize>,
}

impl MeshInvariants {
    /// Sort-based, zero-HashMap invariant computation with Union-Find component counting.
    ///
    /// A mesh certified closed-manifold ([`PolyMesh::manifold_certified`], e.g. by the boolean
    /// that produced it) skips the edge grouping and vertex-fan passes: on such a mesh they can
    /// only find what the certificate states, and every other field is computed the same way.
    pub fn compute(mesh: &PolyMesh) -> Self {
        Self::compute_known(mesh, mesh.manifold_certified())
    }

    /// [`Self::compute`] when the caller already checked [`PolyMesh::manifold_certified`].
    pub(crate) fn compute_known(mesh: &PolyMesh, manifold_certified: bool) -> Self {
        if manifold_certified {
            if let Some(inv) = Self::compute_impl(mesh, true) {
                return inv;
            }
        }
        Self::compute_impl(mesh, false).unwrap_or_else(|| unreachable!("full pass always returns"))
    }

    fn compute_impl(mesh: &PolyMesh, certified: bool) -> Option<Self> {
        let verts = mesh.verts.len();
        let faces = mesh.faces.len();
        let mut nan_verts = 0usize;
        let mut bb = Aabb::empty();
        for &v in &mesh.verts {
            if !v.is_finite() {
                nan_verts += 1;
            }
            bb.include(v);
        }

        let vol_origin = if bb.is_valid() && bb.center().is_finite() {
            bb.center()
        } else {
            Vec3::ZERO
        };

        // Single-pass area/tri/volume + per-bucket half-edge counts (no upfront edge copy, #818).
        let mut bucket_start: Vec<u32> = if certified {
            Vec::new()
        } else {
            vec![0; verts + 1]
        };
        let mut all_valid_tris = !certified
            && (verts as u64) < (1u64 << 32)
            && (faces as u64).saturating_mul(3) < (1u64 << 31);
        let mut half_edge_total = 0usize;
        let mut degenerate_faces = 0usize;
        let mut topo_invalid_faces = 0usize;
        let mut consistent_winding = true;
        let mut tris = 0usize;
        let mut vol6 = 0.0f64;
        let mut surface_area = 0.0f64;

        for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            if fv.iter().any(|&vi| vi >= verts) {
                degenerate_faces += 1;
                topo_invalid_faces += 1;
                consistent_winding = false;
                all_valid_tris = false;
                continue;
            }
            if n >= 3 {
                tris += n - 2;
                let v0 = mesh.verts[fv[0]];
                let mut area_vec = Vec3::ZERO;
                if n == 3 {
                    let v1 = mesh.verts[fv[1]];
                    let v2 = mesh.verts[fv[2]];
                    area_vec = (v1 - v0).cross(v2 - v0);
                    let a = v0 - vol_origin;
                    let b = v1 - vol_origin;
                    let c = v2 - vol_origin;
                    vol6 += a.dot(b.cross(c));
                } else {
                    all_valid_tris = false;
                    for k in 1..(n - 1) {
                        let e1 = mesh.verts[fv[k]] - v0;
                        let e2 = mesh.verts[fv[k + 1]] - v0;
                        area_vec += e1.cross(e2);
                    }
                    for [ia, ib, ic] in mesh.triangulate_face(fi) {
                        let a = mesh.verts[ia] - vol_origin;
                        let b = mesh.verts[ib] - vol_origin;
                        let c = mesh.verts[ic] - vol_origin;
                        vol6 += a.dot(b.cross(c));
                    }
                }
                let f_area = 0.5 * area_vec.len();
                surface_area += f_area;
                if f_area < 1e-12 {
                    degenerate_faces += 1;
                }
            } else {
                degenerate_faces += 1;
                topo_invalid_faces += 1;
                all_valid_tris = false;
            }
            let mut face_edges = 0usize;
            for i in 0..n {
                let u = fv[i];
                let v = fv[(i + 1) % n];
                if u == v {
                    all_valid_tris = false;
                    continue;
                }
                face_edges += 1;
                if !certified {
                    let lo = u.min(v);
                    bucket_start[lo + 1] += 1;
                }
            }
            half_edge_total += face_edges;
            if n < 3 || face_edges < 3 {
                topo_invalid_faces += 1;
                all_valid_tris = false;
            }
        }

        let (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components) = if certified {
            // Edge-manifold and closed: each undirected edge is exactly two of the half-edges.
            // Pinch-free: faces sharing a vertex are edge-connected through its single fan, so
            // vertex connectivity gives the same components as the edge-adjacency union below.
            if topo_invalid_faces > 0 || nan_verts > 0 || half_edge_total % 2 != 0 {
                return None;
            }
            let mut parent: Vec<u32> = (0..verts as u32).collect();
            for f in &mesh.faces {
                let r = f.verts[0] as u32;
                for &vi in &f.verts[1..] {
                    dsu_union(&mut parent, r, vi as u32);
                }
            }
            let mut seen = vec![false; verts];
            let mut n_comp = 0usize;
            for f in &mesh.faces {
                let r = dsu_find(&mut parent, f.verts[0] as u32) as usize;
                if !seen[r] {
                    seen[r] = true;
                    n_comp += 1;
                }
            }
            (half_edge_total / 2, 0, 0, 0, n_comp)
        } else if all_valid_tris {
            // Triangle-only single-buffer path (#818): pack each half-edge into one u64
            // `(hi << 32) | ((3*fi + e) << 1) | fwd`, scatter straight into its `lo` bucket,
            // and compute edge counts, winding, components, and vertex-star manifoldness in one walk.
            for k in 0..verts {
                bucket_start[k + 1] += bucket_start[k];
            }
            let total_he = bucket_start[verts] as usize;
            let mut grouped: Vec<u64> = vec![0; total_he];
            {
                let mut fill = bucket_start[..verts].to_vec();
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let fv = &f.verts;
                    let base_c = (fi * 3) as u64;
                    for e in 0..3usize {
                        let u = fv[e];
                        let v = fv[(e + 1) % 3];
                        let (lo, hi, fwd) = if u < v { (u, v, 1u64) } else { (v, u, 0u64) };
                        let slot = fill[lo] as usize;
                        fill[lo] += 1;
                        grouped[slot] = ((hi as u64) << 32) | ((base_c + e as u64) << 1) | fwd;
                    }
                }
            }

            let mut face_parent: Vec<u32> = (0..faces as u32).collect();
            let mut corner_parent: Vec<u32> = (0..(faces * 3) as u32).collect();
            let mut edges = 0usize;
            let mut boundary_edges = 0usize;
            let mut non_manifold_edges = 0usize;

            #[inline]
            fn edge_corners(packed: u64) -> (u32, u32, u32) {
                let c = ((packed >> 1) & 0x7FFF_FFFF) as u32;
                let fwd = (packed & 1) != 0;
                let fi = c / 3;
                let e = c % 3;
                let c_next = fi * 3 + if e == 2 { 0 } else { e + 1 };
                if fwd {
                    (fi, c, c_next)
                } else {
                    (fi, c_next, c)
                }
            }

            for k in 0..verts {
                let s = bucket_start[k] as usize;
                let e = bucket_start[k + 1] as usize;
                if s == e {
                    continue;
                }
                let bucket = &mut grouped[s..e];
                if bucket.len() > 1 {
                    bucket.sort_unstable();
                }
                let mut i = 0;
                let blen = bucket.len();
                while i < blen {
                    let hi0 = bucket[i] >> 32;
                    let (f0, lo_c0, hi_c0) = edge_corners(bucket[i]);
                    let mut dir_sum: i32 = if (bucket[i] & 1) != 0 { 1 } else { -1 };
                    let mut intra_face_self_pair = false;
                    let mut j = i + 1;
                    while j < blen && (bucket[j] >> 32) == hi0 {
                        let (fj, lo_cj, hi_cj) = edge_corners(bucket[j]);
                        dir_sum += if (bucket[j] & 1) != 0 { 1 } else { -1 };
                        if fj == f0 {
                            intra_face_self_pair = true;
                        }
                        dsu_union(&mut face_parent, f0, fj);
                        dsu_union(&mut corner_parent, lo_c0, lo_cj);
                        dsu_union(&mut corner_parent, hi_c0, hi_cj);
                        j += 1;
                    }
                    edges += 1;
                    let run = j - i;
                    if intra_face_self_pair {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    } else if run == 1 {
                        boundary_edges += 1;
                    } else if run == 2 {
                        if dir_sum != 0 {
                            consistent_winding = false;
                        }
                    } else {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    }
                    i = j;
                }
            }
            drop(grouped);

            // Reuse `bucket_start` as per-vertex first corner-fan root (`u32::MAX` = unseen,
            // `u32::MAX - 1` = already counted as non-manifold vertex).
            const UNSEEN: u32 = u32::MAX;
            const MARKED_NM: u32 = u32::MAX - 1;
            bucket_start.truncate(verts);
            bucket_start.fill(UNSEEN);
            let mut non_manifold_verts = 0usize;
            for (fi, f) in mesh.faces.iter().enumerate() {
                let base_c = (fi * 3) as u32;
                for (e, &vi) in f.verts.iter().enumerate() {
                    let r = dsu_find(&mut corner_parent, base_c + e as u32);
                    let slot = &mut bucket_start[vi];
                    if *slot == UNSEEN {
                        *slot = r;
                    } else if *slot != MARKED_NM && *slot != r {
                        *slot = MARKED_NM;
                        non_manifold_verts += 1;
                    }
                }
            }

            let mut components = 0usize;
            for fi in 0..faces as u32 {
                if dsu_find(&mut face_parent, fi) == fi {
                    components += 1;
                }
            }
            (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components)
        } else {
            // General polygon / invalid-face path: single bucketed edge buffer (no duplicate copy, #818).
            for k in 0..verts {
                bucket_start[k + 1] += bucket_start[k];
            }
            let total_he = bucket_start[verts] as usize;
            let mut grouped: Vec<(u32, u32, i8)> = vec![(0, 0, 0); total_he];
            let mut corner_count: Vec<u32> = vec![0; verts];
            {
                let mut fill = bucket_start[..verts].to_vec();
                for (fi, f) in mesh.faces.iter().enumerate() {
                    let fv = &f.verts;
                    let n = fv.len();
                    if fv.iter().any(|&vi| vi >= verts) {
                        continue;
                    }
                    let fi32 = fi as u32;
                    let mut face_edges = 0usize;
                    for i in 0..n {
                        let u = fv[i];
                        let v = fv[(i + 1) % n];
                        if u == v {
                            continue;
                        }
                        face_edges += 1;
                        let (lo, hi, dir) = if u < v { (u, v, 1i8) } else { (v, u, -1i8) };
                        let slot = fill[lo] as usize;
                        fill[lo] += 1;
                        grouped[slot] = (hi as u32, fi32, dir);
                    }
                    if n >= 3 && face_edges >= 3 {
                        if face_edges == n {
                            for &vi in fv {
                                corner_count[vi] += 1;
                            }
                        } else {
                            for i in 0..n {
                                if fv[i] != fv[(i + 1) % n] {
                                    corner_count[fv[i]] += 1;
                                }
                            }
                        }
                    }
                }
            }

            let mut parent: Vec<u32> = (0..faces as u32).collect();
            let mut edges = 0usize;
            let mut boundary_edges = 0usize;
            let mut non_manifold_edges = 0usize;

            for k in 0..verts {
                let s = bucket_start[k] as usize;
                let e = bucket_start[k + 1] as usize;
                if s == e {
                    continue;
                }
                let bucket = &mut grouped[s..e];
                if bucket.len() > 1 {
                    bucket.sort_unstable();
                }
                let mut i = 0;
                let blen = bucket.len();
                while i < blen {
                    let v = bucket[i].0;
                    let f0 = bucket[i].1;
                    let mut j = i + 1;
                    let mut dir_sum = bucket[i].2 as i32;
                    let mut intra_face_self_pair = false;
                    while j < blen && bucket[j].0 == v {
                        dir_sum += bucket[j].2 as i32;
                        if bucket[j].1 == f0 {
                            intra_face_self_pair = true;
                        }
                        dsu_union(&mut parent, f0, bucket[j].1);
                        j += 1;
                    }
                    edges += 1;
                    let run = j - i;
                    if intra_face_self_pair {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    } else if run == 1 {
                        boundary_edges += 1;
                    } else if run == 2 {
                        if dir_sum != 0 {
                            consistent_winding = false;
                        }
                    } else {
                        non_manifold_edges += 1;
                        consistent_winding = false;
                    }
                    i = j;
                }
            }
            drop(grouped);

            // O(V + F) flat-array vertex-star (link) manifoldness check:
            // every vertex used by >= 2 faces must have all incident corners in one edge-connected fan.
            let mut offsets: Vec<u32> = Vec::with_capacity(verts + 1);
            let mut acc = 0u32;
            offsets.push(0);
            for &c in &corner_count {
                acc += c;
                offsets.push(acc);
            }
            let mut corners: Vec<(u32, u32)> = vec![(0, 0); acc as usize];
            let mut cursor: Vec<u32> = offsets[..verts].to_vec();
            let mut dedup_buf: SmallVec<[usize; 8]> = SmallVec::new();
            for f in &mesh.faces {
                let fv = &f.verts;
                let n = fv.len();
                if n < 3 || fv.iter().any(|&vi| vi >= verts) {
                    continue;
                }
                let has_consec_dup = (0..n).any(|k| fv[k] == fv[(k + 1) % n]);
                if !has_consec_dup {
                    for k in 0..n {
                        let prev = fv[if k == 0 { n - 1 } else { k - 1 }] as u32;
                        let v = fv[k];
                        let next = fv[if k + 1 == n { 0 } else { k + 1 }] as u32;
                        let pos = cursor[v] as usize;
                        cursor[v] += 1;
                        corners[pos] = (prev, next);
                    }
                } else {
                    dedup_buf.clear();
                    for k in 0..n {
                        if fv[k] != fv[(k + 1) % n] {
                            dedup_buf.push(fv[k]);
                        }
                    }
                    let dn = dedup_buf.len();
                    if dn >= 3 {
                        for k in 0..dn {
                            let prev = dedup_buf[if k == 0 { dn - 1 } else { k - 1 }] as u32;
                            let v = dedup_buf[k];
                            let next = dedup_buf[if k + 1 == dn { 0 } else { k + 1 }] as u32;
                            let pos = cursor[v] as usize;
                            cursor[v] += 1;
                            corners[pos] = (prev, next);
                        }
                    }
                }
            }

            let mut non_manifold_verts = 0usize;
            let mut last_corner: Vec<u32> = vec![u32::MAX; verts];
            let mut touched_nbrs: Vec<u32> = Vec::with_capacity(32);
            let mut v_parent: Vec<u32> = Vec::with_capacity(32);
            for v in 0..verts {
                let start = offsets[v] as usize;
                let end = offsets[v + 1] as usize;
                let deg = end - start;
                if deg <= 1 {
                    continue;
                }
                let slice = &corners[start..end];
                if deg == 2 {
                    let (a0, b0) = slice[0];
                    let (a1, b1) = slice[1];
                    if a0 != a1 && a0 != b1 && b0 != a1 && b0 != b1 {
                        non_manifold_verts += 1;
                    }
                    continue;
                }
                v_parent.clear();
                v_parent.extend(0..deg as u32);
                touched_nbrs.clear();
                for (ci, &(a, b)) in slice.iter().enumerate() {
                    let ci32 = ci as u32;
                    for nbr in [a, b] {
                        let prev_c = last_corner[nbr as usize];
                        if prev_c == u32::MAX {
                            last_corner[nbr as usize] = ci32;
                            touched_nbrs.push(nbr);
                        } else {
                            dsu_union(&mut v_parent, prev_c, ci32);
                        }
                    }
                }
                for &nbr in &touched_nbrs {
                    last_corner[nbr as usize] = u32::MAX;
                }
                let r0 = dsu_find(&mut v_parent, 0);
                if (1..deg).any(|ci| dsu_find(&mut v_parent, ci as u32) != r0) {
                    non_manifold_verts += 1;
                }
            }

            let mut components = 0usize;
            for fi in 0..faces as u32 {
                if dsu_find(&mut parent, fi) == fi {
                    components += 1;
                }
            }
            (edges, boundary_edges, non_manifold_edges, non_manifold_verts, components)
        };

        let euler = (verts as i64) - (edges as i64) + (faces as i64);
        let signed_volume = vol6 / 6.0;
        let watertight = faces > 0
            && topo_invalid_faces == 0
            && boundary_edges == 0
            && non_manifold_edges == 0
            && non_manifold_verts == 0
            && nan_verts == 0
            && consistent_winding;
        let genus = if watertight {
            ((2 * (components as i64) - euler) / 2).max(0)
        } else {
            0
        };
        let (bmin, bmax, sz) = if bb.is_valid() {
            (bb.min.to_array(), bb.max.to_array(), bb.size().to_array())
        } else {
            (Vec3::ZERO.to_array(), Vec3::ZERO.to_array(), Vec3::ZERO.to_array())
        };

        Some(Self {
            verts,
            edges,
            faces,
            tris,
            euler,
            genus,
            watertight,
            consistent_winding,
            non_manifold_edges,
            non_manifold_verts,
            boundary_edges,
            degenerate_faces,
            nan_verts,
            components,
            signed_volume,
            volume: signed_volume.abs(),
            surface_area,
            bbox_min: bmin,
            bbox_max: bmax,
            size: sz,
            tags: mesh.tag_histogram(),
        })
    }

    /// `volume / surface_area^1.5`, a number with no unit: 0.068 for a cube, 0.094 for a sphere and
    /// about `thickness / (2.8 * width)` for a sheet. It does not change when the part is scaled, until a
    /// face area stops fitting in an f64 at sizes around 1e77.
    pub(crate) fn compactness(&self) -> f64 {
        self.signed_volume / self.surface_area.powf(1.5)
    }

    /// True for a part with negligible solid volume: empty, inverted, or a sheet thinner than
    /// `MIN_COMPACTNESS` (`signed_volume / surface_area^1.5`). Using dimensionless compactness
    /// makes the check scale-invariant across model sizes (from sub-millimetre parts to multi-metre
    /// assemblies and thin beams).
    pub fn has_negligible_volume(&self) -> bool {
        let c = self.compactness();
        !(self.signed_volume.is_finite()
            && self.surface_area.is_finite()
            && self.surface_area > 0.0
            && c.is_finite()
            && c > MIN_COMPACTNESS)
    }

    pub fn is_valid_solid(&self) -> bool {
        self.watertight
            && self.consistent_winding
            && self.non_manifold_edges == 0
            && self.non_manifold_verts == 0
            && self.nan_verts == 0
            && !self.has_negligible_volume()
    }

    pub fn summary_line(&self, name: &str) -> String {
        let ok = self.watertight && self.consistent_winding;
        let wt = if ok { "ok" } else { "BAD" };
        // `NM` and `B` are always shown; on a bad line, also the other reasons a mesh is not watertight.
        let mut why = String::new();
        if !ok {
            if self.non_manifold_verts > 0 {
                why.push_str(&format!(" NMV={}", self.non_manifold_verts));
            }
            if !self.consistent_winding {
                why.push_str(" CW=BAD");
            }
            if self.nan_verts > 0 {
                why.push_str(&format!(" NaN={}", self.nan_verts));
            }
        }
        let mut s = format!(
            "- {name}: V={} F={} WT={wt} NM={} B={}{why} g={} vol={} bbox=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}] size=[{:.2},{:.2},{:.2}]",
            self.verts,
            self.faces,
            self.non_manifold_edges,
            self.boundary_edges,
            self.genus,
            DisplayVolume(self.volume),
            self.bbox_min[0],
            self.bbox_min[1],
            self.bbox_min[2],
            self.bbox_max[0],
            self.bbox_max[1],
            self.bbox_max[2],
            self.size[0],
            self.size[1],
            self.size[2],
        );
        if !self.tags.is_empty() {
            let tag_str: Vec<String> = self
                .tags
                .iter()
                .take(8)
                .map(|(k, v)| format!("{k}({v})"))
                .collect();
            s.push_str(&format!("\n  tags: {}", tag_str.join(" ")));
        }
        s
    }
}

/// Severity of a deterministic Layer A craftsmanship lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintSeverity {
    Warn,
    Info,
}

impl LintSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warn => "WARN",
            Self::Info => "INFO",
        }
    }
}

/// Domain-specific threshold presets for deterministic craftsmanship lint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintProfile {
    /// Balanced general-purpose CAD preset (0%-FPR on plates, PCBs, beams, gears, and text3d).
    #[default]
    General,
    /// Tighter tolerances for precision mechanical assemblies (narrow clearances & slenderness).
    Mechanical,
    /// Stricter wall/aspect guardrails aligned with 3D-printable solid guidelines.
    Print,
}

impl LintProfile {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "general" | "default" => Ok(Self::General),
            "mechanical" | "mech" => Ok(Self::Mechanical),
            "print" | "dfm" => Ok(Self::Print),
            other => Err(format!(
                "unknown lint profile '{other}' (valid: general, mechanical, print)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::General => "general",
            Self::Mechanical => "mechanical",
            Self::Print => "print",
        }
    }
}

fn default_sheet_aspect_max() -> f64 {
    200.0
}

/// Configuration for deterministic Layer A craftsmanship lint (`sculta lint` / `--critique`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LintOptions {
    /// Minimum `(2 * vol / area) / bbox_diag` ratio before flagging paper-thin walls (default `0.005`).
    pub wall_proxy_min: f64,
    /// Maximum `max_dim / min_dim` ratio for 1D rods/needles (`mid_dim < 3 * min_dim`, default `45.0`).
    pub aspect_max: f64,
    /// Maximum `max_dim / min_dim` ratio for 2D flat sheets/panels/PCBs (`mid_dim >= 3 * min_dim`, default `200.0`).
    #[serde(default = "default_sheet_aspect_max")]
    pub sheet_aspect_max: f64,
    /// Maximum `degenerate_faces / faces` ratio before flagging sliver faces (default `0.005`).
    pub degen_ratio_max: f64,
    /// Scale-relative grazing gap ceiling `0 < clearance < grazing_ratio * pair_diag` (default `3e-4`).
    pub grazing_ratio: f64,
    /// Absolute `NEAR_GAP` window in model units, overriding `grazing_ratio * pair_diag` when set
    /// (default `None`). Useful on `mm`/`in` parts where the physical clearance of interest is a
    /// fixed fraction of a millimetre.
    pub contact_tolerance: Option<f64>,
    /// Emit `DISJOINT` pairs in the contact graph (default `false`: only mating/interfering pairs
    /// are listed).
    pub report_disjoint: bool,
    /// Opt-in advisory lint for raw un-beveled single 6-face boxes (default `false` in `--critique`, `true` when requested).
    pub include_raw_box: bool,
    /// When `false` (default), intermediate parts consumed as boolean or in-place refinement operands
    /// are excluded from craftsmanship lint and pairwise contact checks so helper bindings do not cause false positives.
    #[serde(default)]
    pub include_consumed_helpers: bool,
}

impl LintOptions {
    /// Construct calibrated lint thresholds for a named domain profile.
    pub fn for_profile(profile: LintProfile) -> Self {
        match profile {
            LintProfile::General => Self::default(),
            LintProfile::Mechanical => Self {
                wall_proxy_min: 0.005,
                aspect_max: 25.0,
                sheet_aspect_max: 100.0,
                degen_ratio_max: 0.005,
                grazing_ratio: 5e-4,
                contact_tolerance: None,
                report_disjoint: false,
                include_raw_box: false,
                include_consumed_helpers: false,
            },
            LintProfile::Print => Self {
                wall_proxy_min: 0.01,
                aspect_max: 20.0,
                sheet_aspect_max: 80.0,
                degen_ratio_max: 0.005,
                grazing_ratio: 5e-4,
                contact_tolerance: None,
                report_disjoint: false,
                include_raw_box: false,
                include_consumed_helpers: false,
            },
        }
    }
}

impl Default for LintOptions {
    fn default() -> Self {
        Self {
            wall_proxy_min: 0.005,
            aspect_max: 45.0,
            sheet_aspect_max: default_sheet_aspect_max(),
            degen_ratio_max: 0.005,
            grazing_ratio: 3e-4,
            contact_tolerance: None,
            report_disjoint: false,
            include_raw_box: false,
            include_consumed_helpers: false,
        }
    }
}

/// A single deterministic craftsmanship lint finding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintFinding {
    pub severity: LintSeverity,
    pub code: String,
    pub part: String,
    pub message: String,
}

/// Deterministic Layer A geometric critique & pairwise assembly contact report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintReport {
    pub clean: bool,
    pub findings: Vec<LintFinding>,
    pub contacts: Vec<crate::spatial::PartContact>,
}

impl LintReport {
    /// True if any finding has `Warn` severity (excludes advisory `Info` notices).
    pub fn has_warnings(&self) -> bool {
        self.findings.iter().any(|f| f.severity == LintSeverity::Warn)
    }

    /// Compact critique string for `--critique` / `eval` output: returns `None` (0 tokens!) when clean.
    /// `EMPTY_SCENE` is left out: the eval observation already says `parts=0`.
    pub fn critique_text(&self) -> Option<String> {
        let mut lines = Vec::with_capacity(self.findings.len());
        for f in self.findings.iter().filter(|f| f.code != "EMPTY_SCENE") {
            lines.push(format!(
                "lint[{}|{}]: {}: {}",
                f.severity.as_str(),
                f.code,
                f.part,
                f.message
            ));
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    /// Full formatted report for explicit `sculta lint` / MCP `inspect(lint=true)` calls.
    pub fn full_text(&self) -> String {
        let mut lines = Vec::new();
        if self.findings.is_empty() {
            lines.push("OK lint: 0 findings".to_string());
        } else {
            lines.push(format!("LINT: {} finding(s)", self.findings.len()));
            for f in &self.findings {
                lines.push(format!(
                    "- [{}|{}] {}: {}",
                    f.severity.as_str(),
                    f.code,
                    f.part,
                    f.message
                ));
            }
        }
        if !self.contacts.is_empty() {
            let summary: Vec<String> = self
                .contacts
                .iter()
                .map(|c| {
                    if c.min_distance > 0.0 {
                        format!("{}<->{}={}({:.4})", c.a, c.b, c.kind.as_str(), c.min_distance)
                    } else {
                        format!("{}<->{}={}", c.a, c.b, c.kind.as_str())
                    }
                })
                .collect();
            lines.push(format!("contacts: {}", summary.join(", ")));
        }
        lines.join("\n")
    }
}

/// Evaluate per-part deterministic craftsmanship checks (zero ML weights, <1 ms).
///
/// Every shell counts as a body here; `Scene::lint` also leaves out sealed cavities, which
/// needs the mesh.
pub fn lint_part_invariants(
    name: &str,
    inv: &MeshInvariants,
    total_parts: usize,
    opts: LintOptions,
    out: &mut Vec<LintFinding>,
) {
    lint_part(name, inv, 1, || 0, total_parts, opts, out);
}

/// [`lint_part_invariants`], where `sealed_cavities` of `inv.components` are the inner boundary
/// of a void sealed inside the part's own material and so are not floating shells.
pub(crate) fn lint_part(
    name: &str,
    inv: &MeshInvariants,
    placement_count: usize,
    sealed_cavities: impl FnOnce() -> usize,
    total_parts: usize,
    opts: LintOptions,
    out: &mut Vec<LintFinding>,
) {
    if !inv.is_valid_solid() {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "INVALID_SOLID".into(),
            part: name.into(),
            message: format!(
                "non-manifold/open solid (WT={} CW={} NM={} NMV={} B={})",
                inv.watertight,
                inv.consistent_winding,
                inv.non_manifold_edges,
                inv.non_manifold_verts,
                inv.boundary_edges
            ),
        });
        return;
    }
    let is_pure_text = inv.faces > 0 && inv.tags.get("text").copied() == Some(inv.faces);
    // One body per requested placement is expected. Still report extra
    // disconnected bodies and keep every other geometry check active.
    let expected = placement_count.max(1);
    let bodies = if inv.components > expected && !is_pure_text {
        inv.components.saturating_sub(sealed_cavities())
    } else {
        inv.components
    };
    if bodies > expected && !is_pure_text {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "FLOATING_SHELL".into(),
            part: name.into(),
            message: format!(
                "{bodies} disconnected shells in one part (overlap/union or split into named parts)"
            ),
        });
    }
    let degen_ratio = inv.degenerate_faces as f64 / inv.faces.max(1) as f64;
    if degen_ratio > opts.degen_ratio_max {
        out.push(LintFinding {
            severity: LintSeverity::Warn,
            code: "DEGENERATE_FACES".into(),
            part: name.into(),
            message: format!(
                "{}/{} micro-sliver faces ({:.2}% > {:.2}%)",
                inv.degenerate_faces,
                inv.faces,
                degen_ratio * 100.0,
                opts.degen_ratio_max * 100.0
            ),
        });
    }
    let mut dims = inv.size;
    dims.sort_shared_by(|a, b| a.total_cmp(b));
    let diag = (dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2]).sqrt();
    if diag > 1e-12 && inv.surface_area > 1e-18 {
        let wall_proxy = (2.0 * inv.volume / inv.surface_area) / diag;
        if wall_proxy < opts.wall_proxy_min {
            out.push(LintFinding {
                severity: LintSeverity::Warn,
                code: "THIN_WALL".into(),
                part: name.into(),
                message: format!(
                    "paper-thin geometry (wall_proxy={wall_proxy:.4} < {:.4})",
                    opts.wall_proxy_min
                ),
            });
        }
    }
    if dims[0] > 1e-12 {
        let aspect = dims[2] / dims[0];
        let is_flat_sheet = dims[1] >= 3.0 * dims[0];
        let limit = if is_flat_sheet {
            opts.sheet_aspect_max
        } else {
            opts.aspect_max
        };
        if aspect > limit {
            out.push(LintFinding {
                severity: LintSeverity::Warn,
                code: "EXTREME_ASPECT".into(),
                part: name.into(),
                message: format!("extreme aspect ratio ({aspect:.1}:1 > {limit:.1}:1)"),
            });
        }
    }
    if opts.include_raw_box && total_parts == 1 && inv.faces == 6 && inv.verts == 8 {
        out.push(LintFinding {
            severity: LintSeverity::Info,
            code: "RAW_BOX".into(),
            part: name.into(),
            message: "un-beveled raw 6-face CAD box (consider bevel() or feature detail)".into(),
        });
    }
}
