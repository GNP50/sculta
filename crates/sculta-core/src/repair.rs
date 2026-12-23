//! Pure-Rust Topology-Preserving Mesh Healing & Repair (`repair_mesh`).
//!
//! Unlike voxel `remesh()`, `repair_mesh()` preserves original sharp CAD edges and faces
//! through a deterministic 6-stage pipeline:
//! 1. Sanitize non-finite/degenerate faces & remove duplicate faces
//! 2. Adaptive spatial-hash vertex welding
//! 3. Open-boundary T-junction edge splitting
//! 4. Non-manifold edge excess-face pruning
//! 5. Connected-component BFS winding propagation & outward orientation
//! 6. Newell-plane ear-clipping boundary hole filling

use crate::sorting::SharedSort as _;
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet, VecDeque};

/// Configuration for [`repair_mesh`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RepairOptions {
    /// Vertex weld tolerance (`0.0` = automatic `1e-6 * bbox_diag`).
    pub weld_tol: f64,
    /// Cap open boundary loops with ear-clipped triangles.
    pub fill_holes: bool,
    /// Propagate consistent winding per connected component and orient closed shells outward.
    pub fix_winding: bool,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            weld_tol: 0.0,
            fill_holes: true,
            fix_winding: true,
        }
    }
}

/// Structured summary of repairs performed by [`repair_mesh`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RepairReport {
    pub welded_verts: usize,
    pub removed_degenerate_faces: usize,
    pub removed_duplicate_faces: usize,
    pub split_t_junctions: usize,
    pub pruned_non_manifold_faces: usize,
    pub flipped_faces: usize,
    pub holes_filled: usize,
    pub fill_triangles: usize,
    pub watertight_before: bool,
    pub watertight_after: bool,
    pub non_manifold_before: usize,
    pub non_manifold_after: usize,
    pub boundary_before: usize,
    pub boundary_after: usize,
}

impl RepairReport {
    /// Compact 1-line summary suitable for agent observation notes.
    #[must_use]
    pub fn summary(&self, name: &str) -> String {
        let wt_a = if self.watertight_after { "ok" } else { "OPEN" };
        format!(
            "repair({name}): WT={wt_a} NM={}->{} B={}->{} (welded={} degen={} dup={} tjunc={} flipped={} holes={} fill_tris={})",
            self.non_manifold_before,
            self.non_manifold_after,
            self.boundary_before,
            self.boundary_after,
            self.welded_verts,
            self.removed_degenerate_faces,
            self.removed_duplicate_faces,
            self.split_t_junctions,
            self.flipped_faces,
            self.holes_filled,
            self.fill_triangles,
        )
    }
}

fn undir_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

fn face_area_vec(verts: &[Vec3], ring: &[usize]) -> Vec3 {
    if ring.len() < 3 {
        return Vec3::ZERO;
    }
    let p0 = verts[ring[0]];
    let mut sum = Vec3::ZERO;
    for i in 1..(ring.len() - 1) {
        let e1 = verts[ring[i]] - p0;
        let e2 = verts[ring[i + 1]] - p0;
        sum += e1.cross(e2);
    }
    sum * 0.5
}

fn canonical_face_key(ring: &[usize]) -> SmallVec<[usize; 4]> {
    let mut k: SmallVec<[usize; 4]> = SmallVec::from_slice(ring);
    k.sort_unstable();
    k
}

fn clean_ring(ring: &[usize]) -> SmallVec<[usize; 4]> {
    let mut out: SmallVec<[usize; 4]> = SmallVec::with_capacity(ring.len());
    for &v in ring {
        if out.last().copied() != Some(v) {
            out.push(v);
        }
    }
    while out.len() >= 2 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Heal a dirty, open, inconsistently wound, or cracked `PolyMesh` while preserving sharp edges.
#[must_use]
pub fn repair_mesh(mesh: &PolyMesh, opts: &RepairOptions) -> (PolyMesh, RepairReport) {
    let before = MeshInvariants::compute(mesh);
    let mut rep = RepairReport {
        watertight_before: before.watertight,
        non_manifold_before: before.non_manifold_edges,
        boundary_before: before.boundary_edges,
        ..Default::default()
    };

    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        rep.watertight_after = before.watertight;
        rep.non_manifold_after = before.non_manifold_edges;
        rep.boundary_after = before.boundary_edges;
        return (mesh.clone(), rep);
    }

    // Determine adaptive weld tolerance.
    let bb = mesh.aabb();
    let diag = if bb.is_valid() {
        bb.size().len().max(1e-6)
    } else {
        1.0
    };
    let tol = if opts.weld_tol > 0.0 && opts.weld_tol.is_finite() {
        opts.weld_tol
    } else {
        diag * 1e-6
    };
    let inv_tol = 1.0 / tol.max(1e-12);

    // Stage 1 & 2: Weld finite vertices via 3D spatial hash and sanitize/dedup faces.
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(mesh.verts.len());
    let mut v_remap: Vec<Option<usize>> = vec![None; mesh.verts.len()];
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();

    for (vi, &p) in mesh.verts.iter().enumerate() {
        if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
            continue;
        }
        let gx = (p.x * inv_tol).round() as i64;
        let gy = (p.y * inv_tol).round() as i64;
        let gz = (p.z * inv_tol).round() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &cand in bucket {
                            if (new_verts[cand] - p).len() <= tol {
                                found = Some(cand);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let mapped = if let Some(idx) = found {
            rep.welded_verts += 1;
            idx
        } else {
            let idx = new_verts.len();
            new_verts.push(p);
            grid.entry((gx, gy, gz)).or_default().push(idx);
            idx
        };
        v_remap[vi] = Some(mapped);
    }

    let mut out = PolyMesh::new();
    out.verts = new_verts;
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;

    let area_eps = (diag * diag * 1e-14).max(1e-18);
    let mut seen_faces: HashSet<SmallVec<[usize; 4]>> = HashSet::new();

    for f in &mesh.faces {
        let mut mapped: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len());
        let mut valid = true;
        for &vi in &f.verts {
            if let Some(nv) = v_remap.get(vi).copied().flatten() {
                mapped.push(nv);
            } else {
                valid = false;
                break;
            }
        }
        if !valid {
            rep.removed_degenerate_faces += 1;
            continue;
        }
        let ring = clean_ring(&mapped);
        let unique_cnt = {
            let mut tmp = ring.clone();
            tmp.sort_unstable();
            tmp.dedup();
            tmp.len()
        };
        if ring.len() < 3 || unique_cnt < 3 || face_area_vec(&out.verts, &ring).len() <= area_eps {
            rep.removed_degenerate_faces += 1;
            continue;
        }
        let fkey = canonical_face_key(&ring);
        if !seen_faces.insert(fkey) {
            rep.removed_duplicate_faces += 1;
            continue;
        }
        let fi = out.add_face(ring, 0, None);
        out.faces[fi].lineage = f.lineage;
        out.faces[fi].tags = f.tags.clone();
        out.faces[fi].mat_id = f.mat_id;
    }

    // Stage 3: T-junction splitting on open boundary edges.
    let tj_tol = (tol * 4.0).max(diag * 1e-5);
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for f in &out.faces {
        let n = f.verts.len();
        for i in 0..n {
            *edge_counts
                .entry(undir_edge(f.verts[i], f.verts[(i + 1) % n]))
                .or_insert(0) += 1;
        }
    }
    let mut bnd_verts: Vec<usize> = edge_counts
        .iter()
        .filter(|&(_, &c)| c == 1)
        .flat_map(|(&(a, b), _)| [a, b])
        .collect();
    bnd_verts.sort_unstable();
    bnd_verts.dedup();

    if !bnd_verts.is_empty() {
        for f in &mut out.faces {
            let n = f.verts.len();
            let mut updated: SmallVec<[usize; 4]> = SmallVec::with_capacity(n);
            let mut changed = false;
            for i in 0..n {
                let a = f.verts[i];
                let b = f.verts[(i + 1) % n];
                updated.push(a);
                if edge_counts.get(&undir_edge(a, b)).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let pa = out.verts[a];
                let pb = out.verts[b];
                let ab = pb - pa;
                let len2 = ab.len_sq();
                if len2 < tj_tol * tj_tol {
                    continue;
                }
                let mut splits: Vec<(f64, usize)> = Vec::new();
                for &bv in &bnd_verts {
                    if bv == a || bv == b {
                        continue;
                    }
                    let p = out.verts[bv];
                    let t = (p - pa).dot(ab) / len2;
                    if t <= 1e-5 || t >= 1.0 - 1e-5 {
                        continue;
                    }
                    let proj = pa + ab * t;
                    if (p - proj).len() <= tj_tol {
                        splits.push((t, bv));
                    }
                }
                if !splits.is_empty() {
                    splits.sort_shared_by(|x, y| x.0.total_cmp(&y.0));
                    for (_, bv) in splits {
                        if updated.last().copied() != Some(bv) {
                            updated.push(bv);
                            rep.split_t_junctions += 1;
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                f.verts = clean_ring(&updated);
            }
        }
    }

    // Stage 4: Prune excess faces on non-manifold edges (degree > 2), preferring to drop
    // smallest-area fin/interior faces while keeping the outer surface intact.
    let mut edge_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in out.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            edge_faces
                .entry(undir_edge(f.verts[i], f.verts[(i + 1) % n]))
                .or_default()
                .push(fi);
        }
    }
    let mut drop_face = vec![false; out.faces.len()];
    let mut nm_edges: Vec<(usize, usize)> = edge_faces
        .iter()
        .filter(|&(_, fs)| fs.len() > 2)
        .map(|(&e, _)| e)
        .collect();
    nm_edges.sort_unstable();
    for e in nm_edges {
        if let Some(fs) = edge_faces.get(&e) {
            let mut live: Vec<usize> = fs.iter().copied().filter(|&fi| !drop_face[fi]).collect();
            if live.len() <= 2 {
                continue;
            }
            // Prefer keeping manifold shell faces (fewest free degree-1 boundary edges) over
            // dangling non-manifold fins; break ties by largest area.
            let free_edge_count = |fi: usize| -> usize {
                let ring = &out.faces[fi].verts;
                let n = ring.len();
                (0..n)
                    .filter(|&i| {
                        let k = undir_edge(ring[i], ring[(i + 1) % n]);
                        edge_faces
                            .get(&k)
                            .is_some_and(|list| list.iter().filter(|&&f| !drop_face[f]).count() <= 1)
                    })
                    .count()
            };
            live.sort_shared_by(|&a, &b| {
                let fa = free_edge_count(a);
                let fb = free_edge_count(b);
                fa.cmp(&fb).then_with(|| {
                    let aa = face_area_vec(&out.verts, &out.faces[a].verts).len();
                    let ab = face_area_vec(&out.verts, &out.faces[b].verts).len();
                    ab.total_cmp(&aa)
                })
            });
            for &fi in &live[2..] {
                drop_face[fi] = true;
                rep.pruned_non_manifold_faces += 1;
            }
        }
    }
    if rep.pruned_non_manifold_faces > 0 {
        let mut kept = Vec::with_capacity(out.faces.len() - rep.pruned_non_manifold_faces);
        for (fi, f) in out.faces.into_iter().enumerate() {
            if !drop_face[fi] {
                kept.push(f);
            }
        }
        out.faces = kept;
    }

    // Stage 5: Connected-component BFS winding propagation & outward shell orientation.
    if opts.fix_winding && !out.faces.is_empty() {
        let nf = out.faces.len();
        let mut adj_edges: HashMap<(usize, usize), Vec<(usize, bool)>> = HashMap::new();
        for (fi, f) in out.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                let key = undir_edge(u, v);
                let forward = u < v;
                adj_edges.entry(key).or_default().push((fi, forward));
            }
        }
        let mut face_adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nf];
        for list in adj_edges.values() {
            if list.len() == 2 {
                let (f0, d0) = list[0];
                let (f1, d1) = list[1];
                // Adjacent faces are consistently oriented iff they traverse the shared edge in OPPOSITE directions.
                let same_dir = d0 == d1;
                face_adj[f0].push((f1, same_dir));
                face_adj[f1].push((f0, same_dir));
            }
        }

        let mut visited = vec![false; nf];
        let mut flipped = vec![false; nf];
        for start in 0..nf {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                comp.push(u);
                for &(v, need_flip_rel) in &face_adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        flipped[v] = flipped[u] ^ need_flip_rel;
                        q.push_back(v);
                    }
                }
            }
            // Apply relative flips inside component first.
            for &fi in &comp {
                if flipped[fi] {
                    out.faces[fi].verts.reverse();
                    rep.flipped_faces += 1;
                }
            }
            // Check if component is closed; if so and signed volume < 0, flip entire component outward.
            let mut comp_edges: HashMap<(usize, usize), usize> = HashMap::new();
            let mut vol6 = 0.0f64;
            for &fi in &comp {
                let f = &out.faces[fi];
                let n = f.verts.len();
                for i in 0..n {
                    *comp_edges
                        .entry(undir_edge(f.verts[i], f.verts[(i + 1) % n]))
                        .or_insert(0) += 1;
                }
                for [a, b, c] in out.triangulate_face(fi) {
                    vol6 += out.verts[a].dot(out.verts[b].cross(out.verts[c]));
                }
            }
            let comp_closed = comp_edges.values().all(|&c| c == 2);
            if comp_closed && vol6 < 0.0 {
                for &fi in &comp {
                    out.faces[fi].verts.reverse();
                    rep.flipped_faces += 1;
                }
            }
        }
    }

    // Stage 6: Trace open boundary loops and fill with Newell-projected ear-clipping triangles.
    if opts.fill_holes && !out.faces.is_empty() {
        let mut he_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for f in &out.faces {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                *he_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
        let mut blocked_edges: HashSet<(usize, usize)> = HashSet::new();
        {
            let mut undir_cnt: HashMap<(usize, usize), usize> = HashMap::new();
            for (&(u, v), &cnt) in &he_counts {
                *undir_cnt.entry(undir_edge(u, v)).or_insert(0) += cnt;
            }
            for (e, cnt) in undir_cnt {
                if cnt >= 2 {
                    blocked_edges.insert(e);
                }
            }
        }
        // Boundary half-edge `(u -> v)` exists without opposite `(v -> u)`.
        // Cap faces must traverse `(v -> u)` so every edge gets opposite half-edges!
        let mut cap_next: HashMap<usize, Vec<usize>> = HashMap::new();
        for (&(u, v), &cnt) in &he_counts {
            if cnt == 1 && !he_counts.contains_key(&(v, u)) {
                cap_next.entry(v).or_default().push(u);
            }
        }

        let mut used_he: HashSet<(usize, usize)> = HashSet::new();
        let mut start_keys: Vec<usize> = cap_next.keys().copied().collect();
        start_keys.sort_unstable();

        for start in start_keys {
            let Some(outs) = cap_next.get(&start).cloned() else {
                continue;
            };
            for first_to in outs {
                if !used_he.insert((start, first_to)) {
                    continue;
                }
                let mut loop_vs = vec![start];
                let mut cur = first_to;
                let mut closed = false;
                let mut steps = 0usize;
                while steps < 4096 {
                    steps += 1;
                    if cur == start {
                        closed = true;
                        break;
                    }
                    loop_vs.push(cur);
                    let Some(cands) = cap_next.get(&cur) else {
                        break;
                    };
                    let next_v = cands
                        .iter()
                        .copied()
                        .find(|&nv| !used_he.contains(&(cur, nv)));
                    if let Some(nv) = next_v {
                        used_he.insert((cur, nv));
                        cur = nv;
                    } else {
                        break;
                    }
                }
                if closed && loop_vs.len() >= 3 {
                    let tris = ear_clip_hole_3d(&out.verts, &loop_vs, &blocked_edges);
                    if !tris.is_empty() {
                        rep.holes_filled += 1;
                        rep.fill_triangles += tris.len();
                        for [a, b, c] in tris {
                            blocked_edges.insert(undir_edge(a, b));
                            blocked_edges.insert(undir_edge(b, c));
                            blocked_edges.insert(undir_edge(c, a));
                            out.add_face(SmallVec::from_slice(&[a, b, c]), 0, Some("repaired"));
                        }
                    }
                }
            }
        }

        // Final outward check if hole filling closed the mesh.
        let post = MeshInvariants::compute(&out);
        if post.boundary_edges == 0 && post.signed_volume < 0.0 {
            out.flip_winding();
        }
    }

    // Compact out any unreferenced vertices left behind by degenerate/pruned faces.
    if !out.verts.is_empty() {
        let mut remap = vec![usize::MAX; out.verts.len()];
        let mut new_verts = Vec::with_capacity(out.verts.len());
        for f in &mut out.faces {
            for vi in &mut f.verts {
                let old = *vi;
                if remap[old] == usize::MAX {
                    remap[old] = new_verts.len();
                    new_verts.push(out.verts[old]);
                }
                *vi = remap[old];
            }
        }
        out.verts = new_verts;
    }

    let after = MeshInvariants::compute(&out);
    rep.watertight_after = after.watertight;
    rep.non_manifold_after = after.non_manifold_edges;
    rep.boundary_after = after.boundary_edges;
    (out, rep)
}

/// Triangulate a 3D hole boundary loop by projecting onto its Newell best-fit plane
/// and running ear-clipping while refusing diagonals that already exist as degree >= 2 edges
/// (preventing hole-capping from introducing non-manifold edges).
fn ear_clip_hole_3d(
    verts: &[Vec3],
    loop_vs: &[usize],
    blocked_edges: &HashSet<(usize, usize)>,
) -> Vec<[usize; 3]> {
    let n = loop_vs.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[loop_vs[0], loop_vs[1], loop_vs[2]]];
    }

    // Compute Newell normal of the loop.
    let mut normal = Vec3::ZERO;
    for i in 0..n {
        let a = verts[loop_vs[i]];
        let b = verts[loop_vs[(i + 1) % n]];
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    if normal.len_sq() < 1e-18 {
        // Fallback fan
        return (1..(n - 1))
            .map(|i| [loop_vs[0], loop_vs[i], loop_vs[i + 1]])
            .collect();
    }
    let n_unit = normal.normalized();
    let ref_ax = if n_unit.x.abs() < 0.9 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let u_ax = n_unit.cross(ref_ax).normalized();
    let v_ax = n_unit.cross(u_ax);

    let proj = |vi: usize| -> (f64, f64) {
        let p = verts[vi];
        (p.dot(u_ax), p.dot(v_ax))
    };

    let mut rem: Vec<usize> = loop_vs.to_vec();
    let mut tris = Vec::with_capacity(n - 2);

    let pt_in_tri = |p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)| -> bool {
        let cross = |o: (f64, f64), u: (f64, f64), v: (f64, f64)| {
            (u.0 - o.0) * (v.1 - o.1) - (u.1 - o.1) * (v.0 - o.0)
        };
        let c1 = cross(a, b, p);
        let c2 = cross(b, c, p);
        let c3 = cross(c, a, p);
        c1 >= -1e-10 && c2 >= -1e-10 && c3 >= -1e-10
    };

    let mut guard = n * n;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        let mut best_idx = None;
        let mut best_score = f64::INFINITY;

        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            let a = proj(prev);
            let b = proj(curr);
            let c = proj(next);
            let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cross <= 1e-12 {
                continue;
            }
            if blocked_edges.contains(&undir_edge(prev, next)) {
                continue;
            }
            let mut contains_other = false;
            for &vj in &rem {
                if vj == prev || vj == curr || vj == next {
                    continue;
                }
                if pt_in_tri(proj(vj), a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                // Prefer shortest diagonal (prev, next) to avoid skinny sliver caps.
                let diag_len = (verts[next] - verts[prev]).len();
                if diag_len < best_score {
                    best_score = diag_len;
                    best_idx = Some(i);
                }
            }
        }

        if let Some(i) = best_idx {
            let m = rem.len();
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            tris.push([prev, curr, next]);
            rem.remove(i);
            clipped = true;
        }
        if !clipped {
            // Non-planar / folded loop fallback: prefer a vertex whose diagonal isn't already degree >= 2.
            let m = rem.len();
            let pick = (0..m)
                .find(|&i| {
                    let prev = rem[(i + m - 1) % m];
                    let next = rem[(i + 1) % m];
                    !blocked_edges.contains(&undir_edge(prev, next))
                })
                .unwrap_or(1);
            let prev = rem[(pick + m - 1) % m];
            let curr = rem[pick];
            let next = rem[(pick + 1) % m];
            tris.push([prev, curr, next]);
            rem.remove(pick);
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    tris
}
