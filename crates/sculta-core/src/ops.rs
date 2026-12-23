//! Watertight topological & geometric modeling operations operating via semantic selectors.
//! Includes: extrude, inset, bevel (exact circular/chamfer fillets + general polyhedral bevel),
//! Catmull-Clark subdivision, shell/hollow, mirror, linear/radial/grid arrays, and relational placement.

use crate::sorting::SharedSort as _;
use crate::analytic::{AnalyticSurface, SurfaceRef};
pub use crate::bevel_pro::{
    bevel_edge_pairs_clamped, bevel_edge_pairs_profiled, bevel_vertices, bevel_vertices_profile,
    BevelAmounts, BevelMeasure, BevelUvCorner, JunctionSample, StripLayerMask, StripSample,
    VertexBevelPatch, VertexBevelResult, VertexCapCharts,
};
use crate::boolean::{
    boolean_op, check_self_intersections, BoolOp, CollapseIndex, OverlapCheck, SELF_INTERSECTION_BUDGET,
};
use crate::curves::{
    make_extrude_2d_with_holes, poly_area_2d, segs_properly_intersect,
    triangulate_polygon_with_holes_2d,
};
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::{edge_key, Face, PolyMesh, Tag};
use crate::primitives::make_extrude_2d;
use crate::selector::{EdgeSelector, FaceSelector};
use smallvec::{smallvec, SmallVec};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Extrude selected faces along their average normal (or explicit offset vector),
/// replacing the selected patch with clean side walls and an extruded cap.
pub fn extrude_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    dist: f64,
    dir: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let mut sorted_selected: Vec<usize> = sel.select(mesh);
    sorted_selected.sort_unstable();
    sorted_selected.dedup();
    if sorted_selected.is_empty() {
        return Err("extrude: face selector matched 0 faces".into());
    }
    let selected: HashSet<usize> = sorted_selected.iter().copied().collect();
    let avg_normal = if let Some(d) = dir {
        d.normalized()
    } else {
        let mut s = Vec3::ZERO;
        for &fi in &sorted_selected {
            s += mesh.face_normal(fi);
        }
        s.normalized()
    };
    if avg_normal.len_sq() < 1e-12 {
        return Err("extrude: selected faces have zero average normal".into());
    }
    let offset = avg_normal * dist;
    if !offset.is_finite() {
        return Err(format!("extrude: distance must be finite (got {dist})"));
    }
    // A zero distance would stitch zero-area walls onto a duplicated cap.
    if dist == 0.0 {
        return Err(format!("extrude: distance must be non-zero (got {dist})"));
    }

    // Inward extrusion (offset against the selected faces' own normals) cannot be built by
    // stitching walls: they would fold back through the solid and the moved cap would pass
    // through it. It is a pocket: subtract the swept prism from the part instead.
    let mut own_normal = Vec3::ZERO;
    for &fi in &sorted_selected {
        own_normal += mesh.face_normal(fi) * mesh.face_area(fi);
    }
    if offset.dot(own_normal) < 0.0 {
        return extrude_inward_pocket(mesh, &selected, offset, dist, op_id);
    }

    let mut out = mesh.clone();
    // Collect boundary directed edges of the selected region
    let mut sel_dir_edges: HashSet<(usize, usize)> = HashSet::new();
    let mut sel_verts: HashSet<usize> = HashSet::new();
    for &fi in &selected {
        let fv = &mesh.faces[fi].verts;
        let n = fv.len();
        for i in 0..n {
            sel_verts.insert(fv[i]);
            sel_dir_edges.insert((fv[i], fv[(i + 1) % n]));
        }
    }

    // Duplicate vertices belonging to the selected patch
    let mut dup_map: HashMap<usize, usize> = HashMap::new();
    let mut sorted_verts: Vec<usize> = sel_verts.into_iter().collect();
    sorted_verts.sort_unstable();
    for v in sorted_verts {
        let nv = out.add_vert(mesh.verts[v] + offset);
        dup_map.insert(v, nv);
    }

    // Move selected faces onto duplicated vertices (preserving tags + adding "cap").
    // Iterate in sorted face-index order so newly allocated analytic surface IDs are deterministic.
    let mut shifted_surfs: HashMap<u32, u32> = HashMap::new();
    for &fi in &sorted_selected {
        for vi in &mut out.faces[fi].verts {
            *vi = dup_map[vi];
        }
        if let Some(sr) = out.faces[fi].surface {
            if let Some(base) = out.surfaces.get(sr.id as usize).copied() {
                let new_id = *shifted_surfs
                    .entry(sr.id)
                    .or_insert_with(|| out.add_surface(base.translated(offset)));
                out.faces[fi].surface =
                    Some(crate::analytic::SurfaceRef::new(new_id, sr.same_sense));
            } else {
                out.faces[fi].surface = None;
            }
        }
        out.faces[fi].add_tag("cap");
        out.faces[fi].op_id = op_id;
    }

    // Stitch boundary edges of the selected region with quad walls
    let mut wall_edges: Vec<(usize, usize)> = sel_dir_edges
        .iter()
        .copied()
        .filter(|&(u, v)| !sel_dir_edges.contains(&(v, u)))
        .collect();
    wall_edges.sort_unstable();
    for (u, v) in wall_edges {
        let nu = dup_map[&u];
        let nv = dup_map[&v];
        out.add_face(smallvec![u, v, nv, nu], op_id, Some("wall"));
    }

    out.compact_unused_verts();
    out.ensure_outward_winding();
    Ok(out)
}

/// Inward `extrude`: removes the prism swept by the selected faces along `offset`.
fn extrude_inward_pocket(
    mesh: &PolyMesh,
    selected: &HashSet<usize>,
    offset: Vec3,
    dist: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let mut sel_sorted: Vec<usize> = selected.iter().copied().collect();
    sel_sorted.sort_unstable();
    let mut tool = PolyMesh::new();
    let mut top: HashMap<usize, usize> = HashMap::new();
    let mut bot: HashMap<usize, usize> = HashMap::new();
    let mut dir_edges: HashSet<(usize, usize)> = HashSet::new();
    for &fi in &sel_sorted {
        let fv = &mesh.faces[fi].verts;
        let n = fv.len();
        for i in 0..n {
            let v = fv[i];
            top.entry(v).or_insert_with(|| {
                let t = tool.add_vert(mesh.verts[v]);
                let b = tool.add_vert(mesh.verts[v] + offset);
                bot.insert(v, b);
                t
            });
            dir_edges.insert((v, fv[(i + 1) % n]));
        }
    }
    for &fi in &sel_sorted {
        let fv = &mesh.faces[fi].verts;
        let up: SmallVec<[usize; 4]> = fv.iter().map(|v| top[v]).collect();
        let down: SmallVec<[usize; 4]> = fv.iter().rev().map(|v| bot[v]).collect();
        tool.add_face(up, op_id, None);
        tool.add_face(down, op_id, None);
    }
    let mut walls: Vec<(usize, usize)> = dir_edges
        .iter()
        .copied()
        .filter(|&(u, v)| !dir_edges.contains(&(v, u)))
        .collect();
    walls.sort_unstable();
    for (u, v) in walls {
        tool.add_face(smallvec![top[&v], top[&u], bot[&u], bot[&v]], op_id, None);
    }
    let tool_vol = tool.signed_volume();
    if !tool_vol.is_finite() || tool_vol.abs() < 1e-300 {
        return Err(format!("extrude: distance {dist} sweeps no volume (selected faces are parallel to the extrusion direction)"));
    }
    if tool_vol < 0.0 {
        tool.flip_winding();
    }
    let mut out = crate::boolean::boolean_op(
        mesh,
        &tool,
        crate::boolean::BoolOp::Difference,
        Some("extrude"),
        op_id,
    )
    .map_err(|e| format!("extrude: inward distance {dist} could not be cut as a pocket ({e})"))?;
    if out.faces.is_empty() {
        return Err(format!("extrude: inward distance {dist} pushes the selected faces through the whole part (nothing would remain)"));
    }
    let dir = offset.normalized();
    for fi in 0..out.faces.len() {
        if out.faces[fi].has_tag("bool:extrude") {
            let tag = if out.face_normal(fi).dot(dir) < -0.5 {
                "cap"
            } else {
                "wall"
            };
            out.faces[fi].add_tag(tag);
        }
    }
    Ok(out)
}

/// Inset each selected face by a uniform border `amount` wide (every edge offset inward by
/// `amount` in the face plane), optionally offsetting the inner face along its normal by `depth`.
/// Errors when the amount is not positive or does not fit the face.
pub fn inset_faces(
    mesh: &PolyMesh,
    sel: &FaceSelector,
    amount: f64,
    depth: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let selected: Vec<usize> = sel.select(mesh);
    if selected.is_empty() {
        return Err("inset: face selector matched 0 faces".into());
    }
    if !amount.is_finite() || amount <= 0.0 {
        return Err(format!(
            "inset: amount must be a finite distance > 0 (got {amount})"
        ));
    }
    if !depth.is_finite() {
        return Err(format!("inset: depth must be finite (got {depth})"));
    }
    let sel_set: HashSet<usize> = selected.iter().copied().collect();
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.surfaces = mesh.surfaces.clone();

    for (fi, f) in mesh.faces.iter().enumerate() {
        if !sel_set.contains(&fi) {
            out.faces.push(f.clone());
        }
    }

    // Group connected coplanar selected faces (same material) into merged regions so boolean-
    // triangulated and bisected caps inset as one uniform surface instead of per-triangle pockets (#799).
    let bb = mesh.aabb();
    let plane_eps = 1e-5 * bb.size().len().max(1e-6);
    let mut he_to_faces: std::collections::BTreeMap<(usize, usize), SmallVec<[usize; 2]>> =
        std::collections::BTreeMap::new();
    for &fi in &selected {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            he_to_faces
                .entry((fv[i], fv[(i + 1) % k]))
                .or_default()
                .push(fi);
        }
    }
    let mut face_nrm: HashMap<usize, Vec3> = HashMap::with_capacity(selected.len());
    let mut face_cen: HashMap<usize, Vec3> = HashMap::with_capacity(selected.len());
    for &fi in &selected {
        face_nrm.insert(fi, mesh.face_normal(fi));
        face_cen.insert(fi, mesh.face_centroid(fi));
    }

    let mut visited: HashSet<usize> = HashSet::with_capacity(selected.len());
    let mut regions: Vec<Vec<usize>> = Vec::new();
    for &start in &selected {
        if !visited.insert(start) {
            continue;
        }
        let n0 = face_nrm[&start];
        let c0 = face_cen[&start];
        let mat0 = mesh.faces[start].mat_id;
        let mut reg = vec![start];
        let mut head = 0;
        while head < reg.len() {
            let fi = reg[head];
            head += 1;
            let fv = &mesh.faces[fi].verts;
            let k = fv.len();
            for i in 0..k {
                let u = fv[i];
                let v = fv[(i + 1) % k];
                if let Some(opposites) = he_to_faces.get(&(v, u)) {
                    for &fj in opposites {
                        if visited.contains(&fj) || mesh.faces[fj].mat_id != mat0 {
                            continue;
                        }
                        let nj = face_nrm[&fj];
                        let cj = face_cen[&fj];
                        if n0.dot(nj) > 0.9999 && (cj - c0).dot(n0).abs() < plane_eps {
                            visited.insert(fj);
                            reg.push(fj);
                        }
                    }
                }
            }
        }
        regions.push(reg);
    }

    for reg in regions {
        if reg.len() == 1 {
            inset_single_face(mesh, &mut out, reg[0], amount, depth, op_id)?;
        } else {
            inset_coplanar_region(mesh, &mut out, &reg, amount, depth, op_id)?;
        }
    }
    out.compact_unused_verts();
    out.ensure_outward_winding();
    Ok(out)
}

fn inset_single_face(
    mesh: &PolyMesh,
    out: &mut PolyMesh,
    fi: usize,
    amount: f64,
    depth: f64,
    op_id: u32,
) -> Result<(), String> {
    let f = &mesh.faces[fi];
    let nrm = mesh.face_normal(fi);
    let n = f.verts.len();
    // True polygon offset: every edge moves inward by `amount` in the face plane, so the
    // border is `amount` wide on every side (mitered corners).
    let mut edge_dir: SmallVec<[Vec3; 4]> = SmallVec::with_capacity(n);
    let mut edge_len: SmallVec<[f64; 4]> = SmallVec::with_capacity(n);
    for i in 0..n {
        let e = mesh.verts[f.verts[(i + 1) % n]] - mesh.verts[f.verts[i]];
        // Keep the direction in the face plane (faces may be slightly non-planar).
        let e = e - nrm * e.dot(nrm);
        let l = e.len();
        if n < 3 || !l.is_finite() || l < 1e-12 || nrm.len_sq() < 0.5 {
            return Err(format!(
                "inset: face {fi} is degenerate (zero-length edge or zero area)"
            ));
        }
        edge_dir.push(e / l);
        edge_len.push(l);
    }
    // Per-unit-amount displacement of each corner (miter of its two edge offsets).
    let mut corner: SmallVec<[Vec3; 4]> = SmallVec::with_capacity(n);
    for i in 0..n {
        let n_prev = nrm.cross(edge_dir[(i + n - 1) % n]);
        let n_next = nrm.cross(edge_dir[i]);
        let denom = 1.0 + n_prev.dot(n_next);
        if denom < 1e-6 {
            return Err(format!(
                "inset: face {fi} has a corner that folds back on itself; it cannot be offset"
            ));
        }
        corner.push((n_prev + n_next) / denom);
    }
    // Each edge shrinks linearly with the amount; the first edge to reach zero sets the limit.
    let mut max_amount = f64::INFINITY;
    for i in 0..n {
        let rate = (corner[(i + 1) % n] - corner[i]).dot(edge_dir[i]);
        if rate < -1e-12 {
            max_amount = max_amount.min(edge_len[i] / -rate);
        }
    }
    if amount >= max_amount * (1.0 - 1e-9) {
        return Err(format!(
            "inset: amount {amount} does not fit face {fi} (a uniform border on it must be narrower than {max_amount:.6})"
        ));
    }

    let mut inner_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(n);
    for (i, &vi) in f.verts.iter().enumerate() {
        let p = mesh.verts[vi];
        let np = p + corner[i] * amount + nrm * depth;
        inner_verts.push(out.add_vert(np));
    }
    // Rim quads
    for i in 0..n {
        let j = (i + 1) % n;
        let rim_fi = out.add_face(
            smallvec![f.verts[i], f.verts[j], inner_verts[j], inner_verts[i]],
            op_id,
            Some("rim"),
        );
        out.faces[rim_fi].mat_id = f.mat_id;
    }
    // Inner face
    let mut inner_tags = f.tags.clone();
    if !inner_tags.iter().any(|t| t == "inner") {
        inner_tags.push("inner".into());
    }
    let inner_fi = out.add_face_with_tags(inner_verts, op_id, Some(f.lineage), &inner_tags);
    out.faces[inner_fi].mat_id = f.mat_id;
    Ok(())
}

fn segs_cross_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let orient = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| -> f64 {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

fn loop_self_crosses_2d(pts: &[(f64, f64)]) -> bool {
    let n = pts.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if segs_cross_2d(a, b, pts[j], pts[(j + 1) % n]) {
                return true;
            }
        }
    }
    false
}

fn loops_cross_2d(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    for i in 0..a.len() {
        let a0 = a[i];
        let a1 = a[(i + 1) % a.len()];
        for j in 0..b.len() {
            if segs_cross_2d(a0, a1, b[j], b[(j + 1) % b.len()]) {
                return true;
            }
        }
    }
    false
}

/// Inset a connected coplanar region of selected faces as one merged surface (outer loop + holes).
fn inset_coplanar_region(
    mesh: &PolyMesh,
    out: &mut PolyMesh,
    region: &[usize],
    amount: f64,
    depth: f64,
    op_id: u32,
) -> Result<(), String> {
    let rep_fi = region[0];
    let rep = &mesh.faces[rep_fi];
    let mat_id = rep.mat_id;
    let lineage = rep.lineage;

    // Area-weighted region normal.
    let mut nrm_sum = Vec3::ZERO;
    for &fi in region {
        let fv = &mesh.faces[fi].verts;
        if fv.len() >= 3 {
            let p0 = mesh.verts[fv[0]];
            for i in 1..fv.len() - 1 {
                nrm_sum += (mesh.verts[fv[i]] - p0).cross(mesh.verts[fv[i + 1]] - p0);
            }
        }
    }
    let nrm = nrm_sum.normalized();
    if nrm.len_sq() < 0.5 {
        return Err(format!(
            "inset: region starting at face {rep_fi} is degenerate"
        ));
    }

    // Orthonormal 2D basis (bu, bv) on the region plane with bu x bv = +nrm.
    let up = if nrm.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
    let bu = up.cross(nrm).normalized();
    let bv = nrm.cross(bu).normalized();
    let origin = mesh.face_centroid(rep_fi);
    let proj2d = |p: Vec3| -> (f64, f64) {
        let d = p - origin;
        (d.dot(bu), d.dot(bv))
    };

    // Cancel shared interior half-edges to obtain surviving boundary loops.
    let mut directed: std::collections::BTreeMap<(usize, usize), usize> =
        std::collections::BTreeMap::new();
    for &fi in region {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            *directed.entry((fv[i], fv[(i + 1) % k])).or_insert(0) += 1;
        }
    }
    let mut next_map: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    let mut boundary_count = 0usize;
    for (&(u, v), &cnt) in &directed {
        let rev = directed.get(&(v, u)).copied().unwrap_or(0);
        if cnt > rev {
            for _ in 0..(cnt - rev) {
                next_map.entry(u).or_default().push(v);
                boundary_count += 1;
            }
        }
    }

    // Stitch boundary half-edges into closed loops (smallest CCW turn at degree > 1 vertices).
    let mut raw_loops: Vec<Vec<usize>> = Vec::new();
    while let Some((&start, nexts)) = next_map.iter().find(|(_, vs)| !vs.is_empty()) {
        let first_next = nexts[0];
        if let Some(vs) = next_map.get_mut(&start) {
            vs.remove(0);
        }
        let mut loop_v = vec![start];
        let mut prev = start;
        let mut cur = first_next;
        let mut guard = boundary_count + 2;
        while cur != start && guard > 0 {
            guard -= 1;
            loop_v.push(cur);
            let Some(cands) = next_map.get_mut(&cur) else {
                return Err(format!(
                    "inset: open boundary in coplanar region at face {rep_fi}"
                ));
            };
            if cands.is_empty() {
                return Err(format!(
                    "inset: open boundary in coplanar region at face {rep_fi}"
                ));
            }
            let pick = if cands.len() == 1 {
                0
            } else {
                let p_prev = proj2d(mesh.verts[prev]);
                let p_cur = proj2d(mesh.verts[cur]);
                let in_ang = (p_prev.1 - p_cur.1).atan2(p_prev.0 - p_cur.0);
                let mut best_i = 0usize;
                let mut best_diff = f64::INFINITY;
                for (ci, &nv) in cands.iter().enumerate() {
                    let pn = proj2d(mesh.verts[nv]);
                    let ang = (pn.1 - p_cur.1).atan2(pn.0 - p_cur.0);
                    let mut diff = ang - in_ang;
                    while diff <= 0.0 {
                        diff += std::f64::consts::TAU;
                    }
                    if diff < best_diff {
                        best_diff = diff;
                        best_i = ci;
                    }
                }
                best_i
            };
            let nxt = cands.remove(pick);
            prev = cur;
            cur = nxt;
        }
        if cur != start || loop_v.len() < 3 {
            return Err(format!(
                "inset: failed to extract closed boundary loop for region at face {rep_fi}"
            ));
        }
        raw_loops.push(loop_v);
    }

    // Simplify straight collinear runs into true-corner chains so boolean-split straight edges
    // don't artificially clamp `max_amount`, while retaining every outer vertex on the rim faces
    // to preserve 1-to-1 watertight stitching with adjacent walls.
    struct OffsetLoop {
        /// Chains of original outer vertices between consecutive true corners (including endpoints).
        chains: Vec<Vec<usize>>,
        /// Newly created inner vertices corresponding to each true corner.
        inner_verts: Vec<usize>,
        /// 2D projected coordinates of the offset inner loop.
        inner_2d: Vec<(f64, f64)>,
        /// Signed 2D area of the offset inner loop (>0 outer CCW, <0 hole CW).
        area: f64,
    }

    let mut outers: Vec<OffsetLoop> = Vec::new();
    let mut holes: Vec<OffsetLoop> = Vec::new();

    for lv in raw_loops {
        let m = lv.len();
        let orig_2d: Vec<(f64, f64)> = lv.iter().map(|&vi| proj2d(mesh.verts[vi])).collect();
        let orig_area = crate::curves::poly_area_2d(&orig_2d);
        if orig_area.abs() <= 1e-12 {
            continue;
        }

        // Identify true corners (where incoming and outgoing in-plane directions turn).
        let mut corner_indices: Vec<usize> = Vec::new();
        for i in 0..m {
            let p_prev = mesh.verts[lv[(i + m - 1) % m]];
            let p_cur = mesh.verts[lv[i]];
            let p_next = mesh.verts[lv[(i + 1) % m]];
            let e_in = p_cur - p_prev;
            let e_in = (e_in - nrm * e_in.dot(nrm)).normalized();
            let e_out = p_next - p_cur;
            let e_out = (e_out - nrm * e_out.dot(nrm)).normalized();
            if e_in.len_sq() < 0.5 || e_out.len_sq() < 0.5 || e_in.dot(e_out) < 1.0 - 1e-7 {
                corner_indices.push(i);
            }
        }
        if corner_indices.len() < 3 {
            return Err(format!(
                "inset: boundary loop for region at face {rep_fi} has fewer than 3 corners"
            ));
        }

        let nc = corner_indices.len();
        let mut chains: Vec<Vec<usize>> = Vec::with_capacity(nc);
        let mut edge_dir: Vec<Vec3> = Vec::with_capacity(nc);
        let mut edge_len: Vec<f64> = Vec::with_capacity(nc);
        for ci in 0..nc {
            let i0 = corner_indices[ci];
            let i1 = corner_indices[(ci + 1) % nc];
            let mut chain = Vec::new();
            let mut idx = i0;
            loop {
                chain.push(lv[idx]);
                if idx == i1 {
                    break;
                }
                idx = (idx + 1) % m;
            }
            let e = mesh.verts[lv[i1]] - mesh.verts[lv[i0]];
            let e = e - nrm * e.dot(nrm);
            let l = e.len();
            if !l.is_finite() || l < 1e-12 {
                return Err(format!(
                    "inset: degenerate boundary edge in region at face {rep_fi}"
                ));
            }
            edge_dir.push(e / l);
            edge_len.push(l);
            chains.push(chain);
        }

        let mut miter: Vec<Vec3> = Vec::with_capacity(nc);
        for i in 0..nc {
            let n_prev = nrm.cross(edge_dir[(i + nc - 1) % nc]);
            let n_next = nrm.cross(edge_dir[i]);
            let denom = 1.0 + n_prev.dot(n_next);
            if denom < 1e-6 {
                return Err(format!(
                    "inset: region at face {rep_fi} has a corner that folds back on itself; it cannot be offset"
                ));
            }
            miter.push((n_prev + n_next) / denom);
        }

        let mut max_amount = f64::INFINITY;
        for i in 0..nc {
            let rate = (miter[(i + 1) % nc] - miter[i]).dot(edge_dir[i]);
            if rate < -1e-12 {
                max_amount = max_amount.min(edge_len[i] / -rate);
            }
        }
        if amount >= max_amount * (1.0 - 1e-9) {
            return Err(format!(
                "inset: amount {amount} does not fit region at face {rep_fi} (a uniform border on it must be narrower than {max_amount:.6})"
            ));
        }

        let mut inner_pts3: Vec<Vec3> = Vec::with_capacity(nc);
        let mut inner_2d: Vec<(f64, f64)> = Vec::with_capacity(nc);
        for ci in 0..nc {
            let p = mesh.verts[lv[corner_indices[ci]]];
            let np = p + miter[ci] * amount + nrm * depth;
            inner_pts3.push(np);
            inner_2d.push(proj2d(np));
        }
        let new_area = crate::curves::poly_area_2d(&inner_2d);
        if new_area * orig_area <= 0.0 || new_area.abs() <= 1e-12 || loop_self_crosses_2d(&inner_2d)
        {
            return Err(format!(
                "inset: amount {amount} does not fit region at face {rep_fi} (offset boundary collapses or self-intersects)"
            ));
        }

        let inner_verts: Vec<usize> = inner_pts3.into_iter().map(|p| out.add_vert(p)).collect();
        let ol = OffsetLoop {
            chains,
            inner_verts,
            inner_2d,
            area: new_area,
        };
        if orig_area > 0.0 {
            outers.push(ol);
        } else {
            holes.push(ol);
        }
    }

    if outers.is_empty() {
        return Err(format!(
            "inset: region at face {rep_fi} has no valid outer boundary"
        ));
    }

    // Assign each offset hole to its smallest enclosing offset outer loop and validate clearance.
    let mut assigned_holes: Vec<Vec<usize>> = vec![Vec::new(); outers.len()];
    for (hi, h) in holes.iter().enumerate() {
        let mut best_outer: Option<(usize, f64)> = None;
        for (oi, o) in outers.iter().enumerate() {
            if h.inner_2d
                .iter()
                .all(|&pt| crate::curves::pt_in_poly_2d(pt, &o.inner_2d))
                && !loops_cross_2d(&h.inner_2d, &o.inner_2d)
                && best_outer.is_none_or(|(_, ba)| o.area < ba)
            {
                best_outer = Some((oi, o.area));
            }
        }
        let Some((oi, _)) = best_outer else {
            return Err(format!(
                "inset: amount {amount} does not fit region at face {rep_fi} (offset hole reaches outer border)"
            ));
        };
        assigned_holes[oi].push(hi);
    }
    for hole_group in &assigned_holes {
        for a in 0..hole_group.len() {
            for b in (a + 1)..hole_group.len() {
                let ha = &holes[hole_group[a]].inner_2d;
                let hb = &holes[hole_group[b]].inner_2d;
                if loops_cross_2d(ha, hb)
                    || crate::curves::pt_in_poly_2d(ha[0], hb)
                    || crate::curves::pt_in_poly_2d(hb[0], ha)
                {
                    return Err(format!(
                        "inset: amount {amount} does not fit region at face {rep_fi} (offset holes overlap)"
                    ));
                }
            }
        }
    }

    // Emit planar rim faces around every outer and hole boundary chain.
    // Start each rim polygon at `inner_i` so fan triangulation fans from an inner corner instead
    // of a collinear vertex along a split outer chain.
    let mut emit_rims = |ol: &OffsetLoop| {
        let nc = ol.chains.len();
        for ci in 0..nc {
            let next_ci = (ci + 1) % nc;
            let mut poly: SmallVec<[usize; 4]> = SmallVec::with_capacity(ol.chains[ci].len() + 2);
            poly.push(ol.inner_verts[ci]);
            poly.extend_from_slice(&ol.chains[ci]);
            poly.push(ol.inner_verts[next_ci]);
            let rim_fi = out.add_face(poly, op_id, Some("rim"));
            out.faces[rim_fi].mat_id = mat_id;
        }
    };
    for o in &outers {
        emit_rims(o);
    }
    for h in &holes {
        emit_rims(h);
    }

    // Merge tags from the representative face + "inner".
    let mut inner_tags = rep.tags.clone();
    if !inner_tags.iter().any(|t| t == "inner") {
        inner_tags.push("inner".into());
    }

    // Emit triangulated (or single-polygon when hole-free & convex) inner face(s).
    for (o, h_indices) in outers.iter().zip(assigned_holes) {
        if h_indices.is_empty() && is_strictly_convex_ccw_2d(&o.inner_2d) {
            let inner_fi = out.add_face_with_tags(
                SmallVec::from_slice(&o.inner_verts),
                op_id,
                Some(lineage),
                &inner_tags,
            );
            out.faces[inner_fi].mat_id = mat_id;
            continue;
        }
        let hole_loops: Vec<crate::curves::HoleLoop2d> = h_indices
            .into_iter()
            .map(|hi| (holes[hi].inner_2d.clone(), holes[hi].inner_verts.clone()))
            .collect();
        let tris = crate::curves::triangulate_polygon_with_holes_2d(
            &o.inner_2d,
            &o.inner_verts,
            &hole_loops,
        );
        if tris.is_empty() {
            return Err(format!(
                "inset: failed to triangulate offset region at face {rep_fi}"
            ));
        }
        for [a, b, c] in tris {
            let inner_fi = out.add_face_with_tags(
                smallvec![a, b, c],
                op_id,
                Some(lineage),
                &inner_tags,
            );
            out.faces[inner_fi].mat_id = mat_id;
        }
    }

    Ok(())
}

fn is_strictly_convex_ccw_2d(pts: &[(f64, f64)]) -> bool {
    let n = pts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let c = pts[(i + 2) % n];
        let cross = (b.0 - a.0) * (c.1 - b.1) - (b.1 - a.1) * (c.0 - b.0);
        if cross <= 1e-12 {
            return false;
        }
    }
    true
}

/// Exact polyhedral edge bevel supporting:
/// - Vertical edges on box/prismatic solids (exact circular corner fillet with `segments`)
/// - Top / bottom / outer rim edges on boxes, prisms, and cylinders (exact chamfer/fillet profile)
/// - General sharp-edge bevels on arbitrary convex/manifold polyhedra.
pub fn bevel_edges(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    bevel_edges_with_warning(mesh, sel, width, segments, op_id).map(|(m, _)| m)
}

/// Sample `segments + 1` points `(u, v)` along the unit superellipse quadrant `u^r + v^r = 1`
/// from `(1.0, 0.0)` at `s = 0` to `(0.0, 1.0)` at `s = segments` (`r = -2 * ln(2) / ln(shape)`).
///
/// For `shape == 0.5` (`r = 2.0`), uses exact circular angle spacing `(cos, sin)`.
/// For `shape != 0.5`, uses equal-arc-length resampling across the superellipse so flatter ends
/// (`shape > 0.5`, G2 zero-curvature joins) receive well-distributed segments (#898).
fn superellipse_arc_points(segments: usize, shape: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(segments + 1);
    if segments <= 1 {
        out.push((1.0, 0.0));
        out.push((0.0, 1.0));
        return out;
    }
    if (shape - 0.5).abs() <= 1e-12 {
        for s in 0..=segments {
            let a = (s as f64) / (segments as f64) * PI * 0.5;
            out.push((a.cos(), a.sin()));
        }
        return out;
    }
    let r = -2.0 * std::f64::consts::LN_2 / shape.ln();
    const FINE: usize = 256;
    let mut fine: Vec<(f64, f64)> = Vec::with_capacity(FINE + 1);
    let mut cum: Vec<f64> = Vec::with_capacity(FINE + 1);
    cum.push(0.0);
    for i in 0..=FINE {
        let pt = if i == 0 {
            (1.0, 0.0)
        } else if i == FINE {
            (0.0, 1.0)
        } else {
            let a = (i as f64) / (FINE as f64) * PI * 0.5;
            let (s, c) = a.sin_cos();
            let scale = (c.powf(r) + s.powf(r)).powf(-1.0 / r);
            (c * scale, s * scale)
        };
        if let Some(&prev) = fine.last() {
            let ds = (pt.0 - prev.0).hypot(pt.1 - prev.1);
            cum.push(cum.last().copied().unwrap_or(0.0) + ds);
        }
        fine.push(pt);
    }
    let total = cum.last().copied().unwrap_or(1.0).max(1e-12);
    out.push((1.0, 0.0));
    for s in 1..segments {
        let target = total * (s as f64) / (segments as f64);
        let idx = cum.partition_point(|&d| d < target).saturating_sub(1).min(FINE - 1);
        let seg_l = (cum[idx + 1] - cum[idx]).max(1e-12);
        let frac = ((target - cum[idx]) / seg_l).clamp(0.0, 1.0);
        let a = fine[idx];
        let b = fine[idx + 1];
        out.push((a.0 + (b.0 - a.0) * frac, a.1 + (b.1 - a.1) * frac));
    }
    out.push((0.0, 1.0));
    out
}

/// Bevel selected edges, optionally returning a non-fatal warning (e.g. when `segments > 1`
/// is requested on the general 1-segment chamfer fallback).
pub fn bevel_edges_with_warning(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    bevel_edges_with_shape(mesh, sel, width, segments, 0.5, op_id)
}

/// Bevel selected edges with a configurable superellipse profile `shape` in `(0.0, 1.0)`
/// (`0.5` = circular arc, `0.25` = chamfer, `> 0.5` = G2 zero-curvature-at-ends squircle, #898).
pub fn bevel_edges_with_shape(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    shape: f64,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    if !width.is_finite() || width <= 0.0 {
        return Err(format!("bevel: width must be finite and > 0 (got {width})"));
    }
    if !shape.is_finite() || shape <= 0.0 || shape >= 1.0 {
        return Err(format!(
            "bevel: shape must be strictly between 0 and 1 (got {shape}; 0.5 is circular)"
        ));
    }
    let (out, warning) = bevel_edges_unchecked(mesh, sel, width, segments, shape, op_id)?;
    // Never trade a closed solid for an open or non-manifold one. When the edges leave
    // almost no room (the width collapses to ~0), the chamfer can tear the surface instead.
    let before = crate::invariants::MeshInvariants::compute(mesh);
    if before.watertight && before.non_manifold_edges == 0 {
        let after = crate::invariants::MeshInvariants::compute(&out);
        if !after.watertight || after.non_manifold_edges > 0 {
            let room = warning
                .as_deref()
                .filter(|w| w.contains("clamped to"))
                .map(|_| " (there is almost no room between these edges)")
                .unwrap_or("");
            return Err(format!(
                "bevel: width={width} would leave an open surface ({} boundary, {} non-manifold edges){room}; \
                 use a smaller width, select fewer edges, or bevel before adding fine detail",
                after.boundary_edges, after.non_manifold_edges
            ));
        }
        // A width squeezed by neighbouring edges can also fold faces through each other (#241).
        // Only then is the (costlier) self-intersection test run, and only a bevel that turns a
        // clean input into a self-intersecting one is rejected.
        if warning.as_deref().is_some_and(|w| w.contains("clamped to")) {
            use crate::boolean::{
                check_self_intersections_with_witness, OverlapCheck, SELF_INTERSECTION_BUDGET,
            };
            if let (OverlapCheck::Overlap, at) =
                check_self_intersections_with_witness(&out, SELF_INTERSECTION_BUDGET)
            {
                if check_self_intersections_with_witness(mesh, SELF_INTERSECTION_BUDGET).0
                    == OverlapCheck::Clear
                {
                    let near = at
                        .filter(|p| p.is_finite())
                        .map(|p| format!(" near ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z))
                        .unwrap_or_default();
                    return Err(format!(
                        "bevel: width={width} folds faces through each other{near} (there is almost no room between \
                         these edges); use a smaller width, select fewer edges, or bevel before adding fine detail"
                    ));
                }
            }
        }
    }
    Ok((out, warning))
}

fn bevel_edges_unchecked(
    mesh: &PolyMesh,
    sel: &EdgeSelector,
    width: f64,
    segments: usize,
    shape: f64,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    if width <= 1e-7 {
        return Ok((mesh.clone(), None));
    }
    let mut warnings: Vec<String> = Vec::new();
    let custom_shape = (shape - 0.5).abs() > 1e-12;
    let is_rim_or_vert = matches!(
        sel,
        EdgeSelector::Vertical | EdgeSelector::TopRim | EdgeSelector::BottomRim | EdgeSelector::OuterRim
    );
    let max_segs = if is_rim_or_vert || custom_shape { 32 } else { 8 };
    let clamped_segs = segments.clamp(1, max_segs);
    if segments != clamped_segs {
        warnings.push(format!(
            "bevel: segs={segments} clamped to {clamped_segs} (supported range 1..={max_segs})"
        ));
    }
    let segments = clamped_segs;
    let edges = sel.select(mesh);
    if edges.is_empty() {
        return Err("bevel: edge selector matched 0 edges".into());
    }

    let join_warnings = |ws: Vec<String>| -> Option<String> {
        if ws.is_empty() {
            None
        } else {
            Some(ws.join("; "))
        }
    };

    // Specialized exact path 1: Vertical edges of a Z-prism/box (with or without holes)
    if matches!(sel, EdgeSelector::Vertical) {
        if let Some((filleted, clamped_w)) =
            try_bevel_vertical_prism(mesh, width, segments, shape, op_id)
        {
            if let Some(w_used) = clamped_w {
                warnings.push(format!(
                    "bevel: width={width} clamped to {w_used:.4} to fit edge geometry"
                ));
            }
            return Ok((filleted, join_warnings(warnings)));
        }
    }

    // Specialized exact path 2: TopRim / BottomRim / OuterRim on a Z-prism/box/cylinder
    if matches!(
        sel,
        EdgeSelector::TopRim | EdgeSelector::BottomRim | EdgeSelector::OuterRim
    ) {
        let do_top = matches!(sel, EdgeSelector::TopRim | EdgeSelector::OuterRim);
        let do_bot = matches!(sel, EdgeSelector::BottomRim | EdgeSelector::OuterRim);
        if let Some((mut beveled, clamped_w, skipped_holes)) =
            try_bevel_z_rims(mesh, width, segments, shape, do_top, do_bot, op_id)
        {
            if let Some(w_used) = clamped_w {
                warnings.push(format!(
                    "bevel: width={width} clamped to {w_used:.4} to fit edge geometry"
                ));
            }
            if skipped_holes > 0 {
                let plural = if skipped_holes == 1 { "rim" } else { "rims" };
                let (sel_name, hint) = match sel {
                    EdgeSelector::TopRim => ("top_rim", "between(top, sides)"),
                    EdgeSelector::BottomRim => ("bottom_rim", "between(bottom, sides)"),
                    _ => ("outer_rim", "between(top, sides) and between(bottom, sides)"),
                };
                warnings.push(format!(
                    "bevel: {sel_name} skipped {skipped_holes} hole {plural}; use {hint} to bevel hole rims too"
                ));
            }
            // Intersect with the original as the left operand to retain its faces
            // and material boundaries, including boundaries inside a planar cap.
            let base_material = mesh.faces[0].mat_id;
            if mesh.faces.iter().any(|face| face.mat_id != base_material) {
                beveled = boolean_op(mesh, &beveled, BoolOp::Intersect, None, op_id)?;
            } else if base_material != 0 {
                for face in &mut beveled.faces {
                    face.mat_id = base_material;
                }
            }
            return Ok((beveled, join_warnings(warnings)));
        }
    }

    // When a non-circular superellipse shape is requested on arbitrary edges, use the profiled
    // superellipse bevel engine directly before falling back to general conic bevel.
    if custom_shape {
        if let Ok((out, sizes)) = crate::bevel_pro::bevel_edge_pairs_profiled(
            mesh,
            &edges,
            width,
            crate::bevel_pro::BevelMeasure::Offset,
            segments,
            shape,
            Some(1e-4),
            op_id,
        ) {
            if sizes.applied < width - 1e-9 {
                warnings.push(format!(
                    "bevel: width={width} clamped to {:.4} to fit edge geometry",
                    sizes.applied
                ));
            }
            return Ok((out, join_warnings(warnings)));
        }
    }

    // General path: chamfer/fillet arbitrary selected edges via vertex-split, rational conic rails & corner patches
    let (out, clamped_w, fell_back) =
        bevel_general_polyhedron_multi(mesh, &edges, width, segments, op_id)?;
    if fell_back {
        warnings.push(
            "bevel: multi-segment fillet pinched on tight junction; fell back to 1-segment chamfer"
                .into(),
        );
    }
    if let Some(w_used) = clamped_w {
        warnings.push(format!(
            "bevel: width={width} clamped to {w_used:.4} to fit edge geometry"
        ));
    }
    Ok((out, join_warnings(warnings)))
}

fn simplify_collinear_2d(pts: &[(f64, f64)], rel_eps: f64) -> Vec<(f64, f64)> {
    let mut cur: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &p in pts {
        if cur
            .last()
            .is_none_or(|&q| (p.0 - q.0).hypot(p.1 - q.1) > 1e-12)
        {
            cur.push(p);
        }
    }
    if cur.len() > 1
        && cur
            .last()
            .is_some_and(|&last| (cur[0].0 - last.0).hypot(cur[0].1 - last.1) <= 1e-12)
    {
        cur.pop();
    }
    let mut changed = true;
    while changed && cur.len() >= 3 {
        changed = false;
        let n = cur.len();
        let mut next_pts = Vec::with_capacity(n);
        for i in 0..n {
            let a = cur[(i + n - 1) % n];
            let b = cur[i];
            let c = cur[(i + 1) % n];
            let dx1 = b.0 - a.0;
            let dy1 = b.1 - a.1;
            let dx2 = c.0 - b.0;
            let dy2 = c.1 - b.1;
            let l1 = dx1.hypot(dy1);
            let l2 = dx2.hypot(dy2);
            if l1 < 1e-12 || l2 < 1e-12 {
                changed = true;
                continue;
            }
            let cross = (dx1 * dy2 - dy1 * dx2).abs();
            let dot = dx1 * dx2 + dy1 * dy2;
            if cross <= rel_eps * l1 * l2 && dot > 0.0 {
                changed = true;
                continue;
            }
            next_pts.push(b);
        }
        cur = next_pts;
    }
    cur
}

fn point_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if ((yi > p.1) != (yj > p.1)) && (p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn poly_has_self_intersection_2d(poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if segs_properly_intersect(a, b, poly[j], poly[(j + 1) % n]) {
                return true;
            }
        }
    }
    false
}

/// Split a closed polygon at its proper self-crossings and return the largest resulting simple
/// loop whose signed area has the same sign as `orient`. Returns `None` if no such loop exists.
fn largest_simple_loop_2d(poly: &[(f64, f64)], orient: f64) -> Option<Vec<(f64, f64)>> {
    let mut stack: Vec<Vec<(f64, f64)>> = vec![poly.to_vec()];
    let mut best: Option<(f64, Vec<(f64, f64)>)> = None;
    // Every split removes one crossing and both halves are strictly shorter, so this is bounded.
    let mut guard = 4 * poly.len() + 16;
    while let Some(p) = stack.pop() {
        if guard == 0 {
            return None;
        }
        guard -= 1;
        let n = p.len();
        if n < 3 {
            continue;
        }
        let mut hit = None;
        'scan: for i in 0..n {
            let a = p[i];
            let b = p[(i + 1) % n];
            for j in (i + 2)..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                if segs_properly_intersect(a, b, p[j], p[(j + 1) % n]) {
                    hit = Some((i, j));
                    break 'scan;
                }
            }
        }
        match hit {
            None => {
                let area = poly_area_2d(&p);
                if area * orient > 1e-12 && best.as_ref().is_none_or(|(ba, _)| area.abs() > *ba) {
                    best = Some((area.abs(), p));
                }
            }
            Some((i, j)) => {
                let (a, b) = (p[i], p[(i + 1) % n]);
                let (c, d) = (p[j], p[(j + 1) % n]);
                let r = (b.0 - a.0, b.1 - a.1);
                let s = (d.0 - c.0, d.1 - c.1);
                let den = r.0 * s.1 - r.1 * s.0;
                if den.abs() < 1e-300 {
                    return None;
                }
                let t = ((c.0 - a.0) * s.1 - (c.1 - a.1) * s.0) / den;
                let x = (a.0 + t * r.0, a.1 + t * r.1);
                let mut l1 = Vec::with_capacity(j - i + 1);
                l1.push(x);
                l1.extend_from_slice(&p[i + 1..=j]);
                let mut l2 = Vec::with_capacity(n - (j - i) + 1);
                l2.push(x);
                l2.extend_from_slice(&p[j + 1..]);
                l2.extend_from_slice(&p[..=i]);
                stack.push(l1);
                stack.push(l2);
            }
        }
    }
    best.map(|(_, p)| p)
}

/// True when every vertex of `offset` lies at least `|dist|` (minus a small tolerance) from every
/// edge of the source polygon `src`, i.e. the offset loop never cuts a wall thinner than `|dist|`.
fn offset_loop_clears_boundary_2d(offset: &[(f64, f64)], src: &[(f64, f64)], dist: f64) -> bool {
    let n = src.len();
    let min_d = dist.abs() - 1e-7 * dist.abs().max(1e-9);
    let min_d2 = min_d.max(0.0) * min_d.max(0.0);
    offset.iter().all(|&p| {
        (0..n).all(|i| {
            let a = src[i];
            let b = src[(i + 1) % n];
            let ab = (b.0 - a.0, b.1 - a.1);
            let len_sq = ab.0 * ab.0 + ab.1 * ab.1;
            let t = if len_sq < 1e-24 {
                0.0
            } else {
                (((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / len_sq).clamp(0.0, 1.0)
            };
            let dx = a.0 + t * ab.0 - p.0;
            let dy = a.1 + t * ab.1 - p.1;
            dx * dx + dy * dy >= min_d2
        })
    })
}

fn loops_disjoint_and_contained(outer: &[(f64, f64)], hole: &[(f64, f64)]) -> bool {
    if hole.is_empty() || outer.len() < 3 {
        return false;
    }
    if !hole.iter().all(|&p| point_in_poly_2d(p, outer)) {
        return false;
    }
    let no = outer.len();
    let nh = hole.len();
    for i in 0..no {
        let a = outer[i];
        let b = outer[(i + 1) % no];
        for j in 0..nh {
            if segs_properly_intersect(a, b, hole[j], hole[(j + 1) % nh]) {
                return false;
            }
        }
    }
    true
}

struct ZPrismFootprint {
    z0: f64,
    z1: f64,
    outer: Vec<(f64, f64)>,
    holes: Vec<Vec<(f64, f64)>>,
}

/// Extract the 2D footprint if `mesh` is a watertight axis-aligned Z-prism
/// (possibly with triangulated caps and up to 32 inner through-holes).
fn extract_z_prism_footprint(mesh: &PolyMesh) -> Option<ZPrismFootprint> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return None;
    }
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    let h = z1 - z0;
    if h < 1e-9 {
        return None;
    }
    let z_tol = (1e-4 * h).max(1e-9);

    let mut top_faces: Vec<usize> = Vec::new();
    let mut bot_count = 0usize;
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() < 3 {
            return None;
        }
        let all_top = f
            .verts
            .iter()
            .all(|&vi| (mesh.verts[vi].z - z1).abs() < z_tol);
        let all_bot = f
            .verts
            .iter()
            .all(|&vi| (mesh.verts[vi].z - z0).abs() < z_tol);
        let fnrm = mesh.face_normal(fi);
        if all_top && (fnrm.z > 0.99 || fnrm.len_sq() < 1e-12) {
            top_faces.push(fi);
        } else if all_bot && (fnrm.z < -0.99 || fnrm.len_sq() < 1e-12) {
            bot_count += 1;
        } else {
            let vertical_face = fnrm.z.abs() < 0.02 || fnrm.len_sq() < 1e-12;
            let verts_on_caps = f.verts.iter().all(|&vi| {
                (mesh.verts[vi].z - z0).abs() < z_tol || (mesh.verts[vi].z - z1).abs() < z_tol
            });
            if !vertical_face || !verts_on_caps {
                return None;
            }
        }
    }
    if top_faces.is_empty() || bot_count == 0 {
        return None;
    }

    let mut top_dir: HashSet<(usize, usize)> = HashSet::new();
    for &fi in &top_faces {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let u = fv[i];
            let v = fv[(i + 1) % k];
            if u != v {
                top_dir.insert((u, v));
            }
        }
    }

    let mut next_v: HashMap<usize, usize> = HashMap::new();
    for &(u, v) in &top_dir {
        if !top_dir.contains(&(v, u)) && next_v.insert(u, v).is_some() {
            return None; // non-manifold boundary pinch on top cap
        }
    }
    if next_v.is_empty() {
        return None;
    }

    let mut starts: Vec<usize> = next_v.keys().copied().collect();
    starts.sort_unstable();
    let mut visited: HashSet<usize> = HashSet::new();
    let mut outer_ccw: Option<Vec<(f64, f64)>> = None;
    let mut holes_cw: Vec<Vec<(f64, f64)>> = Vec::new();
    let rel_eps = 1e-7;

    for s in starts {
        if visited.contains(&s) {
            continue;
        }
        let mut loop_v = Vec::new();
        let mut cur = s;
        while !visited.contains(&cur) {
            visited.insert(cur);
            loop_v.push((mesh.verts[cur].x, mesh.verts[cur].y));
            cur = *next_v.get(&cur)?;
        }
        if cur != s {
            return None;
        }
        let simp = simplify_collinear_2d(&loop_v, rel_eps);
        if simp.len() < 3 {
            return None;
        }
        let area = poly_area_2d(&simp);
        if area > 1e-12 {
            if outer_ccw.is_some() {
                return None; // multiple disconnected islands
            }
            outer_ccw = Some(simp);
        } else if area < -1e-12 {
            holes_cw.push(simp);
        } else {
            return None;
        }
    }

    if holes_cw.len() > 32 {
        return None;
    }
    let outer = outer_ccw?;
    Some(ZPrismFootprint {
        z0,
        z1,
        outer,
        holes: holes_cw,
    })
}

/// Left-hand 2D polygon offset by `dist` (inward for CCW outer polygons, outward-into-solid for CW holes).
/// Trims locally inverted short edges (e.g. corner fillets with `radius <= dist`) cleanly.
fn offset_polygon_2d(pts: &[(f64, f64)], dist: f64) -> Option<Vec<(f64, f64)>> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    // Each active line: (origin on offset line, unit direction vector)
    let mut lines: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(n);
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let len = dx.hypot(dy);
        if len < 1e-12 {
            continue;
        }
        let dir = (dx / len, dy / len);
        let left_n = (-dir.1, dir.0);
        lines.push(((a.0 + left_n.0 * dist, a.1 + left_n.1 * dist), dir));
    }
    let orig_area = poly_area_2d(pts);

    for _iter in 0..=n {
        let m = lines.len();
        if m < 3 {
            return None;
        }
        let mut merged_parallel = false;
        let mut q: Vec<(f64, f64)> = Vec::with_capacity(m);
        for i in 0..m {
            let j = (i + 1) % m;
            let (o1, d1) = lines[i];
            let (o2, d2) = lines[j];
            let det = d1.0 * d2.1 - d1.1 * d2.0;
            if det.abs() < 1e-9 {
                if d1.0 * d2.0 + d1.1 * d2.1 > 0.0 {
                    lines.remove(j);
                    merged_parallel = true;
                    break;
                } else {
                    return None;
                }
            }
            let diff = (o2.0 - o1.0, o2.1 - o1.1);
            let t = (diff.0 * d2.1 - diff.1 * d2.0) / det;
            q.push((o1.0 + t * d1.0, o1.1 + t * d1.1));
        }
        if merged_parallel {
            continue;
        }

        let mut drop_idx = None;
        for i in 0..m {
            let p_start = q[(i + m - 1) % m];
            let p_end = q[i];
            let dir = lines[i].1;
            let proj = (p_end.0 - p_start.0) * dir.0 + (p_end.1 - p_start.1) * dir.1;
            if proj <= 1e-9 {
                drop_idx = Some(i);
                break;
            }
        }
        if let Some(idx) = drop_idx {
            lines.remove(idx);
            continue;
        }

        let ordered: Vec<(f64, f64)> = (0..m).map(|i| q[(i + m - 1) % m]).collect();
        let simp = simplify_collinear_2d(&ordered, 1e-7);
        if simp.len() < 3 {
            return None;
        }
        let new_area = poly_area_2d(&simp);
        let area_flipped =
            (orig_area > 0.0 && new_area <= 1e-12) || (orig_area < 0.0 && new_area >= -1e-12);
        let self_crossing = poly_has_self_intersection_2d(&simp);
        if area_flipped && !self_crossing {
            return None;
        }
        if self_crossing {
            // Non-adjacent offset fronts can cross without any single edge inverting, e.g. a
            // gear tooth whose neck is narrower than `2 * dist` while its flank above is wider
            // (#767). Split the bow-tie at its crossings, keep the main loop, and leave the
            // pinched-off tooth stubs solid after checking minimum wall clearance.
            let main = largest_simple_loop_2d(&simp, orig_area)?;
            let main = simplify_collinear_2d(&main, 1e-7);
            if main.len() < 3 || !offset_loop_clears_boundary_2d(&main, pts, dist) {
                return None;
            }
            return Some(main);
        }
        return Some(simp);
    }
    None
}

/// Exact 2D corner-fillet + Z-extrusion for vertical edges of an axis-aligned Z-prism/box
/// (including triangulated prisms and prisms with inner through-holes).
/// Match faces of `dst` against candidate curved analytic surfaces (exact vertex distance +
/// normal agreement) and assign one deduplicated `SurfaceRef` per matching candidate.
fn tag_matching_curved_surfaces(dst: &mut PolyMesh, candidates: &[(AnalyticSurface, bool)]) {
    if candidates.is_empty() || dst.faces.is_empty() {
        return;
    }
    let bb = dst.aabb();
    if !bb.is_valid() {
        return;
    }
    let tol = 1e-4 * bb.size().len().max(1.0);
    let mut assigned_ids: Vec<Option<u32>> = vec![None; candidates.len()];
    for fi in 0..dst.faces.len() {
        let fnrm = dst.face_normal(fi);
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let c = dst.face_centroid(fi);
        for (ci, &(surf, same_sense)) in candidates.iter().enumerate() {
            if !surf.is_valid() {
                continue;
            }
            let n_surf = surf.oriented_normal(c, same_sense);
            if fnrm.dot(n_surf) < 0.85 {
                continue;
            }
            let all_on = dst.faces[fi]
                .verts
                .iter()
                .all(|&vi| surf.signed_distance(dst.verts[vi]).abs() <= tol);
            if all_on {
                let sid = match assigned_ids[ci] {
                    Some(id) => id,
                    None => {
                        let id = dst.add_surface(surf);
                        assigned_ids[ci] = Some(id);
                        id
                    }
                };
                dst.faces[fi].surface = Some(SurfaceRef::new(sid, same_sense));
                break;
            }
        }
    }
}

/// Tag all remaining untagged planar faces of `dst` with exact [`AnalyticSurface::Plane`] entries.
fn tag_untagged_planar_faces(dst: &mut PolyMesh) {
    for fi in 0..dst.faces.len() {
        if dst.faces[fi].surface.is_some() {
            continue;
        }
        let n = dst.face_normal(fi);
        if n.len_sq() < 0.5 || dst.faces[fi].verts.len() < 3 {
            continue;
        }
        let p0 = dst.verts[dst.faces[fi].verts[0]];
        let max_dev = dst.faces[fi]
            .verts
            .iter()
            .map(|&vi| (dst.verts[vi] - p0).dot(n).abs())
            .fold(0.0_f64, f64::max);
        if max_dev <= 1e-6 {
            let sid = dst.add_surface(AnalyticSurface::plane(p0, n));
            dst.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
}

/// Collect unique `(Cylinder, same_sense)` pairs present on `mesh`'s faces for Z-aligned cylinders.
fn collect_z_cylinder_surfaces(mesh: &PolyMesh) -> Vec<(AnalyticSurface, bool)> {
    let mut out: Vec<(AnalyticSurface, bool)> = Vec::new();
    let mut seen: Vec<(u32, bool)> = Vec::new();
    for f in &mesh.faces {
        if let Some(sr) = f.surface {
            if seen.contains(&(sr.id, sr.same_sense)) {
                continue;
            }
            if let Some(&surf) = mesh.surfaces.get(sr.id as usize) {
                if let AnalyticSurface::Cylinder { axis, .. } = surf {
                    if axis.z.abs() > 1.0 - 1e-7 {
                        seen.push((sr.id, sr.same_sense));
                        out.push((surf, sr.same_sense));
                    }
                }
            }
        }
    }
    out
}

fn try_bevel_vertical_prism(
    mesh: &PolyMesh,
    radius: f64,
    segments: usize,
    shape: f64,
    op_id: u32,
) -> Option<(PolyMesh, Option<f64>)> {
    let custom_shape = (shape - 0.5).abs() > 1e-12;
    let arc_uv = if custom_shape && segments > 1 {
        superellipse_arc_points(segments, shape)
    } else {
        Vec::new()
    };
    let ZPrismFootprint {
        z0,
        z1,
        outer: poly,
        holes,
    } = extract_z_prism_footprint(mesh)?;
    let n = poly.len();
    let mut rounded: Vec<(f64, f64)> = Vec::with_capacity(n * (segments + 1));
    let mut fillet_cyls: Vec<(AnalyticSurface, bool)> = Vec::new();
    let z_mid = 0.5 * (z0 + z1);
    let cos_sharp_thresh = 20.0_f64.to_radians().cos();
    let mut beveled_any = false;
    let mut min_clamped_d: Option<f64> = None;

    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (prev.0 - curr.0, prev.1 - curr.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = e1.0.hypot(e1.1);
        let l2 = e2.0.hypot(e2.1);
        if l1 < 1e-6 || l2 < 1e-6 {
            return None;
        }
        let u1 = (e1.0 / l1, e1.1 / l1);
        let u2 = (e2.0 / l2, e2.1 / l2);
        // Skip nearly straight / smooth-curve vertices (turning angle < 20 deg)
        let cos_turn = -(u1.0 * u2.0 + u1.1 * u2.1);
        if cos_turn > cos_sharp_thresh {
            rounded.push(curr);
            continue;
        }
        beveled_any = true;

        // Two rounded corners can share an edge, so each may take up to half of it; at exactly
        // half, the two arcs meet and the edge disappears (a stadium end).
        let d = radius.min(l1 * 0.5).min(l2 * 0.5);
        if d < radius - 1e-9 {
            min_clamped_d = Some(min_clamped_d.map_or(d, |m| m.min(d)));
        }
        let p_start = (curr.0 + u1.0 * d, curr.1 + u1.1 * d);
        let p_end = (curr.0 + u2.0 * d, curr.1 + u2.1 * d);

        if segments == 1 {
            rounded.push(p_start);
            rounded.push(p_end);
        } else if custom_shape {
            // Superellipse corner curve in local `(u1, u2)` frame anchored at `opp = curr + u1*d + u2*d`.
            let opp = (curr.0 + (u1.0 + u2.0) * d, curr.1 + (u1.1 + u2.1) * d);
            for &(u, v) in &arc_uv {
                // `(1, 0) -> p_start = opp - u2*d`; `(0, 1) -> p_end = opp - u1*d`.
                rounded.push((
                    opp.0 - u2.0 * (d * u) - u1.0 * (d * v),
                    opp.1 - u2.1 * (d * u) - u1.1 * (d * v),
                ));
            }
        } else {
            // Circular fillet tangent to both edges at p_start and p_end
            let dot = (u1.0 * u2.0 + u1.1 * u2.1).clamp(-0.999, 0.999);
            let half_angle = dot.acos() * 0.5;
            let tan_half = half_angle.tan();
            let arc_r = d * tan_half;
            // Bisector direction pointing inward
            let bis = (u1.0 + u2.0, u1.1 + u2.1);
            let bl = bis.0.hypot(bis.1);
            if bl < 1e-6 {
                rounded.push(p_start);
                rounded.push(p_end);
                continue;
            }
            let dist_c = d / half_angle.cos();
            let center = (
                curr.0 + (bis.0 / bl) * dist_c,
                curr.1 + (bis.1 / bl) * dist_c,
            );
            if segments >= 3 && arc_r > 1e-7 {
                // CCW outer loop: convex corner turns left (`u2 × u1 > 0`), concave turns right.
                let cross_z = u2.0 * u1.1 - u2.1 * u1.0;
                let same_sense = cross_z >= 0.0;
                fillet_cyls.push((
                    AnalyticSurface::cylinder(Vec3::new(center.0, center.1, z_mid), Vec3::Z, arc_r),
                    same_sense,
                ));
            }
            let a0 = (p_start.1 - center.1).atan2(p_start.0 - center.0);
            let mut a1 = (p_end.1 - center.1).atan2(p_end.0 - center.0);
            let mut da = a1 - a0;
            while da > PI {
                da -= 2.0 * PI;
            }
            while da < -PI {
                da += 2.0 * PI;
            }
            a1 = a0 + da;
            for s in 0..=segments {
                let t = (s as f64) / (segments as f64);
                let a = a0 + (a1 - a0) * t;
                rounded.push((center.0 + arc_r * a.cos(), center.1 + arc_r * a.sin()));
            }
        }
    }
    if !beveled_any {
        return None;
    }
    let rounded = simplify_collinear_2d(&rounded, 1e-8);
    if rounded.len() < 3 || poly_has_self_intersection_2d(&rounded) {
        return None;
    }
    for hole in &holes {
        if !loops_disjoint_and_contained(&rounded, hole) {
            return None;
        }
    }
    let mut res = if holes.is_empty() {
        make_extrude_2d(&rounded, z0, z1, op_id).ok()?
    } else {
        make_extrude_2d_with_holes(&rounded, &holes, z0, z1, op_id).ok()?
    };
    // Preserve exact analytic cylinders on both newly filleted corners (segs >= 3) and inherited
    // vertical cylindrical walls/bores from the source mesh.
    fillet_cyls.extend(collect_z_cylinder_surfaces(mesh));
    tag_matching_curved_surfaces(&mut res, &fillet_cyls);
    res.tag_all_faces("bevel");
    if mesh.materials.len() == 1 {
        res.assign_material(mesh.materials[0].clone(), None);
    } else if mesh.materials.len() > 1 {
        transfer_face_materials(mesh, &mut res);
    }
    res.smooth_angle_deg = mesh.smooth_angle_deg;
    res.weighted_normals = mesh.weighted_normals;
    res.pivot = mesh.pivot;
    res.render_meta = mesh.render_meta.clone();
    Some((res, min_clamped_d))
}

/// Give every face of `dst` (rebuilt from `src`, e.g. a re-extruded prism) the material of the
/// closest `src` face facing the same way (#173: vertical bevel dropped per-face materials).
fn transfer_face_materials(src: &PolyMesh, dst: &mut PolyMesh) {
    dst.materials = src.materials.clone();
    let info = |m: &PolyMesh, fi: usize| -> (Vec3, Vec3) {
        let f = &m.faces[fi];
        let mut c = Vec3::ZERO;
        for &v in &f.verts {
            c += m.verts[v];
        }
        (c / f.verts.len().max(1) as f64, m.face_normal(fi))
    };
    let src_info: Vec<(Vec3, Vec3, u16)> = (0..src.faces.len())
        .map(|fi| {
            let (c, n) = info(src, fi);
            (c, n, src.faces[fi].mat_id)
        })
        .collect();
    for fi in 0..dst.faces.len() {
        let (c, n) = info(dst, fi);
        let mut best: Option<(f64, u16)> = None;
        for &(sc, sn, mid) in &src_info {
            // Prefer faces facing the same way; break ties by distance.
            let facing = n.dot(sn);
            if facing < 0.5 {
                continue;
            }
            let d = (sc - c).len_sq() * (2.0 - facing);
            if best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, mid));
            }
        }
        if let Some((_, mid)) = best {
            dst.faces[fi].mat_id = mid;
        }
    }
}

type ZPrismRing = (Vec<(f64, f64)>, f64);
type TaggedZPrismRing<'a> = (Vec<(f64, f64)>, f64, &'a str);

/// Extract ordered horizontal rings `(poly_xy, z)` from bottom face to top face on a Z-prism
/// (including prisms that already have a top or bottom bevel!). Returns `None` if mesh is not a layered Z-prism.
fn extract_z_prism_rings(
    mesh: &PolyMesh,
    bot_fi: usize,
    top_fi: usize,
    z_tol: f64,
) -> Option<Vec<ZPrismRing>> {
    let bot_raw = &mesh.faces[bot_fi].verts;
    let top_raw = &mesh.faces[top_fi].verts;
    let n = bot_raw.len();
    if n < 3 || top_raw.len() != n {
        return None;
    }
    // Bottom face normal points -Z, so reversing gives CCW order looking from +Z
    let mut cur_ring: Vec<usize> = bot_raw.iter().rev().copied().collect();
    let mut visited_faces = vec![false; mesh.faces.len()];
    visited_faces[bot_fi] = true;
    visited_faces[top_fi] = true;

    // Build fast edge -> incident faces lookup
    let adj = mesh.build_adjacency();
    let mut rings: Vec<(Vec<(f64, f64)>, f64)> = Vec::new();
    let ring_to_xy_z = |ring: &[usize]| -> Option<(Vec<(f64, f64)>, f64)> {
        let z = mesh.verts[ring[0]].z;
        let mut pts = Vec::with_capacity(ring.len());
        for &vi in ring {
            let p = mesh.verts[vi];
            if (p.z - z).abs() > z_tol {
                return None;
            }
            pts.push((p.x, p.y));
        }
        Some((pts, z))
    };
    rings.push(ring_to_xy_z(&cur_ring)?);

    let top_set: HashSet<usize> = top_raw.iter().copied().collect();
    for _step in 0..64 {
        if cur_ring.iter().all(|v| top_set.contains(v)) {
            break;
        }
        let mut next_ring = vec![usize::MAX; n];
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            let inc = adj.edge_faces.get(&edge_key(u, v))?;
            let quad_fi = *inc.iter().find(|&&fi| !visited_faces[fi])?;
            let qv = &mesh.faces[quad_fi].verts;
            if qv.len() != 4 {
                return None;
            }
            // Find the edge opposite to (u, v) in quad `qv`
            let pos_u = qv.iter().position(|&x| x == u)?;
            let pos_v = qv.iter().position(|&x| x == v)?;
            let (u_up, v_up) = if (pos_u + 1) % 4 == pos_v {
                (qv[(pos_u + 3) % 4], qv[(pos_v + 1) % 4])
            } else if (pos_v + 1) % 4 == pos_u {
                (qv[(pos_u + 1) % 4], qv[(pos_v + 3) % 4])
            } else {
                return None;
            };
            if next_ring[j] != usize::MAX && next_ring[j] != u_up {
                return None;
            }
            next_ring[j] = u_up;
            let nj = (j + 1) % n;
            if next_ring[nj] != usize::MAX && next_ring[nj] != v_up {
                return None;
            }
            next_ring[nj] = v_up;
        }
        if next_ring.contains(&usize::MAX) {
            return None;
        }
        // Mark strip quads visited
        for j in 0..n {
            let u = cur_ring[j];
            let v = cur_ring[(j + 1) % n];
            if let Some(inc) = adj.edge_faces.get(&edge_key(u, v)) {
                for &fi in inc {
                    visited_faces[fi] = true;
                }
            }
        }
        rings.push(ring_to_xy_z(&next_ring)?);
        cur_ring = next_ring;
    }
    if rings.len() < 2 || !cur_ring.iter().all(|v| top_set.contains(v)) {
        return None;
    }
    Some(rings)
}

fn inset_ccw_poly(poly: &[(f64, f64)], inset_d: f64) -> Vec<(f64, f64)> {
    if inset_d <= 1e-9 {
        return poly.to_vec();
    }
    let n = poly.len();
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = e1.0.hypot(e1.1).max(1e-9);
        let l2 = e2.0.hypot(e2.1).max(1e-9);
        // Inward normals for CCW polygon: (-ey, ex)
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            let mx = (n1.0 + n2.0) / denom;
            let my = (n1.1 + n2.1) / denom;
            out.push((curr.0 + mx * inset_d, curr.1 + my * inset_d));
        } else {
            let dx = cx - curr.0;
            let dy = cy - curr.1;
            let dl = dx.hypot(dy).max(1e-9);
            out.push((curr.0 + dx / dl * inset_d, curr.1 + dy / dl * inset_d));
        }
    }
    out
}

/// Compute a conservative upper bound on inward 2D polygon inset distance so opposite edges
/// cannot cross and no edge can invert during `try_bevel_z_rims`.
fn max_safe_poly_inset(poly: &[(f64, f64)]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    // Precompute miter directions matching `inset_ccw_poly`
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &(x, y) in poly {
        cx += x;
        cy += y;
    }
    cx /= n as f64;
    cy /= n as f64;

    let mut miters = Vec::with_capacity(n);
    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let e1 = (curr.0 - prev.0, curr.1 - prev.1);
        let e2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = e1.0.hypot(e1.1).max(1e-9);
        let l2 = e2.0.hypot(e2.1).max(1e-9);
        let n1 = (-e1.1 / l1, e1.0 / l1);
        let n2 = (-e2.1 / l2, e2.0 / l2);
        let denom = 1.0 + n1.0 * n2.0 + n1.1 * n2.1;
        if denom > 0.1 {
            miters.push(((n1.0 + n2.0) / denom, (n1.1 + n2.1) / denom));
        } else {
            let dx = cx - curr.0;
            let dy = cy - curr.1;
            let dl = dx.hypot(dy).max(1e-9);
            miters.push((dx / dl, dy / dl));
        }
    }

    let mut max_d = f64::INFINITY;
    // 1. Edge-collapse bound: keep every edge >= 10% of its original length
    for i in 0..n {
        let j = (i + 1) % n;
        let ex = poly[j].0 - poly[i].0;
        let ey = poly[j].1 - poly[i].1;
        let elen = ex.hypot(ey);
        if elen < 1e-12 {
            continue;
        }
        let tx = ex / elen;
        let ty = ey / elen;
        let shrink_rate =
            (miters[i].0 * tx + miters[i].1 * ty) - (miters[j].0 * tx + miters[j].1 * ty);
        if shrink_rate > 1e-9 {
            max_d = max_d.min(0.9 * elen / shrink_rate);
        }
    }

    // 2. Opposite-edge clearance bound: prevent vertex/edge collisions across thin walls & rods
    let point_seg_dist = |p: (f64, f64), a: (f64, f64), b: (f64, f64)| -> f64 {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-18 {
            return (p.0 - a.0).hypot(p.1 - a.1);
        }
        let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0);
        let qx = a.0 + dx * t;
        let qy = a.1 + dy * t;
        (p.0 - qx).hypot(p.1 - qy)
    };
    if n <= 128 {
        for i in 0..n {
            let p = poly[i];
            let mi = miters[i];
            let prev_edge = (i + n - 1) % n;
            for e in 0..n {
                if e == i || e == prev_edge {
                    continue;
                }
                let a = poly[e];
                let b = poly[(e + 1) % n];
                let ex = b.0 - a.0;
                let ey = b.1 - a.1;
                let el = ex.hypot(ey);
                if el < 1e-12 {
                    continue;
                }
                // Only check opposing walls (whose inward normal faces opposite to vertex miter)
                let ne = (-ey / el, ex / el);
                if mi.0 * ne.0 + mi.1 * ne.1 >= -0.1 {
                    continue;
                }
                let dist = point_seg_dist(p, a, b);
                // Two opposite walls approach each other at speed ~2*d, so clamp at 0.45 * clearance
                max_d = max_d.min(0.45 * dist);
            }
        }
    } else {
        // O(n) fallback for very dense polygons: distance from centroid to each edge
        for e in 0..n {
            let dist = point_seg_dist((cx, cy), poly[e], poly[(e + 1) % n]);
            max_d = max_d.min(0.9 * dist);
        }
    }

    if max_d.is_finite() {
        max_d.max(0.0)
    } else {
        0.0
    }
}

/// Exact top and/or bottom perimeter bevel on a Z-prism (box, hex prism, cylinder, etc.).
/// Preserves any existing bevel on the opposite rim so chained `bevel(top_rim) | bevel(bottom_rim)`
/// produces exact, non-shrinking geometry identical to `bevel(outer_rim)`.
fn try_bevel_z_rims(
    mesh: &PolyMesh,
    width: f64,
    segments: usize,
    shape: f64,
    do_top: bool,
    do_bot: bool,
    op_id: u32,
) -> Option<(PolyMesh, Option<f64>, usize)> {
    let bb = mesh.aabb();
    let z0 = bb.min.z;
    let z1 = bb.max.z;
    let h = z1 - z0;
    if h < 1e-9 {
        return None;
    }
    let z_tol = (1e-4 * h).max(1e-9);
    let xy_tol = (1e-5 * bb.size().x.max(bb.size().y)).max(1e-9);
    let top_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| {
            mesh.face_normal(fi).z > 0.99 && (mesh.face_centroid(fi).z - z1).abs() < z_tol
        })
        .collect();
    let bot_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| {
            mesh.face_normal(fi).z < -0.99 && (mesh.face_centroid(fi).z - z0).abs() < z_tol
        })
        .collect();
    if top_faces.len() != 1 || bot_faces.len() != 1 {
        return try_bevel_z_rims_footprint(mesh, width, segments, shape, do_top, do_bot, op_id);
    }

    let Some(existing) = extract_z_prism_rings(mesh, bot_faces[0], top_faces[0], z_tol) else {
        return try_bevel_z_rims_footprint(mesh, width, segments, shape, do_top, do_bot, op_id);
    };
    let n = existing[0].0.len();
    let k = existing.len();

    // Helper: check if two consecutive rings have identical XY (i.e. a vertical side wall)
    let is_same_xy = |a: &[(f64, f64)], b: &[(f64, f64)]| -> bool {
        a.iter()
            .zip(b.iter())
            .all(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1) < xy_tol)
    };

    // Build final ring stack `(poly_xy, z, tag_from_prev)` preserving untouched ends!
    let mut final_rings: Vec<TaggedZPrismRing<'_>> = Vec::new();

    // Determine vertical span available at bottom & top, AND clamp against 2D cap XY inradius!
    let bot_avail = existing[1].1 - existing[0].1;
    let top_avail = existing[k - 1].1 - existing[k - 2].1;
    let bot_is_vert = is_same_xy(&existing[0].0, &existing[1].0);
    let top_is_vert = is_same_xy(&existing[k - 2].0, &existing[k - 1].0);
    let bot_xy_max = max_safe_poly_inset(&existing[0].0);
    let top_xy_max = max_safe_poly_inset(&existing[k - 1].0);

    // If k == 2 and both ends requested, share available height symmetrically
    let (w_bot, w_top) = if k == 2 && do_top && do_bot {
        let w = width.min(h * 0.45).min(bot_xy_max).min(top_xy_max);
        (w, w)
    } else {
        let wb = width.min(bot_avail * 0.9).min(bot_xy_max);
        let wt = width.min(top_avail * 0.9).min(top_xy_max);
        (wb, wt)
    };

    let mut clamped_w: Option<f64> = None;
    if do_bot && bot_is_vert && w_bot < width - 1e-9 {
        clamped_w = Some(clamped_w.map_or(w_bot, |m| m.min(w_bot)));
    }
    if do_top && top_is_vert && w_top < width - 1e-9 {
        clamped_w = Some(clamped_w.map_or(w_top, |m| m.min(w_top)));
    }

    let profile_pts = superellipse_arc_points(segments, shape);

    // Bottom end
    if do_bot && bot_is_vert && w_bot > 1e-7 {
        let base_poly = &existing[0].0;
        for (s, &(u, v)) in profile_pts.iter().enumerate() {
            let t = (s as f64) / (segments as f64); // 0 = bottom cap inner, 1 = side start
            let (ins, dz) = if segments == 1 {
                (w_bot * (1.0 - t), w_bot * t)
            } else {
                (w_bot * (1.0 - v), w_bot * (1.0 - u))
            };
            final_rings.push((inset_ccw_poly(base_poly, ins), z0 + dz, "bevel"));
        }
    } else {
        final_rings.push((existing[0].0.clone(), existing[0].1, "side"));
    }

    // Middle untouched rings (preserving any existing bevel on top or bottom!)
    for idx in 1..(k - 1) {
        let tag = if is_same_xy(&existing[idx - 1].0, &existing[idx].0) {
            "side"
        } else {
            "bevel"
        };
        final_rings.push((existing[idx].0.clone(), existing[idx].1, tag));
    }

    // Top end
    if do_top && top_is_vert && w_top > 1e-7 {
        let top_poly = &existing[k - 1].0;
        for (s, &(u, v)) in profile_pts.iter().enumerate() {
            let t = (s as f64) / (segments as f64); // 0 = side end, 1 = top cap inner
            let (ins, dz) = if segments == 1 {
                (w_top * t, w_top * (1.0 - t))
            } else {
                (w_top * (1.0 - u), w_top * (1.0 - v))
            };
            let tag = if s == 0 { "side" } else { "bevel" };
            final_rings.push((inset_ccw_poly(top_poly, ins), z1 - dz, tag));
        }
    } else {
        let tag = if is_same_xy(&existing[k - 2].0, &existing[k - 1].0) {
            "side"
        } else {
            "bevel"
        };
        final_rings.push((existing[k - 1].0.clone(), existing[k - 1].1, tag));
    }

    // Deduplicate consecutive rings at virtually identical Z & XY
    let mut clean_rings: Vec<TaggedZPrismRing<'_>> = Vec::with_capacity(final_rings.len());
    for r in final_rings {
        if let Some(prev) = clean_rings.last() {
            if (prev.1 - r.1).abs() < 1e-7 && is_same_xy(&prev.0, &r.0) {
                continue;
            }
        }
        clean_rings.push(r);
    }

    let mut m = PolyMesh::new();
    m.materials = mesh.materials.clone();
    m.smooth_angle_deg = mesh.smooth_angle_deg;
    m.weighted_normals = mesh.weighted_normals;
    m.pivot = mesh.pivot;
    m.render_meta = mesh.render_meta.clone();
    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(clean_rings.len());
    for (p2, z, _) in &clean_rings {
        let mut ring = Vec::with_capacity(n);
        for &(x, y) in p2 {
            ring.push(m.add_vert(Vec3::new(x, y, *z)));
        }
        rings.push(ring);
    }

    // Bottom cap
    let bot_rev: SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    // Side & bevel quad strips
    for i in 0..(rings.len() - 1) {
        let tag = clean_rings[i + 1].2;
        for j in 0..n {
            let nj = (j + 1) % n;
            m.add_face(
                smallvec![rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]],
                op_id,
                Some(tag),
            );
        }
    }
    // Top cap
    let top_f: SmallVec<[usize; 4]> = rings
        .last()
        .expect("prism bevel produces at least two rings")
        .iter()
        .copied()
        .collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    let mut rim_cands = collect_z_cylinder_surfaces(mesh);
    if segments == 1 {
        let mut cones_to_snap: Vec<(Vec3, f64, f64)> = Vec::new();
        for &(surf, ss) in &rim_cands.clone() {
            if ss {
                if let AnalyticSurface::Cylinder { origin, radius, .. } = surf {
                    if do_top && top_is_vert && w_top > 1e-7 && radius > w_top + 1e-7 {
                        cones_to_snap.push((origin, z1, radius - w_top));
                        rim_cands.push((
                            AnalyticSurface::cone(
                                Vec3::new(origin.x, origin.y, z1),
                                -Vec3::Z,
                                radius - w_top,
                                std::f64::consts::FRAC_PI_4,
                            ),
                            true,
                        ));
                    }
                    if do_bot && bot_is_vert && w_bot > 1e-7 && radius > w_bot + 1e-7 {
                        cones_to_snap.push((origin, z0, radius - w_bot));
                        rim_cands.push((
                            AnalyticSurface::cone(
                                Vec3::new(origin.x, origin.y, z0),
                                Vec3::Z,
                                radius - w_bot,
                                std::f64::consts::FRAC_PI_4,
                            ),
                            true,
                        ));
                    }
                }
            }
        }
        // Snap miter-drifted circular chamfer rings (`r_miter = R - w*sec(pi/N)`) to exact `R - w`.
        for (origin, z_cap, r_target) in cones_to_snap {
            for v in &mut m.verts {
                if (v.z - z_cap).abs() < 1e-6 {
                    let dx = v.x - origin.x;
                    let dy = v.y - origin.y;
                    let r = dx.hypot(dy);
                    if r > 1e-9 && (r - r_target).abs() < 0.05 * r_target {
                        v.x = origin.x + dx * (r_target / r);
                        v.y = origin.y + dy * (r_target / r);
                    }
                }
            }
        }
    }
    tag_matching_curved_surfaces(&mut m, &rim_cands);
    tag_untagged_planar_faces(&mut m);
    Some((m, clamped_w, 0))
}

/// Minimum 2D Euclidean distance between two closed polygons `a` and `b`.
fn min_poly_clearance_2d(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    let point_seg_dist = |p: (f64, f64), s0: (f64, f64), s1: (f64, f64)| -> f64 {
        let dx = s1.0 - s0.0;
        let dy = s1.1 - s0.1;
        let l2 = dx * dx + dy * dy;
        if l2 < 1e-18 {
            return (p.0 - s0.0).hypot(p.1 - s0.1);
        }
        let t = (((p.0 - s0.0) * dx + (p.1 - s0.1) * dy) / l2).clamp(0.0, 1.0);
        (p.0 - (s0.0 + dx * t)).hypot(p.1 - (s0.1 + dy * t))
    };
    let mut best = f64::INFINITY;
    for &p in a {
        for j in 0..b.len() {
            best = best.min(point_seg_dist(p, b[j], b[(j + 1) % b.len()]));
        }
    }
    for &p in b {
        for j in 0..a.len() {
            best = best.min(point_seg_dist(p, a[j], a[(j + 1) % a.len()]));
        }
    }
    best
}

/// Exact top and/or bottom outer-rim bevel on an axis-aligned Z-prism with triangulated caps
/// and/or inner through-holes (e.g. a holed disc or plate after `cut()`).
fn try_bevel_z_rims_footprint(
    mesh: &PolyMesh,
    width: f64,
    segments: usize,
    shape: f64,
    do_top: bool,
    do_bot: bool,
    op_id: u32,
) -> Option<(PolyMesh, Option<f64>, usize)> {
    let ZPrismFootprint {
        z0,
        z1,
        outer,
        holes,
    } = extract_z_prism_footprint(mesh)?;
    let h = z1 - z0;
    if h < 1e-9 || outer.len() < 3 {
        return None;
    }

    let z_max = if do_top && do_bot { h * 0.45 } else { h * 0.9 };
    let mut xy_max = max_safe_poly_inset(&outer);
    for hole in &holes {
        let clr = min_poly_clearance_2d(&outer, hole);
        if clr.is_finite() {
            xy_max = xy_max.min(clr * 0.85);
        }
    }
    let mut w = width.min(z_max).min(xy_max);
    if w <= 1e-7 {
        return None;
    }

    // Ensure the inset outer loop stays simple and strictly encloses every through-hole.
    let mut inset_ok = false;
    for _ in 0..6 {
        let inset_outer = inset_ccw_poly(&outer, w);
        if !poly_has_self_intersection_2d(&inset_outer)
            && holes
                .iter()
                .all(|hole| loops_disjoint_and_contained(&inset_outer, hole))
        {
            inset_ok = true;
            break;
        }
        w *= 0.5;
        if w <= 1e-7 {
            break;
        }
    }
    if !inset_ok {
        return None;
    }

    let clamped_w = if w < width - 1e-9 { Some(w) } else { None };
    let xy_tol = (1e-5 * mesh.aabb().size().x.max(mesh.aabb().size().y)).max(1e-9);
    let is_same_xy = |a: &[(f64, f64)], b: &[(f64, f64)]| -> bool {
        a.iter()
            .zip(b.iter())
            .all(|(p, q)| (p.0 - q.0).hypot(p.1 - q.1) < xy_tol)
    };

    let profile_pts = superellipse_arc_points(segments, shape);
    let mut final_rings: Vec<TaggedZPrismRing<'_>> = Vec::new();
    if do_bot {
        for (s, &(u, v)) in profile_pts.iter().enumerate() {
            let t = (s as f64) / (segments as f64);
            let (ins, dz) = if segments == 1 {
                (w * (1.0 - t), w * t)
            } else {
                (w * (1.0 - v), w * (1.0 - u))
            };
            final_rings.push((inset_ccw_poly(&outer, ins), z0 + dz, "bevel"));
        }
    } else {
        final_rings.push((outer.clone(), z0, "side"));
    }

    if do_top {
        for (s, &(u, v)) in profile_pts.iter().enumerate() {
            let t = (s as f64) / (segments as f64);
            let (ins, dz) = if segments == 1 {
                (w * t, w * (1.0 - t))
            } else {
                (w * (1.0 - u), w * (1.0 - v))
            };
            let tag = if s == 0 { "side" } else { "bevel" };
            final_rings.push((inset_ccw_poly(&outer, ins), z1 - dz, tag));
        }
    } else {
        final_rings.push((outer.clone(), z1, "side"));
    }

    let mut clean_rings: Vec<TaggedZPrismRing<'_>> = Vec::with_capacity(final_rings.len());
    for r in final_rings {
        if let Some(prev) = clean_rings.last() {
            if (prev.1 - r.1).abs() < 1e-7 && is_same_xy(&prev.0, &r.0) {
                continue;
            }
        }
        clean_rings.push(r);
    }
    if clean_rings.len() < 2 {
        return None;
    }

    let mut m = PolyMesh::new();
    m.materials = mesh.materials.clone();
    m.smooth_angle_deg = mesh.smooth_angle_deg;
    m.weighted_normals = mesh.weighted_normals;
    m.pivot = mesh.pivot;
    m.render_meta = mesh.render_meta.clone();
    let n = outer.len();

    let mut rings: Vec<Vec<usize>> = Vec::with_capacity(clean_rings.len());
    for (p2, z, _) in &clean_rings {
        let mut ring = Vec::with_capacity(n);
        for &(x, y) in p2 {
            ring.push(m.add_vert(Vec3::new(x, y, *z)));
        }
        rings.push(ring);
    }

    // Outer side & bevel quad strips
    for i in 0..(rings.len() - 1) {
        let tag = clean_rings[i + 1].2;
        for j in 0..n {
            let nj = (j + 1) % n;
            m.add_face(
                smallvec![rings[i][j], rings[i][nj], rings[i + 1][nj], rings[i + 1][j]],
                op_id,
                Some(tag),
            );
        }
    }

    // Inner through-hole vertical walls
    let mut bot_holes = Vec::with_capacity(holes.len());
    let mut top_holes = Vec::with_capacity(holes.len());
    for hole in &holes {
        let hn = hole.len();
        let mut h_bot = Vec::with_capacity(hn);
        let mut h_top = Vec::with_capacity(hn);
        for &(x, y) in hole {
            h_bot.push(m.add_vert(Vec3::new(x, y, z0)));
        }
        for &(x, y) in hole {
            h_top.push(m.add_vert(Vec3::new(x, y, z1)));
        }
        for j in 0..hn {
            let nj = (j + 1) % hn;
            m.add_face(
                smallvec![h_bot[j], h_bot[nj], h_top[nj], h_top[j]],
                op_id,
                Some("side"),
            );
        }
        bot_holes.push((hole.clone(), h_bot));
        top_holes.push((hole.clone(), h_top));
    }

    // Bottom & top caps (supporting both solid and holed footprints cleanly)
    let top_ring = rings.last()?;
    if holes.is_empty() {
        let bot_rev: SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
        m.add_face(bot_rev, op_id, Some("bottom"));
        let top_f: SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
        m.add_face(top_f, op_id, Some("top"));
    } else {
        let bot_tris = triangulate_polygon_with_holes_2d(&clean_rings[0].0, &rings[0], &bot_holes);
        let top_tris =
            triangulate_polygon_with_holes_2d(&clean_rings.last()?.0, top_ring, &top_holes);
        if bot_tris.is_empty() || top_tris.is_empty() {
            return None;
        }
        for [a, b, c] in bot_tris {
            m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        }
        for [a, b, c] in top_tris {
            m.add_face(smallvec![a, b, c], op_id, Some("top"));
        }
    }

    m.ensure_outward_winding();
    let inv = MeshInvariants::compute(&m);
    if !inv.is_valid_solid() {
        return None;
    }
    Some((m, clamped_w, holes.len()))
}

/// Sector-based general polyhedral chamfer for arbitrary selected edges.
///
/// Around each vertex touched by `>= 2` selected edges, the cyclic fan of incident faces is
/// partitioned into contiguous sectors separated by selected edges. Faces sharing an *unselected*
/// Compute rational quadratic Bézier control point `P_1` and conic weight `w = cos(theta/2)`
/// for a G1-tangent circular/elliptical fillet arc between `(p0, n0)` and `(p1, n1)`.
fn conic_rail_control(p0: Vec3, n0: Vec3, p1: Vec3, n1: Vec3, linear: bool) -> (Vec3, f64) {
    let mid = (p0 + p1) * 0.5;
    if linear || n0.len_sq() < 0.5 || n1.len_sq() < 0.5 {
        return (mid, 1.0);
    }
    let c = n0.dot(n1).clamp(-1.0, 1.0);
    let denom = 1.0 - c * c;
    if denom <= 1e-4 {
        return (mid, 1.0);
    }
    let diff = p0 - p1;
    let r0 = 0.5 * diff.dot(n0);
    let r1 = -0.5 * diff.dot(n1);
    let a = (r0 - c * r1) / denom;
    let b = (r1 - c * r0) / denom;
    let mut offset = n0 * a + n1 * b;
    let max_off = (diff.len() * 1.5).max(1e-12);
    let off_len = offset.len();
    if off_len > max_off {
        offset = offset * (max_off / off_len);
    }
    let w = (0.5 * (1.0 + c)).clamp(0.04, 1.0).sqrt();
    (mid + offset, w)
}

#[inline]
fn eval_conic_arc(p0: Vec3, p1: Vec3, ctrl: Vec3, weight: f64, t: f64) -> Vec3 {
    let u = 1.0 - t;
    let b0 = u * u;
    let b1 = 2.0 * weight * u * t;
    let b2 = t * t;
    let denom = (b0 + b1 + b2).max(1e-12);
    (p0 * b0 + ctrl * b1 + p1 * b2) * (1.0 / denom)
}

struct FilletRails {
    cache: HashMap<(usize, usize), (Vec<usize>, Vec3, f64)>,
    linear_rails: HashSet<(usize, usize)>,
    segments: usize,
    op_id: u32,
}

impl FilletRails {
    fn rail(
        &mut self,
        u0: usize,
        u1: usize,
        verts: &mut Vec<Vec3>,
        sec_nrms: &mut Vec<Vec3>,
    ) -> (Vec<usize>, Vec3, f64) {
        if u0 == u1 || self.segments <= 1 {
            let mid = if u0 < verts.len() && u1 < verts.len() {
                (verts[u0] + verts[u1]) * 0.5
            } else {
                Vec3::ZERO
            };
            return (vec![u0, u1], mid, 1.0);
        }
        let key = edge_key(u0, u1);
        let (lo, hi) = key;
        let is_linear = self.linear_rails.contains(&key);
        let segments = self.segments;
        let entry = self.cache.entry(key).or_insert_with(|| {
            let p_lo = verts[lo];
            let p_hi = verts[hi];
            let n_lo = sec_nrms[lo];
            let n_hi = sec_nrms[hi];
            let (ctrl, w) = conic_rail_control(p_lo, n_lo, p_hi, n_hi, is_linear);
            let mut chain = Vec::with_capacity(segments + 1);
            chain.push(lo);
            let n_sum = n_lo + n_hi;
            let n_mid = if n_sum.len_sq() > 1e-12 {
                n_sum.normalized()
            } else {
                Vec3::ZERO
            };
            for s in 1..segments {
                let t = (s as f64) / (segments as f64);
                let pt = if is_linear {
                    p_lo.lerp(p_hi, t)
                } else {
                    eval_conic_arc(p_lo, p_hi, ctrl, w, t)
                };
                let idx = verts.len();
                verts.push(pt);
                sec_nrms.push(n_mid);
                chain.push(idx);
            }
            chain.push(hi);
            (chain, ctrl, w)
        });
        let (mut chain, ctrl, w) = entry.clone();
        if u0 != lo {
            chain.reverse();
        }
        (chain, ctrl, w)
    }

    fn emit_tri_patch(
        &mut self,
        c0: usize,
        c1: usize,
        c2: usize,
        mat_id: u16,
        out: &mut PolyMesh,
        sec_nrms: &mut Vec<Vec3>,
    ) {
        let segments = self.segments;
        let op_id = self.op_id;
        let (r01, p01, w01) = self.rail(c0, c1, &mut out.verts, sec_nrms);
        let (r12, p12, w12) = self.rail(c1, c2, &mut out.verts, sec_nrms);
        let (r20, p20, w20) = self.rail(c2, c0, &mut out.verts, sec_nrms);
        if r01.len() != segments + 1 || r12.len() != segments + 1 || r20.len() != segments + 1 {
            let mut tri: SmallVec<[usize; 4]> = smallvec![c0, c1, c2];
            tri.dedup();
            if tri.len() >= 3 && tri.first() != tri.last() {
                let cfi = out.add_face(tri, op_id, Some("bevel_corner"));
                out.faces[cfi].mat_id = mat_id;
            }
            return;
        }
        let mut grid = vec![vec![0usize; segments + 1]; segments + 1];
        for t in 0..=segments {
            grid[segments - t][t] = r01[t];
            grid[0][segments - t] = r12[t];
            grid[t][0] = r20[t];
        }
        let pos0 = out.verts[c0];
        let pos1 = out.verts[c1];
        let pos2 = out.verts[c2];
        let n_avg = {
            let s = sec_nrms[c0] + sec_nrms[c1] + sec_nrms[c2];
            if s.len_sq() > 1e-12 {
                s.normalized()
            } else {
                Vec3::ZERO
            }
        };
        let inv_s = 1.0 / (segments as f64);
        for (i, row) in grid.iter_mut().enumerate().take(segments).skip(1) {
            for (j, cell) in row.iter_mut().enumerate().take(segments - i).skip(1) {
                let k = segments - i - j;
                let u = (i as f64) * inv_s;
                let v = (j as f64) * inv_s;
                let w = (k as f64) * inv_s;
                let b00 = u * u;
                let b11 = v * v;
                let b22 = w * w;
                let b01 = 2.0 * w01 * u * v;
                let b12 = 2.0 * w12 * v * w;
                let b20 = 2.0 * w20 * w * u;
                let denom = (b00 + b11 + b22 + b01 + b12 + b20).max(1e-12);
                let pt = (pos0 * b00 + pos1 * b11 + pos2 * b22 + p01 * b01 + p12 * b12 + p20 * b20)
                    * (1.0 / denom);
                let idx = out.verts.len();
                out.verts.push(pt);
                sec_nrms.push(n_avg);
                *cell = idx;
            }
        }
        for i in 0..segments {
            for j in 0..(segments - i) {
                let a = grid[i + 1][j];
                let b = grid[i][j + 1];
                let c = grid[i][j];
                if a != b && b != c && c != a {
                    let cfi = out.add_face(smallvec![a, b, c], op_id, Some("bevel_corner"));
                    out.faces[cfi].mat_id = mat_id;
                }
                if i + j + 1 < segments {
                    let d = grid[i + 1][j + 1];
                    if a != d && d != b && b != a {
                        let cfi = out.add_face(smallvec![a, d, b], op_id, Some("bevel_corner"));
                        out.faces[cfi].mat_id = mat_id;
                    }
                }
            }
        }
    }
}

/// Multi-segment general polyhedral fillet wrapper: runs `bevel_general_polyhedron` at `segments`,
/// automatically falling back to `segments = 1` if a tight non-convex junction pinches.
fn bevel_general_polyhedron_multi(
    mesh: &PolyMesh,
    selected_edges: &[(usize, usize)],
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<(PolyMesh, Option<f64>, bool), String> {
    if segments <= 1 {
        let (out, clamped) = bevel_general_polyhedron(mesh, selected_edges, width, 1, op_id)?;
        return Ok((out, clamped, false));
    }
    if let Ok((cand, clamped)) =
        bevel_general_polyhedron(mesh, selected_edges, width, segments, op_id)
    {
        let inv = MeshInvariants::compute(&cand);
        if inv.watertight && inv.non_manifold_edges == 0 {
            use crate::boolean::{
                check_self_intersections, OverlapCheck, SELF_INTERSECTION_BUDGET,
            };
            let clean_self = check_self_intersections(&cand, SELF_INTERSECTION_BUDGET)
                == OverlapCheck::Clear
                || check_self_intersections(mesh, SELF_INTERSECTION_BUDGET)
                    == OverlapCheck::Overlap;
            if clean_self {
                return Ok((cand, clamped, false));
            }
        }
    }
    let (fallback, clamped) = bevel_general_polyhedron(mesh, selected_edges, width, 1, op_id)?;
    Ok((fallback, clamped, true))
}

/// edge stay welded on the same offset vertex (so triangulated flat caps never crack or self-intersect),
/// while each selected edge receives a clean `segments`-strip bevel/fillet and `>= 3`-selected-edge corners
/// receive a topologically ordered smooth rational-conic corner patch.
fn bevel_general_polyhedron(
    mesh: &PolyMesh,
    selected_edges: &[(usize, usize)],
    width: f64,
    segments: usize,
    op_id: u32,
) -> Result<(PolyMesh, Option<f64>), String> {
    let segments = segments.clamp(1, 8);
    let sel_set: HashSet<(usize, usize)> = selected_edges.iter().copied().collect();
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.surfaces = mesh.surfaces.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();

    let mut affected_verts: HashSet<usize> = HashSet::new();
    for &(u, v) in &sel_set {
        affected_verts.insert(u);
        affected_verts.insert(v);
    }

    let face_normals: Vec<Vec3> = (0..mesh.faces.len())
        .map(|fi| mesh.face_normal(fi))
        .collect();

    // Build per-vertex incident face records: (fi, prev_v, next_v)
    let mut v_inc: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); mesh.verts.len()];
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for i in 0..n {
            let v = f.verts[i];
            let prev = f.verts[(i + n - 1) % n];
            let next = f.verts[(i + 1) % n];
            v_inc[v].push((fi, prev, next));
        }
    }

    // Track output vertex list for every (fi, orig_v) (1 vertex normally; 2 vertices on cap faces
    // meeting an isolated beveled edge endpoint), plus tentative displacement from orig_v
    // so we can perform a global triangle-flip safety clamp before finalizing coordinates.
    let mut face_corner_map: HashMap<(usize, usize), SmallVec<[usize; 2]>> = HashMap::new();
    let mut out_orig_pos: Vec<Vec3> = Vec::new();
    let mut out_disp: Vec<Vec3> = Vec::new();
    let mut out_sec_nrm: Vec<Vec3> = Vec::new();
    let mut linear_rails: HashSet<(usize, usize)> = HashSet::new();
    let mut corner_polys: Vec<(SmallVec<[usize; 4]>, u16)> = Vec::new();
    let mut min_clamped_w: Option<f64> = None;

    let mut add_out_vert = |orig: Vec3, disp: Vec3, sec_nrm: Vec3| -> usize {
        let idx = out.add_vert(orig + disp);
        out_orig_pos.push(orig);
        out_disp.push(disp);
        out_sec_nrm.push(sec_nrm);
        idx
    };

    for (vi, (&p, inc)) in mesh.verts.iter().zip(&v_inc).enumerate() {
        if !affected_verts.contains(&vi) {
            let nvi = add_out_vert(p, Vec3::ZERO, Vec3::ZERO);
            for &(fi, _, _) in inc {
                face_corner_map.insert((fi, vi), smallvec![nvi]);
            }
            continue;
        }

        if inc.is_empty() {
            continue;
        }

        // Walk the cyclic face fan around `vi` using half-edge pairing (next_v of F_k == prev_v of F_{k+1}).
        let mut by_prev: HashMap<usize, (usize, usize)> = HashMap::with_capacity(inc.len());
        let mut fan_valid = true;
        for &(fi, prev_v, next_v) in inc {
            if by_prev.insert(prev_v, (fi, next_v)).is_some() {
                fan_valid = false;
                break;
            }
        }

        let mut fan: Vec<(usize, usize, usize)> = Vec::with_capacity(inc.len()); // (fi, prev_v, next_v)
        if fan_valid {
            // Incident faces were inserted in face index order.
            let (start_fi, start_prev, start_next) = inc[0];
            let mut cur_fi = start_fi;
            let mut cur_prev = start_prev;
            let mut cur_next = start_next;
            for _ in 0..inc.len() {
                fan.push((cur_fi, cur_prev, cur_next));
                if let Some(&(nfi, nnext)) = by_prev.get(&cur_next) {
                    cur_prev = cur_next;
                    cur_fi = nfi;
                    cur_next = nnext;
                } else {
                    fan_valid = false;
                    break;
                }
            }
            if cur_fi != start_fi || fan.len() != inc.len() {
                fan_valid = false;
            }
        }

        if !fan_valid {
            let nvi = add_out_vert(p, Vec3::ZERO, Vec3::ZERO);
            for &(fi, _, _) in inc {
                face_corner_map.insert((fi, vi), smallvec![nvi]);
            }
            continue;
        }

        let d = fan.len();
        let sel_pos: Vec<usize> = (0..d)
            .filter(|&k| sel_set.contains(&edge_key(vi, fan[k].2)))
            .collect();

        if sel_pos.is_empty() {
            let nvi = add_out_vert(p, Vec3::ZERO, Vec3::ZERO);
            for &(fi, _, _) in &fan {
                face_corner_map.insert((fi, vi), smallvec![nvi]);
            }
            continue;
        }

        if sel_pos.len() == 1 {
            // Isolated selected edge endpoint (e.g. vertical edges on a boolean union where the
            // cap edges are not selected): split the corner along the two flanking non-selected
            // edges so the bevel strip ends cleanly in-plane on the cap face(s).
            let s = sel_pos[0];
            let rec_left = fan[s];
            let rec_right = fan[(s + 1) % d];
            let w_sel = rec_left.2;
            let w_left = rec_left.1;
            let w_right = rec_right.2;
            let v_sel = mesh.verts[w_sel] - p;
            let v_left = mesh.verts[w_left] - p;
            let v_right = mesh.verts[w_right] - p;
            let l_sel = v_sel.len();
            let l_left = v_left.len();
            let l_right = v_right.len();
            let u_sel = if l_sel > 1e-12 {
                v_sel / l_sel
            } else {
                Vec3::ZERO
            };
            let u_left = if l_left > 1e-12 {
                v_left / l_left
            } else {
                Vec3::ZERO
            };
            let u_right = if l_right > 1e-12 {
                v_right / l_right
            } else {
                Vec3::ZERO
            };
            let sin_left = u_left.cross(u_sel).len();
            let sin_right = u_right.cross(u_sel).len();
            let collinear_cap = d >= 4 && u_left.cross(u_right).len() <= 1e-3;
            if l_left <= 1e-12
                || l_right <= 1e-12
                || sin_left <= 1e-3
                || sin_right <= 1e-3
                || collinear_cap
            {
                // Degenerate or straight T-junction endpoint: keep welded so the bevel tapers.
                let nvi = add_out_vert(p, Vec3::ZERO, Vec3::ZERO);
                for &(fi, _, _) in &fan {
                    face_corner_map.insert((fi, vi), smallvec![nvi]);
                }
                continue;
            }
            let frac_left = if affected_verts.contains(&w_left) {
                0.45
            } else {
                0.85
            };
            let frac_right = if affected_verts.contains(&w_right) {
                0.45
            } else {
                0.85
            };
            let t_left = (width / sin_left.max(0.35)).min(frac_left * l_left);
            let t_right = (width / sin_right.max(0.35)).min(frac_right * l_right);
            if t_left * sin_left < width - 1e-9 {
                let eff = t_left * sin_left;
                min_clamped_w = Some(min_clamped_w.map_or(eff, |cur| cur.min(eff)));
            }
            if t_right * sin_right < width - 1e-9 {
                let eff = t_right * sin_right;
                min_clamped_w = Some(min_clamped_w.map_or(eff, |cur| cur.min(eff)));
            }
            let vl = add_out_vert(p, u_left * t_left, face_normals[rec_left.0]);
            let vr = add_out_vert(p, u_right * t_right, face_normals[rec_right.0]);
            face_corner_map.insert((rec_left.0, vi), smallvec![vl]);
            face_corner_map.insert((rec_right.0, vi), smallvec![vr]);
            if d == 3 {
                let f_cap = fan[(s + 2) % 3].0;
                linear_rails.insert(edge_key(vr, vl));
                face_corner_map.insert((f_cap, vi), smallvec![vr, vl]);
            } else {
                let vm = add_out_vert(p, Vec3::ZERO, Vec3::ZERO);
                let start_cap = (s + 2) % d;
                let end_cap = (s + d - 1) % d;
                linear_rails.insert(edge_key(vr, vm));
                linear_rails.insert(edge_key(vm, vl));
                face_corner_map.insert((fan[start_cap].0, vi), smallvec![vr, vm]);
                face_corner_map.insert((fan[end_cap].0, vi), smallvec![vm, vl]);
                let mut k = (start_cap + 1) % d;
                while k != end_cap {
                    face_corner_map.insert((fan[k].0, vi), smallvec![vm]);
                    k = (k + 1) % d;
                }
                corner_polys.push((smallvec![vl, vm, vr], mesh.faces[rec_left.0].mat_id));
            }
            continue;
        }

        let m = sel_pos.len();
        let mut sector_verts: Vec<usize> = Vec::with_capacity(m);
        for s in 0..m {
            let start_k = (sel_pos[s] + 1) % d;
            let end_k = sel_pos[(s + 1) % m];
            let mut sec_indices: Vec<usize> = Vec::new();
            let mut k = start_k;
            loop {
                sec_indices.push(k);
                if k == end_k {
                    break;
                }
                k = (k + 1) % d;
            }

            let first_rec = fan[start_k];
            let last_rec = fan[end_k];
            let w_in = first_rec.1; // selected spoke entering first face
            let w_out = last_rec.2; // selected spoke leaving last face
            let v_in = mesh.verts[w_in] - p;
            let v_out = mesh.verts[w_out] - p;
            let l_in = v_in.len().max(1e-12);
            let l_out = v_out.len().max(1e-12);
            let u_in = v_in / l_in;
            let u_out = v_out / l_out;

            let n_first = face_normals[first_rec.0];
            let n_last = face_normals[last_rec.0];
            let mut n_sec_sum = Vec3::ZERO;
            for &idx in &sec_indices {
                n_sec_sum += face_normals[fan[idx].0];
            }
            let sec_nrm = if n_sec_sum.len_sq() > 1e-12 {
                n_sec_sum.normalized()
            } else {
                n_first
            };
            let all_coplanar = sec_indices
                .iter()
                .all(|&idx| face_normals[fan[idx].0].dot(n_first) > 0.995);

            let dir_scale = if all_coplanar {
                let n_s = sec_nrm;
                let m_in = u_in.cross(n_s).normalized();
                let m_out = n_s.cross(u_out).normalized();
                let denom = 1.0 + m_in.dot(m_out);
                if denom > 0.15 {
                    let miter = (m_in + m_out) / denom;
                    let ml = miter.len();
                    if ml > 2.5 {
                        miter * (2.5 / ml)
                    } else {
                        miter
                    }
                } else {
                    let avg = m_in + m_out;
                    if avg.len_sq() > 1e-12 {
                        avg.normalized()
                    } else {
                        (u_in + u_out).normalized()
                    }
                }
            } else {
                // Non-coplanar sector (e.g. cylinder/box side wall): slide along plane-plane crease line
                let m_in = u_in.cross(n_first).normalized();
                let m_out = n_last.cross(u_out).normalized();
                let m_avg = m_in + m_out;
                let mut crease = n_first.cross(n_last);
                if crease.len_sq() > 1e-10 {
                    crease = crease.normalized();
                    if crease.dot(m_avg) < 0.0 {
                        crease = -crease;
                    }
                    let sin_in = crease.cross(u_in).len();
                    let sin_out = crease.cross(u_out).len();
                    let avg_sin = (0.5 * (sin_in + sin_out)).max(0.4);
                    let scale = (1.0 / avg_sin).min(2.5);
                    crease * scale
                } else if m_avg.len_sq() > 1e-12 {
                    m_avg.normalized()
                } else {
                    Vec3::ZERO
                }
            };

            // Clamp effective width so displacement never crosses adjacent edges in this sector
            let mut max_w = width;
            // Bounding selected edges (only when moving toward them, e.g. 3-edge corners)
            let p_in = dir_scale.dot(u_in);
            if p_in > 1e-6 {
                max_w = max_w.min(0.45 * l_in / p_in);
            }
            let p_out = dir_scale.dot(u_out);
            if p_out > 1e-6 {
                max_w = max_w.min(0.45 * l_out / p_out);
            }
            // Interior unselected spoke edges of the sector
            for &idx in &sec_indices[..sec_indices.len().saturating_sub(1)] {
                let wk = fan[idx].2;
                let vk = mesh.verts[wk] - p;
                let lk = vk.len();
                if lk > 1e-12 {
                    let uk = vk / lk;
                    let pk = dir_scale.dot(uk);
                    if pk > 1e-6 {
                        let frac = if affected_verts.contains(&wk) {
                            0.45
                        } else {
                            0.85
                        };
                        max_w = max_w.min(frac * lk / pk);
                    }
                }
            }
            if max_w < width - 1e-9 {
                min_clamped_w = Some(min_clamped_w.map_or(max_w, |cur| cur.min(max_w)));
            }

            let nvi = add_out_vert(p, dir_scale * max_w, sec_nrm);
            sector_verts.push(nvi);
            for &idx in &sec_indices {
                face_corner_map.insert((fan[idx].0, vi), smallvec![nvi]);
            }
        }

        if m >= 3 {
            // Reverse fan sector order so every corner polygon edge opposes its incident bevel quad.
            let poly: SmallVec<[usize; 4]> = sector_verts.into_iter().rev().collect();
            corner_polys.push((poly, mesh.faces[fan[0].0].mat_id));
        }
    }

    // Global face-orientation safety guard: ensure no original mesh triangle flips or collapses
    // (e.g. a narrow boolean triangulation sliver on a flat cap next to a hole).
    let mut global_scale = 1.0f64;
    for (fi, &n_orig) in face_normals.iter().enumerate() {
        if n_orig.len_sq() < 1e-12 {
            continue;
        }
        // Check each triangulated sub-triangle of the face using every mapped corner variant.
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let Some(mas) = face_corner_map.get(&(fi, ia)) else {
                continue;
            };
            let Some(mbs) = face_corner_map.get(&(fi, ib)) else {
                continue;
            };
            let Some(mcs) = face_corner_map.get(&(fi, ic)) else {
                continue;
            };
            let orig_2a = (mesh.verts[ib] - mesh.verts[ia])
                .cross(mesh.verts[ic] - mesh.verts[ia])
                .dot(n_orig);
            if orig_2a <= 1e-12 {
                continue;
            }
            let min_2a = 0.05 * orig_2a;
            for &ma in mas {
                for &mb in mbs {
                    for &mc in mcs {
                        if out_disp[ma].len_sq() < 1e-24
                            && out_disp[mb].len_sq() < 1e-24
                            && out_disp[mc].len_sq() < 1e-24
                        {
                            continue;
                        }
                        let eval_2a = |t: f64| -> f64 {
                            let pa = out_orig_pos[ma] + out_disp[ma] * t;
                            let pb = out_orig_pos[mb] + out_disp[mb] * t;
                            let pc = out_orig_pos[mc] + out_disp[mc] * t;
                            (pb - pa).cross(pc - pa).dot(n_orig)
                        };
                        if eval_2a(global_scale) < min_2a {
                            let mut lo = 0.0f64;
                            let mut hi = global_scale;
                            for _ in 0..16 {
                                let mid = 0.5 * (lo + hi);
                                if eval_2a(mid) >= min_2a {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            global_scale = lo;
                        }
                    }
                }
            }
        }
    }

    if global_scale < 1.0 - 1e-6 {
        let clamped = width * global_scale;
        min_clamped_w = Some(min_clamped_w.map_or(clamped, |cur| cur.min(clamped)));
        for vi in 0..out.verts.len() {
            out.verts[vi] = out_orig_pos[vi] + out_disp[vi] * global_scale;
        }
    }

    // Shared cross-rail cache: maps canonical `edge_key(u_off, v_off)` -> `segments + 1` vertex indices
    // from `lo` to `hi` along the G1 rational conic fillet arc (or straight line on flat-cap terminations),
    // guaranteeing watertight vertex sharing across adjacent bevel strips, flat caps, and corner patches.
    let mut rails = FilletRails {
        cache: HashMap::new(),
        linear_rails,
        segments,
        op_id,
    };

    // 1. Emit original faces with their sector-mapped vertices (expanding 2-vert isolated cap pairs
    // along `rails.rail` when `segments > 1` so flat caps stay T-junction-free).
    for (fi, f) in mesh.faces.iter().enumerate() {
        let mut new_fv: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len() + segments);
        for &v in &f.verts {
            if let Some(nvs) = face_corner_map.get(&(fi, v)) {
                if segments > 1 && nvs.len() == 2 && nvs[0] != nvs[1] {
                    let (chain, _, _) =
                        rails.rail(nvs[0], nvs[1], &mut out.verts, &mut out_sec_nrm);
                    for nvi in chain {
                        if new_fv.last().copied() != Some(nvi) {
                            new_fv.push(nvi);
                        }
                    }
                } else {
                    for &nvi in nvs {
                        if new_fv.last().copied() != Some(nvi) {
                            new_fv.push(nvi);
                        }
                    }
                }
            }
        }
        if new_fv.len() > 1 && new_fv.first() == new_fv.last() {
            new_fv.pop();
        }
        if new_fv.len() >= 3 {
            let out_fi = out.add_face_with_tags(new_fv, f.op_id, Some(f.lineage), &f.tags);
            out.faces[out_fi].mat_id = f.mat_id;
            out.faces[out_fi].surface = f.surface;
        }
    }

    // 2. Emit bevel/fillet strips ONLY across selected edges (deterministic sorted order)
    let adj = mesh.build_adjacency();
    let mut sorted_sel: Vec<(usize, usize)> = sel_set.iter().copied().collect();
    sorted_sel.sort_unstable();
    let mut strips_emitted = 0usize;
    for (u, v) in sorted_sel {
        let Some(inc_faces) = adj.edge_faces.get(&(u, v)) else {
            continue;
        };
        if inc_faces.len() != 2 {
            continue;
        }
        let f0 = inc_faces[0];
        let f1 = inc_faces[1];
        let strip_mat = mesh.faces[f0].mat_id;
        let fv0 = &mesh.faces[f0].verts;
        let mut forward = false;
        for i in 0..fv0.len() {
            if fv0[i] == u && fv0[(i + 1) % fv0.len()] == v {
                forward = true;
                break;
            }
        }
        let (a, b) = if forward { (u, v) } else { (v, u) };
        let a0 = face_corner_map
            .get(&(f0, a))
            .and_then(|v| v.last().copied());
        let b0 = face_corner_map
            .get(&(f0, b))
            .and_then(|v| v.first().copied());
        let b1 = face_corner_map
            .get(&(f1, b))
            .and_then(|v| v.last().copied());
        let a1 = face_corner_map
            .get(&(f1, a))
            .and_then(|v| v.first().copied());
        if let (Some(a0), Some(b0), Some(b1), Some(a1)) = (a0, b0, b1, a1) {
            if segments == 1 {
                let mut quad: SmallVec<[usize; 4]> = SmallVec::new();
                for x in [a0, a1, b1, b0] {
                    if quad.last().copied() != Some(x) {
                        quad.push(x);
                    }
                }
                if quad.len() > 1 && quad.first() == quad.last() {
                    quad.pop();
                }
                if quad.len() >= 3 {
                    let bfi = out.add_face(quad, op_id, Some("bevel"));
                    out.faces[bfi].mat_id = strip_mat;
                    strips_emitted += 1;
                }
            } else {
                let (rail_a, _, _) = rails.rail(a0, a1, &mut out.verts, &mut out_sec_nrm);
                let (rail_b, _, _) = rails.rail(b0, b1, &mut out.verts, &mut out_sec_nrm);
                let s_cnt = rail_a.len().min(rail_b.len()).saturating_sub(1);
                for s in 0..s_cnt {
                    let mut quad: SmallVec<[usize; 4]> = SmallVec::new();
                    for x in [rail_a[s], rail_a[s + 1], rail_b[s + 1], rail_b[s]] {
                        if quad.last().copied() != Some(x) {
                            quad.push(x);
                        }
                    }
                    if quad.len() > 1 && quad.first() == quad.last() {
                        quad.pop();
                    }
                    if quad.len() >= 3 {
                        let bfi = out.add_face(quad, op_id, Some("bevel"));
                        out.faces[bfi].mat_id = strip_mat;
                        strips_emitted += 1;
                    }
                }
            }
        }
    }

    if strips_emitted == 0 {
        return Err(
            "bevel: selected edges could not be beveled at this width (0 bevel strips emitted)"
                .into(),
        );
    }

    // 3. Emit vertex corner polygons / smooth rational-conic patches at >= 3-selected-edge junctions
    for (poly, cmat) in corner_polys {
        if poly.len() < 3 {
            continue;
        }
        if segments == 1 {
            let cfi = out.add_face(poly, op_id, Some("bevel_corner"));
            out.faces[cfi].mat_id = cmat;
        } else if poly.len() == 3 {
            rails.emit_tri_patch(poly[0], poly[1], poly[2], cmat, &mut out, &mut out_sec_nrm);
        } else {
            let m = poly.len();
            let mut num = Vec3::ZERO;
            let mut den = 0.0f64;
            let mut n_sum = Vec3::ZERO;
            for r in 0..m {
                let u0 = poly[r];
                let u1 = poly[(r + 1) % m];
                let (_, ctrl, w) = rails.rail(u0, u1, &mut out.verts, &mut out_sec_nrm);
                num += out.verts[u0] + ctrl * (2.0 * w);
                den += 1.0 + 2.0 * w;
                n_sum += out_sec_nrm[u0];
            }
            let center_pt = num * (1.0 / den.max(1e-12));
            let center_nrm = if n_sum.len_sq() > 1e-12 {
                n_sum.normalized()
            } else {
                Vec3::ZERO
            };
            let c_mid = out.verts.len();
            out.verts.push(center_pt);
            out_sec_nrm.push(center_nrm);
            for r in 0..m {
                rails.emit_tri_patch(
                    c_mid,
                    poly[r],
                    poly[(r + 1) % m],
                    cmat,
                    &mut out,
                    &mut out_sec_nrm,
                );
            }
        }
    }

    let weld_eps = (mesh.aabb().size().len() * 1e-8).clamp(1e-12, 1e-7);
    out.weld_and_clean(weld_eps);
    out.ensure_outward_winding();

    // Tag newly created planar chamfer & corner faces with exact `AnalyticSurface::Plane` so
    // general polyhedron chamfers (e.g. `box | bevel("all", w)`) lift cleanly to analytic STEP.
    let planarity_tol = (out.aabb().size().len() * 1e-5).max(1e-7);
    for fi in 0..out.faces.len() {
        if out.faces[fi].surface.is_some() || out.faces[fi].verts.len() < 3 {
            continue;
        }
        let fnrm = out.face_normal(fi);
        if fnrm.len_sq() < 0.5 {
            continue;
        }
        let p0 = out.verts[out.faces[fi].verts[0]];
        let is_planar = out.faces[fi]
            .verts
            .iter()
            .all(|&vi| (out.verts[vi] - p0).dot(fnrm).abs() <= planarity_tol);
        if is_planar {
            let sid = out.add_surface(AnalyticSurface::plane(p0, fnrm));
            out.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
    Ok((out, min_clamped_w))
}

/// Exact Catmull-Clark subdivision (`levels` iterations) on closed manifold polyhedral meshes.
pub fn subsurf_catmull_clark(mesh: &PolyMesh, levels: usize, op_id: u32) -> PolyMesh {
    subsurf_catmull_clark_creased(mesh, levels, None, op_id)
}

/// Crease-aware Catmull-Clark subdivision: when `crease_deg` is `Some(deg)` (e.g. `Some(55.0)`),
/// edges with dihedral angle >= `deg` act as sharp Hoppe/DeRose semi-sharp creases (preventing
/// rim/dimension shrinkage on bowls, housings, and mechanical solids).
pub fn subsurf_catmull_clark_creased(
    mesh: &PolyMesh,
    levels: usize,
    crease_deg: Option<f64>,
    op_id: u32,
) -> PolyMesh {
    subsurf_catmull_clark_with_seam_creases(mesh, levels, crease_deg, false, op_id)
}

/// Like [`subsurf_catmull_clark_creased`], optionally also creasing concave / cross-surface
/// boolean seam edges (`>= 20°`) when `crease_seams` is true (`subsurf(..., crease=true)` in #764).
pub fn subsurf_catmull_clark_with_seam_creases(
    mesh: &PolyMesh,
    levels: usize,
    crease_deg: Option<f64>,
    crease_seams: bool,
    op_id: u32,
) -> PolyMesh {
    let cos_thresh = crease_deg.map(|d| d.to_radians().cos());
    let mut curr = mesh.clone();
    for _ in 0..levels.min(4) {
        curr = catmull_clark_step(&curr, cos_thresh, crease_seams, op_id);
    }
    curr
}

/// Count manifold edges whose adjacent face normals differ by more than `deg` degrees, split into
/// `(convex_count, concave_count)` using exact directed half-edge orientation (#764).
pub fn count_sharp_dihedral_edges(mesh: &PolyMesh, deg: f64) -> (usize, usize) {
    let n_faces = mesh.faces.len();
    if n_faces < 2 {
        return (0, 0);
    }
    let cos_thresh = deg.to_radians().cos();
    let face_normals: Vec<Vec3> = (0..n_faces).map(|fi| mesh.face_normal(fi)).collect();
    // (key=(lo<<32)|hi, fi, directed_lo_to_hi)
    let mut half_edges: Vec<(u64, u32, bool)> = Vec::with_capacity(n_faces * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        for i in 0..k {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % k];
            if a != b {
                let (u, v, fwd) = if a < b { (a, b, true) } else { (b, a, false) };
                half_edges.push((((u as u64) << 32) | (v as u64), fi as u32, fwd));
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(k, _, _)| k);
    let mut convex = 0usize;
    let mut concave = 0usize;
    let mut i = 0usize;
    while i < half_edges.len() {
        let key = half_edges[i].0;
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == key {
            j += 1;
        }
        if j - i == 2 {
            let f0 = half_edges[i].1 as usize;
            let f1 = half_edges[i + 1].1 as usize;
            let n0 = face_normals[f0];
            let n1 = face_normals[f1];
            if n0.len_sq() > 1e-18 && n1.len_sq() > 1e-18 && n0.dot(n1) < cos_thresh {
                let u = (key >> 32) as usize;
                let v = (key & 0xFFFF_FFFF) as usize;
                let e = if half_edges[i].2 {
                    mesh.verts[v] - mesh.verts[u]
                } else {
                    mesh.verts[u] - mesh.verts[v]
                };
                if n0.cross(n1).dot(e) < 0.0 {
                    concave += 1;
                } else {
                    convex += 1;
                }
            }
        }
        i = j;
    }
    (convex, concave)
}

/// Zero-HashMap, sort-based Catmull-Clark subdivision step (with optional sharp-crease preservation).
fn catmull_clark_step(
    mesh: &PolyMesh,
    crease_cos: Option<f64>,
    crease_seams: bool,
    op_id: u32,
) -> PolyMesh {
    let n_verts = mesh.verts.len();
    let n_faces = mesh.faces.len();
    let seam_cos = 20.0_f64.to_radians().cos();

    let face_normals: Vec<Vec3> = if crease_cos.is_some() || crease_seams {
        (0..n_faces).map(|fi| mesh.face_normal(fi)).collect()
    } else {
        Vec::new()
    };

    // 1. Face points & vertex-face accumulation in a single pass
    let mut face_pts: Vec<Vec3> = Vec::with_capacity(n_faces);
    let mut v_face_sum = vec![Vec3::ZERO; n_verts];
    let mut v_face_cnt = vec![0u32; n_verts];
    let mut corner_offsets: Vec<usize> = Vec::with_capacity(n_faces + 1);
    corner_offsets.push(0);
    for f in &mesh.faces {
        corner_offsets.push(corner_offsets.last().copied().unwrap_or(0) + f.verts.len());
    }
    let total_corners = *corner_offsets.last().unwrap_or(&0);
    let mut half_edges: Vec<(u64, u32, u32)> = Vec::with_capacity(total_corners);

    for (fi, f) in mesh.faces.iter().enumerate() {
        let k = f.verts.len();
        let base = corner_offsets[fi];
        let mut sum = Vec3::ZERO;
        for &vi in &f.verts {
            sum += mesh.verts[vi];
        }
        let fp = if k > 0 { sum / (k as f64) } else { Vec3::ZERO };
        face_pts.push(fp);
        for i in 0..k {
            let vi = f.verts[i];
            let vj = f.verts[(i + 1) % k];
            v_face_sum[vi] += fp;
            v_face_cnt[vi] += 1;
            if vi != vj {
                let (u, v) = if vi < vj { (vi, vj) } else { (vj, vi) };
                half_edges.push((
                    ((u as u64) << 32) | (v as u64),
                    fi as u32,
                    (base + i) as u32,
                ));
            }
        }
    }

    // 2. Sort half-edges to find unique edges, edge points, and O(1) corner->edge table (zero HashMaps/binary searches!)
    half_edges.sort_unstable_by_key(|&(k, _, _)| k);

    let mut v_edge_sum = vec![Vec3::ZERO; n_verts];
    let mut v_edge_cnt = vec![0u32; n_verts];
    let mut v_bnd_sum = vec![Vec3::ZERO; n_verts];
    let mut v_bnd_cnt = vec![0u32; n_verts];

    let mut corner_edge: Vec<u32> = vec![u32::MAX; total_corners];
    let mut edge_pts: Vec<Vec3> = Vec::with_capacity(half_edges.len() / 2 + 1);

    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let key = half_edges[i].0;
        let u = (key >> 32) as usize;
        let v = (key & 0xFFFF_FFFF) as usize;
        let mut j = i + 1;
        while j < m && half_edges[j].0 == key {
            j += 1;
        }
        let run = j - i;
        let mid = (mesh.verts[u] + mesh.verts[v]) * 0.5;
        let is_sharp_crease = if run == 2 {
            if let Some(ct) = crease_cos {
                let f0 = half_edges[i].1 as usize;
                let f1 = half_edges[i + 1].1 as usize;
                let dot = face_normals[f0].dot(face_normals[f1]);
                if dot < ct {
                    true
                } else if crease_seams && dot < seam_cos {
                    let df = face_pts[f1] - face_pts[f0];
                    let is_concave = df.dot(face_normals[f0]) > 1e-6 * df.len();
                    let cross_surface = mesh.faces[f0].surface != mesh.faces[f1].surface
                        || mesh.faces[f0].tags != mesh.faces[f1].tags;
                    is_concave || cross_surface
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            true
        };
        let ep = if run == 2 && !is_sharp_crease {
            (mesh.verts[u]
                + mesh.verts[v]
                + face_pts[half_edges[i].1 as usize]
                + face_pts[half_edges[i + 1].1 as usize])
                * 0.25
        } else {
            mid
        };
        let edge_id = edge_pts.len() as u32;
        edge_pts.push(ep);
        for item in &half_edges[i..j] {
            corner_edge[item.2 as usize] = edge_id;
        }

        v_edge_sum[u] += mid;
        v_edge_cnt[u] += 1;
        v_edge_sum[v] += mid;
        v_edge_cnt[v] += 1;
        if run == 1 || is_sharp_crease {
            v_bnd_sum[u] += mid;
            v_bnd_cnt[u] += 1;
            v_bnd_sum[v] += mid;
            v_bnd_cnt[v] += 1;
        }
        i = j;
    }

    let n_edges = edge_pts.len();
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.surfaces = mesh.surfaces.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();
    out.verts.reserve(n_verts + n_faces + n_edges);
    out.faces.reserve(n_faces * 4);

    // 3. Updated original vertices at indices 0..n_verts (DeRose crease/corner rules!)
    for vi in 0..n_verts {
        let p = mesh.verts[vi];
        let np = if v_bnd_cnt[vi] >= 3 {
            // Sharp corner (3+ crease edges meet): pin exact vertex position!
            p
        } else if v_bnd_cnt[vi] == 2 {
            // Smooth crease curve: (6*P + v_prev + v_next)/8 = 0.5*P + 0.25*(mid0 + mid1)
            v_bnd_sum[vi] * 0.25 + p * 0.5
        } else if v_bnd_cnt[vi] == 1 {
            (v_bnd_sum[vi] + p) * 0.5
        } else if v_face_cnt[vi] > 0 && v_edge_cnt[vi] == v_face_cnt[vi] {
            let n = v_face_cnt[vi] as f64;
            let inv_n = 1.0 / n;
            let inv_n2 = inv_n * inv_n;
            (v_face_sum[vi] + v_edge_sum[vi] * 2.0) * inv_n2 + p * ((n - 3.0) * inv_n)
        } else {
            p
        };
        out.verts.push(np);
    }

    // 4. Face points at n_verts..n_verts+n_faces
    let face_pt_base = out.verts.len();
    out.verts.extend_from_slice(&face_pts);

    // 5. Edge points at edge_pt_base..edge_pt_base+n_edges (already sorted by edge_key!)
    let edge_pt_base = out.verts.len();
    out.verts.extend_from_slice(&edge_pts);

    // 6. Emit one quad per face corner via O(1) direct `corner_edge` table lookup
    for (fi, f) in mesh.faces.iter().enumerate() {
        let fp_idx = face_pt_base + fi;
        let base = corner_offsets[fi];
        let k = f.verts.len();
        for ci in 0..k {
            let v_curr = f.verts[ci];
            let idx_next = corner_edge[base + ci];
            let idx_prev = corner_edge[base + (ci + k - 1) % k];
            if idx_next == u32::MAX || idx_prev == u32::MAX {
                continue;
            }
            let e_next = edge_pt_base + idx_next as usize;
            let e_prev = edge_pt_base + idx_prev as usize;
            let mut nf = Face::new(smallvec![v_curr, e_next, fp_idx, e_prev], f.lineage, op_id);
            nf.tags = f.tags.clone();
            nf.mat_id = f.mat_id;
            out.faces.push(nf);
        }
    }
    out
}

/// Hollow a closed solid with wall thickness `t`, optionally opening the top face
/// (ideal for enclosures, cups, housings).
pub fn shell_solid(
    mesh: &PolyMesh,
    thickness: f64,
    open_top: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !thickness.is_finite() || thickness <= 1e-9 {
        return Err("shell thickness must be positive".into());
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let sx = (sz.x - 2.0 * thickness) / sz.x.max(1e-9);
    let sy = (sz.y - 2.0 * thickness) / sz.y.max(1e-9);
    if sx <= 0.01 || sy <= 0.01 {
        return Err("shell thickness exceeds part dimensions".into());
    }
    if open_top {
        if thickness >= sz.z * 0.99 {
            return Err("shell thickness exceeds part height".into());
        }
    } else {
        let sz_s = (sz.z - 2.0 * thickness) / sz.z.max(1e-9);
        if sz_s <= 0.01 {
            return Err("shell thickness exceeds part height".into());
        }
    }

    if let Some(ZPrismFootprint {
        z0,
        z1,
        outer,
        holes,
    }) = extract_z_prism_footprint(mesh)
    {
        let inner_outer = offset_polygon_2d(&outer, thickness)
            .ok_or_else(|| "shell thickness exceeds wall or notch width".to_string())?;
        let mut inner_holes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(holes.len());
        for hole in &holes {
            let ih = offset_polygon_2d(hole, thickness)
                .ok_or_else(|| "shell thickness exceeds hole offset clearance".to_string())?;
            if !loops_disjoint_and_contained(&inner_outer, &ih) {
                return Err("shell thickness exceeds wall clearance around hole".into());
            }
            for prev in &inner_holes {
                let overlap = prev.iter().any(|&p| point_in_poly_2d(p, &ih))
                    || ih.iter().any(|&p| point_in_poly_2d(p, prev))
                    || (0..prev.len()).any(|i| {
                        let a = prev[i];
                        let b = prev[(i + 1) % prev.len()];
                        (0..ih.len())
                            .any(|j| segs_properly_intersect(a, b, ih[j], ih[(j + 1) % ih.len()]))
                    });
                if overlap {
                    return Err("shell thickness exceeds clearance between adjacent holes".into());
                }
            }
            inner_holes.push(ih);
        }
        let z_floor = z0 + thickness;
        let z_top_ext = if open_top {
            z1 + thickness.max(0.05 * sz.z.max(1e-6))
        } else {
            z1 - thickness
        };
        let mut cavity = if inner_holes.is_empty() {
            make_extrude_2d(&inner_outer, z_floor, z_top_ext, op_id)?
        } else {
            make_extrude_2d_with_holes(&inner_outer, &inner_holes, z_floor, z_top_ext, op_id)?
        };
        // Offset vertical analytic cylinders (outer curved walls, vertical corner fillets, and
        // through-hole bosses) inward by `thickness`. Snap polygon-mitered arc vertices onto the
        // exact analytic offset radius `R ± thickness` (eliminating `t * (sec(theta/2) - 1)` chord
        // miter drift) so shelled enclosures and cups export as 100% exact analytic B-Reps.
        let offset_cyls: Vec<(AnalyticSurface, bool, f64)> = collect_z_cylinder_surfaces(mesh)
            .into_iter()
            .filter_map(|(surf, ss)| {
                let r_orig = match surf {
                    AnalyticSurface::Cylinder { radius, .. } => radius,
                    _ => return None,
                };
                let d = if ss { -thickness } else { thickness };
                surf.offset(d).map(|off| (off, ss, r_orig))
            })
            .collect();
        if !offset_cyls.is_empty() {
            // Collect per-vertex incident vertical side-face normals on `cavity`.
            let nv = cavity.verts.len();
            let mut v_side_normals: Vec<SmallVec<[Vec3; 2]>> = vec![SmallVec::new(); nv];
            for fi in 0..cavity.faces.len() {
                let n = cavity.face_normal(fi);
                if n.len_sq() > 0.5 && n.z.abs() < 0.25 {
                    for &vi in &cavity.faces[fi].verts {
                        v_side_normals[vi].push(n);
                    }
                }
            }
            for (vi, side_normals) in v_side_normals.iter().enumerate() {
                if side_normals.is_empty() {
                    continue;
                }
                let p = cavity.verts[vi];
                for &(surf, ss, r_orig) in &offset_cyls {
                    let AnalyticSurface::Cylinder {
                        origin,
                        radius: r_off,
                        ..
                    } = surf
                    else {
                        continue;
                    };
                    let dx = p.x - origin.x;
                    let dy = p.y - origin.y;
                    let r = dx.hypot(dy);
                    if r < 1e-9 {
                        continue;
                    }
                    // Polygon-edge mitering shifts inscribed arc vertices strictly inward (`r < r_off`
                    // for convex `ss=true`, `r > r_off` for concave `ss=false`). At a flat-wall
                    // tangent point (`r > r_off` for convex), project along the flat wall to the exact
                    // tangent point (`r == r_off`) instead of pulling it off the flat wall!
                    let max_miter = (0.12 * thickness).min(0.25 * r_orig).max(1e-4);
                    if (r - r_off).abs() > max_miter || (r - r_off).abs() < 1e-12 {
                        continue;
                    }
                    let radial = Vec3::new(dx / r, dy / r, 0.0);
                    let expected_n = if ss { radial } else { -radial };
                    let inward_sag = if ss { r < r_off } else { r > r_off };
                    if inward_sag && side_normals.iter().all(|&fnrm| fnrm.dot(expected_n) > 0.85) {
                        cavity.verts[vi].x = origin.x + radial.x * r_off;
                        cavity.verts[vi].y = origin.y + radial.y * r_off;
                        break;
                    } else if !inward_sag && side_normals.len() == 2 {
                        // Tangent transition between a flat wall (normal `n_flat` exact at distance
                        // `r_off` from `origin`) and the first fillet chord: snap strictly along
                        // the flat wall so the flat wall stays planar AND the fillet touches at `r_off`.
                        let mut snapped = false;
                        for &n_flat in side_normals {
                            let d_flat = (p - origin).dot(n_flat);
                            if (d_flat.abs() - r_off).abs() < 1e-6 {
                                let sign = if d_flat >= 0.0 { 1.0 } else { -1.0 };
                                cavity.verts[vi].x = origin.x + n_flat.x * (sign * r_off);
                                cavity.verts[vi].y = origin.y + n_flat.y * (sign * r_off);
                                snapped = true;
                                break;
                            }
                        }
                        if snapped {
                            break;
                        }
                    }
                }
            }
            let cands: Vec<(AnalyticSurface, bool)> =
                offset_cyls.iter().map(|&(s, ss, _)| (s, ss)).collect();
            tag_matching_curved_surfaces(&mut cavity, &cands);
        }
        return boolean_op(mesh, &cavity, BoolOp::Difference, Some("cavity"), op_id);
    }

    crate::deform::solidify_mesh(mesh, thickness, -1.0, open_top, op_id)
}

/// Mirror a mesh across the X=0, Y=0, or Z=0 plane, optionally unioning with the original.
pub fn mirror_mesh(
    mesh: &PolyMesh,
    axis: char,
    union_with_orig: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let mut m = mesh.clone();
    match axis.to_ascii_lowercase() {
        'x' => m.scale(Vec3::new(-1.0, 1.0, 1.0)),
        'y' => m.scale(Vec3::new(1.0, -1.0, 1.0)),
        'z' => m.scale(Vec3::new(1.0, 1.0, -1.0)),
        _ => return Err(format!("invalid mirror axis '{axis}' (use x, y, z)")),
    }
    if union_with_orig {
        boolean_op(mesh, &m, BoolOp::Union, Some("mirror"), op_id)
    } else {
        Ok(m)
    }
}

/// Repeat a mesh linearly (defaulting to union for overlapping instances; pairwise-disjoint
/// instances use an O(1) AABB fast-path with zero CSG overhead).
/// Allows up to 256 total instances while bounding overlapping CSG unions at 64.
pub fn array_linear(
    mesh: &PolyMesh,
    count: usize,
    step: Vec3,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_linear_bounded(mesh, count, step, union_all, 0, op_id)
}

pub fn array_linear_bounded(
    mesh: &PolyMesh,
    count: usize,
    step: Vec3,
    union_all: bool,
    max_faces: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("array count must be >= 1".into());
    }
    const MAX_TOTAL: usize = 256;
    const MAX_CSG_UNIONS: usize = 64;
    if count > MAX_TOTAL {
        return Err(format!(
            "array count {count} exceeds limit ({MAX_TOTAL}). Split into batches of {MAX_TOTAL} or use inst(proto, at=[...])"
        ));
    }
    let mut acc = mesh.clone();
    let mut inst_bbs: Vec<crate::math::Aabb> = Vec::with_capacity(count);
    inst_bbs.push(mesh.aabb());
    let mut csg_unions = 0usize;
    for i in 1..count {
        let mut inst = mesh.clone();
        inst.translate(step * (i as f64));
        let ibb = inst.aabb();
        if union_all && inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
            csg_unions += 1;
            if csg_unions > MAX_CSG_UNIONS {
                return Err(format!(
                    "overlapping array CSG unions exceed limit ({MAX_CSG_UNIONS}); separate instances or reduce count"
                ));
            }
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
            if max_faces > 0 && acc.faces.len() > max_faces {
                return Err(format!(
                    "array union exceeded face limit ({} > {max_faces}); reduce count or simplify input",
                    acc.faces.len()
                ));
            }
        } else {
            acc.append_mesh(&inst);
            if max_faces > 0 && acc.faces.len() > max_faces {
                return Err(format!(
                    "array exceeded face limit ({} > {max_faces}); reduce count or simplify input",
                    acc.faces.len()
                ));
            }
        }
        inst_bbs.push(ibb);
    }
    if !union_all {
        acc.placement_count = mesh.placement_count.max(1).saturating_mul(count);
    }
    Ok(acc)
}

/// Repeat a mesh radially around the specified axis (`'x'`, `'y'`, or `'z'`), optionally
/// offset radially by `radius` before rotating.
/// Pairwise-disjoint instances use an O(1) AABB fast-path with zero CSG overhead (up to 256
/// total instances; overlapping CSG unions bounded at 64).
pub fn array_radial_ex(
    mesh: &PolyMesh,
    count: usize,
    radius: f64,
    axis: char,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_radial_ex_bounded(mesh, count, radius, axis, union_all, 0, op_id)
}

pub fn array_radial_ex_bounded(
    mesh: &PolyMesh,
    count: usize,
    radius: f64,
    axis: char,
    union_all: bool,
    max_faces: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if count == 0 {
        return Err("radial array count must be >= 1".into());
    }
    if !radius.is_finite() {
        return Err("radial array radius must be finite".into());
    }
    let ax = axis.to_ascii_lowercase();
    if !matches!(ax, 'x' | 'y' | 'z') {
        return Err(format!(
            "invalid radial array axis '{axis}' (use x, y, or z)"
        ));
    }
    const MAX_TOTAL: usize = 256;
    const MAX_CSG_UNIONS: usize = 64;
    if count > MAX_TOTAL {
        return Err(format!(
            "radial array count {count} exceeds limit ({MAX_TOTAL}). Split into batches of {MAX_TOTAL} or use inst(proto, at=[...], rot=[...])"
        ));
    }
    let mut base = mesh.clone();
    if radius.abs() > 1e-12 {
        let offset = match ax {
            'x' => Vec3::new(0.0, radius, 0.0),
            'y' => Vec3::new(radius, 0.0, 0.0),
            _ => Vec3::new(radius, 0.0, 0.0),
        };
        base.translate(offset);
    }
    let mut acc = base.clone();
    let mut inst_bbs: Vec<crate::math::Aabb> = Vec::with_capacity(count);
    inst_bbs.push(base.aabb());
    let mut csg_unions = 0usize;
    for i in 1..count {
        let mut inst = base.clone();
        let ang = 360.0 * (i as f64) / (count as f64);
        match ax {
            'x' => inst.rotate_deg(ang, 0.0, 0.0),
            'y' => inst.rotate_deg(0.0, ang, 0.0),
            _ => inst.rotate_deg(0.0, 0.0, ang),
        }
        let ibb = inst.aabb();
        if union_all && inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
            csg_unions += 1;
            if csg_unions > MAX_CSG_UNIONS {
                return Err(format!(
                    "overlapping radial array CSG unions exceed limit ({MAX_CSG_UNIONS}); increase r or reduce count"
                ));
            }
            acc = boolean_op(&acc, &inst, BoolOp::Union, None, op_id)?;
            if max_faces > 0 && acc.faces.len() > max_faces {
                return Err(format!(
                    "radial array union exceeded face limit ({} > {max_faces}); reduce count or simplify input",
                    acc.faces.len()
                ));
            }
        } else {
            acc.append_mesh(&inst);
            if max_faces > 0 && acc.faces.len() > max_faces {
                return Err(format!(
                    "radial array exceeded face limit ({} > {max_faces}); reduce count or simplify input",
                    acc.faces.len()
                ));
            }
        }
        inst_bbs.push(ibb);
    }
    if !union_all {
        acc.placement_count = mesh.placement_count.max(1).saturating_mul(count);
    }
    Ok(acc)
}

/// Repeat a mesh radially around the Z axis, optionally offset radially by `radius` along +X before rotating.
pub fn array_radial_with_radius(
    mesh: &PolyMesh,
    count: usize,
    radius: f64,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_radial_ex(mesh, count, radius, 'z', union_all, op_id)
}

/// Repeat a mesh radially around the Z axis (zero radial offset).
pub fn array_radial(
    mesh: &PolyMesh,
    count: usize,
    union_all: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    array_radial_ex(mesh, count, 0.0, 'z', union_all, op_id)
}

/// Topology-preserving Quadric Error Metric (QEM) mesh decimation with Edelsbrunner Link-Condition.
/// Reduces face count toward `target_ratio` (in `(0, 1]`, with a 5% floor) or `target_faces` while keeping
/// watertight manifold solids watertight (`NM=0`) and preventing normal flips. On inputs
/// cleared by the strict self-intersection check, only return a cleared simplification.
pub fn decimate_mesh(
    mesh: &PolyMesh,
    target_ratio: f64,
    target_faces: Option<usize>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("decimate: empty mesh".into());
    }
    if !target_ratio.is_finite() || target_ratio <= 0.0 || target_ratio > 1.0 {
        return Err(format!(
            "decimate: ratio must be finite and in (0, 1] (got {target_ratio}). Use faces= for an absolute target."
        ));
    }
    let ratio = target_ratio.max(0.05);
    let mut tris = decimation_triangles(mesh);
    let orig_tris = tris.len();
    let mut goal = target_faces
        .map(|tf| tf.max(4))
        .unwrap_or_else(|| ((orig_tris as f64) * ratio).round().max(4.0) as usize);
    if orig_tris <= goal {
        return Ok(mesh.clone());
    }

    let clean = check_self_intersections(mesh, SELF_INTERSECTION_BUDGET) == OverlapCheck::Clear;
    loop {
        let index = if clean {
            CollapseIndex::new(mesh.aabb(), &mesh.verts, tris.iter().map(|t| t.0))
        } else {
            None
        };
        let mut out = decimate_to_goal(mesh, tris, goal, op_id, index);
        if !clean {
            return Ok(out);
        }
        if check_self_intersections(&out, SELF_INTERSECTION_BUDGET) == OverlapCheck::Clear {
            out.add_certificates(true, false);
            return Ok(out);
        }
        // Compaction can change the validator's normalization, choice of frame or
        // candidate budget. In that rare case try a shorter prefix of safe collapses.
        let collapses = (orig_tris - out.faces.len()) / 2;
        if collapses <= 1 {
            let mut original = mesh.clone();
            original.add_certificates(true, false);
            return Ok(original);
        }
        goal = orig_tris - 2 * (collapses / 2);
        tris = decimation_triangles(mesh);
    }
}

type DecimationTri = ([usize; 3], u16, SmallVec<[Tag; 2]>);

fn decimation_triangles(mesh: &PolyMesh) -> Vec<DecimationTri> {
    let mut tris = Vec::new();
    for (fi, f) in mesh.faces.iter().enumerate() {
        for tri in mesh.triangulate_face(fi) {
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0] {
                tris.push((tri, f.mat_id, f.tags.clone()));
            }
        }
    }
    tris
}

fn preserves_incident_normal(t: [usize; 3], verts: &[Vec3], u: usize, v: usize, p: Vec3) -> bool {
    if t.contains(&u) && t.contains(&v) {
        return true; // This triangle disappears.
    }
    let [a, b, c] = t.map(|i| verts[i]);
    let old = (b - a).cross(c - a);
    let old_len = old.len();
    if old_len < 1e-12 {
        return true;
    }
    let [a, b, c] = t.map(|i| if i == u || i == v { p } else { verts[i] });
    let new = (b - a).cross(c - a);
    let new_len = new.len();
    new_len >= 1e-12 && old.dot(new) / (old_len * new_len) >= 0.25
}

fn decimate_to_goal(
    mesh: &PolyMesh,
    mut tris: Vec<DecimationTri>,
    goal: usize,
    op_id: u32,
    mut index: Option<CollapseIndex>,
) -> PolyMesh {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    let mut verts = mesh.verts.clone();
    let orig_tris = tris.len();
    // Per-vertex 4x4 symmetric Quadric Error Matrix stored as 10 upper-triangular floats
    #[derive(Clone, Copy, Default)]
    struct Quadric([f64; 10]);
    impl Quadric {
        #[inline]
        fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
            Self([
                a * a,
                a * b,
                a * c,
                a * d,
                b * b,
                b * c,
                b * d,
                c * c,
                c * d,
                d * d,
            ])
        }
        #[inline]
        fn add_assign(&mut self, o: &Quadric) {
            for i in 0..10 {
                self.0[i] += o.0[i];
            }
        }
        #[inline]
        fn add(&self, o: &Quadric) -> Quadric {
            let mut r = Quadric::default();
            for i in 0..10 {
                r.0[i] = self.0[i] + o.0[i];
            }
            r
        }
        #[inline]
        fn eval(&self, p: Vec3) -> f64 {
            let (x, y, z) = (p.x, p.y, p.z);
            let q = &self.0;
            (x * (q[0] * x + 2.0 * (q[1] * y + q[2] * z + q[3]))
                + y * (q[4] * y + 2.0 * (q[5] * z + q[6]))
                + z * (q[7] * z + 2.0 * q[8])
                + q[9])
                .max(0.0)
        }
    }

    let mut quadrics = vec![Quadric::default(); verts.len()];
    let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); verts.len()];
    let mut alive_tri = vec![true; tris.len()];
    let mut alive_vert = vec![true; verts.len()];

    for (ti, (t, _, _)) in tris.iter().enumerate() {
        let p0 = verts[t[0]];
        let p1 = verts[t[1]];
        let p2 = verts[t[2]];
        let cr = (p1 - p0).cross(p2 - p0);
        let area2 = cr.len();
        if area2 > 1e-12 {
            let scale = (area2 * 0.5).sqrt().max(1e-4) / area2;
            let nw = cr * scale;
            let dw = -nw.dot(p0);
            let pq = Quadric::from_plane(nw.x, nw.y, nw.z, dw);
            for &vi in t {
                quadrics[vi].add_assign(&pq);
            }
        }
        for &vi in t {
            v_tris[vi].push(ti);
        }
    }

    #[derive(Clone, Copy)]
    struct EdgeItem {
        cost: f64,
        u: usize,
        v: usize,
        ver_u: u32,
        ver_v: u32,
        best_pt: Vec3,
    }
    impl PartialEq for EdgeItem {
        fn eq(&self, other: &Self) -> bool {
            self.cost.total_cmp(&other.cost) == Ordering::Equal
                && self.u == other.u
                && self.v == other.v
        }
    }
    impl Eq for EdgeItem {}
    impl PartialOrd for EdgeItem {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for EdgeItem {
        fn cmp(&self, other: &Self) -> Ordering {
            other
                .cost
                .total_cmp(&self.cost)
                .then_with(|| self.u.cmp(&other.u))
                .then_with(|| self.v.cmp(&other.v))
        }
    }

    let qem_aabb_pad: f64 = 0.25;
    let qem_det_eps: f64 = 1e-8;
    let eval_edge = |u: usize, v: usize, verts: &[Vec3], quadrics: &[Quadric]| -> (f64, Vec3) {
        let q = quadrics[u].add(&quadrics[v]);
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let mut best = (q.eval(pm), pm);
        let eu = q.eval(pu);
        if eu < best.0 {
            best = (eu, pu);
        }
        let ev = q.eval(pv);
        if ev < best.0 {
            best = (ev, pv);
        }

        // Exact Garland-Heckbert 3x3 symmetric QEM optimal point: A * x = -b
        let a00 = q.0[0];
        let a01 = q.0[1];
        let a02 = q.0[2];
        let b0 = -q.0[3];
        let a11 = q.0[4];
        let a12 = q.0[5];
        let b1 = -q.0[6];
        let a22 = q.0[7];
        let b2 = -q.0[8];
        let c00 = a11 * a22 - a12 * a12;
        let c01 = a02 * a12 - a01 * a22;
        let c02 = a01 * a12 - a02 * a11;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if det.abs() > qem_det_eps {
            let inv_d = 1.0 / det;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = a01 * a02 - a00 * a12;
            let c22 = a00 * a11 - a01 * a01;
            let opt = Vec3::new(
                (c00 * b0 + c01 * b1 + c02 * b2) * inv_d,
                (c01 * b0 + c11 * b1 + c12 * b2) * inv_d,
                (c02 * b0 + c12 * b1 + c22 * b2) * inv_d,
            );
            let elen = (pu - pv).len() * qem_aabb_pad;
            let mn = Vec3::new(
                pu.x.min(pv.x) - elen,
                pu.y.min(pv.y) - elen,
                pu.z.min(pv.z) - elen,
            );
            let mx = Vec3::new(
                pu.x.max(pv.x) + elen,
                pu.y.max(pv.y) + elen,
                pu.z.max(pv.z) + elen,
            );
            if opt.x.is_finite()
                && opt.y.is_finite()
                && opt.z.is_finite()
                && opt.x >= mn.x
                && opt.x <= mx.x
                && opt.y >= mn.y
                && opt.y <= mx.y
                && opt.z >= mn.z
                && opt.z <= mx.z
            {
                let eo = q.eval(opt);
                if eo < best.0 {
                    best = (eo, opt);
                }
            }
        }
        let len_pen = (pu - pv).len_sq() * 1e-10;
        (best.0 + len_pen, best.1)
    };

    let mut vert_ver = vec![0u32; verts.len()];
    let mut seen_edges = crate::fasthash::set_with_capacity::<(usize, usize)>(tris.len() * 2);
    let mut heap: BinaryHeap<EdgeItem> = BinaryHeap::with_capacity(tris.len() * 2);

    for (t, _, _) in &tris {
        for &(a, b) in &[(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let e = if a < b { (a, b) } else { (b, a) };
            if seen_edges.insert(e) {
                let (cost, best_pt) = eval_edge(e.0, e.1, &verts, &quadrics);
                heap.push(EdgeItem {
                    cost,
                    u: e.0,
                    v: e.1,
                    ver_u: 0,
                    ver_v: 0,
                    best_pt,
                });
            }
        }
    }

    let mut live_count = orig_tris;
    let mut nbrs_u: Vec<usize> = Vec::with_capacity(16);
    let mut nbrs_v: Vec<usize> = Vec::with_capacity(16);

    while live_count > goal {
        let Some(item) = heap.pop() else { break };
        let (u, v) = (item.u, item.v);
        if !alive_vert[u]
            || !alive_vert[v]
            || vert_ver[u] != item.ver_u
            || vert_ver[v] != item.ver_v
        {
            continue;
        }

        // Gather neighbors of u and v across live incident triangles
        nbrs_u.clear();
        nbrs_v.clear();
        let mut shared_tris = 0usize;
        for &ti in &v_tris[u] {
            if !alive_tri[ti] {
                continue;
            }
            let t = tris[ti].0;
            let has_v = t[0] == v || t[1] == v || t[2] == v;
            if has_v {
                shared_tris += 1;
            }
            for &w in &t {
                if w != u && !nbrs_u.contains(&w) {
                    nbrs_u.push(w);
                }
            }
        }
        if shared_tris != 2 {
            // Skip boundary or non-2-manifold edges to guarantee closed manifold preservation
            continue;
        }
        for &ti in &v_tris[v] {
            if !alive_tri[ti] {
                continue;
            }
            for &w in &tris[ti].0 {
                if w != v && !nbrs_v.contains(&w) {
                    nbrs_v.push(w);
                }
            }
        }

        // Full Edelsbrunner Link-Condition:
        // 0-simplex: lk(u) ∩ lk(v) must equal the 2 opposite vertices (c0, c1) of the shared tris.
        // 1-simplex: (c0, c1) cannot simultaneously form surviving triangles with both u and v
        // (which collapses a 4-tri tetrahedron component into two zero-volume opposing triangles).
        let mut common_verts = [0usize; 2];
        let mut common = 0usize;
        for &w in &nbrs_u {
            if w != v && nbrs_v.contains(&w) {
                if common < 2 {
                    common_verts[common] = w;
                }
                common += 1;
            }
        }
        if common != 2 {
            continue;
        }
        let (c0, c1) = (common_verts[0], common_verts[1]);
        let u_has_c0c1 = v_tris[u].iter().any(|&ti| {
            alive_tri[ti] && {
                let t = tris[ti].0;
                t.contains(&c0) && t.contains(&c1)
            }
        });
        let v_has_c0c1 = v_tris[v].iter().any(|&ti| {
            alive_tri[ti] && {
                let t = tris[ti].0;
                t.contains(&c0) && t.contains(&c1)
            }
        });
        if u_has_c0c1 && v_has_c0c1 {
            continue;
        }

        let incident = v_tris[u].iter().chain(&v_tris[v])
            .copied().filter(|&ti| alive_tri[ti]).map(|ti| (ti, tris[ti].0));
        // On a guarded edge an endpoint may keep a thin wall intact even when
        // the QEM optimum crosses it. Apply the same normal check to each point.
        let endpoints = [verts[u], verts[v]];
        let fallback = if index.is_some() { &endpoints[..] } else { &[] };
        let mut candidates = std::iter::once(item.best_pt)
            .chain(fallback.iter().copied().filter(|&p| p != item.best_pt));
        let Some(new_p) = candidates.find(|&p| {
            p.is_finite()
                && incident.clone().all(|(_, t)| preserves_incident_normal(t, &verts, u, v, p))
                && index.as_mut().is_none_or(|idx| idx.try_collapse(u, v, p, &verts, incident.clone()))
        }) else {
            continue;
        };

        // Perform collapse: merge v into u at new_p
        verts[u] = new_p;
        quadrics[u] = quadrics[u].add(&quadrics[v]);
        alive_vert[v] = false;
        vert_ver[u] = vert_ver[u].wrapping_add(1);

        let moved = std::mem::take(&mut v_tris[v]);
        for ti in moved {
            if !alive_tri[ti] {
                continue;
            }
            let t = &mut tris[ti].0;
            if t[0] == u || t[1] == u || t[2] == u {
                alive_tri[ti] = false;
                live_count = live_count.saturating_sub(1);
            } else {
                for slot in t.iter_mut() {
                    if *slot == v {
                        *slot = u;
                    }
                }
                v_tris[u].push(ti);
            }
        }
        v_tris[u].retain(|&ti| alive_tri[ti]);

        // Re-score incident edges of u
        let mut uniq_n: Vec<usize> = Vec::with_capacity(16);
        for &ti in &v_tris[u] {
            for &w in &tris[ti].0 {
                if w != u && alive_vert[w] && !uniq_n.contains(&w) {
                    uniq_n.push(w);
                }
            }
        }
        for w in uniq_n {
            let (a, b) = if u < w { (u, w) } else { (w, u) };
            let (cost, best_pt) = eval_edge(a, b, &verts, &quadrics);
            heap.push(EdgeItem {
                cost,
                u: a,
                v: b,
                ver_u: vert_ver[a],
                ver_v: vert_ver[b],
                best_pt,
            });
        }
    }

    // Compact live vertices and triangles into output PolyMesh
    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.surfaces = mesh.surfaces.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();
    let mut remap: Vec<Option<usize>> = vec![None; verts.len()];
    for (ti, (t, mat_id, tags)) in tris.into_iter().enumerate() {
        if !alive_tri[ti] {
            continue;
        }
        let mut nv = SmallVec::<[usize; 4]>::new();
        for vi in t {
            let mapped = match remap[vi] {
                Some(id) => id,
                None => {
                    let id = out.add_vert(verts[vi]);
                    remap[vi] = Some(id);
                    id
                }
            };
            nv.push(mapped);
        }
        let fi = out.add_face(nv, op_id, None);
        out.faces[fi].mat_id = mat_id;
        out.faces[fi].tags = tags;
    }
    if let Some(field) = crate::spatial::CornerColorField::of(mesh) {
        field.paint(&mut out);
    }
    out.ensure_outward_winding();
    out
}

/// Parameters for painting or baking per-face-corner vertex colors (`COLOR_0` in glTF 2.0).
#[derive(Debug, Clone)]
pub struct VColorParams {
    /// Optional face selector (`None` = all faces).
    pub selector: Option<FaceSelector>,
    /// Solid base color in display sRGB + alpha (used when `low`/`high` are not set).
    pub color: Option<[f32; 4]>,
    /// Optional gradient low-end color (display sRGB + alpha) along `axis`.
    pub low: Option<[f32; 4]>,
    /// Optional gradient high-end color (display sRGB + alpha) along `axis`.
    pub high: Option<[f32; 4]>,
    /// Gradient axis: `0` = X, `1` = Y, `2` = Z (default `2`).
    pub axis: usize,
    /// Optional directional light vector for baked shading (normalized internally).
    pub sun: Option<Vec3>,
    /// Optional shadow tint color (display sRGB + alpha); when `None`, blends toward `base * ambient`.
    pub shadow: Option<[f32; 4]>,
    /// Ambient floor in `[0, 1]` when baking directional shading without explicit `shadow` (default `0.35`).
    pub ambient: f32,
    /// Stepped toon ramp count (`0` = smooth half-Lambert, `>= 2` = discrete toon bands, e.g. `3`).
    pub steps: u32,
    /// Underside / ground-base ambient occlusion strength in `[0, 1]` (default `0.0`).
    pub ao: f32,
    /// When `true`, multiplies into existing corner colors instead of replacing them.
    pub multiply: bool,
}

impl Default for VColorParams {
    fn default() -> Self {
        Self {
            selector: None,
            color: None,
            low: None,
            high: None,
            axis: 2,
            sun: None,
            shadow: None,
            ambient: 0.35,
            steps: 0,
            ao: 0.0,
            multiply: false,
        }
    }
}

/// Paint or bake per-face-corner vertex colors (`Face::colors`, display sRGB RGBA) for
/// glTF 2.0 `COLOR_0` export: solid face painting, axis gradients, directional/toon shading,
/// and underside/base ambient occlusion darkening.
pub fn op_vcolor(mesh: &PolyMesh, params: &VColorParams) -> Result<PolyMesh, String> {
    if params.axis > 2 {
        return Err(format!(
            "vcolor: axis must be 0 (x), 1 (y), or 2 (z) (got {})",
            params.axis
        ));
    }
    if !params.ambient.is_finite() || !(0.0..=1.0).contains(&params.ambient) {
        return Err(format!(
            "vcolor: ambient must be in [0, 1] (got {})",
            params.ambient
        ));
    }
    if !params.ao.is_finite() || !(0.0..=1.0).contains(&params.ao) {
        return Err(format!("vcolor: ao must be in [0, 1] (got {})", params.ao));
    }
    if params.steps == 1 {
        return Err("vcolor: steps must be 0 (smooth) or >= 2 (toon bands)".into());
    }

    let do_shade = params.sun.is_some() || params.steps >= 2 || params.shadow.is_some();
    let sun_dir = if do_shade {
        let raw = params.sun.unwrap_or(Vec3::new(0.4, -0.4, 0.8));
        if raw.len_sq() <= 1e-12 || !raw.x.is_finite() || !raw.y.is_finite() || !raw.z.is_finite() {
            return Err("vcolor: sun direction must be a finite non-zero vector".into());
        }
        raw.normalized()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };

    let mut out = mesh.clone();
    let bb = out.aabb();
    let (ax_min, ax_span) = if bb.is_valid() {
        let (lo, hi) = match params.axis {
            0 => (bb.min.x, bb.max.x),
            1 => (bb.min.y, bb.max.y),
            _ => (bb.min.z, bb.max.z),
        };
        (lo, (hi - lo).max(1e-9))
    } else {
        (0.0, 1.0)
    };
    let (z_min, z_span) = if bb.is_valid() {
        (bb.min.z, (bb.max.z - bb.min.z).max(1e-9))
    } else {
        (0.0, 1.0)
    };

    let selected: Vec<bool> = match &params.selector {
        Some(sel) => {
            let mut flags = vec![false; out.faces.len()];
            for fi in sel.select(&out) {
                if fi < flags.len() {
                    flags[fi] = true;
                }
            }
            flags
        }
        None => vec![true; out.faces.len()],
    };

    let corner_normals = if out.has_any_smooth() {
        Some(out.compute_corner_normals_flat())
    } else {
        None
    };

    for (fi, &is_sel) in selected.iter().enumerate() {
        if !is_sel {
            continue;
        }
        let face_n = out.face_normal(fi);
        let n_verts = out.faces[fi].verts.len();
        let has_prev = out.faces[fi].colors.len() == n_verts;
        let prev_colors = if has_prev {
            out.faces[fi].colors.clone()
        } else {
            Vec::new()
        };

        let mut new_colors = Vec::with_capacity(n_verts);
        for (ci, &vi) in out.faces[fi].verts.iter().enumerate() {
            let p = out.verts[vi];
            let n = corner_normals
                .as_ref()
                .and_then(|(flat, offs)| flat.get(offs[fi] + ci))
                .copied()
                .unwrap_or(face_n);

            // 1. Base color: gradient (low..high) > explicit color > existing corner color > white
            let mut rgba = if let (Some(lo_c), Some(hi_c)) = (params.low, params.high) {
                let coord = match params.axis {
                    0 => p.x,
                    1 => p.y,
                    _ => p.z,
                };
                let t = ((coord - ax_min) / ax_span).clamp(0.0, 1.0) as f32;
                [
                    lo_c[0] + (hi_c[0] - lo_c[0]) * t,
                    lo_c[1] + (hi_c[1] - lo_c[1]) * t,
                    lo_c[2] + (hi_c[2] - lo_c[2]) * t,
                    lo_c[3] + (hi_c[3] - lo_c[3]) * t,
                ]
            } else if let Some(c) = params.color {
                c
            } else if has_prev && !params.multiply {
                prev_colors[ci]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };

            // 2. Directional / stepped toon shading
            if do_shade {
                let ndl = n.dot(sun_dir).clamp(-1.0, 1.0) as f32;
                let half_lambert = (0.5 * ndl + 0.5).clamp(0.0, 1.0);
                let factor = if params.steps >= 2 {
                    let s = params.steps as f32;
                    ((half_lambert * s).floor().min(s - 1.0)) / (s - 1.0)
                } else {
                    half_lambert
                };
                if let Some(sh) = params.shadow {
                    for (ch, &sh_c) in rgba.iter_mut().zip(&sh).take(3) {
                        *ch = sh_c + (*ch - sh_c) * factor;
                    }
                } else {
                    let shade = params.ambient + (1.0 - params.ambient) * factor;
                    for ch in rgba.iter_mut().take(3) {
                        *ch *= shade;
                    }
                }
            }

            // 3. Underside & ground-base ambient occlusion darkening
            if params.ao > 1e-6 {
                let underside = (0.5 * (1.0 - n.z as f32)).clamp(0.0, 1.0);
                let z_norm = ((p.z - z_min) / z_span).clamp(0.0, 1.0) as f32;
                let base_occ = 1.0 - z_norm.powf(0.6);
                let occ = (0.55 * underside + 0.45 * base_occ).clamp(0.0, 1.0);
                let ao_mul = (1.0 - params.ao * occ).clamp(0.0, 1.0);
                for ch in rgba.iter_mut().take(3) {
                    *ch *= ao_mul;
                }
            }

            // 4. Optional multiply mode for layering passes
            if params.multiply && has_prev {
                let pc = prev_colors[ci];
                for (ch, &p_c) in rgba.iter_mut().zip(&pc) {
                    *ch *= p_c;
                }
            }

            for ch in &mut rgba {
                *ch = ch.clamp(0.0, 1.0);
            }
            new_colors.push(rgba);
        }
        out.faces[fi].colors = new_colors;
    }

    Ok(out)
}

/// A 2D line segment `((x0, y0), (x1, y1))`.
pub type Seg2D = ((f64, f64), (f64, f64));

/// A 2D or 3D polyline/loop to imprint onto planar faces at zero depth.
#[derive(Debug, Clone)]
pub enum ImprintCurve {
    /// 2D curve `(x, y)` in the target planar face's tangent frame (or world XY for horizontal faces).
    Poly2D {
        pts: Vec<(f64, f64)>,
        closed: bool,
    },
    /// 3D curve `(x, y, z)` projected orthogonally onto the target planar face(s).
    Poly3D {
        pts: Vec<Vec3>,
        closed: bool,
    },
    /// Exact 2D boundary segments (typically extracted from `text(...)` or a planar-capped solid),
    /// where odd-even parity classifies interior imprinted regions.
    Segments2D(Vec<Seg2D>),
}

/// Extract exact 2D XY silhouette boundary segments from the `+Z` (`top`) cap faces of a mesh
/// (such as `make_text_3d` lettering or an extruded 2D profile). Shared interior grid edges
/// cancel out automatically so strokes and counter holes (e.g. `O`, `P`, `0`, `8`) stay exact.
pub fn extract_mesh_imprint_segments(mesh: &PolyMesh) -> Result<Vec<Seg2D>, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("imprint: source mesh is empty".into());
    }
    let quant = |x: f64, y: f64| -> (i64, i64) {
        ((x * 1e7).round() as i64, (y * 1e7).round() as i64)
    };
    let mut pts_2d: Vec<(f64, f64)> = Vec::new();
    let mut pt_map: HashMap<(i64, i64), usize> = HashMap::new();
    let mut intern = |x: f64, y: f64| -> usize {
        let key = quant(x, y);
        if let Some(&idx) = pt_map.get(&key) {
            idx
        } else {
            let idx = pts_2d.len();
            pts_2d.push((x, y));
            pt_map.insert(key, idx);
            idx
        }
    };

    // Prefer `+Z` top faces; fall back to `-Z` bottom faces if no top faces exist.
    let mut cap_faces: Vec<usize> = (0..mesh.faces.len())
        .filter(|&fi| mesh.face_normal(fi).z > 0.7)
        .collect();
    if cap_faces.is_empty() {
        cap_faces = (0..mesh.faces.len())
            .filter(|&fi| mesh.face_normal(fi).z < -0.7)
            .collect();
    }
    if cap_faces.is_empty() {
        return Err("imprint: source mesh has no horizontal cap faces to project".into());
    }

    let mut dir_counts: HashMap<(usize, usize), i32> = HashMap::new();
    for fi in cap_faces {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let va = mesh.verts[fv[i]];
            let vb = mesh.verts[fv[(i + 1) % k]];
            let u = intern(va.x, va.y);
            let v = intern(vb.x, vb.y);
            if u == v {
                continue;
            }
            if let Some(c) = dir_counts.get_mut(&(v, u)) {
                *c -= 1;
                if *c == 0 {
                    dir_counts.remove(&(v, u));
                }
            } else {
                *dir_counts.entry((u, v)).or_insert(0) += 1;
            }
        }
    }

    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(dir_counts.len());
    for ((u, v), count) in dir_counts {
        if count > 0 {
            let a = pts_2d[u];
            let b = pts_2d[v];
            if (b.0 - a.0).hypot(b.1 - a.1) > 1e-9 {
                segs.push((a, b));
            }
        }
    }
    if segs.is_empty() {
        return Err("imprint: source mesh produced no boundary edges".into());
    }
    Ok(segs)
}

/// Zero-depth planar-face imprint: projects 2D/3D polylines or mesh/text outlines onto selected
/// planar faces, subdividing each target face with constrained Delaunay triangulation so the
/// exact curve edges become coplanar mesh edges and STEP split-face boundaries while preserving
/// watertightness and exact volume.
pub fn imprint_curves_on_faces(
    mesh: &PolyMesh,
    curves: &[ImprintCurve],
    selector: Option<&FaceSelector>,
    imprint_tag: &str,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("imprint: target mesh is empty".into());
    }
    if curves.is_empty() {
        return Err("imprint: no curves provided".into());
    }

    // 1. Choose candidate target faces.
    let target_faces: Vec<usize> = if let Some(sel) = selector {
        sel.select(mesh)
    } else {
        // When no explicit `faces=` selector is given:
        // - If any 3D curve is supplied, select planar faces whose plane is closest to the 3D points.
        // - Otherwise (2D curves / `text(...)`), default to `FaceSelector::Top`.
        let mut pts3: Vec<Vec3> = Vec::new();
        for c in curves {
            if let ImprintCurve::Poly3D { pts, .. } = c {
                pts3.extend_from_slice(pts);
            }
        }
        if !pts3.is_empty() {
            let bb = mesh.aabb();
            let diag = bb.size().len().max(1.0);
            let plane_tol = 1e-3 * diag;
            let mut matched: Vec<usize> = Vec::new();
            let mut best_fi: Option<(f64, usize)> = None;
            for fi in 0..mesh.faces.len() {
                let n = mesh.face_normal(fi);
                if n.len_sq() < 0.5 || mesh.faces[fi].verts.len() < 3 {
                    continue;
                }
                let p0 = mesh.verts[mesh.faces[fi].verts[0]];
                let max_d = pts3
                    .iter()
                    .map(|&p| (p - p0).dot(n).abs())
                    .fold(0.0_f64, f64::max);
                if max_d <= plane_tol {
                    matched.push(fi);
                }
                if best_fi.is_none_or(|(bd, _)| max_d < bd) {
                    best_fi = Some((max_d, fi));
                }
            }
            if !matched.is_empty() {
                matched
            } else if let Some((_, fi)) = best_fi {
                vec![fi]
            } else {
                Vec::new()
            }
        } else {
            FaceSelector::Top.select(mesh)
        }
    };

    if target_faces.is_empty() {
        return Err("imprint: face selector matched 0 faces".into());
    }

    let target_set: HashSet<usize> = target_faces.iter().copied().collect();
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.surfaces = mesh.surfaces.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();
    out.placement_count = mesh.placement_count;

    // Track boundary edges `(u, v)` split on any target face so adjacent untouched faces receive
    // the exact same intermediate collinear vertices (preserving 0 boundary / 0 T-junctions).
    let mut edge_splits: HashMap<(usize, usize), Vec<(f64, usize)>> = HashMap::new();
    let mut any_imprinted = false;

    for (fi, f) in mesh.faces.iter().enumerate() {
        if !target_set.contains(&fi) {
            out.faces.push(f.clone());
            continue;
        }
        let Some(split_faces) = imprint_single_planar_face(
            mesh,
            fi,
            curves,
            imprint_tag,
            op_id,
            &mut out.verts,
            &mut out.surfaces,
            &mut edge_splits,
        )?
        else {
            out.faces.push(f.clone());
            continue;
        };
        any_imprinted = true;
        out.faces.extend(split_faces);
    }

    if !any_imprinted {
        return Err("imprint: curves did not intersect any selected planar face".into());
    }

    // Splice any boundary split vertices into adjacent faces sharing the reversed edge `(v, u)`.
    if !edge_splits.is_empty() {
        for f in &mut out.faces {
            if f.op_id == op_id {
                continue;
            }
            let k = f.verts.len();
            let mut changed = false;
            let mut new_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(k);
            let mut new_uvs: Vec<[f32; 2]> = Vec::new();
            let mut new_colors: Vec<[f32; 4]> = Vec::new();
            let has_uvs = f.uvs.len() == k;
            let has_colors = f.colors.len() == k;
            for i in 0..k {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % k];
                new_verts.push(u);
                if has_uvs {
                    new_uvs.push(f.uvs[i]);
                }
                if has_colors {
                    new_colors.push(f.colors[i]);
                }
                // Our edge is `(u, v)`; the split target face owned `(v, u)`, so `t` runs from `v` to `u`.
                if let Some(splits) = edge_splits.get(&(v, u)) {
                    changed = true;
                    let mut ordered = splits.clone();
                    ordered.sort_shared_by(|a, b| b.0.total_cmp(&a.0));
                    for (t_rev, w) in ordered {
                        new_verts.push(w);
                        let t = 1.0 - t_rev;
                        let tf = t as f32;
                        if has_uvs {
                            let j = (i + 1) % k;
                            new_uvs.push([
                                f.uvs[i][0] + (f.uvs[j][0] - f.uvs[i][0]) * tf,
                                f.uvs[i][1] + (f.uvs[j][1] - f.uvs[i][1]) * tf,
                            ]);
                        }
                        if has_colors {
                            let j = (i + 1) % k;
                            new_colors.push([
                                f.colors[i][0] + (f.colors[j][0] - f.colors[i][0]) * tf,
                                f.colors[i][1] + (f.colors[j][1] - f.colors[i][1]) * tf,
                                f.colors[i][2] + (f.colors[j][2] - f.colors[i][2]) * tf,
                                f.colors[i][3] + (f.colors[j][3] - f.colors[i][3]) * tf,
                            ]);
                        }
                    }
                }
            }
            if changed {
                f.verts = new_verts;
                if has_uvs {
                    f.uvs = new_uvs;
                }
                if has_colors {
                    f.colors = new_colors;
                }
            }
        }
    }

    Ok(out)
}

#[expect(
    clippy::too_many_arguments,
    reason = "planar face CDT imprint helper threading output vertex/surface tables and shared edge splits"
)]
fn imprint_single_planar_face(
    mesh: &PolyMesh,
    fi: usize,
    curves: &[ImprintCurve],
    imprint_tag: &str,
    op_id: u32,
    out_verts: &mut Vec<Vec3>,
    out_surfaces: &mut Vec<AnalyticSurface>,
    edge_splits: &mut HashMap<(usize, usize), Vec<(f64, usize)>>,
) -> Result<Option<Vec<Face>>, String> {
    let f = &mesh.faces[fi];
    let k = f.verts.len();
    if k < 3 {
        return Ok(None);
    }
    let normal = mesh.face_normal(fi);
    if normal.len_sq() < 0.5 {
        return Ok(None);
    }
    let p0 = mesh.verts[f.verts[0]];
    // Verify face is planar.
    let face_bb_diag = {
        let mut mn = p0;
        let mut mx = p0;
        for &vi in &f.verts[1..] {
            let p = mesh.verts[vi];
            mn = mn.min(p);
            mx = mx.max(p);
        }
        (mx - mn).len().max(1e-6)
    };
    let planar_tol = 1e-4 * face_bb_diag;
    if f.verts.iter().any(|&vi| (mesh.verts[vi] - p0).dot(normal).abs() > planar_tol) {
        return Ok(None);
    }

    // Build an orthonormal 2D frame on the face plane.
    // For horizontal faces (`|n.z| > 0.99`), align with world +X/+Y (or +X/-Y on bottom) around
    // world XY origin so 2D coordinates and `text(...)` align directly with world XY.
    let (origin, u_axis, v_axis) = if normal.z > 0.99 {
        (Vec3::new(0.0, 0.0, p0.z), Vec3::X, Vec3::Y)
    } else if normal.z < -0.99 {
        (Vec3::new(0.0, 0.0, p0.z), Vec3::X, -Vec3::Y)
    } else {
        let centroid = mesh.face_centroid(fi);
        let u = if normal.z.abs() < 0.9 {
            Vec3::Z.cross(normal).normalized()
        } else {
            Vec3::X.cross(normal).normalized()
        };
        let v = normal.cross(u).normalized();
        (centroid, u, v)
    };

    let to_2d = |p: Vec3| -> (f64, f64) {
        let d = p - origin;
        (d.dot(u_axis), d.dot(v_axis))
    };
    let to_3d = |u: f64, v: f64| -> Vec3 { origin + u_axis * u + v_axis * v };

    let mut poly_2d: Vec<(f64, f64)> = f.verts.iter().map(|&vi| to_2d(mesh.verts[vi])).collect();
    let poly_area = poly_area_2d(&poly_2d);
    if poly_area.abs() <= 1e-12 {
        return Ok(None);
    }
    let mut bnd_vert_ids: Vec<usize> = f.verts.iter().copied().collect();
    if poly_area < 0.0 {
        poly_2d.reverse();
        bnd_vert_ids.reverse();
    }

    // Collect 2D imprint segments & closed-region parity segments in this face's 2D frame.
    let mut raw_segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut closed_segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    for curve in curves {
        match curve {
            ImprintCurve::Poly2D { pts, closed } => {
                if pts.len() < 2 {
                    continue;
                }
                let n = pts.len();
                let count = if *closed && n >= 3 { n } else { n - 1 };
                for i in 0..count {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    if (b.0 - a.0).hypot(b.1 - a.1) > 1e-9 {
                        raw_segs.push((a, b));
                        if *closed && n >= 3 {
                            closed_segs.push((a, b));
                        }
                    }
                }
            }
            ImprintCurve::Poly3D { pts, closed } => {
                if pts.len() < 2 {
                    continue;
                }
                let proj: Vec<(f64, f64)> = pts.iter().map(|&p| to_2d(p)).collect();
                let n = proj.len();
                let count = if *closed && n >= 3 { n } else { n - 1 };
                for i in 0..count {
                    let a = proj[i];
                    let b = proj[(i + 1) % n];
                    if (b.0 - a.0).hypot(b.1 - a.1) > 1e-9 {
                        raw_segs.push((a, b));
                        if *closed && n >= 3 {
                            closed_segs.push((a, b));
                        }
                    }
                }
            }
            ImprintCurve::Segments2D(segs) => {
                for &(a, b) in segs {
                    if (b.0 - a.0).hypot(b.1 - a.1) > 1e-9 {
                        raw_segs.push((a, b));
                        closed_segs.push((a, b));
                    }
                }
            }
        }
    }

    // Clip every raw segment against the 2D face polygon boundary so nothing extends outside.
    let clipped = clip_segments_to_polygon_2d(&raw_segs, &poly_2d, 1e-8 * face_bb_diag);
    if clipped.is_empty() {
        return Ok(None);
    }

    // Split any mutually crossing clipped segments so every constraint is non-crossing for CDT.
    let clean_segs = split_crossing_segments_2d(&clipped, 1e-8 * face_bb_diag);
    if clean_segs.is_empty() {
        return Ok(None);
    }

    // Build a super-triangle enclosing the face polygon and run constrained Delaunay triangulation.
    let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(u, v) in &poly_2d {
        min_u = min_u.min(u);
        max_u = max_u.max(u);
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = (max_u - min_u).max(max_v - min_v).max(1e-3);
    let cu = 0.5 * (min_u + max_u);
    let cv = 0.5 * (min_v + max_v);
    let pad = span * 4.0;
    let super_tri = [
        [cu - 2.0 * pad, cv - pad],
        [cu + 2.0 * pad, cv - pad],
        [cu, cv + 2.5 * pad],
    ];
    let tol = (1e-8 * span).max(1e-11);
    let merge_tol = (1e-6 * span).max(1e-9);
    let mut scratch = crate::cdt::CdtScratch::with_capacity(
        poly_2d.len() + clean_segs.len() * 2 + 8,
        (poly_2d.len() + clean_segs.len()) * 3 + 16,
    );
    if !scratch.cdt.reset(super_tri, tol) {
        return Err("imprint: failed to initialize planar CDT".into());
    }

    // Map CDT vertex index -> mesh vertex index (`None` for the 3 super-triangle corners).
    let mut cdt_to_mesh: Vec<Option<usize>> = vec![None, None, None];
    let mut inserted_pts: Vec<([f64; 2], u32)> = Vec::new();
    let merge_sq = merge_tol * merge_tol;

    #[expect(
        clippy::too_many_arguments,
        reason = "local planar CDT vertex insertion helper avoiding split closure borrows"
    )]
    fn insert_cdt_pt(
        p: (f64, f64),
        existing_mesh_vi: Option<usize>,
        merge_sq: f64,
        to_3d: &dyn Fn(f64, f64) -> Vec3,
        scratch: &mut crate::cdt::CdtScratch,
        cdt_to_mesh: &mut Vec<Option<usize>>,
        inserted_pts: &mut Vec<([f64; 2], u32)>,
        out_verts: &mut Vec<Vec3>,
    ) -> Result<u32, String> {
        let q = [p.0, p.1];
        if let Some(&(_, vi)) = inserted_pts
            .iter()
            .find(|&&(e, _)| (e[0] - q[0]).powi(2) + (e[1] - q[1]).powi(2) <= merge_sq)
        {
            return Ok(vi);
        }
        let vi = scratch
            .cdt
            .insert(q)
            .ok_or_else(|| "imprint: failed to insert planar vertex into CDT".to_string())?;
        if vi as usize >= cdt_to_mesh.len() {
            cdt_to_mesh.resize(vi as usize + 1, None);
        }
        if cdt_to_mesh[vi as usize].is_none() {
            let mvi = match existing_mesh_vi {
                Some(m) => m,
                None => {
                    let idx = out_verts.len();
                    out_verts.push(to_3d(p.0, p.1));
                    idx
                }
            };
            cdt_to_mesh[vi as usize] = Some(mvi);
        }
        inserted_pts.push((q, vi));
        Ok(vi)
    }

    // 1. Insert original face boundary vertices and constrain boundary edges.
    let mut bnd_cdt: Vec<u32> = Vec::with_capacity(poly_2d.len());
    for (&p, &mvi) in poly_2d.iter().zip(&bnd_vert_ids) {
        bnd_cdt.push(insert_cdt_pt(
            p,
            Some(mvi),
            merge_sq,
            &to_3d,
            &mut scratch,
            &mut cdt_to_mesh,
            &mut inserted_pts,
            out_verts,
        )?);
    }
    let bn = bnd_cdt.len();
    for i in 0..bn {
        let a = bnd_cdt[i];
        let b = bnd_cdt[(i + 1) % bn];
        if a != b {
            scratch
                .constrain(a, b)
                .ok_or_else(|| "imprint: failed to constrain face boundary edge".to_string())?;
        }
    }

    // 2. Insert imprint segment endpoints (snapping points within `merge_tol` of a face boundary
    //    edge onto that exact boundary edge and recording any boundary split for adjacent faces).
    struct EdgeSplit {
        u: usize,
        v: usize,
        t: f64,
    }
    let mut imprint_edges: Vec<(u32, u32)> = Vec::with_capacity(clean_segs.len());
    for &(pa, pb) in &clean_segs {
        let snap_bnd = |p: (f64, f64)| -> ((f64, f64), Option<EdgeSplit>) {
            let mut best_d2 = f64::INFINITY;
            let mut best_proj = p;
            let mut best_split: Option<EdgeSplit> = None;
            for i in 0..bn {
                let a = poly_2d[i];
                let b = poly_2d[(i + 1) % bn];
                let ab = (b.0 - a.0, b.1 - a.1);
                let l2 = ab.0 * ab.0 + ab.1 * ab.1;
                if l2 <= 1e-24 {
                    continue;
                }
                let t = ((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / l2;
                if t > 1e-6 && t < 1.0 - 1e-6 {
                    let proj = (a.0 + ab.0 * t, a.1 + ab.1 * t);
                    let d2 = (p.0 - proj.0).powi(2) + (p.1 - proj.1).powi(2);
                    if d2 <= merge_sq && d2 < best_d2 {
                        best_d2 = d2;
                        best_proj = proj;
                        best_split = Some(EdgeSplit {
                            u: bnd_vert_ids[i],
                            v: bnd_vert_ids[(i + 1) % bn],
                            t,
                        });
                    }
                }
            }
            (best_proj, best_split)
        };

        let (pa_s, split_a) = snap_bnd(pa);
        let (pb_s, split_b) = snap_bnd(pb);
        let va = insert_cdt_pt(
            pa_s,
            None,
            merge_sq,
            &to_3d,
            &mut scratch,
            &mut cdt_to_mesh,
            &mut inserted_pts,
            out_verts,
        )?;
        let vb = insert_cdt_pt(
            pb_s,
            None,
            merge_sq,
            &to_3d,
            &mut scratch,
            &mut cdt_to_mesh,
            &mut inserted_pts,
            out_verts,
        )?;
        if let (Some(EdgeSplit { u, v, t }), Some(mvi)) = (split_a, cdt_to_mesh[va as usize]) {
            if mvi != u && mvi != v {
                let entry = edge_splits.entry((u, v)).or_default();
                if !entry.iter().any(|&(_, w)| w == mvi) {
                    entry.push((t, mvi));
                }
            }
        }
        if let (Some(EdgeSplit { u, v, t }), Some(mvi)) = (split_b, cdt_to_mesh[vb as usize]) {
            if mvi != u && mvi != v {
                let entry = edge_splits.entry((u, v)).or_default();
                if !entry.iter().any(|&(_, w)| w == mvi) {
                    entry.push((t, mvi));
                }
            }
        }
        if va != vb {
            scratch
                .constrain(va, vb)
                .ok_or_else(|| "imprint: failed to recover imprint curve constraint".to_string())?;
            imprint_edges.push((va, vb));
        }
    }

    // 3. Classify CDT regions bounded by constrained edges and keep only triangles inside `poly_2d`.
    let n_regions = scratch.compute_regions();
    let nt = scratch.cdt.t.len();
    let mut region_inside_face = vec![false; n_regions];
    let mut region_is_imprint = vec![false; n_regions];
    let mut region_best_tri: Vec<(f64, usize)> = vec![(-1.0, usize::MAX); n_regions];

    for ti in 0..nt {
        let tri = scratch.cdt.t[ti];
        if tri[0] < 3 || tri[1] < 3 || tri[2] < 3 {
            continue;
        }
        let a2 = scratch.cdt.area2(ti);
        if a2 <= 1e-18 {
            continue;
        }
        let reg = scratch.label[ti] as usize;
        if a2 > region_best_tri[reg].0 {
            region_best_tri[reg] = (a2, ti);
        }
    }

    for (reg, &(_, ti)) in region_best_tri.iter().enumerate() {
        if ti == usize::MAX {
            continue;
        }
        let tri = scratch.cdt.t[ti];
        let p0 = scratch.cdt.p[tri[0] as usize];
        let p1 = scratch.cdt.p[tri[1] as usize];
        let p2 = scratch.cdt.p[tri[2] as usize];
        let c = ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0);
        if point_in_poly_2d(c, &poly_2d) {
            region_inside_face[reg] = true;
            if !closed_segs.is_empty() && point_in_segments_even_odd(c, &closed_segs) {
                region_is_imprint[reg] = true;
            }
        }
    }

    // Assign a distinct coplanar `AnalyticSurface::Plane` ID per distinct region inside the face
    // so STEP export emits each imprinted/split sub-face as its own `ADVANCED_FACE` bounded by
    // the exact imprinted curves!
    let mut region_surface: Vec<Option<SurfaceRef>> = vec![None; n_regions];
    let mut first_outer_used = false;
    for reg in 0..n_regions {
        if !region_inside_face[reg] {
            continue;
        }
        if !region_is_imprint[reg] && !first_outer_used {
            first_outer_used = true;
            if let Some(orig_sr) = f.surface {
                region_surface[reg] = Some(orig_sr);
                continue;
            }
        }
        let sid = out_surfaces.len() as u32;
        out_surfaces.push(AnalyticSurface::plane(p0, normal));
        region_surface[reg] = Some(SurfaceRef::new(sid, true));
    }

    // For open polylines that did not split the face into multiple regions (a dangling interior
    // curve), mark triangles touching an imprint edge with the imprint tag so callers can still
    // address them. When an open polyline cleanly partitions the face into 2+ regions, keep each
    // region's tagging uniform so STEP emits one clean `ADVANCED_FACE` per split half.
    let inside_region_count = region_inside_face.iter().filter(|&&b| b).count();
    let open_imprint_edge_set: HashSet<(u32, u32)> =
        if closed_segs.is_empty() && inside_region_count <= 1 {
            imprint_edges
                .iter()
                .map(|&(a, b)| if a < b { (a, b) } else { (b, a) })
                .collect()
        } else {
            HashSet::new()
        };

    let mut out_faces: Vec<Face> = Vec::new();
    for ti in 0..nt {
        let tri = scratch.cdt.t[ti];
        if tri[0] < 3 || tri[1] < 3 || tri[2] < 3 {
            continue;
        }
        let reg = scratch.label[ti] as usize;
        if !region_inside_face[reg] {
            continue;
        }
        let Some(m0) = cdt_to_mesh[tri[0] as usize] else { continue };
        let Some(m1) = cdt_to_mesh[tri[1] as usize] else { continue };
        let Some(m2) = cdt_to_mesh[tri[2] as usize] else { continue };
        if m0 == m1 || m1 == m2 || m2 == m0 {
            continue;
        }
        // Orient triangle to match the original face normal.
        let v0 = out_verts[m0];
        let v1 = out_verts[m1];
        let v2 = out_verts[m2];
        let tri_n = (v1 - v0).cross(v2 - v0);
        if tri_n.len_sq() <= 1e-24 {
            continue;
        }
        let verts = if tri_n.dot(normal) >= 0.0 {
            smallvec![m0, m1, m2]
        } else {
            smallvec![m0, m2, m1]
        };
        let mut nf = Face::new(verts, f.lineage, op_id);
        nf.tags = f.tags.clone();
        nf.mat_id = f.mat_id;
        nf.surface = region_surface[reg];
        let touches_open_edge = !open_imprint_edge_set.is_empty()
            && [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])]
                .into_iter()
                .any(|(a, b)| {
                    let k = if a < b { (a, b) } else { (b, a) };
                    open_imprint_edge_set.contains(&k)
                });
        if region_is_imprint[reg] || touches_open_edge {
            nf.add_tag("imprint");
            if !imprint_tag.is_empty() && imprint_tag != "imprint" {
                nf.add_tag(imprint_tag);
            }
        } else if region_surface[reg] != f.surface {
            // Distinct coplanar split region (e.g. second half of a bisected face): preserve
            // split-face boundary in analytic STEP export without claiming the "imprint" material tag.
            nf.add_tag("imprint_split");
        }
        out_faces.push(nf);
    }

    if out_faces.is_empty() {
        return Ok(None);
    }
    Ok(Some(out_faces))
}

/// Even-odd horizontal ray parity test against a set of 2D boundary segments.
fn point_in_segments_even_odd(p: (f64, f64), segs: &[Seg2D]) -> bool {
    let mut inside = false;
    for &(a, b) in segs {
        if (a.1 > p.1) != (b.1 > p.1) {
            let x_cross = a.0 + (p.1 - a.1) * (b.0 - a.0) / (b.1 - a.1);
            if p.0 < x_cross {
                inside = !inside;
            }
        }
    }
    inside
}

/// Clip 2D segments to the closed interior of a simple 2D polygon `poly` by splitting each segment
/// at all crossings with `poly`'s edges and keeping sub-segments whose midpoint is inside or on `poly`.
fn clip_segments_to_polygon_2d(segs: &[Seg2D], poly: &[(f64, f64)], tol: f64) -> Vec<Seg2D> {
    let pn = poly.len();
    let mut out = Vec::with_capacity(segs.len());
    let mut ts = Vec::with_capacity(16);
    for &(a, b) in segs {
        let ab = (b.0 - a.0, b.1 - a.1);
        let len = ab.0.hypot(ab.1);
        if len <= tol {
            continue;
        }
        ts.clear();
        ts.push(0.0);
        ts.push(1.0);
        for i in 0..pn {
            let c = poly[i];
            let d = poly[(i + 1) % pn];
            let cd = (d.0 - c.0, d.1 - c.1);
            let den = ab.0 * cd.1 - ab.1 * cd.0;
            if den.abs() > 1e-18 {
                let t = ((c.0 - a.0) * cd.1 - (c.1 - a.1) * cd.0) / den;
                let u = ((c.0 - a.0) * ab.1 - (c.1 - a.1) * ab.0) / den;
                if t > 1e-9 && t < 1.0 - 1e-9 && (-1e-9..=1.0 + 1e-9).contains(&u) {
                    ts.push(t);
                }
            }
        }
        ts.sort_shared_by(f64::total_cmp);
        for w in ts.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            if (t1 - t0) * len <= tol {
                continue;
            }
            let tm = 0.5 * (t0 + t1);
            let mid = (a.0 + ab.0 * tm, a.1 + ab.1 * tm);
            if point_in_poly_2d(mid, poly) || point_near_poly_boundary_2d(mid, poly, tol) {
                let p0 = (a.0 + ab.0 * t0, a.1 + ab.1 * t0);
                let p1 = (a.0 + ab.0 * t1, a.1 + ab.1 * t1);
                out.push((p0, p1));
            }
        }
    }
    out
}

fn point_near_poly_boundary_2d(p: (f64, f64), poly: &[(f64, f64)], tol: f64) -> bool {
    let n = poly.len();
    let tol_sq = tol * tol;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = (b.0 - a.0, b.1 - a.1);
        let l2 = ab.0 * ab.0 + ab.1 * ab.1;
        let t = if l2 <= 1e-24 {
            0.0
        } else {
            (((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / l2).clamp(0.0, 1.0)
        };
        let q = (a.0 + ab.0 * t, a.1 + ab.1 * t);
        if (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2) <= tol_sq {
            return true;
        }
    }
    false
}

/// Split pairwise crossing 2D segments at their intersection points so constrained Delaunay
/// triangulation never receives crossing constraints.
fn split_crossing_segments_2d(segs: &[Seg2D], tol: f64) -> Vec<Seg2D> {
    let n = segs.len();
    let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; n];
    for i in 0..n {
        let (a, b) = segs[i];
        let ab = (b.0 - a.0, b.1 - a.1);
        for j in (i + 1)..n {
            let (c, d) = segs[j];
            let cd = (d.0 - c.0, d.1 - c.1);
            let den = ab.0 * cd.1 - ab.1 * cd.0;
            if den.abs() <= 1e-18 {
                continue;
            }
            let t = ((c.0 - a.0) * cd.1 - (c.1 - a.1) * cd.0) / den;
            let u = ((c.0 - a.0) * ab.1 - (c.1 - a.1) * ab.0) / den;
            if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                if t > 1e-7 && t < 1.0 - 1e-7 {
                    splits[i].push(t);
                }
                if u > 1e-7 && u < 1.0 - 1e-7 {
                    splits[j].push(u);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    for (i, ts) in splits.iter_mut().enumerate() {
        ts.sort_shared_by(f64::total_cmp);
        let (a, b) = segs[i];
        let ab = (b.0 - a.0, b.1 - a.1);
        let len = ab.0.hypot(ab.1);
        for w in ts.windows(2) {
            if (w[1] - w[0]) * len > tol {
                out.push((
                    (a.0 + ab.0 * w[0], a.1 + ab.1 * w[0]),
                    (a.0 + ab.0 * w[1], a.1 + ab.1 * w[1]),
                ));
            }
        }
    }
    out
}

/// Options for [`grid_on_faces`].
#[derive(Debug, Clone, Copy)]
pub struct FaceGridOptions {
    /// Spacing along the face's horizontal/U axis (`None` omits U-bars).
    pub du: Option<f64>,
    /// Spacing along the face's up-slope/V axis (`None` omits V-bars).
    pub dv: Option<f64>,
    /// In-plane width of each grid bar.
    pub width: f64,
    /// Extrusion depth of the grid bars along the face normal.
    pub depth: f64,
    /// World-space reference origin projected onto each face plane so neighboring faces align.
    pub origin: Vec3,
    /// Placement along the face normal in `[-1.0, 1.0]`: `+1.0` protrudes outward `[0, depth]`
    /// (zero overlap with the host solid), `0.0` centers `[-depth/2, +depth/2]`, `-1.0` recesses
    /// inward `[-depth, 0]`.
    pub offset: f64,
}

impl Default for FaceGridOptions {
    fn default() -> Self {
        Self {
            du: Some(1.0),
            dv: Some(1.0),
            width: 0.05,
            depth: 0.1,
            origin: Vec3::ZERO,
            offset: 1.0,
        }
    }
}

/// Build a watertight grid of bars (mullions, louvres, or panel-joint cutters) in the plane of
/// each selected planar face region, clipped to its exact outline (including holes) and aligned
/// to `opts.origin`.
///
/// Adjacent coplanar selected faces are merged into planar regions before clipping so triangulated
/// or holed facades produce continuous bars without interior seams.
pub fn grid_on_faces(
    mesh: &PolyMesh,
    selector: &FaceSelector,
    opts: FaceGridOptions,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("grid_on: target mesh is empty".into());
    }
    if !opts.depth.is_finite() || opts.depth <= 1e-6 {
        return Err(format!(
            "grid_on: bar depth 'd' must be finite and > 0 (got {})",
            opts.depth
        ));
    }
    if !opts.width.is_finite() || opts.width <= 1e-6 {
        return Err(format!(
            "grid_on: bar width 'w' must be finite and > 0 (got {})",
            opts.width
        ));
    }
    if !opts.origin.is_finite() {
        return Err("grid_on: origin must have finite coordinates".into());
    }
    if !opts.offset.is_finite() {
        return Err(format!(
            "grid_on: offset must be finite (got {})",
            opts.offset
        ));
    }
    if opts.du.is_none() && opts.dv.is_none() {
        return Err("grid_on: specify at least one spacing ('du' and/or 'dv')".into());
    }

    let selected = selector.select(mesh);
    if selected.is_empty() {
        return Err("grid_on: face selector matched 0 faces".into());
    }

    let bb = mesh.aabb();
    let diag = bb.size().len().max(1.0);
    let plane_tol = (1e-4 * diag).max(1e-7);

    // Group selected faces into coplanar edge-connected clusters.
    let mut sel_flag = vec![false; mesh.faces.len()];
    for &fi in &selected {
        sel_flag[fi] = true;
    }
    let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for &fi in &selected {
        let fv = &mesh.faces[fi].verts;
        let k = fv.len();
        for i in 0..k {
            let ek = edge_key(fv[i], fv[(i + 1) % k]);
            edge_to_faces.entry(ek).or_default().push(fi);
        }
    }

    let mut visited = vec![false; mesh.faces.len()];
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for &seed in &selected {
        if visited[seed] {
            continue;
        }
        let n_seed = mesh.face_normal(seed);
        if n_seed.len_sq() < 0.5 || mesh.faces[seed].verts.len() < 3 {
            visited[seed] = true;
            continue;
        }
        let p_seed = mesh.verts[mesh.faces[seed].verts[0]];
        visited[seed] = true;
        let mut queue = vec![seed];
        let mut head = 0;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            let fv = &mesh.faces[cur].verts;
            let k = fv.len();
            for i in 0..k {
                let ek = edge_key(fv[i], fv[(i + 1) % k]);
                if let Some(inc) = edge_to_faces.get(&ek) {
                    for &nb in inc {
                        if visited[nb] || !sel_flag[nb] {
                            continue;
                        }
                        let n_nb = mesh.face_normal(nb);
                        if n_nb.len_sq() < 0.5 || n_nb.dot(n_seed) < 1.0 - 1e-4 {
                            continue;
                        }
                        let coplanar = mesh.faces[nb]
                            .verts
                            .iter()
                            .all(|&vi| (mesh.verts[vi] - p_seed).dot(n_seed).abs() <= plane_tol);
                        if coplanar {
                            visited[nb] = true;
                            queue.push(nb);
                        }
                    }
                }
            }
        }
        clusters.push(queue);
    }

    if clusters.is_empty() {
        return Err("grid_on: selected faces have no valid planar geometry".into());
    }

    let off = opts.offset.clamp(-1.0, 1.0);
    let z0 = ((off - 1.0) * 0.5) * opts.depth;
    let z1 = ((off + 1.0) * 0.5) * opts.depth;

    let mut combined: Option<PolyMesh> = None;
    for (ci, cluster) in clusters.iter().enumerate() {
        let mut n_sum = Vec3::ZERO;
        let mut p_ref = Vec3::ZERO;
        let mut p_cnt = 0usize;
        for &fi in cluster {
            let area = mesh.face_area(fi);
            let fnrm = mesh.face_normal(fi);
            if fnrm.len_sq() > 0.5 && area > 0.0 {
                n_sum += fnrm * area;
            }
            for &vi in &mesh.faces[fi].verts {
                p_ref += mesh.verts[vi];
                p_cnt += 1;
            }
        }
        let n = n_sum.normalized();
        if n.len_sq() < 0.5 || p_cnt == 0 {
            continue;
        }
        let p0 = p_ref / (p_cnt as f64);

        let (u_axis, v_axis) = if n.z.abs() < 0.99 {
            let v = (Vec3::Z - n * n.dot(Vec3::Z)).normalized();
            let u = v.cross(n).normalized();
            (u, v)
        } else {
            let u = (Vec3::X - n * n.dot(Vec3::X)).normalized();
            let v = n.cross(u).normalized();
            (u, v)
        };
        let origin_plane = opts.origin - n * (opts.origin - p0).dot(n);
        let project = |p: Vec3| -> (f64, f64) {
            let rel = p - origin_plane;
            (rel.dot(u_axis), rel.dot(v_axis))
        };

        let mut dir_counts: HashMap<(usize, usize), usize> = HashMap::new();
        for &fi in cluster {
            let fv = &mesh.faces[fi].verts;
            let k = fv.len();
            for i in 0..k {
                let u = fv[i];
                let v = fv[(i + 1) % k];
                if let Some(rev) = dir_counts.get_mut(&(v, u)) {
                    if *rev > 1 {
                        *rev -= 1;
                    } else {
                        dir_counts.remove(&(v, u));
                    }
                } else {
                    *dir_counts.entry((u, v)).or_insert(0) += 1;
                }
            }
        }
        let mut boundary_edges: Vec<(usize, usize)> = Vec::new();
        for ((u, v), count) in dir_counts {
            for _ in 0..count {
                boundary_edges.push((u, v));
            }
        }
        boundary_edges.sort_unstable();
        if boundary_edges.is_empty() {
            continue;
        }

        let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
        for (ei, &(u, _)) in boundary_edges.iter().enumerate() {
            outgoing.entry(u).or_default().push(ei);
        }
        let mut used_e = vec![false; boundary_edges.len()];
        let mut face_loops_2d: Vec<Vec<(f64, f64)>> = Vec::new();
        for start_e in 0..boundary_edges.len() {
            if used_e[start_e] {
                continue;
            }
            let start_v = boundary_edges[start_e].0;
            let mut cur_e = start_e;
            let mut loop_pts: Vec<(f64, f64)> = Vec::new();
            let mut closed = false;
            for _ in 0..=boundary_edges.len() {
                if used_e[cur_e] {
                    break;
                }
                used_e[cur_e] = true;
                let (u, v) = boundary_edges[cur_e];
                let pu = project(mesh.verts[u]);
                let pv = project(mesh.verts[v]);
                loop_pts.push(pu);
                if v == start_v {
                    closed = true;
                    break;
                }
                let Some(cands) = outgoing.get(&v) else {
                    break;
                };
                let in_ang = (pu.1 - pv.1).atan2(pu.0 - pv.0);
                let mut best_e = None;
                let mut best_turn = f64::INFINITY;
                for &ce in cands {
                    if used_e[ce] {
                        continue;
                    }
                    let pw = project(mesh.verts[boundary_edges[ce].1]);
                    let out_ang = (pw.1 - pv.1).atan2(pw.0 - pv.0);
                    let mut turn = out_ang - in_ang;
                    while turn <= 0.0 {
                        turn += std::f64::consts::TAU;
                    }
                    if turn < best_turn {
                        best_turn = turn;
                        best_e = Some(ce);
                    }
                }
                let Some(next_e) = best_e else {
                    break;
                };
                cur_e = next_e;
            }
            if closed && loop_pts.len() >= 3 {
                face_loops_2d.push(loop_pts);
            }
        }
        if face_loops_2d.is_empty() {
            continue;
        }

        let clipped =
            crate::sketch2d::clip_grid_on_region_2d(&face_loops_2d, opts.du, opts.dv, opts.width)?;
        if clipped.is_empty() {
            continue;
        }

        let mut bars =
            crate::sketch2d::extrude_region_2d(&clipped, z0, z1, op_id.wrapping_add(ci as u32))?;
        for v in &mut bars.verts {
            *v = origin_plane + u_axis * v.x + v_axis * v.y + n * v.z;
        }
        for f in &mut bars.faces {
            f.add_tag("grid");
        }
        match &mut combined {
            None => combined = Some(bars),
            Some(acc) => acc.append_mesh(&bars),
        }
    }

    combined.ok_or_else(|| {
        "grid_on: no grid bars intersected the selected face(s) (adjust 'du'/'dv' or 'origin')"
            .into()
    })
}
