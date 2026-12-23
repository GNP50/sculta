//! Axis-aligned box recognition and Booleans. The six face planes of each
//! operand partition space into at most 27 bounded cells. Classify their shared
//! faces directly so welding triangle fragments cannot erase a thin overlap.

use super::{split_touching_solids, Aabb, BoolOp, ColorSrc, Face, NormFrame, PolyMesh, SurfaceRef, Vec3};
use crate::sorting::SharedSort;

/// Both diagonals of a rectangular face have equal length. Starting each
/// quad one corner later flips the triangulator's tie break without moving
/// any plane or changing the winding or corner attributes.
pub(super) fn alternate_diagonals(mesh: &PolyMesh) -> Option<PolyMesh> {
    sides(mesh, mesh.aabb())?;
    let mut alt = mesh.clone();
    for face in &mut alt.faces {
        face.verts.rotate_left(1);
        if !face.uvs.is_empty() {
            face.uvs.rotate_left(1);
        }
        if !face.colors.is_empty() {
            face.colors.rotate_left(1);
        }
    }
    Some(alt)
}

fn vertex(mesh: &mut PolyMesh, p: Vec3) -> usize {
    mesh.verts
        .iter()
        .position(|&q| q == p)
        .unwrap_or_else(|| mesh.add_vert(p))
}

fn recolor(face: &mut Face, verts: &[Vec3], src: Option<&ColorSrc>) {
    face.colors.clear();
    if let Some(src) = src {
        face.colors.extend(face.verts.iter().map(|&vi| src.color_at(verts[vi])));
    }
}

// A plane outside the other operand is never cut. Retain its original face
// and insert only the edge points needed to match adjoining split faces.
fn keep_face(out: &mut PolyMesh, source: &Face, verts: &[Vec3], colors: Option<&ColorSrc>) {
    let mut face = source.clone();
    face.verts.clear();
    for i in 0..4 {
        let p = verts[source.verts[i]];
        let q = verts[source.verts[(i + 1) % 4]];
        face.verts.push(vertex(out, p));
        let (lo, hi) = (p.min(q), p.max(q));
        let mut cuts = Vec::new();
        for (id, &r) in out.verts.iter().enumerate() {
            if r != p && r != q && r.min(lo) == lo && r.max(hi) == hi {
                cuts.push(id);
            }
        }
        cuts.sort_shared_by(|&a, &b| {
            (out.verts[a] - p)
                .len_sq()
                .total_cmp(&(out.verts[b] - p).len_sq())
        });
        face.verts.extend(cuts);
    }
    if face.verts.len() != 4 {
        face.uvs.clear();
        recolor(&mut face, &out.verts, colors);
    }
    out.faces.push(face);
}

/// Map each (axis, min/max) side to its source face. Require eight distinct
/// corners and six outward rectangular quads, not just matching bounds.
fn sides(mesh: &PolyMesh, bounds: Aabb) -> Option<[[usize; 2]; 3]> {
    if mesh.verts.len() != 8 || mesh.faces.len() != 6 {
        return None;
    }
    let lo = bounds.min.to_array();
    let hi = bounds.max.to_array();
    // The three bits of a corner say which coordinates lie on the high
    // planes. A box edge changes one bit, a face diagonal changes two.
    let mut corners = [0usize; 8];
    let mut seen = 0u8;
    for (i, p) in mesh.verts.iter().enumerate() {
        for (axis, x) in p.to_array().into_iter().enumerate() {
            if x == hi[axis] {
                corners[i] |= 1 << axis;
            } else if x != lo[axis] {
                return None;
            }
        }
        seen |= 1 << corners[i];
    }
    if seen != u8::MAX {
        return None;
    }

    let mut faces = [[usize::MAX; 2]; 3];
    for (fi, face) in mesh.faces.iter().enumerate() {
        let &[a, b, c, d] = face.verts.as_slice() else {
            return None;
        };
        let (a, b, c, d) = (
            *corners.get(a)?,
            *corners.get(b)?,
            *corners.get(c)?,
            *corners.get(d)?,
        );
        let (u, v) = (a ^ b, a ^ d);
        if !u.is_power_of_two() || !v.is_power_of_two() || u == v || c != (a ^ u ^ v) {
            return None;
        }
        // The unused bit is the face normal axis. Swapping the two axes
        // or reversing either edge reverses the winding.
        let axis = (7 ^ u ^ v).trailing_zeros() as usize;
        let side = (a >> axis) & 1;
        let positive = (u == 1 << ((axis + 1) % 3)) ^ (a & u != 0) ^ (a & v != 0);
        if positive != (side == 1) || faces[axis][side] != usize::MAX {
            return None;
        }
        faces[axis][side] = fi;
    }
    Some(faces)
}

pub(super) fn combine(
    a: &PolyMesh,
    b: &PolyMesh,
    bounds: [Aabb; 2],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Option<PolyMesh> {
    let faces = [sides(a, bounds[0])?, sides(b, bounds[1])?];
    let [al, bl] = bounds.map(|bb| bb.min.to_array());
    let [ah, bh] = bounds.map(|bb| bb.max.to_array());
    let mut planes = [[0.0; 4]; 3];
    for k in 0..3 {
        planes[k] = [al[k], ah[k], bl[k], bh[k]];
        planes[k].sort_unstable_by(f64::total_cmp);
        // Leave round-off ambiguities to the general kernel. Two mathematically
        // coincident planes can be a few ulps apart after a translation.
        let eps = 16.0 * f64::EPSILON * (planes[k][3] - planes[k][0]);
        if planes[k]
            .windows(2)
            .any(|w| w[0] != w[1] && w[1] - w[0] <= eps)
        {
            return None;
        }
    }

    // Reuse the normal palette, surface and render metadata remapping.
    let mut out = a.clone();
    out.append_mesh(b);
    let tag = b_name.map(|name| format!("bool:{name}"));
    for (face, original) in out.faces[a.faces.len()..].iter_mut().zip(&b.faces) {
        face.op_id = op_id;
        face.lineage = original.lineage;
        if let Some(t) = &tag {
            face.add_tag(t.as_str());
        }
        if op == BoolOp::Difference {
            face.surface = face.surface.map(SurfaceRef::flipped);
        }
    }
    if op == BoolOp::Union && !bounds[0].overlaps(&bounds[1], 0.0) {
        return Some(out);
    }
    // Cache the original triangles before splitting faces. A corner shared
    // by two faces can have a different color on each side of the seam.
    let colors: Vec<_> = (0..out.faces.len())
        .filter_map(|fi| ColorSrc::from_face(&out, fi, &NormFrame::IDENTITY, fi as u32))
        .collect();
    let colors_for = |fi: usize| colors.iter().find(|src| src.tag_idx as usize == fi);
    let source = std::mem::take(&mut out.faces);
    let verts = std::mem::take(&mut out.verts);
    let mut uncut = Vec::new();
    let filled = |in_a, in_b| match op {
        BoolOp::Union => in_a || in_b,
        BoolOp::Difference => in_a && !in_b,
        BoolOp::Intersect => in_a && in_b,
    };

    for axis in 0..3 {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        for (i, &p) in planes[axis].iter().enumerate() {
            if i > 0 && p == planes[axis][i - 1] {
                continue;
            }
            if p < bl[axis] || p > bh[axis] {
                if op != BoolOp::Intersect {
                    uncut.push(faces[0][axis][(p == ah[axis]) as usize]);
                }
                continue;
            }
            if p < al[axis] || p > ah[axis] {
                if op == BoolOp::Union {
                    uncut.push(a.faces.len() + faces[1][axis][(p == bh[axis]) as usize]);
                }
                continue;
            }
            for x in planes[u].windows(2).filter(|x| x[0] < x[1]) {
                for y in planes[v].windows(2).filter(|y| y[0] < y[1]) {
                    // Compare endpoints instead of sampling a midpoint, which
                    // can round onto a boundary for very narrow intervals.
                    let adjacent = |lo: [f64; 3], hi: [f64; 3]| {
                        let spans =
                            lo[u] <= x[0] && x[1] <= hi[u] && lo[v] <= y[0] && y[1] <= hi[v];
                        (
                            spans && lo[axis] < p && p <= hi[axis],
                            spans && lo[axis] <= p && p < hi[axis],
                        )
                    };
                    let (a0, a1) = adjacent(al, ah);
                    let (b0, b1) = adjacent(bl, bh);
                    let positive = filled(a0, b0);
                    if positive == filled(a1, b1) {
                        continue;
                    }
                    let index = if a0 != a1 {
                        faces[0][axis][a0 as usize]
                    } else {
                        a.faces.len() + faces[1][axis][b0 as usize]
                    };
                    let mut face = source[index].clone();
                    face.verts.clear();
                    face.uvs.clear();
                    for (s, t) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                        let mut xyz = [0.0; 3];
                        xyz[axis] = p;
                        xyz[u] = x[s];
                        xyz[v] = y[t];
                        face.verts.push(vertex(&mut out, Vec3::from_array(xyz)));
                    }
                    if !positive {
                        face.verts.reverse();
                    }
                    recolor(&mut face, &out.verts, colors_for(index));
                    out.faces.push(face);
                }
            }
        }
    }
    for index in uncut {
        keep_face(&mut out, &source[index], &verts, colors_for(index));
    }
    split_touching_solids(&mut out);
    Some(out)
}

/// Exact single-plane half-space clip when `b` is an axis-aligned box whose 5 non-cutting faces
/// strictly enclose `a` and only 1 face plane cuts through `a` (`Difference` or `Intersect`).
/// Avoids huge-box triangle/triangle grazing seams on dense remeshed or imported meshes (#805).
pub(super) fn single_plane_slab_cut(
    a: &PolyMesh,
    b: &PolyMesh,
    bounds: [Aabb; 2],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Option<PolyMesh> {
    if !matches!(op, BoolOp::Difference | BoolOp::Intersect) {
        return None;
    }
    if a.faces.is_empty()
        || a.faces.iter().any(|f| !f.colors.is_empty())
        || b.faces.iter().any(|f| !f.colors.is_empty())
    {
        return None;
    }
    let b_sides = sides(b, bounds[1])?;
    let a_min = bounds[0].min.to_array();
    let a_max = bounds[0].max.to_array();
    let b_min = bounds[1].min.to_array();
    let b_max = bounds[1].max.to_array();
    let scale = bounds[0].size().len().max(1e-6);
    let eps = 1e-6 * scale;

    let mut cut_plane: Option<(usize, usize, f64)> = None;
    for axis in 0..3 {
        let lo_strictly_outside = b_min[axis] <= a_min[axis] - eps;
        let hi_strictly_outside = b_max[axis] >= a_max[axis] + eps;
        let lo_cuts = b_min[axis] > a_min[axis] + eps && b_min[axis] < a_max[axis] - eps;
        let hi_cuts = b_max[axis] > a_min[axis] + eps && b_max[axis] < a_max[axis] - eps;

        if lo_cuts && hi_strictly_outside {
            if cut_plane.is_some() {
                return None;
            }
            cut_plane = Some((axis, 0, b_min[axis]));
        } else if hi_cuts && lo_strictly_outside {
            if cut_plane.is_some() {
                return None;
            }
            cut_plane = Some((axis, 1, b_max[axis]));
        } else if !(lo_strictly_outside && hi_strictly_outside) {
            return None;
        }
    }

    let (cut_axis, cut_side, plane_pos) = cut_plane?;
    let mut n_out_arr = [0.0; 3];
    n_out_arr[cut_axis] = if cut_side == 1 { 1.0 } else { -1.0 };
    let n_out = Vec3::from_array(n_out_arr);

    // `bisect_plane_direct` keeps `dir · x <= d_plane` with cap outward normal `+dir`.
    // For Difference (`a \ b`), keep the side outside `b`'s cutting face (`-n_out`).
    // For Intersect (`a ∩ b`), keep the side inside `b`'s cutting face (`+n_out`).
    let dir = if op == BoolOp::Difference { -n_out } else { n_out };
    let d_plane = dir.dot(Vec3::from_array({
        let mut p = [0.0; 3];
        p[cut_axis] = plane_pos;
        p
    }));

    let mut out = crate::remesh::bisect_plane_direct(a, dir, d_plane, op_id)?;
    if out.faces.is_empty() {
        return Some(out);
    }

    // Transfer material, tags, and analytic Plane surface from `b`'s cutting face onto the cap.
    let cap_src_fi = b_sides[cut_axis][cut_side];
    let cap_src = &b.faces[cap_src_fi];
    let cap_mat_id = if !b.materials.is_empty() {
        if out.materials.is_empty() {
            out.materials.push(crate::mesh::Material::default());
        }
        let b_mat = &b.materials[cap_src.mat_id as usize];
        if let Some(pos) = out
            .materials
            .iter()
            .position(|m| m.name == b_mat.name && m.color == b_mat.color)
        {
            pos as u16
        } else {
            let idx = out.materials.len() as u16;
            out.materials.push(b_mat.clone());
            idx
        }
    } else {
        0
    };

    let cap_surf = {
        let origin = dir * d_plane;
        let sid = out.add_surface(crate::analytic::AnalyticSurface::plane(origin, dir));
        Some(SurfaceRef::new(sid, true))
    };

    let mut cap_tags = cap_src.tags.clone();
    if let Some(name) = b_name {
        cap_tags.push(crate::mesh::Tag::from(format!("bool:{name}")));
    }

    for f in &mut out.faces {
        if f.op_id == op_id && f.tags.iter().any(|t| t.as_str() == "bisect_cap") {
            f.mat_id = cap_mat_id;
            f.tags = cap_tags.clone();
            f.lineage = cap_src.lineage;
            f.surface = cap_surf;
        }
    }
    Some(out)
}
