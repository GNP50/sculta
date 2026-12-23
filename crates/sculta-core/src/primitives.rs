//! Watertight, manifold, semantically tagged primitive & procedural generators.
//! All primitives follow Z-up right-handed coordinates with exact outward winding.

use crate::sorting::SharedSort as _;
use crate::analytic::{AnalyticSurface, SurfaceRef, MIN_ANALYTIC_CURVED_SEGS};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::smallvec;
use std::collections::BTreeMap;
use std::f64::consts::PI;

/// Axis-aligned box centered at the origin with dimensions (sx, sy, sz).
pub fn make_box(sx: f64, sy: f64, sz: f64, op_id: u32) -> PolyMesh {
    if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
        return PolyMesh::new();
    }
    let hx = sx * 0.5;
    let hy = sy * 0.5;
    let hz = sz * 0.5;
    let mut m = PolyMesh::new();
    let v = [
        m.add_vert(Vec3::new(-hx, -hy, -hz)), // 0
        m.add_vert(Vec3::new(hx, -hy, -hz)),  // 1
        m.add_vert(Vec3::new(hx, hy, -hz)),   // 2
        m.add_vert(Vec3::new(-hx, hy, -hz)),  // 3
        m.add_vert(Vec3::new(-hx, -hy, hz)),  // 4
        m.add_vert(Vec3::new(hx, -hy, hz)),   // 5
        m.add_vert(Vec3::new(hx, hy, hz)),    // 6
        m.add_vert(Vec3::new(-hx, hy, hz)),   // 7
    ];
    let s_top = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, hz), Vec3::Z));
    let s_bot = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, -hz), -Vec3::Z));
    let s_front = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, -hy, 0.0), -Vec3::Y));
    let s_back = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, hy, 0.0), Vec3::Y));
    let s_left = m.add_surface(AnalyticSurface::plane(Vec3::new(-hx, 0.0, 0.0), -Vec3::X));
    let s_right = m.add_surface(AnalyticSurface::plane(Vec3::new(hx, 0.0, 0.0), Vec3::X));
    let f_top = m.add_face(smallvec![v[4], v[5], v[6], v[7]], op_id, Some("top"));
    let f_bot = m.add_face(smallvec![v[0], v[3], v[2], v[1]], op_id, Some("bottom"));
    let f_front = m.add_face(smallvec![v[0], v[1], v[5], v[4]], op_id, Some("front"));
    let f_back = m.add_face(smallvec![v[2], v[3], v[7], v[6]], op_id, Some("back"));
    let f_left = m.add_face(smallvec![v[3], v[0], v[4], v[7]], op_id, Some("left"));
    let f_right = m.add_face(smallvec![v[1], v[2], v[6], v[5]], op_id, Some("right"));
    m.faces[f_top].surface = Some(SurfaceRef::new(s_top, true));
    m.faces[f_bot].surface = Some(SurfaceRef::new(s_bot, true));
    m.faces[f_front].surface = Some(SurfaceRef::new(s_front, true));
    m.faces[f_back].surface = Some(SurfaceRef::new(s_back, true));
    m.faces[f_left].surface = Some(SurfaceRef::new(s_left, true));
    m.faces[f_right].surface = Some(SurfaceRef::new(s_right, true));
    m
}

/// Regular N-sided prism (or cylinder when segs is large) aligned with Z, centered at origin.
/// Vertices start at angle 0 (+X), so a 6-sided prism has X in [-r, r] and Y in [-0.866r, 0.866r].
pub fn make_cylinder(radius: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    make_cone_with_max_segs(radius, radius, height, segs, 128, op_id)
}

/// Cylinder with an explicit upper segment cap (used by `#880` chord-tolerance refinement).
pub fn make_cylinder_with_max_segs(
    radius: f64,
    height: f64,
    segs: usize,
    max_segs: usize,
    op_id: u32,
) -> PolyMesh {
    make_cone_with_max_segs(radius, radius, height, segs, max_segs, op_id)
}

/// Hard upper segment cap when refining circular primitives for a geometric chord error budget (#880).
pub const MAX_CHORD_SEGS: usize = 1024;

/// Compute the minimum circular segment count needed so the radial sagitta
/// `R * (1 - cos(pi / N))` is at most `chord_tol`, respecting `requested` as a floor and
/// `max_segs` as a hard upper bound. Returns `(segs_to_use, capped)`.
pub fn segs_for_chord_tol(
    radius: f64,
    chord_tol: f64,
    requested: usize,
    max_segs: usize,
) -> (usize, bool) {
    if !radius.is_finite() || !chord_tol.is_finite() || radius <= 1e-12 || chord_tol <= 0.0 {
        return (requested.clamp(3, max_segs), false);
    }
    if chord_tol >= radius {
        return (requested.clamp(3, max_segs), false);
    }
    let cos_half = (1.0 - chord_tol / radius).clamp(-1.0, 1.0 - 1e-15);
    let half_ang = cos_half.acos();
    if half_ang <= 1e-12 {
        return (max_segs, true);
    }
    let n_req = (PI / half_ang).ceil() as usize;
    let capped = n_req > max_segs;
    let segs = n_req.max(requested).clamp(3, max_segs);
    (segs, capped)
}

/// Cone or frustum aligned with Z, centered at origin (z in [-h/2, +h/2]).
pub fn make_cone(r_bot: f64, r_top: f64, height: f64, segs: usize, op_id: u32) -> PolyMesh {
    make_cone_with_max_segs(r_bot, r_top, height, segs, 128, op_id)
}

/// Cone or frustum with an explicit upper segment cap (used by `#880` chord-tolerance refinement).
pub fn make_cone_with_max_segs(
    r_bot: f64,
    r_top: f64,
    height: f64,
    segs: usize,
    max_segs: usize,
    op_id: u32,
) -> PolyMesh {
    let segs = segs.clamp(3, max_segs.clamp(3, MAX_CHORD_SEGS));
    let hz = height * 0.5;
    let mut m = PolyMesh::new();

    if !height.is_finite()
        || height <= 1e-9
        || !r_bot.is_finite()
        || !r_top.is_finite()
        || r_bot < 0.0
        || r_top < 0.0
        || (r_top <= 1e-9 && r_bot <= 1e-9)
    {
        return m;
    }

    let tag_planar_face = |mesh: &mut PolyMesh, fi: usize| {
        let n = mesh.face_normal(fi);
        if n.len_sq() > 0.5 {
            let p0 = mesh.verts[mesh.faces[fi].verts[0]];
            let sid = mesh.add_surface(AnalyticSurface::plane(p0, n));
            mesh.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    };

    if r_top <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, hz));
        let mut bot_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            bot_ring.push(m.add_vert(Vec3::new(r_bot * a.cos(), r_bot * a.sin(), -hz)));
        }
        let side_surf = if segs >= MIN_ANALYTIC_CURVED_SEGS {
            let semi = (r_bot / height).atan();
            Some(SurfaceRef::new(
                m.add_surface(AnalyticSurface::cone(Vec3::new(0.0, 0.0, hz), -Vec3::Z, 0.0, semi)),
                true,
            ))
        } else {
            None
        };
        for i in 0..segs {
            let j = (i + 1) % segs;
            let fi = m.add_face(smallvec![bot_ring[i], bot_ring[j], apex], op_id, Some("side"));
            if let Some(sr) = side_surf {
                m.faces[fi].surface = Some(sr);
            } else {
                tag_planar_face(&mut m, fi);
            }
        }
        let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
        let fb = m.add_face(bot_rev, op_id, Some("bottom"));
        let sb = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, -hz), -Vec3::Z));
        m.faces[fb].surface = Some(SurfaceRef::new(sb, true));
        if m.faces.len() >= 64 {
            m.add_certificates(true, true);
        }
        return m;
    }

    if r_bot <= 1e-9 {
        let apex = m.add_vert(Vec3::new(0.0, 0.0, -hz));
        let mut top_ring = Vec::with_capacity(segs);
        for i in 0..segs {
            let a = 2.0 * PI * (i as f64) / (segs as f64);
            top_ring.push(m.add_vert(Vec3::new(r_top * a.cos(), r_top * a.sin(), hz)));
        }
        let side_surf = if segs >= MIN_ANALYTIC_CURVED_SEGS {
            let semi = (r_top / height).atan();
            Some(SurfaceRef::new(
                m.add_surface(AnalyticSurface::cone(Vec3::new(0.0, 0.0, -hz), Vec3::Z, 0.0, semi)),
                true,
            ))
        } else {
            None
        };
        for i in 0..segs {
            let j = (i + 1) % segs;
            let fi = m.add_face(smallvec![apex, top_ring[j], top_ring[i]], op_id, Some("side"));
            if let Some(sr) = side_surf {
                m.faces[fi].surface = Some(sr);
            } else {
                tag_planar_face(&mut m, fi);
            }
        }
        let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
        let ft = m.add_face(top_f, op_id, Some("top"));
        let st = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, hz), Vec3::Z));
        m.faces[ft].surface = Some(SurfaceRef::new(st, true));
        if m.faces.len() >= 64 {
            m.add_certificates(true, true);
        }
        return m;
    }

    let mut bot_ring = Vec::with_capacity(segs);
    let mut top_ring = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = a.sin_cos();
        bot_ring.push(m.add_vert(Vec3::new(r_bot * c, r_bot * s, -hz)));
        top_ring.push(m.add_vert(Vec3::new(r_top * c, r_top * s, hz)));
    }
    let side_surf = if segs >= MIN_ANALYTIC_CURVED_SEGS {
        if (r_top - r_bot).abs() <= 1e-12 {
            Some(SurfaceRef::new(
                m.add_surface(AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, r_bot)),
                true,
            ))
        } else if r_top > r_bot {
            let semi = ((r_top - r_bot) / height).atan();
            Some(SurfaceRef::new(
                m.add_surface(AnalyticSurface::cone(Vec3::new(0.0, 0.0, -hz), Vec3::Z, r_bot, semi)),
                true,
            ))
        } else {
            let semi = ((r_bot - r_top) / height).atan();
            Some(SurfaceRef::new(
                m.add_surface(AnalyticSurface::cone(Vec3::new(0.0, 0.0, hz), -Vec3::Z, r_top, semi)),
                true,
            ))
        }
    } else {
        None
    };
    for i in 0..segs {
        let j = (i + 1) % segs;
        let fi = m.add_face(
            smallvec![bot_ring[i], bot_ring[j], top_ring[j], top_ring[i]],
            op_id,
            Some("side"),
        );
        if let Some(sr) = side_surf {
            m.faces[fi].surface = Some(sr);
        } else {
            tag_planar_face(&mut m, fi);
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = bot_ring.iter().rev().copied().collect();
    let fb = m.add_face(bot_rev, op_id, Some("bottom"));
    let sb = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, -hz), -Vec3::Z));
    m.faces[fb].surface = Some(SurfaceRef::new(sb, true));
    let top_f: smallvec::SmallVec<[usize; 4]> = top_ring.iter().copied().collect();
    let ft = m.add_face(top_f, op_id, Some("top"));
    let st = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, hz), Vec3::Z));
    m.faces[ft].surface = Some(SurfaceRef::new(st, true));
    if m.faces.len() >= 64 {
        m.add_certificates(true, true);
    }
    m
}

/// UV sphere centered at origin.
pub fn make_sphere(radius: f64, u_segs: usize, v_segs: usize, op_id: u32) -> PolyMesh {
    make_sphere_with_max_segs(radius, u_segs, v_segs, 96, 48, op_id)
}

/// UV sphere with explicit upper segment caps (used by `#880` chord-tolerance refinement).
pub fn make_sphere_with_max_segs(
    radius: f64,
    u_segs: usize,
    v_segs: usize,
    max_u_segs: usize,
    max_v_segs: usize,
    op_id: u32,
) -> PolyMesh {
    if !radius.is_finite() || radius <= 1e-9 {
        return PolyMesh::new();
    }
    let u_segs = u_segs.clamp(4, max_u_segs.clamp(4, MAX_CHORD_SEGS));
    let v_segs = v_segs.clamp(3, max_v_segs.clamp(3, MAX_CHORD_SEGS / 2));
    let mut m = PolyMesh::new();
    let south = m.add_vert(Vec3::new(0.0, 0.0, -radius));
    let north = m.add_vert(Vec3::new(0.0, 0.0, radius));
    let mut rings = Vec::with_capacity(v_segs - 1);
    for iv in 1..v_segs {
        let phi = -PI * 0.5 + PI * (iv as f64) / (v_segs as f64);
        let (sp, cp) = phi.sin_cos();
        let mut ring = Vec::with_capacity(u_segs);
        for iu in 0..u_segs {
            let th = 2.0 * PI * (iu as f64) / (u_segs as f64);
            let (st, ct) = th.sin_cos();
            ring.push(m.add_vert(Vec3::new(radius * cp * ct, radius * cp * st, radius * sp)));
        }
        rings.push(ring);
    }
    // South cap
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![south, rings[0][j], rings[0][iu]], op_id, Some("surface"));
    }
    // Middle quads
    for ir in 0..(rings.len() - 1) {
        for iu in 0..u_segs {
            let j = (iu + 1) % u_segs;
            m.add_face(
                smallvec![rings[ir][iu], rings[ir][j], rings[ir + 1][j], rings[ir + 1][iu]],
                op_id,
                Some("surface"),
            );
        }
    }
    // North cap
    let last = rings.len() - 1;
    for iu in 0..u_segs {
        let j = (iu + 1) % u_segs;
        m.add_face(smallvec![north, rings[last][iu], rings[last][j]], op_id, Some("surface"));
    }
    if u_segs >= MIN_ANALYTIC_CURVED_SEGS && v_segs >= 8 {
        let sid = m.add_surface(AnalyticSurface::sphere(Vec3::ZERO, radius));
        let sr = SurfaceRef::new(sid, true);
        for f in &mut m.faces {
            f.surface = Some(sr);
        }
    }
    if m.faces.len() >= 64 {
        m.add_certificates(true, true);
    }
    m
}

/// Maximum subdivision level of [`make_icosphere`]: 20 * 4^5 = 20,480 faces.
pub const MAX_ICOSPHERE_SUBDIV: usize = 5;

/// Number of triangles an icosphere at `subdiv` has: 20 * 4^subdiv.
pub fn icosphere_face_count(subdiv: usize) -> usize {
    20usize.saturating_mul(4usize.saturating_pow(subdiv.min(31) as u32))
}

/// Icosphere centered at the origin: the 12 vertices and 20 faces of an icosahedron, each triangle
/// split into four per subdivision level with the new vertices pushed out to the radius.
pub fn make_icosphere(radius: f64, subdiv: usize, op_id: u32) -> PolyMesh {
    if !radius.is_finite() || radius <= 1e-9 {
        return PolyMesh::new();
    }
    let subdiv = subdiv.min(MAX_ICOSPHERE_SUBDIV);
    let t = (1.0 + 5.0_f64.sqrt()) * 0.5;
    let mut verts = vec![
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    for v in &mut verts {
        *v = v.normalized() * radius;
    }
    let mut faces: Vec<[usize; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdiv {
        let mut mids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for tri in &faces {
            let mut mid = [0usize; 3];
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                let key = if a < b { (a, b) } else { (b, a) };
                mid[k] = *mids.entry(key).or_insert_with(|| {
                    verts.push((verts[a] + verts[b]).normalized() * radius);
                    verts.len() - 1
                });
            }
            let [ab, bc, ca] = mid;
            next.push([tri[0], ab, ca]);
            next.push([tri[1], bc, ab]);
            next.push([tri[2], ca, bc]);
            next.push([ab, bc, ca]);
        }
        faces = next;
    }
    let mut m = PolyMesh::new();
    for &v in &verts {
        m.add_vert(v);
    }
    for tri in &faces {
        m.add_face(
            smallvec![tri[0], tri[1], tri[2]],
            op_id,
            Some("surface"),
        );
    }
    m.ensure_outward_winding();
    if subdiv >= 2 {
        let sid = m.add_surface(AnalyticSurface::sphere(Vec3::ZERO, radius));
        let sr = SurfaceRef::new(sid, true);
        for f in &mut m.faces {
            f.surface = Some(sr);
        }
    }
    if m.faces.len() >= 64 {
        m.add_certificates(true, true);
    }
    m
}

/// A solid ring needs a positive inner radius. With equal radii the tube
/// pinches on the axis, and with a larger minor radius it intersects itself.
pub fn validate_torus_radii(major: f64, minor: f64) -> Result<(), String> {
    if !major.is_finite() || !minor.is_finite() || major <= 1e-9 || minor <= 1e-9 {
        return Err(format!("torus requires positive major and minor radii (R={major}, r={minor})"));
    }
    if minor >= major {
        return Err(format!(
            "torus minor radius (r={minor}) must be less than the major radius (R={major})"
        ));
    }
    Ok(())
}

/// Torus centered at the origin in the XY plane. Invalid radii yield an empty mesh.
pub fn make_torus(major_r: f64, minor_r: f64, major_segs: usize, minor_segs: usize, op_id: u32) -> PolyMesh {
    make_torus_with_max_segs(major_r, minor_r, major_segs, minor_segs, 96, 48, op_id)
}

/// Torus with explicit upper segment caps (used by `#880` chord-tolerance refinement).
pub fn make_torus_with_max_segs(
    major_r: f64,
    minor_r: f64,
    major_segs: usize,
    minor_segs: usize,
    max_major_segs: usize,
    max_minor_segs: usize,
    op_id: u32,
) -> PolyMesh {
    if validate_torus_radii(major_r, minor_r).is_err() {
        return PolyMesh::new();
    }
    let major_segs = major_segs.clamp(3, max_major_segs.clamp(3, MAX_CHORD_SEGS));
    let minor_segs = minor_segs.clamp(3, max_minor_segs.clamp(3, MAX_CHORD_SEGS / 2));
    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(major_segs);
    for i in 0..major_segs {
        let u = 2.0 * PI * (i as f64) / (major_segs as f64);
        let (su, cu) = u.sin_cos();
        let mut ring = Vec::with_capacity(minor_segs);
        for j in 0..minor_segs {
            let v = 2.0 * PI * (j as f64) / (minor_segs as f64);
            let (sv, cv) = v.sin_cos();
            let r = major_r + minor_r * cv;
            ring.push(m.add_vert(Vec3::new(r * cu, r * su, minor_r * sv)));
        }
        rings.push(ring);
    }
    for i in 0..major_segs {
        let ni = (i + 1) % major_segs;
        for j in 0..minor_segs {
            let nj = (j + 1) % minor_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("surface"),
            );
        }
    }
    m.ensure_outward_winding();
    if major_segs >= MIN_ANALYTIC_CURVED_SEGS && minor_segs >= 12 && major_r > minor_r + 1e-9 {
        let sid = m.add_surface(AnalyticSurface::torus(Vec3::ZERO, Vec3::Z, major_r, minor_r));
        let sr = SurfaceRef::new(sid, true);
        for f in &mut m.faces {
            f.surface = Some(sr);
        }
    }
    if m.faces.len() >= 64 {
        m.add_certificates(major_r > minor_r + 1e-9, true);
    }
    m
}

/// Detect an open outline that could be a ring cross-section (#535). Use the
/// same validated, deduplicated points as the mesh builder, before adding poles.
fn revolve_fill_warning(pts: &[(f64, f64)]) -> Option<String> {
    let (&(r0, z0), middle) = pts.split_first()?;
    let (&(r1, z1), middle) = middle.split_last()?;
    if middle.is_empty() || r0 <= 1e-7 || r1 <= 1e-7 || z0 == z1 {
        return None;
    }

    // The ends must span the full height (a cup only fills its floor). Within
    // that span a straight closing edge cuts or touches the profile if its
    // intermediate vertices change sides or land on the edge. Check just this
    // new edge in linear time, using local differences for translated profiles.
    let mut side = None;
    for &(r, z) in middle {
        let t = (z - z0) / (z1 - z0);
        if r <= 1e-7 || !(0.0..=1.0).contains(&t) {
            return None;
        }
        let dr = r - r0;
        let closing_dr = (r1 - r0) * t;
        let delta = dr - closing_dr;
        if delta.abs() <= 1e-12 * dr.abs().max(closing_dr.abs()) {
            return None;
        }
        let positive = delta > 0.0;
        if side.is_some_and(|prev| prev != positive) {
            return None;
        }
        side = Some(positive);
    }
    Some(format!(
        "The open revolve profile never reaches r=0, so both ends were joined to the axis. \
         For a hollow ring, end the profile on its first point ({r0}, {z0})."
    ))
}

/// Revolve a (radius, z) profile around Z. Open profiles close to the axis.
/// Repeat the first point to revolve a closed loop with a hollow centre.
pub fn make_revolve(profile: &[(f64, f64)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    make_revolve_with_warning(profile, segs, op_id).map(|(mesh, _)| mesh)
}

/// Like [`make_revolve`], with guidance when an open outline fills the centre.
pub fn make_revolve_with_warning(
    profile: &[(f64, f64)],
    segs: usize,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    make_revolve_with_max_segs(profile, segs, 128, op_id)
}

/// Like [`make_revolve_with_warning`], with an explicit upper segment cap (#880).
pub fn make_revolve_with_max_segs(
    profile: &[(f64, f64)],
    segs: usize,
    max_segs: usize,
    op_id: u32,
) -> Result<(PolyMesh, Option<String>), String> {
    if profile.len() < 2 {
        return Err("revolve profile requires at least 2 (r, z) points".into());
    }
    if let Some((i, &(r, z))) = profile.iter().enumerate().find(|(_, p)| !p.0.is_finite() || !p.1.is_finite()) {
        return Err(format!("revolve: profile point {i} ({r}, {z}) is not finite"));
    }
    if let Some((i, &(r, z))) = profile.iter().enumerate().find(|(_, p)| p.0 < 0.0) {
        return Err(format!(
            "revolve: profile point {i} ({r}, {z}) has a negative radius; radii must be >= 0 (the profile is (r, z) on one side of the axis)"
        ));
    }
    let segs = segs.clamp(3, max_segs.clamp(3, MAX_CHORD_SEGS));
    // Clean consecutive duplicates and build explicit list starting/ending at r=0 if needed
    let mut pts: Vec<(f64, f64)> = Vec::new();
    for &(r, z) in profile {
        let r = r.max(0.0);
        if let Some(&(pr, pz)) = pts.last() {
            if (pr - r).hypot(pz - z) < 1e-9 {
                continue;
            }
        }
        pts.push((r, z));
    }
    if pts.len() < 2 {
        return Err("revolve profile collapsed to fewer than 2 distinct points".into());
    }
    let last = *pts.last().expect("revolve profile has at least 2 points");
    let closed_loop = (pts[0].0 - last.0).hypot(pts[0].1 - last.1) < 1e-7;
    let warning = if closed_loop { None } else { revolve_fill_warning(&pts) };
    if closed_loop {
        pts.pop();
    } else {
        if pts[0].0 > 1e-7 {
            pts.insert(0, (0.0, pts[0].1));
        }
        if let Some(&(lr, lz)) = pts.last() {
            if lr > 1e-7 {
                pts.push((0.0, lz));
            }
        }
    }

    let mut m = PolyMesh::new();
    enum Ring {
        Pole(usize),
        Circle(Vec<usize>),
    }
    let mut rings = Vec::with_capacity(pts.len());
    for &(r, z) in &pts {
        if r <= 1e-7 {
            rings.push(Ring::Pole(m.add_vert(Vec3::new(0.0, 0.0, z))));
        } else {
            let mut ring = Vec::with_capacity(segs);
            for j in 0..segs {
                let a = 2.0 * PI * (j as f64) / (segs as f64);
                ring.push(m.add_vert(Vec3::new(r * a.cos(), r * a.sin(), z)));
            }
            rings.push(Ring::Circle(ring));
        }
    }

    let n = rings.len();
    let seg_count = if closed_loop { n } else { n - 1 };
    let mut band_faces: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        let mut faces_i = Vec::with_capacity(segs);
        match (&rings[i], &rings[ni]) {
            (Ring::Pole(_), Ring::Pole(_)) => {}
            (Ring::Pole(p), Ring::Circle(c)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    faces_i.push(m.add_face(smallvec![*p, c[nj], c[j]], op_id, Some("cap")));
                }
            }
            (Ring::Circle(c), Ring::Pole(p)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    faces_i.push(m.add_face(smallvec![c[j], c[nj], *p], op_id, Some("cap")));
                }
            }
            (Ring::Circle(c0), Ring::Circle(c1)) => {
                for j in 0..segs {
                    let nj = (j + 1) % segs;
                    faces_i.push(m.add_face(smallvec![c0[j], c0[nj], c1[nj], c1[j]], op_id, Some("profile")));
                }
            }
        }
        if !faces_i.is_empty() {
            band_faces.push((i, ni, faces_i));
        }
    }
    m.ensure_outward_winding();
    if segs >= MIN_ANALYTIC_CURVED_SEGS {
        tag_revolve_analytic_surfaces(&mut m, &pts, &band_faces);
    }
    Ok((m, warning))
}

fn fit_revolve_circular_arc(
    pts: &[(f64, f64)],
    band_faces: &[(usize, usize, Vec<usize>)],
    b_start: usize,
    b_end: usize,
) -> Option<AnalyticSurface> {
    let m = b_end.checked_sub(b_start)?;
    if m < 3 {
        return None;
    }
    let mut poly = Vec::with_capacity(m + 1);
    poly.push(pts[band_faces[b_start].0]);
    for band in &band_faces[b_start..b_end] {
        poly.push(pts[band.1]);
    }
    let mut r_min = f64::INFINITY;
    let mut r_max = f64::NEG_INFINITY;
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &(r, z) in &poly {
        r_min = r_min.min(r);
        r_max = r_max.max(r);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    let span = (r_max - r_min).hypot(z_max - z_min);
    if !span.is_finite() || span <= 1e-7 {
        return None;
    }
    let closed_ring = (poly[m].0 - poly[0].0).hypot(poly[m].1 - poly[0].1) <= 1e-5 * span;
    let (i0, i1, i2) = if closed_ring {
        (0, m / 3, (2 * m) / 3)
    } else {
        (0, m / 2, m)
    };
    if i0 == i1 || i1 == i2 || i0 == i2 {
        return None;
    }
    let (r0, z0) = poly[i0];
    let (r1, z1) = poly[i1];
    let (r2, z2) = poly[i2];
    let ar = r1 - r0;
    let az = z1 - z0;
    let br = r2 - r0;
    let bz = z2 - z0;
    let det = 2.0 * (ar * bz - az * br);
    if !det.is_finite() || det.abs() <= 1e-12 * span * span {
        return None;
    }
    let a2 = ar * ar + az * az;
    let b2 = br * br + bz * bz;
    let mut rc = r0 + (bz * a2 - az * b2) / det;
    let mut zc = z0 + (ar * b2 - br * a2) / det;
    let unique_pts = if closed_ring { &poly[..m] } else { &poly[..] };
    let np = unique_pts.len() as f64;

    // 2 Gauss-Newton radial polish steps
    for _ in 0..2 {
        let mut rad_sum = 0.0;
        for &(r, z) in unique_pts {
            rad_sum += (r - rc).hypot(z - zc);
        }
        let rad_est = rad_sum / np;
        if !rad_est.is_finite() || rad_est <= 1e-7 {
            return None;
        }
        let mut j00 = 0.0;
        let mut j01 = 0.0;
        let mut j11 = 0.0;
        let mut g0 = 0.0;
        let mut g1 = 0.0;
        for &(r, z) in unique_pts {
            let dr = rc - r;
            let dz = zc - z;
            let d = dr.hypot(dz);
            if d <= 1e-12 {
                return None;
            }
            let jr = dr / d;
            let jz = dz / d;
            let err = d - rad_est;
            j00 += jr * jr;
            j01 += jr * jz;
            j11 += jz * jz;
            g0 += jr * err;
            g1 += jz * err;
        }
        // Subtract rank-1 mean projection from normal matrix for joint `(rc, zc, R)` update
        let det_j = j00 * j11 - j01 * j01;
        if det_j > 1e-9 {
            rc -= (j11 * g0 - j01 * g1) / det_j;
            zc -= (j00 * g1 - j01 * g0) / det_j;
        }
    }

    let mut rad = unique_pts
        .iter()
        .map(|&(r, z)| (r - rc).hypot(z - zc))
        .sum::<f64>()
        / np;
    if !rad.is_finite() || rad <= 1e-7 || rad > 1e4 * span {
        return None;
    }

    // Snap near-axis circle centers onto exact Z revolution axis (`Sphere`)
    let is_sphere = rc.abs() <= 1.5e-3 * rad;
    if is_sphere {
        rc = 0.0;
        for _ in 0..2 {
            let r_mean = unique_pts
                .iter()
                .map(|&(r, z)| r.hypot(z - zc))
                .sum::<f64>()
                / np;
            let mut jzz = 0.0;
            let mut gz = 0.0;
            for &(r, z) in unique_pts {
                let dz = zc - z;
                let d = r.hypot(dz);
                if d <= 1e-12 {
                    return None;
                }
                let jz = dz / d;
                jzz += jz * jz;
                gz += jz * (d - r_mean);
            }
            if jzz > 1e-9 {
                zc -= gz / jzz;
            }
        }
        rad = unique_pts
            .iter()
            .map(|&(r, z)| r.hypot(z - zc))
            .sum::<f64>()
            / np;
    }

    for &(r, z) in &poly {
        let d = (r - rc).hypot(z - zc);
        if (d - rad).abs() > 1.5e-3 * rad {
            return None;
        }
    }

    let wrap_pi_local = |a: f64| -> f64 {
        let tau = std::f64::consts::TAU;
        (a + PI).rem_euclid(tau) - PI
    };
    let mut step_angles = Vec::with_capacity(m);
    let mut sign = 0.0_f64;
    let mut total_ang = 0.0_f64;
    for w in poly.windows(2) {
        let a0 = (w[0].1 - zc).atan2(w[0].0 - rc);
        let a1 = (w[1].1 - zc).atan2(w[1].0 - rc);
        let da = wrap_pi_local(a1 - a0);
        if da.abs() < 1e-3 || da.abs() > 1.40 {
            return None;
        }
        if sign == 0.0 {
            sign = da.signum();
        } else if da * sign <= 0.0 {
            return None;
        }
        step_angles.push(da.abs());
        total_ang += da.abs();
    }
    if !(0.20..=std::f64::consts::TAU + 1e-3).contains(&total_ang) {
        return None;
    }
    for w in step_angles.windows(2) {
        let ratio = w[1] / w[0];
        if !(0.15..=6.5).contains(&ratio) {
            return None;
        }
    }

    if is_sphere {
        let s = AnalyticSurface::sphere(Vec3::new(0.0, 0.0, zc), rad);
        s.is_valid().then_some(s)
    } else if rc > rad * (1.0 + 1e-4) {
        let s = AnalyticSurface::torus(Vec3::new(0.0, 0.0, zc), Vec3::Z, rc, rad);
        s.is_valid().then_some(s)
    } else {
        None
    }
}

fn revolve_band_linear_surface(
    m: &PolyMesh,
    pts: &[(f64, f64)],
    i: usize,
    ni: usize,
    sample_fi: usize,
) -> Option<AnalyticSurface> {
    let (r0, z0) = pts[i];
    let (r1, z1) = pts[ni];
    let dz = z1 - z0;
    let dr = r1 - r0;
    let surf = if dz.abs() <= 1e-9 {
        let n0 = m.face_normal(sample_fi);
        let nz = if n0.z >= 0.0 { Vec3::Z } else { -Vec3::Z };
        AnalyticSurface::plane(Vec3::new(0.0, 0.0, z0), nz)
    } else if dr.abs() <= 1e-9 && r0 > 1e-7 {
        AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, r0)
    } else if dz.abs() > 1e-9 && dr.abs() > 1e-9 {
        let semi = (dr.abs() / dz.abs()).atan();
        if r1 > r0 {
            let axis = if dz > 0.0 { Vec3::Z } else { -Vec3::Z };
            AnalyticSurface::cone(Vec3::new(0.0, 0.0, z0), axis, r0, semi)
        } else {
            let axis = if dz > 0.0 { -Vec3::Z } else { Vec3::Z };
            AnalyticSurface::cone(Vec3::new(0.0, 0.0, z1), axis, r1, semi)
        }
    } else {
        return None;
    };
    surf.is_valid().then_some(surf)
}

fn same_revolve_linear_surface(a: AnalyticSurface, b: AnalyticSurface) -> bool {
    match (a, b) {
        (
            AnalyticSurface::Plane {
                origin: oa,
                normal: na,
                ..
            },
            AnalyticSurface::Plane {
                origin: ob,
                normal: nb,
                ..
            },
        ) => na.dot(nb) >= 1.0 - 1e-8 && (ob - oa).dot(na).abs() <= 1e-6,
        (
            AnalyticSurface::Cylinder { radius: ra, .. },
            AnalyticSurface::Cylinder { radius: rb, .. },
        ) => (ra - rb).abs() <= 1e-6,
        (
            AnalyticSurface::Cone {
                origin: oa,
                axis: axa,
                base_radius: bra,
                semi_angle: saa,
                ..
            },
            AnalyticSurface::Cone {
                origin: ob,
                axis: axb,
                base_radius: brb,
                semi_angle: sab,
                ..
            },
        ) => {
            if axa.dot(axb) < 1.0 - 1e-8 || (saa - sab).abs() > 1e-5 {
                return false;
            }
            let ta = saa.tan();
            let tb = sab.tan();
            if ta.abs() <= 1e-9 || tb.abs() <= 1e-9 {
                return false;
            }
            let apex_a = oa - axa * (bra / ta);
            let apex_b = ob - axb * (brb / tb);
            (apex_a - apex_b).len() <= 1e-5
        }
        _ => false,
    }
}

fn assign_revolve_run(
    m: &mut PolyMesh,
    band_faces: &[(usize, usize, Vec<usize>)],
    surf: AnalyticSurface,
    b_lo: usize,
    b_hi: usize,
) {
    let f0 = band_faces[b_lo].2[0];
    let c0 = m.face_centroid(f0);
    let fn0 = m.face_normal(f0);
    let same_sense = fn0.dot(surf.unit_normal(c0)) >= 0.0;
    let sid = m.add_surface(surf);
    let sr = SurfaceRef::new(sid, same_sense);
    for band in &band_faces[b_lo..b_hi] {
        for &fi in &band.2 {
            m.faces[fi].surface = Some(sr);
        }
    }
}

fn tag_revolve_analytic_surfaces(
    m: &mut PolyMesh,
    pts: &[(f64, f64)],
    band_faces: &[(usize, usize, Vec<usize>)],
) {
    let nb = band_faces.len();
    if nb == 0 {
        return;
    }

    // Split `band_faces` into contiguous profile chains (`band[k].1 == band[k+1].0`)
    let mut chain_start = 0usize;
    while chain_start < nb {
        let mut chain_end = chain_start + 1;
        while chain_end < nb && band_faces[chain_end - 1].1 == band_faces[chain_end].0 {
            chain_end += 1;
        }

        let mut b = chain_start;
        let mut pending_lin: Option<(AnalyticSurface, bool, usize, usize)> = None;

        while b < chain_end {
            let longest_arc_from = |start: usize| -> Option<(usize, AnalyticSurface)> {
                if chain_end.saturating_sub(start) < 3 {
                    return None;
                }
                for end in ((start + 3)..=chain_end).rev() {
                    if let Some(s) = fit_revolve_circular_arc(pts, band_faces, start, end) {
                        return Some((end, s));
                    }
                }
                None
            };

            let mut chosen_arc = longest_arc_from(b);
            if let Some((end_cur, _)) = chosen_arc {
                if b + 1 < chain_end {
                    if let Some((end_next, _)) = longest_arc_from(b + 1) {
                        if end_next.saturating_sub(b + 1) > end_cur.saturating_sub(b) {
                            chosen_arc = None;
                        }
                    }
                }
            }

            if let Some((b_arc_end, arc_surf)) = chosen_arc {
                if let Some((s, _, lo, hi)) = pending_lin.take() {
                    assign_revolve_run(m, band_faces, s, lo, hi);
                }
                assign_revolve_run(m, band_faces, arc_surf, b, b_arc_end);
                b = b_arc_end;
                continue;
            }

            let (i, ni, ref fis) = band_faces[b];
            if let Some(lin_surf) = revolve_band_linear_surface(m, pts, i, ni, fis[0]) {
                let c0 = m.face_centroid(fis[0]);
                let fn0 = m.face_normal(fis[0]);
                let sense = fn0.dot(lin_surf.unit_normal(c0)) >= 0.0;
                if let Some((prev_s, prev_sense, _, ref mut hi)) = pending_lin {
                    if prev_sense == sense && same_revolve_linear_surface(prev_s, lin_surf) {
                        *hi = b + 1;
                    } else {
                        if let Some((s, _, lo, prev_hi)) = pending_lin.take() {
                            assign_revolve_run(m, band_faces, s, lo, prev_hi);
                        }
                        pending_lin = Some((lin_surf, sense, b, b + 1));
                    }
                } else {
                    pending_lin = Some((lin_surf, sense, b, b + 1));
                }
            } else if let Some((s, _, lo, hi)) = pending_lin.take() {
                assign_revolve_run(m, band_faces, s, lo, hi);
            }
            b += 1;
        }
        if let Some((s, _, lo, hi)) = pending_lin.take() {
            assign_revolve_run(m, band_faces, s, lo, hi);
        }
        chain_start = chain_end;
    }
}

/// Tag exact planar end-caps (`bottom`, `top`, `cap_start`, `cap_end`) and sharp-creased flat
/// prism walls on `loft` / `sweep` meshes without fragmenting smooth curved quad mantles.
pub(crate) fn tag_sweep_or_loft_planar_surfaces(m: &mut PolyMesh) {
    if m.faces.is_empty() || m.verts.is_empty() {
        return;
    }
    let mut bb_min = Vec3::splat(f64::INFINITY);
    let mut bb_max = Vec3::splat(f64::NEG_INFINITY);
    for &v in &m.verts {
        bb_min = bb_min.min(v);
        bb_max = bb_max.max(v);
    }
    let diag = (bb_max - bb_min).len().max(1e-6);
    let plane_tol = 1e-5 * diag;

    // 1. Tag exact planar end-cap groups (`bottom`, `top`, `cap_start`, `cap_end`)
    for cap_tag in ["bottom", "top", "cap_start", "cap_end"] {
        let cap_faces: Vec<usize> = m
            .faces
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| {
                (f.surface.is_none()
                    && f.tags.iter().any(|t| t.as_str() == cap_tag)
                    && m.face_area(fi) > 1e-14)
                    .then_some(fi)
            })
            .collect();
        if cap_faces.is_empty() {
            continue;
        }
        let n0 = m.face_normal(cap_faces[0]);
        if n0.len_sq() < 0.25 {
            continue;
        }
        let p0 = m.face_centroid(cap_faces[0]);
        let all_coplanar = cap_faces.iter().all(|&fi| {
            m.face_normal(fi).dot(n0) >= 1.0 - 1e-5
                && m.faces[fi]
                    .verts
                    .iter()
                    .all(|&vi| (m.verts[vi] - p0).dot(n0).abs() <= plane_tol)
        });
        if all_coplanar {
            let surf = AnalyticSurface::plane(p0, n0);
            if surf.is_valid() {
                let sid = m.add_surface(surf);
                let sr = SurfaceRef::new(sid, true);
                for fi in cap_faces {
                    m.faces[fi].surface = Some(sr);
                }
            }
        }
    }

    // 2. Tag sharp-bounded flat CAD walls (e.g. straight prism sweeps / linear polygonal lofts)
    //    while leaving smooth curved quad mantles (`surface = None`) intact.
    let nf = m.faces.len();
    let mut edge_faces: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let mut face_n = Vec::with_capacity(nf);
    let mut face_exact_planar = vec![false; nf];
    for fi in 0..nf {
        let n = m.face_normal(fi);
        face_n.push(n);
        let fv = &m.faces[fi].verts;
        if m.faces[fi].surface.is_none() && fv.len() >= 3 && m.face_area(fi) > 1e-14 && n.len_sq() > 0.25 {
            let p0 = m.verts[fv[0]];
            if fv.iter().all(|&vi| (m.verts[vi] - p0).dot(n).abs() <= 1e-6 * diag) {
                face_exact_planar[fi] = true;
            }
        }
        for k in 0..fv.len() {
            let u = fv[k];
            let v = fv[(k + 1) % fv.len()];
            let key = if u < v { (u, v) } else { (v, u) };
            edge_faces.entry(key).or_default().push(fi);
        }
    }

    let cos_sharp = 35.0_f64.to_radians().cos();
    let mut visited = vec![false; nf];
    let mut queue = std::collections::VecDeque::new();
    for start in 0..nf {
        if visited[start] || !face_exact_planar[start] {
            continue;
        }
        let n0 = face_n[start];
        let p0 = m.verts[m.faces[start].verts[0]];
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        while let Some(fi) = queue.pop_front() {
            comp.push(fi);
            let fv = &m.faces[fi].verts;
            for k in 0..fv.len() {
                let u = fv[k];
                let v = fv[(k + 1) % fv.len()];
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(inc) = edge_faces.get(&key) {
                    for &nb in inc {
                        if !visited[nb]
                            && face_exact_planar[nb]
                            && face_n[nb].dot(n0) >= 1.0 - 1e-6
                            && m.faces[nb]
                                .verts
                                .iter()
                                .all(|&vi| (m.verts[vi] - p0).dot(n0).abs() <= 1e-5 * diag)
                        {
                            visited[nb] = true;
                            queue.push_back(nb);
                        }
                    }
                }
            }
        }

        let mut in_comp = vec![false; nf];
        for &fi in &comp {
            in_comp[fi] = true;
        }
        let mut sharp_bounded = true;
        'outer: for &fi in &comp {
            let fv = &m.faces[fi].verts;
            for k in 0..fv.len() {
                let u = fv[k];
                let v = fv[(k + 1) % fv.len()];
                let key = if u < v { (u, v) } else { (v, u) };
                if let Some(inc) = edge_faces.get(&key) {
                    for &nb in inc {
                        if !in_comp[nb] && face_n[nb].dot(n0) > cos_sharp {
                            sharp_bounded = false;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if sharp_bounded {
            let surf = AnalyticSurface::plane(m.face_centroid(comp[0]), n0);
            if surf.is_valid() {
                let sid = m.add_surface(surf);
                let sr = SurfaceRef::new(sid, true);
                for fi in comp {
                    m.faces[fi].surface = Some(sr);
                }
            }
        }
    }
}

/// Sweep a circular tube along a 3D polyline using twist-free parallel transport frames and miter
/// joints (see `add_sweep_rings`).
pub fn make_tube(points: &[Vec3], radius: f64, ring_segs: usize, closed: bool, op_id: u32) -> Result<PolyMesh, String> {
    if !radius.is_finite() || radius <= 1e-9 {
        return Err(format!("tube requires radius > 0 (got {radius})"));
    }
    if points.len() < 2 {
        return Err("tube requires at least 2 path points".into());
    }
    if points.len() > 256 {
        return Err("tube path exceeds maximum of 256 points".into());
    }
    if let Some(bad) = points.iter().position(|p| !p.is_finite()) {
        return Err(format!("tube: path point {bad} is not finite"));
    }
    // Repeated consecutive points carry no direction and would stack two rings on one spot;
    // a path that returns to its first point is a closed loop (no caps), not two overlapping ends.
    let same_tol_sq = (radius * 1e-6).powi(2);
    let mut cleaned: Vec<Vec3> = Vec::with_capacity(points.len());
    for &p in points {
        if cleaned.last().is_none_or(|q| (p - *q).len_sq() > same_tol_sq) {
            cleaned.push(p);
        }
    }
    let mut closed = closed;
    if cleaned.len() >= 3 && (cleaned[0] - cleaned[cleaned.len() - 1]).len_sq() <= same_tol_sq {
        cleaned.pop();
        closed = true;
    }
    if cleaned.len() < 2 || (closed && cleaned.len() < 3) {
        return Err(format!(
            "tube: path has only {} distinct point(s) after removing repeats (need 2, or 3 for a closed loop)",
            cleaned.len()
        ));
    }
    let points: &[Vec3] = &cleaned;
    let ring_segs = ring_segs.clamp(6, 64);
    let n = points.len();
    let circle: Vec<(f64, f64)> = (0..ring_segs)
        .map(|j| {
            let a = 2.0 * PI * (j as f64) / (ring_segs as f64);
            let (s, c) = a.sin_cos();
            (radius * c, radius * s)
        })
        .collect();
    let mut m = PolyMesh::new();
    let rings = add_sweep_rings(&mut m, points, closed, Vec3::Y, None, "tube", &|_| circle.clone())?;

    let seg_count = if closed { n } else { n - 1 };
    let mut seg_face_ranges: Vec<(usize, usize, Vec3, Vec3)> = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        let f_start = m.faces.len();
        for j in 0..ring_segs {
            let nj = (j + 1) % ring_segs;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("tube"),
            );
        }
        let axis = (points[ni] - points[i]).normalized();
        seg_face_ranges.push((f_start, m.faces.len(), points[i], axis));
    }
    let cap_start_fi = if !closed {
        // Wall faces traverse rings[0] in reverse (nj -> j) and rings[n-1] forward (j -> nj),
        // so start_cap must traverse forward (j -> nj) and end_cap reverse (nj -> j) for consistent manifold winding.
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        let fs = m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        let fe = m.add_face(end_cap, op_id, Some("cap_end"));
        Some((fs, fe))
    } else {
        None
    };
    m.ensure_outward_winding();
    if crate::boolean::has_self_intersections(&m) {
        return Err(format!(
            "tube: sweep self-intersects (the path folds back or turns tighter than radius {radius} allows; widen the turn or reduce r)"
        ));
    }
    // Tag each straight cylindrical tube segment (exact even across mitered elbow joints!) and planar caps.
    // `tube()` defaults to `segs=12` in Sculta-Pipe, so lift any circular ring with >= 12 sides.
    if ring_segs >= 12 {
        for (f_start, f_end, orig, axis) in seg_face_ranges {
            if axis.len_sq() > 0.5 {
                let sid = m.add_surface(AnalyticSurface::cylinder(orig, axis, radius));
                let sr = SurfaceRef::new(sid, true);
                for face in &mut m.faces[f_start..f_end] {
                    face.surface = Some(sr);
                }
            }
        }
    }
    if let Some((fs, fe)) = cap_start_fi {
        for fi in [fs, fe] {
            let fnrm = m.face_normal(fi);
            if fnrm.len_sq() > 0.5 {
                let p0 = m.verts[m.faces[fi].verts[0]];
                let sid = m.add_surface(AnalyticSurface::plane(p0, fnrm));
                m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
            }
        }
    }
    Ok(m)
}

/// Elliptical arc tube in the XZ plane (ideal for handles, arches, hooks).
#[expect(
    clippy::too_many_arguments,
    reason = "public primitive constructor API"
)]
pub fn make_arc_tube(
    center: Vec3,
    rx: f64,
    rz: f64,
    start_deg: f64,
    end_deg: f64,
    tube_r: f64,
    arc_segs: usize,
    ring_segs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !tube_r.is_finite() || tube_r <= 1e-9 {
        return Err(format!("arc_tube requires r > 0 (got {tube_r})"));
    }
    if !rx.is_finite() || !rz.is_finite() || (rx.abs() <= 1e-9 && rz.abs() <= 1e-9) {
        return Err(format!("arc_tube requires non-zero rx or rz (got rx={rx}, rz={rz})"));
    }
    if !(end_deg - start_deg).is_finite() || (end_deg - start_deg).abs() <= 1e-6 {
        return Err("arc_tube requires non-zero angular span".into());
    }
    let arc_segs = arc_segs.clamp(4, 128);
    let ring_segs = ring_segs.clamp(6, 64);

    // Exact circular arc in XZ plane -> build directly on the true torus surface so vertices sit
    // on `TOROIDAL_SURFACE(center, +Y, rx, tube_r)` with exact circular planar end caps.
    let major_r = rx.abs();
    let span_deg = (end_deg - start_deg).abs();
    if (rx - rz).abs() <= 1e-6 * major_r.max(1.0)
        && major_r > tube_r * 1.001
        && span_deg < 360.0 - 1e-3
    {
        let mut m = PolyMesh::new();
        let mut rings: Vec<Vec<usize>> = Vec::with_capacity(arc_segs + 1);
        for i in 0..=arc_segs {
            let u = (start_deg + (end_deg - start_deg) * (i as f64) / (arc_segs as f64)).to_radians();
            let (su, cu) = u.sin_cos();
            let rad_dir = Vec3::new(cu, 0.0, su);
            let ring_c = center + rad_dir * major_r;
            let mut ring = Vec::with_capacity(ring_segs);
            for j in 0..ring_segs {
                let v = 2.0 * PI * (j as f64) / (ring_segs as f64);
                let (sv, cv) = v.sin_cos();
                let p = ring_c + rad_dir * (tube_r * cv) + Vec3::Y * (tube_r * sv);
                ring.push(m.add_vert(p));
            }
            rings.push(ring);
        }
        let wall_start = m.faces.len();
        for i in 0..arc_segs {
            for j in 0..ring_segs {
                let nj = (j + 1) % ring_segs;
                m.add_face(
                    smallvec![rings[i][j], rings[i + 1][j], rings[i + 1][nj], rings[i][nj]],
                    op_id,
                    Some("tube"),
                );
            }
        }
        let wall_end = m.faces.len();
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        let fs = m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[arc_segs].iter().rev().copied().collect();
        let fe = m.add_face(end_cap, op_id, Some("cap_end"));
        m.ensure_outward_winding();
        if arc_segs >= 12 && ring_segs >= 12 {
            let sid = m.add_surface(AnalyticSurface::torus(center, Vec3::Y, major_r, tube_r));
            let sr = SurfaceRef::new(sid, true);
            for face in &mut m.faces[wall_start..wall_end] {
                face.surface = Some(sr);
            }
        }
        for fi in [fs, fe] {
            let fnrm = m.face_normal(fi);
            if fnrm.len_sq() > 0.5 {
                let p0 = m.verts[m.faces[fi].verts[0]];
                let sid = m.add_surface(AnalyticSurface::plane(p0, fnrm));
                m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
            }
        }
        return Ok(m);
    }

    let mut pts = Vec::with_capacity(arc_segs + 1);
    for i in 0..=arc_segs {
        let t = (start_deg + (end_deg - start_deg) * (i as f64) / (arc_segs as f64)).to_radians();
        pts.push(Vec3::new(center.x + rx * t.cos(), center.y, center.z + rz * t.sin()));
    }
    make_tube(&pts, tube_r, ring_segs, false, op_id)
}

/// Extrude a 2D simple polygon along Z from z0 to z1.
pub fn make_extrude_2d(pts_2d: &[(f64, f64)], z0: f64, z1: f64, op_id: u32) -> Result<PolyMesh, String> {
    if pts_2d.len() < 3 {
        return Err("extrude_2d requires at least 3 2D points".into());
    }
    if !z0.is_finite() || !z1.is_finite() || (z1 - z0).abs() <= 1e-9 {
        return Err(format!("extrude_2d requires |z1 - z0| > 0 (got z0={z0}, z1={z1})"));
    }
    // Ensure CCW winding in XY
    let mut area2 = 0.0;
    let n = pts_2d.len();
    for i in 0..n {
        let (x0, y0) = pts_2d[i];
        let (x1, y1) = pts_2d[(i + 1) % n];
        area2 += x0 * y1 - x1 * y0;
    }
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return Err("extrude_2d requires non-degenerate 2D polygon with positive area".into());
    }
    let pts: Vec<(f64, f64)> = if area2 < 0.0 {
        pts_2d.iter().rev().copied().collect()
    } else {
        pts_2d.to_vec()
    };

    let mut m = PolyMesh::new();
    let mut bot = Vec::with_capacity(n);
    let mut top = Vec::with_capacity(n);
    for &(x, y) in &pts {
        bot.push(m.add_vert(Vec3::new(x, y, z0)));
        top.push(m.add_vert(Vec3::new(x, y, z1)));
    }
    for i in 0..n {
        let j = (i + 1) % n;
        m.add_face(smallvec![bot[i], bot[j], top[j], top[i]], op_id, Some("side"));
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = bot.iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = top.iter().copied().collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    let (z_lo, z_hi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
    crate::curves::tag_extrude_2d_loop_surfaces(&mut m, &pts, 0, z_lo, z_hi);
    for fi in n..m.faces.len() {
        let fnrm = m.face_normal(fi);
        if fnrm.len_sq() > 0.5 {
            let p0 = m.verts[m.faces[fi].verts[0]];
            let sid = m.add_surface(AnalyticSurface::plane(p0, fnrm));
            m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
    Ok(m)
}

/// Hollow cylinder / pipe aligned with Z, centered at origin (`z in [-h/2, +h/2]`).
/// Exact genus=1 manifold topology with zero booleans required.
pub fn make_pipe(r_out: f64, r_in: f64, height: f64, segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    make_pipe_with_max_segs(r_out, r_in, height, segs, 128, op_id)
}

/// Hollow cylinder / pipe with an explicit upper segment cap (#880).
pub fn make_pipe_with_max_segs(
    r_out: f64,
    r_in: f64,
    height: f64,
    segs: usize,
    max_segs: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if r_out <= 1e-6 || r_in <= 1e-6 || r_in >= r_out - 1e-6 {
        return Err(format!("pipe requires 0 < r_in ({r_in}) < r_out ({r_out})"));
    }
    if height <= 1e-6 {
        return Err("pipe height must be positive".into());
    }
    let segs = segs.clamp(3, max_segs.clamp(3, MAX_CHORD_SEGS));
    let hz = height * 0.5;
    let mut m = PolyMesh::new();
    let mut ob = Vec::with_capacity(segs);
    let mut ot = Vec::with_capacity(segs);
    let mut ib = Vec::with_capacity(segs);
    let mut it = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = 2.0 * PI * (i as f64) / (segs as f64);
        let (s, c) = a.sin_cos();
        ob.push(m.add_vert(Vec3::new(r_out * c, r_out * s, -hz)));
        ot.push(m.add_vert(Vec3::new(r_out * c, r_out * s, hz)));
        ib.push(m.add_vert(Vec3::new(r_in * c, r_in * s, -hz)));
        it.push(m.add_vert(Vec3::new(r_in * c, r_in * s, hz)));
    }
    let s_top = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, hz), Vec3::Z));
    let s_bot = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, -hz), -Vec3::Z));
    let (outer_sr, inner_sr) = if segs >= MIN_ANALYTIC_CURVED_SEGS {
        let so = m.add_surface(AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, r_out));
        let si = m.add_surface(AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, r_in));
        (Some(SurfaceRef::new(so, true)), Some(SurfaceRef::new(si, false)))
    } else {
        (None, None)
    };
    for i in 0..segs {
        let j = (i + 1) % segs;
        // Outer wall (outward normal)
        let fo = m.add_face(smallvec![ob[i], ob[j], ot[j], ot[i]], op_id, Some("side"));
        if let Some(sr) = outer_sr {
            m.faces[fo].surface = Some(sr);
        } else {
            let n = m.face_normal(fo);
            if n.len_sq() > 0.5 {
                let sid = m.add_surface(AnalyticSurface::plane(m.verts[ob[i]], n));
                m.faces[fo].surface = Some(SurfaceRef::new(sid, true));
            }
        }
        // Inner bore (inward normal toward Z axis)
        let fi = m.add_face(smallvec![ib[j], ib[i], it[i], it[j]], op_id, Some("bore"));
        if let Some(sr) = inner_sr {
            m.faces[fi].surface = Some(sr);
        } else {
            let n = m.face_normal(fi);
            if n.len_sq() > 0.5 {
                let sid = m.add_surface(AnalyticSurface::plane(m.verts[ib[j]], n));
                m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
            }
        }
        // Top annulus (+Z normal)
        let ft = m.add_face(smallvec![ot[i], ot[j], it[j], it[i]], op_id, Some("top"));
        m.faces[ft].surface = Some(SurfaceRef::new(s_top, true));
        // Bottom annulus (-Z normal)
        let fb = m.add_face(smallvec![ob[j], ob[i], ib[i], ib[j]], op_id, Some("bottom"));
        m.faces[fb].surface = Some(SurfaceRef::new(s_bot, true));
    }
    m.ensure_outward_winding();
    Ok(m)
}

fn normalize_ccw_2d(pts_raw: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, String> {
    if pts_raw.len() < 3 {
        return Err("loft profile requires at least 3 2D points".into());
    }
    for &(x, y) in pts_raw {
        if !x.is_finite() || !y.is_finite() {
            return Err("loft profile contains non-finite coordinates".into());
        }
    }
    // Ensure CCW winding while keeping pts_raw[0] at index 0
    let mut area2 = 0.0;
    let m = pts_raw.len();
    for i in 0..m {
        let (x0, y0) = pts_raw[i];
        let (x1, y1) = pts_raw[(i + 1) % m];
        area2 += x0 * y1 - x1 * y0;
    }
    let pts: Vec<(f64, f64)> = if area2 < 0.0 {
        let mut rev: Vec<(f64, f64)> = pts_raw.iter().rev().copied().collect();
        rev.rotate_right(1);
        rev
    } else {
        pts_raw.to_vec()
    };
    let mut total = 0.0f64;
    for i in 0..m {
        let a = pts[i];
        let b = pts[(i + 1) % m];
        total += (b.0 - a.0).hypot(b.1 - a.1);
    }
    if total < 1e-9 {
        return Err("loft profile has zero perimeter".into());
    }
    Ok(pts)
}

/// Resample a closed 2D CCW polygon to `n` vertices. When `pts_raw.len() <= n`, preserves every
/// original corner vertex exactly by subdividing edges proportionally to length; otherwise
/// resamples uniformly by perimeter arc-length.
fn resample_closed_2d(pts_raw: &[(f64, f64)], n: usize) -> Result<Vec<(f64, f64)>, String> {
    let pts = normalize_ccw_2d(pts_raw)?;
    let m = pts.len();
    if m == n {
        return Ok(pts);
    }
    let seg_lens: Vec<f64> = (0..m)
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % m];
            (b.0 - a.0).hypot(b.1 - a.1)
        })
        .collect();
    if m < n {
        let mut counts = vec![1usize; m];
        for _ in m..n {
            let mut best_i = 0usize;
            let mut best_step = -1.0f64;
            for i in 0..m {
                let step = seg_lens[i] / (counts[i] as f64);
                if step > best_step {
                    best_step = step;
                    best_i = i;
                }
            }
            counts[best_i] += 1;
        }
        let mut sampled = Vec::with_capacity(n);
        for i in 0..m {
            let a = pts[i];
            let b = pts[(i + 1) % m];
            let c = counts[i];
            for k in 0..c {
                let t = (k as f64) / (c as f64);
                sampled.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
            }
        }
        return Ok(sampled);
    }
    let total: f64 = seg_lens.iter().sum();
    let mut cum = Vec::with_capacity(m + 1);
    let mut acc = 0.0f64;
    cum.push(acc);
    for &len in &seg_lens {
        acc += len;
        cum.push(acc);
    }
    let mut sampled = Vec::with_capacity(n);
    let mut seg = 0usize;
    for k in 0..n {
        let target = total * (k as f64) / (n as f64);
        while seg + 1 < m && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 { (target - s0) / (s1 - s0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % m];
        sampled.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
    }
    Ok(sampled)
}

/// Cyclically rotate `curr` to minimize centered squared correspondence distance to `prev`.
/// Translation-invariant and twist-free on arbitrary concave, C-shaped, or pleated profiles.
fn align_ring_to_prev(prev: &[(f64, f64)], curr: &mut [(f64, f64)]) {
    let n = prev.len();
    if n == 0 || curr.len() != n {
        return;
    }
    let inv_n = 1.0 / (n as f64);
    let (mut px, mut py) = (0.0, 0.0);
    let (mut cx, mut cy) = (0.0, 0.0);
    for i in 0..n {
        px += prev[i].0;
        py += prev[i].1;
        cx += curr[i].0;
        cy += curr[i].1;
    }
    px *= inv_n;
    py *= inv_n;
    cx *= inv_n;
    cy *= inv_n;

    let mut best_shift = 0usize;
    let mut best_cost = f64::INFINITY;
    for shift in 0..n {
        let mut cost = 0.0;
        for (i, &(prev_x, prev_y)) in prev.iter().enumerate().take(n) {
            let j = (i + shift) % n;
            let dx = (curr[j].0 - cx) - (prev_x - px);
            let dy = (curr[j].1 - cy) - (prev_y - py);
            cost += dx * dx + dy * dy;
            if cost >= best_cost {
                break;
            }
        }
        if cost < best_cost - 1e-12 {
            best_cost = cost;
            best_shift = shift;
        }
    }
    curr.rotate_left(best_shift);
}

/// Axial interpolation mode between loft cross-section stations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoftInterp {
    /// Piecewise-linear facets directly between station rings (default).
    #[default]
    Linear,
    /// Shape-preserving Fritsch-Carlson monotone piecewise cubic Hermite interpolation (C1, zero overshoot).
    Pchip,
    /// Natural cubic spline interpolation (C2 continuous across stations).
    Spline,
}

impl LoftInterp {
    /// Parse a loft interpolation mode name (`linear`, `pchip`, `spline`/`cubic`).
    ///
    /// # Errors
    /// Returns an error string on unrecognized names.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "linear" | "none" => Ok(Self::Linear),
            "pchip" | "hermite" | "monotone" => Ok(Self::Pchip),
            "spline" | "cubic" | "natural" => Ok(Self::Spline),
            other => Err(format!(
                "unknown loft interp '{other}' (expected \"linear\", \"pchip\", or \"spline\")"
            )),
        }
    }
}

/// Watertight loft interpolating arbitrary 2D cross-section polygons across elevations `(z, poly_2d)`.
pub fn make_loft(sections: &[(f64, Vec<(f64, f64)>)], segs: usize, op_id: u32) -> Result<PolyMesh, String> {
    make_loft_ext(sections, segs, 0.0, true, op_id)
}

/// Extended watertight loft supporting concave-safe cyclic ring alignment (`align`) and
/// open-ended thin-walled hollow shells (`thickness > 0`, ideal for draped mantles, skirts,
/// sleeves, collars, and curved architectural drums without booleans).
pub fn make_loft_ext(
    sections: &[(f64, Vec<(f64, f64)>)],
    segs: usize,
    thickness: f64,
    align: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_loft_interp(sections, segs, thickness, align, LoftInterp::Linear, 1, op_id)
}

/// Watertight loft with optional smooth axial interpolation (`LoftInterp::Pchip` or `LoftInterp::Spline`)
/// resampling `steps` subdivisions per span between station elevations.
pub fn make_loft_interp(
    sections: &[(f64, Vec<(f64, f64)>)],
    segs: usize,
    thickness: f64,
    align: bool,
    interp: LoftInterp,
    steps: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if sections.len() < 2 {
        return Err("loft requires at least 2 (z, profile) sections".into());
    }
    if !thickness.is_finite() || thickness < 0.0 {
        return Err(format!("loft thickness must be finite and >= 0 (got {thickness})"));
    }
    for (z, _) in sections {
        if !z.is_finite() {
            return Err("loft section z elevation must be finite".into());
        }
    }
    let mut ordered = sections.to_vec();
    ordered.sort_shared_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(pair) = ordered.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(format!(
            "loft requires distinct section elevations (z={} is repeated)",
            pair[0].0
        ));
    }

    let k0 = ordered[0].1.len();
    let all_same_k = k0 >= 3 && ordered.iter().all(|(_, p)| p.len() == k0);
    if segs == 0 && !all_same_k {
        return Err(
            "loft exact=true requires all cross-section profiles to have the same vertex count"
                .into(),
        );
    }
    // Equal-size rings already have a one-to-one correspondence. Resampling
    // them rounds off corners and introduces slivers for subsequent bevels.
    let segs = if all_same_k {
        k0
    } else {
        segs.clamp(8, 128)
    };

    let mut rings_2d: Vec<(f64, Vec<(f64, f64)>)> = Vec::with_capacity(ordered.len());
    for (z, prof) in &ordered {
        let mut resampled = if all_same_k {
            normalize_ccw_2d(prof)?
        } else {
            resample_closed_2d(prof, segs)?
        };
        if align {
            if let Some((_, prev)) = rings_2d.last() {
                align_ring_to_prev(prev, &mut resampled);
            }
        }
        rings_2d.push((*z, resampled));
    }

    if interp != LoftInterp::Linear && rings_2d.len() >= 2 {
        let sub = steps.clamp(1, 64);
        if sub > 1 {
            rings_2d = interpolate_loft_rings(&rings_2d, interp, sub);
        }
    }

    if thickness > 1e-9 {
        let n_rings = rings_2d.len();
        let outer_pts: Vec<Vec<Vec3>> = rings_2d
            .iter()
            .map(|(z, ring)| ring.iter().map(|&(x, y)| Vec3::new(x, y, *z)).collect())
            .collect();

        // Accumulate smooth outward vertex normals from all incident outer quads
        let mut normals = vec![vec![Vec3::ZERO; segs]; n_rings];
        for s in 0..(n_rings - 1) {
            for i in 0..segs {
                let j = (i + 1) % segs;
                let p00 = outer_pts[s][i];
                let p01 = outer_pts[s][j];
                let p11 = outer_pts[s + 1][j];
                let p10 = outer_pts[s + 1][i];
                let n_tri1 = (p01 - p00).cross(p11 - p00);
                let n_tri2 = (p11 - p00).cross(p10 - p00);
                let qn = n_tri1 + n_tri2;
                if qn.len_sq() > 1e-24 {
                    normals[s][i] += qn;
                    normals[s][j] += qn;
                    normals[s + 1][j] += qn;
                    normals[s + 1][i] += qn;
                }
            }
        }

        let mut m = PolyMesh::new();
        let mut outer_idx = Vec::with_capacity(n_rings);
        let mut inner_idx = Vec::with_capacity(n_rings);
        for s in 0..n_rings {
            let (mut cx, mut cy) = (0.0, 0.0);
            for p in &outer_pts[s] {
                cx += p.x;
                cy += p.y;
            }
            cx /= segs as f64;
            cy /= segs as f64;
            let mut o_ring = Vec::with_capacity(segs);
            let mut i_ring = Vec::with_capacity(segs);
            for i in 0..segs {
                let p = outer_pts[s][i];
                let mut n = normals[s][i];
                if n.len_sq() <= 1e-24 {
                    n = Vec3::new(p.x - cx, p.y - cy, 0.0);
                }
                let unit_n = if n.len_sq() > 1e-24 { n.normalized() } else { Vec3::X };
                o_ring.push(m.add_vert(p));
                i_ring.push(m.add_vert(p - unit_n * thickness));
            }
            outer_idx.push(o_ring);
            inner_idx.push(i_ring);
        }

        for s in 0..(n_rings - 1) {
            for i in 0..segs {
                let j = (i + 1) % segs;
                m.add_face(
                    smallvec![outer_idx[s][i], outer_idx[s][j], outer_idx[s + 1][j], outer_idx[s + 1][i]],
                    op_id,
                    Some("loft"),
                );
                m.add_face(
                    smallvec![inner_idx[s][i], inner_idx[s + 1][i], inner_idx[s + 1][j], inner_idx[s][j]],
                    op_id,
                    Some("inner"),
                );
            }
        }
        let last = n_rings - 1;
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(
                smallvec![outer_idx[0][i], inner_idx[0][i], inner_idx[0][j], outer_idx[0][j]],
                op_id,
                Some("bottom"),
            );
            m.add_face(
                smallvec![outer_idx[last][i], outer_idx[last][j], inner_idx[last][j], inner_idx[last][i]],
                op_id,
                Some("top"),
            );
        }
        m.ensure_outward_winding();
        tag_sweep_or_loft_planar_surfaces(&mut m);
        return Ok(m);
    }

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(rings_2d.len());
    for (z, resampled) in &rings_2d {
        let mut ring = Vec::with_capacity(segs);
        for &(x, y) in resampled {
            ring.push(m.add_vert(Vec3::new(x, y, *z)));
        }
        rings.push(ring);
    }
    for s in 0..(rings.len() - 1) {
        for i in 0..segs {
            let j = (i + 1) % segs;
            m.add_face(
                smallvec![rings[s][i], rings[s][j], rings[s + 1][j], rings[s + 1][i]],
                op_id,
                Some("loft"),
            );
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings
        .last()
        .expect("loft produces at least two rings")
        .iter()
        .copied()
        .collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    tag_sweep_or_loft_planar_surfaces(&mut m);
    Ok(m)
}

/// Compute Fritsch-Carlson monotone piecewise cubic Hermite slopes `m[i]` for non-uniform knots `x[i]`.
fn pchip_slopes(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut d = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let hi = xs[i + 1] - xs[i];
        h.push(hi);
        d.push((ys[i + 1] - ys[i]) / hi);
    }
    if n == 2 {
        return vec![d[0], d[0]];
    }
    let mut m = vec![0.0; n];
    for i in 1..(n - 1) {
        if d[i - 1] * d[i] > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
        }
    }
    let end_slope = |h0: f64, h1: f64, d0: f64, d1: f64| -> f64 {
        let mut s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
        if s * d0 <= 0.0 {
            s = 0.0;
        } else if d0 * d1 <= 0.0 && s.abs() > 3.0 * d0.abs() {
            s = 3.0 * d0;
        }
        s
    };
    m[0] = end_slope(h[0], h[1], d[0], d[1]);
    m[n - 1] = end_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
    m
}

/// Compute natural cubic spline second derivatives `c[i]` (with `c[0] = c[n-1] = 0`) for knots `xs`.
fn natural_cubic_second_derivs(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    if n <= 2 {
        return vec![0.0; n];
    }
    let mut h = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        h.push(xs[i + 1] - xs[i]);
    }
    let m = n - 2;
    let mut diag = vec![0.0; m];
    let mut upper = vec![0.0; m];
    let mut lower = vec![0.0; m];
    let mut rhs = vec![0.0; m];
    for i in 0..m {
        let k = i + 1;
        lower[i] = h[k - 1];
        diag[i] = 2.0 * (h[k - 1] + h[k]);
        upper[i] = h[k];
        rhs[i] = 6.0 * ((ys[k + 1] - ys[k]) / h[k] - (ys[k] - ys[k - 1]) / h[k - 1]);
    }
    // Thomas algorithm for diagonally dominant tridiagonal system
    for i in 1..m {
        let f = lower[i] / diag[i - 1];
        diag[i] -= f * upper[i - 1];
        rhs[i] -= f * rhs[i - 1];
    }
    let mut c = vec![0.0; n];
    c[n - 2] = rhs[m - 1] / diag[m - 1];
    for i in (0..(m - 1)).rev() {
        c[i + 1] = (rhs[i] - upper[i] * c[i + 2]) / diag[i];
    }
    c
}

fn eval_hermite(y0: f64, y1: f64, m0: f64, m1: f64, h: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
}

fn eval_cubic_spline(y0: f64, y1: f64, c0: f64, c1: f64, h: f64, t: f64) -> f64 {
    let a = 1.0 - t;
    let b = t;
    a * y0 + b * y1 + ((a * a * a - a) * c0 + (b * b * b - b) * c1) * (h * h) / 6.0
}

fn interpolate_loft_rings(
    stations: &[(f64, Vec<(f64, f64)>)],
    interp: LoftInterp,
    steps: usize,
) -> Vec<(f64, Vec<(f64, f64)>)> {
    let m = stations.len();
    let segs = stations[0].1.len();
    let zs: Vec<f64> = stations.iter().map(|(z, _)| *z).collect();

    // Precompute per-vertex X and Y spline coefficients across all stations.
    let mut x_vals = vec![0.0; m];
    let mut y_vals = vec![0.0; m];
    let mut x_coeff: Vec<Vec<f64>> = Vec::with_capacity(segs);
    let mut y_coeff: Vec<Vec<f64>> = Vec::with_capacity(segs);
    for vi in 0..segs {
        for (si, (_, ring)) in stations.iter().enumerate() {
            x_vals[si] = ring[vi].0;
            y_vals[si] = ring[vi].1;
        }
        match interp {
            LoftInterp::Pchip => {
                x_coeff.push(pchip_slopes(&zs, &x_vals));
                y_coeff.push(pchip_slopes(&zs, &y_vals));
            }
            LoftInterp::Spline => {
                x_coeff.push(natural_cubic_second_derivs(&zs, &x_vals));
                y_coeff.push(natural_cubic_second_derivs(&zs, &y_vals));
            }
            LoftInterp::Linear => {}
        }
    }

    let mut out = Vec::with_capacity((m - 1) * steps + 1);
    for s in 0..(m - 1) {
        out.push(stations[s].clone());
        let z0 = zs[s];
        let z1 = zs[s + 1];
        let h = z1 - z0;
        for step in 1..steps {
            let t = (step as f64) / (steps as f64);
            let z = z0 + t * h;
            let mut ring = Vec::with_capacity(segs);
            for vi in 0..segs {
                let (x0, y0) = stations[s].1[vi];
                let (x1, y1) = stations[s + 1].1[vi];
                let (x, y) = match interp {
                    LoftInterp::Pchip => (
                        eval_hermite(x0, x1, x_coeff[vi][s], x_coeff[vi][s + 1], h, t),
                        eval_hermite(y0, y1, y_coeff[vi][s], y_coeff[vi][s + 1], h, t),
                    ),
                    LoftInterp::Spline => (
                        eval_cubic_spline(x0, x1, x_coeff[vi][s], x_coeff[vi][s + 1], h, t),
                        eval_cubic_spline(y0, y1, y_coeff[vi][s], y_coeff[vi][s + 1], h, t),
                    ),
                    LoftInterp::Linear => (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t),
                };
                ring.push((x, y));
            }
            // Guard against cubic overshoot collapsing or inverting a ring.
            let area2: f64 = (0..segs)
                .map(|i| {
                    let (ax, ay) = ring[i];
                    let (bx, by) = ring[(i + 1) % segs];
                    ax * by - bx * ay
                })
                .sum();
            if !area2.is_finite() || area2 <= 1e-12 {
                ring.clear();
                for vi in 0..segs {
                    let (x0, y0) = stations[s].1[vi];
                    let (x1, y1) = stations[s + 1].1[vi];
                    ring.push((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t));
                }
            }
            out.push((z, ring));
        }
    }
    out.push(stations[m - 1].clone());
    out
}

/// Watertight thickened 3D parametric surface sheet built from a `rows x cols` grid of 3D points.
/// When `wrap_u == false`, emits an open-edged curved cloth/panel/cape/canopy patch (genus 0)
/// sealed cleanly along all four rims. When `wrap_u == true`, wraps seamlessly around the U
/// columns to form a draped 3D mantle/poncho/skirt (genus 1) with arbitrary non-planar rims.
pub fn make_sheet(
    grid: &[Vec<Vec3>],
    thickness: f64,
    wrap_u: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let rows = grid.len();
    if rows < 2 {
        return Err("sheet requires at least 2 rows of 3D points".into());
    }
    let cols = grid[0].len();
    let min_cols = if wrap_u { 3 } else { 2 };
    if cols < min_cols {
        return Err(format!("sheet requires at least {min_cols} columns per row (got {cols})"));
    }
    if rows * cols > 65_536 {
        return Err(format!("sheet grid too large ({rows}x{cols} > 65536 vertices)"));
    }
    for (r, row) in grid.iter().enumerate() {
        if row.len() != cols {
            return Err(format!(
                "sheet row {r} has {} points, expected uniform {cols}",
                row.len()
            ));
        }
        for p in row {
            if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                return Err("sheet grid contains non-finite coordinates".into());
            }
        }
    }
    if !thickness.is_finite() || thickness <= 1e-6 {
        return Err(format!("sheet thickness must be finite and > 0 (got {thickness})"));
    }

    let n_u = if wrap_u { cols } else { cols - 1 };
    let mut normals = vec![vec![Vec3::ZERO; cols]; rows];
    for r in 0..(rows - 1) {
        for c in 0..n_u {
            let cn = (c + 1) % cols;
            let p00 = grid[r][c];
            let p01 = grid[r][cn];
            let p11 = grid[r + 1][cn];
            let p10 = grid[r + 1][c];
            let qn = (p01 - p00).cross(p11 - p00) + (p11 - p00).cross(p10 - p00);
            if qn.len_sq() > 1e-24 {
                normals[r][c] += qn;
                normals[r][cn] += qn;
                normals[r + 1][cn] += qn;
                normals[r + 1][c] += qn;
            }
        }
    }

    let mut any_valid_n = Vec3::Z;
    'find_valid: for row in normals.iter().take(rows) {
        for n in row.iter().take(cols) {
            if n.len_sq() > 1e-24 {
                any_valid_n = n.normalized();
                break 'find_valid;
            }
        }
    }

    let half_t = 0.5 * thickness;
    let mut m = PolyMesh::new();
    let mut front = vec![vec![0usize; cols]; rows];
    let mut back = vec![vec![0usize; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            let n = if normals[r][c].len_sq() > 1e-24 {
                normals[r][c].normalized()
            } else {
                let mut fb = Vec3::ZERO;
                for (dr, dc) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr >= 0 && nr < rows as isize && nc >= 0 && nc < cols as isize {
                        let cand = normals[nr as usize][nc as usize];
                        if cand.len_sq() > 1e-24 {
                            fb += cand.normalized();
                        }
                    }
                }
                if fb.len_sq() > 1e-24 { fb.normalized() } else { any_valid_n }
            };
            let p = grid[r][c];
            front[r][c] = m.add_vert(p + n * half_t);
            back[r][c] = m.add_vert(p - n * half_t);
        }
    }

    for r in 0..(rows - 1) {
        for c in 0..n_u {
            let cn = (c + 1) % cols;
            m.add_face(
                smallvec![front[r][c], front[r][cn], front[r + 1][cn], front[r + 1][c]],
                op_id,
                Some("front"),
            );
            m.add_face(
                smallvec![back[r][c], back[r + 1][c], back[r + 1][cn], back[r][cn]],
                op_id,
                Some("back"),
            );
        }
    }

    let last_r = rows - 1;
    for c in 0..n_u {
        let cn = (c + 1) % cols;
        m.add_face(
            smallvec![front[0][c], back[0][c], back[0][cn], front[0][cn]],
            op_id,
            Some("rim"),
        );
        m.add_face(
            smallvec![front[last_r][c], front[last_r][cn], back[last_r][cn], back[last_r][c]],
            op_id,
            Some("rim"),
        );
    }

    if !wrap_u {
        let last_c = cols - 1;
        for r in 0..(rows - 1) {
            m.add_face(
                smallvec![front[r][0], front[r + 1][0], back[r + 1][0], back[r][0]],
                op_id,
                Some("rim"),
            );
            m.add_face(
                smallvec![front[r][last_c], back[r][last_c], back[r + 1][last_c], front[r + 1][last_c]],
                op_id,
                Some("rim"),
            );
        }
    }

    // Collapse degenerate grid edges (e.g. triangular sheets passed as `[[p, q], [r, r]]`) so no
    // zero-area rim sliver or duplicate apex vertices are left behind (#832).
    let has_degenerate_edge = (0..rows).any(|r| {
        (0..n_u).any(|c| (grid[r][c] - grid[r][(c + 1) % cols]).len_sq() < 1e-24)
    }) || (0..(rows - 1)).any(|r| {
        (0..cols).any(|c| (grid[r][c] - grid[r + 1][c]).len_sq() < 1e-24)
    });
    if has_degenerate_edge {
        m.weld_and_clean((thickness * 1e-6).min(1e-9));
    }

    m.ensure_outward_winding();
    Ok(m)
}

/// Rings per pitch that `make_thread` keeps for the trapezoid profile.
pub const THREAD_RINGS_PER_PITCH: usize = 8;
/// Upper bound on thread rings (256 turns at full resolution; 2048 x 96 segs < 200k verts).
pub const THREAD_MAX_RINGS: usize = 2048;

/// Number of z rings `make_thread` uses: 8 per pitch, at least 8, at most `THREAD_MAX_RINGS`.
pub fn thread_ring_count(turns: f64) -> usize {
    ((turns * THREAD_RINGS_PER_PITCH as f64).ceil() as usize).clamp(8, THREAD_MAX_RINGS)
}

/// Watertight 3D-printable helical screw thread shaft aligned with Z (z in [0, pitch * turns]).
/// Uses smooth trapezoidal V-thread radial displacement with clean entry/exit runout tapers.
pub fn make_thread(
    r_minor: f64,
    r_major: f64,
    pitch: f64,
    turns: f64,
    segs_per_turn: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !r_minor.is_finite()
        || !r_major.is_finite()
        || r_minor <= 1e-5
        || r_major <= r_minor + 1e-5
    {
        return Err("thread requires finite 0 < r_minor < r_major".into());
    }
    if !pitch.is_finite() || !turns.is_finite() || pitch <= 1e-5 || turns <= 0.25 {
        return Err("thread requires finite pitch > 0 and turns > 0.25".into());
    }
    if !(pitch * turns).is_finite() || pitch * turns > 1e9 || r_major > 1e9 {
        return Err("thread dimensions exceed finite geometric bounds".into());
    }
    let segs = segs_per_turn.clamp(12, 96);
    let height = pitch * turns;
    // Keep 8 rings per pitch for any length (the old cap of 128 rings aliased the helix past 16 turns).
    let n_rings = thread_ring_count(turns);
    let depth = r_major - r_minor;

    let mut m = PolyMesh::new();
    let mut rings = Vec::with_capacity(n_rings + 1);
    for ir in 0..=n_rings {
        let u = (ir as f64) / (n_rings as f64);
        let z = u * height;
        // Smooth entry/exit thread fade over first & last 0.35 pitch so end caps stay exact circles
        let fade_lo = (z / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade_hi = ((height - z) / (0.35 * pitch)).clamp(0.0, 1.0);
        let fade = fade_lo.min(fade_hi);

        let mut ring = Vec::with_capacity(segs);
        for j in 0..segs {
            let frac = (j as f64) / (segs as f64);
            let a = 2.0 * PI * frac;
            let phase = ((z / pitch) - frac).rem_euclid(1.0);
            // Crisp ISO-style trapezoidal thread profile: root flat -> flank -> crest flat -> flank
            let wave = if phase < 0.12 {
                0.0
            } else if phase < 0.44 {
                (phase - 0.12) / 0.32
            } else if phase < 0.56 {
                1.0
            } else if phase < 0.88 {
                1.0 - (phase - 0.56) / 0.32
            } else {
                0.0
            };
            let r = r_minor + depth * wave * fade;
            let (s, c) = a.sin_cos();
            ring.push(m.add_vert(Vec3::new(r * c, r * s, z)));
        }
        rings.push(ring);
    }

    for ir in 0..n_rings {
        for j in 0..segs {
            let nj = (j + 1) % segs;
            m.add_face(
                smallvec![rings[ir][j], rings[ir][nj], rings[ir + 1][nj], rings[ir + 1][j]],
                op_id,
                Some("thread"),
            );
        }
    }
    let bot_rev: smallvec::SmallVec<[usize; 4]> = rings[0].iter().rev().copied().collect();
    m.add_face(bot_rev, op_id, Some("bottom"));
    let top_f: smallvec::SmallVec<[usize; 4]> = rings
        .last()
        .expect("loft produces at least two rings")
        .iter()
        .copied()
        .collect();
    m.add_face(top_f, op_id, Some("top"));
    m.ensure_outward_winding();
    Ok(m)
}

/// Sweep an arbitrary closed 2D cross-section polygon along a 3D polyline using twist-free
/// parallel transport frames and miter joints (ideal for I-beams, channels, gaskets, rails, handles).
pub fn make_sweep(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_sweep_with_up(profile_2d, path, closed, None, op_id)
}

/// Watertight 3D rail sweep with an optional fixed reference `up` direction.
///
/// When `up` is `None`, the cross-section follows the path by parallel transport.
/// When `up` is `Some(dir)`, at every point the cross-section's second (`Y`) axis stays in the
/// plane spanned by the path tangent and `dir` (and its first `X` axis stays perpendicular to
/// `dir`), keeping handrails, fascias, and ramp kerbs upright on paths that turn and climb.
pub fn make_sweep_with_up(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    closed: bool,
    up: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires a 2D profile with at least 3 points".into());
    }
    if path.len() < 2 {
        return Err("sweep requires a 3D path with at least 2 points".into());
    }
    if profile_2d
        .iter()
        .any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err("sweep profile contains non-finite coordinates".into());
    }
    if path.iter().any(|p| !p.is_finite()) {
        return Err("sweep path contains non-finite coordinates".into());
    }
    // Ensure CCW profile in 2D
    let mut area2 = 0.0;
    let np = profile_2d.len();
    for i in 0..np {
        let (x0, y0) = profile_2d[i];
        let (x1, y1) = profile_2d[(i + 1) % np];
        area2 += x0 * y1 - x1 * y0;
    }
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return Err("sweep requires a non-degenerate 2D profile with non-zero area".into());
    }
    let prof: Vec<(f64, f64)> = if area2 < 0.0 {
        profile_2d.iter().rev().copied().collect()
    } else {
        profile_2d.to_vec()
    };

    let n = path.len();
    let mut m = PolyMesh::new();
    let rings = add_sweep_rings(&mut m, path, closed, Vec3::Z, up, "sweep", &|_| prof.clone())?;

    let seg_count = if closed { n } else { n - 1 };
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        for j in 0..np {
            let nj = (j + 1) % np;
            m.add_face(
                smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                op_id,
                Some("sweep"),
            );
        }
    }
    if !closed {
        let start_cap: smallvec::SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
        m.add_face(start_cap, op_id, Some("cap_start"));
        let end_cap: smallvec::SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
        m.add_face(end_cap, op_id, Some("cap_end"));
    }
    m.ensure_outward_winding();
    tag_sweep_or_loft_planar_surfaces(&mut m);
    Ok(m)
}

/// Watertight 3D extruded block-stroke typography centered in XY, resting on z in [0, depth].
/// Supports A-Z, 0-9, '-', '.', '_', ':' and spaces for embossed/debossed CAD labels.
pub fn make_text_3d(text: &str, height: f64, depth: f64, op_id: u32) -> Result<PolyMesh, String> {
    if text.trim().is_empty() {
        return Err("text3d requires non-empty text".into());
    }
    if text.chars().count() > 64 {
        return Err("text3d exceeds maximum of 64 characters".into());
    }
    if !height.is_finite() || !depth.is_finite() || height <= 1e-5 || depth <= 1e-5 {
        return Err("text3d height and depth must be positive".into());
    }
    let glyph = |ch: char| -> [u8; 7] {
        match ch.to_ascii_uppercase() {
            'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
            'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
            'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
            'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
            'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
            'G' => [0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
            'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
            'I' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111],
            'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
            'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
            'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
            'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
            'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
            'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
            'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
            'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
            'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
            'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
            'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
            'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
            'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
            'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
            'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
            'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
            '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
            '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
            '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
            '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
            '4' => [0b10010, 0b10010, 0b10010, 0b11111, 0b00010, 0b00010, 0b00010],
            '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
            '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
            '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
            '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
            '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
            '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
            '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
            '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
            ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
            _ => [0; 7],
        }
    };

    let chars: Vec<char> = text.chars().collect();
    // A character outside the built-in 5x7 font would render as a blank cell: refuse it by name
    // instead of silently dropping part of the text.
    let mut unsupported: Vec<char> = Vec::new();
    for &ch in &chars {
        if ch != ' ' && glyph(ch) == [0; 7] && !unsupported.contains(&ch) {
            unsupported.push(ch);
        }
    }
    if !unsupported.is_empty() {
        let list: Vec<String> = unsupported
            .iter()
            .map(|c| {
                if c.is_control() {
                    format!("'{}'", c.escape_default())
                } else {
                    format!("'{c}'")
                }
            })
            .collect();
        return Err(format!(
            "text3d: unsupported character(s) {} (the built-in font has A-Z, 0-9, space and - . _ : only)",
            list.join(" ")
        ));
    }
    let cell = height / 7.0;
    let pitch_x = cell * 6.0;
    let total_w = (chars.len() as f64) * pitch_x - cell;
    let x_off = -0.5 * total_w;
    let y_off = -0.5 * height;

    // Emit merged horizontal pixel runs as disjoint watertight bars with a 4% inter-row gap
    // so adjacent rows never share non-manifold edges.
    let mut out = PolyMesh::new();
    let gap = cell * 0.04;
    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph(ch);
        let gx = x_off + (ci as f64) * pitch_x;
        for (ry, &bits) in rows.iter().enumerate() {
            let mut col = 0usize;
            while col < 5 {
                if (bits >> (4 - col)) & 1 == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < 5 && ((bits >> (4 - col)) & 1) != 0 {
                    col += 1;
                }
                let run_w = ((col - start) as f64) * cell - gap;
                let bar_h = cell - gap;
                let cx = gx + ((start as f64) + 0.5 * ((col - start) as f64)) * cell;
                let cy = y_off + ((6 - ry) as f64 + 0.5) * cell;
                let mut bar = make_box(run_w, bar_h, depth, op_id);
                bar.translate(Vec3::new(cx, cy, depth * 0.5));
                out.append_mesh(&bar);
            }
        }
    }
    if out.faces.is_empty() {
        return Err("text3d produced no visible glyphs".into());
    }
    out.tag_all_faces("text");
    Ok(out)
}

/// Watertight involute-approximated metric spur gear aligned with Z, centered at origin
/// (`z in [-height/2, +height/2]`), with tooth 0 centered on the +X axis (angle 0).
///
/// Two meshing gears of the same `module` with tooth counts `z1` and `z2` placed at center
/// distance `module * (z1 + z2) / 2` (with gear 2 rotated by `180 / z2` deg for even `z2`)
/// mesh cleanly with positive clearance.
pub fn make_gear(
    teeth: usize,
    module: f64,
    height: f64,
    pressure_angle_deg: f64,
    bore: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !(4..=200).contains(&teeth) {
        return Err(format!("gear: teeth must be in 4..=200 (got {teeth})"));
    }
    if !module.is_finite() || module <= 1e-6 {
        return Err(format!("gear: module must be finite and > 0 (got {module})"));
    }
    if !height.is_finite() || height <= 1e-6 {
        return Err(format!("gear: height must be finite and > 0 (got {height})"));
    }
    if !pressure_angle_deg.is_finite() || !(5.0..=45.0).contains(&pressure_angle_deg) {
        return Err(format!(
            "gear: pressure_angle must be in 5..=45 degrees (got {pressure_angle_deg})"
        ));
    }
    if !bore.is_finite() || bore < 0.0 {
        return Err(format!("gear: bore radius must be finite and >= 0 (got {bore})"));
    }

    let z = teeth as f64;
    let rp = module * z * 0.5;
    let addendum = module;
    let dedendum = 1.25 * module;
    let ra = rp + addendum;
    let rf = (rp - dedendum).max(0.1 * rp);
    let alpha = pressure_angle_deg.to_radians();
    let rb = rp * alpha.cos();

    if bore > 0.0 && bore >= rf - 1e-4 {
        return Err(format!(
            "gear: bore radius ({bore:.4}) must be smaller than root radius ({rf:.4})"
        ));
    }

    let inv_p = alpha.tan() - alpha;
    // Standard circumferential backlash per gear (~0.04 * module) ensures meshing teeth clear cleanly.
    let backlash_half_ang = (0.04 * module) / (2.0 * rp);
    let half_tooth_ang = (PI / (2.0 * z)) - backlash_half_ang;
    let half_pitch = PI / z;
    let max_half_ang = half_pitch * 0.92;
    let min_tip_ang = (half_pitch * 0.06).min(0.01);

    let inv_at_r = |r: f64| -> f64 {
        if r <= rb {
            0.0
        } else {
            let phi = (rb / r).clamp(-1.0, 1.0).acos();
            phi.tan() - phi
        }
    };
    let raw_half_ang = |r: f64| -> f64 { half_tooth_ang + inv_p - inv_at_r(r) };

    let r_start = rb.max(rf);
    // Truncate tip radius if flanks would otherwise cross (extreme low-tooth / high-pressure-angle gears).
    let r_tip = if raw_half_ang(ra) >= min_tip_ang {
        ra
    } else {
        let mut lo = r_start;
        let mut hi = ra;
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            if raw_half_ang(mid) >= min_tip_ang {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };

    let has_root_step = rf < rb - 1e-6 * module;
    let n_flank: usize = if teeth <= 64 { 4 } else { 3 };
    let mut flank_samples: Vec<(f64, f64)> = Vec::with_capacity(n_flank);
    for j in 0..n_flank {
        let t = (j as f64) / ((n_flank - 1) as f64);
        let r = r_start + t * (r_tip - r_start);
        let ang = raw_half_ang(r).clamp(min_tip_ang, max_half_ang);
        flank_samples.push((r, ang));
    }
    let root_ang = flank_samples[0].1;
    let tip_ang = flank_samples[n_flank - 1].1;
    // Only emit arc midpoints when arc curvature clearly exceeds self-intersection plane_eps (1e-7 * scale).
    let emit_valley_mid = (half_pitch - root_ang) > 0.015;
    let emit_tip_mid = tip_ang > 0.015;
    let pts_per_tooth = (if emit_valley_mid { 1 } else { 0 })
        + (if has_root_step { 2 } else { 0 })
        + 2 * n_flank
        + (if emit_tip_mid { 1 } else { 0 });
    let mut profile: Vec<(f64, f64)> = Vec::with_capacity(teeth * pts_per_tooth);

    for k in 0..teeth {
        let theta_c = 2.0 * PI * (k as f64) / z;
        // Valley midpoint on root circle (when wide enough to avoid near-collinear slivers)
        if emit_valley_mid {
            let (sv, cv) = (theta_c - half_pitch).sin_cos();
            profile.push((rf * cv, rf * sv));
        }

        // Lower root corner (when root circle lies below base circle)
        if has_root_step {
            let (sr, cr) = (theta_c - root_ang).sin_cos();
            profile.push((rf * cr, rf * sr));
        }

        // Lower involute flank (from r_start up to r_tip)
        for &(r, ang) in &flank_samples {
            let (s, c) = (theta_c - ang).sin_cos();
            profile.push((r * c, r * s));
        }

        // Tip midpoint (places tooth 0 tip cleanly at (r_tip, 0) on +X when arc is wide enough)
        if emit_tip_mid {
            let (st, ct) = theta_c.sin_cos();
            profile.push((r_tip * ct, r_tip * st));
        }

        // Upper involute flank (from r_tip down to r_start)
        for &(r, ang) in flank_samples.iter().rev() {
            let (s, c) = (theta_c + ang).sin_cos();
            profile.push((r * c, r * s));
        }

        // Upper root corner
        if has_root_step {
            let (sr, cr) = (theta_c + root_ang).sin_cos();
            profile.push((rf * cr, rf * sr));
        }
    }

    let hz = height * 0.5;
    if bore > 0.0 {
        let bore_segs = 32usize;
        let mut hole = Vec::with_capacity(bore_segs);
        for i in 0..bore_segs {
            let a = 2.0 * PI * (i as f64) / (bore_segs as f64);
            let (s, c) = a.sin_cos();
            hole.push((bore * c, bore * s));
        }
        crate::curves::make_extrude_2d_with_holes(&profile, &[hole], -hz, hz, op_id)
    } else {
        make_extrude_2d(&profile, -hz, hz, op_id)
    }
}

/// A turn with cos(turn / 2) below this doubles back on itself: its miter would be over a million
/// times the cross-section, too long for the self-intersection test (tolerance 1e-7 of the part's
/// size) to still resolve the cross-section.
const MIN_MITER_COS: f64 = 1e-6;

/// Adds the cross-section rings of a polyline sweep with miter joints to `m` and returns their
/// vertex indices, one ring per path point (shared by `make_tube`, `make_sweep` and
/// `curves::make_sweep_advanced`). `section(i)` is the 2D cross-section at path point `i`; `path`
/// has at least 2 points.
///
/// Each segment carries a frame, turned from the previous segment's by the minimal rotation between
/// their directions, so a straight run never twists, even on a non-planar path. The first frame is
/// built for the direction at point 0 (the first segment of an open path, `p[1] - p[n-1]` on a
/// closed one): its normal is `direction x up`, or `direction x X` within about 26 degrees of the
/// `up` axis. At a turn the ring lies on the miter plane, through the point and normal to the
/// bisector of the two segment directions: each cross-section point is placed in its segment's
/// frame and slid along the segment onto that plane. Both runs then keep their exact cross-section
/// up to the joint and meet in the same ring, which is stretched by 1 / cos(turn / 2) across the
/// bend.
///
/// Errors name what cannot be built instead of returning a folded solid: a duplicate point, a turn
/// that doubles back (it has no miter plane), and a segment too short for the miters at its ends.
pub(crate) fn add_sweep_rings(
    m: &mut PolyMesh,
    path: &[Vec3],
    closed: bool,
    up: Vec3,
    fixed_up: Option<Vec3>,
    what: &str,
    section: &dyn Fn(usize) -> Vec<(f64, f64)>,
) -> Result<Vec<Vec<usize>>, String> {
    let n = path.len();
    let seg_count = if closed { n } else { n - 1 };
    let mut dirs = Vec::with_capacity(seg_count);
    for k in 0..seg_count {
        let d = (path[(k + 1) % n] - path[k]).normalized();
        if d.len_sq() < 1e-12 {
            return Err(format!("{what} path contains duplicate adjacent points"));
        }
        dirs.push(d);
    }

    let upright = match fixed_up {
        Some(raw) => {
            if !raw.is_finite() || raw.len_sq() <= 1e-12 {
                return Err(format!("{what}: up vector must be finite and non-zero"));
            }
            Some((raw, raw.normalized()))
        }
        None => None,
    };

    let mut frames = Vec::with_capacity(seg_count);
    if let Some((up_raw, up_dir)) = upright {
        for (k, &d) in dirs.iter().enumerate() {
            let side = d.cross(up_dir);
            if side.len() <= 1e-6 {
                let (a, b) = (path[k], path[(k + 1) % n]);
                return Err(format!(
                    "{what}: path segment from ({}, {}, {}) to ({}, {}, {}) is parallel to up=({}, {}, {})",
                    a.x, a.y, a.z, b.x, b.y, b.z, up_raw.x, up_raw.y, up_raw.z
                ));
            }
            let normal = side.normalized();
            let binormal = normal.cross(d).normalized();
            frames.push((normal, binormal));
        }
    } else {
        // `normal` turned by the minimal rotation from direction `from` to `to` (None if parallel).
        let turn = |normal: Vec3, from: Vec3, to: Vec3| {
            let axis = from.cross(to);
            let sin_a = axis.len();
            let angle = sin_a.atan2(from.dot(to).clamp(-1.0, 1.0));
            (sin_a > 1e-9).then(|| rodrigues(normal, axis / sin_a, angle).normalized())
        };
        // The first frame is built for the direction at point 0 and turned onto the first segment. On a
        // closed path that direction is `p[1] - p[n-1]`, which keeps the profile's roll against the loop.
        let seed = if closed { (path[1] - path[n - 1]).normalized() } else { dirs[0] };
        let seed = if seed.len_sq() < 1e-12 { dirs[0] } else { seed };
        let mut normal = if seed.dot(up).abs() < 0.9 {
            seed.cross(up).normalized()
        } else {
            seed.cross(Vec3::X).normalized()
        };
        normal = turn(normal, seed, dirs[0]).unwrap_or(normal);
        let mut binormal = dirs[0].cross(normal).normalized();
        frames.push((normal, binormal));
        for k in 1..seg_count {
            if let Some(turned) = turn(normal, dirs[k - 1], dirs[k]) {
                normal = turned;
                binormal = dirs[k].cross(normal).normalized();
            }
            frames.push((normal, binormal));
        }
    }

    let mut rings: Vec<Vec<Vec3>> = Vec::with_capacity(n);
    for (i, &origin) in path.iter().enumerate() {
        // The ring comes from the segment leaving the point; an open path's last point has none.
        let k = if closed || i + 1 < n { i } else { i - 1 };
        let incoming_idx = if closed {
            Some((i + n - 1) % n)
        } else if i > 0 && i + 1 < n {
            Some(i - 1)
        } else {
            None
        };
        let mut miter = None;
        if let Some(k_in) = incoming_idx {
            let d_in = dirs[k_in];
            let bisector = d_in + dirs[k];
            if 0.5 * bisector.len() < MIN_MITER_COS {
                return Err(format!(
                    "{what}: path turns back on itself at ({}, {}, {}): a 180-degree turn has no miter joint (widen the U-turn with an extra point)",
                    origin.x, origin.y, origin.z
                ));
            }
            if d_in.cross(dirs[k]).len() > 1e-9 {
                miter = Some((bisector.normalized(), k_in));
            }
        }
        let ring: Vec<Vec3> = if let Some((up_raw, up_dir)) = upright {
            if let Some((plane, k_in)) = miter {
                let side_bis = plane.cross(up_dir);
                if side_bis.len() <= 1e-6 {
                    return Err(format!(
                        "{what}: miter tangent at ({}, {}, {}) is parallel to up=({}, {}, {})",
                        origin.x, origin.y, origin.z, up_raw.x, up_raw.y, up_raw.z
                    ));
                }
                let n_bis = side_bis.normalized();
                let b_bis = n_bis.cross(plane).normalized();
                let (n_in, b_in) = frames[k_in];
                let (n_out, b_out) = frames[k];
                let n_dot_in = n_bis.dot(n_in);
                let n_dot_out = n_bis.dot(n_out);
                let b_dot_in = b_bis.dot(b_in);
                let b_dot_out = b_bis.dot(b_out);
                if n_dot_in <= 1e-6 || n_dot_out <= 1e-6 || b_dot_in <= 1e-6 || b_dot_out <= 1e-6 {
                    return Err(format!(
                        "{what}: turn at ({}, {}, {}) flips the upright frame relative to up=({}, {}, {})",
                        origin.x, origin.y, origin.z, up_raw.x, up_raw.y, up_raw.z
                    ));
                }
                let n_scale = 2.0 / (n_dot_in + n_dot_out);
                let b_scale = 2.0 / (b_dot_in + b_dot_out);
                section(i)
                    .into_iter()
                    .map(|(x, y)| origin + n_bis * (x * n_scale) + b_bis * (y * b_scale))
                    .collect()
            } else {
                let (normal, binormal) = frames[k];
                section(i)
                    .into_iter()
                    .map(|(x, y)| origin + normal * x + binormal * y)
                    .collect()
            }
        } else {
            let (normal, binormal, dir) = (frames[k].0, frames[k].1, dirs[k]);
            section(i)
                .into_iter()
                .map(|(x, y)| match miter {
                    None => origin + normal * x + binormal * y,
                    Some((plane, _)) => {
                        let o = normal * x + binormal * y;
                        origin + o - dir * (o.dot(plane) / dir.dot(plane))
                    }
                })
                .collect()
        };
        rings.push(ring);
    }

    // A miter that reaches past the far end of its segment makes some cross-section point run
    // backwards along the segment, folding the solid over itself between two rings. The
    // triangle-pair self-intersection test can miss such a fold, so it is refused here.
    for k in 0..seg_count {
        let (a, b) = (path[k], path[(k + 1) % n]);
        let min_run = 1e-9 * (b - a).len();
        let ra = &rings[k];
        let rb = &rings[(k + 1) % n];
        let count = ra.len().max(rb.len());
        if (0..count).any(|idx| {
            let p = ra[idx % ra.len()];
            let q = rb[idx % rb.len()];
            (q - p).dot(dirs[k]) <= min_run
        }) {
            return Err(format!(
                "{what}: the segment from ({}, {}, {}) to ({}, {}, {}) is too short for the miter joints at its ends, so the sweep self-intersects (lengthen it, soften the turn or shrink the cross-section)",
                a.x, a.y, a.z, b.x, b.y, b.z
            ));
        }
    }
    Ok(rings.into_iter().map(|ring| ring.into_iter().map(|p| m.add_vert(p)).collect()).collect())
}

fn rodrigues(v: Vec3, axis: Vec3, angle: f64) -> Vec3 {
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}

/// Solve a 3x3 linear system `A x = b` when well-conditioned (`|det| > 1e-8`).
fn solve_3x3(a: [[f64; 3]; 3], b: Vec3) -> Option<Vec3> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let det_x = b.x * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b.y * a[2][2] - a[1][2] * b.z)
        + a[0][2] * (b.y * a[2][1] - a[1][1] * b.z);
    let det_y = a[0][0] * (b.y * a[2][2] - a[1][2] * b.z)
        - b.x * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b.z - b.y * a[2][0]);
    let det_z = a[0][0] * (a[1][1] * b.z - b.y * a[2][1])
        - a[0][1] * (a[1][0] * b.z - b.y * a[2][0])
        + b.x * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    let sol = Vec3::new(det_x / det, det_y / det, det_z / det);
    sol.is_finite().then_some(sol)
}

/// Exact mitred unit-thickness offset direction at a corner shared by one or more facets.
fn facet_miter_dir(unique_normals: &[Vec3], weighted_normal: Vec3) -> Vec3 {
    const MAX_MITER: f64 = 2.5;
    let fallback = || {
        let n = weighted_normal.normalized();
        if n.len_sq() < 1e-12 {
            return Vec3::Z;
        }
        let mut min_dot = 1.0f64;
        for &fnrm in unique_normals {
            let d = n.dot(fnrm);
            if d > 0.1 {
                min_dot = min_dot.min(d);
            }
        }
        let miter = (1.0 / min_dot.max(0.4)).clamp(1.0, MAX_MITER);
        n * miter
    };
    match unique_normals {
        [] => Vec3::Z,
        [n0] => *n0,
        [n0, n1] => {
            let denom = 1.0 + n0.dot(*n1);
            if denom > 0.2 {
                let d = (*n0 + *n1) / denom;
                let len = d.len();
                if len <= MAX_MITER {
                    d
                } else {
                    d * (MAX_MITER / len)
                }
            } else {
                fallback()
            }
        }
        normals => {
            // Least-squares plane intersection: minimize sum_i (d . n_i - 1)^2.
            let mut ata = [[0.0f64; 3]; 3];
            let mut atb = Vec3::ZERO;
            for &n in normals {
                let c = [n.x, n.y, n.z];
                for r in 0..3 {
                    for col in 0..3 {
                        ata[r][col] += c[r] * c[col];
                    }
                }
                atb += n;
            }
            if let Some(d) = solve_3x3(ata, atb) {
                let len = d.len();
                if len <= MAX_MITER && normals.iter().all(|&n| d.dot(n) > 0.25) {
                    return d;
                }
            }
            fallback()
        }
    }
}

/// Watertight faceted polyhedral shell built from explicit corner coordinates and polygon faces.
///
/// Validates manifold adjacency and consistent winding across every shared edge (naming the
/// disagreeing face on error). When `thickness` is `Some(t)`, offsets shared corners along exact
/// mitred fold bisectors and seals open rim edges into a watertight solid; when `thickness` is
/// `None`, requires the input faces to already form a closed manifold shell. Optional `face_tags`
/// attach one tag per input face (propagated to both outer and inner sides of thickened shells).
pub fn make_facets(
    points: &[Vec3],
    faces: &[Vec<usize>],
    thickness: Option<f64>,
    offset: f64,
    face_tags: Option<&[String]>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if points.len() < 3 {
        return Err(format!(
            "facets requires at least 3 corner points (got {})",
            points.len()
        ));
    }
    if faces.is_empty() {
        return Err("facets requires at least 1 face".into());
    }
    if faces.len() > 65_536 {
        return Err(format!(
            "facets has too many faces ({} > 65536)",
            faces.len()
        ));
    }
    if let Some(tags) = face_tags {
        if tags.len() != faces.len() {
            return Err(format!(
                "facets: tags length ({}) must match faces length ({})",
                tags.len(),
                faces.len()
            ));
        }
    }
    for (pi, p) in points.iter().enumerate() {
        if !p.is_finite() {
            return Err(format!(
                "facets: point {pi} contains non-finite coordinates"
            ));
        }
    }
    if let Some(t) = thickness {
        if !t.is_finite() || t <= 1e-6 {
            return Err(format!(
                "facets: thickness 't' must be finite and > 0 (got {t})"
            ));
        }
    }
    if !offset.is_finite() {
        return Err(format!("facets: offset must be finite (got {offset})"));
    }

    let nv = points.len();
    let mut face_normals: Vec<Vec3> = Vec::with_capacity(faces.len());
    let mut dir_edges: std::collections::BTreeMap<(usize, usize), usize> =
        std::collections::BTreeMap::new();
    let mut undir_counts: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
        std::collections::BTreeMap::new();

    for (fi, fv) in faces.iter().enumerate() {
        if fv.len() < 3 {
            return Err(format!(
                "facets: face {fi} has {} vertices (need at least 3)",
                fv.len()
            ));
        }
        for (ci, &vi) in fv.iter().enumerate() {
            if vi >= nv {
                return Err(format!(
                    "facets: face {fi} references point index {vi}, but only {nv} points were provided"
                ));
            }
            if fv[..ci].contains(&vi) {
                return Err(format!(
                    "facets: face {fi} repeats vertex index {vi}"
                ));
            }
        }
        // Newell normal handles arbitrary convex/concave polygons robustly.
        let mut n = Vec3::ZERO;
        let k = fv.len();
        for i in 0..k {
            let a = points[fv[i]];
            let b = points[fv[(i + 1) % k]];
            n.x += (a.y - b.y) * (a.z + b.z);
            n.y += (a.z - b.z) * (a.x + b.x);
            n.z += (a.x - b.x) * (a.y + b.y);
        }
        if n.len_sq() < 1e-20 {
            return Err(format!(
                "facets: face {fi} is degenerate (zero area or collinear vertices)"
            ));
        }
        face_normals.push(n.normalized());

        for i in 0..k {
            let u = fv[i];
            let v = fv[(i + 1) % k];
            let undir = if u < v { (u, v) } else { (v, u) };
            let entry = undir_counts.entry(undir).or_default();
            entry.push(fi);
            if entry.len() > 2 {
                return Err(format!(
                    "facets: non-manifold edge ({}, {}) shared by faces {:?}",
                    undir.0, undir.1, entry
                ));
            }
            if let Some(&prev_fi) = dir_edges.get(&(u, v)) {
                return Err(format!(
                    "facets: face {fi} has inconsistent winding relative to face {prev_fi} across shared edge ({u}, {v}); reverse face {fi}'s vertex order"
                ));
            }
            dir_edges.insert((u, v), fi);
        }
    }

    let boundary_edges: Vec<(usize, usize)> = dir_edges
        .keys()
        .copied()
        .filter(|&(u, v)| !dir_edges.contains_key(&(v, u)))
        .collect();

    let Some(t) = thickness else {
        if !boundary_edges.is_empty() {
            return Err(format!(
                "facets: open surface with {} boundary edge(s) requires thickness 't' (e.g. t=0.2)",
                boundary_edges.len()
            ));
        }
        let mut m = PolyMesh::new();
        let mut vmap: Vec<Option<usize>> = vec![None; nv];
        for (fi, fv) in faces.iter().enumerate() {
            let mut mapped = smallvec::SmallVec::<[usize; 4]>::with_capacity(fv.len());
            for &vi in fv {
                let idx = *vmap[vi].get_or_insert_with(|| m.add_vert(points[vi]));
                mapped.push(idx);
            }
            let tag = face_tags.map(|tags| tags[fi].as_str());
            m.add_face(mapped, op_id, tag);
        }
        if m.signed_volume() < 0.0 {
            for f in &mut m.faces {
                f.verts.reverse();
            }
        }
        return Ok(m);
    };

    // Collect angle-weighted normal + unique incident face normals per corner for exact mitring.
    let mut v_weighted = vec![Vec3::ZERO; nv];
    let mut v_unique: Vec<Vec<Vec3>> = vec![Vec::new(); nv];
    for (fi, fv) in faces.iter().enumerate() {
        let fnrm = face_normals[fi];
        let k = fv.len();
        for ci in 0..k {
            let vi = fv[ci];
            let p = points[vi];
            let prev = points[fv[(ci + k - 1) % k]];
            let next = points[fv[(ci + 1) % k]];
            let e1 = (prev - p).normalized();
            let e2 = (next - p).normalized();
            let ang = e1.dot(e2).clamp(-1.0, 1.0).acos().max(1e-4);
            v_weighted[vi] += fnrm * ang;
            if !v_unique[vi].iter().any(|u| u.dot(fnrm) > 1.0 - 1e-6) {
                v_unique[vi].push(fnrm);
            }
        }
    }

    let off = offset.clamp(-1.0, 1.0);
    let outer_fac = (off + 1.0) * 0.5;
    let inner_fac = (off - 1.0) * 0.5;

    let mut out = PolyMesh::new();
    let mut outer_map: Vec<Option<usize>> = vec![None; nv];
    let mut inner_map: Vec<Option<usize>> = vec![None; nv];
    for fv in faces {
        for &vi in fv {
            if outer_map[vi].is_none() {
                let disp = facet_miter_dir(&v_unique[vi], v_weighted[vi]) * t;
                outer_map[vi] = Some(out.add_vert(points[vi] + disp * outer_fac));
                inner_map[vi] = Some(out.add_vert(points[vi] + disp * inner_fac));
            }
        }
    }

    for (fi, fv) in faces.iter().enumerate() {
        let mut ov = smallvec::SmallVec::<[usize; 4]>::with_capacity(fv.len());
        let mut iv = smallvec::SmallVec::<[usize; 4]>::with_capacity(fv.len());
        for &vi in fv {
            ov.push(outer_map[vi].expect("facet vertex mapped to outer shell"));
            iv.push(inner_map[vi].expect("facet vertex mapped to inner shell"));
        }
        iv.reverse();
        let ofi = out.add_face(ov, op_id, Some("outer"));
        let ifi = out.add_face(iv, op_id, Some("inner"));
        if let Some(tags) = face_tags {
            let tag = tags[fi].as_str();
            if !tag.is_empty() {
                out.faces[ofi].add_tag(tag);
                out.faces[ifi].add_tag(tag);
            }
        }
    }

    for (u, v) in boundary_edges {
        let ou = outer_map[u].expect("boundary vertex mapped to outer shell");
        let ov = outer_map[v].expect("boundary vertex mapped to outer shell");
        let iu = inner_map[u].expect("boundary vertex mapped to inner shell");
        let iv = inner_map[v].expect("boundary vertex mapped to inner shell");
        out.add_face(smallvec::smallvec![ov, ou, iu, iv], op_id, Some("rim"));
    }

    if out.signed_volume() < 0.0 {
        for f in &mut out.faces {
            f.verts.reverse();
        }
    }
    Ok(out)
}
