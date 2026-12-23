//! Curves & 2D Sketch Extrusion with Holes:
//! - Bezier & clamped uniform B-Spline / NURBS 3D curve evaluators (Cox-de Boor)
//! - 2D polygon extrusion with arbitrary inner holes (mutual-visibility bridge + ear-clipping)
//! - Variable-scale & twist 3D rail sweep (`make_sweep_advanced`)

use crate::sorting::SharedSort as _;
use crate::analytic::{AnalyticSurface, SurfaceRef};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::{smallvec, SmallVec};

/// Evaluate a Bezier curve (De Casteljau) across `segs` segments.
pub fn eval_bezier_3d(ctrl: &[Vec3], segs: usize) -> Result<Vec<Vec3>, String> {
    if ctrl.len() < 2 {
        return Err("bezier requires at least 2 control points".into());
    }
    if ctrl.len() > 64 {
        return Err("bezier exceeds 64 control points".into());
    }
    let segs = segs.clamp(4, 128);
    let mut out = Vec::with_capacity(segs + 1);
    let mut work = Vec::with_capacity(ctrl.len());
    for i in 0..=segs {
        let t = (i as f64) / (segs as f64);
        work.clear();
        work.extend_from_slice(ctrl);
        let mut n = work.len();
        while n > 1 {
            for j in 0..(n - 1) {
                work[j] = work[j] * (1.0 - t) + work[j + 1] * t;
            }
            n -= 1;
        }
        out.push(work[0]);
    }
    Ok(out)
}

/// Evaluate a clamped uniform B-Spline / NURBS curve (Cox-de Boor) of `degree` (1..=5).
pub fn eval_nurbs_3d(ctrl: &[Vec3], weights: Option<&[f64]>, degree: usize, segs: usize) -> Result<Vec<Vec3>, String> {
    let n = ctrl.len();
    if n < 2 {
        return Err("nurbs requires at least 2 control points".into());
    }
    if n > 128 {
        return Err("nurbs exceeds 128 control points".into());
    }
    let p = degree.clamp(1, (n - 1).min(5));
    let segs = segs.clamp(4, 128);

    // Clamped uniform knot vector of length n + p + 1
    let m = n + p;
    let mut knots = vec![0.0f64; m + 1];
    let internal = m - 2 * p;
    for (i, knot) in knots.iter_mut().enumerate().take(m + 1) {
        if i <= p {
            *knot = 0.0;
        } else if i >= m - p {
            *knot = 1.0;
        } else {
            *knot = ((i - p) as f64) / (internal.max(1) as f64);
        }
    }

    let mut out = Vec::with_capacity(segs + 1);
    for s in 0..=segs {
        let u = if s == segs { 1.0 - 1e-12 } else { (s as f64) / (segs as f64) };
        // Cox-de Boor basis evaluation
        let mut basis = vec![0.0f64; n];
        for i in 0..n {
            if u >= knots[i] && u < knots[i + 1] {
                basis[i] = 1.0;
            }
        }
        for d in 1..=p {
            let mut next = vec![0.0f64; n];
            for i in 0..n {
                let d1 = knots[i + d] - knots[i];
                let t1 = if d1.abs() > 1e-12 { ((u - knots[i]) / d1) * basis[i] } else { 0.0 };
                let t2 = if i + 1 < n {
                    let d2 = knots[i + d + 1] - knots[i + 1];
                    if d2.abs() > 1e-12 { ((knots[i + d + 1] - u) / d2) * basis[i + 1] } else { 0.0 }
                } else {
                    0.0
                };
                next[i] = t1 + t2;
            }
            basis = next;
        }
        let mut num = Vec3::ZERO;
        let mut den = 0.0f64;
        for i in 0..n {
            let w = weights.and_then(|ws| ws.get(i).copied()).unwrap_or(1.0).max(1e-6);
            let bw = basis[i] * w;
            num += ctrl[i] * bw;
            den += bw;
        }
        out.push(if den.abs() > 1e-12 { num / den } else { ctrl[n - 1] });
    }
    if let Some(last) = out.last_mut() {
        *last = ctrl[n - 1];
    }
    Ok(out)
}

pub(crate) fn poly_area_2d(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % n];
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn cross2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn pt_in_tri_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let c1 = cross2d(a, b, p);
    let c2 = cross2d(b, c, p);
    let c3 = cross2d(c, a, p);
    c1 >= -1e-11 && c2 >= -1e-11 && c3 >= -1e-11
}

pub(crate) fn segs_properly_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let d1 = cross2d(a, b, c);
    let d2 = cross2d(a, b, d);
    let d3 = cross2d(c, d, a);
    let d4 = cross2d(c, d, b);
    ((d1 > 1e-11 && d2 < -1e-11) || (d1 < -1e-11 && d2 > 1e-11))
        && ((d3 > 1e-11 && d4 < -1e-11) || (d3 < -1e-11 && d4 > 1e-11))
}

fn ear_clip_2d(poly: &[(f64, f64)], indices: &[usize]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 16;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let ip = rem[(i + m - 1) % m];
            let ic = rem[i];
            let inx = rem[(i + 1) % m];
            let a = poly[ip];
            let b = poly[ic];
            let c = poly[inx];
            if cross2d(a, b, c) <= 1e-11 {
                continue;
            }
            let mut has_inside = false;
            for &k in &rem {
                if k == ip || k == ic || k == inx { continue; }
                let pk = poly[k];
                // Ignore bridge duplicate coordinates
                if (pk.0 - a.0).abs() < 1e-10 && (pk.1 - a.1).abs() < 1e-10 { continue; }
                if (pk.0 - b.0).abs() < 1e-10 && (pk.1 - b.1).abs() < 1e-10 { continue; }
                if (pk.0 - c.0).abs() < 1e-10 && (pk.1 - c.1).abs() < 1e-10 { continue; }
                if pt_in_tri_2d(pk, a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                    tris.push([indices[ip], indices[ic], indices[inx]]);
                }
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: clip best positive-area corner
            let mut best_i = 0usize;
            let mut best_a = -1e30;
            for i in 0..m {
                let a = cross2d(poly[rem[(i + m - 1) % m]], poly[rem[i]], poly[rem[(i + 1) % m]]);
                if a > best_a {
                    best_a = a;
                    best_i = i;
                }
            }
            let ip = rem[(best_i + m - 1) % m];
            let ic = rem[best_i];
            let inx = rem[(best_i + 1) % m];
            if indices[ip] != indices[ic] && indices[ic] != indices[inx] && indices[inx] != indices[ip] {
                tris.push([indices[ip], indices[ic], indices[inx]]);
            }
            rem.remove(best_i);
        }
    }
    if rem.len() == 3 {
        let (a, b, c) = (indices[rem[0]], indices[rem[1]], indices[rem[2]]);
        if a != b && b != c && c != a {
            tris.push([a, b, c]);
        }
    }
    tris
}

/// Ray-casting point-in-polygon test in 2D (even-odd rule).
pub(crate) fn pt_in_poly_2d(p: (f64, f64), poly: &[(f64, f64)]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n.saturating_sub(1);
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let cond = (yi > p.1) != (yj > p.1);
        if cond {
            let x_int = (xj - xi) * (p.1 - yi) / (yj - yi) + xi;
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

pub(crate) type HoleLoop2d = (Vec<(f64, f64)>, Vec<usize>);

/// Whether `p` lies on the open segment `a`-`b` (not at its ends), within a scale-relative tolerance.
fn pt_on_open_seg_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> bool {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-24 {
        return false;
    }
    let len = len2.sqrt();
    let tol = 1e-9 * len.max(1.0);
    if cross2d(a, b, p).abs() / len > tol {
        return false;
    }
    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2;
    let end_eps = tol / len;
    t > end_eps && t < 1.0 - end_eps
}

/// Whether the direction from loop vertex `a` (between `prev` and `next`) toward `b` points into
/// the region on the loop's left (the material side of a CCW outer loop or a CW hole loop).
fn locally_inside_2d(prev: (f64, f64), a: (f64, f64), next: (f64, f64), b: (f64, f64)) -> bool {
    if cross2d(prev, a, next) > 0.0 {
        cross2d(a, next, b) > 0.0 && cross2d(prev, a, b) > 0.0
    } else {
        cross2d(a, next, b) > 0.0 || cross2d(prev, a, b) > 0.0
    }
}

/// Index of the vertex of `stitched` to bridge hole vertex `h_pts[h_start]` to.
///
/// Prefers the closest vertex (penalising ones to the left) whose bridge provably stays inside the
/// region: it crosses no edge, passes through no vertex of the stitched loop, this hole or any hole
/// still to be stitched, and its midpoint lies inside `outer` and outside every hole (#184: a bridge
/// that ran through its own hole produced overlapping triangles). If no such bridge exists (degenerate
/// input) it falls back to plain edge-crossing visibility, as before.
fn choose_hole_bridge(
    stitched: &[(f64, f64)],
    h_pts: &[(f64, f64)],
    h_start: usize,
    pending: &[&[(f64, f64)]],
    outer: &[(f64, f64)],
    all_holes: &[&[(f64, f64)]],
) -> usize {
    let hp = h_pts[h_start];
    let sn = stitched.len();
    let hn = h_pts.len();
    let same = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).abs() < 1e-10 && (a.1 - b.1).abs() < 1e-10;
    for strict in [true, false] {
        let mut best: Option<(usize, f64)> = None;
        for oi in 0..sn {
            let op = stitched[oi];
            let dx = op.0 - hp.0;
            let dy = op.1 - hp.1;
            let mut blocked = (0..sn).any(|ei| {
                let en = (ei + 1) % sn;
                ei != oi && en != oi && segs_properly_intersect(hp, op, stitched[ei], stitched[en])
            }) || (0..hn).any(|ei| {
                let en = (ei + 1) % hn;
                ei != h_start && en != h_start && segs_properly_intersect(hp, op, h_pts[ei], h_pts[en])
            });
            if !blocked && strict {
                // Enter each end through its material-side wedge: a vertex already used by an
                // earlier bridge appears twice, and only one copy faces this hole.
                let (sp, sn_) = (stitched[(oi + sn - 1) % sn], stitched[(oi + 1) % sn]);
                let (hp_prev, hp_next) = (h_pts[(h_start + hn - 1) % hn], h_pts[(h_start + 1) % hn]);
                if !locally_inside_2d(sp, op, sn_, hp) || !locally_inside_2d(hp_prev, hp, hp_next, op) {
                    blocked = true;
                }
            }
            if !blocked && strict {
                let loops = [stitched, h_pts].into_iter().chain(pending.iter().copied());
                for lp in loops {
                    let n = lp.len();
                    for i in 0..n {
                        let (e0, e1) = (lp[i], lp[(i + 1) % n]);
                        if segs_properly_intersect(hp, op, e0, e1)
                            || (!same(e0, hp) && !same(e0, op) && pt_on_open_seg_2d(e0, hp, op))
                        {
                            blocked = true;
                            break;
                        }
                    }
                    if blocked {
                        break;
                    }
                }
                let mid = ((hp.0 + op.0) * 0.5, (hp.1 + op.1) * 0.5);
                if !blocked && (!pt_in_poly_2d(mid, outer) || all_holes.iter().any(|h| pt_in_poly_2d(mid, h))) {
                    blocked = true;
                }
            }
            if !blocked {
                let penalty = if dx < -1e-9 { 10.0 } else { 1.0 };
                let score = (dx * dx + dy * dy) * penalty;
                if best.is_none_or(|(_, b)| score < b) {
                    best = Some((oi, score));
                }
            }
        }
        if let Some((oi, _)) = best {
            return oi;
        }
    }
    0
}

/// Triangulate a CCW 2D outer polygon with zero or more CW inner holes, returning
/// triangle index triples using the caller's mesh vertex indices.
pub(crate) fn triangulate_polygon_with_holes_2d(
    outer_pts: &[(f64, f64)],
    outer_idx: &[usize],
    holes: &[HoleLoop2d],
) -> Vec<[usize; 3]> {
    if outer_pts.len() < 3 || outer_pts.len() != outer_idx.len() {
        return Vec::new();
    }
    let mut stitched_pts: Vec<(f64, f64)> = outer_pts.to_vec();
    let mut stitched_idx: Vec<usize> = outer_idx.to_vec();

    // Sort holes descending by rightmost X so earlier bridges never obstruct later holes.
    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .filter(|(_, (pts, idx))| pts.len() >= 3 && pts.len() == idx.len())
        .filter_map(|(hi, (pts, _))| {
            let (best_j, p) = pts
                .iter()
                .enumerate()
                .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))?;
            Some((hi, best_j, p.0))
        })
        .collect();
    hole_order.sort_shared_by(|a, b| b.2.total_cmp(&a.2));

    let all_holes: Vec<&[(f64, f64)]> = holes.iter().map(|(p, _)| p.as_slice()).collect();
    let mut pending: Vec<usize> = hole_order.iter().map(|h| h.0).collect();
    for (hi, h_start, _) in hole_order {
        pending.retain(|&p| p != hi);
        let (h_pts, h_idx) = &holes[hi];
        let pend: Vec<&[(f64, f64)]> = pending.iter().map(|&p| holes[p].0.as_slice()).collect();
        let best_oi = choose_hole_bridge(&stitched_pts, h_pts, h_start, &pend, outer_pts, &all_holes);
        let sn = stitched_pts.len();
        let hn = h_pts.len();
        let mut new_pts = Vec::with_capacity(sn + hn + 2);
        let mut new_idx = Vec::with_capacity(sn + hn + 2);
        for i in 0..=best_oi {
            new_pts.push(stitched_pts[i]);
            new_idx.push(stitched_idx[i]);
        }
        for k in 0..=hn {
            let idx = (h_start + k) % hn;
            new_pts.push(h_pts[idx]);
            new_idx.push(h_idx[idx]);
        }
        for i in best_oi..sn {
            new_pts.push(stitched_pts[i]);
            new_idx.push(stitched_idx[i]);
        }
        stitched_pts = new_pts;
        stitched_idx = new_idx;
    }

    ear_clip_2d(&stitched_pts, &stitched_idx)
}

fn seg_dist2_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (ex, ey) = (a.0 + t * dx - p.0, a.1 + t * dy - p.1);
    ex * ex + ey * ey
}

fn segs_touch_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64), eps2: f64) -> bool {
    let (d1, d2) = (cross2d(c, d, a), cross2d(c, d, b));
    let (d3, d4) = (cross2d(a, b, c), cross2d(a, b, d));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    seg_dist2_2d(a, c, d) <= eps2
        || seg_dist2_2d(b, c, d) <= eps2
        || seg_dist2_2d(c, a, b) <= eps2
        || seg_dist2_2d(d, a, b) <= eps2
}

fn loops_touch_2d(p: &[(f64, f64)], q: &[(f64, f64)], eps2: f64) -> bool {
    (0..p.len()).any(|i| {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        (0..q.len()).any(|j| segs_touch_2d(a, b, q[j], q[(j + 1) % q.len()], eps2))
    })
}

/// Holes must lie strictly inside the outline and must not touch or overlap each other (#775).
fn check_holes_disjoint(outer: &[(f64, f64)], holes: &[Vec<(f64, f64)>]) -> Result<(), String> {
    if holes.is_empty() {
        return Ok(());
    }
    let (mut lo, mut hi) = (
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
    );
    for &(x, y) in outer {
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    let eps = 1e-9 * (hi.0 - lo.0).max(hi.1 - lo.1).max(1.0);
    let eps2 = eps * eps;
    for (i, h) in holes.iter().enumerate() {
        if loops_touch_2d(outer, h, eps2) || !pt_in_poly_2d(h[0], outer) {
            return Err(format!(
                "extrude2d hole {i} must lie strictly inside the outline (it touches or crosses it, or lies outside)"
            ));
        }
        for (j, g) in holes.iter().enumerate().take(i) {
            if loops_touch_2d(g, h, eps2) || pt_in_poly_2d(h[0], g) || pt_in_poly_2d(g[0], h) {
                return Err(format!(
                    "extrude2d holes {j} and {i} overlap or touch; merge them into one hole"
                ));
            }
        }
    }
    Ok(())
}

/// Extrude a 2D polygon with arbitrary inner holes along Z in `[z0, z1]` into a 100% watertight solid!
/// Uses mutual-visibility hole bridging (sorted by rightmost hole vertex) + ear-clipping triangulation.
pub fn make_extrude_2d_with_holes(
    outer_in: &[(f64, f64)],
    holes_in: &[Vec<(f64, f64)>],
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if outer_in.len() < 3 {
        return Err("extrude2d requires at least 3 outer polygon points".into());
    }
    if holes_in.len() > 32 {
        return Err("extrude2d exceeds maximum of 32 holes".into());
    }
    let (z_lo, z_hi) = if z0 <= z1 { (z0, z1) } else { (z1, z0) };
    if (z_hi - z_lo).abs() < 1e-6 {
        return Err("extrude2d height must be non-zero".into());
    }

    let mut outer = outer_in.to_vec();
    if poly_area_2d(&outer) < 0.0 {
        outer.reverse(); // CCW
    }

    let mut holes: Vec<Vec<(f64, f64)>> = Vec::with_capacity(holes_in.len());
    for h in holes_in {
        if h.len() < 3 {
            return Err("each hole polygon must have >= 3 points".into());
        }
        let mut hv = h.clone();
        if poly_area_2d(&hv) > 0.0 {
            hv.reverse(); // CW for inner holes
        }
        holes.push(hv);
    }
    check_holes_disjoint(&outer, &holes)?;

    // Add all bottom and top vertices directly to PolyMesh
    let mut m = PolyMesh::new();
    let mut bot_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());
    let mut top_loops: Vec<Vec<usize>> = Vec::with_capacity(1 + holes.len());

    let mut add_loop = |pts: &[(f64, f64)]| -> (Vec<usize>, Vec<usize>) {
        let mut bl = Vec::with_capacity(pts.len());
        let mut tl = Vec::with_capacity(pts.len());
        for &(x, y) in pts {
            bl.push(m.add_vert(Vec3::new(x, y, z_lo)));
            tl.push(m.add_vert(Vec3::new(x, y, z_hi)));
        }
        (bl, tl)
    };
    let (ob, ot) = add_loop(&outer);
    bot_loops.push(ob);
    top_loops.push(ot);
    for h in &holes {
        let (hb, ht) = add_loop(h);
        bot_loops.push(hb);
        top_loops.push(ht);
    }

    // Build side walls: outer (CCW -> outward) and inner holes (CW -> inward toward hole cavity!)
    for (li, (bl, tl)) in bot_loops.iter().zip(top_loops.iter()).enumerate() {
        let k = bl.len();
        let tag = if li == 0 { "side" } else { "hole" };
        for i in 0..k {
            let ni = (i + 1) % k;
            m.add_face(smallvec![bl[i], bl[ni], tl[ni], tl[i]], op_id, Some(tag));
        }
    }

    // Bridge all holes into the outer polygon (sorted descending by max-X vertex of each hole)
    let mut hole_order: Vec<(usize, usize, f64)> = holes
        .iter()
        .enumerate()
        .filter_map(|(hi, h)| {
            let (best_j, p) = h
                .iter()
                .enumerate()
                .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))?;
            Some((hi, best_j, p.0))
        })
        .collect();
    hole_order.sort_shared_by(|a, b| b.2.total_cmp(&a.2));

    let mut stitched_pts: Vec<(f64, f64)> = outer.clone();
    let mut stitched_top: Vec<usize> = top_loops[0].clone();
    let mut stitched_bot: Vec<usize> = bot_loops[0].clone();

    let all_holes: Vec<&[(f64, f64)]> = holes.iter().map(Vec::as_slice).collect();
    let mut pending: Vec<usize> = hole_order.iter().map(|h| h.0).collect();
    for (hi, h_start, _) in hole_order {
        pending.retain(|&p| p != hi);
        let h_pts = &holes[hi];
        let h_top = &top_loops[hi + 1];
        let h_bot = &bot_loops[hi + 1];
        let pend: Vec<&[(f64, f64)]> = pending.iter().map(|&p| holes[p].as_slice()).collect();
        let best_oi = choose_hole_bridge(&stitched_pts, h_pts, h_start, &pend, &outer, &all_holes);
        let sn = stitched_pts.len();

        // Splice hole loop (starting at h_start) into stitched polygon at best_oi
        let hn = h_pts.len();
        let mut new_pts = Vec::with_capacity(sn + hn + 2);
        let mut new_top = Vec::with_capacity(sn + hn + 2);
        let mut new_bot = Vec::with_capacity(sn + hn + 2);

        for i in 0..=best_oi {
            new_pts.push(stitched_pts[i]);
            new_top.push(stitched_top[i]);
            new_bot.push(stitched_bot[i]);
        }
        for k in 0..=hn {
            let idx = (h_start + k) % hn;
            new_pts.push(h_pts[idx]);
            new_top.push(h_top[idx]);
            new_bot.push(h_bot[idx]);
        }
        for i in best_oi..sn {
            new_pts.push(stitched_pts[i]);
            new_top.push(stitched_top[i]);
            new_bot.push(stitched_bot[i]);
        }
        stitched_pts = new_pts;
        stitched_top = new_top;
        stitched_bot = new_bot;
    }

    // Triangulate top cap (CCW -> +Z) and bottom cap (CW -> -Z)
    let top_tris = ear_clip_2d(&stitched_pts, &stitched_top);
    let bot_tris = ear_clip_2d(&stitched_pts, &stitched_bot);
    let s_top = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, z_hi), Vec3::Z));
    let s_bot = m.add_surface(AnalyticSurface::plane(Vec3::new(0.0, 0.0, z_lo), -Vec3::Z));
    let side_count = m.faces.len();
    for [a, b, c] in top_tris {
        let fi = m.add_face(smallvec![a, b, c], op_id, Some("top"));
        m.faces[fi].surface = Some(SurfaceRef::new(s_top, true));
    }
    for [a, b, c] in bot_tris {
        let fi = m.add_face(smallvec![a, c, b], op_id, Some("bottom"));
        m.faces[fi].surface = Some(SurfaceRef::new(s_bot, true));
    }
    m.ensure_outward_winding();
    let mut face_cursor = 0usize;
    tag_extrude_2d_loop_surfaces(&mut m, &outer, face_cursor, z_lo, z_hi);
    face_cursor += outer.len();
    for h in &holes {
        tag_extrude_2d_loop_surfaces(&mut m, h, face_cursor, z_lo, z_hi);
        face_cursor += h.len();
    }
    debug_assert_eq!(face_cursor, side_count);
    Ok(m)
}

/// Circumcircle `(cx, cy, r)` of three 2D points, or `None` if nearly collinear.
fn circumcircle_2d(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> Option<(f64, f64, f64)> {
    let ax = b.0 - a.0;
    let ay = b.1 - a.1;
    let bx = c.0 - a.0;
    let by = c.1 - a.1;
    let d = 2.0 * (ax * by - ay * bx);
    if d.abs() <= 1e-12 {
        return None;
    }
    let a2 = ax * ax + ay * ay;
    let b2 = bx * bx + by * by;
    let ux = (by * a2 - ay * b2) / d;
    let uy = (ax * b2 - bx * a2) / d;
    let r = ux.hypot(uy);
    if !r.is_finite() || r <= 1e-6 {
        return None;
    }
    Some((a.0 + ux, a.1 + uy, r))
}

/// Recognize full circles and circular arc runs (`>= 3` consecutive edges) on an extruded 2D loop
/// and tag their side quads with exact [`AnalyticSurface::Cylinder`] records, tagging remaining
/// straight walls as [`AnalyticSurface::Plane`] (#879).
pub(crate) fn tag_extrude_2d_loop_surfaces(
    m: &mut PolyMesh,
    pts: &[(f64, f64)],
    face_start: usize,
    z_lo: f64,
    z_hi: f64,
) {
    let k = pts.len();
    if k < 3 || face_start + k > m.faces.len() {
        return;
    }
    let z_mid = 0.5 * (z_lo + z_hi);
    let mut tagged = vec![false; k];

    // Fast path: full closed circular loop (e.g. circle2d with >= 8 segments).
    if k >= 8 {
        if let Some((cx, cy, r)) = circumcircle_2d(pts[0], pts[k / 3], pts[(2 * k) / 3]) {
            let tol = 1e-5 * r.max(1.0);
            let all_on = pts
                .iter()
                .all(|&(x, y)| ((x - cx).hypot(y - cy) - r).abs() <= tol);
            if all_on {
                let area = poly_area_2d(pts);
                let same_sense = area > 0.0;
                let sid = m.add_surface(AnalyticSurface::cylinder(
                    Vec3::new(cx, cy, z_mid),
                    Vec3::Z,
                    r,
                ));
                let sr = SurfaceRef::new(sid, same_sense);
                for f in m.faces.iter_mut().skip(face_start).take(k) {
                    f.surface = Some(sr);
                }
                return;
            }
        }
    }

    // General path: detect maximal circular arc runs of >= 3 consecutive chords (e.g. rect2d(r=),
    // fillet2d, slot2d, or cut2d(circle2d) notches).
    let edge_dir = |i: usize| -> (f64, f64, f64) {
        let a = pts[i];
        let b = pts[(i + 1) % k];
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let l = dx.hypot(dy);
        if l > 1e-12 {
            (dx / l, dy / l, l)
        } else {
            (0.0, 0.0, 0.0)
        }
    };
    let turn_angle = |v: usize| -> f64 {
        let (x0, y0, l0) = edge_dir((v + k - 1) % k);
        let (x1, y1, l1) = edge_dir(v);
        if l0 <= 1e-12 || l1 <= 1e-12 {
            return 0.0;
        }
        (x0 * y1 - y0 * x1).atan2(x0 * x1 + y0 * y1)
    };

    let min_ang = 0.5_f64.to_radians();
    let max_ang = 30.0_f64.to_radians();

    for seed in 0..k {
        if tagged[seed] {
            continue;
        }
        let v_mid = (seed + 1) % k;
        let ang = turn_angle(v_mid);
        if ang.abs() < min_ang || ang.abs() > max_ang {
            continue;
        }
        let (_, _, len_a) = edge_dir(seed);
        let (_, _, len_b) = edge_dir(v_mid);
        if len_a <= 1e-12 || len_b <= 1e-12 {
            continue;
        }
        let ratio = len_a.max(len_b) / len_a.min(len_b);
        if ratio > 1.25 {
            continue;
        }
        let p_prev = pts[seed];
        let p_cur = pts[v_mid];
        let p_next = pts[(v_mid + 1) % k];
        let Some((cx, cy, r)) = circumcircle_2d(p_prev, p_cur, p_next) else {
            continue;
        };
        let tol = 1e-5 * r.max(1.0);
        let turn_sign = ang.signum();
        let ref_len = 0.5 * (len_a + len_b);
        let ref_ang = ang.abs();
        let on_circle = |vi: usize| -> bool {
            let (x, y) = pts[vi];
            ((x - cx).hypot(y - cy) - r).abs() <= tol
        };
        let chord_ok = |clen: f64| -> bool {
            clen >= 0.75 * ref_len && clen <= 1.25 * ref_len
        };
        let turn_ok = |ta: f64| -> bool {
            ta * turn_sign > 0.0 && ta.abs() >= 0.75 * ref_ang && ta.abs() <= 1.25 * ref_ang
        };

        // Extend edge run backward and forward from `seed` while vertices stay on `(cx, cy, r)`,
        // chord lengths stay uniform, and consecutive chords turn consistently in `turn_sign`.
        let mut run: Vec<usize> = vec![seed];
        let mut cur_e = (seed + 1) % k;
        while run.len() < k && !tagged[cur_e] {
            let v_start = cur_e;
            let v_end = (cur_e + 1) % k;
            let (_, _, clen) = edge_dir(cur_e);
            if !on_circle(v_end) || !chord_ok(clen) || !turn_ok(turn_angle(v_start)) {
                break;
            }
            run.push(cur_e);
            cur_e = (cur_e + 1) % k;
        }
        let mut prev_e = (seed + k - 1) % k;
        while run.len() < k && !tagged[prev_e] && !run.contains(&prev_e) {
            let v_start = prev_e;
            let v_end = (prev_e + 1) % k;
            let (_, _, clen) = edge_dir(prev_e);
            if !on_circle(v_start) || !chord_ok(clen) || !turn_ok(turn_angle(v_end)) {
                break;
            }
            run.insert(0, prev_e);
            prev_e = (prev_e + k - 1) % k;
        }

        if run.len() >= 3 {
            let same_sense = turn_sign > 0.0;
            let sid = m.add_surface(AnalyticSurface::cylinder(
                Vec3::new(cx, cy, z_mid),
                Vec3::Z,
                r,
            ));
            let sr = SurfaceRef::new(sid, same_sense);
            for ei in run {
                tagged[ei] = true;
                m.faces[face_start + ei].surface = Some(sr);
            }
        }
    }

    for (ei, &is_tagged) in tagged.iter().enumerate() {
        if is_tagged {
            continue;
        }
        let fi = face_start + ei;
        let n = m.face_normal(fi);
        if n.len_sq() > 0.5 {
            let p0 = m.verts[m.faces[fi].verts[0]];
            let sid = m.add_surface(AnalyticSurface::plane(p0, n));
            m.faces[fi].surface = Some(SurfaceRef::new(sid, true));
        }
    }
}

/// End-cap style for open [`make_sweep_advanced_ex`] and [`make_tube_tapered`] solids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SweepCap {
    /// Planar start and end caps (or a single watertight apex when an endpoint scale is `0`).
    #[default]
    Flat,
    /// Smooth hemispherical dome caps on both open ends (when endpoint scale > 0).
    Round,
    /// Planar start cap and smooth dome end cap (when end scale > 0).
    RoundTip,
}

/// Evaluate Fritsch-Carlson monotone piecewise cubic Hermite (PCHIP) scale factors across
/// `n_rings` path stations without negative overshoot.
pub fn eval_pchip_scales(
    scales: &[f64],
    n_rings: usize,
    closed: bool,
    what: &str,
) -> Result<Vec<f64>, String> {
    if scales.is_empty() {
        return Err(format!("{what}: scales list must not be empty"));
    }
    if scales.len() > 256 {
        return Err(format!("{what}: scales list exceeds 256 entries"));
    }
    if scales.iter().any(|s| !s.is_finite() || *s < 0.0) {
        return Err(format!(
            "{what}: scales must be finite non-negative numbers"
        ));
    }
    let out: Vec<f64> = if scales.len() == n_rings {
        scales.to_vec()
    } else if scales.len() == 1 {
        vec![scales[0]; n_rings]
    } else if scales.len() == 2 {
        (0..n_rings)
            .map(|i| {
                let u = (i as f64) / ((n_rings - 1).max(1) as f64);
                (scales[0] + (scales[1] - scales[0]) * u).max(0.0)
            })
            .collect()
    } else {
        let m = scales.len();
        let h = 1.0 / ((m - 1) as f64);
        let d: Vec<f64> = (0..(m - 1)).map(|k| (scales[k + 1] - scales[k]) / h).collect();
        let mut tang = vec![0.0f64; m];
        for k in 1..(m - 1) {
            if d[k - 1] * d[k] > 0.0 {
                tang[k] = 2.0 / (1.0 / d[k - 1] + 1.0 / d[k]);
            }
        }
        // Shape-preserving Fritsch-Carlson one-sided endpoint tangents.
        let end_tangent = |d0: f64, d1: f64| -> f64 {
            let mut t = 1.5 * d0 - 0.5 * d1;
            if t * d0 <= 0.0 {
                t = 0.0;
            } else if d0 * d1 <= 0.0 && t.abs() > 3.0 * d0.abs() {
                t = 3.0 * d0;
            }
            t
        };
        tang[0] = end_tangent(d[0], d[1]);
        tang[m - 1] = end_tangent(d[m - 2], d[m - 3]);
        (0..n_rings)
            .map(|i| {
                let u = (i as f64) / ((n_rings - 1).max(1) as f64);
                let seg = ((u / h).floor() as usize).min(m - 2);
                let s = ((u - (seg as f64) * h) / h).clamp(0.0, 1.0);
                let s2 = s * s;
                let s3 = s2 * s;
                let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
                let h10 = s3 - 2.0 * s2 + s;
                let h01 = -2.0 * s3 + 3.0 * s2;
                let h11 = s3 - s2;
                (h00 * scales[seg] + h10 * h * tang[seg] + h01 * scales[seg + 1] + h11 * h * tang[seg + 1])
                    .max(0.0)
            })
            .collect()
    };

    if closed {
        if out.iter().any(|&s| s <= 1e-6) {
            return Err(format!(
                "{what}: closed loop requires all profile scales > 0"
            ));
        }
    } else {
        if out.iter().all(|&s| s <= 1e-6) {
            return Err(format!("{what}: at least one profile scale must be > 0"));
        }
        if n_rings > 2 && out[1..(n_rings - 1)].iter().any(|&s| s <= 1e-6) {
            return Err(format!(
                "{what}: interior profile scales must be > 0 (only open endpoints may taper to 0)"
            ));
        }
    }
    Ok(out)
}

/// Add a watertight hemispherical dome cap onto an open sweep/tube ring.
fn add_round_cap(
    m: &mut PolyMesh,
    ring: &[usize],
    center: Vec3,
    outward_dir: Vec3,
    is_start: bool,
    op_id: u32,
    tag: &'static str,
) {
    let np = ring.len();
    if np < 3 {
        return;
    }
    let offsets: Vec<Vec3> = ring.iter().map(|&vi| m.verts[vi] - center).collect();
    let cap_r = offsets.iter().map(|v| v.len()).sum::<f64>() / (np as f64);
    if !cap_r.is_finite() || cap_r <= 1e-9 {
        return;
    }
    const DOME_STEPS: usize = 4;
    let mut prev: Vec<usize> = ring.to_vec();
    for step in 1..DOME_STEPS {
        let phi = std::f64::consts::FRAC_PI_2 * (step as f64 / DOME_STEPS as f64);
        let (sp, cp) = phi.sin_cos();
        let next: Vec<usize> = offsets
            .iter()
            .map(|&off| m.add_vert(center + off * cp + outward_dir * (cap_r * sp)))
            .collect();
        for j in 0..np {
            let nj = (j + 1) % np;
            let quad = if is_start {
                smallvec![next[j], prev[j], prev[nj], next[nj]]
            } else {
                smallvec![prev[j], next[j], next[nj], prev[nj]]
            };
            m.add_face(quad, op_id, Some(tag));
        }
        prev = next;
    }
    let pole = m.add_vert(center + outward_dir * cap_r);
    for j in 0..np {
        let nj = (j + 1) % np;
        let tri = if is_start {
            smallvec![pole, prev[j], prev[nj]]
        } else {
            smallvec![prev[j], pole, prev[nj]]
        };
        m.add_face(tri, op_id, Some(tag));
    }
}

/// Advanced 3D rail sweep supporting linear taper (`scale_end`) and progressive twist (`twist_deg`).
pub fn make_sweep_advanced(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    scale_end: f64,
    twist_deg: f64,
    closed: bool,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_sweep_advanced_with_up(profile_2d, path, scale_end, twist_deg, closed, None, op_id)
}

/// Advanced 3D rail sweep supporting linear taper (`scale_end`), progressive twist (`twist_deg`),
/// and an optional upright reference direction `up`.
pub fn make_sweep_advanced_with_up(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    scale_end: f64,
    twist_deg: f64,
    closed: bool,
    up: Option<Vec3>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    make_sweep_advanced_ex(
        profile_2d,
        path,
        scale_end,
        None,
        twist_deg,
        closed,
        up,
        SweepCap::Flat,
        op_id,
    )
}

/// Full-featured 3D rail sweep supporting PCHIP `scales`, zero-scale watertight apexes,
/// linear taper (`scale_end` down to `0`), progressive twist, upright reference `up`, and
/// `flat`/`round`/`round_tip` end caps.
#[expect(
    clippy::too_many_arguments,
    reason = "sweep configuration combines profile, path, taper/scales, twist, upright frame, cap style, and op_id"
)]
pub fn make_sweep_advanced_ex(
    profile_2d: &[(f64, f64)],
    path: &[Vec3],
    scale_end: f64,
    scales: Option<&[f64]>,
    twist_deg: f64,
    closed: bool,
    up: Option<Vec3>,
    cap: SweepCap,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if profile_2d.len() < 3 {
        return Err("sweep requires >= 3 profile points".into());
    }
    if path.len() < 2 {
        return Err("sweep requires >= 2 path points".into());
    }
    if path.len() > 256 {
        return Err("sweep path exceeds 256 points".into());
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
    let mut prof = profile_2d.to_vec();
    let area = poly_area_2d(&prof);
    if !area.is_finite() || area.abs() <= 1e-12 {
        return Err("sweep requires a non-degenerate 2D profile with non-zero area".into());
    }
    if area < 0.0 {
        prof.reverse();
    }
    let n = path.len();
    let ring_scales = if let Some(sc_list) = scales {
        eval_pchip_scales(sc_list, n, closed, "sweep")?
    } else {
        if !scale_end.is_finite() || scale_end < 0.0 {
            return Err(format!(
                "sweep scale_end must be finite and >= 0 (got {scale_end})"
            ));
        }
        let sc_end = scale_end.min(100.0);
        if closed && sc_end <= 1e-6 {
            return Err("sweep: closed loop requires scale_end > 0".into());
        }
        (0..n)
            .map(|i| {
                let u = (i as f64) / ((n - 1).max(1) as f64);
                (1.0 + (sc_end - 1.0) * u).max(0.0)
            })
            .collect()
    };

    let start_apex = !closed && ring_scales[0] <= 1e-6;
    let end_apex = !closed && ring_scales[n - 1] <= 1e-6;
    if start_apex && end_apex && n < 3 {
        return Err("sweep cannot taper both endpoints to 0 on a 2-point path".into());
    }

    let mut m = PolyMesh::new();
    let twist_rad = twist_deg.to_radians();
    let rings = crate::primitives::add_sweep_rings(
        &mut m,
        path,
        closed,
        Vec3::Z,
        up,
        "sweep",
        &|i| {
            if (i == 0 && start_apex) || (i == n - 1 && end_apex) {
                return vec![(0.0, 0.0)];
            }
            let u = (i as f64) / ((n - 1).max(1) as f64);
            let sc = ring_scales[i];
            let (st, ct) = (twist_rad * u).sin_cos();
            prof.iter()
                .map(|&(px, py)| ((px * ct - py * st) * sc, (px * st + py * ct) * sc))
                .collect()
        },
    )?;

    let seg_count = if closed { n } else { n - 1 };
    let np = prof.len();
    for i in 0..seg_count {
        let ni = (i + 1) % n;
        let a_apex = rings[i].len() == 1;
        let b_apex = rings[ni].len() == 1;
        for j in 0..np {
            let nj = (j + 1) % np;
            if a_apex {
                m.add_face(
                    smallvec![rings[i][0], rings[ni][j], rings[ni][nj]],
                    op_id,
                    Some("sweep"),
                );
            } else if b_apex {
                m.add_face(
                    smallvec![rings[i][j], rings[ni][0], rings[i][nj]],
                    op_id,
                    Some("sweep"),
                );
            } else {
                m.add_face(
                    smallvec![rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]],
                    op_id,
                    Some("sweep"),
                );
            }
        }
    }
    if !closed {
        if !start_apex {
            if cap == SweepCap::Round {
                let d_start = (path[0] - path[1]).normalized();
                add_round_cap(&mut m, &rings[0], path[0], d_start, true, op_id, "cap_start");
            } else {
                let start_cap: SmallVec<[usize; 4]> = rings[0].iter().copied().collect();
                m.add_face(start_cap, op_id, Some("cap_start"));
            }
        }
        if !end_apex {
            if matches!(cap, SweepCap::Round | SweepCap::RoundTip) {
                let d_end = (path[n - 1] - path[n - 2]).normalized();
                add_round_cap(
                    &mut m,
                    &rings[n - 1],
                    path[n - 1],
                    d_end,
                    false,
                    op_id,
                    "cap_end",
                );
            } else {
                let end_cap: SmallVec<[usize; 4]> = rings[n - 1].iter().rev().copied().collect();
                m.add_face(end_cap, op_id, Some("cap_end"));
            }
        }
    }
    m.ensure_outward_winding();
    crate::primitives::tag_sweep_or_loft_planar_surfaces(&mut m);
    Ok(m)
}

/// Tapered / capped 3D circular tube supporting `scale_end` (down to `0`), PCHIP `scales`,
/// and `flat` / `round` / `round_tip` end caps.
#[expect(
    clippy::too_many_arguments,
    reason = "tapered tube mirrors make_tube arguments plus scale_end, scales, and cap style"
)]
pub fn make_tube_tapered(
    points: &[Vec3],
    radius: f64,
    ring_segs: usize,
    closed: bool,
    scale_end: f64,
    scales: Option<&[f64]>,
    cap: SweepCap,
    op_id: u32,
) -> Result<PolyMesh, String> {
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
    let ring_segs = ring_segs.clamp(6, 64);
    let circle: Vec<(f64, f64)> = (0..ring_segs)
        .map(|j| {
            let a = std::f64::consts::TAU * (j as f64) / (ring_segs as f64);
            let (s, c) = a.sin_cos();
            (radius * c, radius * s)
        })
        .collect();
    make_sweep_advanced_ex(
        &circle,
        &cleaned,
        scale_end,
        scales,
        0.0,
        closed,
        None,
        cap,
        op_id,
    )
}
