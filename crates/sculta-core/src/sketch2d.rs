//! Pure-Rust 2D parametric sketch primitives, corner fillets/chamfers, polygon offsets,
//! and exact planar-arrangement 2D polygon booleans (`union_2d`, `cut_2d`, `intersect_2d`).
//!
//! All primitives return clean counter-clockwise (CCW) closed 2D loops `Vec<(f64, f64)>`
//! directly usable in `extrude2d`, `sweep`, `loft`, and `revolve`.

use crate::sorting::SharedSort as _;
use crate::curves::make_extrude_2d_with_holes;
use crate::mesh::PolyMesh;
use crate::primitives::make_extrude_2d;
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

/// 2D point `(x, y)`.
pub type Pt2 = (f64, f64);

/// 2D boolean operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp2d {
    Union,
    Difference,
    Intersection,
}

/// Corner join style for 2D polygon offsetting (`offset_2d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JoinStyle2d {
    #[default]
    Miter,
    Round,
}

impl JoinStyle2d {
    /// Parse a join style name (`"miter"` or `"round"`).
    ///
    /// # Errors
    /// Returns an error string on unrecognized names.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "miter" | "sharp" => Ok(Self::Miter),
            "round" | "arc" => Ok(Self::Round),
            other => Err(format!(
                "offset2d: unknown join '{other}' (expected \"miter\" or \"round\")"
            )),
        }
    }
}

/// Signed area of a closed 2D polygon (positive = CCW, negative = CW).
#[must_use]
pub fn signed_area_2d(poly: &[Pt2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut a2 = 0.0;
    for i in 0..poly.len() {
        let (x0, y0) = poly[i];
        let (x1, y1) = poly[(i + 1) % poly.len()];
        a2 += x0 * y1 - x1 * y0;
    }
    0.5 * a2
}

/// Remove consecutive duplicate and non-finite vertices from a closed 2D polygon.
#[must_use]
pub fn clean_loop_2d(pts: &[Pt2]) -> Vec<Pt2> {
    let mut out: Vec<Pt2> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if let Some(&(px, py)) = out.last() {
            if (x - px).hypot(y - py) < 1e-9 {
                continue;
            }
        }
        out.push((x, y));
    }
    while out.len() >= 2 {
        let a = out[0];
        let b = out[out.len() - 1];
        if (a.0 - b.0).hypot(a.1 - b.1) < 1e-9 {
            out.pop();
        } else {
            break;
        }
    }
    out
}

/// Even-odd ray-casting point-in-polygon test for a single closed 2D loop.
#[must_use]
pub fn point_in_loop_2d(p: Pt2, poly: &[Pt2]) -> bool {
    let mut inside = false;
    let mut j = poly.len().saturating_sub(1);
    for i in 0..poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let crosses = (yi > p.1) != (yj > p.1);
        if crosses {
            let x_int = (xj - xi) * (p.1 - yi) / (yj - yi) + xi;
            if p.0 < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Even-odd point-in-region test for a multi-loop 2D region (outer contours + holes).
#[must_use]
pub fn point_in_region_2d(p: Pt2, loops: &[Vec<Pt2>]) -> bool {
    let mut inside = false;
    for lp in loops {
        if point_in_loop_2d(p, lp) {
            inside = !inside;
        }
    }
    inside
}

// ===========================================================================
// 1. 2D Sketch Primitives
// ===========================================================================

/// Centered 2D rectangle of width `w` and height `h` at `center`, with optional corner radius `r`.
///
/// # Errors
/// Returns an error if dimensions are non-positive or non-finite.
pub fn rect_2d(w: f64, h: f64, center: Pt2, radius: f64, segs: usize) -> Result<Vec<Pt2>, String> {
    if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return Err(format!("rect2d: w and h must be > 0 (got w={w}, h={h})"));
    }
    if !center.0.is_finite() || !center.1.is_finite() {
        return Err("rect2d: center must be finite".into());
    }
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!("rect2d: radius must be >= 0 (got {radius})"));
    }
    let (cx, cy) = center;
    let hw = 0.5 * w;
    let hh = 0.5 * h;
    let base = vec![
        (cx - hw, cy - hh),
        (cx + hw, cy - hh),
        (cx + hw, cy + hh),
        (cx - hw, cy + hh),
    ];
    if radius > 1e-9 {
        fillet_2d(&base, radius, segs.clamp(2, 256))
    } else {
        Ok(base)
    }
}

/// Closed 2D CCW circle of radius `r` centered at `center`.
///
/// # Errors
/// Returns an error if `r <= 0` or non-finite.
pub fn circle_2d(r: f64, center: Pt2, segs: usize) -> Result<Vec<Pt2>, String> {
    if !r.is_finite() || r <= 0.0 {
        return Err(format!("circle2d: r must be > 0 (got {r})"));
    }
    if !center.0.is_finite() || !center.1.is_finite() {
        return Err("circle2d: center must be finite".into());
    }
    let n = segs.clamp(3, crate::primitives::MAX_CHORD_SEGS);
    Ok((0..n)
        .map(|i| {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            (center.0 + r * a.cos(), center.1 + r * a.sin())
        })
        .collect())
}

/// Closed 2D CCW ellipse with semi-axes `(rx, ry)` centered at `center`.
///
/// # Errors
/// Returns an error if `rx <= 0` or `ry <= 0` or non-finite.
pub fn ellipse_2d(rx: f64, ry: f64, center: Pt2, segs: usize) -> Result<Vec<Pt2>, String> {
    if !rx.is_finite() || !ry.is_finite() || rx <= 0.0 || ry <= 0.0 {
        return Err(format!(
            "ellipse2d: rx and ry must be > 0 (got rx={rx}, ry={ry})"
        ));
    }
    if !center.0.is_finite() || !center.1.is_finite() {
        return Err("ellipse2d: center must be finite".into());
    }
    let n = segs.clamp(6, crate::primitives::MAX_CHORD_SEGS);
    Ok((0..n)
        .map(|i| {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            (center.0 + rx * a.cos(), center.1 + ry * a.sin())
        })
        .collect())
}

/// Closed 2D CCW stadium/pill slot along X with overall `length >= width` and `width > 0`.
///
/// # Errors
/// Returns an error if `length < width` or dimensions are non-positive.
pub fn slot_2d(length: f64, width: f64, center: Pt2, segs: usize) -> Result<Vec<Pt2>, String> {
    if !length.is_finite() || !width.is_finite() || length <= 0.0 || width <= 0.0 {
        return Err(format!(
            "slot2d: length and width must be > 0 (got length={length}, width={width})"
        ));
    }
    if length + 1e-9 < width {
        return Err(format!(
            "slot2d: overall length ({length}) must be >= width ({width})"
        ));
    }
    if !center.0.is_finite() || !center.1.is_finite() {
        return Err("slot2d: center must be finite".into());
    }
    let r = 0.5 * width;
    let half_straight = 0.5 * (length - width).max(0.0);
    if half_straight <= 1e-9 {
        return circle_2d(r, center, segs.max(12) * 2);
    }
    let arc_steps = segs.clamp(4, 64);
    let mut pts = Vec::with_capacity(arc_steps * 2 + 2);
    // Right semicircle: -pi/2 -> +pi/2 around (cx + half_straight, cy)
    for i in 0..=arc_steps {
        let a = -0.5 * PI + PI * (i as f64) / (arc_steps as f64);
        pts.push((
            center.0 + half_straight + r * a.cos(),
            center.1 + r * a.sin(),
        ));
    }
    // Left semicircle: +pi/2 -> 3*pi/2 around (cx - half_straight, cy)
    for i in 0..=arc_steps {
        let a = 0.5 * PI + PI * (i as f64) / (arc_steps as f64);
        pts.push((
            center.0 - half_straight + r * a.cos(),
            center.1 + r * a.sin(),
        ));
    }
    Ok(clean_loop_2d(&pts))
}

/// Closed 2D CCW regular n-gon inscribed in circle of radius `r`, rotated by `rot_deg`.
///
/// # Errors
/// Returns an error if `sides < 3` or `r <= 0`.
pub fn regpoly_2d(sides: usize, r: f64, center: Pt2, rot_deg: f64) -> Result<Vec<Pt2>, String> {
    if !(3..=256).contains(&sides) {
        return Err(format!("regpoly2d: sides must be in 3..=256 (got {sides})"));
    }
    if !r.is_finite() || r <= 0.0 {
        return Err(format!("regpoly2d: r must be > 0 (got {r})"));
    }
    if !center.0.is_finite() || !center.1.is_finite() || !rot_deg.is_finite() {
        return Err("regpoly2d: center and rot must be finite".into());
    }
    let rot = rot_deg.to_radians();
    Ok((0..sides)
        .map(|i| {
            let a = rot + 2.0 * PI * (i as f64) / (sides as f64);
            (center.0 + r * a.cos(), center.1 + r * a.sin())
        })
        .collect())
}

// ===========================================================================
// 2. 2D Corner Fillets, Chamfers & Offsets
// ===========================================================================

/// Round every corner of a closed 2D polygon by `radius` (clamped safely per corner so
/// adjacent fillets never overlap or self-intersect). Handles both convex and concave corners.
///
/// # Errors
/// Returns an error if `pts` has fewer than 3 vertices or `radius < 0`.
pub fn fillet_2d(pts: &[Pt2], radius: f64, segs: usize) -> Result<Vec<Pt2>, String> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!("fillet2d: radius must be >= 0 (got {radius})"));
    }
    let loop_pts = clean_loop_2d(pts);
    let n = loop_pts.len();
    if n < 3 {
        return Err("fillet2d: polygon requires at least 3 distinct vertices".into());
    }
    if radius <= 1e-9 {
        return Ok(loop_pts);
    }

    let arc_segs = segs.clamp(2, 256);
    let mut out = Vec::with_capacity(n * (arc_segs + 1));

    for i in 0..n {
        let prev = loop_pts[(i + n - 1) % n];
        let curr = loop_pts[i];
        let next = loop_pts[(i + 1) % n];

        let v1 = (prev.0 - curr.0, prev.1 - curr.1);
        let v2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = v1.0.hypot(v1.1);
        let l2 = v2.0.hypot(v2.1);
        if l1 < 1e-9 || l2 < 1e-9 {
            out.push(curr);
            continue;
        }
        let u1 = (v1.0 / l1, v1.1 / l1);
        let u2 = (v2.0 / l2, v2.1 / l2);
        let dot = (u1.0 * u2.0 + u1.1 * u2.1).clamp(-1.0, 1.0);
        let cross = u1.0 * u2.1 - u1.1 * u2.0; // >0 means right turn, <0 means left turn
        let angle = dot.acos(); // interior angle between u1 and u2 in [0, pi]
        if angle < 1e-3 || (PI - angle) < 1e-3 || cross.abs() < 1e-9 {
            out.push(curr);
            continue;
        }

        let half = 0.5 * angle;
        let max_t = 0.48 * l1.min(l2);
        let req_t = radius / half.tan();
        let t = req_t.min(max_t);
        let eff_r = t * half.tan();
        if eff_r <= 1e-9 {
            out.push(curr);
            continue;
        }

        let t1 = (curr.0 + u1.0 * t, curr.1 + u1.1 * t);
        let t2 = (curr.0 + u2.0 * t, curr.1 + u2.1 * t);

        // Bisector from curr toward fillet center
        let bx = u1.0 + u2.0;
        let by = u1.1 + u2.1;
        let bl = bx.hypot(by);
        if bl < 1e-12 {
            out.push(curr);
            continue;
        }
        let dist_c = eff_r / half.sin();
        let center = (curr.0 + (bx / bl) * dist_c, curr.1 + (by / bl) * dist_c);

        let a1 = (t1.1 - center.1).atan2(t1.0 - center.0);
        let a2 = (t2.1 - center.1).atan2(t2.0 - center.0);
        let mut sweep = a2 - a1;
        // Shortest arc between tangent points (always < pi)
        if sweep > PI {
            sweep -= 2.0 * PI;
        } else if sweep < -PI {
            sweep += 2.0 * PI;
        }

        for k in 0..=arc_segs {
            let a = a1 + sweep * (k as f64) / (arc_segs as f64);
            out.push((center.0 + eff_r * a.cos(), center.1 + eff_r * a.sin()));
        }
    }

    Ok(clean_loop_2d(&out))
}

/// Chamfer every corner of a closed 2D polygon by setback distance `dist` (clamped safely).
///
/// # Errors
/// Returns an error if `pts` has fewer than 3 vertices or `dist < 0`.
pub fn chamfer_2d(pts: &[Pt2], dist: f64) -> Result<Vec<Pt2>, String> {
    if !dist.is_finite() || dist < 0.0 {
        return Err(format!("chamfer2d: dist must be >= 0 (got {dist})"));
    }
    let loop_pts = clean_loop_2d(pts);
    let n = loop_pts.len();
    if n < 3 {
        return Err("chamfer2d: polygon requires at least 3 distinct vertices".into());
    }
    if dist <= 1e-9 {
        return Ok(loop_pts);
    }

    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let prev = loop_pts[(i + n - 1) % n];
        let curr = loop_pts[i];
        let next = loop_pts[(i + 1) % n];
        let v1 = (prev.0 - curr.0, prev.1 - curr.1);
        let v2 = (next.0 - curr.0, next.1 - curr.1);
        let l1 = v1.0.hypot(v1.1);
        let l2 = v2.0.hypot(v2.1);
        if l1 < 1e-9 || l2 < 1e-9 {
            out.push(curr);
            continue;
        }
        let d = dist.min(0.48 * l1.min(l2));
        out.push((curr.0 + v1.0 * (d / l1), curr.1 + v1.1 * (d / l1)));
        out.push((curr.0 + v2.0 * (d / l2), curr.1 + v2.1 * (d / l2)));
    }
    Ok(clean_loop_2d(&out))
}

/// Offset a closed 2D polygon outward (`delta > 0`) or inward (`delta < 0`), returning
/// cleaned non-self-intersecting output loop(s).
///
/// # Errors
/// Returns an error if `pts` is degenerate or the inward offset collapses the polygon completely.
pub fn offset_2d(
    pts: &[Pt2],
    delta: f64,
    join: JoinStyle2d,
    segs: usize,
) -> Result<Vec<Vec<Pt2>>, String> {
    if !delta.is_finite() {
        return Err(format!("offset2d: delta must be finite (got {delta})"));
    }
    let mut poly = clean_loop_2d(pts);
    if poly.len() < 3 || signed_area_2d(&poly).abs() <= 1e-12 {
        return Err("offset2d: polygon is degenerate".into());
    }
    let was_cw = signed_area_2d(&poly) < 0.0;
    if was_cw {
        poly.reverse();
    }
    if delta.abs() <= 1e-9 {
        if was_cw {
            poly.reverse();
        }
        return Ok(vec![poly]);
    }

    let n = poly.len();
    let mut raw: Vec<Pt2> = Vec::with_capacity(n * 3);
    let arc_segs = segs.clamp(2, 32);

    // Outward right-hand normal of CCW edge (a -> b) is (dy/l, -dx/l).
    let edge_normal = |a: Pt2, b: Pt2| -> Option<Pt2> {
        let dx = b.0 - a.0;
        let dy = b.1 - a.1;
        let l = dx.hypot(dy);
        if l < 1e-12 {
            None
        } else {
            Some((dy / l, -dx / l))
        }
    };

    for i in 0..n {
        let prev = poly[(i + n - 1) % n];
        let curr = poly[i];
        let next = poly[(i + 1) % n];
        let (Some(n1), Some(n2)) = (edge_normal(prev, curr), edge_normal(curr, next)) else {
            continue;
        };
        let p1 = (curr.0 + n1.0 * delta, curr.1 + n1.1 * delta);
        let p2 = (curr.0 + n2.0 * delta, curr.1 + n2.1 * delta);
        let cross = n1.0 * n2.1 - n1.1 * n2.0; // >0 = convex corner for CCW poly
        let is_outer_corner = (delta > 0.0 && cross > 1e-5) || (delta < 0.0 && cross < -1e-5);

        if is_outer_corner && join == JoinStyle2d::Round {
            let a1 = (p1.1 - curr.1).atan2(p1.0 - curr.0);
            let a2 = (p2.1 - curr.1).atan2(p2.0 - curr.0);
            let mut sweep = a2 - a1;
            if delta > 0.0 {
                if sweep < -1e-9 {
                    sweep += 2.0 * PI;
                }
            } else if sweep > 1e-9 {
                sweep -= 2.0 * PI;
            }
            if sweep.abs() < 1e-6 {
                raw.push(p1);
            } else {
                let r = delta.abs();
                let segs_here = ((sweep.abs() / (0.5 * PI)) * (arc_segs as f64))
                    .ceil()
                    .clamp(1.0, arc_segs as f64) as usize;
                for k in 0..=segs_here {
                    let a = a1 + sweep * (k as f64) / (segs_here as f64);
                    raw.push((curr.0 + r * a.cos(), curr.1 + r * a.sin()));
                }
            }
        } else {
            // Miter intersection of shifted edge lines (with miter-limit fallback to bevel).
            let d1 = (curr.0 - prev.0, curr.1 - prev.1);
            let d2 = (next.0 - curr.0, next.1 - curr.1);
            let denom = d1.0 * d2.1 - d1.1 * d2.0;
            if denom.abs() > 1e-12 {
                let diff = (p2.0 - p1.0, p2.1 - p1.1);
                let t = (diff.0 * d2.1 - diff.1 * d2.0) / denom;
                let miter = (p1.0 + d1.0 * t, p1.1 + d1.1 * t);
                let miter_dist = (miter.0 - curr.0).hypot(miter.1 - curr.1);
                if miter_dist <= delta.abs() * 4.0 {
                    raw.push(miter);
                } else {
                    raw.push(p1);
                    raw.push(p2);
                }
            } else {
                raw.push(p1);
            }
        }
    }

    let cleaned = clean_loop_2d(&raw);
    if cleaned.len() < 3 {
        return Err("offset2d: offset collapsed polygon to empty".into());
    }

    // Resolve any self-intersections (common on inward offsets) via planar arrangement winding filter!
    let mut loops = resolve_self_intersections_2d(&cleaned, delta < 0.0, &poly, delta);
    if loops.is_empty() {
        return Err("offset2d: offset collapsed polygon to empty".into());
    }
    if was_cw {
        for lp in &mut loops {
            lp.reverse();
        }
    }
    Ok(loops)
}

fn dist_pt_to_seg_2d(p: Pt2, a: Pt2, b: Pt2) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let l2 = dx * dx + dy * dy;
    if l2 < 1e-24 {
        return (p.0 - a.0).hypot(p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0);
    let qx = a.0 + dx * t;
    let qy = a.1 + dy * t;
    (p.0 - qx).hypot(p.1 - qy)
}

fn min_dist_to_poly_boundary(p: Pt2, poly: &[Pt2]) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..poly.len() {
        let d = dist_pt_to_seg_2d(p, poly[i], poly[(i + 1) % poly.len()]);
        if d < best {
            best = d;
        }
    }
    best
}

/// Exact topological winding number of `p` with respect to a closed 2D loop `poly`
/// (positive for CCW interior, zero for exterior, negative for CW inverted loops).
fn winding_number_2d(p: Pt2, poly: &[Pt2]) -> i32 {
    let mut wn = 0i32;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if a.1 <= p.1 {
            if b.1 > p.1 {
                let is_left = (b.0 - a.0) * (p.1 - a.1) - (p.0 - a.0) * (b.1 - a.1);
                if is_left > 0.0 {
                    wn += 1;
                }
            }
        } else if b.1 <= p.1 {
            let is_left = (b.0 - a.0) * (p.1 - a.1) - (p.0 - a.0) * (b.1 - a.1);
            if is_left < 0.0 {
                wn -= 1;
            }
        }
    }
    wn
}

fn resolve_self_intersections_2d(
    raw: &[Pt2],
    inward: bool,
    orig_ccw: &[Pt2],
    delta: f64,
) -> Vec<Vec<Pt2>> {
    // Fast path: if no segments cross and signed area is positive, return directly.
    let mut segs: Vec<(Pt2, Pt2)> = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        segs.push((raw[i], raw[(i + 1) % raw.len()]));
    }
    let mut has_crossing = false;
    'outer: for i in 0..segs.len() {
        for j in (i + 2)..segs.len() {
            if i == 0 && j == segs.len() - 1 {
                continue;
            }
            if seg_intersection_params(segs[i].0, segs[i].1, segs[j].0, segs[j].1).is_some() {
                has_crossing = true;
                break 'outer;
            }
        }
    }
    let abs_d = delta.abs();
    let loop_satisfies_inward = |lp: &[Pt2]| -> bool {
        let min_req = abs_d * (1.0 - 2e-2);
        for i in 0..lp.len() {
            let a = lp[i];
            let b = lp[(i + 1) % lp.len()];
            let mid = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
            if !point_in_loop_2d(mid, orig_ccw)
                || min_dist_to_poly_boundary(mid, orig_ccw) + 1e-6 < min_req
            {
                return false;
            }
        }
        true
    };
    if !has_crossing && signed_area_2d(raw) > 1e-10 && (!inward || loop_satisfies_inward(raw)) {
        return vec![raw.to_vec()];
    }

    // Use planar arrangement with exact topological winding number:
    // - Outward: keep union of positive-winding regions of `raw` and `orig_ccw` (absorbs reflex
    //   self-intersection pinches while rejecting negative-winding inverted loops).
    // - Inward: keep positive-winding regions of `raw` inside `orig_ccw`, then filter out any
    //   double-inverted ghost loops that crossed past the polygon's medial axis.
    let classify = |p: Pt2| -> bool {
        if inward {
            point_in_loop_2d(p, orig_ccw)
                && winding_number_2d(p, raw) > 0
                && min_dist_to_poly_boundary(p, orig_ccw) >= abs_d * 0.98
        } else {
            point_in_loop_2d(p, orig_ccw) || winding_number_2d(p, raw) > 0
        }
    };
    let loops = extract_arrangement_loops(&segs, &classify);
    if inward {
        loops
            .into_iter()
            .filter(|lp| loop_satisfies_inward(lp))
            .collect()
    } else {
        loops
    }
}

// ===========================================================================
// 3. Exact Planar-Arrangement 2D Polygon Booleans
// ===========================================================================

fn seg_intersection_params(a0: Pt2, a1: Pt2, b0: Pt2, b1: Pt2) -> Option<(f64, f64)> {
    let r = (a1.0 - a0.0, a1.1 - a0.1);
    let s = (b1.0 - b0.0, b1.1 - b0.1);
    let rxs = r.0 * s.1 - r.1 * s.0;
    if rxs.abs() < 1e-14 {
        return None;
    }
    let qp = (b0.0 - a0.0, b0.1 - a0.1);
    let t = (qp.0 * s.1 - qp.1 * s.0) / rxs;
    let u = (qp.0 * r.1 - qp.1 * r.0) / rxs;
    if (-1e-9..=1.0 + 1e-9).contains(&t) && (-1e-9..=1.0 + 1e-9).contains(&u) {
        Some((t.clamp(0.0, 1.0), u.clamp(0.0, 1.0)))
    } else {
        None
    }
}

fn project_pt_on_seg_param(p: Pt2, a: Pt2, b: Pt2, eps: f64) -> Option<f64> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let l2 = dx * dx + dy * dy;
    if l2 < eps * eps {
        return None;
    }
    let t = ((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2;
    if t <= 1e-9 || t >= 1.0 - 1e-9 {
        return None;
    }
    let qx = a.0 + dx * t;
    let qy = a.1 + dy * t;
    if (p.0 - qx).hypot(p.1 - qy) <= eps {
        Some(t)
    } else {
        None
    }
}

/// Core planar-arrangement boundary extractor:
/// Splits all input segments at pairwise crossings and T-junctions, deduplicates vertices/edges,
/// keeps directed half-edges where `classify(left) == true && classify(right) == false`,
/// and traces closed loops (CCW outer boundaries, CW inner holes).
fn extract_arrangement_loops(raw_segs: &[(Pt2, Pt2)], classify: &dyn Fn(Pt2) -> bool) -> Vec<Vec<Pt2>> {
    if raw_segs.is_empty() {
        return Vec::new();
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(a, b) in raw_segs {
        for (x, y) in [a, b] {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
    }
    let diag = (max_x - min_x).hypot(max_y - min_y).max(1e-6);
    let weld_eps = diag * 1e-7;
    let probe_eps = diag * 1e-5;
    let inv_weld = 1.0 / weld_eps;

    let n = raw_segs.len();
    let mut splits: Vec<Vec<f64>> = vec![vec![0.0, 1.0]; n];

    // 1. Collect all pairwise intersection and collinear/T-junction split parameters.
    for i in 0..n {
        let (a0, a1) = raw_segs[i];
        let a_min_x = a0.0.min(a1.0) - weld_eps;
        let a_max_x = a0.0.max(a1.0) + weld_eps;
        let a_min_y = a0.1.min(a1.1) - weld_eps;
        let a_max_y = a0.1.max(a1.1) + weld_eps;
        for j in (i + 1)..n {
            let (b0, b1) = raw_segs[j];
            if b0.0.max(b1.0) < a_min_x
                || b0.0.min(b1.0) > a_max_x
                || b0.1.max(b1.1) < a_min_y
                || b0.1.min(b1.1) > a_max_y
            {
                continue;
            }
            if let Some((t, u)) = seg_intersection_params(a0, a1, b0, b1) {
                splits[i].push(t);
                splits[j].push(u);
            } else {
                // Collinear / T-junction vertex-on-segment checks
                if let Some(t) = project_pt_on_seg_param(b0, a0, a1, weld_eps) {
                    splits[i].push(t);
                }
                if let Some(t) = project_pt_on_seg_param(b1, a0, a1, weld_eps) {
                    splits[i].push(t);
                }
                if let Some(u) = project_pt_on_seg_param(a0, b0, b1, weld_eps) {
                    splits[j].push(u);
                }
                if let Some(u) = project_pt_on_seg_param(a1, b0, b1, weld_eps) {
                    splits[j].push(u);
                }
            }
        }
    }

    // 2. Build welded vertex pool and deduplicated undirected atomic segments.
    let mut verts: Vec<Pt2> = Vec::new();
    let mut vmap: HashMap<(i64, i64), usize> = HashMap::new();
    let mut get_vert = |p: Pt2| -> usize {
        let qx = (p.0 * inv_weld).round() as i64;
        let qy = (p.1 * inv_weld).round() as i64;
        // Check 3x3 grid neighborhood to avoid grid-boundary splits
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(&idx) = vmap.get(&(qx + dx, qy + dy)) {
                    if (verts[idx].0 - p.0).hypot(verts[idx].1 - p.1) <= weld_eps * 2.0 {
                        return idx;
                    }
                }
            }
        }
        let idx = verts.len();
        verts.push(p);
        vmap.insert((qx, qy), idx);
        idx
    };

    let mut undir_edges: BTreeMap<(usize, usize), ()> = BTreeMap::new();
    for (seg, ts) in raw_segs.iter().zip(splits.iter_mut()) {
        ts.sort_shared_by(f64::total_cmp);
        let (a, b) = *seg;
        for w in ts.windows(2) {
            if w[1] - w[0] < 1e-10 {
                continue;
            }
            let p0 = (a.0 + (b.0 - a.0) * w[0], a.1 + (b.1 - a.1) * w[0]);
            let p1 = (a.0 + (b.0 - a.0) * w[1], a.1 + (b.1 - a.1) * w[1]);
            let u = get_vert(p0);
            let v = get_vert(p1);
            if u != v {
                let key = if u < v { (u, v) } else { (v, u) };
                undir_edges.insert(key, ());
            }
        }
    }

    // 3. Classify each atomic edge by probing left and right of its midpoint.
    //    Keep directed edge (u -> v) when left is INSIDE and right is OUTSIDE.
    let mut dir_edges: Vec<(usize, usize)> = Vec::new();
    for (u, v) in undir_edges.into_keys() {
        let pu = verts[u];
        let pv = verts[v];
        let dx = pv.0 - pu.0;
        let dy = pv.1 - pu.1;
        let len = dx.hypot(dy);
        if len < weld_eps {
            continue;
        }
        let step = probe_eps.min(len * 0.25);
        let nx = -dy / len;
        let ny = dx / len;
        let mx = 0.5 * (pu.0 + pv.0);
        let my = 0.5 * (pu.1 + pv.1);
        let left_in = classify((mx + nx * step, my + ny * step));
        let right_in = classify((mx - nx * step, my - ny * step));
        if left_in && !right_in {
            dir_edges.push((u, v));
        } else if right_in && !left_in {
            dir_edges.push((v, u));
        }
    }

    if dir_edges.is_empty() {
        return Vec::new();
    }

    // 4. Trace closed boundary cycles using angularly ordered outgoing adjacency
    //    (choosing sharpest right turn at shared vertices so touching loops split cleanly).
    let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();
    for (ei, &(u, _)) in dir_edges.iter().enumerate() {
        outgoing.entry(u).or_default().push(ei);
    }
    let mut used = vec![false; dir_edges.len()];
    let mut loops: Vec<Vec<Pt2>> = Vec::new();

    for start_e in 0..dir_edges.len() {
        if used[start_e] {
            continue;
        }
        let mut cycle_verts = Vec::new();
        let mut cur_e = start_e;
        let start_v = dir_edges[start_e].0;
        let mut closed = false;

        for _ in 0..=dir_edges.len() {
            if used[cur_e] {
                break;
            }
            used[cur_e] = true;
            let (u, v) = dir_edges[cur_e];
            cycle_verts.push(verts[u]);
            if v == start_v {
                closed = true;
                break;
            }
            let Some(cands) = outgoing.get(&v) else {
                break;
            };
            // Pick unused outgoing edge from `v` with sharpest clockwise turn (rightmost)
            // relative to incoming direction `(u -> v)`.
            let in_ang = (verts[u].1 - verts[v].1).atan2(verts[u].0 - verts[v].0);
            let mut best_e = None;
            let mut best_turn = f64::INFINITY;
            for &ce in cands {
                if used[ce] {
                    continue;
                }
                let w = dir_edges[ce].1;
                let out_ang = (verts[w].1 - verts[v].1).atan2(verts[w].0 - verts[v].0);
                let mut turn = out_ang - in_ang;
                while turn <= 0.0 {
                    turn += 2.0 * PI;
                }
                if turn < best_turn {
                    best_turn = turn;
                    best_e = Some(ce);
                }
            }
            if let Some(ne) = best_e {
                cur_e = ne;
            } else {
                break;
            }
        }

        if closed {
            let cleaned = clean_loop_2d(&cycle_verts);
            if cleaned.len() >= 3 && signed_area_2d(&cleaned).abs() > diag * diag * 1e-10 {
                loops.push(cleaned);
            }
        }
    }

    // Sort outer loops (positive area, largest first) before holes (negative area).
    loops.sort_shared_by(|a, b| {
        let sa = signed_area_2d(a);
        let sb = signed_area_2d(b);
        let a_outer = sa > 0.0;
        let b_outer = sb > 0.0;
        b_outer
            .cmp(&a_outer)
            .then_with(|| sb.abs().total_cmp(&sa.abs()))
    });
    loops
}

/// Perform an exact 2D boolean operation (`Union`, `Difference`, `Intersection`) between two
/// 2D polygon regions (each a list of one or more closed loops with automatic even-odd holes).
///
/// Returns the resulting boundary loops (CCW outer boundaries, CW inner holes).
///
/// # Errors
/// Returns an error if both inputs are empty or the boolean result is empty.
pub fn boolean_2d(
    region_a: &[Vec<Pt2>],
    region_b: &[Vec<Pt2>],
    op: BoolOp2d,
) -> Result<Vec<Vec<Pt2>>, String> {
    let clean_a: Vec<Vec<Pt2>> = region_a
        .iter()
        .map(|l| clean_loop_2d(l))
        .filter(|l| l.len() >= 3 && signed_area_2d(l).abs() > 1e-12)
        .collect();
    let clean_b: Vec<Vec<Pt2>> = region_b
        .iter()
        .map(|l| clean_loop_2d(l))
        .filter(|l| l.len() >= 3 && signed_area_2d(l).abs() > 1e-12)
        .collect();
    if clean_a.is_empty() && clean_b.is_empty() {
        return Err("boolean2d: both 2D regions are empty".into());
    }
    let mut segs: Vec<(Pt2, Pt2)> = Vec::new();
    for lp in clean_a.iter().chain(clean_b.iter()) {
        for i in 0..lp.len() {
            segs.push((lp[i], lp[(i + 1) % lp.len()]));
        }
    }
    let loops = extract_arrangement_loops(&segs, &|p| {
        let ia = point_in_region_2d(p, &clean_a);
        let ib = point_in_region_2d(p, &clean_b);
        match op {
            BoolOp2d::Union => ia || ib,
            BoolOp2d::Difference => ia && !ib,
            BoolOp2d::Intersection => ia && ib,
        }
    });
    if loops.is_empty() {
        return Err(format!("boolean2d ({op:?}): result is empty"));
    }
    Ok(loops)
}

/// Extrude a multi-loop 2D region (with automatic even-odd outer/hole containment nesting)
/// from `z0` to `z1` into a strictly watertight 3D `PolyMesh`.
///
/// # Errors
/// Returns an error if no valid closed contours exist or `z1 <= z0`.
pub fn extrude_region_2d(
    loops: &[Vec<Pt2>],
    z0: f64,
    z1: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !z0.is_finite() || !z1.is_finite() || (z1 - z0).abs() <= 1e-9 {
        return Err(format!(
            "extrude2d: z0 and z1 must be finite and distinct (got z0={z0}, z1={z1})"
        ));
    }
    let (za, zb) = if z0 < z1 { (z0, z1) } else { (z1, z0) };
    let clean: Vec<Vec<Pt2>> = loops
        .iter()
        .map(|l| clean_loop_2d(l))
        .filter(|l| l.len() >= 3 && signed_area_2d(l).abs() > 1e-10)
        .collect();
    if clean.is_empty() {
        return Err("extrude2d: no closed non-degenerate 2D contours found".into());
    }

    let n = clean.len();
    let areas: Vec<f64> = clean.iter().map(|l| signed_area_2d(l).abs()).collect();
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let probe = clean[i][0];
        let mut best_p = None;
        let mut best_area = f64::INFINITY;
        for j in 0..n {
            if i != j
                && areas[j] > areas[i]
                && areas[j] < best_area
                && point_in_loop_2d(probe, &clean[j])
            {
                best_area = areas[j];
                best_p = Some(j);
            }
        }
        parent[i] = best_p;
    }

    let mut depth_of = vec![0usize; n];
    for i in 0..n {
        let mut d = 0usize;
        let mut cur = parent[i];
        while let Some(p) = cur {
            d += 1;
            if d > n {
                break;
            }
            cur = parent[p];
        }
        depth_of[i] = d;
    }

    let mut merged: Option<PolyMesh> = None;
    for i in 0..n {
        if depth_of[i] % 2 != 0 {
            continue;
        }
        let mut outer = clean[i].clone();
        if signed_area_2d(&outer) < 0.0 {
            outer.reverse();
        }
        let holes: Vec<Vec<Pt2>> = (0..n)
            .filter(|&j| parent[j] == Some(i))
            .map(|j| {
                let mut h = clean[j].clone();
                if signed_area_2d(&h) > 0.0 {
                    h.reverse();
                }
                h
            })
            .collect();
        let solid = if holes.is_empty() {
            make_extrude_2d(&outer, za, zb, op_id.wrapping_add(i as u32))?
        } else {
            make_extrude_2d_with_holes(&outer, &holes, za, zb, op_id.wrapping_add(i as u32))?
        };
        match &mut merged {
            None => merged = Some(solid),
            Some(acc) => acc.append_mesh(&solid),
        }
    }
    merged.ok_or_else(|| "extrude2d: no valid outer 2D contours found".into())
}

/// Clip an axis-aligned 2D grid of bars (width `width`, spaced by `du` along U and/or `dv`
/// along V, anchored at `(0, 0)`) to an arbitrary multi-loop 2D region (with even-odd holes).
///
/// Unions all U-bars and V-bars and intersects the result with `region` in one arrangement pass,
/// returning clean CCW outer contours and CW hole contours ready for [`extrude_region_2d`].
///
/// # Errors
/// Returns an error if inputs are invalid, the bar count exceeds 256 per axis, or no bars
/// intersect `region`.
pub fn clip_grid_on_region_2d(
    region: &[Vec<Pt2>],
    du: Option<f64>,
    dv: Option<f64>,
    width: f64,
) -> Result<Vec<Vec<Pt2>>, String> {
    if !width.is_finite() || width <= 1e-6 {
        return Err(format!("grid_on: bar width 'w' must be finite and > 0 (got {width})"));
    }
    if du.is_none() && dv.is_none() {
        return Err("grid_on: specify at least one spacing ('du' and/or 'dv')".into());
    }
    for (label, step) in [("du", du), ("dv", dv)] {
        if let Some(s) = step {
            if !s.is_finite() || s <= 1e-6 {
                return Err(format!(
                    "grid_on: spacing '{label}' must be finite and > 0 (got {s})"
                ));
            }
        }
    }

    let clean_region: Vec<Vec<Pt2>> = region
        .iter()
        .map(|l| clean_loop_2d(l))
        .filter(|l| l.len() >= 3 && signed_area_2d(l).abs() > 1e-12)
        .collect();
    if clean_region.is_empty() {
        return Err("grid_on: face region is empty or degenerate".into());
    }

    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for lp in &clean_region {
        for &(u, v) in lp {
            u_min = u_min.min(u);
            u_max = u_max.max(u);
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    }

    let hw = 0.5 * width;
    let span = (u_max - u_min).max(v_max - v_min).max(width);
    let pad = span * 0.05 + width;

    let collect_bars = |step: Option<f64>, lo: f64, hi: f64, label: &str| -> Result<Vec<f64>, String> {
        let Some(s) = step else {
            return Ok(Vec::new());
        };
        let k0 = ((lo - hw) / s).floor() as i64;
        let k1 = ((hi + hw) / s).ceil() as i64;
        let count = k1.saturating_sub(k0).saturating_add(1);
        if count > 256 {
            return Err(format!(
                "grid_on: {count} '{label}' bars across face exceeds limit (256); increase '{label}'"
            ));
        }
        let mut centers = Vec::new();
        for k in k0..=k1 {
            let c = (k as f64) * s;
            if c + hw > lo + 1e-9 && c - hw < hi - 1e-9 {
                centers.push(c);
            }
        }
        Ok(centers)
    };

    let u_bars = collect_bars(du, u_min, u_max, "du")?;
    let v_bars = collect_bars(dv, v_min, v_max, "dv")?;
    if u_bars.is_empty() && v_bars.is_empty() {
        return Ok(Vec::new());
    }

    let mut segs: Vec<(Pt2, Pt2)> = Vec::new();
    for lp in &clean_region {
        for i in 0..lp.len() {
            segs.push((lp[i], lp[(i + 1) % lp.len()]));
        }
    }
    let va = v_min - pad;
    let vb = v_max + pad;
    for &uk in &u_bars {
        segs.push(((uk - hw, va), (uk - hw, vb)));
        segs.push(((uk + hw, va), (uk + hw, vb)));
    }
    let ua = u_min - pad;
    let ub = u_max + pad;
    for &vj in &v_bars {
        segs.push(((ua, vj - hw), (ub, vj - hw)));
        segs.push(((ua, vj + hw), (ub, vj + hw)));
    }

    let loops = extract_arrangement_loops(&segs, &|p| {
        if !point_in_region_2d(p, &clean_region) {
            return false;
        }
        u_bars.iter().any(|&uk| (p.0 - uk).abs() <= hw)
            || v_bars.iter().any(|&vj| (p.1 - vj).abs() <= hw)
    });
    Ok(loops)
}
