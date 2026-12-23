//! Spatial constraint & geometric inspection queries for LLM agents:
//! - `clearance(a, b)`: exact 3D minimum surface distance + collision/overlap detection
//! - `section_z(mesh, z)`: exact 2D horizontal cross-section area, perimeter, loop count, and bounds
//! - `align_mesh` & `place_on_mesh`: relational placement eliminating manual offset arithmetic.

use crate::analytic::{ortho_ref_dir, AnalyticSurface};
use crate::bvh4::Bvh4;
use crate::features::{cylinder_axial_span, group_cylinder_faces};
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Whether a clearance evaluation used exact analytic cylinder surfaces or fell back to mesh triangles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceSource {
    Analytic,
    Mesh,
}

impl ClearanceSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Analytic => "analytic",
            Self::Mesh => "mesh",
        }
    }
}

/// Opt-in coaxial analytic clearance report that marks whether exact analytic cylinders
/// or mesh triangle distance produced the result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticClearanceReport {
    pub source: ClearanceSource,
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    /// `|R_bore - R_shaft|` when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius_diff: Option<f64>,
    /// Perpendicular distance between bore and shaft axes when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis_offset: Option<f64>,
    /// Exact analytic bore radius when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bore_radius: Option<f64>,
    /// Exact analytic shaft radius when `source == ClearanceSource::Analytic`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shaft_radius: Option<f64>,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl AnalyticClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        let tag = self.source.as_str();
        let analytic_detail = match (self.radius_diff, self.axis_offset) {
            (Some(rd), Some(ao)) => format!(" radius_diff={rd:.4} axis_offset={ao:.4}"),
            _ => String::new(),
        };
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: INTERSECTING (min_dist=0.0000{analytic_detail}, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: CONTACT (min_dist=0.0000{analytic_detail}, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}) [{tag}]: CLEAR min_dist={:.4}{analytic_detail} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceReport {
    pub min_distance: f64,
    pub intersecting: bool,
    #[serde(default)]
    pub flush_contact: bool,
    pub closest_a: [f64; 3],
    pub closest_b: [f64; 3],
    pub aabb_gap: [f64; 3],
}

impl ClearanceReport {
    pub fn summary(&self, a_name: &str, b_name: &str) -> String {
        if self.intersecting {
            format!(
                "clearance({a_name}, {b_name}): INTERSECTING (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else if self.flush_contact {
            format!(
                "clearance({a_name}, {b_name}): CONTACT (min_dist=0.0000, aabb_gap=[{:.3},{:.3},{:.3}])",
                self.aabb_gap[0], self.aabb_gap[1], self.aabb_gap[2]
            )
        } else {
            format!(
                "clearance({a_name}, {b_name}): CLEAR min_dist={:.4} closest_a=[{:.3},{:.3},{:.3}] closest_b=[{:.3},{:.3},{:.3}]",
                self.min_distance,
                self.closest_a[0], self.closest_a[1], self.closest_a[2],
                self.closest_b[0], self.closest_b[1], self.closest_b[2],
            )
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionReport {
    pub z: f64,
    pub area: f64,
    pub perimeter: f64,
    pub loops: usize,
    pub bbox_min: [f64; 2],
    pub bbox_max: [f64; 2],
    pub size: [f64; 2],
}

impl SectionReport {
    pub fn summary(&self, name: &str) -> String {
        format!(
            "section({name}, z={:.3}): loops={} area={:.4} perim={:.4} xy=[{:.3},{:.3}]..[{:.3},{:.3}] size=[{:.3},{:.3}]",
            self.z,
            self.loops,
            self.area,
            self.perimeter,
            self.bbox_min[0], self.bbox_min[1],
            self.bbox_max[0], self.bbox_max[1],
            self.size[0], self.size[1],
        )
    }
}

struct FastTri {
    v: [Vec3; 3],
    aabb: Aabb,
}

fn mesh_tris(m: &PolyMesh) -> Vec<FastTri> {
    let mut out = Vec::with_capacity(m.faces.len() * 2);
    for fi in 0..m.faces.len() {
        for [a, b, c] in m.triangulate_face(fi) {
            let va = m.verts[a];
            let vb = m.verts[b];
            let vc = m.verts[c];
            out.push(FastTri {
                v: [va, vb, vc],
                aabb: Aabb {
                    min: va.min(vb).min(vc),
                    max: va.max(vb).max(vc),
                },
            });
        }
    }
    out
}

#[inline]
fn aabb_dist_sq(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
#[inline]
pub(crate) fn closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Squared distance from `p` to triangle `t` and the barycentric weights of its nearest point,
/// or `None` for a degenerate triangle.
pub(crate) fn closest_barycentric_on_tri(p: Vec3, t: &[Vec3; 3]) -> Option<(f64, [f64; 3])> {
    let q = closest_pt_on_tri(p, t[0], t[1], t[2]);
    let (e0, e1, e2) = (t[1] - t[0], t[2] - t[0], q - t[0]);
    let (d00, d01, d11) = (e0.dot(e0), e0.dot(e1), e1.dot(e1));
    let den = d00 * d11 - d01 * d01;
    if !den.is_finite() || den.abs() <= 1e-300 {
        return None;
    }
    let (d20, d21) = (e2.dot(e0), e2.dot(e1));
    let w1 = ((d11 * d20 - d01 * d21) / den).clamp(0.0, 1.0);
    let w2 = ((d00 * d21 - d01 * d20) / den).clamp(0.0, 1.0 - w1);
    Some(((q - p).len_sq(), [1.0 - w1 - w2, w1, w2]))
}

/// The display sRGB + alpha colors at a triangle's three corners.
pub(crate) type CornerColors = [[f32; 4]; 3];

/// The color at barycentric weights `w` of a triangle with corner colors `c`.
fn mix_corner_colors(w: [f64; 3], c: &CornerColors) -> [f32; 4] {
    let mix = |k: usize| (w[0] * c[0][k] as f64 + w[1] * c[1][k] as f64 + w[2] * c[2][k] as f64) as f32;
    [mix(0), mix(1), mix(2), mix(3)]
}

/// The color at `p` of the triangle of `tris` nearest to it, interpolated from its corner colors.
pub(crate) fn nearest_corner_color<'a>(
    p: Vec3,
    tris: impl IntoIterator<Item = (&'a [Vec3; 3], &'a CornerColors)>,
) -> Option<[f32; 4]> {
    let mut best: Option<(f64, [f32; 4])> = None;
    for (t, c) in tris {
        let Some((d, w)) = closest_barycentric_on_tri(p, t) else { continue };
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, mix_corner_colors(w, c)));
        }
    }
    best.map(|(_, c)| c)
}

/// The corner colors of a mesh, to read the color of its surface nearest to a point: how an
/// operation that rebuilds the faces, such as `decimate()`, carries the colors over.
pub(crate) struct CornerColorField {
    /// Each face triangle.
    tris: Vec<FastTri>,
    /// The corner colors of each triangle in `tris`, when its face has a color per corner.
    colors: Vec<Option<CornerColors>>,
    bvh: SpatialBvh,
}

impl CornerColorField {
    /// `None` when no face of `mesh` has a color per corner.
    pub(crate) fn of(mesh: &PolyMesh) -> Option<Self> {
        let colored = |f: &crate::mesh::Face| !f.colors.is_empty() && f.colors.len() == f.verts.len();
        if !mesh.faces.iter().any(colored) {
            return None;
        }
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        let mut colors = Vec::with_capacity(mesh.faces.len() * 2);
        for (fi, f) in mesh.faces.iter().enumerate() {
            for t in mesh.triangulate_face_corners(fi) {
                let [a, b, c] = t.map(|ci| mesh.verts[f.verts[ci]]);
                tris.push(FastTri { v: [a, b, c], aabb: Aabb { min: a.min(b).min(c), max: a.max(b).max(c) } });
                colors.push(colored(f).then(|| t.map(|ci| f.colors[ci])));
            }
        }
        let bvh = SpatialBvh::build(&tris);
        Some(Self { tris, colors, bvh })
    }

    /// The color at `p`, read on the triangle nearest to `inside` (a point just inside the face
    /// `p` belongs to), or `None` when that triangle has no colors.
    fn color_near(&self, p: Vec3, inside: Vec3) -> Option<[f32; 4]> {
        let ti = self.bvh.nearest_tri(&self.tris, inside)?;
        let (_, w) = closest_barycentric_on_tri(p, &self.tris[ti].v)?;
        Some(mix_corner_colors(w, self.colors[ti].as_ref()?))
    }

    /// Colors every face of `out` from this surface. Each corner takes the color of its nearest
    /// point on the triangle nearest to a point just inside the face, so a corner on a color seam
    /// takes the side its face lies on; a face nearest to faces without colors gets none.
    pub(crate) fn paint(&self, out: &mut PolyMesh) {
        for f in &mut out.faces {
            let inv_n = 1.0 / f.verts.len().max(1) as f64;
            let centroid = f.verts.iter().fold(Vec3::ZERO, |s, &vi| s + out.verts[vi]) * inv_n;
            f.colors.clear();
            for &vi in &f.verts {
                let p = out.verts[vi];
                let Some(c) = self.color_near(p, p + (centroid - p) * 0.01) else {
                    f.colors.clear();
                    break;
                };
                f.colors.push(c);
            }
        }
    }
}

/// Closest pair of points between segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn closest_pts_seg_seg(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.len_sq();
    let e = d2.len_sq();
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-14 && e <= 1e-14 {
        (0.0, 0.0)
    } else if a <= 1e-14 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-14 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-14 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// A transverse segment can pierce the interior of a face with every vertex
/// and edge pair still a positive distance apart. Coplanar contact is already
/// covered by the vertex/face and edge/edge distance tests below.
fn piercing_point(edges: &[Vec3; 3], face: &[Vec3; 3]) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let heights = edges.map(|p| (p - face[0]).dot(normal));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a == b || a.min(b) > 0.0 || a.max(b) < 0.0 {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let inside = (0..3).all(|k| {
            let edge = face[(k + 1) % 3] - face[k];
            edge.cross(p - face[k]).dot(normal) >= 0.0
        });
        if inside {
            return Some(p);
        }
    }
    None
}

#[inline]
fn tri_tri_closest(t1: &[Vec3; 3], t2: &[Vec3; 3]) -> (f64, Vec3, Vec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_a = t1[0];
    let mut best_b = t2[0];

    // Vertex-to-triangle checks (6)
    for &p in t1 {
        let q = closest_pt_on_tri(p, t2[0], t2[1], t2[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    for &q in t2 {
        let p = closest_pt_on_tri(q, t1[0], t1[1], t1[2]);
        let d2 = (p - q).len_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best_a = p;
            best_b = q;
        }
    }
    // Edge-to-edge checks (9)
    for i in 0..3 {
        let a0 = t1[i];
        let a1 = t1[(i + 1) % 3];
        for j in 0..3 {
            let b0 = t2[j];
            let b1 = t2[(j + 1) % 3];
            let (p, q) = closest_pts_seg_seg(a0, a1, b0, b1);
            let d2 = (p - q).len_sq();
            if d2 < best_d2 {
                best_d2 = d2;
                best_a = p;
                best_b = q;
            }
        }
    }
    (best_d2, best_a, best_b)
}

fn point_inside_tris(tris: &[FastTri], p: Vec3) -> bool {
    point_inside_triangles(tris.iter().map(|t| t.v), p)
}

pub(crate) fn point_inside_triangles(tris: impl Iterator<Item = [Vec3; 3]>, p: Vec3) -> bool {
    let mut sum = 0.0;
    for [a, b, c] in tris {
        let (a, b, c) = (a - p, b - p, c - p);
        let la = a.len();
        let lb = b.len();
        let lc = c.len();
        let det = a.dot(b.cross(c));
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        sum += 2.0 * det.atan2(denom);
    }
    (sum / (4.0 * PI)).abs() > 0.5
}

/// Compact 4-wide SIMD AABB-BVH for O(log N) closest-surface, point-distance, and overlap queries.
struct SpatialBvh(Bvh4);

impl SpatialBvh {
    fn build(tris: &[FastTri]) -> Self {
        Self(Bvh4::build(
            tris.len(),
            |i| tris[i].aabb,
            |i| tris[i].aabb.min + tris[i].aabb.max,
        ))
    }

    /// Branch-and-bound closest triangle search against `ta`, updating `best` in place.
    /// Returns `true` if exact contact (`d2 == 0.0`) is found.
    fn closest_to_tri(&self, tris_b: &[FastTri], ta: &FastTri, best: &mut (f64, Vec3, Vec3)) -> bool {
        let mut best_d2 = best.0;
        self.0.traverse_closest(&ta.aabb, &mut best_d2, false, |leaf, cur_best_d2| {
            for &bi in leaf {
                let tb = &tris_b[bi as usize];
                let lb = aabb_dist_sq(&ta.aabb, &tb.aabb);
                if lb >= *cur_best_d2 {
                    continue;
                }
                if lb == 0.0 {
                    if let Some(p) =
                        piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v))
                    {
                        *best = (0.0, p, p);
                        *cur_best_d2 = 0.0;
                        return true;
                    }
                }
                let cand = tri_tri_closest(&ta.v, &tb.v);
                if cand.0 < *cur_best_d2 {
                    *best = cand;
                    *cur_best_d2 = cand.0;
                    if *cur_best_d2 == 0.0 {
                        return true;
                    }
                }
            }
            false
        })
    }

    fn query_overlap(&self, q: &Aabb, out: &mut Vec<u32>) {
        self.0.query_aabb(q, 0.0, out);
    }

    /// Index of the triangle of `tris` nearest to point `p`.
    fn nearest_tri(&self, tris: &[FastTri], p: Vec3) -> Option<usize> {
        let pbb = Aabb { min: p, max: p };
        let mut best_d2 = f64::INFINITY;
        let mut best = None;
        self.0.traverse_closest(&pbb, &mut best_d2, false, |leaf, cur| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) >= *cur {
                    continue;
                }
                let d2 = (closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]) - p).len_sq();
                if d2 < *cur {
                    *cur = d2;
                    best = Some(ti as usize);
                }
            }
            false
        });
        best
    }

    /// Returns `true` if point `p` is within `<= max_d2` squared distance of any triangle in `tris`.
    fn point_within_dist_sq(&self, tris: &[FastTri], p: Vec3, max_d2: f64) -> bool {
        let pbb = Aabb { min: p, max: p };
        let mut limit = max_d2;
        self.0.traverse_closest(&pbb, &mut limit, true, |leaf, _| {
            for &ti in leaf {
                let t = &tris[ti as usize];
                if aabb_dist_sq(&pbb, &t.aabb) > max_d2 {
                    continue;
                }
                let q = closest_pt_on_tri(p, t.v[0], t.v[1], t.v[2]);
                if (p - q).len_sq() <= max_d2 {
                    return true;
                }
            }
            false
        })
    }
}

fn closest_surfaces_with_bvh(
    a: &[FastTri],
    b: &[FastTri],
    bvh_b: Option<&SpatialBvh>,
    bounds_b: &Aabb,
) -> (f64, Vec3, Vec3) {
    if a.is_empty() || b.is_empty() {
        return (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    }
    if let Some(bvh) = bvh_b {
        // Order triangles of `a` by lower-bound distance to `bounds_b` so the tightest bound is found immediately.
        let mut order: Vec<(f64, u32)> = Vec::with_capacity(a.len());
        for (i, ta) in a.iter().enumerate() {
            order.push((aabb_dist_sq(&ta.aabb, bounds_b), i as u32));
        }
        order.sort_unstable_by(|x, y| x.0.total_cmp(&y.0));
        let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
        for &(lb, ai) in &order {
            if lb >= best.0 {
                break;
            }
            if bvh.closest_to_tri(b, &a[ai as usize], &mut best) {
                return best;
            }
        }
        return best;
    }
    let mut best = (f64::INFINITY, Vec3::ZERO, Vec3::ZERO);
    for ta in a {
        if aabb_dist_sq(&ta.aabb, bounds_b) >= best.0 {
            continue;
        }
        for tb in b {
            let lower_bound = aabb_dist_sq(&ta.aabb, &tb.aabb);
            if lower_bound >= best.0 {
                continue;
            }
            if lower_bound == 0.0 {
                if let Some(p) = piercing_point(&ta.v, &tb.v).or_else(|| piercing_point(&tb.v, &ta.v)) {
                    return (0.0, p, p);
                }
            }
            let candidate = tri_tri_closest(&ta.v, &tb.v);
            if candidate.0 < best.0 {
                best = candidate;
                if best.0 == 0.0 {
                    return best;
                }
            }
        }
    }
    best
}

/// With disjoint surfaces, containment is constant on each connected component.
/// Sample each used component once, including smaller islands after the first.
fn has_contained_component(mesh: &PolyMesh, other: &[FastTri], bounds: &Aabb) -> bool {
    use crate::invariants::{dsu_find, dsu_union};
    let mut parents: Vec<u32> = (0..mesh.verts.len() as u32).collect();
    for face in &mesh.faces {
        for pair in face.verts.windows(2) {
            dsu_union(&mut parents, pair[0] as u32, pair[1] as u32);
        }
    }
    let mut checked = vec![false; parents.len()];
    for face in &mesh.faces {
        let Some(&vertex) = face.verts.first() else { continue };
        let id = dsu_find(&mut parents, vertex as u32) as usize;
        if !std::mem::replace(&mut checked[id], true) {
            let p = mesh.verts[vertex];
            if bounds.overlaps(&Aabb { min: p, max: p }, 0.0) && point_inside_tris(other, p) {
                return true;
            }
        }
    }
    false
}

/// Minimum surface distance with flush-contact vs. volumetric-intersection detection,
/// consistent with `classify_pair_contact` (`lint`).
pub fn clearance(a: &PolyMesh, b: &PolyMesh) -> ClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, pa, pb) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let scale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = 1e-12 * scale;
    let contact_eps2 = contact_eps * contact_eps;
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    let aabb_strictly_overlaps = ov_x > flush_eps && ov_y > flush_eps && ov_z > flush_eps;
    let touching = d2 < contact_eps2;
    let contained = !touching
        && d2.is_finite()
        && aabb_strictly_overlaps
        && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba));

    let (intersecting, flush_contact) = if contained {
        (true, false)
    } else if !touching {
        (false, false)
    } else if !aabb_strictly_overlaps {
        // AABBs overlap by <= 1e-4*scale along at least one axis: flush mating contact.
        (false, true)
    } else {
        let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
        let bvh_a = SpatialBvh::build(&tris_a);
        if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
            (true, false)
        } else {
            (false, true)
        }
    };

    ClearanceReport {
        min_distance: if intersecting || flush_contact { 0.0 } else { d2.sqrt() },
        intersecting,
        flush_contact,
        closest_a: pa.to_array(),
        closest_b: pb.to_array(),
        aabb_gap: gap,
    }
}

struct AnalyticCylRecord {
    origin: Vec3,
    axis: Vec3,
    radius: f64,
    is_bore: bool,
    t_min: f64,
    t_max: f64,
    faces: Vec<usize>,
    inner_poly_r: f64,
}

fn canonical_cyl_axis(a: Vec3) -> Vec3 {
    let u = a.normalized();
    if u.len_sq() < 0.5 {
        return Vec3::Z;
    }
    let (ax, ay, az) = (u.x.abs(), u.y.abs(), u.z.abs());
    let sign = if az >= ay && az >= ax {
        if u.z < 0.0 { -1.0 } else { 1.0 }
    } else if ay >= ax {
        if u.y < 0.0 { -1.0 } else { 1.0 }
    } else if u.x < 0.0 {
        -1.0
    } else {
        1.0
    };
    u * sign
}

fn extract_analytic_cylinders(mesh: &PolyMesh) -> Vec<AnalyticCylRecord> {
    if mesh.surfaces.is_empty() || mesh.faces.is_empty() {
        return Vec::new();
    }
    let bb = mesh.aabb();
    let diag = bb.size().len().max(1e-9);
    let merge_tol = (1e-4 * diag).max(1e-7);

    let groups = group_cylinder_faces(mesh, &|fi| mesh.faces[fi].verts.len() >= 3, merge_tol);

    let mut out = Vec::new();
    for g in groups {
        let AnalyticSurface::Cylinder {
            origin,
            axis: raw_axis,
            radius,
            ..
        } = g.surf
        else {
            continue;
        };
        if !radius.is_finite() || radius <= 1e-9 {
            continue;
        }
        let axis = canonical_cyl_axis(raw_axis);
        let Some((t_min, t_max)) = cylinder_axial_span(mesh, &g.faces, origin, axis, radius, diag)
        else {
            continue;
        };
        if !(t_max - t_min).is_finite() || t_max - t_min <= 1e-9 {
            continue;
        }
        // Compute minimum radial distance from cylinder axis to any edge midpoint of `g.faces`
        // (equals the polygon apothem R * cos(pi / segs) for a regular prism bore).
        let mut inner_poly_r = radius;
        for &fi in &g.faces {
            let fv = &mesh.faces[fi].verts;
            for i in 0..fv.len() {
                let p0 = mesh.verts[fv[i]];
                let p1 = mesh.verts[fv[(i + 1) % fv.len()]];
                if (p1.dot(axis) - p0.dot(axis)).abs() <= 1e-4 * diag {
                    let mid = (p0 + p1) * 0.5;
                    let d = mid - origin;
                    let mr = (d - axis * d.dot(axis)).len();
                    if mr > 1e-9 && mr < inner_poly_r {
                        inner_poly_r = mr;
                    }
                }
            }
        }
        out.push(AnalyticCylRecord {
            origin,
            axis,
            radius,
            is_bore: !g.same_sense,
            t_min,
            t_max,
            faces: g.faces,
            inner_poly_r,
        });
    }
    out
}

/// Opt-in coaxial analytic clearance between two meshes.
///
/// When both meshes carry matching parallel, axially overlapping [`AnalyticSurface::Cylinder`]
/// bore/shaft records (`|axis_a · axis_b| >= 1 - 1e-5`, shaft axis within bore radius, and not
/// radially shielded by another concentric cylinder on either part), computes the exact radial
/// clearance `R_bore - R_shaft - axis_offset` independent of circumferential tessellation phase
/// and marks the result as [`ClearanceSource::Analytic`]. Otherwise falls back to mesh
/// [`clearance`] and marks the result as [`ClearanceSource::Mesh`].
pub fn clearance_analytic(a: &PolyMesh, b: &PolyMesh) -> AnalyticClearanceReport {
    let bba = a.aabb();
    let bbb = b.aabb();
    let aabb_gap = [
        (bba.min.x - bbb.max.x).max(bbb.min.x - bba.max.x),
        (bba.min.y - bbb.max.y).max(bbb.min.y - bba.max.y),
        (bba.min.z - bbb.max.z).max(bbb.min.z - bba.max.z),
    ];

    let cyls_a = extract_analytic_cylinders(a);
    let cyls_b = extract_analytic_cylinders(b);

    struct MatchCandidate {
        bore_radius: f64,
        shaft_radius: f64,
        radius_diff: f64,
        axis_offset: f64,
        signed_gap: f64,
        closest_a: Vec3,
        closest_b: Vec3,
        bore_on_a: bool,
        bore_idx: usize,
        shaft_idx: usize,
    }

    let is_shielded = |cyls: &[AnalyticCylRecord],
                       skip_idx: usize,
                       axis: Vec3,
                       ref_origin: Vec3,
                       t0: f64,
                       t1: f64,
                       r_lo: f64,
                       r_hi: f64|
     -> bool {
        let eps = 1e-6 * r_hi.max(1.0);
        for (idx, c) in cyls.iter().enumerate() {
            if idx == skip_idx {
                continue;
            }
            if c.axis.dot(axis).abs() < 1.0 - 1e-5 {
                continue;
            }
            let overlap = c.t_max.min(t1) - c.t_min.max(t0);
            if overlap <= 1e-9 {
                continue;
            }
            let d = c.origin - ref_origin;
            let off = (d - axis * d.dot(axis)).len();
            if off < r_hi && c.radius > r_lo + eps && c.radius < r_hi - eps {
                return true;
            }
        }
        false
    };

    let mut best: Option<MatchCandidate> = None;
    let mut consider = |bore_list: &[AnalyticCylRecord],
                        shaft_list: &[AnalyticCylRecord],
                        bore_on_a: bool| {
        for (bi, bore) in bore_list.iter().enumerate() {
            if !bore.is_bore {
                continue;
            }
            for (si, shaft) in shaft_list.iter().enumerate() {
                if shaft.is_bore {
                    continue;
                }
                if bore.axis.dot(shaft.axis).abs() < 1.0 - 1e-5 {
                    continue;
                }
                let u = bore.axis;
                // Re-project shaft axial bounds onto bore's canonical axis `u` (handles opposite signs).
                let sign = if bore.axis.dot(shaft.axis) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let (st0, st1) = if sign > 0.0 {
                    (shaft.t_min, shaft.t_max)
                } else {
                    (-shaft.t_max, -shaft.t_min)
                };
                let t0 = bore.t_min.max(st0);
                let t1 = bore.t_max.min(st1);
                if t1 - t0 <= 1e-9 {
                    continue;
                }
                let delta = shaft.origin - bore.origin;
                let perp = delta - u * delta.dot(u);
                let axis_offset = perp.len();
                if axis_offset >= bore.radius {
                    continue;
                }
                let r_lo = bore.radius.min(shaft.radius);
                let r_hi = bore.radius.max(shaft.radius);
                if is_shielded(bore_list, bi, u, bore.origin, t0, t1, r_lo, r_hi)
                    || is_shielded(shaft_list, si, u, bore.origin, t0, t1, r_lo, r_hi)
                {
                    continue;
                }

                let radius_diff = (bore.radius - shaft.radius).abs();
                let signed_gap = bore.radius - shaft.radius - axis_offset;
                let t_mid = 0.5 * (t0 + t1);
                let c_bore = bore.origin + u * (t_mid - bore.origin.dot(u));
                let c_shaft = shaft.origin + u * (t_mid - shaft.origin.dot(u));
                let radial_dir = if axis_offset > 1e-12 {
                    (c_shaft - c_bore).normalized()
                } else {
                    ortho_ref_dir(u, None)
                };
                let p_bore = c_bore + radial_dir * bore.radius;
                let p_shaft = c_shaft + radial_dir * shaft.radius;
                let (closest_a, closest_b) = if bore_on_a {
                    (p_bore, p_shaft)
                } else {
                    (p_shaft, p_bore)
                };

                let cand = MatchCandidate {
                    bore_radius: bore.radius,
                    shaft_radius: shaft.radius,
                    radius_diff,
                    axis_offset,
                    signed_gap,
                    closest_a,
                    closest_b,
                    bore_on_a,
                    bore_idx: bi,
                    shaft_idx: si,
                };
                let replace = match &best {
                    None => true,
                    Some(prev) => cand.signed_gap < prev.signed_gap,
                };
                if replace {
                    best = Some(cand);
                }
            }
        }
    };

    consider(&cyls_a, &cyls_b, true);
    consider(&cyls_b, &cyls_a, false);

    if let Some(m) = best {
        let scale = m.bore_radius.max(m.shaft_radius).max(1e-12);
        let contact_eps = 1e-12 * scale;
        let (mut intersecting, mut flush_contact, mut min_distance) =
            if m.signed_gap < -contact_eps {
                (true, false, 0.0)
            } else if m.signed_gap <= contact_eps {
                (false, true, 0.0)
            } else {
                (false, false, m.signed_gap)
            };
        let mut closest_a = m.closest_a.to_array();
        let mut closest_b = m.closest_b.to_array();

        // When the radial bore/shaft fit itself is not intersecting, verify whole-part clearance
        // against non-bore geometry (e.g. a blind bore floor or mating collar) so axial penetration
        // or bottom contact is never masked as CLEAR (#875). To avoid false chordal interference
        // from coarse polygon bores (#813), shrink only the matched shaft cylinder's vertices
        // radially inside the bore's polygon apothem while keeping all axial coordinates exact.
        if !intersecting {
            let (bore_mesh, shaft_mesh, bore_rec, shaft_rec) = if m.bore_on_a {
                (a, b, &cyls_a[m.bore_idx], &cyls_b[m.shaft_idx])
            } else {
                (b, a, &cyls_b[m.bore_idx], &cyls_a[m.shaft_idx])
            };
            let chord_clearance = bore_rec.inner_poly_r - m.axis_offset;
            let safe_r = (chord_clearance - 2.0 * m.signed_gap.max(0.0))
                .min(chord_clearance * 0.99);
            let need_shrink = m.shaft_radius > safe_r && chord_clearance > 1e-6 * scale;
            let shrunk_shaft: Option<PolyMesh> = if need_shrink {
                let target_r = safe_r.max(0.5 * chord_clearance).max(1e-6 * scale);
                let factor = (target_r / m.shaft_radius).clamp(0.01, 0.999);
                let mut sm = shaft_mesh.clone();
                let u = shaft_rec.axis;
                let orig = shaft_rec.origin;
                let r_tol = m.shaft_radius + 1e-4 * scale;
                for p in &mut sm.verts {
                    let d = *p - orig;
                    let axial = u * d.dot(u);
                    let radial = d - axial;
                    let rl = radial.len();
                    if rl > 1e-12 && rl <= r_tol {
                        *p = orig + axial + radial * factor;
                    }
                }
                Some(sm)
            } else {
                None
            };
            let shaft_check = shrunk_shaft.as_ref().unwrap_or(shaft_mesh);
            let whole = if m.bore_on_a {
                clearance(bore_mesh, shaft_check)
            } else {
                clearance(shaft_check, bore_mesh)
            };
            if whole.intersecting {
                intersecting = true;
                flush_contact = false;
                min_distance = 0.0;
                closest_a = whole.closest_a;
                closest_b = whole.closest_b;
            } else if whole.flush_contact {
                flush_contact = true;
                min_distance = 0.0;
                closest_a = whole.closest_a;
                closest_b = whole.closest_b;
            } else if whole.min_distance < min_distance {
                // Exclude distance solely between the matched bore and shaft cylindrical walls
                // when `shrunk_shaft` wasn't needed (those already use the exact analytic gap).
                let non_cyl_dist = non_coaxial_min_dist(
                    bore_mesh,
                    &bore_rec.faces,
                    shaft_check,
                    &shaft_rec.faces,
                );
                if let Some((d, pb, ps)) = non_cyl_dist {
                    if d < min_distance {
                        min_distance = d;
                        if m.bore_on_a {
                            closest_a = pb.to_array();
                            closest_b = ps.to_array();
                        } else {
                            closest_a = ps.to_array();
                            closest_b = pb.to_array();
                        }
                    }
                }
            }
        }

        return AnalyticClearanceReport {
            source: ClearanceSource::Analytic,
            min_distance,
            intersecting,
            flush_contact,
            radius_diff: Some(m.radius_diff),
            axis_offset: Some(m.axis_offset),
            bore_radius: Some(m.bore_radius),
            shaft_radius: Some(m.shaft_radius),
            closest_a,
            closest_b,
            aabb_gap,
        };
    }

    let mesh_rep = clearance(a, b);
    AnalyticClearanceReport {
        source: ClearanceSource::Mesh,
        min_distance: mesh_rep.min_distance,
        intersecting: mesh_rep.intersecting,
        flush_contact: mesh_rep.flush_contact,
        radius_diff: None,
        axis_offset: None,
        bore_radius: None,
        shaft_radius: None,
        closest_a: mesh_rep.closest_a,
        closest_b: mesh_rep.closest_b,
        aabb_gap: mesh_rep.aabb_gap,
    }
}

/// Minimum surface distance between `bore_mesh` and `shaft_mesh` excluding pairs where
/// a triangle on `bore_faces` meets a triangle on `shaft_faces` (whose radial gap is already
/// evaluated analytically).
fn non_coaxial_min_dist(
    bore_mesh: &PolyMesh,
    bore_faces: &[usize],
    shaft_mesh: &PolyMesh,
    shaft_faces: &[usize],
) -> Option<(f64, Vec3, Vec3)> {
    let mut is_bore_f = vec![false; bore_mesh.faces.len()];
    for &fi in bore_faces {
        if fi < is_bore_f.len() {
            is_bore_f[fi] = true;
        }
    }
    let mut is_shaft_f = vec![false; shaft_mesh.faces.len()];
    for &fi in shaft_faces {
        if fi < is_shaft_f.len() {
            is_shaft_f[fi] = true;
        }
    }
    let collect_tagged = |m: &PolyMesh, mask: &[bool]| -> Vec<(FastTri, bool)> {
        let mut out = Vec::with_capacity(m.faces.len() * 2);
        for (fi, &tagged) in mask.iter().enumerate() {
            for [i0, i1, i2] in m.triangulate_face(fi) {
                let v0 = m.verts[i0];
                let v1 = m.verts[i1];
                let v2 = m.verts[i2];
                out.push((
                    FastTri {
                        v: [v0, v1, v2],
                        aabb: Aabb {
                            min: v0.min(v1).min(v2),
                            max: v0.max(v1).max(v2),
                        },
                    },
                    tagged,
                ));
            }
        }
        out
    };
    let ta = collect_tagged(bore_mesh, &is_bore_f);
    let tb = collect_tagged(shaft_mesh, &is_shaft_f);
    let mut best_d2 = f64::INFINITY;
    let mut best_pa = Vec3::ZERO;
    let mut best_pb = Vec3::ZERO;
    for (fa, a_cyl) in &ta {
        for (fb, b_cyl) in &tb {
            if *a_cyl && *b_cyl {
                continue;
            }
            if aabb_dist_sq(&fa.aabb, &fb.aabb) >= best_d2 {
                continue;
            }
            let (d2, pa, pb) = tri_tri_closest(&fa.v, &fb.v);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pa = pa;
                best_pb = pb;
            }
        }
    }
    best_d2.is_finite().then_some((best_d2.sqrt(), best_pa, best_pb))
}

/// Pairwise assembly contact classification for Layer A deterministic critique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactKind {
    Intersecting,
    FlushContact,
    NearGap,
    Disjoint,
}

impl ContactKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intersecting => "INTERSECTING",
            Self::FlushContact => "CONTACT",
            Self::NearGap => "NEAR_GAP",
            Self::Disjoint => "DISJOINT",
        }
    }
}

/// Pairwise contact entry between two named parts in a scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartContact {
    pub a: String,
    pub b: String,
    pub kind: ContactKind,
    pub min_distance: f64,
}

/// Returns an inward-side witness point along an edge of `edges` if that edge strictly pierces
/// the interior of `face` (rejecting coplanar or boundary-edge grazes such as a flush pin in a bore).
fn strict_piercing_witness(edges: &[Vec3; 3], face: &[Vec3; 3], eps: f64, nudge: f64) -> Option<Vec3> {
    let normal = (face[1] - face[0]).cross(face[2] - face[0]);
    let nlen = normal.len();
    if nlen < 1e-14 {
        return None;
    }
    let n_hat = normal * (1.0 / nlen);
    let heights = edges.map(|p| (p - face[0]).dot(n_hat));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let (a, b) = (heights[i], heights[j]);
        if a.min(b) > -eps || a.max(b) < eps {
            continue;
        }
        let p = edges[i].lerp(edges[j], a / (a - b));
        let strictly_inside = (0..3).all(|k| {
            let e = face[(k + 1) % 3] - face[k];
            let elen = e.len();
            elen > 1e-14 && e.cross(p - face[k]).dot(n_hat) > eps * elen
        });
        if strictly_inside {
            // Step from `p` along the piercing segment into the inward (-n_hat) half-space of `face`.
            let inward_end = if a < 0.0 { edges[i] } else { edges[j] };
            let dir = inward_end - p;
            let dlen = dir.len();
            if dlen > 1e-12 {
                let step = nudge.min(0.5 * dlen);
                return Some(p + dir * (step / dlen));
            }
        }
    }
    None
}

fn has_deep_penetration(
    tris_a: &[FastTri],
    tris_b: &[FastTri],
    bvh_a: &SpatialBvh,
    bvh_b: &SpatialBvh,
    bba: &Aabb,
    bbb: &Aabb,
    scale: f64,
) -> bool {
    let eps = (1e-4 * scale).max(1e-9);
    let nudge = (2e-4 * scale).max(1e-7);
    let min_clear_sq = (eps * 0.25) * (eps * 0.25);
    let is_strictly_inside = |p: Vec3, dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        if !dst_bb.overlaps(&Aabb { min: p, max: p }, 0.0) || !point_inside_tris(dst, p) {
            return false;
        }
        !dst_bvh.point_within_dist_sq(dst, p, min_clear_sq)
    };

    // 1. BVH-accelerated overlap: only test triangle pairs whose AABBs actually touch.
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    for ta in tris_a {
        if aabb_dist_sq(&ta.aabb, bbb) > 0.0 {
            continue;
        }
        bvh_b.query_overlap(&ta.aabb, &mut cands);
        for &bi in &cands {
            let tb = &tris_b[bi as usize];
            if aabb_dist_sq(&ta.aabb, &tb.aabb) > 0.0 {
                continue;
            }
            if let Some(q) = strict_piercing_witness(&ta.v, &tb.v, eps, nudge) {
                if is_strictly_inside(q, tris_b, bvh_b, bbb) {
                    return true;
                }
            }
            if let Some(q) = strict_piercing_witness(&tb.v, &ta.v, eps, nudge) {
                if is_strictly_inside(q, tris_a, bvh_a, bba) {
                    return true;
                }
            }
        }
    }
    // 2. Check whether any inward-nudged face centroid of A is strictly inside B (catches full containment).
    let check_centroids = |src: &[FastTri], dst: &[FastTri], dst_bvh: &SpatialBvh, dst_bb: &Aabb| -> bool {
        for t in src {
            if aabb_dist_sq(&t.aabb, dst_bb) > 0.0 {
                continue;
            }
            let c = (t.v[0] + t.v[1] + t.v[2]) * (1.0 / 3.0);
            let n = (t.v[1] - t.v[0]).cross(t.v[2] - t.v[0]);
            let nl = n.len();
            if nl < 1e-14 {
                continue;
            }
            let p_in = c - n * (nudge / nl);
            if is_strictly_inside(p_in, dst, dst_bvh, dst_bb) {
                return true;
            }
        }
        false
    };
    check_centroids(tris_a, tris_b, bvh_b, bbb) || check_centroids(tris_b, tris_a, bvh_a, bba)
}

/// Classify pairwise contact between `a` and `b` using scale-invariant grazing ratio
/// (`0 < min_dist < grazing_ratio * pair_diag`, or an absolute `abs_tolerance` in model units)
/// and deep-penetration vs flush-contact disambiguation.
pub fn classify_contact(
    a: &PolyMesh,
    b: &PolyMesh,
    grazing_ratio: f64,
    abs_tolerance: Option<f64>,
) -> (ContactKind, f64) {
    let bba = a.aabb();
    let bbb = b.aabb();
    if !bba.is_valid() || !bbb.is_valid() {
        return (ContactKind::Disjoint, f64::INFINITY);
    }
    let mut union_bb = bba;
    union_bb.include(bbb.min);
    union_bb.include(bbb.max);
    let scale = union_bb.size().len().max(1e-9);
    let grazing_max = abs_tolerance.map_or(grazing_ratio * scale, |t| t.max(1e-12));

    // Fast AABB lower bound reject
    let bb_d2 = aabb_dist_sq(&bba, &bbb);
    if bb_d2 > grazing_max * grazing_max {
        return (ContactKind::Disjoint, bb_d2.sqrt());
    }

    // Build triangles and BVH once and reuse across clearance + deep-penetration checks
    let tris_a = mesh_tris(a);
    let tris_b = mesh_tris(b);
    let bvh_b = if tris_b.len() > 24 && tris_a.len() > 8 {
        Some(SpatialBvh::build(&tris_b))
    } else {
        None
    };
    let (d2, _, _) = closest_surfaces_with_bvh(&tris_a, &tris_b, bvh_b.as_ref(), &bbb);
    let cscale = bba.size().len().max(bbb.size().len()).max(1e-12);
    let contact_eps = (1e-5 * cscale).min(1e-5);
    let intersecting = d2 < contact_eps * contact_eps
        || (d2.is_finite()
            && bba.overlaps(&bbb, 0.0)
            && (has_contained_component(a, &tris_b, &bbb) || has_contained_component(b, &tris_a, &bba)));

    if !intersecting {
        let min_dist = d2.sqrt();
        if min_dist > 0.0 && min_dist < grazing_max {
            return (ContactKind::NearGap, min_dist);
        }
        return (ContactKind::Disjoint, min_dist);
    }

    // Disambiguate flush mating contact vs volumetric interpenetration:
    // if AABBs overlap by <= 1e-4*scale along any axis, the parts only touch along a plane.
    let ov_x = bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x);
    let ov_y = bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y);
    let ov_z = bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z);
    let flush_eps = 1e-4 * scale;
    if ov_x <= flush_eps || ov_y <= flush_eps || ov_z <= flush_eps {
        return (ContactKind::FlushContact, 0.0);
    }

    let bvh_b_ref = bvh_b.unwrap_or_else(|| SpatialBvh::build(&tris_b));
    let bvh_a = SpatialBvh::build(&tris_a);
    if has_deep_penetration(&tris_a, &tris_b, &bvh_a, &bvh_b_ref, &bba, &bbb, scale) {
        (ContactKind::Intersecting, 0.0)
    } else {
        (ContactKind::FlushContact, 0.0)
    }
}

/// Exact 2D horizontal cross-section query at elevation `Z = z`.
pub fn section_z(mesh: &PolyMesh, z: f64) -> SectionReport {
    // Use exact half-open [z, +inf) vertex classification so horizontal faces at exact z
    // do not double-count cross-section edges.
    let mesh_bb = mesh.aabb();
    let mesh_scale = if mesh_bb.is_valid() {
        (mesh_bb.max.x - mesh_bb.min.x)
            .hypot(mesh_bb.max.y - mesh_bb.min.y)
            .max(1e-12)
    } else {
        1.0
    };
    let min_seg_len = (mesh_scale * 1e-9).max(f64::EPSILON * 1e3);
    let mut segs: Vec<((f64, f64), (f64, f64))> = Vec::new();
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            // Strictly above (>= 0) vs strictly below (< 0)
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts: [(f64, f64); 2] = [(0.0, 0.0); 2];
            let mut k = 0;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let t = d[i] / (d[i] - d[j]);
                    let p = v[i].lerp(v[j], t);
                    if k < 2 {
                        pts[k] = (p.x, p.y);
                        k += 1;
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > min_seg_len {
                    // Orient segment so interior of solid is to the LEFT (CCW outer, CW hole)
                    let n = (v[1] - v[0]).cross(v[2] - v[0]);
                    let seg_dx = pts[1].0 - pts[0].0;
                    let seg_dy = pts[1].1 - pts[0].1;
                    // Outward 2D normal of CCW segment (dx, dy) is (dy, -dx)
                    let oriented = if seg_dy * n.x - seg_dx * n.y >= 0.0 {
                        (pts[0], pts[1])
                    } else {
                        (pts[1], pts[0])
                    };
                    for &(x, y) in &[oriented.0, oriented.1] {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                    }
                    segs.push(oriented);
                }
            }
        }
    }

    if segs.is_empty() {
        return SectionReport {
            z,
            area: 0.0,
            perimeter: 0.0,
            loops: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            size: [0.0, 0.0],
        };
    }

    let mut area2 = 0.0f64;
    let mut perimeter = 0.0f64;
    for &(a, b) in &segs {
        area2 += a.0 * b.1 - b.0 * a.1;
        perimeter += (b.0 - a.0).hypot(b.1 - a.1);
    }

    // Count connected closed loops via endpoint adjacency
    let diag = (max_x - min_x).hypot(max_y - min_y).max(mesh_scale);
    let min_len = segs
        .iter()
        .map(|&(a, b)| (b.0 - a.0).hypot(b.1 - a.1))
        .fold(f64::INFINITY, f64::min);
    let close_tol = (diag * 1e-5).min(min_len * 0.25).max(diag * 1e-9);
    let tol2 = close_tol * close_tol;
    let match_tol = (diag * 1e-4).max(close_tol * 4.0);
    let match_tol2 = match_tol * match_tol;

    let mut used = vec![false; segs.len()];
    let mut loops = 0usize;
    for start in 0..segs.len() {
        if used[start] {
            continue;
        }
        loops += 1;
        used[start] = true;
        let mut cur = segs[start].1;
        let origin = segs[start].0;
        let mut steps = 1usize;
        for _ in 0..segs.len() {
            if steps >= 2 && (cur.0 - origin.0).powi(2) + (cur.1 - origin.1).powi(2) < tol2 {
                break;
            }
            let mut next_idx = None;
            let mut best_d2 = match_tol2;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let d2 = (segs[j].0 .0 - cur.0).powi(2) + (segs[j].0 .1 - cur.1).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    next_idx = Some(j);
                }
            }
            if let Some(ni) = next_idx {
                used[ni] = true;
                cur = segs[ni].1;
                steps += 1;
            } else {
                break;
            }
        }
    }

    SectionReport {
        z,
        area: 0.5 * area2.abs(),
        perimeter,
        loops,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        size: [max_x - min_x, max_y - min_y],
    }
}

/// Align `mesh`'s `min`, `center`, or `max` coordinate along `axis` ('x'|'y'|'z') to `target`.
pub fn align_mesh(mesh: &mut PolyMesh, axis: char, mode: &str, target: f64) -> Result<(), String> {
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Ok(());
    }
    let (mn, mx) = match axis.to_ascii_lowercase() {
        'x' => (bb.min.x, bb.max.x),
        'y' => (bb.min.y, bb.max.y),
        'z' => (bb.min.z, bb.max.z),
        _ => return Err(format!("invalid align axis '{axis}' (use x, y, z)")),
    };
    let cur = match mode.to_lowercase().as_str() {
        "min" | "bottom" | "left" | "front" | "lo" => mn,
        "max" | "top" | "right" | "back" | "hi" => mx,
        "center" | "mid" | "middle" => 0.5 * (mn + mx),
        _ => return Err(format!("invalid align mode '{mode}' (use min, center, max)")),
    };
    let delta = target - cur;
    match axis.to_ascii_lowercase() {
        'x' => mesh.translate(Vec3::new(delta, 0.0, 0.0)),
        'y' => mesh.translate(Vec3::new(0.0, delta, 0.0)),
        _ => mesh.translate(Vec3::new(0.0, 0.0, delta)),
    }
    Ok(())
}

/// Place `mesh` directly on top of `base` (`mesh.min.z = base.max.z + gap`).
pub fn place_on_mesh(mesh: &mut PolyMesh, base: &PolyMesh, gap: f64) {
    let bb_base = base.aabb();
    let bb_m = mesh.aabb();
    if bb_base.is_valid() && bb_m.is_valid() {
        mesh.translate(Vec3::new(0.0, 0.0, (bb_base.max.z + gap) - bb_m.min.z));
    }
}

/// Result of a stateless revolute (`swing_clearance`) or prismatic (`slide_clearance`) sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepClearanceReport {
    /// Minimum surface clearance across all sampled poses (`< 0.0` indicates volumetric collision).
    pub min_clearance: f64,
    /// `true` if any sampled pose volumetrically penetrated the obstacle.
    pub colliding: bool,
    /// Angle (degrees) for `swing_clearance` or travel distance for `slide_clearance` at worst pose.
    pub worst_param: f64,
    /// Representative closest/hit point on the moving part at the worst pose.
    pub hit_point: [f64; 3],
    /// Total number of poses evaluated (including endpoints and tolerance extremes).
    pub samples_tested: usize,
}

impl SweepClearanceReport {
    /// Compact 1-line summary for observation logs.
    #[must_use]
    pub fn summary(&self, kind: &str, moving: &str, obstacle: &str, unit: &str) -> String {
        if self.colliding {
            format!(
                "{kind}({moving}, {obstacle}): COLLIDING at {:.2}{unit} hit=[{:.3},{:.3},{:.3}] (samples={})",
                self.worst_param,
                self.hit_point[0],
                self.hit_point[1],
                self.hit_point[2],
                self.samples_tested,
            )
        } else {
            format!(
                "{kind}({moving}, {obstacle}): CLEAR min_dist={:.4} at {:.2}{unit} (samples={})",
                self.min_clearance, self.worst_param, self.samples_tested,
            )
        }
    }
}

fn rotate_pt_about_axis(p: Vec3, origin: Vec3, axis_unit: Vec3, rad: f64) -> Vec3 {
    let v = p - origin;
    let (s, c) = rad.sin_cos();
    let k_dot_v = axis_unit.dot(v);
    let k_cross_v = axis_unit.cross(v);
    origin + v * c + k_cross_v * s + axis_unit * (k_dot_v * (1.0 - c))
}

fn build_sweep_samples(max_val: f64, steps: usize, tol: f64) -> Vec<f64> {
    let n = steps.clamp(2, 256);
    let mut vals = Vec::with_capacity(n + 3);
    for i in 0..=n {
        vals.push(max_val * (i as f64) / (n as f64));
    }
    if tol.is_finite() && tol > 0.0 {
        let sign = if max_val >= 0.0 { 1.0 } else { -1.0 };
        vals.push(-sign * tol);
        vals.push(max_val + sign * tol);
    }
    vals
}

/// Stateless revolute articulation clearance sweep around `(origin, axis)` from `0` to `deg`
/// (always testing exact endpoints and optional `tol_deg` overtravel extremes).
///
/// # Errors
/// Returns an error if `axis` is zero-length or parameters are non-finite.
pub fn swing_clearance(
    moving: &PolyMesh,
    obstacle: &PolyMesh,
    origin: Vec3,
    axis: Vec3,
    deg: f64,
    steps: usize,
    tol_deg: f64,
) -> Result<SweepClearanceReport, String> {
    if !deg.is_finite() || !tol_deg.is_finite() || tol_deg < 0.0 {
        return Err("swing_clear: deg must be finite and tol >= 0".into());
    }
    if axis.len_sq() <= 1e-18 || !axis.x.is_finite() || !axis.y.is_finite() || !axis.z.is_finite() {
        return Err("swing_clear: axis must be a non-zero finite vector".into());
    }
    let ax = axis.normalized();
    let samples = build_sweep_samples(deg, steps, tol_deg);

    let mut best_clear = f64::INFINITY;
    let mut colliding = false;
    let mut worst_param = 0.0;
    let mut hit_point = [0.0f64; 3];
    let mut posed = moving.clone();

    for &ang in &samples {
        let rad = ang.to_radians();
        for (dst, &src) in posed.verts.iter_mut().zip(&moving.verts) {
            *dst = rotate_pt_about_axis(src, origin, ax, rad);
        }
        let rep = clearance(&posed, obstacle);
        if rep.intersecting {
            return Ok(SweepClearanceReport {
                min_clearance: -1e-6,
                colliding: true,
                worst_param: ang,
                hit_point: rep.closest_a,
                samples_tested: samples.len(),
            });
        }
        let dist = if rep.flush_contact { 0.0 } else { rep.min_distance };
        if dist < best_clear {
            best_clear = dist;
            worst_param = ang;
            hit_point = rep.closest_a;
            colliding = false;
        }
    }

    Ok(SweepClearanceReport {
        min_clearance: if best_clear.is_finite() { best_clear } else { 0.0 },
        colliding,
        worst_param,
        hit_point,
        samples_tested: samples.len(),
    })
}

/// Stateless prismatic articulation clearance sweep translating `moving` along `dir` from `0` to
/// `dist` (always testing exact endpoints and optional `tol_dist` overtravel extremes).
///
/// # Errors
/// Returns an error if `dir` is zero-length or parameters are non-finite.
pub fn slide_clearance(
    moving: &PolyMesh,
    obstacle: &PolyMesh,
    dir: Vec3,
    dist: f64,
    steps: usize,
    tol_dist: f64,
) -> Result<SweepClearanceReport, String> {
    if !dist.is_finite() || !tol_dist.is_finite() || tol_dist < 0.0 {
        return Err("slide_clear: dist must be finite and tol >= 0".into());
    }
    if dir.len_sq() <= 1e-18 || !dir.x.is_finite() || !dir.y.is_finite() || !dir.z.is_finite() {
        return Err("slide_clear: dir must be a non-zero finite vector".into());
    }
    let d_unit = dir.normalized();
    let samples = build_sweep_samples(dist, steps, tol_dist);

    let mut best_clear = f64::INFINITY;
    let mut worst_param = 0.0;
    let mut hit_point = [0.0f64; 3];
    let mut posed = moving.clone();

    for &t in &samples {
        let delta = d_unit * t;
        for (dst, &src) in posed.verts.iter_mut().zip(&moving.verts) {
            *dst = src + delta;
        }
        let rep = clearance(&posed, obstacle);
        if rep.intersecting {
            return Ok(SweepClearanceReport {
                min_clearance: -1e-6,
                colliding: true,
                worst_param: t,
                hit_point: rep.closest_a,
                samples_tested: samples.len(),
            });
        }
        let d = if rep.flush_contact { 0.0 } else { rep.min_distance };
        if d < best_clear {
            best_clear = d;
            worst_param = t;
            hit_point = rep.closest_a;
        }
    }

    Ok(SweepClearanceReport {
        min_clearance: if best_clear.is_finite() { best_clear } else { 0.0 },
        colliding: false,
        worst_param,
        hit_point,
        samples_tested: samples.len(),
    })
}

/// Check whether a list of named assembly parts forms a single connected contact graph
/// (treating `FlushContact` and `Intersecting` part pairs as connected). Returns `(is_connected, component_count)`.
#[must_use]
pub fn is_assembly_connected(parts: &[(&str, &PolyMesh)], tol: Option<f64>) -> (bool, usize) {
    let n = parts.len();
    if n <= 1 {
        return (true, n);
    }
    let mut parents: Vec<u32> = (0..n as u32).collect();
    for i in 0..n {
        for j in (i + 1)..n {
            let (kind, _) = classify_contact(parts[i].1, parts[j].1, 1e-3, tol);
            if matches!(kind, ContactKind::FlushContact | ContactKind::Intersecting) {
                crate::invariants::dsu_union(&mut parents, i as u32, j as u32);
            }
        }
    }
    let mut roots: Vec<u32> = (0..n as u32)
        .map(|i| crate::invariants::dsu_find(&mut parents, i))
        .collect();
    roots.sort_unstable();
    roots.dedup();
    (roots.len() == 1, roots.len())
}
