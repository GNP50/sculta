//! Ultra-fast, zero-HashMap, tolerance-guided BVH-localized CSG boolean engine
//! with deterministic repair pipeline and perturbation retry.
//!
//! Algorithm (inspired by Zhou et al. 2016 "Mesh Arrangements for Solid Geometry"):
//! 1. Normalize operands into a shared unit cube around their combined AABB center so all
//!    floating-point tolerances stay scale-invariant across arbitrary part dimensions.
//! 2. Build lightweight flat binary AABB-BVHs over triangles of A and B (~20-50 us).
//! 3. Partition A into A_hit (triangles whose AABB overlaps at least one triangle of B)
//!    and A_far (guaranteed non-intersecting!). Do the same for B -> B_hit, B_far.
//! 4. Classify A_far against solid B (and B_far against solid A) in O(log N) per triangle
//!    using BVH-accelerated ray-parity / Generalized Winding Number (no splitting ever!).
//! 5. Split ONLY each triangle `ta` in A_hit against ONLY the ~2-8 triangles `tb` of B
//!    that actually overlap `ta`'s AABB (and vice versa for B_hit): a constrained Delaunay
//!    triangulation of the exact intersection segments (`split_tri_arrangement`), or, for
//!    what that cannot prove, plane splitting into stack-inline `SmallVec<[Vec3; 8]>` polygons.
//! 6. Classify each region (or plane-split fragment) once via BVH winding number (with
//!    coplanar normal tie-breaking when a fragment lies on a face of the opposing mesh).
//! 7. Sort-based spatial vertex welding + deterministic opposing-tri cancellation +
//!    spatial-grid T-junction elimination + seam snapping + folded-flap pruning.
//! 8. Deterministic perturbation retry (2 nudged `(shift, scale)` attempts) on grazing curved seams,
//!    un-normalizing the final mesh back to world coordinates.

mod boxes;

use crate::sorting::SharedSort as _;
use crate::analytic::SurfaceRef;
use crate::bvh4::Bvh4;
use crate::fasthash::FastMap;
use crate::math::{Aabb, Vec3};
use crate::mesh::{Face, LineageId, PolyMesh, Tag};
use smallvec::SmallVec;
use std::collections::HashSet;
use std::f64::consts::PI;

const PLANE_EPS: f64 = 1e-7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Difference,
    Intersect,
}

/// Hot triangle geometry (`152 B`), kept separate from cold emission metadata ([`TriMeta`]) so BVH
/// build, ray-parity, AABB queries, plane clipping, and self-intersection passes stay cache-dense.
#[derive(Debug, Clone, Copy)]
struct Tri {
    v: [Vec3; 3],
    normal: Vec3,
    w: f64,
    aabb: Aabb,
}

/// Cold per-triangle provenance (`24 B`), touched only when emitting kept fragments of `src_tris`.
#[derive(Debug, Clone, Copy, Default)]
struct TriMeta {
    tag_idx: u32,
    mat_id: u16,
    surface: Option<SurfaceRef>,
    lineage: LineageId,
}

impl Tri {
    #[inline]
    fn centroid(&self) -> Vec3 {
        (self.v[0] + self.v[1] + self.v[2]) * (1.0 / 3.0)
    }

    #[inline]
    fn center_sum(&self) -> Vec3 {
        self.v[0] + self.v[1] + self.v[2]
    }

    #[inline]
    fn from_verts(v0: Vec3, v1: Vec3, v2: Vec3) -> Option<Self> {
        let n = (v1 - v0).cross(v2 - v0);
        let l = n.len();
        if l < 1e-13 {
            return None;
        }
        let normal = n / l;
        let w = normal.dot(v0);
        let aabb = Aabb {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        };
        Some(Self {
            v: [v0, v1, v2],
            normal,
            w,
            aabb,
        })
    }

    /// Scale-invariant triangle builder: normalizes edge lengths before cross product so valid
    /// micro-scale or macro-scale triangles are never dropped by an absolute area threshold.
    #[inline]
    fn from_verts_rel(v0: Vec3, v1: Vec3, v2: Vec3) -> Option<Self> {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let max_c = e1
            .x
            .abs()
            .max(e1.y.abs())
            .max(e1.z.abs())
            .max(e2.x.abs())
            .max(e2.y.abs())
            .max(e2.z.abs());
        if !max_c.is_finite() || max_c <= 0.0 {
            return None;
        }
        let inv = 1.0 / max_c;
        let n = (e1 * inv).cross(e2 * inv);
        let l = n.len();
        if !l.is_finite() || l < 1e-13 {
            return None;
        }
        let normal = n / l;
        let w = normal.dot(v0);
        let aabb = Aabb {
            min: v0.min(v1).min(v2),
            max: v0.max(v1).max(v2),
        };
        Some(Self {
            v: [v0, v1, v2],
            normal,
            w,
            aabb,
        })
    }
}

struct TriBvh {
    bvh: Bvh4,
    root_aabb: Aabb,
    ray_pad: f64,
    uniform_ray_pad: bool,
    /// Built over only the triangles the parity rays of the queried points can reach (see
    /// `LocalPatch::classify`): the exact winding-number fallback, which needs every triangle,
    /// is then unavailable and `point_inside` records `needed_fallback` instead.
    partial: bool,
    needed_fallback: std::sync::atomic::AtomicBool,
}

/// Directions (and their reciprocals) of `TriBvh::point_inside`'s two parity rays. Every
/// component is positive, which `LocalPatch` relies on to bound the triangles a ray can reach.
const INSIDE_RAYS: [(Vec3, Vec3); 2] = [
    (
        Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 },
        Vec3 { x: 1.0 / 0.7310552815, y: 1.0 / 0.5178911243, z: 1.0 / 0.4442371891 },
    ),
    (
        Vec3 { x: 0.3917284512, y: 0.8129471638, z: 0.4309184726 },
        Vec3 { x: 1.0 / 0.3917284512, y: 1.0 / 0.8129471638, z: 1.0 / 0.4309184726 },
    ),
];

impl TriBvh {
    fn build(tris: &[Tri]) -> Self {
        let bvh = Bvh4::build(tris.len(), |i| tris[i].aabb, |i| tris[i].center_sum());
        let root_aabb = bvh.root_aabb;
        let uniform_ray_pad = !root_aabb.is_valid() || root_aabb.size().len_sq() <= 100.0;
        let ray_pad = if uniform_ray_pad {
            1e-4
        } else {
            aabb_ray_pad(&root_aabb)
        };
        Self {
            bvh,
            root_aabb,
            ray_pad,
            uniform_ray_pad,
            partial: false,
            needed_fallback: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Mark this BVH as covering only the ray-reachable part of a solid whose bounds are
    /// `full_bounds`. Early-outs and the ray-pad mode then match a BVH over the whole solid.
    fn into_partial(mut self, full_bounds: Aabb) -> Self {
        if self.bvh.is_empty() {
            // Keep the empty-BVH early-outs (`point_inside` answers outside): never reached by
            // a patch, which always has triangles near B.
            return self;
        }
        self.bvh = self.bvh.with_root_aabb(full_bounds);
        self.root_aabb = full_bounds;
        self.uniform_ray_pad = full_bounds.size().len_sq() <= 100.0;
        self.ray_pad = if self.uniform_ray_pad {
            1e-4
        } else {
            aabb_ray_pad(&full_bounds)
        };
        self.partial = true;
        self
    }

    /// Collect all triangle indices whose leaf lane AABB overlaps `query` (within `eps`).
    #[inline]
    fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<u32>) {
        self.bvh.query_aabb(query, eps, out);
    }

    /// Fast O(log N) exact ray-parity inside test along a non-axis-aligned golden-ratio ray
    /// accelerated by 4-wide SIMD [`Bvh4`] child pruning. If ray 1 grazes an edge/vertex, tries a
    /// second independent irrational ray before falling back to exact Generalized Winding Number.
    fn point_inside(&self, tris: &[Tri], p: Vec3) -> bool {
        if self.bvh.is_empty() || !self.root_aabb.overlaps(&Aabb { min: p, max: p }, 1e-6) {
            return false;
        }
        let p_lo = p + Vec3::splat(self.ray_pad);
        let p_hi = p - Vec3::splat(self.ray_pad);
        let uniform = self.uniform_ray_pad;
        for &(ray_dir, inv_dir) in &INSIDE_RAYS {
            let mut hits = 0u32;
            let completed = self.bvh.traverse_pos_ray(p_lo, p_hi, inv_dir, |leaf| {
                for &ti in leaf {
                    let lt = &tris[ti as usize];
                    let hit_bb = if uniform {
                        ray_hits_aabb_preshifted(p_lo, p_hi, inv_dir, &lt.aabb)
                    } else {
                        ray_hits_aabb_padded(p, inv_dir, &lt.aabb, aabb_ray_pad(&lt.aabb))
                    };
                    if !hit_bb {
                        continue;
                    }
                    match ray_tri_intersect(p, ray_dir, lt.v[0], lt.v[1], lt.v[2]) {
                        RayHit::Hit => hits += 1,
                        RayHit::Graze => return false,
                        RayHit::Miss => {}
                    }
                }
                true
            });
            if completed {
                return (hits & 1) == 1;
            }
        }
        if self.partial {
            // The winding number needs the whole solid; the caller retries globally.
            self.needed_fallback
                .store(true, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        // Exact Generalized Winding Number fallback (Jacobson et al. 2013)
        winding_number(tris, p).abs() > 0.5
    }
}

#[inline(always)]
fn ray_hits_aabb_preshifted(p_lo: Vec3, p_hi: Vec3, inv_d: Vec3, bb: &Aabb) -> bool {
    let tx0 = (bb.min.x - p_lo.x) * inv_d.x;
    let tx1 = (bb.max.x - p_hi.x) * inv_d.x;
    let ty0 = (bb.min.y - p_lo.y) * inv_d.y;
    let ty1 = (bb.max.y - p_hi.y) * inv_d.y;
    let tz0 = (bb.min.z - p_lo.z) * inv_d.z;
    let tz1 = (bb.max.z - p_hi.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0).max(0.0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin
}

#[expect(
    dead_code,
    reason = "kept as branchless reference helper alongside ray_hits_aabb_dist"
)]
#[inline]
fn ray_hits_aabb(p: Vec3, inv_d: Vec3, bb: &Aabb) -> bool {
    // Since inv_d > 0 on all 3 axes, tmin/tmax are branchless!
    let tx0 = (bb.min.x - p.x) * inv_d.x;
    let tx1 = (bb.max.x - p.x) * inv_d.x;
    let ty0 = (bb.min.y - p.y) * inv_d.y;
    let ty1 = (bb.max.y - p.y) * inv_d.y;
    let tz0 = (bb.min.z - p.z) * inv_d.z;
    let tz1 = (bb.max.z - p.z) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin.max(0.0) - 1e-9
}

/// Exact equivalent of `1e-4_f64.max(1e-5 * bb.size().len())` without calling `sqrt()`
/// when `len_sq <= 100.0` (the 99.9% case in normalized CSG space).
#[inline]
fn aabb_ray_pad(bb: &Aabb) -> f64 {
    let len_sq = bb.size().len_sq();
    if len_sq > 100.0 {
        1e-5 * len_sq.sqrt()
    } else {
        1e-4
    }
}

/// Conservative padded slab test (pad >> all ray_tri_intersect tolerances) used as a
/// pure Miss-prefilter: never rejects a triangle that could report Hit or Graze.
#[inline]
fn ray_hits_aabb_padded(p: Vec3, inv_d: Vec3, bb: &Aabb, pad: f64) -> bool {
    let tx0 = (bb.min.x - p.x - pad) * inv_d.x;
    let tx1 = (bb.max.x - p.x + pad) * inv_d.x;
    let ty0 = (bb.min.y - p.y - pad) * inv_d.y;
    let ty1 = (bb.max.y - p.y + pad) * inv_d.y;
    let tz0 = (bb.min.z - p.z - pad) * inv_d.z;
    let tz1 = (bb.max.z - p.z + pad) * inv_d.z;
    let tmin = tx0.max(ty0).max(tz0).max(0.0);
    let tmax = tx1.min(ty1).min(tz1);
    tmax >= tmin
}

enum RayHit {
    Miss,
    Hit,
    Graze,
}

#[inline]
fn ray_tri_intersect(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> RayHit {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-11 {
        // Ray parallel to triangle plane
        let dist = (orig - v0).dot(e1.cross(e2).normalized()).abs();
        return if dist < 1e-7 { RayHit::Graze } else { RayHit::Miss };
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return RayHit::Miss;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    let t = f * e2.dot(q);
    if t < -1e-6 {
        return RayHit::Miss;
    }
    if t < 1e-6 || u < 1e-6 || v < 1e-6 || u + v > 1.0 - 1e-6 {
        return RayHit::Graze;
    }
    RayHit::Hit
}

/// Half solid angle `atan2(det, denom)` subtended by triangle `t` at `p`
/// (Van Oosterom & Strackee; sum over a closed mesh equals `2*PI * winding_number`).
#[inline]
fn tri_half_solid_angle(t: &Tri, p: Vec3) -> f64 {
    half_solid_angle(&t.v, p)
}

#[inline]
fn half_solid_angle(v: &[Vec3; 3], p: Vec3) -> f64 {
    let a = v[0] - p;
    let b = v[1] - p;
    let c = v[2] - p;
    let la = a.len();
    let lb = b.len();
    let lc = c.len();
    let det = a.dot(b.cross(c));
    let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
    det.atan2(denom)
}

fn winding_number(tris: &[Tri], p: Vec3) -> f64 {
    let mut sum = 0.0;
    for t in tris {
        sum += tri_half_solid_angle(t, p);
    }
    sum / (2.0 * PI)
}

/// Compute the 1D interval `[min, max]` along `dir` where triangle `v` intersects a plane
/// given vertex signed distances `d` to that plane. Returns `None` if all vertices are
/// strictly on one side of the plane.
#[inline]
fn tri_plane_interval(v: &[Vec3; 3], d: [f64; 3], dir: Vec3) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut any = false;
    for i in 0..3 {
        let di = d[i];
        if di.abs() <= PLANE_EPS {
            let t = dir.dot(v[i]);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
        let j = (i + 1) % 3;
        let dj = d[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = v[i].lerp(v[j], s);
            let t = dir.dot(p);
            lo = lo.min(t);
            hi = hi.max(t);
            any = true;
        }
    }
    if any { Some((lo, hi)) } else { None }
}

/// Fast 2D Separating Axis Test for two coplanar triangles sharing normal `n`.
#[inline]
fn coplanar_tris_overlap(ta: &Tri, tb: &Tri) -> bool {
    let n = ta.normal;
    for (p, q) in [(ta, tb), (tb, ta)] {
        for i in 0..3 {
            let a = p.v[i];
            let b = p.v[(i + 1) % 3];
            let c = p.v[(i + 2) % 3];
            // Outward normal in plane
            let mut en = (b - a).cross(n);
            if en.dot(c - a) > 0.0 {
                en = -en;
            }
            let l = en.len();
            if l < 1e-12 {
                continue;
            }
            let en = en / l;
            let w = en.dot(a);
            if en.dot(q.v[0]) - w > PLANE_EPS
                && en.dot(q.v[1]) - w > PLANE_EPS
                && en.dot(q.v[2]) - w > PLANE_EPS
            {
                return false;
            }
        }
    }
    true
}

type PolyVerts = SmallVec<[Vec3; 8]>;

/// Split a convex polygon (moved by value with cached AABB — zero clones when unsplit!) by plane
/// `(n, w)` ONLY IF its AABB overlaps `cut_aabb` AND its cut segment along `line_dir` overlaps
/// `[seg_lo, seg_hi]` (within `1e-5`). Prevents O(k^2) distant shattering!
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "hot inner-loop plane clipper taking precomputed plane, segment, and AABB bounds"
)]
fn split_poly_by_plane_guarded(
    poly: PolyVerts,
    p_bb: Aabb,
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    cut_aabb: &Aabb,
    out: &mut Vec<(PolyVerts, Aabb)>,
) {
    if !p_bb.overlaps(cut_aabb, 1e-5) {
        out.push((poly, p_bb));
        return;
    }
    let len = poly.len();
    let mut has_pos = false;
    let mut has_neg = false;
    let mut dists: SmallVec<[f64; 8]> = SmallVec::with_capacity(len);
    for &v in &poly {
        let d = n.dot(v) - w;
        dists.push(d);
        if d > PLANE_EPS {
            has_pos = true;
        } else if d < -PLANE_EPS {
            has_neg = true;
        }
    }
    if !(has_pos && has_neg) {
        out.push((poly, p_bb));
        return;
    }

    // Fast pre-check: compute the cut interval [p_lo, p_hi] AND cache crossing points so we never divide/lerp twice!
    let mut p_lo = f64::INFINITY;
    let mut p_hi = f64::NEG_INFINITY;
    let mut crossings: SmallVec<[(usize, Vec3); 2]> = SmallVec::new();
    for i in 0..len {
        let di = dists[i];
        if di.abs() <= PLANE_EPS {
            let t = line_dir.dot(poly[i]);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
        let j = (i + 1) % len;
        let dj = dists[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = poly[i].lerp(poly[j], s);
            crossings.push((i, p));
            let t = line_dir.dot(p);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
    }
    if p_hi < seg_lo - 1e-5 || p_lo > seg_hi + 1e-5 {
        out.push((poly, p_bb));
        return;
    }

    let mut front: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut back: PolyVerts = SmallVec::with_capacity(len + 1);
    let mut f_bb = Aabb::empty();
    let mut b_bb = Aabb::empty();
    let mut c_cursor = 0usize;
    for i in 0..len {
        let di = dists[i];
        let vi = poly[i];
        if di >= -PLANE_EPS {
            front.push(vi);
            f_bb.include(vi);
        }
        if di <= PLANE_EPS {
            back.push(vi);
            b_bb.include(vi);
        }
        if c_cursor < crossings.len() && crossings[c_cursor].0 == i {
            let p = crossings[c_cursor].1;
            c_cursor += 1;
            front.push(p);
            f_bb.include(p);
            back.push(p);
            b_bb.include(p);
        }
    }
    if front.len() >= 3 {
        out.push((front, f_bb));
    }
    if back.len() >= 3 {
        out.push((back, b_bb));
    }
}

struct CutPlane {
    n: Vec3,
    w: f64,
    line_dir: Vec3,
    seg_lo: f64,
    seg_hi: f64,
    aabb: Aabb,
}

/// Clip a single triangle `ta` against ONLY the deduplicated local planes of opposing triangles
/// `other_tris[cand]` that ACTUALLY intersect `ta` in 3D (Möller 1997 interval test + plane merge).
fn subdivide_tri_local(
    ta: &Tri,
    cands: &[u32],
    other_tris: &[Tri],
    scratch_a: &mut Vec<(PolyVerts, Aabb)>,
    scratch_b: &mut Vec<(PolyVerts, Aabb)>,
    cuts: &mut Vec<CutPlane>,
    coplanar_cands: &mut Vec<u32>,
) -> bool {
    scratch_a.clear();
    cuts.clear();
    coplanar_cands.clear();

    for &ci in cands {
        let tb = &other_tris[ci as usize];
        let d0 = ta.normal.dot(tb.v[0]) - ta.w;
        let d1 = ta.normal.dot(tb.v[1]) - ta.w;
        let d2 = ta.normal.dot(tb.v[2]) - ta.w;
        if (d0 > PLANE_EPS && d1 > PLANE_EPS && d2 > PLANE_EPS)
            || (d0 < -PLANE_EPS && d1 < -PLANE_EPS && d2 < -PLANE_EPS)
        {
            continue;
        }
        let dot_n = ta.normal.dot(tb.normal).abs();
        if dot_n > 1.0 - 1e-6 {
            if !coplanar_tris_overlap(ta, tb) {
                continue;
            }
            coplanar_cands.push(ci);
            for ei in 0..3 {
                let va = tb.v[ei];
                let vb = tb.v[(ei + 1) % 3];
                let edge = vb - va;
                let elen = edge.len();
                if elen < 1e-12 {
                    continue;
                }
                let edge_dir = edge / elen;
                let en = edge.cross(tb.normal).normalized();
                if en.len_sq() < 1e-12 {
                    continue;
                }
                let ew = en.dot(va);
                let s0 = edge_dir.dot(va);
                let s1 = edge_dir.dot(vb);
                let (seg_lo, seg_hi) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
                let ebb = Aabb { min: va.min(vb), max: va.max(vb) };
                push_or_merge_cut(cuts, en, ew, edge_dir, seg_lo, seg_hi, ebb);
            }
        } else {
            let e0 = tb.normal.dot(ta.v[0]) - tb.w;
            let e1 = tb.normal.dot(ta.v[1]) - tb.w;
            let e2 = tb.normal.dot(ta.v[2]) - tb.w;
            if (e0 > PLANE_EPS && e1 > PLANE_EPS && e2 > PLANE_EPS)
                || (e0 < -PLANE_EPS && e1 < -PLANE_EPS && e2 < -PLANE_EPS)
            {
                continue;
            }
            let line_dir = ta.normal.cross(tb.normal);
            let llen = line_dir.len();
            if llen < 1e-12 {
                continue;
            }
            let line_dir = line_dir / llen;
            let Some((tb_lo, tb_hi)) = tri_plane_interval(&tb.v, [d0, d1, d2], line_dir) else {
                continue;
            };
            let Some((ta_lo, ta_hi)) = tri_plane_interval(&ta.v, [e0, e1, e2], line_dir) else {
                continue;
            };
            if ta_hi < tb_lo - 1e-5 || tb_hi < ta_lo - 1e-5 {
                continue;
            }
            push_or_merge_cut(cuts, tb.normal, tb.w, line_dir, tb_lo, tb_hi, tb.aabb);
        }
    }

    if cuts.is_empty() {
        return false;
    }

    let mut init: PolyVerts = SmallVec::new();
    init.extend_from_slice(&ta.v);
    scratch_a.push((init, ta.aabb));

    let mut did_split = false;
    for cut in cuts.iter() {
        // Hard OOM guard on pathological/self-intersecting fuzzed meshes
        if scratch_a.len() >= 4096 {
            break;
        }
        let prev_len = scratch_a.len();
        scratch_b.clear();
        for (p, p_bb) in scratch_a.drain(..) {
            split_poly_by_plane_guarded(p, p_bb, cut.n, cut.w, cut.line_dir, cut.seg_lo, cut.seg_hi, &cut.aabb, scratch_b);
        }
        if scratch_b.len() > prev_len {
            did_split = true;
        }
        std::mem::swap(scratch_a, scratch_b);
    }
    did_split
}

#[inline]
fn push_or_merge_cut(
    cuts: &mut Vec<CutPlane>,
    mut n: Vec3,
    mut w: f64,
    mut line_dir: Vec3,
    mut seg_lo: f64,
    mut seg_hi: f64,
    aabb: Aabb,
) {
    // Canonicalize normal sign so coplanar opposing tris merge cleanly
    let flip = if n.x.abs() > 1e-7 {
        n.x < 0.0
    } else if n.y.abs() > 1e-7 {
        n.y < 0.0
    } else {
        n.z < 0.0
    };
    if flip {
        n = -n;
        w = -w;
    }
    for c in cuts.iter_mut() {
        if c.n.dot(n) > 1.0 - 1e-8 && (c.w - w).abs() < 1e-6 {
            // Same plane! Align line_dir sign and merge interval if overlapping/adjacent
            let d = c.line_dir.dot(line_dir);
            if d.abs() > 1.0 - 1e-6 {
                if d < 0.0 {
                    let (lo, hi) = (-seg_hi, -seg_lo);
                    seg_lo = lo;
                    seg_hi = hi;
                    line_dir = -line_dir;
                }
                if seg_hi >= c.seg_lo - 1e-4 && seg_lo <= c.seg_hi + 1e-4 {
                    c.seg_lo = c.seg_lo.min(seg_lo);
                    c.seg_hi = c.seg_hi.max(seg_hi);
                    c.aabb.min = c.aabb.min.min(aabb.min);
                    c.aabb.max = c.aabb.max.max(aabb.max);
                    return;
                }
            }
        }
    }
    cuts.push(CutPlane { n, w, line_dir, seg_lo, seg_hi, aabb });
}

#[inline]
fn point_in_tri_3d(p: Vec3, t: &Tri) -> bool {
    let e0 = t.v[1] - t.v[0];
    let e1 = t.v[2] - t.v[1];
    let e2 = t.v[0] - t.v[2];
    let c0 = e0.cross(p - t.v[0]).dot(t.normal);
    let c1 = e1.cross(p - t.v[1]).dot(t.normal);
    let c2 = e2.cross(p - t.v[2]).dot(t.normal);
    if c0 >= 0.0 && c1 >= 0.0 && c2 >= 0.0 {
        return true;
    }
    // Outside, `p` is in when within 1e-7 of an edge, the edge itself and not its line: past a
    // needle's sharp corner both long edges' lines stay that close for far longer than the needle.
    let q = p - t.normal * (t.normal.dot(p) - t.w);
    [(t.v[0], e0), (t.v[1], e1), (t.v[2], e2)].into_iter().any(|(a, e)| {
        let s = (q - a).dot(e) / e.len_sq().max(1e-300);
        (q - (a + e * s.clamp(0.0, 1.0))).len_sq() <= 1e-14
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Loc {
    Outside,
    Inside,
    CoplanarSame,
    CoplanarOpp,
}

fn classify_point_vs_mesh(
    p: Vec3,
    n_p: Vec3,
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    local_cands: &[u32],
) -> Loc {
    // Check if `p` lies on a coplanar triangle of `other`, by the normal test `subdivide_tri_local`
    // splits with: a nearly parallel pair it cut along their crossing line is classified by winding
    // on both sides of it, never as coplanar on the fragments that happen to lie within 1e-5 of it.
    for &ci in local_cands {
        let tb = &other_tris[ci as usize];
        let dn = n_p.dot(tb.normal);
        if dn.abs() > 1.0 - 1e-6
            && (tb.normal.dot(p) - tb.w).abs() < 1e-5
            && point_in_tri_3d(p, tb)
        {
            return if dn > 0.0 {
                Loc::CoplanarSame
            } else {
                Loc::CoplanarOpp
            };
        }
    }
    if other_bvh.point_inside(other_tris, p) {
        Loc::Inside
    } else {
        Loc::Outside
    }
}

/// Decide whether a fragment from side A (is_a=true) or side B (is_a=false) is kept,
/// and whether its winding should be flipped.
#[inline]
fn keep_decision(op: BoolOp, is_a: bool, loc: Loc) -> Option<bool> {
    match (op, is_a, loc) {
        // Union: keep A outside B (plus coplanar-same on A); keep B strictly outside A
        (BoolOp::Union, true, Loc::Outside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Union, false, Loc::Outside) => Some(false),

        // Difference (A - B): keep A outside B (plus coplanar-opp on A); keep B inside A (flipped!)
        (BoolOp::Difference, true, Loc::Outside | Loc::CoplanarOpp) => Some(false),
        (BoolOp::Difference, false, Loc::Inside) => Some(true),

        // Intersect (A ∩ B): keep A inside B (plus coplanar-same on A); keep B strictly inside A
        (BoolOp::Intersect, true, Loc::Inside | Loc::CoplanarSame) => Some(false),
        (BoolOp::Intersect, false, Loc::Inside) => Some(false),

        _ => None,
    }
}

/// High bit of a triangle's `tag_idx` (and of the `op_id` stash during cleanup): the low bits then
/// index a [`ColorSrc`] instead of the tag table. Only faces with a color per corner get one, so
/// parts without colors intern, split and clean up exactly as before.
const COLOR_SRC_BIT: u32 = 1 << 31;

/// A source face with a color per corner, in working space. Every output face that comes from it
/// takes the color at each of its corners from where that corner lies on it, after cleanup, so
/// welds, T-junction splits and flips need not carry colors.
struct ColorSrc {
    /// The face's entry in the tag table.
    tag_idx: u32,
    /// The face's triangles and their corner colors.
    tris: SmallVec<[([Vec3; 3], crate::spatial::CornerColors); 2]>,
}

impl ColorSrc {
    /// `tag_idx` for a face without per-corner colors; otherwise a new [`ColorSrc`] for face `fi`
    /// and its index with [`COLOR_SRC_BIT`] set.
    fn intern(mesh: &PolyMesh, fi: usize, nf_frame: &NormFrame, tag_idx: u32, srcs: &mut Vec<ColorSrc>) -> u32 {
        if srcs.len() >= COLOR_SRC_BIT as usize {
            return tag_idx;
        }
        let Some(src) = Self::from_face(mesh, fi, nf_frame, tag_idx) else {
            return tag_idx;
        };
        srcs.push(src);
        COLOR_SRC_BIT | (srcs.len() - 1) as u32
    }

    fn from_face(mesh: &PolyMesh, fi: usize, nf_frame: &NormFrame, tag_idx: u32) -> Option<Self> {
        let f = &mesh.faces[fi];
        if f.colors.is_empty() || f.colors.len() != f.verts.len() {
            return None;
        }
        let tris = mesh
            .triangulate_face_corners(fi)
            .into_iter()
            .map(|t| (t.map(|ci| nf_frame.to_norm(mesh.verts[f.verts[ci]])), t.map(|ci| f.colors[ci])))
            .collect();
        Some(Self { tag_idx, tris })
    }

    /// The color at `p`: interpolated at the point of the face nearest to `p`.
    fn color_at(&self, p: Vec3) -> [f32; 4] {
        crate::spatial::nearest_corner_color(p, self.tris.iter().map(|(v, c)| (v, c))).unwrap_or([1.0; 4])
    }
}

struct OutTri {
    v: [Vec3; 3],
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
    surface: Option<SurfaceRef>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "boolean polygon fan emission threads face provenance, material, and analytic surface"
)]
fn emit_poly_tris(
    poly: &PolyVerts,
    normal: Vec3,
    flip: bool,
    tag_idx: u32,
    lineage: LineageId,
    mat_id: u16,
    surface: Option<SurfaceRef>,
    out: &mut Vec<OutTri>,
) {
    let surface = if flip { surface.map(SurfaceRef::flipped) } else { surface };
    // Deduplicate & drop strictly collinear boundary points
    let mut pts: PolyVerts = SmallVec::with_capacity(poly.len());
    for &v in poly {
        if pts.last().is_none_or(|&prev| (v - prev).len_sq() > 1e-14) {
            pts.push(v);
        }
    }
    while pts.len() > 1
        && pts
            .first()
            .zip(pts.last())
            .is_some_and(|(&first, &last)| (first - last).len_sq() <= 1e-14)
    {
        pts.pop();
    }
    let mut changed = true;
    while changed && pts.len() >= 3 {
        changed = false;
        let n = pts.len();
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let seg = next - prev;
            let sl = seg.len();
            let h = if sl > 1e-12 {
                (curr - prev).cross(seg).len() / sl
            } else {
                0.0
            };
            if h < 1e-7 {
                pts.remove(i);
                changed = true;
                break;
            }
        }
    }
    if pts.len() < 3 {
        return;
    }
    if pts.len() == 3 {
        let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
        let area2 = (b - a).cross(c - a).len();
        let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
        if area2 / max_e > 1e-8 {
            out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id, surface });
        }
        return;
    }
    // Max-min-height ear triangulation of convex polygon
    while pts.len() > 3 {
        let k = pts.len();
        let mut best_i = 0;
        let mut best_h = -1.0f64;
        for i in 0..k {
            let a = pts[(i + k - 1) % k];
            let b = pts[i];
            let c = pts[(i + 1) % k];
            let cross = (b - a).cross(c - a);
            if cross.dot(normal) <= 0.0 {
                continue;
            }
            let area2 = cross.len();
            let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
            let h = area2 / max_e;
            if h > best_h {
                best_h = h;
                best_i = i;
            }
        }
        let a = pts[(best_i + k - 1) % k];
        let b = pts[best_i];
        let c = pts[(best_i + 1) % k];
        if best_h > 1e-8 {
            let v = if flip { [a, c, b] } else { [a, b, c] };
            out.push(OutTri { v, tag_idx, lineage, mat_id, surface });
        }
        pts.remove(best_i);
    }
    let (a, b, c) = if flip { (pts[0], pts[2], pts[1]) } else { (pts[0], pts[1], pts[2]) };
    let area2 = (b - a).cross(c - a).len();
    let max_e = (b - a).len().max((c - b).len()).max((a - c).len()).max(1e-12);
    if area2 / max_e > 1e-8 {
        out.push(OutTri { v: [a, b, c], tag_idx, lineage, mat_id, surface });
    }
}

fn intern_tags(
    tags: &SmallVec<[Tag; 2]>,
    extra_tag: Option<&str>,
    face_op_id: u32,
    tag_table: &mut Vec<(SmallVec<[Tag; 2]>, u32)>,
) -> u32 {
    // Fast-path lookup against existing unique (tag-set, op_id) pairs (typically only 4-10 per mesh!)
    let Some(et) = extra_tag else {
        if let Some(pos) = tag_table
            .iter()
            .position(|(existing, oid)| *oid == face_op_id && existing.as_slice() == tags.as_slice())
        {
            return pos as u32;
        }
        let id = tag_table.len() as u32;
        tag_table.push((tags.clone(), face_op_id));
        return id;
    };
    let has_et = tags.iter().any(|x| x == et);
    if has_et {
        if let Some(pos) = tag_table
            .iter()
            .position(|(existing, oid)| *oid == face_op_id && existing.as_slice() == tags.as_slice())
        {
            return pos as u32;
        }
        let id = tag_table.len() as u32;
        tag_table.push((tags.clone(), face_op_id));
        return id;
    }
    let mut full = tags.clone();
    full.push(Tag::from(et));
    if let Some(pos) = tag_table
        .iter()
        .position(|(existing, oid)| *oid == face_op_id && existing.as_slice() == full.as_slice())
    {
        return pos as u32;
    }
    let id = tag_table.len() as u32;
    tag_table.push((full, face_op_id));
    id
}

fn remap_face_refs(f: &Face, mat_remap: &[u16], surf_offset: u32) -> (u16, Option<SurfaceRef>) {
    let mat_id = if mat_remap.is_empty() {
        f.mat_id
    } else {
        mat_remap.get(f.mat_id as usize).copied().unwrap_or(0)
    };
    let surface = f.surface.map(|sr| SurfaceRef::new(sr.id + surf_offset, sr.same_sense));
    (mat_id, surface)
}

#[expect(
    clippy::too_many_arguments,
    reason = "triangle extraction threads tags, materials, surfaces and corner colors of each face"
)]
fn extract_tris(
    mesh: &PolyMesh,
    nf_frame: &NormFrame,
    extra_tag: Option<&str>,
    mat_remap: &[u16],
    surf_offset: u32,
    override_op_id: Option<u32>,
    tag_table: &mut Vec<(SmallVec<[Tag; 2]>, u32)>,
    color_srcs: &mut Vec<ColorSrc>,
) -> (Vec<Tri>, Vec<TriMeta>) {
    let cap = mesh.faces.len() * 2;
    let mut out = Vec::with_capacity(cap);
    let mut meta = Vec::with_capacity(cap);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let face_op_id = override_op_id.unwrap_or(f.op_id);
        let tid = intern_tags(&f.tags, extra_tag, face_op_id, tag_table);
        let tid = ColorSrc::intern(mesh, fi, nf_frame, tid, color_srcs);
        let (mat_id, surface) = remap_face_refs(f, mat_remap, surf_offset);
        let tm = TriMeta {
            tag_idx: tid,
            mat_id,
            surface,
            lineage: f.lineage,
        };
        for [a, b, c] in mesh.triangulate_face(fi) {
            if let Some(tri) = Tri::from_verts(
                nf_frame.to_norm(mesh.verts[a]),
                nf_frame.to_norm(mesh.verts[b]),
                nf_frame.to_norm(mesh.verts[c]),
            ) {
                out.push(tri);
                meta.push(tm);
            }
        }
    }
    (out, meta)
}

/// Where triangle `v` meets a plane (signed vertex distances `d`), as the extent of those points
/// along a line: `(lo, lo_ref, hi, hi_ref)` with params `t = dir . p`, from the vertices'
/// projections `pv`. A ref is a vertex (`0..3`) or an edge crossing (`3 + edge`); only the two
/// end points a segment keeps are then built in 3D by [`plane_meet_point`].
#[inline]
fn plane_meet_extent(d: [f64; 3], pv: [f64; 3]) -> Option<(f64, u8, f64, u8)> {
    let mut lo = (f64::INFINITY, 0u8);
    let mut hi = (f64::NEG_INFINITY, 0u8);
    for i in 0..3 {
        if d[i].abs() <= PLANE_EPS {
            if pv[i] < lo.0 {
                lo = (pv[i], i as u8);
            }
            if pv[i] > hi.0 {
                hi = (pv[i], i as u8);
            }
        }
        let j = (i + 1) % 3;
        let (di, dj) = (d[i], d[j]);
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let t = pv[i] + (pv[j] - pv[i]) * (di / (di - dj));
            if t < lo.0 {
                lo = (t, 3 + i as u8);
            }
            if t > hi.0 {
                hi = (t, 3 + i as u8);
            }
        }
    }
    (lo.0 <= hi.0).then_some((lo.0, lo.1, hi.0, hi.1))
}

/// The 3D point behind a [`plane_meet_extent`] ref, interpolated from the edge's
/// lexicographically smaller end, so every triangle sharing that edge (and the other operand's
/// triangle cut by the same plane) computes the bit-identical point.
#[inline]
fn plane_meet_point(v: &[Vec3; 3], d: [f64; 3], r: u8) -> Vec3 {
    if r < 3 {
        return v[r as usize];
    }
    let i = (r - 3) as usize;
    let j = (i + 1) % 3;
    let (p, q, dp, dq) = if (v[i].x, v[i].y, v[i].z) <= (v[j].x, v[j].y, v[j].z) {
        (v[i], v[j], d[i], d[j])
    } else {
        (v[j], v[i], d[j], d[i])
    };
    p.lerp(q, (dp / (dp - dq)).clamp(0.0, 1.0))
}

/// Point-merge distance of the arrangement split (the boolean's own weld distance).
const ARR_MERGE: f64 = 1e-6;
/// Distance at which a point counts as lying on a line in the arrangement split.
const ARR_ON_LINE: f64 = 1e-9;
/// Most points one triangle's arrangement may hold before the plane splitter takes over.
const ARR_MAX_POINTS: usize = 4096;

/// Points that split the edges of `t` longer than `split_len` and touching `near` (the other
/// operand's bounds) into equal pieces (seam edges of a localized rebuild excepted). They depend only on the edge, from its lexicographically
/// smaller end, so both triangles sharing an edge add the bit-identical points: the rebuilt
/// region stays graded to the tool without creating T-junctions.
fn long_edge_points(t: &Tri, split_len: f64, near: &Aabb, fz: &Frozen, out: &mut SmallVec<[Vec3; 16]>) {
    out.clear();
    if !split_len.is_finite() || split_len <= 0.0 {
        return;
    }
    for k in 0..3 {
        let (a, b) = (t.v[k], t.v[(k + 1) % 3]);
        let len = (b - a).len();
        if len <= split_len || len.is_nan() {
            continue;
        }
        let eb = Aabb { min: a.min(b), max: a.max(b) };
        if !eb.overlaps(near, 1e-5) {
            continue;
        }
        if !fz.keys.is_empty() {
            let (ka, kb) = (Frozen::key(a), Frozen::key(b));
            let pair = if ka <= kb { (ka, kb) } else { (kb, ka) };
            if fz.edges.binary_search(&pair).is_ok() {
                continue;
            }
        }
        let n = ((len / split_len).ceil() as usize).min(ARR_MAX_EDGE_PIECES);
        let (p, q) = if (a.x, a.y, a.z) <= (b.x, b.y, b.z) { (a, b) } else { (b, a) };
        for i in 1..n {
            out.push(p + (q - p) * (i as f64 / n as f64));
        }
    }
}

/// Sine of the smallest angle between two crossing planes the exact split handles itself.
const ARR_MIN_SIN: f64 = 0.05;

/// Edge length near the tool, in tool extents, beyond which [`long_edge_points`] splits.
const ARR_GRADE: f64 = 4.0;

/// Most pieces one edge is split into by [`long_edge_points`].
const ARR_MAX_EDGE_PIECES: usize = 32;

/// Intersection segments of `t` with the candidate triangles `cands` of the other operand, into
/// `segs`, and overlapping coplanar candidate indices into `coplanar_cands`. `false` when a
/// crossing is outside what the exact split proves (grazing planes, sub-weld segments).
fn arrangement_segments(
    t: &Tri,
    cands: &[u32],
    other_tris: &[Tri],
    segs: &mut Vec<(Vec3, Vec3)>,
    coplanar_cands: &mut Vec<u32>,
) -> bool {
    segs.clear();
    coplanar_cands.clear();
    for &ci in cands {
        let tb = &other_tris[ci as usize];
        let d = [tb.v[0], tb.v[1], tb.v[2]].map(|p| t.normal.dot(p) - t.w);
        if d.iter().all(|&x| x > PLANE_EPS) || d.iter().all(|&x| x < -PLANE_EPS) {
            continue;
        }
        if t.normal.dot(tb.normal).abs() > 1.0 - 1e-6 {
            if d.iter().any(|&x| x.abs() > PLANE_EPS) {
                return false;
            }
            if coplanar_tris_overlap(t, tb) {
                coplanar_cands.push(ci);
            }
            continue;
        }
        let e = [t.v[0], t.v[1], t.v[2]].map(|p| tb.normal.dot(p) - tb.w);
        if e.iter().all(|&x| x > PLANE_EPS) || e.iter().all(|&x| x < -PLANE_EPS) {
            continue;
        }
        let dir = t.normal.cross(tb.normal);
        let dl = dir.len();
        if dl < ARR_MIN_SIN {
            // Planes meeting at a grazing angle: the meeting line is ill-conditioned.
            return false;
        }
        let dir = dir / dl;
        let Some((alo, alr, ahi, ahr)) = plane_meet_extent(e, t.v.map(|p| dir.dot(p))) else {
            continue;
        };
        let Some((blo, blr, bhi, bhr)) = plane_meet_extent(d, tb.v.map(|p| dir.dot(p))) else {
            continue;
        };
        // Overlap of the two extents; each end point is built from whichever triangle bounds it.
        let lo_t = alo.max(blo);
        let hi_t = ahi.min(bhi);
        if hi_t - lo_t <= 1e-12 {
            continue;
        }
        let lo_p = if alo >= blo { plane_meet_point(&t.v, e, alr) } else { plane_meet_point(&tb.v, d, blr) };
        let hi_p = if ahi <= bhi { plane_meet_point(&t.v, e, ahr) } else { plane_meet_point(&tb.v, d, bhr) };
        let seg_len = (hi_p - lo_p).len();
        if hi_t - lo_t <= 0.5 * ARR_MERGE || seg_len <= ARR_MERGE {
            // Allow a sub-weld tip only when a long crossing from `tb` barely pokes across `t`'s
            // boundary edge (one end on `t`'s edge, the other on `tb`'s vertex, both triangles
            // well larger than `ARR_MERGE`): its boundary endpoint is inserted first in
            // `arrangement_cdt` and the near-boundary vertex merges onto it cleanly (#763).
            let one_end_on_t_boundary = (alo >= blo) != (ahi <= bhi);
            let long_crossing = (bhi - blo) > 10.0 * ARR_MERGE && (ahi - alo) > 10.0 * ARR_MERGE;
            if !(one_end_on_t_boundary && long_crossing) {
                return false;
            }
        }
        segs.push((lo_p, hi_p));
    }
    segs.is_empty() || segs.iter().any(|&(p, q)| (q - p).len() > 10.0 * ARR_MERGE)
}

/// Constrained triangulation of `t` with the segments `segs` and the extra boundary points
/// `steiner`, writing the triangulation and 3D vertex positions into `scratch`. Returns `false`
/// when anything is outside what it proves correct: a degenerate or tiny triangle, too many points,
/// a constraint it cannot recover, a triangulation that does not tile `t`, or a segment chain
/// ending inside `t`.
fn arrangement_cdt(
    t: &Tri,
    segs: &[(Vec3, Vec3)],
    steiner: &[Vec3],
    scratch: &mut crate::cdt::CdtScratch,
) -> bool {
    // 2D frame: drop the dominant normal axis, mirrored so `t` stays counter-clockwise.
    let n = t.normal;
    let (ax, ay, sgn) = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        (1, 2, n.x)
    } else if n.y.abs() >= n.z.abs() {
        (2, 0, n.y)
    } else {
        (0, 1, n.z)
    };
    let comp = |p: Vec3, k: usize| match k {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    };
    let to2 = |p: Vec3| -> [f64; 2] {
        let u = comp(p, ax);
        [if sgn < 0.0 { -u } else { u }, comp(p, ay)]
    };
    let e0 = t.v[1] - t.v[0];
    let e1 = t.v[2] - t.v[1];
    let e2 = t.v[0] - t.v[2];
    let l0 = e0.len();
    let l1 = e1.len();
    let l2 = e2.len();
    let max_edge = l0.max(l1).max(l2);
    if max_edge < 1e-5 {
        return false;
    }
    if !scratch
        .cdt
        .reset([to2(t.v[0]), to2(t.v[1]), to2(t.v[2])], ARR_ON_LINE)
    {
        return false;
    }
    scratch.pts3.clear();
    scratch.pts3.extend_from_slice(&t.v);
    // Inserted points, merged within the weld distance, with the CDT index of each.
    let mut ends: SmallVec<[(Vec3, u32); 32]> = SmallVec::new();
    for (k, &v) in t.v.iter().enumerate() {
        ends.push((v, k as u32));
    }
    let edges = [
        (t.v[0], e0, 1.0 / l0.max(1e-300)),
        (t.v[1], e1, 1.0 / l1.max(1e-300)),
        (t.v[2], e2, 1.0 / l2.max(1e-300)),
    ];
    let on_line_sq = ARR_ON_LINE * ARR_ON_LINE;
    let is_interior = |p: Vec3| -> bool {
        edges.iter().all(|&(a, ab, inv_len)| {
            let c_sq = (p - a).cross(ab).len_sq();
            c_sq * (inv_len * inv_len) > on_line_sq
        })
    };
    // Points on `t`'s boundary go in before interior ones (fewer flips).
    // `slot == 0` is a steiner point; `slot > 0` writes the resolved vertex ID into `seg_idx[slot - 1]`.
    let mut order: SmallVec<[(u32, Vec3); 32]> = SmallVec::new();
    let mut interior: SmallVec<[(u32, Vec3); 32]> = SmallVec::new();
    for &p in steiner {
        order.push((0, p));
    }
    for (si, &(p, q)) in segs.iter().enumerate() {
        let base = (2 * si + 1) as u32;
        for (slot, p) in [(base, p), (base + 1, q)] {
            if is_interior(p) {
                interior.push((slot, p));
            } else {
                order.push((slot, p));
            }
        }
    }
    order.extend_from_slice(&interior);
    let mut seg_idx: SmallVec<[u32; 64]> = SmallVec::new();
    seg_idx.resize(segs.len() * 2, u32::MAX);
    let merge_sq = ARR_MERGE * ARR_MERGE;
    let inv_merge = 1.0 / ARR_MERGE;
    let use_grid = order.len() > 64;
    let cell_of = |p: Vec3| -> Option<(i64, i64, i64)> {
        if p.x.abs() < 1e12 && p.y.abs() < 1e12 && p.z.abs() < 1e12 {
            Some((
                (p.x * inv_merge).floor() as i64,
                (p.y * inv_merge).floor() as i64,
                (p.z * inv_merge).floor() as i64,
            ))
        } else {
            None
        }
    };
    let mut grid: FastMap<(i64, i64, i64), SmallVec<[usize; 2]>> = if use_grid {
        let mut g: FastMap<(i64, i64, i64), SmallVec<[usize; 2]>> =
            crate::fasthash::map_with_capacity(order.len().min(ARR_MAX_POINTS));
        for (idx, &(v, _)) in ends.iter().enumerate() {
            if let Some(c) = cell_of(v) {
                g.entry(c).or_default().push(idx);
            }
        }
        g
    } else {
        FastMap::default()
    };
    for &(slot, p) in &order {
        let existing = if use_grid {
            if let Some((cx, cy, cz)) = cell_of(p) {
                let mut found = None;
                'cell: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &ei in bucket {
                                    let (e, evi) = ends[ei];
                                    if (e - p).len_sq() <= merge_sq {
                                        found = Some(evi);
                                        break 'cell;
                                    }
                                }
                            }
                        }
                    }
                }
                found
            } else {
                ends.iter()
                    .find(|&&(e, _)| (e - p).len_sq() <= merge_sq)
                    .map(|&(_, vi)| vi)
            }
        } else {
            ends.iter()
                .find(|&&(e, _)| (e - p).len_sq() <= merge_sq)
                .map(|&(_, vi)| vi)
        };
        if let Some(existing_vi) = existing {
            if slot > 0 {
                seg_idx[(slot - 1) as usize] = existing_vi;
            }
            continue;
        }
        if scratch.cdt.p.len() >= ARR_MAX_POINTS {
            return false;
        }
        let Some(vi) = scratch.cdt.insert(to2(p)) else {
            return false;
        };
        if vi as usize == scratch.pts3.len() {
            scratch.pts3.push(p);
        } else if vi as usize > scratch.pts3.len() {
            return false;
        }
        let end_idx = ends.len();
        ends.push((p, vi));
        if use_grid {
            if let Some(c) = cell_of(p) {
                grid.entry(c).or_default().push(end_idx);
            }
        }
        if slot > 0 {
            seg_idx[(slot - 1) as usize] = vi;
        }
    }
    for si in 0..segs.len() {
        let a = seg_idx[2 * si];
        let b = seg_idx[2 * si + 1];
        if a == u32::MAX || b == u32::MAX {
            return false;
        }
        if a != b && scratch.constrain(a, b).is_none() {
            return false;
        }
    }
    let nt = scratch.cdt.t.len();
    let mut area_sum = 0.0;
    for ti in 0..nt {
        let a2 = scratch.cdt.area2(ti);
        if a2 <= 0.0 || a2.is_nan() {
            return false;
        }
        area_sum += a2;
    }
    let total = scratch.cdt.area2_of_corners();
    let err = (area_sum - total).abs();
    if err > 1e-9 * total.abs() || err.is_nan() {
        return false;
    }
    // Intersection curves end only on `t`'s boundary: an interior vertex with an odd number of
    // constraint edges is a dangling curve, and the regions would not separate inside from outside.
    scratch.deg.clear();
    scratch.deg.resize(scratch.cdt.p.len(), 0);
    for ti in 0..nt {
        let fx = scratch.cdt.fixed[ti];
        let tri = scratch.cdt.t[ti];
        for k in 0..3 {
            if fx[k] {
                scratch.deg[tri[(k + 1) % 3] as usize] += 1;
                scratch.deg[tri[(k + 2) % 3] as usize] += 1;
            }
        }
    }
    for (vi, &dg) in scratch.deg.iter().enumerate().skip(3) {
        // Each interior constraint edge was counted from both sides.
        if (dg / 2) % 2 == 1 && is_interior(scratch.pts3[vi]) {
            return false;
        }
    }
    true
}

#[inline]
fn push_out_tri(m: &TriMeta, v: [Vec3; 3], flip: bool, out: &mut Vec<OutTri>) {
    let v = if flip { [v[0], v[2], v[1]] } else { v };
    let surface = if flip { m.surface.map(SurfaceRef::flipped) } else { m.surface };
    out.push(OutTri {
        v,
        tag_idx: m.tag_idx,
        lineage: m.lineage,
        mat_id: m.mat_id,
        surface,
    });
}

/// Emit `t` whole (no cut), split at its `steiner` edge points when there are any.
fn emit_whole_tri(
    t: &Tri,
    m: &TriMeta,
    steiner: &[Vec3],
    flip: bool,
    out: &mut Vec<OutTri>,
    cdt_scratch: &mut crate::cdt::CdtScratch,
) {
    if !steiner.is_empty() && arrangement_cdt(t, &[], steiner, cdt_scratch) {
        for tri in &cdt_scratch.cdt.t {
            push_out_tri(m, tri.map(|i| cdt_scratch.pts3[i as usize]), flip, out);
        }
        return;
    }
    push_out_tri(m, t.v, flip, out);
}

/// Split `t` exactly along its intersection segments with `other` (a constrained triangulation
/// with no vertices beyond the segment end points and `steiner`), classify each region it bounds
/// once, and emit the kept triangles. Unlike plane splitting this never carries a cut on to
/// `t`'s edges, so the neighbours of `t` see no T-junctions. Returns `false`, emitting nothing,
/// whenever the input is outside what it proves correct (coplanar overlaps, crossing or dangling
/// segments, tiny or degenerate triangles, failed constraint recovery): the plane splitter runs.
#[expect(clippy::too_many_arguments, reason = "per-triangle split stage of process_csg_tris")]
fn split_tri_arrangement(
    t: &Tri,
    tm: &TriMeta,
    cands: &[u32],
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    op: BoolOp,
    is_a: bool,
    steiner: &[Vec3],
    out_tris: &mut Vec<OutTri>,
    segs: &mut Vec<(Vec3, Vec3)>,
    coplanar_cands: &mut Vec<u32>,
    cdt_scratch: &mut crate::cdt::CdtScratch,
) -> bool {
    if !arrangement_segments(t, cands, other_tris, segs, coplanar_cands) {
        return false;
    }
    if segs.is_empty() {
        let tc = t.centroid();
        let loc = classify_point_vs_mesh(tc, t.normal, other_tris, other_bvh, coplanar_cands);
        if !coplanar_cands.is_empty() {
            for &v in &t.v {
                let p = tc.lerp(v, 0.9);
                if classify_point_vs_mesh(p, t.normal, other_tris, other_bvh, coplanar_cands) != loc {
                    return false;
                }
            }
        }
        if let Some(flip) = keep_decision(op, is_a, loc) {
            emit_whole_tri(t, tm, steiner, flip, out_tris, cdt_scratch);
        }
        return true;
    }
    if !arrangement_cdt(t, segs, steiner, cdt_scratch) {
        return false;
    }
    let nt = cdt_scratch.cdt.t.len();
    let n_regions = cdt_scratch.compute_regions();
    cdt_scratch.rep.clear();
    cdt_scratch.rep.resize(n_regions, (-1.0, 0));
    for ti in 0..nt {
        let a2 = cdt_scratch.cdt.area2(ti);
        let r = &mut cdt_scratch.rep[cdt_scratch.label[ti] as usize];
        if a2 > r.0 {
            *r = (a2, ti);
        }
    }
    cdt_scratch.keep.clear();
    cdt_scratch.keep.reserve(n_regions);
    for r_idx in 0..n_regions {
        let ti = cdt_scratch.rep[r_idx].1;
        let tri = cdt_scratch.cdt.t[ti];
        let c = (cdt_scratch.pts3[tri[0] as usize]
            + cdt_scratch.pts3[tri[1] as usize]
            + cdt_scratch.pts3[tri[2] as usize])
            * (1.0 / 3.0);
        cdt_scratch.keep.push(keep_decision(
            op,
            is_a,
            classify_point_vs_mesh(c, t.normal, other_tris, other_bvh, coplanar_cands),
        ));
    }
    for ti in 0..nt {
        if let Some(flip) = cdt_scratch.keep[cdt_scratch.label[ti] as usize] {
            let tri = cdt_scratch.cdt.t[ti];
            push_out_tri(tm, tri.map(|i| cdt_scratch.pts3[i as usize]), flip, out_tris);
        }
    }
    true
}

#[expect(clippy::too_many_arguments, reason = "a run of triangles of one side of the split stage")]
fn process_csg_tris(
    src_tris: &[Tri],
    src_meta: &[TriMeta],
    other_tris: &[Tri],
    other_bvh: &TriBvh,
    op: BoolOp,
    is_a: bool,
    split_len: f64,
    fz: &Frozen,
    arrangement: bool,
    out_tris: &mut Vec<OutTri>,
) {
    if src_tris.is_empty() {
        return;
    }
    let mut cands: Vec<u32> = Vec::with_capacity(32);
    let mut scratch_a: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut scratch_b: Vec<(PolyVerts, Aabb)> = Vec::with_capacity(16);
    let mut cuts: Vec<CutPlane> = Vec::with_capacity(16);
    let mut coplanar_cands: Vec<u32> = Vec::with_capacity(8);
    let mut segs: Vec<(Vec3, Vec3)> = Vec::with_capacity(32);
    let mut steiner: SmallVec<[Vec3; 16]> = SmallVec::new();
    let mut cdt_scratch = crate::cdt::CdtScratch::with_capacity(64, 128);
    let root_bb = other_bvh.root_aabb;

    for (ti, t) in src_tris.iter().enumerate() {
        // Ultra-fast root-AABB rejection: guaranteed strictly outside opposing solid -> zero BVH/ray work!
        if !t.aabb.overlaps(&root_bb, 1e-5) {
            if let Some(flip) = keep_decision(op, is_a, Loc::Outside) {
                push_out_tri(&src_meta[ti], t.v, flip, out_tris);
            }
            continue;
        }
        let tm = &src_meta[ti];
        long_edge_points(t, split_len, &root_bb, fz, &mut steiner);
        other_bvh.query_aabb(&t.aabb, 1e-5, &mut cands);
        if cands.is_empty() {
            let loc = if other_bvh.point_inside(other_tris, t.centroid()) {
                Loc::Inside
            } else {
                Loc::Outside
            };
            if let Some(flip) = keep_decision(op, is_a, loc) {
                emit_whole_tri(t, tm, &steiner, flip, out_tris, &mut cdt_scratch);
            }
            continue;
        }
        if arrangement
            && split_tri_arrangement(
                t,
                tm,
                &cands,
                other_tris,
                other_bvh,
                op,
                is_a,
                &steiner,
                out_tris,
                &mut segs,
                &mut coplanar_cands,
                &mut cdt_scratch,
            )
        {
            continue;
        }
        subdivide_tri_local(t, &cands, other_tris, &mut scratch_a, &mut scratch_b, &mut cuts, &mut coplanar_cands);
        if scratch_a.is_empty() {
            // No cutting plane intersected `t` — classify `t.centroid()` directly without polygon emission
            let loc = classify_point_vs_mesh(t.centroid(), t.normal, other_tris, other_bvh, &coplanar_cands);
            if let Some(flip) = keep_decision(op, is_a, loc) {
                push_out_tri(tm, t.v, flip, out_tris);
            }
            continue;
        }
        for (poly, _) in &scratch_a {
            let mut c = Vec3::ZERO;
            for &v in poly {
                c += v;
            }
            c = c / (poly.len() as f64);
            let loc = classify_point_vs_mesh(c, t.normal, other_tris, other_bvh, &coplanar_cands);
            if let Some(flip) = keep_decision(op, is_a, loc) {
                emit_poly_tris(
                    poly,
                    t.normal,
                    flip,
                    tm.tag_idx,
                    tm.lineage,
                    tm.mat_id,
                    tm.surface,
                    out_tris,
                );
            }
        }
    }
}

/// Precomputed operand-A state (`tris_a`, `meta_a`, `bvh_a`, material remap, tag table prefix) so
/// perturbation retries only re-triangulate and re-index perturbed operand B.
struct PreparedCsgA<'a> {
    a: &'a PolyMesh,
    nf_frame: NormFrame,
    tris_a: Vec<Tri>,
    meta_a: Vec<TriMeta>,
    bvh_a: TriBvh,
    /// The leading `n_src_a` triangles of `tris_a` (paired 1:1 with `meta_a`) are subdivided and
    /// emitted (all of A for a global boolean, the patch for a localized one); the rest only
    /// classify B's fragments, which are still ray-tested against the whole closed solid A.
    n_src_a: usize,
    /// Seam with the untouched faces (empty for a global boolean).
    frozen: Frozen,
    localized: bool,
    /// Split triangles exactly along their intersection segments ([`split_tri_arrangement`]);
    /// off, every cut triangle goes to the plane splitter.
    arrangement: bool,
    tag_table: Vec<(SmallVec<[Tag; 2]>, u32)>,
    tag_table_a_len: usize,
    color_srcs: Vec<ColorSrc>,
    color_srcs_a_len: usize,
    merged_mats: Vec<crate::mesh::Material>,
    b_mat_remap: Vec<u16>,
}

/// Uniform working-space coordinate transform so localized and global booleans read `a`'s vertices
/// on demand without cloning `a` when normalization is active.
#[derive(Clone, Copy)]
struct NormFrame {
    center: Vec3,
    scale: f64,
    inv_scale: f64,
    active: bool,
}

impl NormFrame {
    const IDENTITY: Self = Self {
        center: Vec3::ZERO,
        scale: 1.0,
        inv_scale: 1.0,
        active: false,
    };

    #[inline]
    fn to_norm(self, p: Vec3) -> Vec3 {
        if self.active {
            (p - self.center) * self.inv_scale
        } else {
            p
        }
    }

    #[inline]
    fn to_world(self, p: Vec3) -> Vec3 {
        if self.active {
            p * self.scale + self.center
        } else {
            p
        }
    }
}

impl<'a> PreparedCsgA<'a> {
    /// `local`: emit only the patch faces (transforming `a`'s selected vertices via `nf_frame`),
    /// with every other reachable face kept for classification; `None` extracts all of `a`.
    fn with_faces(
        a: &'a PolyMesh,
        b: &PolyMesh,
        nf_frame: &NormFrame,
        local: Option<&LocalPatch>,
    ) -> Self {
        // Merge material palettes from A and B (invariant across vertex perturbations of B)
        let mut merged_mats = a.materials.clone();
        let mut b_mat_remap: Vec<u16> = Vec::new();
        if !b.materials.is_empty() {
            if merged_mats.is_empty() && !a.faces.is_empty() {
                merged_mats.push(crate::mesh::Material::default());
            }
            for bm in &b.materials {
                if let Some(pos) = merged_mats.iter().position(|m| m == bm) {
                    b_mat_remap.push(pos as u16);
                } else {
                    let idx = merged_mats.len() as u16;
                    merged_mats.push(bm.clone());
                    b_mat_remap.push(idx);
                }
            }
        }

        let mut tag_table: Vec<(SmallVec<[Tag; 2]>, u32)> = Vec::with_capacity(16);
        let mut color_srcs: Vec<ColorSrc> = Vec::new();
        let (tris_a, meta_a, n_src_a, frozen) = match local {
            None => {
                let (t, m) = extract_tris(a, nf_frame, None, &[], 0, None, &mut tag_table, &mut color_srcs);
                let n = t.len();
                (t, m, n, Frozen { keys: Vec::new(), edges: Vec::new() })
            }
            Some(lp) => {
                let (mut t, m) = extract_tris_of(a, &lp.patch, nf_frame, &mut tag_table, &mut color_srcs);
                let n = t.len();
                extract_tris_geom_only(a, &lp.classify, nf_frame, &mut t);
                let keys = lp.seam_keys.iter().map(|&(k, _)| k).collect();
                (t, m, n, Frozen { keys, edges: lp.seam_edges.clone() })
            }
        };
        let tag_table_a_len = tag_table.len();
        let color_srcs_a_len = color_srcs.len();
        let bvh_a = match local {
            None => TriBvh::build(&tris_a),
            Some(lp) => TriBvh::build(&tris_a).into_partial(lp.a_bounds),
        };

        Self {
            a,
            nf_frame: *nf_frame,
            tris_a,
            meta_a,
            bvh_a,
            n_src_a,
            frozen,
            localized: local.is_some(),
            arrangement: true,
            tag_table,
            tag_table_a_len,
            color_srcs,
            color_srcs_a_len,
            merged_mats,
            b_mat_remap,
        }
    }

    fn set_output_metadata(&self, m: &mut PolyMesh, b: Option<&PolyMesh>) {
        let (materials, b_surfaces) = match b {
            Some(b) => (&self.merged_mats, b.surfaces.as_slice()),
            None => (&self.a.materials, &[][..]),
        };
        m.materials.clone_from(materials);
        m.smooth_angle_deg = self.a.smooth_angle_deg;
        m.weighted_normals = self.a.weighted_normals;
        m.pivot = self.a.pivot;
        m.render_meta = self.a.render_meta.clone();
        if let Some(b) = b {
            if m.tangent_mode().is_none() {
                if let Some(tm) = b.tangent_mode() {
                    m.set_tangent_mode(Some(tm));
                }
            }
            for anchor in b.decal_anchors() {
                m.add_decal_anchor(anchor.clone());
            }
        }
        m.surfaces.clear();
        m.surfaces.reserve(self.a.surfaces.len() + b_surfaces.len());
        m.surfaces.extend_from_slice(&self.a.surfaces);
        m.surfaces.extend_from_slice(b_surfaces);
    }

    fn run(&mut self, b: &PolyMesh, op: BoolOp, b_tag: Option<&str>, op_id: u32) -> (PolyMesh, usize) {
        let b_surf_offset = self.a.surfaces.len() as u32;
        let b_mat_remap: &[u16] = if b.materials.is_empty() && !self.merged_mats.is_empty() {
            // With no palette of its own, B uses the default slot even if a face has a stale ID.
            &[0]
        } else {
            self.b_mat_remap.as_slice()
        };
        if self.tris_a.is_empty() {
            let m = match op {
                BoolOp::Union => {
                    let mut m = b.clone();
                    for f in &mut m.faces {
                        (f.mat_id, f.surface) = remap_face_refs(f, b_mat_remap, b_surf_offset);
                        f.op_id = op_id;
                        f.uvs.clear();
                        if let Some(tag) = b_tag {
                            f.add_tag(tag);
                        }
                    }
                    self.set_output_metadata(&mut m, Some(b));
                    m
                }
                BoolOp::Difference if self.localized => {
                    // The empty patch will be spliced onto A's untouched faces.
                    let mut m = PolyMesh::new();
                    self.set_output_metadata(&mut m, None);
                    return (m, 0);
                }
                BoolOp::Difference | BoolOp::Intersect => PolyMesh::new(),
            };
            let bad = count_bad_edges(&m, &NO_FROZEN);
            return (m, bad);
        }

        self.color_srcs.truncate(self.color_srcs_a_len);
        self.tag_table.truncate(self.tag_table_a_len);
        let (tris_b, meta_b) = extract_tris(
            b,
            &NormFrame::IDENTITY,
            b_tag,
            b_mat_remap,
            b_surf_offset,
            Some(op_id),
            &mut self.tag_table,
            &mut self.color_srcs,
        );
        if tris_b.is_empty() {
            if self.localized {
                // The patch alone is not a result; let the global boolean decide.
                return (PolyMesh::new(), usize::MAX);
            }
            let m = match op {
                BoolOp::Union | BoolOp::Difference => {
                    let mut out = self.a.clone();
                    if self.nf_frame.active {
                        for v in &mut out.verts {
                            *v = self.nf_frame.to_norm(*v);
                        }
                    }
                    out
                }
                BoolOp::Intersect => PolyMesh::new(),
            };
            let bad = count_bad_edges(&m, &NO_FROZEN);
            return (m, bad);
        }

        let bvh_b = TriBvh::build(&tris_b);
        // Grade A's rebuilt region to the tool: edges near it are split to a few tool extents.
        let split_len = {
            let sz = bvh_b.root_aabb.size();
            let mut e = [sz.x, sz.y, sz.z];
            e.sort_shared_by(f64::total_cmp);
            ARR_GRADE * e[1]
        };
        let fz = &self.frozen;
        let arr = self.arrangement;
        let split_len = if arr { split_len } else { f64::INFINITY };
        let tris_a = &self.tris_a;
        let src_a = &tris_a[..self.n_src_a];
        let meta_a = &self.meta_a;
        let bvh_a = &self.bvh_a;

        // A few large triangles of A crossed by a detailed tool take as long as many small ones.
        let (n_a, n_b) = (src_a.len(), tris_b.len());
        let micros = n_a.max(2 * n_b) + n_b;
        // Both sides in one go, first A's triangles and then B's: they only read each other.
        let parts = crate::threads::map_ranges(n_a + n_b, micros, |range| {
            let of_a = range.start.min(n_a)..range.end.min(n_a);
            let of_b = range.start.max(n_a) - n_a..range.end.max(n_a) - n_a;
            let mut out = Vec::with_capacity(range.len());
            process_csg_tris(
                &src_a[of_a.clone()],
                &meta_a[of_a],
                &tris_b,
                &bvh_b,
                op,
                true,
                split_len,
                fz,
                arr,
                &mut out,
            );
            process_csg_tris(
                &tris_b[of_b.clone()],
                &meta_b[of_b],
                tris_a,
                bvh_a,
                op,
                false,
                f64::INFINITY,
                &NO_FROZEN,
                arr,
                &mut out,
            );
            out
        });

        let (mut m, bad) = assemble_clean_mesh(&parts, &self.tag_table, &self.color_srcs, op_id, &self.frozen);
        self.set_output_metadata(&mut m, Some(b));
        (m, bad)
    }
}

/// Smallest operand A worth localizing: below it the global boolean is already microseconds.
const LOCAL_MIN_A_FACES: usize = 64;
/// Clearance (working-space units, >= 20x the pipeline's largest snap/T-junction tolerance)
/// between operand B and any face the localized boolean leaves untouched.
const LOCAL_WINDOW_PAD: f64 = 2e-3;
/// Distinct windows tested per face before falling back to one window around all of B.
const LOCAL_MAX_WINDOWS: usize = 64;

/// Exact (separating-axis) triangle / axis-aligned box overlap test (Akenine-Moeller), with a
/// tiny relative slack so touching counts as overlapping.
fn tri_overlaps_aabb(t: &[Vec3; 3], bb: &Aabb) -> bool {
    let c = (bb.min + bb.max) * 0.5;
    let h = (bb.max - bb.min) * 0.5;
    let v = [t[0] - c, t[1] - c, t[2] - c];
    let slack = 1e-12 * (h.x + h.y + h.z + 1.0);
    let axis_sep = |ax: Vec3| -> bool {
        let p = [v[0].dot(ax), v[1].dot(ax), v[2].dot(ax)];
        let r = h.x * ax.x.abs() + h.y * ax.y.abs() + h.z * ax.z.abs();
        p[0].min(p[1]).min(p[2]) > r + slack || p[0].max(p[1]).max(p[2]) < -r - slack
    };
    let e = [v[1] - v[0], v[2] - v[1], v[0] - v[2]];
    let units = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)];
    for u in units {
        if axis_sep(u) {
            return false;
        }
    }
    let n = e[0].cross(e[1]);
    if axis_sep(n) {
        return false;
    }
    for ei in e {
        for u in units {
            let ax = u.cross(ei);
            if ax.len_sq() > 1e-300 && axis_sep(ax) {
                return false;
            }
        }
    }
    true
}

/// Output-sensitive split of operand A for a boolean with a comparatively small operand B.
///
/// Only faces of A meeting the bounding box of a connected component of B, padded by
/// [`LOCAL_WINDOW_PAD`], can be cut, so only this *patch* is subdivided, classified
/// and run through the weld / T-junction / sliver / coplanar repair pipeline. Every other face
/// (*keep*) lies outside every window, hence outside B, and is copied verbatim, bit-exact, into
/// the result: for union and difference it is on the result's surface unchanged. The patch's
/// boundary vertices are frozen in the pipeline and spliced back onto the kept faces by exact
/// position; [`LocalPatch::splice`] then proves every seam edge is manifold and consistently
/// oriented, and any doubt falls back to the global boolean. The cost therefore scales with the
/// edited region rather than with the whole part, which is what makes iterated CSG (many
/// sequential or batched cuts into one growing part) fast.
struct LocalPatch {
    /// Faces of A rebuilt by the boolean, in face order.
    patch: Vec<usize>,
    /// Faces of A copied unchanged, in face order.
    keep: Vec<usize>,
    /// Indices into `keep` (`0..keep.len()`) of kept faces that touch at least one seam vertex.
    /// Seam-edge and vertex-link proofs in [`LocalPatch::splice`] only need these plus the rebuilt faces.
    seam_keep_pos: Vec<usize>,
    /// Exact working-space position key of each seam vertex, sorted, with its index in A.
    seam_keys: Vec<([u64; 3], usize)>,
    /// The same for every vertex of the patch (seam included): a rebuilt vertex that did not
    /// move maps back to its original vertex, keeping untouched geometry bit-exact.
    patch_vkeys: Vec<([u64; 3], usize)>,
    /// Seam edges (shared by a patch face and a kept face) as sorted position-key pairs.
    seam_edges: Vec<([u64; 3], [u64; 3])>,
    /// Kept faces a parity ray from a point of B can reach: B's fragments are classified
    /// against the patch plus these, not against all of A.
    classify: Vec<usize>,
    /// Bounds of all of A (the root box of the partial classification BVH).
    a_bounds: Aabb,
}

struct PreparedSplice {
    shell: PolyMesh,
    new_world_verts: Vec<Vec3>,
    patch_faces: Vec<Face>,
}

/// UVs a kept face gives up in the result (its colors stay on it), to restore on undo.
type SavedFaceAttr = (usize, Vec<[f32; 2]>);

struct SavedSplice {
    orig_nv: usize,
    orig_nf: usize,
    /// A's vertices, when the result does not still start with them.
    orig_verts: Option<Vec<Vec3>>,
    kept_len: usize,
    kept_to_orig_v: Option<Vec<usize>>,
    removed_patch: Vec<(usize, Face)>,
    kept_op_ids: Vec<u32>,
    saved_attrs: Vec<SavedFaceAttr>,
    materials: Vec<crate::mesh::Material>,
    surfaces: Vec<crate::analytic::AnalyticSurface>,
    shell_a: PolyMesh,
}

impl SavedSplice {
    fn reconstruct_a(&self, res: &PolyMesh) -> PolyMesh {
        let mut out = self.shell_a.clone();
        out.verts = match self.orig_verts {
            Some(ref verts) => verts.clone(),
            None => res.verts[..self.orig_nv].to_vec(),
        };
        out.materials = self.materials.clone();
        out.surfaces = self.surfaces.clone();
        out.faces = Vec::with_capacity(self.orig_nf);
        let mut patch_it = self.removed_patch.iter().peekable();
        let mut attr_it = self.saved_attrs.iter().peekable();
        let mut ki = 0usize;
        for fi in 0..self.orig_nf {
            if let Some((_, pf)) = patch_it.next_if(|(pfi, _)| *pfi == fi) {
                out.faces.push(pf.clone());
            } else if ki < self.kept_len {
                let mut f = res.faces[ki].clone();
                if let Some(ref inv_v) = self.kept_to_orig_v {
                    for vi in &mut f.verts {
                        *vi = inv_v[*vi];
                    }
                }
                f.op_id = self.kept_op_ids[ki];
                if let Some((_, uvs)) = attr_it.next_if(|(aki, _)| *aki == ki) {
                    f.uvs = uvs.clone();
                }
                out.faces.push(f);
                ki += 1;
            }
        }
        out
    }
}

impl LocalPatch {
    /// `a` in world coordinates (mapped on demand by `nf_frame`), `b` already in working
    /// (normalized) coordinates. `None` when localizing cannot pay off (small A, B touching most
    /// of A) or cannot be done exactly (duplicate seam positions).
    /// `wide` takes every face around a touched face's vertices instead of only those across its
    /// edges, so no seam vertex is a corner of a face that B splits: the retry when cleanup next
    /// to the narrow seam needed to move a frozen vertex.
    fn select(a: &PolyMesh, b: &PolyMesh, nf_frame: &NormFrame, wide: bool) -> Option<Self> {
        let nf = a.faces.len();
        if nf < LOCAL_MIN_A_FACES || b.faces.is_empty() {
            return None;
        }
        let mut windows: Vec<Aabb> = Vec::new();
        for comp in connected_face_groups(b) {
            let mut bb = Aabb::empty();
            for fi in comp {
                for &vi in &b.faces[fi].verts {
                    bb.include(b.verts[vi]);
                }
            }
            if bb.is_valid() {
                windows.push(bb);
            }
        }
        if windows.is_empty() {
            return None;
        }
        if windows.len() > LOCAL_MAX_WINDOWS {
            windows = vec![b.aabb()];
        }

        let nv = a.verts.len();
        let padded: Vec<Aabb> = windows
            .iter()
            .map(|w| Aabb { min: w.min - Vec3::splat(LOCAL_WINDOW_PAD), max: w.max + Vec3::splat(LOCAL_WINDOW_PAD) })
            .collect();
        // Union of all padded windows mapped to `a`'s world space for fast 6-float face rejection.
        let mut all_pad_norm = Aabb::empty();
        for w in &padded {
            all_pad_norm.include(w.min);
            all_pad_norm.include(w.max);
        }
        let ulp_pad = Vec3::splat(1e-11 * nf_frame.scale.max(1.0));
        let all_pad_world = Aabb {
            min: nf_frame.to_world(all_pad_norm.min) - ulp_pad,
            max: nf_frame.to_world(all_pad_norm.max) + ulp_pad,
        };
        let mut min_win_norm = Vec3::splat(f64::INFINITY);
        for w in &windows {
            min_win_norm = min_win_norm.min(w.min);
        }
        let ray_min_world = nf_frame.to_world(min_win_norm);

        // Patch = faces with a triangle that truly meets a padded window (exact separating-axis
        // test: the long slivers of a triangulated plate only count where they pass near B).
        let mut in_patch = vec![false; nf];
        // World-space face boxes, kept for the later per-face filters.
        let mut face_bb_w: Vec<Aabb> = Vec::with_capacity(nf);
        for (fi, f) in a.faces.iter().enumerate() {
            let mut fb_w = Aabb::empty();
            for &vi in &f.verts {
                fb_w.include(*a.verts.get(vi)?);
            }
            face_bb_w.push(fb_w);
            if !fb_w.overlaps(&all_pad_world, 0.0) {
                continue;
            }
            let fb = if nf_frame.active {
                let mut b_n = Aabb::empty();
                for &vi in &f.verts {
                    b_n.include(nf_frame.to_norm(a.verts[vi]));
                }
                b_n
            } else {
                fb_w
            };
            let near: SmallVec<[&Aabb; 4]> =
                padded.iter().filter(|w| w.overlaps(&fb, 0.0)).collect();
            if near.is_empty() {
                continue;
            }
            in_patch[fi] = a.triangulate_face(fi).iter().any(|&[i, j, k]| {
                let t = [
                    nf_frame.to_norm(a.verts[i]),
                    nf_frame.to_norm(a.verts[j]),
                    nf_frame.to_norm(a.verts[k]),
                ];
                near.iter().any(|w| tri_overlaps_aabb(&t, w))
            }) || f.verts.len() < 3;
        }
        // Plus the faces across each edge of a touched face: a touched face is split along whole
        // chords of B's planes, which end on its edges, and the T-junctions they leave there are
        // closed by splitting the face across the edge.
        let mut touched_v = vec![false; nv];
        let mut touched_e: Vec<u64> = Vec::new();
        for f in a.faces.iter().zip(&in_patch).filter(|(_, &p)| p).map(|(f, _)| f) {
            let n = f.verts.len();
            for i in 0..n {
                let (u, v) = (f.verts[i], f.verts[(i + 1) % n]);
                touched_v[u] = true;
                touched_e.push(if u < v { ((u as u64) << 32) | v as u64 } else { ((v as u64) << 32) | u as u64 });
            }
        }
        touched_e.sort_unstable();
        touched_e.dedup();
        // Only a face whose box meets the box of the touched vertices can contain one of them.
        let mut touched_bb = Aabb::empty();
        for (v, &p) in a.verts.iter().enumerate() {
            if touched_v[v] {
                touched_bb.include(p);
            }
        }
        for (fi, f) in a.faces.iter().enumerate() {
            if in_patch[fi] || !face_bb_w[fi].overlaps(&touched_bb, 0.0) {
                continue;
            }
            if wide {
                in_patch[fi] = f.verts.iter().any(|&v| touched_v[v]);
                continue;
            }
            if f.verts.iter().filter(|&&v| touched_v[v]).count() < 2 {
                continue;
            }
            let n = f.verts.len();
            in_patch[fi] = (0..n).any(|i| {
                let (u, v) = (f.verts[i], f.verts[(i + 1) % n]);
                let ek = if u < v { ((u as u64) << 32) | v as u64 } else { ((v as u64) << 32) | u as u64 };
                touched_e.binary_search(&ek).is_ok()
            });
        }
        let n_patch = in_patch.iter().filter(|&&p| p).count();
        if n_patch * 2 > nf {
            return None;
        }
        let mut used_patch = vec![false; nv];
        let mut used_keep = vec![false; nv];
        let (mut patch, mut keep) = (Vec::with_capacity(n_patch), Vec::with_capacity(nf - n_patch));
        for (fi, f) in a.faces.iter().enumerate() {
            let used = if in_patch[fi] {
                patch.push(fi);
                &mut used_patch
            } else {
                keep.push(fi);
                &mut used_keep
            };
            for &vi in &f.verts {
                used[vi] = true;
            }
        }
        let mut seam_keys: Vec<([u64; 3], usize)> = (0..nv)
            .filter(|&v| used_patch[v] && used_keep[v])
            .map(|v| (Frozen::key(nf_frame.to_norm(a.verts[v])), v))
            .collect();
        seam_keys.sort_unstable();
        let mut patch_vkeys: Vec<([u64; 3], usize)> = (0..nv)
            .filter(|&v| used_patch[v])
            .map(|v| (Frozen::key(nf_frame.to_norm(a.verts[v])), v))
            .collect();
        patch_vkeys.sort_unstable();
        // Exact splicing needs every patch position to name exactly one vertex of A, and no kept
        // vertex to sit on a seam position.
        if patch_vkeys.windows(2).any(|w| w[0].0 == w[1].0) {
            return None;
        }
        let mut seam_bb_w = Aabb::empty();
        for &(_, sv) in &seam_keys {
            seam_bb_w.include(a.verts[sv]);
        }
        if !seam_keys.is_empty() {
            for (v, &p) in a.verts.iter().enumerate() {
                if used_keep[v]
                    && !used_patch[v]
                    && p.x >= seam_bb_w.min.x
                    && p.x <= seam_bb_w.max.x
                    && p.y >= seam_bb_w.min.y
                    && p.y <= seam_bb_w.max.y
                    && p.z >= seam_bb_w.min.z
                    && p.z <= seam_bb_w.max.z
                    && seam_keys
                        .binary_search_by(|e| e.0.cmp(&Frozen::key(nf_frame.to_norm(p))))
                        .is_ok()
                {
                    return None;
                }
            }
        }
        // Seam edges: used by both a kept and a patch face. Only kept faces touching a seam vertex
        // (`seam_keep_pos`) can contribute a seam edge or share a vertex link with the rebuilt patch.
        let is_seam_v = |v: usize| used_patch[v] && used_keep[v];
        let mut seam_keep_pos: Vec<usize> = Vec::new();
        let mut seam_keep_faces: Vec<usize> = Vec::new();
        for (ki, &fi) in keep.iter().enumerate() {
            if face_bb_w[fi].overlaps(&seam_bb_w, 0.0)
                && a.faces[fi].verts.iter().any(|&v| is_seam_v(v))
            {
                seam_keep_pos.push(ki);
                seam_keep_faces.push(fi);
            }
        }
        let edge_list = |faces: &[usize]| -> Vec<u64> {
            let mut out = Vec::new();
            for &fi in faces {
                let fv = &a.faces[fi].verts;
                let n = fv.len();
                for i in 0..n {
                    let (u, v) = (fv[i], fv[(i + 1) % n]);
                    if u != v && is_seam_v(u) && is_seam_v(v) {
                        out.push(if u < v { ((u as u64) << 32) | v as u64 } else { ((v as u64) << 32) | u as u64 });
                    }
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        };
        let keep_e = edge_list(&seam_keep_faces);
        let mut seam_edges: Vec<([u64; 3], [u64; 3])> = edge_list(&patch)
            .into_iter()
            .filter(|e| keep_e.binary_search(e).is_ok())
            .map(|e| {
                let ku = Frozen::key(nf_frame.to_norm(a.verts[(e >> 32) as usize]));
                let kv = Frozen::key(nf_frame.to_norm(a.verts[(e & 0xFFFF_FFFF) as usize]));
                if ku <= kv {
                    (ku, kv)
                } else {
                    (kv, ku)
                }
            })
            .collect();
        seam_edges.sort_unstable();

        // Parity rays leave every queried point (inside a window) along `INSIDE_RAYS`, whose
        // components are all positive: a kept face can only be hit if its padded box meets the
        // box a window sweeps along a ray direction for t >= 0 (one slab interval per axis).
        // The pad dwarfs the BVH's own conservative ray prefilter, so this drops only faces the
        // full BVH would also reject.
        let mut all_windows = Aabb::empty();
        for w in &windows {
            all_windows.include(w.min);
            all_windows.include(w.max);
        }
        let reach = |fb: &Aabb| -> bool {
            let pad = 1e-3 + 1e-4 * fb.size().len();
            let hit = |w: &Aabb| {
                INSIDE_RAYS.iter().any(|&(_, inv)| {
                    let mut t0 = 0.0_f64;
                    let mut t1 = f64::INFINITY;
                    for (fmin, fmax, wmin, wmax, i) in [
                        (fb.min.x, fb.max.x, w.min.x, w.max.x, inv.x),
                        (fb.min.y, fb.max.y, w.min.y, w.max.y, inv.y),
                        (fb.min.z, fb.max.z, w.min.z, w.max.z, inv.z),
                    ] {
                        t0 = t0.max((fmin - pad - wmax) * i);
                        t1 = t1.min((fmax + pad - wmin) * i);
                    }
                    t0 <= t1
                })
            };
            // The box around all windows is a superset of each: it rejects most faces in one test.
            hit(&all_windows) && (windows.len() == 1 || windows.iter().any(hit))
        };
        let mut a_bounds_w = Aabb::empty();
        for &p in &a.verts {
            a_bounds_w.include(p);
        }
        let a_bounds = if a_bounds_w.is_valid() {
            Aabb {
                min: nf_frame.to_norm(a_bounds_w.min),
                max: nf_frame.to_norm(a_bounds_w.max),
            }
        } else {
            Aabb::empty()
        };
        let world_ray_slack = 2e-3 * nf_frame.scale + 1e-3 * a_bounds_w.size().len();
        let classify: Vec<usize> = keep
            .iter()
            .copied()
            .filter(|&fi| {
                let fb_w = face_bb_w[fi];
                if fb_w.max.x + world_ray_slack < ray_min_world.x
                    || fb_w.max.y + world_ray_slack < ray_min_world.y
                    || fb_w.max.z + world_ray_slack < ray_min_world.z
                {
                    return false;
                }
                let fb = if nf_frame.active {
                    Aabb {
                        min: nf_frame.to_norm(fb_w.min),
                        max: nf_frame.to_norm(fb_w.max),
                    }
                } else {
                    fb_w
                };
                reach(&fb)
            })
            .collect();
        Some(Self {
            patch,
            keep,
            seam_keep_pos,
            seam_keys,
            patch_vkeys,
            seam_edges,
            classify,
            a_bounds,
        })
    }

    /// Validate and prepare splicing the rebuilt patch `m` (working coordinates, `to_world` maps
    /// back) onto the kept faces of world-space operand `a`, without cloning or mutating `a`.
    /// Returns `None` unless every seam vertex survives, every seam edge ends up shared by exactly
    /// two oppositely oriented faces, and every vertex the patch touches has a single closed fan.
    fn prepare_splice(&self, a: &PolyMesh, m: PolyMesh, to_world: impl Fn(Vec3) -> Vec3) -> Option<PreparedSplice> {
        let mut shell = m;
        let patch_verts = std::mem::take(&mut shell.verts);
        let mut patch_faces = std::mem::take(&mut shell.faces);
        let orig_nv = a.verts.len();
        let mut new_world_verts: Vec<Vec3> = Vec::new();
        let mut seam_hit = vec![false; self.seam_keys.len()];
        let mut remap: Vec<usize> = Vec::with_capacity(patch_verts.len());
        for &p in &patch_verts {
            let key = Frozen::key(p);
            if let Ok(i) = self.seam_keys.binary_search_by(|e| e.0.cmp(&key)) {
                seam_hit[i] = true;
            }
            match self.patch_vkeys.binary_search_by(|e| e.0.cmp(&key)) {
                Ok(i) => remap.push(self.patch_vkeys[i].1),
                Err(_) => {
                    remap.push(orig_nv + new_world_verts.len());
                    new_world_verts.push(to_world(p));
                }
            }
        }
        // A seam vertex the patch lost (merged or collapsed away) would leave a T-junction.
        if seam_hit.contains(&false) {
            return None;
        }
        for f in &mut patch_faces {
            for vi in &mut f.verts {
                *vi = remap[*vi];
            }
        }

        let total_nv = orig_nv + new_world_verts.len();
        // Seam proof: every edge between two seam vertices (A index space) must be used exactly
        // twice, in opposite directions, across kept (`seam_keep_pos`) and rebuilt faces together.
        let mut is_seam = vec![false; total_nv];
        for &(_, v) in &self.seam_keys {
            is_seam[v] = true;
        }
        let mut half: Vec<u64> = Vec::with_capacity(self.seam_edges.len() * 2 + 16);
        let relevant_faces = self
            .seam_keep_pos
            .iter()
            .map(|&ki| &a.faces[self.keep[ki]])
            .chain(patch_faces.iter());
        for f in relevant_faces {
            let n = f.verts.len();
            for i in 0..n {
                let (u, v) = (f.verts[i], f.verts[(i + 1) % n]);
                if u != v && is_seam[u] && is_seam[v] {
                    half.push(if u < v {
                        ((u as u64) << 33) | ((v as u64) << 1)
                    } else {
                        ((v as u64) << 33) | ((u as u64) << 1) | 1
                    });
                }
            }
        }
        half.sort_unstable();
        let mut i = 0;
        while i < half.len() {
            let mut j = i + 1;
            while j < half.len() && half[j] >> 1 == half[i] >> 1 {
                j += 1;
            }
            if j - i != 2 || half[i] ^ half[i + 1] != 1 {
                return None;
            }
            i = j;
        }
        // Vertex links: every vertex the rebuilt faces use must have one closed fan around it.
        // Only kept faces in `seam_keep_pos` and the rebuilt faces can touch a vertex in `in_patch_v`.
        let mut in_patch_v = vec![false; total_nv];
        for f in &patch_faces {
            for &vi in &f.verts {
                in_patch_v[vi] = true;
            }
        }
        let n_rel = self.seam_keep_pos.len() + patch_faces.len();
        let rel_iter = self
            .seam_keep_pos
            .iter()
            .map(|&ki| &a.faces[self.keep[ki]])
            .chain(patch_faces.iter());
        if pinched_vertex_count_faces(rel_iter, n_rel, Some(&in_patch_v)) > 0 {
            return None;
        }
        Some(PreparedSplice {
            shell,
            new_world_verts,
            patch_faces,
        })
    }

    fn finish_splice_borrowed(&self, a: &PolyMesh, prep: PreparedSplice, op_id: u32) -> PolyMesh {
        let mut out = prep.shell;
        out.verts.reserve_exact(a.verts.len() + prep.new_world_verts.len());
        out.verts.extend_from_slice(&a.verts);
        out.verts.extend(prep.new_world_verts);
        out.faces.reserve_exact(self.keep.len() + prep.patch_faces.len());
        for &fi in &self.keep {
            let mut f = a.faces[fi].clone();
            // Same attributes a global boolean gives every surviving face of A: its colors, and no UVs.
            f.op_id = op_id;
            f.uvs.clear();
            out.faces.push(f);
        }
        out.faces.extend(prep.patch_faces);
        out.compact_unused_verts();
        out
    }

    /// Consume `a` in place after [`Self::prepare_splice`] succeeded, moving all kept [`Face`]s
    /// directly without cloning tags/vertices while returning a lightweight [`SavedSplice`] undo
    /// token for rare post-boolean fallbacks.
    fn finish_splice_owned(
        &self,
        a: &mut PolyMesh,
        prep: PreparedSplice,
        op_id: u32,
    ) -> (PolyMesh, Vec<u128>, SavedSplice) {
        let old_sigs: Vec<u128> = self.patch.iter().map(|&fi| face_geom_signature(a, fi)).collect();
        let orig_nv = a.verts.len();
        let orig_nf = a.faces.len();
        let mut out = prep.shell;
        let mut verts = std::mem::take(&mut a.verts);
        verts.extend(prep.new_world_verts);
        out.verts = verts;

        let kept_len = self.keep.len();
        let mut kept_op_ids = Vec::with_capacity(kept_len);
        let mut removed_patch = Vec::with_capacity(self.patch.len());
        let mut saved_attrs: Vec<SavedFaceAttr> = Vec::new();
        let mut a_faces = std::mem::take(&mut a.faces);
        let orig_len = a_faces.len();
        let mut ki = 0usize;
        for fi in 0..orig_len {
            if ki < kept_len && self.keep[ki] == fi {
                if ki != fi {
                    a_faces.swap(ki, fi);
                }
                let f = &mut a_faces[ki];
                kept_op_ids.push(f.op_id);
                if !f.uvs.is_empty() {
                    saved_attrs.push((ki, std::mem::take(&mut f.uvs)));
                }
                f.op_id = op_id;
                ki += 1;
            } else {
                let f = std::mem::replace(&mut a_faces[fi], Face::new(SmallVec::new(), 0, 0));
                removed_patch.push((fi, f));
            }
        }
        debug_assert_eq!(ki, kept_len);
        a_faces.truncate(kept_len);
        a_faces.extend(prep.patch_faces);
        out.faces = a_faces;

        // Record inverse compaction map for `0..orig_nv` only if `compact_unused_verts` will drop
        // any vertex; otherwise A's vertices are still the first `orig_nv` of the result.
        let pre_nv = out.verts.len();
        let mut used = vec![false; pre_nv];
        let mut used_count = 0usize;
        for f in &out.faces {
            for &vi in &f.verts {
                if !used[vi] {
                    used[vi] = true;
                    used_count += 1;
                }
            }
        }
        let mut orig_verts = None;
        let kept_to_orig_v = if used_count < pre_nv {
            orig_verts = Some(out.verts[..orig_nv].to_vec());
            let mut inv_v = Vec::with_capacity(orig_nv.min(used_count));
            for (old_vi, &u) in used[..orig_nv].iter().enumerate() {
                if u {
                    inv_v.push(old_vi);
                }
            }
            out.compact_unused_verts();
            Some(inv_v)
        } else {
            None
        };

        let materials = std::mem::take(&mut a.materials);
        let surfaces = std::mem::take(&mut a.surfaces);
        let shell_a = std::mem::take(a);
        let saved = SavedSplice {
            orig_nv,
            orig_nf,
            orig_verts,
            kept_len,
            kept_to_orig_v,
            removed_patch,
            kept_op_ids,
            saved_attrs,
            materials,
            surfaces,
            shell_a,
        };
        (out, old_sigs, saved)
    }
}

/// Vertices (restricted to `only` when given) whose incident corner wedges do not chain into
/// exactly one closed fan: pinched / bow-tie vertices that the edge-based manifold counts miss.
/// Expects a closed mesh around the vertices checked.
fn pinched_vertex_count(mesh: &PolyMesh, only: Option<&[bool]>) -> usize {
    pinched_vertex_count_faces(mesh.faces.iter(), mesh.faces.len(), only)
}

fn pinched_vertex_count_faces<'a>(
    faces: impl Iterator<Item = &'a Face>,
    face_hint: usize,
    only: Option<&[bool]>,
) -> usize {
    let mut wedges: Vec<(usize, usize, usize)> = Vec::with_capacity(face_hint * 3);
    for f in faces {
        let n = f.verts.len();
        for i in 0..n {
            let v = f.verts[i];
            if only.is_none_or(|o| o.get(v).copied().unwrap_or(false)) {
                wedges.push((v, f.verts[(i + n - 1) % n], f.verts[(i + 1) % n]));
            }
        }
    }
    sort_by_vertex(&mut wedges, |&(v, _, _)| v);
    let mut pinched = 0;
    let mut i = 0;
    while i < wedges.len() {
        let mut j = i + 1;
        while j < wedges.len() && wedges[j].0 == wedges[i].0 {
            j += 1;
        }
        let fan = &wedges[i..j];
        // Walk wedge -> the wedge whose `prev` is this one's `next`; one cycle must cover all.
        let single_cycle = !fan.windows(2).any(|w| w[0].1 == w[1].1) && {
            let mut cur = fan[0].2;
            let mut steps = 1;
            while cur != fan[0].1 && steps <= fan.len() {
                match fan.binary_search_by(|w| w.1.cmp(&cur)) {
                    Ok(k) => cur = fan[k].2,
                    Err(_) => break,
                }
                steps += 1;
            }
            cur == fan[0].1 && steps == fan.len()
        };
        if !single_cycle {
            pinched += 1;
        }
        i = j;
    }
    pinched
}

/// [`extract_tris`] for a subset of A's faces (no extra tag, no material remap), mapping A's
/// vertices into working space via `nf_frame`.
fn extract_tris_of(
    mesh: &PolyMesh,
    faces: &[usize],
    nf_frame: &NormFrame,
    tag_table: &mut Vec<(SmallVec<[Tag; 2]>, u32)>,
    color_srcs: &mut Vec<ColorSrc>,
) -> (Vec<Tri>, Vec<TriMeta>) {
    let cap = faces.len() * 2;
    let mut out = Vec::with_capacity(cap);
    let mut meta = Vec::with_capacity(cap);
    for &fi in faces {
        let f = &mesh.faces[fi];
        let tid = intern_tags(&f.tags, None, f.op_id, tag_table);
        let tid = ColorSrc::intern(mesh, fi, nf_frame, tid, color_srcs);
        let tm = TriMeta {
            tag_idx: tid,
            mat_id: f.mat_id,
            surface: f.surface,
            lineage: f.lineage,
        };
        for [a, b, c] in mesh.triangulate_face(fi) {
            if let Some(tri) = Tri::from_verts(
                nf_frame.to_norm(mesh.verts[a]),
                nf_frame.to_norm(mesh.verts[b]),
                nf_frame.to_norm(mesh.verts[c]),
            ) {
                out.push(tri);
                meta.push(tm);
            }
        }
    }
    (out, meta)
}

/// Extract only hot [`Tri`] geometry (skipping tag interning and [`TriMeta`]) for classification-only faces.
fn extract_tris_geom_only(
    mesh: &PolyMesh,
    faces: &[usize],
    nf_frame: &NormFrame,
    out: &mut Vec<Tri>,
) {
    out.reserve(faces.len() * 2);
    for &fi in faces {
        for [a, b, c] in mesh.triangulate_face(fi) {
            if let Some(tri) = Tri::from_verts(
                nf_frame.to_norm(mesh.verts[a]),
                nf_frame.to_norm(mesh.verts[b]),
                nf_frame.to_norm(mesh.verts[c]),
            ) {
                out.push(tri);
            }
        }
    }
}

/// Make edges where solids touch conform (#190): split a triangle edge whose half-edges do not
/// balance (as many in each direction) at every vertex of another unbalanced edge that lies on it
/// to round-off precision. `eliminate_t_junctions` works with a seam tolerance and so refuses to
/// split an edge whose sub-edges are already used twice; where two shells touch along a line those
/// sub-edges are used three or four times, and the edge stays unsplit. Here only vertices exactly on
/// the edge (`1e-9` of the edge length, far below any weld tolerance) are used, so no geometry
/// moves and no near-miss vertex is pulled in.
fn conform_touching_edges(mesh: &mut PolyMesh, fz: &Frozen) {
    let frozen = fz.mask(&mesh.verts);
    for _ in 0..4 {
        let mut keys: Vec<(u64, i32)> = Vec::with_capacity(mesh.faces.len() * 3);
        for f in &mesh.faces {
            let n = f.verts.len();
            for k in 0..n {
                let (u, v) = (f.verts[k], f.verts[(k + 1) % n]);
                if u == v {
                    continue;
                }
                let (lo, hi, s) = if u < v { (u, v, 1) } else { (v, u, -1) };
                keys.push((((lo as u64) << 32) | hi as u64, s));
            }
        }
        keys.sort_unstable();
        let mut unbalanced: Vec<u64> = Vec::new();
        let mut i = 0;
        while i < keys.len() {
            let mut j = i;
            let mut sum = 0;
            while j < keys.len() && keys[j].0 == keys[i].0 {
                sum += keys[j].1;
                j += 1;
            }
            if sum != 0 && !fz.seam_edge(&frozen, &mesh.verts, keys[i].0) {
                unbalanced.push(keys[i].0);
            }
            i = j;
        }
        if unbalanced.is_empty() || unbalanced.len() > 4096 {
            return;
        }
        let mut cand: Vec<usize> = unbalanced
            .iter()
            .flat_map(|&e| [(e >> 32) as usize, (e & 0xFFFF_FFFF) as usize])
            .collect();
        cand.sort_unstable();
        cand.dedup();
        let mut did_split = false;
        let n_faces = mesh.faces.len();
        for fi in 0..n_faces {
            if mesh.faces[fi].verts.len() != 3 {
                continue;
            }
            let tri = [mesh.faces[fi].verts[0], mesh.faces[fi].verts[1], mesh.faces[fi].verts[2]];
            for ei in 0..3 {
                let (a_id, b_id, c_id) = (tri[ei], tri[(ei + 1) % 3], tri[(ei + 2) % 3]);
                let key = ((a_id.min(b_id) as u64) << 32) | a_id.max(b_id) as u64;
                if unbalanced.binary_search(&key).is_err() {
                    continue;
                }
                let (a, b) = (mesh.verts[a_id], mesh.verts[b_id]);
                let ab = b - a;
                let len_sq = ab.len_sq();
                if len_sq <= 0.0 {
                    continue;
                }
                let tol_sq = 1e-18 * len_sq;
                let mut hits: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                for &w in &cand {
                    if w == a_id || w == b_id || w == c_id {
                        continue;
                    }
                    let q = mesh.verts[w];
                    let t = (q - a).dot(ab) / len_sq;
                    if t <= 1e-9 || t >= 1.0 - 1e-9 {
                        continue;
                    }
                    if (q - (a + ab * t)).len_sq() <= tol_sq {
                        hits.push((t, w));
                    }
                }
                if hits.is_empty() {
                    continue;
                }
                hits.sort_shared_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
                // Coincident hits (unwelded duplicates) would emit a zero-area triangle.
                hits.dedup_by(|x, y| mesh.verts[x.1] == mesh.verts[y.1]);
                let f = mesh.faces[fi].clone();
                let mut prev = a_id;
                for &(_, w) in &hits {
                    let mut nf = f.clone();
                    nf.verts = SmallVec::from_slice(&[prev, w, c_id]);
                    mesh.faces.push(nf);
                    prev = w;
                }
                mesh.faces[fi].verts = SmallVec::from_slice(&[prev, b_id, c_id]);
                did_split = true;
                break;
            }
        }
        if !did_split {
            return;
        }
    }
}

/// Separate solids that touch only along an edge or at a vertex (#190).
///
/// Welding makes two shells that touch along an edge share it: the edge then has four half-edges
/// (non-manifold), and two shells that touch at a corner share a vertex whose faces form two
/// separate fans (a non-manifold vertex). Both are exact results of the boolean, not defects, and
/// repairing them by snapping or perturbing the operands moves vertices and changes the volume.
///
/// Instead, the faces around an edge with `k` forward and `k` backward half-edges are ordered by
/// angle and paired with a neighbour, which alternates in direction, so every pair bounds one
/// wedge of solid (or, if that leaves the edge shared, one wedge of empty space). Every vertex
/// whose edges are all paired then gets one copy per fan of faces connected through those pairs.
/// Geometry is never moved. Vertices next to an edge that cannot be paired are left alone for the
/// later repairs. Returns true when anything was split.
fn split_touching_solids(mesh: &mut PolyMesh) -> bool {
    const NONE: u32 = u32::MAX;
    let nv = mesh.verts.len();
    // Half-edge `h` is corner `k` of face `f` going `f[k] -> f[k + 1]`; `base[f] + k` indexes it.
    let mut base: Vec<u32> = Vec::with_capacity(mesh.faces.len() + 1);
    let mut total = 0u32;
    for f in &mesh.faces {
        base.push(total);
        total += f.verts.len() as u32;
    }
    base.push(total);
    let nh = total as usize;
    if nh == 0 {
        return false;
    }
    let mut he_face: Vec<u32> = Vec::with_capacity(nh);
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(nh);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        for k in 0..n {
            let (u, v) = (f.verts[k], f.verts[(k + 1) % n]);
            he_face.push(fi as u32);
            if u == v || u >= nv || v >= nv {
                continue;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            keys.push((((lo as u64) << 32) | hi as u64, base[fi] + k as u32));
        }
    }
    sort_by_vertex(&mut keys, |&(edge, _)| (edge >> 32) as usize);
    let he_verts = |h: u32| -> (usize, usize) {
        let fi = he_face[h as usize] as usize;
        let f = &mesh.faces[fi].verts;
        let k = (h - base[fi]) as usize;
        (f[k], f[(k + 1) % f.len()])
    };
    let next_he = |h: u32| -> u32 {
        let fi = he_face[h as usize] as usize;
        let n = base[fi + 1] - base[fi];
        base[fi] + (h - base[fi] + 1) % n
    };

    let mut mate: Vec<u32> = vec![NONE; nh];
    // Non-manifold edges: half-edges sorted by angle around the edge, starting with one that has
    // solid on its positive-angle side, so pairs (0,1),(2,3).. bound solid and (1,2)..(m-1,0) gaps.
    let mut nm_fans: Vec<SmallVec<[u32; 8]>> = Vec::new();
    let mut normals: Vec<Option<Vec3>> = vec![None; mesh.faces.len()];
    let mut i = 0;
    while i < keys.len() {
        let mut j = i + 1;
        while j < keys.len() && keys[j].0 == keys[i].0 {
            j += 1;
        }
        let group = &keys[i..j];
        i = j;
        let lo = (group[0].0 >> 32) as usize;
        let fwd = group.iter().filter(|&&(_, h)| he_verts(h).0 == lo).count();
        if group.len() == 2 && fwd == 1 {
            mate[group[0].1 as usize] = group[1].1;
            mate[group[1].1 as usize] = group[0].1;
            continue;
        }
        if group.len() < 4 || 2 * fwd != group.len() {
            continue;
        }
        let hi = (group[0].0 & 0xFFFF_FFFF) as usize;
        let d = (mesh.verts[hi] - mesh.verts[lo]).normalized();
        if d.len_sq() < 0.5 {
            continue;
        }
        // (angle around the edge, solid on the positive-angle side, half-edge)
        let mut fan: SmallVec<[(f64, bool, u32); 8]> = SmallVec::new();
        let mut r = Vec3::ZERO;
        for &(_, h) in group {
            let fi = he_face[h as usize] as usize;
            let n = *normals[fi].get_or_insert_with(|| mesh.face_normal(fi));
            let e = if he_verts(h).0 == lo { d } else { -d };
            // Direction from the edge into the face (left of the half-edge seen from outside).
            let into = n.cross(e);
            if n.len_sq() < 0.5 || into.len_sq() < 0.5 {
                break;
            }
            if r == Vec3::ZERO {
                r = into;
            }
            let ang = into.dot(d.cross(r)).atan2(into.dot(r));
            fan.push((ang, d.cross(into).dot(n) < 0.0, h));
        }
        if fan.len() != group.len() {
            continue;
        }
        fan.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
        let m = fan.len();
        let start = if fan[0].1 { 0 } else { 1 };
        // Faces must alternate solid-after / solid-before and direction, at distinct angles.
        let valid = (0..m).all(|t| {
            let a = fan[(start + t) % m];
            let b = fan[(start + t + 1) % m];
            let gap = (b.0 - a.0).rem_euclid(2.0 * PI);
            a.1 == (t % 2 == 0) && b.1 != a.1 && he_verts(a.2).0 != he_verts(b.2).0 && gap > 1e-9
        });
        if valid {
            nm_fans.push((0..m).map(|t| fan[(start + t) % m].2).collect());
        }
    }

    // Corner `c` (same index as its outgoing half-edge) sits at vertex `f[k]`. Corners sharing a
    // paired edge at that vertex form one fan; a vertex touching an unpaired edge is not split.
    let mut blocked = vec![false; nv];
    let mut solid_pairs = vec![true; nm_fans.len()];
    let mut parent: Vec<u32> = Vec::new();
    for attempt in 0..2 {
        for (fan, &solid) in nm_fans.iter().zip(&solid_pairs) {
            let m = fan.len();
            let off = if solid { 0 } else { 1 };
            for t in (0..m).step_by(2) {
                let (a, b) = (fan[(t + off) % m], fan[(t + off + 1) % m]);
                mate[a as usize] = b;
                mate[b as usize] = a;
            }
        }
        parent.clear();
        parent.extend(0..nh as u32);
        blocked.fill(false);
        for h in 0..nh as u32 {
            let (u, v) = he_verts(h);
            if u >= nv || v >= nv {
                continue;
            }
            let m = mate[h as usize];
            if u == v || m == NONE {
                blocked[u] = true;
                blocked[v] = true;
                continue;
            }
            // `h` leaves corner `h` at `u`; its mate (v -> u) enters `u` at corner `next_he(m)`.
            crate::invariants::dsu_union(&mut parent, h, next_he(m));
        }
        if attempt == 1 {
            break;
        }
        // Where the solid wedges stay joined around both ends (their fans close through other
        // faces), the copies of the edge would share both endpoints: pair the empty wedges instead.
        let mut changed = false;
        for (fi, fan) in nm_fans.iter().enumerate() {
            let mut ends: SmallVec<[(u32, u32); 4]> = SmallVec::new();
            for t in (0..fan.len()).step_by(2) {
                let h = fan[t];
                let (ra, rb) = (
                    crate::invariants::dsu_find(&mut parent, h),
                    crate::invariants::dsu_find(&mut parent, next_he(h)),
                );
                let (u, v) = he_verts(h);
                ends.push(if u < v { (ra, rb) } else { (rb, ra) });
            }
            ends.sort_unstable();
            if ends.windows(2).any(|w| w[0] == w[1]) {
                solid_pairs[fi] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut first_root: Vec<u32> = vec![NONE; nv];
    // New vertex per extra fan, keyed by the fan's DSU root (lookup only, so order-independent).
    let mut extra: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut split = false;
    for fi in 0..mesh.faces.len() {
        for k in 0..mesh.faces[fi].verts.len() {
            let v = mesh.faces[fi].verts[k];
            if v >= nv || blocked[v] {
                continue;
            }
            let r = crate::invariants::dsu_find(&mut parent, base[fi] + k as u32);
            if first_root[v] == NONE {
                first_root[v] = r;
            } else if first_root[v] != r {
                let nvi = *extra.entry(r).or_insert_with(|| {
                    mesh.verts.push(mesh.verts[v]);
                    mesh.verts.len() - 1
                });
                mesh.faces[fi].verts[k] = nvi;
                split = true;
            }
        }
    }
    split
}

/// Mark every referenced vertex whose position coincides with another distinct referenced vertex
/// (e.g. vertices duplicated by `split_touching_solids`). Collapsing or flipping across such a
/// vertex or edge destroys the conforming split and lets the twin shell touch the interior of the
/// merged triangle (#802).
fn coincident_vertex_mask(mesh: &PolyMesh) -> Vec<bool> {
    let nv = mesh.verts.len();
    let mut used = vec![false; nv];
    for f in &mesh.faces {
        for &vi in &f.verts {
            if vi < nv {
                used[vi] = true;
            }
        }
    }
    let canon = |x: f64| if x == 0.0 { 0.0_f64.to_bits() } else { x.to_bits() };
    let mut keyed: Vec<([u64; 3], usize)> = Vec::with_capacity(nv);
    for (vi, &p) in mesh.verts.iter().enumerate() {
        if used[vi] {
            keyed.push(([canon(p.x), canon(p.y), canon(p.z)], vi));
        }
    }
    keyed.sort_unstable_by_key(|&(k, _)| k);
    let mut mask = vec![false; nv];
    let mut any = false;
    let mut i = 0;
    while i < keyed.len() {
        let mut j = i + 1;
        while j < keyed.len() && keyed[j].0 == keyed[i].0 {
            j += 1;
        }
        if j - i >= 2 {
            any = true;
            for &(_, vi) in &keyed[i..j] {
                mask[vi] = true;
            }
        }
        i = j;
    }
    if any { mask } else { Vec::new() }
}

fn assemble_clean_mesh(
    parts: &[Vec<OutTri>],
    tag_table: &[(SmallVec<[Tag; 2]>, u32)],
    color_srcs: &[ColorSrc],
    fallback_op_id: u32,
    fz: &Frozen,
) -> (PolyMesh, usize) {
    let mut m = PolyMesh::new();
    let n_tris: usize = parts.iter().map(Vec::len).sum();
    m.verts.reserve(n_tris + 4);
    m.faces.reserve(n_tris);
    // Pre-collapse bit-identical `[u64; 3]` vertex positions as triangles are unpacked (canonical
    // `plane_meet_point` and `long_edge_points` emit exact shared endpoints across edges, shrinking
    // `weld_and_clean`'s input vertex count ~5-6x while preserving first-seen vertex ordering).
    let cap = (n_tris * 2).next_power_of_two().max(64);
    let mask = cap - 1;
    let mut exact_slots: Vec<u32> = vec![u32::MAX; cap];
    let hash_bits = |k: [u64; 3]| -> usize {
        let mut h = k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ k[1].rotate_left(21).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ k[2].rotate_left(42).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 32;
        (h as usize) & mask
    };
    let mut intern_vert = |p: Vec3, verts: &mut Vec<Vec3>| -> usize {
        let key = Frozen::key(p);
        let mut slot = hash_bits(key);
        loop {
            let entry = exact_slots[slot];
            if entry == u32::MAX {
                let id = verts.len();
                verts.push(p);
                exact_slots[slot] = id as u32;
                return id;
            }
            let idx = entry as usize;
            if Frozen::key(verts[idx]) == key {
                return idx;
            }
            slot = (slot + 1) & mask;
        }
    };
    // Stash `ot.tag_idx` in `f.op_id` while running weld/cancel/T-junction/simplify so zero heap
    // `String` tag clones occur for intermediate or collapsed faces; materialize tags once at end.
    for ot in parts.iter().flatten() {
        let i0 = intern_vert(ot.v[0], &mut m.verts);
        let i1 = intern_vert(ot.v[1], &mut m.verts);
        let i2 = intern_vert(ot.v[2], &mut m.verts);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let mut f = Face::new(SmallVec::from_slice(&[i0, i1, i2]), ot.lineage, ot.tag_idx);
        f.mat_id = ot.mat_id;
        f.surface = ot.surface;
        m.faces.push(f);
    }

    m.weld_and_clean(1e-6);
    cancel_opposing_and_dup_tris(&mut m);
    let mut did_split = split_touching_solids(&mut m);
    let mut bad = count_bad_or_unoriented_edges(&m, fz);
    if bad > 0 {
        eliminate_t_junctions(&mut m, 1e-5, fz);
        cancel_opposing_and_dup_tris(&mut m);
        conform_touching_edges(&mut m, fz);
        cancel_opposing_and_dup_tris(&mut m);
        did_split |= split_touching_solids(&mut m);
        bad = count_bad_or_unoriented_edges(&m, fz);
        if bad > 0 {
            repair_seam_micro_edges(&mut m, fz);
            prune_folded_flaps(&mut m, fz);
            m.compact_unused_verts();
            bad = count_bad_or_unoriented_edges(&m, fz);
            if bad > 0 && bad <= 24 && seal_micro_tri_holes(&mut m, fz) {
                bad = count_bad_or_unoriented_edges(&m, fz);
            }
            if bad > 0 && count_bad_edges(&m, fz) == 0 {
                fix_isolated_flipped_faces(&mut m);
                bad = count_bad_or_unoriented_edges(&m, fz);
            }
        }
    }
    let pinned = if bad == 0 && did_split {
        coincident_vertex_mask(&m)
    } else {
        Vec::new()
    };
    if bad == 0 && m.faces.len() > 12 {
        let mut undo: Vec<(usize, SmallVec<[usize; 4]>)> = Vec::new();
        if unfold_coplanar_slivers(&mut m, Some(&mut undo), &pinned)
            && count_bad_or_unoriented_edges(&m, fz) > 0
        {
            for (fi, verts) in undo {
                m.faces[fi].verts = verts;
            }
        }
    }
    if bad == 0 && m.faces.len() > 24 {
        let saved = m.clone();
        let mut changed = simplify_coplanar_mesh(&mut m, fz, &pinned);
        changed |= unfold_coplanar_slivers(&mut m, None, &pinned);
        if !fz.keys.is_empty() {
            // Localized rebuilds only: a whole-mesh boolean keeps its established triangulation,
            // which later operators (bevel, selectors) are tuned against.
            changed |= delaunay_flip_coplanar(&mut m, &pinned);
        }
        if changed && count_bad_or_unoriented_edges(&m, fz) > 0 {
            m = saved;
        }
    }
    for f in &mut m.faces {
        let mut tid = f.op_id as usize;
        if f.op_id & COLOR_SRC_BIT != 0 {
            if let Some(src) = color_srcs.get((f.op_id & !COLOR_SRC_BIT) as usize) {
                f.colors = f.verts.iter().map(|&vi| src.color_at(m.verts[vi])).collect();
                tid = src.tag_idx as usize;
            }
        }
        if let Some((tags, face_op_id)) = tag_table.get(tid) {
            f.op_id = *face_op_id;
            f.tags = tags.clone();
        } else {
            f.op_id = fallback_op_id;
        }
    }
    (m, bad)
}

/// Seal isolated 3-edge micro-sliver boundary holes `(a -> b -> c -> a)` left when `emit_poly_tris`
/// drops a near-collinear seam triangle (height < 1e-4). Adds the matching closing triangle `[a, c, b]`
/// (inheriting material/tag from the longest adjacent edge), which `unfold_coplanar_slivers` then
/// immediately edge-flips into two healthy triangles.
fn seal_micro_tri_holes(mesh: &mut PolyMesh, fz: &Frozen) -> bool {
    let nf = mesh.faces.len();
    if nf < 4 {
        return false;
    }
    let fmask = fz.mask(&mesh.verts);
    let mut half_edges: Vec<(u64, usize, usize, u32)> = Vec::with_capacity(nf * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            continue;
        }
        for ei in 0..3 {
            let u = f.verts[ei];
            let v = f.verts[(ei + 1) % 3];
            if u == v {
                continue;
            }
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            half_edges.push(((lo << 32) | hi, u, v, fi as u32));
        }
    }
    half_edges.sort_unstable_by_key(|&(ek, _, _, fi)| (ek, fi));

    // Collect strictly naked boundary half-edges `(u -> v)` (undirected count == 1)
    let mut b_edges: Vec<(usize, usize, u32)> = Vec::new();
    let mut i = 0;
    while i < half_edges.len() {
        let ek = half_edges[i].0;
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == ek {
            j += 1;
        }
        if j - i == 1 && !fz.seam_edge(&fmask, &mesh.verts, ek) {
            b_edges.push((half_edges[i].1, half_edges[i].2, half_edges[i].3));
        }
        i = j;
    }
    if b_edges.len() < 3 || b_edges.len() > 48 {
        return false;
    }

    // Match 3-cycles `(a -> b), (b -> c), (c -> a)` where each vertex has unique outgoing edge
    let mut used = vec![false; b_edges.len()];
    let mut added = false;
    for i0 in 0..b_edges.len() {
        if used[i0] {
            continue;
        }
        let (a, b, f0) = b_edges[i0];
        let Some(i1) = (0..b_edges.len()).find(|&k| !used[k] && b_edges[k].0 == b) else {
            continue;
        };
        let (_, c, f1) = b_edges[i1];
        if c == a || c == b {
            continue;
        }
        let Some(i2) = (0..b_edges.len()).find(|&k| !used[k] && b_edges[k].0 == c && b_edges[k].1 == a) else {
            continue;
        };
        let f2 = b_edges[i2].2;
        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let e0 = (pb - pa).len();
        let e1 = (pc - pb).len();
        let e2 = (pa - pc).len();
        let max_e = e0.max(e1).max(e2).max(1e-12);
        let h = (pb - pa).cross(pc - pa).len() / max_e;
        // Only seal genuine micro-sliver seam holes (height < 1e-4)
        if h < 1e-4 {
            let src_fi = if e0 >= e1 && e0 >= e2 {
                f0 as usize
            } else if e1 >= e2 {
                f1 as usize
            } else {
                f2 as usize
            };
            let src = &mesh.faces[src_fi];
            let mut nf_face = Face::new(SmallVec::from_slice(&[a, c, b]), src.lineage, src.op_id);
            nf_face.mat_id = src.mat_id;
            nf_face.surface = src.surface;
            mesh.faces.push(nf_face);
            used[i0] = true;
            used[i1] = true;
            used[i2] = true;
            added = true;
        }
    }
    // Second pass: resolve 4-edge pinched sliver boundary cycles `(m -> b -> a -> c -> m)`
    // where a single boundary triangle `[b, a, c]` owns both `(b -> a)` and `(a -> c)` and vertex
    // `m` sits within sliver tolerance along corner `a`'s two naked edges (caused when one seam side
    // split edge `(a, b)` at `m` after `(a, m)` saturated on an adjacent sheet). Morphing corner
    // `a` -> `m` produces `[b, m, c]`, closing all 4 boundary half-edges whenever winding matches.
    let mut morphed = false;
    for i0 in 0..b_edges.len() {
        if used[i0] {
            continue;
        }
        let (b, a, fi) = b_edges[i0];
        let Some(i1) = (0..b_edges.len())
            .find(|&k| !used[k] && b_edges[k].0 == a && b_edges[k].2 == fi && b_edges[k].1 != b)
        else {
            continue;
        };
        let c = b_edges[i1].1;
        let Some(i2) = (0..b_edges.len()).find(|&k| !used[k] && b_edges[k].0 == c && b_edges[k].1 != a && b_edges[k].1 != b) else {
            continue;
        };
        let m = b_edges[i2].1;
        let Some(i3) = (0..b_edges.len()).find(|&k| !used[k] && b_edges[k].0 == m && b_edges[k].1 == b) else {
            continue;
        };
        let f = &mesh.faces[fi as usize];
        if f.verts.len() != 3 {
            continue;
        }
        let pa = mesh.verts[a];
        let pb = mesh.verts[b];
        let pc = mesh.verts[c];
        let pm = mesh.verts[m];
        let max_ab = (pb - pa).len().max((pm - pa).len()).max((pm - pb).len()).max(1e-12);
        let max_ac = (pc - pa).len().max((pm - pa).len()).max((pm - pc).len()).max(1e-12);
        let h_ab = (pb - pa).cross(pm - pa).len() / max_ab;
        let h_ac = (pc - pa).cross(pm - pa).len() / max_ac;
        if h_ab >= 2e-4 || h_ac >= 2e-4 {
            continue;
        }
        let n_old = (pa - pb).cross(pc - pb);
        let n_new = (pm - pb).cross(pc - pb);
        let old_sq = n_old.len_sq();
        let new_sq = n_new.len_sq();
        if old_sq < 1e-24 || new_sq < 1e-24 || n_new.dot(n_old) <= 1e-6 * old_sq.min(new_sq) {
            continue;
        }
        let face = &mut mesh.faces[fi as usize];
        if let Some(pos) = face.verts.iter().position(|&v| v == a) {
            face.verts[pos] = m;
            used[i0] = true;
            used[i1] = true;
            used[i2] = true;
            used[i3] = true;
            morphed = true;
        }
    }
    added || morphed
}

/// On a closed undirected 2-manifold (`NM == 0 && B == 0`), flip any isolated triangle whose 3
/// edges ALL share the same half-edge direction as their manifold neighbors (e.g., a micro-sliver
/// whose vertices were snapped past collinearity). Subsequent `unfold_coplanar_slivers` then
/// replaces any resulting 180°-folded coplanar pair with two properly oriented triangles.
fn fix_isolated_flipped_faces(mesh: &mut PolyMesh) {
    let nf = mesh.faces.len();
    if nf < 4 {
        return;
    }
    let mut half_edges: Vec<(u64, u32, u8)> = Vec::with_capacity(nf * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            continue;
        }
        for ei in 0..3 {
            let u = f.verts[ei];
            let v = f.verts[(ei + 1) % 3];
            if u == v {
                continue;
            }
            if u < v {
                half_edges.push((((u as u64) << 32) | (v as u64), fi as u32, 0));
            } else {
                half_edges.push((((v as u64) << 32) | (u as u64), fi as u32, 1));
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(ek, fi, _)| (ek, fi));
    let mut bad_edge_cnt = vec![0u8; nf];
    let mut i = 0;
    while i < half_edges.len() {
        let ek = half_edges[i].0;
        let mut j = i + 1;
        while j < half_edges.len() && half_edges[j].0 == ek {
            j += 1;
        }
        if j - i == 2 && half_edges[i].2 == half_edges[i + 1].2 {
            bad_edge_cnt[half_edges[i].1 as usize] += 1;
            bad_edge_cnt[half_edges[i + 1].1 as usize] += 1;
        }
        i = j;
    }
    for (fi, &cnt) in bad_edge_cnt.iter().enumerate() {
        if cnt == 3 && mesh.faces[fi].verts.len() == 3 {
            mesh.faces[fi].verts.swap(1, 2);
            if let Some(sr) = mesh.faces[fi].surface {
                mesh.faces[fi].surface = Some(sr.flipped());
            }
        }
    }
}

type FaceVertsUndo = Vec<(usize, SmallVec<[usize; 4]>)>;

/// Unfold 180°-folded coplanar sliver triangles across shared interior manifold edges via exact
/// zero-geometry-change edge flips `(a, b) -> (c, d)`. Preserves manifoldness, winding, and volume
/// while eliminating self-intersections caused by seam snapping across ultra-thin coplanar wedges.
/// When `undo` is provided, records the original vertex list of each face before its first edit.
fn unfold_coplanar_slivers(
    mesh: &mut PolyMesh,
    mut undo: Option<&mut FaceVertsUndo>,
    pinned: &[bool],
) -> bool {
    let nf = mesh.faces.len();
    if nf < 4 {
        return false;
    }
    let mut ever_saved = if undo.is_some() {
        vec![false; nf]
    } else {
        Vec::new()
    };
    let mut any_changed = false;
    for _pass in 0..4 {
        // Build sorted undirected edge -> incident face list (zero HashMap)
        let mut edge_inc: Vec<(u64, u32, u8)> = Vec::with_capacity(nf * 3);
        for (fi, f) in mesh.faces.iter().enumerate() {
            if f.verts.len() != 3 {
                continue;
            }
            for ei in 0..3 {
                let u = f.verts[ei];
                let v = f.verts[(ei + 1) % 3];
                if u == v {
                    continue;
                }
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edge_inc.push(((lo << 32) | hi, fi as u32, ei as u8));
            }
        }
        sort_by_vertex(&mut edge_inc, |&(edge, _, _)| (edge >> 32) as usize);
        let has_edge = |u: usize, v: usize| -> bool {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            let ek = (lo << 32) | hi;
            edge_inc.binary_search_by_key(&ek, |&(k, _, _)| k).is_ok()
        };

        let mut flipped_face = vec![false; nf];
        let mut added_edges: Vec<u64> = Vec::new();
        let mut flipped_any = false;

        let mut i = 0;
        while i < edge_inc.len() {
            let ek = edge_inc[i].0;
            let mut j = i + 1;
            while j < edge_inc.len() && edge_inc[j].0 == ek {
                j += 1;
            }
            if j - i == 2 {
                let f1 = edge_inc[i].1 as usize;
                let e1 = edge_inc[i].2 as usize;
                let f2 = edge_inc[i + 1].1 as usize;
                let e2 = edge_inc[i + 1].2 as usize;
                if !flipped_face[f1]
                    && !flipped_face[f2]
                    && mesh.faces[f1].mat_id == mesh.faces[f2].mat_id
                    && mesh.faces[f1].op_id == mesh.faces[f2].op_id
                    && mesh.faces[f1].lineage == mesh.faces[f2].lineage
                {
                    let a = mesh.faces[f1].verts[e1];
                    let b = mesh.faces[f1].verts[(e1 + 1) % 3];
                    let c = mesh.faces[f1].verts[(e1 + 2) % 3];
                    let a2 = mesh.faces[f2].verts[e2];
                    let b2 = mesh.faces[f2].verts[(e2 + 1) % 3];
                    let d = mesh.faces[f2].verts[(e2 + 2) % 3];
                    // Must be consistently opposed half-edges: f1 has (a -> b), f2 has (b -> a)
                    if a2 == b
                        && b2 == a
                        && c != d
                        && !(is_frozen(pinned, a) && is_frozen(pinned, b))
                        && mesh.faces[f1].surface == mesh.faces[f2].surface
                    {
                        let pa = mesh.verts[a];
                        let pb = mesh.verts[b];
                        let pc = mesh.verts[c];
                        let pd = mesh.verts[d];
                        let n1 = (pb - pa).cross(pc - pa);
                        let n2 = (pa - pb).cross(pd - pb);
                        let l1 = n1.len();
                        let l2 = n2.len();
                        let is_folded =
                            l1 > 1e-18 && l2 > 1e-18 && n1.dot(n2) < -(1.0 - 1e-4) * l1 * l2;
                        let is_collinear_cap =
                            (l1 > 1e-14 && l2 <= 1e-10 * l1) || (l2 > 1e-14 && l1 <= 1e-10 * l2);
                        if is_folded || is_collinear_cap {
                            let n_true = if l2 >= l1 { n2 / l2 } else { n1 / l1 };
                            let plane_ok = (pc - pa).dot(n_true).abs() < 1e-6
                                && (pd - pa).dot(n_true).abs() < 1e-6;
                            if plane_ok {
                                let nt1 = (pd - pa).cross(pc - pa);
                                let nt2 = (pb - pd).cross(pc - pd);
                                let lt1 = nt1.len();
                                let lt2 = nt2.len();
                                let min_a = if is_folded {
                                    1e-12 * l1.max(l2)
                                } else {
                                    (1e-10 * l1.max(l2)).max(l1.min(l2) * 10.0)
                                };
                                if lt1 > min_a
                                    && lt2 > min_a
                                    && nt1.dot(n_true) > lt1 * (1.0 - 1e-4)
                                    && nt2.dot(n_true) > lt2 * (1.0 - 1e-4)
                                    && !has_edge(c, d)
                                {
                                    let (lo, hi) = if c < d { (c as u64, d as u64) } else { (d as u64, c as u64) };
                                    let new_ek = (lo << 32) | hi;
                                    if !added_edges.contains(&new_ek) {
                                        if let Some(ref mut log) = undo {
                                            if !ever_saved[f1] {
                                                ever_saved[f1] = true;
                                                log.push((
                                                    f1,
                                                    SmallVec::from_slice(&mesh.faces[f1].verts),
                                                ));
                                            }
                                            if !ever_saved[f2] {
                                                ever_saved[f2] = true;
                                                log.push((
                                                    f2,
                                                    SmallVec::from_slice(&mesh.faces[f2].verts),
                                                ));
                                            }
                                        }
                                        mesh.faces[f1].verts = SmallVec::from_slice(&[a, d, c]);
                                        mesh.faces[f2].verts = SmallVec::from_slice(&[d, b, c]);
                                        flipped_face[f1] = true;
                                        flipped_face[f2] = true;
                                        added_edges.push(new_ek);
                                        flipped_any = true;
                                        any_changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i = j;
        }
        if !flipped_any {
            break;
        }
    }
    any_changed
}

/// Compact open-addressed undirected edge set (`(lo << 32) | hi` with `lo < hi < u32::MAX`)
/// supporting O(1) lookup, insertion, and deletion during incremental edge flips.
struct FlipEdgeSet {
    slots: Vec<u64>,
    mask: usize,
}

impl FlipEdgeSet {
    const EMPTY: u64 = u64::MAX;
    const TOMB: u64 = u64::MAX - 1;

    fn with_capacity(n_edges: usize) -> Self {
        let cap = (n_edges.saturating_mul(2)).next_power_of_two().max(64);
        Self {
            slots: vec![Self::EMPTY; cap],
            mask: cap - 1,
        }
    }

    #[inline]
    fn hash(&self, key: u64) -> usize {
        let mut h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 32;
        (h as usize) & self.mask
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        let mut idx = self.hash(key);
        loop {
            let s = self.slots[idx];
            if s == key {
                return true;
            }
            if s == Self::EMPTY {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: u64) {
        let mut idx = self.hash(key);
        let mut first_tomb = None;
        loop {
            let s = self.slots[idx];
            if s == key {
                return;
            }
            if s == Self::EMPTY {
                let dst = first_tomb.unwrap_or(idx);
                self.slots[dst] = key;
                return;
            }
            if s == Self::TOMB && first_tomb.is_none() {
                first_tomb = Some(idx);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn remove(&mut self, key: u64) {
        let mut idx = self.hash(key);
        loop {
            let s = self.slots[idx];
            if s == key {
                self.slots[idx] = Self::TOMB;
                return;
            }
            if s == Self::EMPTY {
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Delaunay edge flips between coplanar triangles of one planar region (same material, tag and
/// analytic surface) using a single-build half-edge twin table and dirty-edge worklist.
fn delaunay_flip_coplanar(mesh: &mut PolyMesh, pinned: &[bool]) -> bool {
    let nf = mesh.faces.len();
    if nf < 4 {
        return false;
    }
    let ukey = |u: usize, v: usize| -> u64 {
        let (lo, hi) = if u < v {
            (u as u64, v as u64)
        } else {
            (v as u64, u as u64)
        };
        (lo << 32) | hi
    };
    let mut edge_inc: Vec<(u64, u32)> = Vec::with_capacity(nf * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            continue;
        }
        for ei in 0..3 {
            let (u, v) = (f.verts[ei], f.verts[(ei + 1) % 3]);
            if u != v {
                edge_inc.push((ukey(u, v), (3 * fi + ei) as u32));
            }
        }
    }
    sort_by_vertex(&mut edge_inc, |&(edge, _)| (edge >> 32) as usize);

    let n_he = nf * 3;
    let mut twin: Vec<u32> = vec![u32::MAX; n_he];
    let mut edge_set = FlipEdgeSet::with_capacity(edge_inc.len() / 2 + 16);
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::with_capacity(nf);
    let mut in_queue = vec![false; n_he];

    let same_group = |faces: &[Face], f1: usize, f2: usize| -> bool {
        let (fa, fb) = (&faces[f1], &faces[f2]);
        fa.mat_id == fb.mat_id
            && fa.op_id == fb.op_id
            && fa.surface == fb.surface
            && fa.lineage == fb.lineage
    };

    let mut i = 0;
    while i < edge_inc.len() {
        let ek = edge_inc[i].0;
        edge_set.insert(ek);
        let mut j = i + 1;
        while j < edge_inc.len() && edge_inc[j].0 == ek {
            j += 1;
        }
        if j - i == 2 {
            let h1 = edge_inc[i].1;
            let h2 = edge_inc[i + 1].1;
            let (f1, e1) = ((h1 / 3) as usize, (h1 % 3) as usize);
            let (f2, e2) = ((h2 / 3) as usize, (h2 % 3) as usize);
            if f1 != f2
                && mesh.faces[f1].verts[e1] == mesh.faces[f2].verts[(e2 + 1) % 3]
                && mesh.faces[f1].verts[(e1 + 1) % 3] == mesh.faces[f2].verts[e2]
            {
                twin[h1 as usize] = h2;
                twin[h2 as usize] = h1;
                if same_group(&mesh.faces, f1, f2) {
                    let hc = h1.min(h2);
                    in_queue[hc as usize] = true;
                    queue.push_back(hc);
                }
            }
        }
        i = j;
    }

    let mut flips = 0usize;
    let max_pops = 48 * nf + 64;
    let mut pops = 0usize;
    while let Some(h1) = queue.pop_front() {
        in_queue[h1 as usize] = false;
        pops += 1;
        if pops > max_pops {
            break;
        }
        let h2 = twin[h1 as usize];
        if h2 == u32::MAX {
            continue;
        }
        let (f1, e1) = ((h1 / 3) as usize, (h1 % 3) as usize);
        let (f2, e2) = ((h2 / 3) as usize, (h2 % 3) as usize);
        if f1 == f2 || !same_group(&mesh.faces, f1, f2) {
            continue;
        }
        let (a, b, c) = (
            mesh.faces[f1].verts[e1],
            mesh.faces[f1].verts[(e1 + 1) % 3],
            mesh.faces[f1].verts[(e1 + 2) % 3],
        );
        let (a2, b2, d) = (
            mesh.faces[f2].verts[e2],
            mesh.faces[f2].verts[(e2 + 1) % 3],
            mesh.faces[f2].verts[(e2 + 2) % 3],
        );
        if a2 != b
            || b2 != a
            || c == d
            || c == a
            || c == b
            || d == a
            || d == b
            || (is_frozen(pinned, a) && is_frozen(pinned, b))
        {
            continue;
        }
        let cd_key = ukey(c, d);
        if edge_set.contains(cd_key) {
            continue;
        }
        if !flip_improves_coplanar(mesh.verts[a], mesh.verts[b], mesh.verts[c], mesh.verts[d]) {
            continue;
        }

        let tw_bc = twin[3 * f1 + (e1 + 1) % 3];
        let tw_ca = twin[3 * f1 + (e1 + 2) % 3];
        let tw_ad = twin[3 * f2 + (e2 + 1) % 3];
        let tw_db = twin[3 * f2 + (e2 + 2) % 3];

        mesh.faces[f1].verts = SmallVec::from_slice(&[a, d, c]);
        mesh.faces[f2].verts = SmallVec::from_slice(&[d, b, c]);

        let h_ad = (3 * f1) as u32;
        let h_dc = (3 * f1 + 1) as u32;
        let h_ca = (3 * f1 + 2) as u32;
        let h_db = (3 * f2) as u32;
        let h_bc = (3 * f2 + 1) as u32;
        let h_cd = (3 * f2 + 2) as u32;

        twin[h_ad as usize] = tw_ad;
        if tw_ad != u32::MAX {
            twin[tw_ad as usize] = h_ad;
        }
        twin[h_dc as usize] = h_cd;
        twin[h_cd as usize] = h_dc;
        twin[h_ca as usize] = tw_ca;
        if tw_ca != u32::MAX {
            twin[tw_ca as usize] = h_ca;
        }
        twin[h_db as usize] = tw_db;
        if tw_db != u32::MAX {
            twin[tw_db as usize] = h_db;
        }
        twin[h_bc as usize] = tw_bc;
        if tw_bc != u32::MAX {
            twin[tw_bc as usize] = h_bc;
        }

        edge_set.remove(ukey(a, b));
        edge_set.insert(cd_key);
        flips += 1;

        for h in [h_ad, h_ca, h_db, h_bc] {
            let tw = twin[h as usize];
            if tw != u32::MAX {
                let hc = h.min(tw);
                if !in_queue[hc as usize] {
                    in_queue[hc as usize] = true;
                    queue.push_back(hc);
                }
            }
        }
    }
    flips > 0
}

/// Whether triangles `(a, b, c)` and `(b, a, d)` lie in one plane, form a strictly convex quad,
/// and `d` lies inside the circumcircle of `(a, b, c)` (opposite angles summing past pi), so that
/// the diagonal `(c, d)` gives the better-shaped pair.
fn flip_improves_coplanar(pa: Vec3, pb: Vec3, pc: Vec3, pd: Vec3) -> bool {
    let ab = pb - pa;
    let ac = pc - pa;
    let ad = pd - pa;
    let n1 = ab.cross(ac);
    let n2 = (-ab).cross(pd - pb);
    let l1_sq = n1.len_sq();
    let l2_sq = n2.len_sq();
    let scale_sq = ab.len_sq().max(ac.len_sq()).max(ad.len_sq());
    let area_floor_sq = 1e-28 * scale_sq * scale_sq;
    if l1_sq <= area_floor_sq || l2_sq <= area_floor_sq {
        return false;
    }
    let (l1, l2) = (l1_sq.sqrt(), l2_sq.sqrt());
    let n = n1 * (1.0 / l1);
    // Coplanar to round-off, with the same facing.
    if n.dot(n2) < (1.0 - 1e-12) * l2 || ad.dot(n).abs() > 1e-10 * scale_sq.sqrt().max(1.0) {
        return false;
    }
    // Strictly convex quad: both new triangles keep the facing with real area.
    let dc = pc - pd;
    let db = pb - pd;
    let t1 = ad.cross(ac);
    let t2 = db.cross(dc);
    let min_area = 1e-9 * (l1 + l2);
    if t1.dot(n) <= min_area || t2.dot(n) <= min_area {
        return false;
    }
    // Trig-free Delaunay check: let alpha = angle(c) in (0, pi), beta = angle(d) in (0, pi).
    // Note |(pa - pc) x (pb - pc)| == l1 and |(pb - pd) x (pa - pd)| == l2.
    // alpha + beta > pi + 1e-9 iff sin(alpha + beta) < -sin(1e-9) (or cos > 0 with both obtuse).
    let ca = (pa - pc).dot(pb - pc);
    let cb = db.dot(pa - pd);
    let s = l1 * cb + ca * l2;
    if s >= 0.0 {
        return false;
    }
    if ca < 0.0 && cb < 0.0 && ca * cb > l1 * l2 {
        return true;
    }
    let prod_len = ((l1_sq + ca * ca) * (l2_sq + cb * cb)).sqrt();
    -s > 1e-9 * prod_len
}

/// Strictly manifold-preserving, zero-error coplanar & collinear-ridge half-edge collapse.
/// Enforces the exact Edelsbrunner Link Condition (`|N(u) ∩ N(v)| == 2`, `shared_faces == 2`)
/// plus positive oriented area preservation so `WT=true, NM=0` and exact volume are invariant.
fn simplify_coplanar_mesh(mesh: &mut PolyMesh, fz: &Frozen, pinned: &[bool]) -> bool {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nf < 12 || nv < 8 {
        return false;
    }
    // Seam and split-touching vertices neither collapse nor receive a collapse: their full
    // topological neighborhood is not visible from one vertex's incident fan alone.
    let mut fmask = fz.mask(&mesh.verts);
    if !pinned.is_empty() {
        if fmask.is_empty() {
            fmask = pinned.to_vec();
        } else {
            for (dst, &p) in fmask.iter_mut().zip(pinned.iter()) {
                *dst |= p;
            }
        }
    }
    let mut alive = vec![true; nf];
    let mut f_norm: Vec<Vec3> = Vec::with_capacity(nf);
    let mut v_faces: Vec<SmallVec<[u32; 8]>> = vec![SmallVec::new(); nv];

    for (fi, f) in mesh.faces.iter().enumerate() {
        if f.verts.len() != 3 {
            alive[fi] = false;
            f_norm.push(Vec3::ZERO);
            continue;
        }
        let a = mesh.verts[f.verts[0]];
        let b = mesh.verts[f.verts[1]];
        let c = mesh.verts[f.verts[2]];
        let n = (b - a).cross(c - a).normalized();
        f_norm.push(n);
        for &vi in &f.verts {
            v_faces[vi].push(fi as u32);
        }
    }

    let mut total_collapsed = 0usize;
    let mut nbrs_u: SmallVec<[usize; 16]> = SmallVec::new();
    let mut nbrs_v: SmallVec<[usize; 16]> = SmallVec::new();
    // Track which vertices are dirty (need re-checking) and which have dead faces to prune.
    let mut dirty_v = vec![true; nv];
    let mut needs_prune = vec![false; nv];

    for _pass in 0..3 {
        let mut pass_collapsed = 0usize;
        for u in 0..nv {
            if !dirty_v[u] {
                continue;
            }
            dirty_v[u] = false;
            if is_frozen(&fmask, u) {
                continue;
            }
            if needs_prune[u] {
                v_faces[u].retain(|fi| alive[*fi as usize]);
                needs_prune[u] = false;
            }
            if v_faces[u].len() < 3 {
                continue;
            }
            // Check distinct plane normals, consistent material, and analytic surface groups across incident faces of `u`
            let mut planes: SmallVec<[Vec3; 3]> = SmallVec::new();
            let mut surfs: SmallVec<[Option<SurfaceRef>; 3]> = SmallVec::new();
            let mat0 = mesh.faces[v_faces[u][0] as usize].mat_id;
            let mut skip = false;
            // The source face of the faces in each plane; see the check below.
            let mut plane_srcs: SmallVec<[(Vec3, u32, LineageId); 2]> = SmallVec::new();
            for &fi32 in &v_faces[u] {
                let fi = fi32 as usize;
                if mesh.faces[fi].mat_id != mat0 {
                    skip = true;
                    break;
                }
                let s = mesh.faces[fi].surface;
                if !surfs.contains(&s) {
                    if surfs.len() >= 2 {
                        skip = true;
                        break;
                    }
                    surfs.push(s);
                }
                let n = f_norm[fi];
                if n.len_sq() < 0.5 {
                    skip = true;
                    break;
                }
                if !planes.iter().any(|p| p.dot(n) > 1.0 - 1e-6) {
                    if planes.len() >= 2 {
                        // Corner with >=3 distinct planes: preserve exact geometry!
                        skip = true;
                        break;
                    }
                    planes.push(n);
                }
                // A collapse reshapes the faces of one plane among themselves; between two source
                // faces with distinct lineages (or a colored source), that would cross a chart boundary.
                let src = mesh.faces[fi].op_id;
                let lin = mesh.faces[fi].lineage;
                match plane_srcs.iter().find(|(p, _, _)| p.dot(n) > 1.0 - 1e-6) {
                    Some(&(_, s, l))
                        if l != lin || (s != src && (s | src) & COLOR_SRC_BIT != 0) =>
                    {
                        skip = true;
                        break;
                    }
                    Some(_) => {}
                    None => plane_srcs.push((n, src, lin)),
                }
            }
            if skip || planes.is_empty() || surfs.len() > planes.len() {
                continue;
            }

            // Collect deterministic sorted neighbor vertices of `u`
            nbrs_u.clear();
            for &fi32 in &v_faces[u] {
                for &vi in &mesh.faces[fi32 as usize].verts {
                    if vi != u && !nbrs_u.contains(&vi) {
                        nbrs_u.push(vi);
                    }
                }
            }
            nbrs_u.sort_unstable();

            let pu = mesh.verts[u];
            let mut target_v = None;
            let mut shared_pair = [0usize; 2];

            'try_nbr: for &v in &nbrs_u {
                if is_frozen(&fmask, v) {
                    continue;
                }
                let dir = mesh.verts[v] - pu;
                let dlen = dir.len();
                if dlen < 1e-10 {
                    continue;
                }
                let udir = dir / dlen;
                // Exact zero-error plane/ridge constraint
                if planes.iter().any(|p| p.dot(udir).abs() > 1e-5) {
                    continue;
                }
                // Count shared alive faces between u and v (must be exactly 2)
                let mut scnt = 0usize;
                for &fi32 in &v_faces[u] {
                    let fv = &mesh.faces[fi32 as usize].verts;
                    if fv[0] == v || fv[1] == v || fv[2] == v {
                        if scnt < 2 {
                            shared_pair[scnt] = fi32 as usize;
                        }
                        scnt += 1;
                    }
                }
                if scnt != 2 {
                    continue;
                }

                // Only prune `v_faces[v]` when one of `v`'s faces was actually killed
                if needs_prune[v] {
                    v_faces[v].retain(|fi| alive[*fi as usize]);
                    needs_prune[v] = false;
                }
                nbrs_v.clear();
                for &fi32 in &v_faces[v] {
                    for &vi in &mesh.faces[fi32 as usize].verts {
                        if vi != v && !nbrs_v.contains(&vi) {
                            nbrs_v.push(vi);
                        }
                    }
                }
                let common = nbrs_u.iter().filter(|x| nbrs_v.contains(x)).count();
                if common != 2 {
                    continue;
                }

                // Ensure every remaining triangle incident to `u` stays valid & unflipped after `u -> v`
                let pv = mesh.verts[v];
                for &fi32 in &v_faces[u] {
                    let fi = fi32 as usize;
                    if fi == shared_pair[0] || fi == shared_pair[1] {
                        continue;
                    }
                    let fv = &mesh.faces[fi].verts;
                    let a = if fv[0] == u { pv } else { mesh.verts[fv[0]] };
                    let b = if fv[1] == u { pv } else { mesh.verts[fv[1]] };
                    let c = if fv[2] == u { pv } else { mesh.verts[fv[2]] };
                    let cross = (b - a).cross(c - a);
                    let cl = cross.len();
                    if cl < 1e-10 || cross.dot(f_norm[fi]) < cl * (1.0 - 1e-4) {
                        continue 'try_nbr;
                    }
                }

                target_v = Some(v);
                break;
            }

            if let Some(v) = target_v {
                alive[shared_pair[0]] = false;
                alive[shared_pair[1]] = false;
                for &dead_fi in &shared_pair {
                    for &vi in &mesh.faces[dead_fi].verts {
                        needs_prune[vi] = true;
                        dirty_v[vi] = true;
                    }
                }
                let moved: SmallVec<[u32; 8]> = std::mem::take(&mut v_faces[u]);
                for fi32 in moved {
                    let fi = fi32 as usize;
                    if !alive[fi] {
                        continue;
                    }
                    for vi in &mut mesh.faces[fi].verts {
                        if *vi == u {
                            *vi = v;
                        } else {
                            dirty_v[*vi] = true;
                        }
                    }
                    v_faces[v].push(fi32);
                }
                dirty_v[v] = true;
                pass_collapsed += 1;
                total_collapsed += 1;
            }
        }
        if pass_collapsed == 0 {
            break;
        }
    }

    if total_collapsed > 0 {
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
        mesh.compact_unused_verts();
        true
    } else {
        false
    }
}

/// Fast sort-based count of boundary + non-manifold edges (zero HashMaps).
/// The seam between the patch a localized boolean rebuilds and the untouched rest of operand A
/// (see [`LocalPatch`]), keyed by exact position bits so it survives the pipeline's vertex
/// renumbering. A naked seam *edge* is virtually closed (its twin belongs to the untouched
/// faces), and no repair pass may move, merge or collapse a seam *vertex*. Edges are matched
/// exactly, not inferred from frozen endpoints: an edge between two seam vertices can just as
/// well be interior to the patch, and must then be repaired like any other. The empty set
/// (global booleans) changes nothing.
struct Frozen {
    keys: Vec<[u64; 3]>,
    /// Seam edges as sorted, canonically ordered endpoint key pairs.
    edges: Vec<([u64; 3], [u64; 3])>,
}

static NO_FROZEN: Frozen = Frozen { keys: Vec::new(), edges: Vec::new() };

impl Frozen {
    #[inline]
    fn key(p: Vec3) -> [u64; 3] {
        [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
    }

    /// Per-vertex frozen flags for `verts` (empty, i.e. all false, when nothing is frozen).
    fn mask(&self, verts: &[Vec3]) -> Vec<bool> {
        if self.keys.is_empty() {
            return Vec::new();
        }
        verts.iter().map(|&p| self.keys.binary_search(&Self::key(p)).is_ok()).collect()
    }
}

#[inline]
fn is_frozen(mask: &[bool], v: usize) -> bool {
    mask.get(v).copied().unwrap_or(false)
}

impl Frozen {
    /// True if undirected edge key `(lo << 32) | hi` (indices into `verts`, frozen flags in
    /// `mask`) is a seam edge.
    #[inline]
    fn seam_edge(&self, mask: &[bool], verts: &[Vec3], ek: u64) -> bool {
        let (u, v) = ((ek >> 32) as usize, (ek & 0xFFFF_FFFF) as usize);
        if mask.is_empty() || !is_frozen(mask, u) || !is_frozen(mask, v) {
            return false;
        }
        let (ku, kv) = (Self::key(verts[u]), Self::key(verts[v]));
        let pair = if ku <= kv { (ku, kv) } else { (kv, ku) };
        self.edges.binary_search(&pair).is_ok()
    }
}

fn count_bad_edges(mesh: &PolyMesh, fz: &Frozen) -> usize {
    if mesh.faces.is_empty() {
        return 1;
    }
    let fmask = fz.mask(&mesh.verts);
    let mut edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                edges.push(((a as u64) << 32) | (b as u64));
            }
        }
    }
    sort_by_vertex(&mut edges, |&key| (key >> 32) as usize);
    let mut bad = 0usize;
    let mut i = 0;
    let m = edges.len();
    while i < m {
        let e = edges[i];
        let mut j = i + 1;
        while j < m && edges[j] == e {
            j += 1;
        }
        if j - i != 2 && !(j - i == 1 && fz.seam_edge(&fmask, &mesh.verts, e)) {
            bad += 1;
        }
        i = j;
    }
    bad
}

/// Sort-based deterministic opposing/duplicate triangle cancellation (16B packed entries, zero String clones).
fn cancel_opposing_and_dup_tris(mesh: &mut PolyMesh) {
    let mut old_faces: Vec<Option<Face>> = mesh.faces.drain(..).map(Some).collect();
    // Pack ([a, b, c]: [u32; 3], idx_sign: u32) = 16 bytes (half the size of ([usize; 3], u32, i32))
    let mut entries: Vec<([u32; 3], u32)> = Vec::with_capacity(old_faces.len());
    for (idx, opt_f) in old_faces.iter().enumerate() {
        let Some(f) = opt_f.as_ref() else {
            continue;
        };
        if f.verts.len() != 3 {
            continue;
        }
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        if a == b || b == c || c == a {
            continue;
        }
        let (key, sign) = canonical_tri(a, b, c);
        let idx_sign = ((idx as u32) << 1) | if sign > 0 { 1 } else { 0 };
        entries.push(([key[0] as u32, key[1] as u32, key[2] as u32], idx_sign));
    }
    entries.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| (x.1 >> 1).cmp(&(y.1 >> 1))));

    mesh.faces.reserve(entries.len());
    let mut i = 0;
    while i < entries.len() {
        let key = entries[i].0;
        let rep_idx = (entries[i].1 >> 1) as usize;
        let mut cnt: i32 = if (entries[i].1 & 1) != 0 { 1 } else { -1 };
        let mut j = i + 1;
        while j < entries.len() && entries[j].0 == key {
            cnt += if (entries[j].1 & 1) != 0 { 1 } else { -1 };
            j += 1;
        }
        if cnt != 0 {
            if let Some(mut f) = old_faces[rep_idx].take() {
                let [a, b, c] = [key[0] as usize, key[1] as usize, key[2] as usize];
                f.verts = if cnt > 0 {
                    SmallVec::from_slice(&[a, b, c])
                } else {
                    SmallVec::from_slice(&[a, c, b])
                };
                mesh.faces.push(f);
            }
        }
        i = j;
    }
}

#[inline]
fn canonical_tri(a: usize, b: usize, c: usize) -> ([usize; 3], i32) {
    let rot = if a <= b && a <= c {
        [a, b, c]
    } else if b <= a && b <= c {
        [b, c, a]
    } else {
        [c, a, b]
    };
    if rot[1] < rot[2] {
        (rot, 1)
    } else {
        ([rot[0], rot[2], rot[1]], -1)
    }
}

/// Fast single-pass packed-u64 boundary edge & vertex extraction (zero HashMaps).
fn collect_bad_edges_and_verts(mesh: &PolyMesh, fz: &Frozen) -> (Vec<u64>, Vec<usize>, Vec<bool>) {
    let edges = sorted_undirected_edges(mesh);
    bad_edges_of_sorted(mesh, fz, &edges)
}

/// Every face edge `(lo << 32) | hi`, once per face side, sorted.
fn sorted_undirected_edges(mesh: &PolyMesh) -> Vec<u64> {
    let mut edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                edges.push((lo << 32) | hi);
            }
        }
    }
    sort_by_vertex(&mut edges, |&key| (key >> 32) as usize);
    edges
}

/// Bad edges (not used exactly twice, seam edges excepted), their vertices sorted, and a vertex
/// mask, from the output of [`sorted_undirected_edges`].
fn bad_edges_of_sorted(mesh: &PolyMesh, fz: &Frozen, edges: &[u64]) -> (Vec<u64>, Vec<usize>, Vec<bool>) {
    let fmask = fz.mask(&mesh.verts);
    let mut bad_edges: Vec<u64> = Vec::new();
    let mut bad_verts: Vec<usize> = Vec::new();
    let mut bad_mask = vec![false; mesh.verts.len()];
    let mut i = 0;
    while i < edges.len() {
        let e = edges[i];
        let mut j = i + 1;
        while j < edges.len() && edges[j] == e {
            j += 1;
        }
        if j - i != 2 && !(j - i == 1 && fz.seam_edge(&fmask, &mesh.verts, e)) {
            bad_edges.push(e);
            let u = (e >> 32) as usize;
            let v = (e & 0xFFFF_FFFF) as usize;
            if !bad_mask[u] {
                bad_mask[u] = true;
                bad_verts.push(u);
            }
            if !bad_mask[v] {
                bad_mask[v] = true;
                bad_verts.push(v);
            }
        }
        i = j;
    }
    bad_verts.sort_unstable();
    (bad_edges, bad_verts, bad_mask)
}

struct PtBvhNode {
    aabb: Aabb,
    left: u32,
    right: u32,
    count: u32,
}

/// Compact 3D point-BVH over boundary vertex indices for O(log B + k) T-junction queries.
struct PointBvh {
    nodes: Vec<PtBvhNode>,
    verts: Vec<usize>,
}

impl PointBvh {
    fn build(positions: &[Vec3], indices: &[usize]) -> Self {
        let mut verts = indices.to_vec();
        let mut nodes = Vec::with_capacity(verts.len() / 4 + 1);
        if !verts.is_empty() {
            let len = verts.len();
            Self::build_node(positions, &mut verts, 0, len, &mut nodes);
        }
        Self { nodes, verts }
    }

    fn build_node(
        positions: &[Vec3],
        verts: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<PtBvhNode>,
    ) -> u32 {
        let mut aabb = Aabb::empty();
        for &vi in &verts[start..end] {
            aabb.include(positions[vi]);
        }
        let node_idx = nodes.len() as u32;
        let count = end - start;
        if count <= 8 {
            nodes.push(PtBvhNode {
                aabb,
                left: start as u32,
                right: 0,
                count: count as u32,
            });
            return node_idx;
        }
        let ext = aabb.size();
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + count / 2;
        verts[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            let pa = positions[a];
            let pb = positions[b];
            let (ca, cb) = match axis {
                0 => (pa.x, pb.x),
                1 => (pa.y, pb.y),
                _ => (pa.z, pb.z),
            };
            ca.total_cmp(&cb).then_with(|| a.cmp(&b))
        });
        nodes.push(PtBvhNode {
            aabb,
            left: 0,
            right: 0,
            count: 0,
        });
        let left = Self::build_node(positions, verts, start, mid, nodes);
        let right = Self::build_node(positions, verts, mid, end, nodes);
        nodes[node_idx as usize].left = left;
        nodes[node_idx as usize].right = right;
        node_idx
    }

    fn query_aabb(&self, q: &Aabb, pad: f64, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            if !node.aabb.overlaps(q, pad) {
                continue;
            }
            if node.count > 0 {
                let s = node.left as usize;
                let e = s + node.count as usize;
                out.extend_from_slice(&self.verts[s..e]);
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
}

/// 3D point-BVH incremental T-junction resolver: splits boundary/unmatched triangle edges passing
/// through seam vertices, with an automatic full-edge fallback if a pinch sits on an interior edge.
fn eliminate_t_junctions(mesh: &mut PolyMesh, seg_tol: f64, fz: &Frozen) {
    let seg_tol_sq = seg_tol * seg_tol;
    let end_tol_sq = (seg_tol * 0.25).max(1e-6).powi(2);
    let pad = seg_tol.max(1e-4);
    let max_faces = (mesh.faces.len() * 4 + 2048).min(250_000);
    let mut prev_bverts: Vec<usize> = Vec::new();
    let mut face_is_new: Vec<bool> = vec![true; mesh.faces.len()];
    let mut cand_verts: Vec<usize> = Vec::with_capacity(32);
    let mut bad_edges_only = true;

    for pass in 0..8 {
        if mesh.faces.len() >= max_faces {
            return;
        }
        let all_undir = sorted_undirected_edges(mesh);
        let (bad_edges, bverts, bad_mask) = bad_edges_of_sorted(mesh, fz, &all_undir);
        if bverts.is_empty() {
            return;
        }
        // Build sorted list of saturated undirected edges (`count >= 2`) so we never split an
        // edge at an acute-fan vertex whose sub-edges or interior spokes are already manifold
        // (while still allowing legitimate splits that close/cancel `count == 1` boundary slivers).
        // Saturated undirected edges as a per-vertex adjacency (`lo -> [hi]`, CSR): `all_undir` is
        // sorted by `(lo, hi)`, so each `lo` owns one short run and a lookup scans only it.
        let n_v = mesh.verts.len();
        let mut sat_start: Vec<u32> = vec![0; n_v + 1];
        let mut sat_hi: Vec<u32> = Vec::with_capacity(all_undir.len() / 2);
        {
            let mut idx = 0;
            while idx < all_undir.len() {
                let ek = all_undir[idx];
                let mut end = idx + 1;
                while end < all_undir.len() && all_undir[end] == ek {
                    end += 1;
                }
                if end - idx >= 2 {
                    let lo = (ek >> 32) as usize;
                    if lo < n_v {
                        sat_start[lo + 1] += 1;
                        sat_hi.push(ek as u32);
                    }
                }
                idx = end;
            }
            for k in 0..n_v {
                sat_start[k + 1] += sat_start[k];
            }
        }
        let is_sat = |u: usize, v: usize| -> bool {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            lo < n_v && sat_hi[sat_start[lo] as usize..sat_start[lo + 1] as usize].contains(&(hi as u32))
        };
        let mut pass_new_dir: HashSet<u64> = HashSet::new();
        let bvh_all = if bverts.len() > 16 {
            Some(PointBvh::build(&mesh.verts, &bverts))
        } else {
            None
        };
        let bvh_new = if pass > 0 && !bad_edges_only {
            let new_bv: Vec<usize> = bverts
                .iter()
                .copied()
                .filter(|vi| prev_bverts.binary_search(vi).is_err())
                .collect();
            if new_bv.is_empty() {
                None
            } else {
                Some(PointBvh::build(&mesh.verts, &new_bv))
            }
        } else {
            None
        };

        let mut new_faces: Vec<Face> = Vec::with_capacity(mesh.faces.len() + 64);
        let mut next_is_new: Vec<bool> = Vec::with_capacity(mesh.faces.len() + 64);
        let mut did_split = false;

        // When scanning interior (`count == 2`) edges in the `!bad_edges_only` fallback, collect
        // proposals first and only split a non-bad edge if BOTH incident triangles split it at the
        // exact same vertex list. Half-splitting a manifold edge always breaks topology.
        type DeferredSplit = (usize, SmallVec<[usize; 4]>, bool);
        let mut deferred_splits: Vec<Option<DeferredSplit>> = if !bad_edges_only {
            vec![None; mesh.faces.len()]
        } else {
            Vec::new()
        };

        let nf_cur = mesh.faces.len();
        let mut old_faces = if bad_edges_only {
            std::mem::take(&mut mesh.faces)
        } else {
            Vec::new()
        };

        for fi_old in 0..nf_cur {
            let f_ref: &Face = if bad_edges_only { &old_faces[fi_old] } else { &mesh.faces[fi_old] };
            let is_new = face_is_new.get(fi_old).copied().unwrap_or(true);
            if f_ref.verts.len() != 3 || (bad_edges_only && new_faces.len() >= max_faces) {
                if bad_edges_only {
                    new_faces.push(std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0)));
                    next_is_new.push(false);
                }
                continue;
            }
            let tri = [f_ref.verts[0], f_ref.verts[1], f_ref.verts[2]];
            let mut edge_bad_flags = [true; 3];
            let mut bad_edge_cnt = 3usize;
            if bad_edges_only {
                // O(1) reject: ~95% of faces have zero boundary vertices and cannot own a T-junction edge!
                if !bad_mask[tri[0]] && !bad_mask[tri[1]] && !bad_mask[tri[2]] {
                    new_faces.push(std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0)));
                    next_is_new.push(false);
                    continue;
                }
                bad_edge_cnt = 0;
                for ei in 0..3 {
                    let u = tri[ei];
                    let v = tri[(ei + 1) % 3];
                    let is_bad = bad_mask[u] && bad_mask[v] && {
                        let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                        bad_edges.binary_search(&((lo << 32) | hi)).is_ok()
                    };
                    edge_bad_flags[ei] = is_bad;
                    if is_bad {
                        bad_edge_cnt += 1;
                    }
                }
                if bad_edge_cnt == 0 {
                    new_faces.push(std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0)));
                    next_is_new.push(false);
                    continue;
                }
            }
            if !bad_edges_only && !is_new && bvh_new.is_none() {
                continue;
            }
            let p0 = mesh.verts[tri[0]];
            let p1 = mesh.verts[tri[1]];
            let p2 = mesh.verts[tri[2]];
            // Use tight edge AABB when only 1 edge is bad (avoids pulling unrelated verts on long slivers!)
            let query_bb = if bad_edge_cnt == 1 {
                let ei = if edge_bad_flags[0] { 0 } else if edge_bad_flags[1] { 1 } else { 2 };
                let a = mesh.verts[tri[ei]];
                let b = mesh.verts[tri[(ei + 1) % 3]];
                Aabb { min: a.min(b), max: a.max(b) }
            } else {
                Aabb {
                    min: p0.min(p1).min(p2),
                    max: p0.max(p1).max(p2),
                }
            };
            let verts_slice: &[usize] = if !bad_edges_only && !is_new {
                bvh_new
                    .as_ref()
                    .expect("bvh_new is built whenever !bad_edges_only")
                    .query_aabb(&query_bb, pad, &mut cand_verts);
                &cand_verts
            } else if let Some(ref bvh) = bvh_all {
                bvh.query_aabb(&query_bb, pad, &mut cand_verts);
                &cand_verts
            } else {
                &bverts
            };
            if verts_slice.is_empty() {
                if bad_edges_only {
                    new_faces.push(std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0)));
                    next_is_new.push(false);
                }
                continue;
            }

            let n_orig = (p1 - p0).cross(p2 - p0);
            let orig_area2_sq = n_orig.len_sq();
            if orig_area2_sq < 1e-24 {
                if bad_edges_only {
                    new_faces.push(std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0)));
                    next_is_new.push(false);
                }
                continue;
            }
            let min_dot = 1e-10 * orig_area2_sq;

            type EdgeSplitProposal = (usize, SmallVec<[(f64, usize); 4]>);
            let mut best_edge: Option<EdgeSplitProposal> = None;
            for ei in 0..3 {
                if !edge_bad_flags[ei] {
                    continue;
                }
                let a = mesh.verts[tri[ei]];
                let b = mesh.verts[tri[(ei + 1) % 3]];
                let c_pt = mesh.verts[tri[(ei + 2) % 3]];
                let ab = b - a;
                let ab_len_sq = ab.len_sq();
                if ab_len_sq < end_tol_sq * 4.0 {
                    continue;
                }
                let e_min = a.min(b) - Vec3::splat(pad);
                let e_max = a.max(b) + Vec3::splat(pad);
                // Endpoint exclusion as a fraction of the edge, capped to an absolute length so a
                // very long edge (large part, small cutter) still accepts seam vertices near its ends.
                let t_eps = (1e-5_f64).min(1e-5 / ab_len_sq.sqrt());
                let mut hits: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                let a_id = tri[ei];
                let b_id = tri[(ei + 1) % 3];
                let c_id = tri[(ei + 2) % 3];
                for &bv in verts_slice {
                    if bv == tri[0] || bv == tri[1] || bv == tri[2] {
                        continue;
                    }
                    let q = mesh.verts[bv];
                    if q.x < e_min.x || q.x > e_max.x || q.y < e_min.y || q.y > e_max.y || q.z < e_min.z || q.z > e_max.z {
                        continue;
                    }
                    // Reject vertices already within snap distance of edge endpoints (prevents sliver cascades!)
                    if (q - a).len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                        continue;
                    }
                    // Never split `[a, b, c]` at `bv` if interior diagonal `(bv, c)` is already
                    // saturated (`count >= 2`): emitting two more faces on `(bv, c)` guarantees NM.
                    if is_sat(bv, c_id) {
                        continue;
                    }
                    let t = (q - a).dot(ab) / ab_len_sq;
                    if t > t_eps && t < 1.0 - t_eps {
                        let proj = a + ab * t;
                        if (q - proj).len_sq() < seg_tol_sq {
                            hits.push((t, bv));
                        }
                    }
                }
                if !hits.is_empty() {
                    hits.sort_shared_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
                    // Deduplicate hits that are too close together along the edge
                    let mut filtered: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                    for &(t, bv) in &hits {
                        if filtered.last().is_none_or(|&(_, prev_bv)| {
                            (mesh.verts[bv] - mesh.verts[prev_bv]).len_sq() > end_tol_sq
                        }) {
                            filtered.push((t, bv));
                        }
                    }
                    // Strip leading/trailing hits that would collide with an already-saturated
                    // (`count >= 2`) edge (classic acute-fan false positive on curved seams).
                    while let Some(&(_, first_bv)) = filtered.first() {
                        let dk = ((a_id as u64) << 32) | (first_bv as u64);
                        if is_sat(a_id, first_bv) || pass_new_dir.contains(&dk) {
                            filtered.remove(0);
                        } else {
                            break;
                        }
                    }
                    while let Some(&(_, last_bv)) = filtered.last() {
                        let dk = ((last_bv as u64) << 32) | (b_id as u64);
                        if is_sat(last_bv, b_id) || pass_new_dir.contains(&dk) {
                            filtered.pop();
                        } else {
                            break;
                        }
                    }
                    // Topology + orientation guard: reject any split whose sub-edges collide with
                    // a saturated edge or invert/collapse a sub-triangle.
                    if !filtered.is_empty() {
                        let mut valid_orient = true;
                        let mut prev_id = a_id;
                        let mut prev_pt = a;
                        for &(_, bv) in &filtered {
                            let dk = ((prev_id as u64) << 32) | (bv as u64);
                            if is_sat(prev_id, bv) || pass_new_dir.contains(&dk) {
                                valid_orient = false;
                                break;
                            }
                            let cur_pt = mesh.verts[bv];
                            if (cur_pt - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot {
                                valid_orient = false;
                                break;
                            }
                            prev_id = bv;
                            prev_pt = cur_pt;
                        }
                        let last_dk = ((prev_id as u64) << 32) | (b_id as u64);
                        if valid_orient
                            && (is_sat(prev_id, b_id)
                                || pass_new_dir.contains(&last_dk)
                                || (b - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot)
                        {
                            valid_orient = false;
                        }
                        if valid_orient {
                            best_edge = Some((ei, filtered));
                            break;
                        }
                    }
                }
            }

            if bad_edges_only {
                let f = std::mem::replace(&mut old_faces[fi_old], Face::new(SmallVec::new(), 0, 0));
                if let Some((ei, hits)) = best_edge {
                    did_split = true;
                    let a = tri[ei];
                    let b = tri[(ei + 1) % 3];
                    let c = tri[(ei + 2) % 3];
                    let mut prev = a;
                    for &(_, bv) in &hits {
                        pass_new_dir.insert(((prev as u64) << 32) | (bv as u64));
                        let mut nf = f.clone();
                        nf.verts = SmallVec::from_slice(&[prev, bv, c]);
                        new_faces.push(nf);
                        next_is_new.push(true);
                        prev = bv;
                    }
                    pass_new_dir.insert(((prev as u64) << 32) | (b as u64));
                    let mut last_f = f;
                    last_f.verts = SmallVec::from_slice(&[prev, b, c]);
                    new_faces.push(last_f);
                    next_is_new.push(true);
                } else {
                    new_faces.push(f);
                    next_is_new.push(false);
                }
            } else if let Some((ei, hits)) = best_edge {
                let u = tri[ei];
                let v = tri[(ei + 1) % 3];
                let is_bad = bad_mask[u] && bad_mask[v] && {
                    let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                    bad_edges.binary_search(&((lo << 32) | hi)).is_ok()
                };
                let hit_ids: SmallVec<[usize; 4]> = hits.iter().map(|&(_, bv)| bv).collect();
                deferred_splits[fi_old] = Some((ei, hit_ids, is_bad));
            }
        }

        if !bad_edges_only {
            // Pair-match proposed splits on interior (`!is_bad`) edges: only commit if BOTH
            // incident faces propose splitting the same edge at the exact same vertices.
            let mut interior_props: Vec<(u64, usize, SmallVec<[usize; 4]>)> = Vec::new();
            for (fi, prop) in deferred_splits.iter().enumerate() {
                if let Some((ei, hit_ids, false)) = prop {
                    let fv = &mesh.faces[fi].verts;
                    let u = fv[*ei];
                    let v = fv[(*ei + 1) % 3];
                    let (ek, canon_hits) = if u < v {
                        (((u as u64) << 32) | (v as u64), hit_ids.clone())
                    } else {
                        let mut rev = hit_ids.clone();
                        rev.reverse();
                        (((v as u64) << 32) | (u as u64), rev)
                    };
                    interior_props.push((ek, fi, canon_hits));
                }
            }
            interior_props.sort_shared_by_key(|&(ek, fi, _)| (ek, fi));
            let mut k = 0;
            while k < interior_props.len() {
                let ek = interior_props[k].0;
                let mut m = k + 1;
                while m < interior_props.len() && interior_props[m].0 == ek {
                    m += 1;
                }
                let matched_pair = (m - k) == 2 && interior_props[k].2 == interior_props[k + 1].2;
                if !matched_pair {
                    for item in &interior_props[k..m] {
                        deferred_splits[item.1] = None;
                    }
                }
                k = m;
            }

            for (fi_old, f) in mesh.faces.drain(..).enumerate() {
                if new_faces.len() < max_faces {
                    if let Some((ei, hit_ids, _)) = &deferred_splits[fi_old] {
                        did_split = true;
                        let tri = [f.verts[0], f.verts[1], f.verts[2]];
                        let a = tri[*ei];
                        let b = tri[(*ei + 1) % 3];
                        let c = tri[(*ei + 2) % 3];
                        let mut prev = a;
                        for &bv in hit_ids {
                            let mut nf = f.clone();
                            nf.verts = SmallVec::from_slice(&[prev, bv, c]);
                            new_faces.push(nf);
                            next_is_new.push(true);
                            prev = bv;
                        }
                        let mut last_f = f;
                        last_f.verts = SmallVec::from_slice(&[prev, b, c]);
                        new_faces.push(last_f);
                        next_is_new.push(true);
                        continue;
                    }
                }
                new_faces.push(f);
                next_is_new.push(false);
            }
        }
        mesh.faces = new_faces;
        face_is_new = next_is_new;
        prev_bverts = bverts;
        if !did_split {
            if bad_edges_only {
                // Rare fallback: check interior edges in case a seam vertex sits on a count==2 edge.
                bad_edges_only = false;
                face_is_new.fill(true);
                continue;
            }
            break;
        }
    }
}

fn repair_seam_micro_edges(mesh: &mut PolyMesh, fz: &Frozen) {
    for &snap_tol in &[5e-6_f64, 2e-5_f64, 8e-5_f64, 2e-4_f64] {
        let mut blist = collect_bad_edges_and_verts(mesh, fz).1;
        let fmask = fz.mask(&mesh.verts);
        if blist.is_empty() {
            return;
        }
        // Sort by X for O(B log B) spatial sweep instead of O(B^2) pairwise checks
        blist.sort_shared_by(|&a, &b| {
            mesh.verts[a]
                .x
                .total_cmp(&mesh.verts[b].x)
                .then_with(|| a.cmp(&b))
        });
        let mut remap: Vec<usize> = (0..mesh.verts.len()).collect();
        let tol_sq = snap_tol * snap_tol;
        let mut merged_any = false;
        for i in 0..blist.len() {
            let vi = blist[i];
            if remap[vi] != vi {
                continue;
            }
            let pi = mesh.verts[vi];
            let max_x = pi.x + snap_tol;
            for &vj in &blist[(i + 1)..] {
                if mesh.verts[vj].x > max_x {
                    break;
                }
                if remap[vj] != vj || is_frozen(&fmask, vj) {
                    continue;
                }
                if (mesh.verts[vj] - pi).len_sq() <= tol_sq {
                    remap[vj] = vi;
                    merged_any = true;
                }
            }
        }
        if merged_any {
            for f in &mut mesh.faces {
                for vi in &mut f.verts {
                    *vi = remap[*vi];
                }
            }
            mesh.faces.retain(|f| {
                f.verts.len() == 3
                    && f.verts[0] != f.verts[1]
                    && f.verts[1] != f.verts[2]
                    && f.verts[2] != f.verts[0]
            });
            cancel_opposing_and_dup_tris(mesh);
            unfold_coplanar_slivers(mesh, None, &[]);
            eliminate_t_junctions(mesh, snap_tol.clamp(1e-5, 2e-5), fz);
            cancel_opposing_and_dup_tris(mesh);
        } else if snap_tol > 1e-5 && snap_tol <= 2e-5 {
            eliminate_t_junctions(mesh, snap_tol, fz);
            cancel_opposing_and_dup_tris(mesh);
        }
    }
}

fn prune_folded_flaps(mesh: &mut PolyMesh, fz: &Frozen) {
    for _ in 0..8 {
        if count_bad_edges(mesh, fz) == 0 {
            return;
        }
        let fmask = fz.mask(&mesh.verts);
        // Build edge -> incident faces lookup (zero HashMap via sort)
        let nf = mesh.faces.len();
        let mut edge_inc: Vec<(u64, usize)> = Vec::with_capacity(nf * 3);
        for (fi, f) in mesh.faces.iter().enumerate() {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u != v {
                    let (a, b) = if u < v { (u, v) } else { (v, u) };
                    edge_inc.push((((a as u64) << 32) | (b as u64), fi));
                }
            }
        }
        edge_inc.sort_unstable();
        let mut counts: Vec<(u64, u32, usize, usize)> = Vec::with_capacity(edge_inc.len() / 2 + 1);
        let mut i = 0;
        while i < edge_inc.len() {
            let k = edge_inc[i].0;
            let mut j = i + 1;
            while j < edge_inc.len() && edge_inc[j].0 == k {
                j += 1;
            }
            counts.push((k, (j - i) as u32, i, j));
            i = j;
        }
        let edge_key_u64 = |u: usize, v: usize| -> u64 {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            ((a as u64) << 32) | (b as u64)
        };
        // A frozen seam edge is virtually closed: report it as manifold (count 2) so it never
        // seeds or bounds a flap; its missing twin then also stops any flood fill across it.
        let lookup = |k: u64| -> (u32, usize, usize) {
            counts
                .binary_search_by_key(&k, |&(ek, _, _, _)| ek)
                .map_or((0, 0, 0), |idx| {
                    let c = counts[idx].1;
                    let c = if c == 1 && fz.seam_edge(&fmask, &mesh.verts, k) { 2 } else { c };
                    (c, counts[idx].2, counts[idx].3)
                })
        };

        let is_sliver = |fi: usize| -> bool {
            let f = &mesh.faces[fi];
            if f.verts.len() != 3 {
                return false;
            }
            let pa = mesh.verts[f.verts[0]];
            let pb = mesh.verts[f.verts[1]];
            let pc = mesh.verts[f.verts[2]];
            let area2 = (pb - pa).cross(pc - pa).len();
            let max_e = (pb - pa).len().max((pc - pb).len()).max((pa - pc).len()).max(1e-12);
            area2 / max_e < 2e-3
        };

        let mut to_remove: HashSet<usize> = HashSet::new();
        let mut visited = vec![false; nf];
        for seed in 0..nf {
            if visited[seed] || !is_sliver(seed) {
                continue;
            }
            let f = &mesh.faces[seed];
            let es = [
                edge_key_u64(f.verts[0], f.verts[1]),
                edge_key_u64(f.verts[1], f.verts[2]),
                edge_key_u64(f.verts[2], f.verts[0]),
            ];
            let cs = [lookup(es[0]).0, lookup(es[1]).0, lookup(es[2]).0];
            // Seed must touch at least one boundary (1) edge
            if !cs.contains(&1) {
                continue;
            }
            // Fast path: classic single-triangle [1, >=3, >=3] flap
            let mut cs_sorted = cs;
            cs_sorted.sort_unstable();
            if cs_sorted[0] == 1 && cs_sorted[1] >= 3 && cs_sorted[2] >= 3 {
                visited[seed] = true;
                to_remove.insert(seed);
                continue;
            }
            // Generalized path: flood-fill small connected sliver-flap component (up to 16 tris)
            // across internal count==2 edges. Valid to remove iff EVERY outer perimeter edge of
            // the component has mesh count == 1 or >= 3 (leaves zero new host boundary edges!).
            let mut comp: SmallVec<[usize; 16]> = SmallVec::new();
            let mut queue: SmallVec<[usize; 16]> = SmallVec::new();
            visited[seed] = true;
            queue.push(seed);
            let mut valid_comp = true;
            while let Some(cur) = queue.pop() {
                comp.push(cur);
                if comp.len() > 16 {
                    valid_comp = false;
                    break;
                }
                let cf = &mesh.faces[cur];
                for e_idx in 0..3 {
                    let ek = edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]);
                    let (cnt, s, e) = lookup(ek);
                    if cnt == 2 {
                        let mut found_sliver_nbr = false;
                        for &(_, nbr) in &edge_inc[s..e] {
                            if nbr == cur {
                                continue;
                            }
                            if is_sliver(nbr) {
                                found_sliver_nbr = true;
                                if !visited[nbr] {
                                    visited[nbr] = true;
                                    queue.push(nbr);
                                }
                            }
                        }
                        if !found_sliver_nbr {
                            // Would expose a non-sliver host manifold edge!
                            valid_comp = false;
                            break;
                        }
                    }
                }
                if !valid_comp {
                    break;
                }
            }
            if !valid_comp || comp.is_empty() {
                continue;
            }
            // Verify external boundary of `comp`: must touch at least one count==1 and one count>=3 edge,
            // and ZERO count==2 edges leaving `comp`.
            let mut comp_edges: SmallVec<[u64; 32]> = SmallVec::new();
            for &fi in &comp {
                let cf = &mesh.faces[fi];
                for e_idx in 0..3 {
                    comp_edges.push(edge_key_u64(cf.verts[e_idx], cf.verts[(e_idx + 1) % 3]));
                }
            }
            comp_edges.sort_unstable();
            let mut has_b = false;
            let mut has_nm = false;
            let mut touches_host_2 = false;
            let mut ei = 0;
            while ei < comp_edges.len() {
                let ek = comp_edges[ei];
                let mut ej = ei + 1;
                while ej < comp_edges.len() && comp_edges[ej] == ek {
                    ej += 1;
                }
                if ej - ei == 1 {
                    let cnt = lookup(ek).0;
                    if cnt == 1 {
                        has_b = true;
                    } else if cnt >= 3 {
                        has_nm = true;
                    } else {
                        touches_host_2 = true;
                        break;
                    }
                }
                ei = ej;
            }
            if has_b && has_nm && !touches_host_2 {
                for &fi in &comp {
                    to_remove.insert(fi);
                }
            }
        }
        if to_remove.is_empty() {
            break;
        }
        let mut idx = 0usize;
        mesh.faces.retain(|_| {
            let keep = !to_remove.contains(&idx);
            idx += 1;
            keep
        });
    }
}

/// Sort records about a mesh by the vertex that leads their order (`vertex` must not decrease from
/// one record to the next in sorted order). Same result as `sort_unstable`, but as a counting sort
/// on that vertex plus tiny per-vertex sorts: O(V + E) instead of O(E log E) for the edge passes
/// that run on every cleanup step.
fn sort_by_vertex<T: Copy + Ord>(items: &mut Vec<T>, vertex: impl Fn(&T) -> usize) {
    let n_items = items.len();
    let n_buckets = items.iter().map(&vertex).max().map_or(0, |m| m + 1);
    if n_items < 256 || n_buckets > n_items.saturating_mul(4) {
        items.sort_unstable();
        return;
    }
    // Each entry first holds where its bucket starts, and where it ends once all are placed.
    let mut fill = vec![0u32; n_buckets + 1];
    for item in items.iter() {
        fill[vertex(item) + 1] += 1;
    }
    for b in 0..n_buckets {
        fill[b + 1] += fill[b];
    }
    let mut out = vec![items[0]; n_items];
    for item in items.iter() {
        let slot = &mut fill[vertex(item)];
        out[*slot as usize] = *item;
        *slot += 1;
    }
    let mut start = 0;
    for &end in &fill[..n_buckets] {
        let bucket = &mut out[start..end as usize];
        if bucket.len() > 1 {
            bucket.sort_unstable();
        }
        start = end as usize;
    }
    *items = out;
}

/// Fast manifold + consistent-winding check (returns number of bad undirected/unoriented edges).
fn count_bad_or_unoriented_edges(mesh: &PolyMesh, fz: &Frozen) -> usize {
    if mesh.faces.is_empty() {
        return 1;
    }
    let fmask = fz.mask(&mesh.verts);
    // Pack (lo: 31 bits, hi: 32 bits, dir: 1 bit) into a single u64 for 2x faster cache-dense sort.
    let mut half_edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            if u < v {
                half_edges.push(((u as u64) << 33) | ((v as u64) << 1));
            } else {
                half_edges.push(((v as u64) << 33) | ((u as u64) << 1) | 1);
            }
        }
    }
    sort_by_vertex(&mut half_edges, |&key| (key >> 33) as usize);
    let mut bad = 0usize;
    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let ek = half_edges[i] >> 1;
        let mut j = i + 1;
        while j < m && (half_edges[j] >> 1) == ek {
            j += 1;
        }
        // `ek` is exactly the `(lo << 32) | hi` undirected key.
        if (j - i) == 1 && fz.seam_edge(&fmask, &mesh.verts, ek) {
            i = j;
            continue;
        }
        if (j - i) != 2 || (half_edges[i] ^ half_edges[i + 1]) != 1 {
            bad += 1;
        }
        i = j;
    }
    bad
}

/// Execute a scale-invariant, tolerance-guided BVH-localized CSG boolean operation
/// between two closed solids, with post-assembly manifold repair and perturbation retries.
/// Largest combined-extent / thinnest-operand-dimension ratio handled by normalizing to the
/// combined extent. Past it the operands are normalized to the thin feature instead.
const BOOL_FEATURE_RATIO: f64 = 32.0;
/// Upper bound on normalized coordinates (keeps absolute tolerances far above f64 round-off).
const BOOL_MAX_NORM_EXTENT: f64 = 1.0e6;

enum OperandA<'a> {
    Borrowed(&'a PolyMesh),
    Owned(&'a mut PolyMesh),
}

impl OperandA<'_> {
    #[inline]
    fn as_ref(&self) -> &PolyMesh {
        match self {
            Self::Borrowed(m) => m,
            Self::Owned(m) => m,
        }
    }
}

/// Geometry-only Boolean. Wrap it in [`with_tool_nudge_report`] to learn whether the result was
/// computed on a perturbed tool (see [`ToolNudge`]); unwrapped, it behaves as before.
pub fn boolean_op(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let (res, _) = boolean_op_with_certs(a, None, b, op, b_name, op_id, true)?;
    Ok(res)
}

/// Which input operand and face produced an output face of a Boolean operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BooleanSource {
    /// Face at index `usize` in the base (`a`) mesh.
    Base(usize),
    /// Face at index `usize` in the tool (`b`) mesh.
    Tool(usize),
}

/// Source-face barycentric sample for one output face corner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CornerSample {
    /// Local corner indices (within the source face's `verts`) of the source triangle.
    pub indices: [usize; 3],
    /// Barycentric weights corresponding to `indices`.
    pub weights: [f64; 3],
}

impl CornerSample {
    /// Interpolate a face-local per-corner attribute layer using this sample's barycentric
    /// weights (#901). Exact corner hits (`weights == [1,0,0]` / `[0,1,0]` / `[0,0,1]`) return
    /// the input attribute verbatim, preserving exact float bits (including `-0.0`).
    pub fn interpolate<const N: usize>(&self, attrs: &[[f32; N]]) -> Option<[f32; N]> {
        for &w in &self.weights {
            if !w.is_finite() {
                return None;
            }
        }
        for &idx in &self.indices {
            if idx >= attrs.len() {
                return None;
            }
        }
        for k in 0..3 {
            if self.weights[k] == 1.0
                && self.weights[(k + 1) % 3] == 0.0
                && self.weights[(k + 2) % 3] == 0.0
            {
                let v = attrs[self.indices[k]];
                if v.iter().all(|c| c.is_finite()) {
                    return Some(v);
                }
                return None;
            }
        }
        let mut out = [0.0f32; N];
        for j in 0..N {
            let mut sum = 0.0f64;
            for k in 0..3 {
                let c = attrs[self.indices[k]][j];
                if !c.is_finite() {
                    return None;
                }
                sum += f64::from(c) * self.weights[k];
            }
            let val = sum as f32;
            if !val.is_finite() {
                return None;
            }
            out[j] = val;
        }
        Some(out)
    }

    /// Interpolate and unit-normalize face-local authored corner normals (#901).
    ///
    /// Exact corner hits preserve input bit patterns (assuming unit input normals); cancelling
    /// or zero-length weighted sums and missing corner indices return `None`.
    pub fn interpolate_normal(&self, normals: &[[f32; 3]]) -> Option<[f32; 3]> {
        for &w in &self.weights {
            if !w.is_finite() {
                return None;
            }
        }
        for &idx in &self.indices {
            if idx >= normals.len() {
                return None;
            }
        }
        for k in 0..3 {
            if self.weights[k] == 1.0
                && self.weights[(k + 1) % 3] == 0.0
                && self.weights[(k + 2) % 3] == 0.0
            {
                let v = normals[self.indices[k]];
                if !v.iter().all(|c| c.is_finite()) {
                    return None;
                }
                let len = (f64::from(v[0]).powi(2)
                    + f64::from(v[1]).powi(2)
                    + f64::from(v[2]).powi(2))
                .sqrt();
                if !len.is_finite() || len <= 1e-12 {
                    return None;
                }
                return Some(v);
            }
        }
        let mut sum = [0.0f64; 3];
        for k in 0..3 {
            let n = normals[self.indices[k]];
            for j in 0..3 {
                if !n[j].is_finite() {
                    return None;
                }
                sum[j] += f64::from(n[j]) * self.weights[k];
            }
        }
        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        if !len.is_finite() || len <= 1e-12 {
            return None;
        }
        let out = [
            (sum[0] / len) as f32,
            (sum[1] / len) as f32,
            (sum[2] / len) as f32,
        ];
        if out.iter().all(|c| c.is_finite()) {
            Some(out)
        } else {
            None
        }
    }
}

/// Union all connected face components of a multi-shell mesh into one solid (#760).
///
/// Returns `mesh.clone()` directly when the mesh already has 0 or 1 connected component.
pub fn union_components(mesh: &PolyMesh, op_id: u32) -> Result<PolyMesh, String> {
    let groups = connected_face_groups(mesh);
    if groups.len() <= 1 {
        return Ok(mesh.clone());
    }
    let mut parts: Vec<PolyMesh> = Vec::with_capacity(groups.len());
    for g in groups {
        let mut sub = PolyMesh::new();
        sub.materials = mesh.materials.clone();
        sub.smooth_angle_deg = mesh.smooth_angle_deg;
        sub.weighted_normals = mesh.weighted_normals;
        sub.surfaces = mesh.surfaces.clone();
        let mut vmap: Vec<Option<usize>> = vec![None; mesh.verts.len()];
        for fi in g {
            let f = &mesh.faces[fi];
            let mut nf = f.clone();
            for v_slot in &mut nf.verts {
                let old_v = *v_slot;
                let new_v = match vmap[old_v] {
                    Some(nv) => nv,
                    None => {
                        let nv = sub.add_vert(mesh.verts[old_v]);
                        vmap[old_v] = Some(nv);
                        nv
                    }
                };
                *v_slot = new_v;
            }
            sub.faces.push(nf);
        }
        sub.ensure_outward_winding();
        parts.push(sub);
    }
    let mut acc = parts.remove(0);
    for (i, part) in parts.into_iter().enumerate() {
        acc = boolean_op(&acc, &part, BoolOp::Union, None, op_id.wrapping_add(i as u32))?;
    }
    Ok(acc)
}

/// Boolean operation returning each output face's originating operand face and retaining
/// interpolated per-corner UVs for mapped source faces.
///
/// Rejects incomplete UV arrays on either operand, tool perturbations, and output corners
/// outside their source polygon tolerance. Untouched planar base quads are restored with
/// their original winding and UVs.
pub fn boolean_op_with_uvs(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, Vec<BooleanSource>), String> {
    boolean_op_with_corner_map(a, b, op, b_name, op_id, |_, _| {})
}

/// Like [`boolean_op_with_uvs`], and also invokes `on_corner(source, sample)` once per corner
/// of each output face in output face/corner order. Samples are emitted only after every corner
/// passes source-polygon validation; on error, `on_corner` is never called.
pub fn boolean_op_with_corner_map<F>(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
    mut on_corner: F,
) -> Result<(PolyMesh, Vec<BooleanSource>), String>
where
    F: FnMut(BooleanSource, CornerSample),
{
    for (label, mesh) in [("base", a), ("tool", b)] {
        for (fi, f) in mesh.faces.iter().enumerate() {
            if !f.uvs.is_empty() && f.uvs.len() != f.verts.len() {
                return Err(format!(
                    "incomplete UV array on {label} face {fi}: {} UVs for {} vertices",
                    f.uvs.len(),
                    f.verts.len()
                ));
            }
        }
    }

    let a_n = a.faces.len();
    let b_n = b.faces.len();
    let mut a_tagged = a.clone();
    let mut b_tagged = b.clone();
    for (i, f) in a_tagged.faces.iter_mut().enumerate() {
        f.lineage = (i as u64) + 1;
    }
    for (j, f) in b_tagged.faces.iter_mut().enumerate() {
        f.lineage = (a_n as u64) + (j as u64) + 1;
    }

    let (mut out, nudges) =
        with_tool_nudge_report(|| boolean_op(&a_tagged, &b_tagged, op, b_name, op_id))?;
    if !nudges.is_empty() {
        return Err(tool_nudge_warning(&nudges)
            .unwrap_or_else(|| "boolean required tool perturbation".into()));
    }

    let mut sources: Vec<BooleanSource> = Vec::with_capacity(out.faces.len());
    for f in &mut out.faces {
        let raw = f.lineage;
        if raw >= 1 && (raw - 1) < a_n as u64 {
            let idx = (raw - 1) as usize;
            f.lineage = a.faces[idx].lineage;
            sources.push(BooleanSource::Base(idx));
        } else if raw > a_n as u64 && (raw - 1 - a_n as u64) < b_n as u64 {
            let idx = (raw - 1 - a_n as u64) as usize;
            f.lineage = b.faces[idx].lineage;
            sources.push(BooleanSource::Tool(idx));
        } else {
            return Err(format!(
                "boolean output face has unrecognized source lineage {raw}"
            ));
        }
    }

    // Compute a characteristic length scale for tolerances.
    let mut bb = Aabb::empty();
    for &p in &a.verts {
        bb.include(p);
    }
    for &p in &b.verts {
        bb.include(p);
    }
    let scale = bb.size().len().max(1.0);
    let quad_pos_tol = 1e-5 * scale;
    let corner_dist_tol_sq = (1e-4 * scale).powi(2);

    // Restore untouched planar base quads before computing corner samples.
    let mut restored_quad_flags =
        restore_untouched_base_quads(a, &mut out, &mut sources, quad_pos_tol);

    // Precompute triangulations on demand per source face.
    type SrcTriList = Vec<([usize; 3], [Vec3; 3])>;
    let mut base_tris: Vec<Option<SrcTriList>> = vec![None; a_n];
    let mut tool_tris: Vec<Option<SrcTriList>> = vec![None; b_n];

    let total_corners: usize = out.faces.iter().map(|f| f.verts.len()).sum();
    let mut pending_samples: Vec<(BooleanSource, CornerSample)> = Vec::with_capacity(total_corners);

    for (fi, (&src, is_restored_quad)) in sources
        .iter()
        .zip(restored_quad_flags.iter_mut())
        .enumerate()
    {
        let (src_mesh, src_idx, cache_slot) = match src {
            BooleanSource::Base(i) => (a, i, &mut base_tris[i]),
            BooleanSource::Tool(j) => (b, j, &mut tool_tris[j]),
        };
        let src_face = &src_mesh.faces[src_idx];
        let tris = cache_slot.get_or_insert_with(|| {
            src_mesh
                .triangulate_face_corners(src_idx)
                .into_iter()
                .map(|c| (c, c.map(|ci| src_mesh.verts[src_face.verts[ci]])))
                .collect()
        });
        if tris.is_empty() {
            return Err(format!("source face {src_idx} has no valid triangulation"));
        }

        let has_uvs = !src_face.uvs.is_empty();
        let n_corners = out.faces[fi].verts.len();
        let mut face_uvs = if has_uvs {
            Vec::with_capacity(n_corners)
        } else {
            Vec::new()
        };

        if *is_restored_quad && n_corners == 4 && src_face.verts.len() == 4 {
            // Exact 1:1 corner correspondence with the untouched base quad.
            for k in 0..4 {
                let sample = tris
                    .iter()
                    .find_map(|(indices, _)| {
                        indices.iter().position(|&c| c == k).map(|pos| {
                            let mut weights = [0.0; 3];
                            weights[pos] = 1.0;
                            CornerSample {
                                indices: *indices,
                                weights,
                            }
                        })
                    })
                    .ok_or_else(|| format!("corner {k} missing from source quad {src_idx}"))?;
                pending_samples.push((src, sample));
            }
            if has_uvs {
                face_uvs.extend_from_slice(&src_face.uvs);
            }
        } else {
            for &vi in &out.faces[fi].verts {
                let p = out.verts[vi];
                let mut best: Option<(f64, CornerSample)> = None;
                for (indices, tri_pts) in tris.iter() {
                    let Some((dist_sq, weights)) =
                        crate::spatial::closest_barycentric_on_tri(p, tri_pts)
                    else {
                        continue;
                    };
                    if best.is_none_or(|(bd, _)| dist_sq < bd) {
                        best = Some((
                            dist_sq,
                            CornerSample {
                                indices: *indices,
                                weights,
                            },
                        ));
                    }
                }
                let Some((dist_sq, sample)) = best else {
                    return Err("corner outside source polygon".into());
                };
                if dist_sq > corner_dist_tol_sq {
                    return Err(format!(
                        "corner outside source polygon (dist {:.3e} > tol {:.3e})",
                        dist_sq.sqrt(),
                        corner_dist_tol_sq.sqrt()
                    ));
                }
                if has_uvs {
                    let u0 = src_face.uvs[sample.indices[0]];
                    let u1 = src_face.uvs[sample.indices[1]];
                    let u2 = src_face.uvs[sample.indices[2]];
                    let w = sample.weights;
                    let u =
                        (w[0] * u0[0] as f64 + w[1] * u1[0] as f64 + w[2] * u2[0] as f64) as f32;
                    let v =
                        (w[0] * u0[1] as f64 + w[1] * u1[1] as f64 + w[2] * u2[1] as f64) as f32;
                    face_uvs.push([u, v]);
                }
                pending_samples.push((src, sample));
            }
        }

        if has_uvs {
            out.faces[fi].uvs = face_uvs;
        }
    }

    for (src, sample) in pending_samples {
        on_corner(src, sample);
    }
    Ok((out, sources))
}

/// Restore pairs of sibling triangles originating from an untouched planar 4-vertex base face
/// back into a single oriented quad matching the base face's boundary and winding.
/// Returns a per-output-face mask indicating which output faces are restored quads.
fn restore_untouched_base_quads(
    base: &PolyMesh,
    out: &mut PolyMesh,
    sources: &mut Vec<BooleanSource>,
    pos_tol: f64,
) -> Vec<bool> {
    let mut base_buckets: Vec<SmallVec<[usize; 2]>> = vec![SmallVec::new(); base.faces.len()];
    for (fi, &src) in sources.iter().enumerate() {
        if let BooleanSource::Base(bi) = src {
            if base_buckets[bi].len() <= 2 {
                base_buckets[bi].push(fi);
            }
        }
    }

    let nf = out.faces.len();
    let mut removed = vec![false; nf];
    let mut restored_flags = vec![false; nf];

    for (bi, bucket) in base_buckets.iter().enumerate() {
        if bucket.len() != 2 {
            continue;
        }
        let src_face = &base.faces[bi];
        if src_face.verts.len() != 4 || !src_face.colors.is_empty() {
            continue;
        }
        let fi0 = bucket[0];
        let fi1 = bucket[1];
        let f0 = &out.faces[fi0];
        let f1 = &out.faces[fi1];
        if f0.verts.len() != 3 || f1.verts.len() != 3 {
            continue;
        }
        if !f0.colors.is_empty() || !f1.colors.is_empty() {
            continue;
        }
        if f0.mat_id != f1.mat_id
            || f0.op_id != f1.op_id
            || f0.lineage != f1.lineage
            || f0.surface != f1.surface
            || f0.tags != f1.tags
        {
            continue;
        }
        let t0 = [f0.verts[0], f0.verts[1], f0.verts[2]];
        let t1 = [f1.verts[0], f1.verts[1], f1.verts[2]];
        let n0 = (out.verts[t0[1]] - out.verts[t0[0]]).cross(out.verts[t0[2]] - out.verts[t0[0]]);
        let n1 = (out.verts[t1[1]] - out.verts[t1[0]]).cross(out.verts[t1[2]] - out.verts[t1[0]]);
        let l0 = n0.len();
        let l1 = n1.len();
        if l0 <= 1e-12 || l1 <= 1e-12 {
            continue;
        }
        // Reject nonplanar quads so their triangulation diagonal is preserved.
        if (n0 / l0).dot(n1 / l1) < 1.0 - 1e-6 {
            continue;
        }
        let Some((qv, _)) =
            crate::import::merge_glb_quad_tris(&out.verts, None, t0, [0, 1, 2], t1, [0, 1, 2])
        else {
            continue;
        };
        let src_pts = [
            base.verts[src_face.verts[0]],
            base.verts[src_face.verts[1]],
            base.verts[src_face.verts[2]],
            base.verts[src_face.verts[3]],
        ];
        // Match exact oriented boundary rotation against the base face.
        let mut matched_rot = None;
        for rot in 0..4 {
            let ok = (0..4).all(|k| (out.verts[qv[(k + rot) % 4]] - src_pts[k]).len() <= pos_tol);
            if ok {
                matched_rot = Some(rot);
                break;
            }
        }
        let Some(rot) = matched_rot else {
            continue;
        };
        let oriented = [
            qv[rot],
            qv[(rot + 1) % 4],
            qv[(rot + 2) % 4],
            qv[(rot + 3) % 4],
        ];
        out.faces[fi0].verts = SmallVec::from_slice(&oriented);
        restored_flags[fi0] = true;
        removed[fi1] = true;
    }

    if removed.iter().any(|&r| r) {
        let mut keep_idx = 0usize;
        out.faces.retain(|_| {
            let keep = !removed[keep_idx];
            keep_idx += 1;
            keep
        });
        let mut s_idx = 0usize;
        sources.retain(|_| {
            let keep = !removed[s_idx];
            s_idx += 1;
            keep
        });
        let mut r_idx = 0usize;
        restored_flags.retain(|_| {
            let keep = !removed[r_idx];
            r_idx += 1;
            keep
        });
    }
    restored_flags
}

/// Like [`boolean_op`], taking optional pre-verified certificates on immutable `a` and returning
/// `(result, (si_certified, manifold_certified))` without hashing `result` up front.
#[doc(hidden)]
pub fn boolean_op_certified(
    a: &PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    boolean_op_with_certs(a, known_a_certs, b, op, b_name, op_id, false)
}

/// Like [`boolean_op_certified`], consuming uniquely owned `a` so localized booleans move kept
/// faces in place without cloning tags or vertex lists.
#[doc(hidden)]
pub fn boolean_op_owned_certified(
    a: PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    let a_certs = known_a_certs.unwrap_or_else(|| a.certificates());
    boolean_op_owned_step(a, a_certs, b, op, b_name, op_id, false).map_err(|e| e.1)
}

type OwnedBoolStepResult = Result<(PolyMesh, (bool, bool)), Box<(PolyMesh, String)>>;

fn boolean_op_owned_step(
    mut a: PolyMesh,
    mut a_certs: (bool, bool),
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
    require_clean_edges: bool,
) -> OwnedBoolStepResult {
    if let Some(refined) = refine_analytic_cylinders_for_tool(&a, b) {
        a = refined;
        a_certs = a.certificates();
    }
    let (a_si, a_manifold) = a_certs;
    let a_si_eff = a_si
        || (a.faces.len() <= SI_CERTIFY_SMALL_FACES
            && self_intersection_pass(&a, None, OVERLAP_WORLD_BUDGET).0 == OverlapCheck::Clear);
    let (mut res, mut prov, saved) =
        match boolean_op_unchecked_core(OperandA::Owned(&mut a), b, op, b_name, op_id, true) {
            Ok(v) => v,
            Err(msg) => return Err(Box::new((a, msg))),
        };

    let mut restored_a: Option<PolyMesh> = None;
    let ensure_a = |a_slot: &mut PolyMesh,
                    restored: &mut Option<PolyMesh>,
                    sv: &Option<SavedSplice>,
                    cur_res: &PolyMesh| {
        if restored.is_none() {
            if let Some(ref s) = sv {
                *restored = Some(s.reconstruct_a(cur_res));
            } else {
                *restored = Some(std::mem::take(a_slot));
            }
        }
    };

    let possibly_noop = match saved {
        Some(ref sv) => {
            res.faces.is_empty()
                || (!matches!(op, BoolOp::Intersect)
                    && res.verts.len() == sv.orig_nv
                    && res.faces.len() <= sv.orig_nf.max(1) * 2)
        }
        None => {
            a.faces.is_empty()
                || res.faces.is_empty()
                || (!matches!(op, BoolOp::Intersect)
                    && res.verts.len() == a.verts.len()
                    && res.faces.len() <= a.faces.len().max(1) * 2)
        }
    };
    if possibly_noop && !b.faces.is_empty() {
        ensure_a(&mut a, &mut restored_a, &saved, &res);
        if let Some(ref a_ref) = restored_a {
            if let Some(msg) = silent_noop_reason(a_ref, b, op, &res) {
                let ret_a = restored_a.take().unwrap_or_default();
                return Err(Box::new((ret_a, msg)));
            }
        }
    }

    let prev_for_cert = restored_a.as_ref().unwrap_or(&a);
    let mut si = certify_from_operand(prev_for_cert, a_si_eff, &res, &prov);
    if si == SiVerdict::Overlap {
        ensure_a(&mut a, &mut restored_a, &saved, &res);
        if let Some(ref a_ref) = restored_a {
            if let Ok((alt, alt_prov)) = boolean_op_unchecked(a_ref, b, op, b_name, op_id, false) {
                if silent_noop_reason(a_ref, b, op, &alt).is_none() {
                    let alt_si = certify_from_operand(a_ref, a_si_eff, &alt, &alt_prov);
                    if alt_si != SiVerdict::Overlap {
                        (res, prov, si) = (alt, alt_prov, alt_si);
                    }
                }
            }
        }
    }
    let si_ok = si == SiVerdict::Clear;
    let manifold_ok = match prov.proof {
        Proof::Whole => true,
        Proof::GivenA => a_manifold,
        Proof::None => false,
    } && !res.faces.is_empty()
        && res.faces_have_distinct_verts(prov.kept_prefix);

    if require_clean_edges
        && (res.faces.is_empty()
            || (!manifold_ok && count_bad_or_unoriented_edges(&res, &NO_FROZEN) != 0))
    {
        ensure_a(&mut a, &mut restored_a, &saved, &res);
        let ret_a = restored_a.take().unwrap_or(a);
        return Err(Box::new((ret_a, String::new())));
    }
    // Publish only the selected result, after validation and any alternative pass.
    if let Some(event) = prov.nudge {
        record_tool_nudge(event);
    }
    Ok((res, (si_ok, manifold_ok)))
}

fn boolean_op_with_certs(
    a: &PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
    write_certs: bool,
) -> Result<(PolyMesh, (bool, bool)), String> {
    let refined_a = refine_analytic_cylinders_for_tool(a, b);
    let a_use = refined_a.as_ref().unwrap_or(a);
    let certs_use = if refined_a.is_some() {
        None
    } else {
        known_a_certs
    };
    let (mut res, mut prov) = boolean_op_unchecked(a_use, b, op, b_name, op_id, true)?;
    if let Some(msg) = silent_noop_reason(a_use, b, op, &res) {
        return Err(msg);
    }
    let (a_si, a_manifold) = certs_use.unwrap_or_else(|| a_use.certificates());
    let mut si = certify_from_operand(a_use, a_si, &res, &prov);
    if si == SiVerdict::Overlap {
        // The exact split left faces passing through each other (it proves its own triangles,
        // but cleanup of what it handed to the plane splitter can still fold): redo the boolean
        // with the plane splitter alone, and keep that unless it is proven bad as well.
        if let Ok((alt, alt_prov)) = boolean_op_unchecked(a_use, b, op, b_name, op_id, false) {
            if silent_noop_reason(a_use, b, op, &alt).is_none() {
                let alt_si = certify_from_operand(a_use, a_si, &alt, &alt_prov);
                if alt_si != SiVerdict::Overlap {
                    (res, prov, si) = (alt, alt_prov, alt_si);
                }
            }
        }
    }
    let si = si == SiVerdict::Clear;
    let manifold = match prov.proof {
        Proof::Whole => true,
        Proof::GivenA => a_manifold,
        Proof::None => false,
    } && !res.faces.is_empty()
        && res.faces_have_distinct_verts(prov.kept_prefix);
    if write_certs {
        res.add_certificates(si, manifold);
    }
    // Publish only the selected result, after validation and any alternative pass.
    if let Some(event) = prov.nudge {
        record_tool_nudge(event);
    }
    Ok((res, (si, manifold)))
}

/// Detect when a coarse rotated outer analytic cylinder on `a` has chordal sagitta large enough
/// to miss a shallow cut from `b` (e.g. a 0.03 mm flat on a 32-seg cylinder rotated 5.625°, #877).
/// Returns a refined copy of `a` whose affected cylinder rings are subdivided onto the exact
/// analytic radius `R` so the cut succeeds cleanly at any rotation angle.
fn refine_analytic_cylinders_for_tool(a: &PolyMesh, b: &PolyMesh) -> Option<PolyMesh> {
    if a.surfaces.is_empty() || a.faces.is_empty() || b.faces.is_empty() {
        return None;
    }
    let has_cyl = a
        .surfaces
        .iter()
        .any(|s| matches!(s, crate::analytic::AnalyticSurface::Cylinder { .. }));
    if !has_cyl {
        return None;
    }

    let b_bb = b.aabb();
    let mut refinements: Vec<(u32, Vec3, Vec3, f64, usize)> = Vec::new();

    // Axial extent, longest circumferential chord and face count of every outer cylinder, in one
    // pass over the faces: a part with many holes has as many surfaces as it has holes.
    #[derive(Clone, Copy)]
    struct Extent {
        t_min: f64,
        t_max: f64,
        max_chord: f64,
        faces: usize,
    }
    let mut extents = vec![
        Extent {
            t_min: f64::INFINITY,
            t_max: f64::NEG_INFINITY,
            max_chord: 0.0,
            faces: 0,
        };
        a.surfaces.len()
    ];
    for f in &a.faces {
        let Some(sr) = f.surface.filter(|sr| sr.same_sense) else {
            continue;
        };
        let Some(&crate::analytic::AnalyticSurface::Cylinder {
            origin,
            axis,
            radius,
            ..
        }) = a.surfaces.get(sr.id as usize)
        else {
            continue;
        };
        let u = axis.normalized();
        let ext = &mut extents[sr.id as usize];
        ext.faces += 1;
        let n = f.verts.len();
        for i in 0..n {
            let p0 = a.verts[f.verts[i]];
            let p1 = a.verts[f.verts[(i + 1) % n]];
            let t0 = (p0 - origin).dot(u);
            let t1 = (p1 - origin).dot(u);
            ext.t_min = ext.t_min.min(t0);
            ext.t_max = ext.t_max.max(t0);
            if (t1 - t0).abs() <= 1e-4 * radius {
                ext.max_chord = ext.max_chord.max((p1 - p0).len());
            }
        }
    }

    for (sid, surf) in a.surfaces.iter().enumerate() {
        let crate::analytic::AnalyticSurface::Cylinder {
            origin,
            axis,
            radius,
            ..
        } = *surf
        else {
            continue;
        };
        if !radius.is_finite() || radius <= 1e-6 || axis.len_sq() < 0.5 {
            continue;
        }
        let u = axis.normalized();
        let Extent {
            t_min,
            t_max,
            max_chord,
            faces,
        } = extents[sid];
        if faces < 6 || !(t_max - t_min).is_finite() || t_max <= t_min + 1e-9 {
            continue;
        }
        // Quick AABB reject against the true cylinder envelope.
        let c_lo = origin + u * t_min;
        let c_hi = origin + u * t_max;
        let cyl_min = c_lo.min(c_hi) - Vec3::splat(radius);
        let cyl_max = c_lo.max(c_hi) + Vec3::splat(radius);
        if b_bb.max.x < cyl_min.x - 1e-6
            || b_bb.min.x > cyl_max.x + 1e-6
            || b_bb.max.y < cyl_min.y - 1e-6
            || b_bb.min.y > cyl_max.y + 1e-6
            || b_bb.max.z < cyl_min.z - 1e-6
            || b_bb.min.z > cyl_max.z + 1e-6
        {
            continue;
        }

        // Compute current chordal apothem `r_poly = sqrt(R^2 - (chord/2)^2)` and sagitta.
        let half_c = 0.5 * max_chord;
        if half_c <= 1e-9 || half_c >= radius {
            continue;
        }
        let r_poly = (radius * radius - half_c * half_c).sqrt();
        let sagitta = radius - r_poly;
        if sagitta <= 1e-9 * radius {
            continue;
        }

        // Exact minimum distance from `b`'s solid triangles to the cylinder axis segment `[c_lo, c_hi]`.
        let d_axis = min_dist_mesh_to_segment(b, c_lo, c_hi);
        if !d_axis.is_finite() || d_axis >= radius - 1e-7 * radius {
            continue;
        }
        let penetration = radius - d_axis;
        // Only refine when the tool's shallow penetration is comparable to or smaller than
        // the polygon's chordal sagitta (so rotation phase could make the mesh miss the tool).
        if sagitta < 0.75 * penetration {
            continue;
        }
        let cur_theta = 2.0 * (half_c / radius).asin();
        let target_ratio = ((d_axis + 0.5 * penetration) / radius).clamp(0.0, 1.0 - 1e-9);
        let req_theta = 2.0 * target_ratio.acos();
        if req_theta <= 1e-6 {
            continue;
        }
        let mult = ((cur_theta / req_theta).ceil() as usize).clamp(2, 16);
        refinements.push((sid as u32, origin, u, radius, mult));
    }

    if refinements.is_empty() {
        return None;
    }

    let mut cur = a.clone();
    for (sid, origin, axis, radius, mult) in refinements {
        cur = subdivide_outer_cylinder_surface(&cur, sid, origin, axis, radius, mult)?;
    }
    if crate::invariants::MeshInvariants::compute(&cur).is_valid_solid() {
        Some(cur)
    } else {
        None
    }
}

/// Minimum Euclidean distance from any triangle of `mesh` to line segment `[seg_a, seg_b]`.
fn min_dist_mesh_to_segment(mesh: &PolyMesh, seg_a: Vec3, seg_b: Vec3) -> f64 {
    let ab = seg_b - seg_a;
    let ab2 = ab.len_sq();
    let sample_steps = 16usize;
    let mut best_d2 = f64::INFINITY;
    let (seg_min, seg_max) = (seg_a.min(seg_b), seg_a.max(seg_b));
    for fi in 0..mesh.faces.len() {
        for [i0, i1, i2] in mesh.triangulate_face(fi) {
            let tri = [mesh.verts[i0], mesh.verts[i1], mesh.verts[i2]];
            // The gap between the bounds, a little less than the distance to allow for rounding.
            let above = tri[0].min(tri[1]).min(tri[2]) - seg_max;
            let below = seg_min - tri[0].max(tri[1]).max(tri[2]);
            let gap = above.max(below).max(Vec3::ZERO);
            if gap.len_sq() * (1.0 - 1e-9) > best_d2 {
                continue;
            }
            // Sample segment endpoints + intermediate stations, plus project triangle vertices onto segment.
            for k in 0..=sample_steps {
                let t = (k as f64) / (sample_steps as f64);
                let q = seg_a + ab * t;
                if let Some((d2, _)) = crate::spatial::closest_barycentric_on_tri(q, &tri) {
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            }
            if ab2 > 1e-24 {
                for &tv in &tri {
                    let t = ((tv - seg_a).dot(ab) / ab2).clamp(0.0, 1.0);
                    let q = seg_a + ab * t;
                    if let Some((d2, _)) = crate::spatial::closest_barycentric_on_tri(q, &tri) {
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            }
        }
    }
    best_d2.sqrt()
}

/// Watertightly subdivide circumferential edges of outer analytic cylinder `sid` by factor `mult`,
/// projecting new vertices onto exact radius `radius` and splicing matching cap polygon rims.
fn subdivide_outer_cylinder_surface(
    mesh: &PolyMesh,
    sid: u32,
    origin: Vec3,
    axis: Vec3,
    radius: f64,
    mult: usize,
) -> Option<PolyMesh> {
    let target_sr = Some(SurfaceRef::new(sid, true));
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    out.materials = mesh.materials.clone();
    out.surfaces = mesh.surfaces.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;
    out.pivot = mesh.pivot;
    out.render_meta = mesh.render_meta.clone();

    // Split every circumferential edge on faces belonging to `target_sr`.
    let mut split_map: std::collections::HashMap<(usize, usize), Vec<usize>> =
        std::collections::HashMap::new();
    let is_circ_edge = |verts: &[Vec3], u: usize, v: usize| -> bool {
        let tu = (verts[u] - origin).dot(axis);
        let tv = (verts[v] - origin).dot(axis);
        (tv - tu).abs() <= 1e-4 * radius
    };

    for f in &mesh.faces {
        if f.surface != target_sr {
            continue;
        }
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if !is_circ_edge(&mesh.verts, u, v) {
                continue;
            }
            let key = if u < v { (u, v) } else { (v, u) };
            split_map.entry(key).or_insert_with(|| {
                let (lo, hi) = key;
                let p0 = mesh.verts[lo];
                let p1 = mesh.verts[hi];
                let t_mid = 0.5 * ((p0 - origin).dot(axis) + (p1 - origin).dot(axis));
                let center = origin + axis * t_mid;
                let r0 = (p0 - center).normalized();
                let r1 = (p1 - center).normalized();
                let cos_a = r0.dot(r1).clamp(-1.0, 1.0);
                let ang = cos_a.acos();
                let mut chain = Vec::with_capacity(mult + 1);
                chain.push(lo);
                for s in 1..mult {
                    let frac = (s as f64) / (mult as f64);
                    let dir = if ang.abs() > 1e-8 {
                        let sin_a = ang.sin();
                        (r0 * ((1.0 - frac) * ang).sin() + r1 * (frac * ang).sin()) * (1.0 / sin_a)
                    } else {
                        r0.lerp(r1, frac).normalized()
                    };
                    chain.push(out.add_vert(center + dir.normalized() * radius));
                }
                chain.push(hi);
                chain
            });
        }
    }

    if split_map.is_empty() {
        return None;
    }

    let get_chain = |u: usize, v: usize| -> Option<Vec<usize>> {
        let key = if u < v { (u, v) } else { (v, u) };
        let c = split_map.get(&key)?;
        if u == key.0 {
            Some(c.clone())
        } else {
            Some(c.iter().copied().rev().collect())
        }
    };

    for f in &mesh.faces {
        if f.surface == target_sr && f.verts.len() == 4 {
            // Quad cylinder wall: find the two opposite split circumferential edges.
            let c01 = get_chain(f.verts[0], f.verts[1]);
            let c23 = get_chain(f.verts[2], f.verts[3]);
            if let (Some(bot), Some(top_rev)) = (c01, c23) {
                if bot.len() == mult + 1 && top_rev.len() == mult + 1 {
                    let top: Vec<usize> = top_rev.into_iter().rev().collect();
                    for s in 0..mult {
                        let fi = out.add_face_with_tags(
                            SmallVec::from_slice(&[bot[s], bot[s + 1], top[s + 1], top[s]]),
                            f.op_id,
                            Some(f.lineage),
                            &f.tags,
                        );
                        out.faces[fi].mat_id = f.mat_id;
                        out.faces[fi].surface = f.surface;
                    }
                    continue;
                }
            }
            let c12 = get_chain(f.verts[1], f.verts[2]);
            let c30 = get_chain(f.verts[3], f.verts[0]);
            if let (Some(bot), Some(top_rev)) = (c12, c30) {
                if bot.len() == mult + 1 && top_rev.len() == mult + 1 {
                    let top: Vec<usize> = top_rev.into_iter().rev().collect();
                    for s in 0..mult {
                        let fi = out.add_face_with_tags(
                            SmallVec::from_slice(&[bot[s], bot[s + 1], top[s + 1], top[s]]),
                            f.op_id,
                            Some(f.lineage),
                            &f.tags,
                        );
                        out.faces[fi].mat_id = f.mat_id;
                        out.faces[fi].surface = f.surface;
                    }
                    continue;
                }
            }
        }
        // Any other face (caps, or triangulated cylinder sides): splice split edges cleanly.
        let mut new_verts: SmallVec<[usize; 4]> = SmallVec::with_capacity(f.verts.len());
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if let Some(chain) = get_chain(u, v) {
                for &vid in &chain[..chain.len() - 1] {
                    new_verts.push(vid);
                }
            } else {
                new_verts.push(u);
            }
        }
        let fi = out.add_face_with_tags(new_verts, f.op_id, Some(f.lineage), &f.tags);
        out.faces[fi].mat_id = f.mat_id;
        out.faces[fi].surface = f.surface;
    }

    Some(out)
}

/// Safety net against a boolean that silently returns operand A untouched (or nothing) although
/// the geometry contradicts it. Only runs when the result looks unchanged or empty, so it is
/// free otherwise.
fn silent_noop_reason(a: &PolyMesh, b: &PolyMesh, op: BoolOp, res: &PolyMesh) -> Option<String> {
    if a.faces.is_empty() || b.faces.is_empty() {
        return None;
    }
    if res.faces.is_empty() {
        return match op {
            // Everything removed: wrong if some of A lies measurably outside B.
            BoolOp::Difference => surface_sample_decisive(b, a, false).map(|_| {
                "cut: removed the whole part although it extends outside the cutter (boolean failed; rescale or split the operation)".to_string()
            }),
            BoolOp::Intersect => surface_sample_decisive(a, b, true).map(|ratio| {
                format!("intersect: returned nothing although the operands overlap (size ratio {ratio:.1e} is beyond what the boolean tolerance resolves; rescale or split the operation)")
            }),
            BoolOp::Union => None,
        };
    }
    let unchanged = !matches!(op, BoolOp::Intersect)
        && res.verts.len() == a.verts.len()
        && res.faces.len() <= a.faces.len().max(1) * 2
        && {
            let (va, vr) = (a.signed_volume(), res.signed_volume());
            (va - vr).abs() <= 1e-12 * va.abs()
        };
    if !unchanged {
        return None;
    }
    // For cut the evidence is a point of B well inside A; for union, well outside A.
    let want_inside = matches!(op, BoolOp::Difference);
    let ratio = surface_sample_decisive(a, b, want_inside)?;
    let (name, what) = if want_inside {
        ("cut", "removed no material although the cutter penetrates the part")
    } else {
        ("add", "added nothing although the tool extends outside the part")
    };
    let pair_hint = diagnose_boolean_pair(a, b, op)
        .map(|h| format!("; {h}"))
        .unwrap_or_default();
    Some(format!(
        "{name}: {what} (part/tool size ratio {ratio:.1e} is beyond what the boolean tolerance resolves; rescale or split the operation){pair_hint}"
    ))
}

/// Detect coplanar/grazing axis-aligned bounding planes between two boolean operands and return a concrete edit hint.
pub fn diagnose_boolean_pair(a: &PolyMesh, b: &PolyMesh, op: BoolOp) -> Option<String> {
    let (bb_a, bb_b) = (a.aabb(), b.aabb());
    if !bb_a.is_valid() || !bb_b.is_valid() {
        return None;
    }
    let ext = bb_a.max.max(bb_b.max) - bb_a.min.min(bb_b.min);
    let scale = ext.x.max(ext.y).max(ext.z).max(1e-9);
    let tol = 1e-4 * scale;
    let delta = (0.02 * scale).clamp(1e-3, 1.0);
    let axes = ['x', 'y', 'z'];
    let a_min = [bb_a.min.x, bb_a.min.y, bb_a.min.z];
    let a_max = [bb_a.max.x, bb_a.max.y, bb_a.max.z];
    let b_min = [bb_b.min.x, bb_b.min.y, bb_b.min.z];
    let b_max = [bb_b.max.x, bb_b.max.y, bb_b.max.z];
    let mut hits: Vec<String> = Vec::new();
    for k in 0..3 {
        let ax = axes[k];
        if (a_min[k] - b_min[k]).abs() <= tol {
            hits.push(format!("{ax}={:.3} (min)", a_min[k]));
        }
        if (a_max[k] - b_max[k]).abs() <= tol {
            hits.push(format!("{ax}={:.3} (max)", a_max[k]));
        }
        if (a_max[k] - b_min[k]).abs() <= tol {
            hits.push(format!("{ax}={:.3} (tangent)", a_max[k]));
        }
        if (a_min[k] - b_max[k]).abs() <= tol {
            hits.push(format!("{ax}={:.3} (tangent)", a_min[k]));
        }
    }
    if hits.is_empty() {
        return None;
    }
    let action = match op {
        BoolOp::Difference => format!("extend cutter past coplanar face by +{delta:.3}"),
        BoolOp::Union => format!("increase overlap past tangent/coplanar face by +{delta:.3}"),
        BoolOp::Intersect => format!("widen overlap past coplanar face by +{delta:.3}"),
    };
    Some(format!("coplanar/grazing face at {}; {action}", hits.join(", ")))
}

/// Every half-edge as `(low vertex, high vertex, direction, imported face)`, grouped by edge.
/// Only used to describe failures.
fn sorted_half_edges(mesh: &PolyMesh) -> Vec<(u32, u32, i8, bool)> {
    let mut half_edges = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        let imported = f.has_tag("imported");
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v || u >= mesh.verts.len() || v >= mesh.verts.len() {
                continue;
            }
            if u < v {
                half_edges.push((u as u32, v as u32, 1, imported));
            } else {
                half_edges.push((v as u32, u as u32, -1, imported));
            }
        }
    }
    half_edges.sort_unstable_by_key(|&(u, v, _, _)| (u, v));
    half_edges
}

/// Pinpoint offending boundary, non-manifold, or flipped-winding edges on a failed mesh with a centroid and fix hint.
/// Only called on error paths (zero overhead on valid builds).
pub fn diagnose_bad_edges(mesh: &PolyMesh) -> Option<String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return None;
    }
    let half_edges = sorted_half_edges(mesh);
    if half_edges.is_empty() {
        return None;
    }

    let mut sum = Vec3::ZERO;
    let mut bad_bb = Aabb::empty();
    let mut bad_count = 0usize;
    // Only suggest a file repair if every face at the bad edges came from an import.
    let mut imported_edges = true;
    let mut max_incident = 0;
    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let (u, v, _, _) = half_edges[i];
        let mut j = i + 1;
        let mut dir_sum: i32 = half_edges[i].2 as i32;
        while j < m && half_edges[j].0 == u && half_edges[j].1 == v {
            dir_sum += half_edges[j].2 as i32;
            j += 1;
        }
        let count = j - i;
        if count != 2 || dir_sum != 0 {
            imported_edges &= half_edges[i..j].iter().all(|edge| edge.3);
            max_incident = max_incident.max(count);
            let pu = mesh.verts[u as usize];
            let pv = mesh.verts[v as usize];
            if pu.is_finite() && pv.is_finite() {
                sum += (pu + pv) * 0.5;
                bad_bb.include(pu);
                bad_bb.include(pv);
                bad_count += 1;
            }
        }
        i = j;
    }
    if bad_count == 0 || !bad_bb.is_valid() {
        return None;
    }
    let centroid = sum * (1.0 / bad_count as f64);
    let span = bad_bb.size();
    let mesh_ext = mesh.aabb().size();
    let scale = mesh_ext.x.max(mesh_ext.y).max(mesh_ext.z).max(1e-9);
    let plane_tol = 1e-4 * scale;
    let delta = (0.02 * scale).clamp(1e-3, 1.0);

    let plane = if span.z <= plane_tol && (span.x > plane_tol || span.y > plane_tol) {
        Some(('z', centroid.z))
    } else if span.x <= plane_tol && (span.y > plane_tol || span.z > plane_tol) {
        Some(('x', centroid.x))
    } else if span.y <= plane_tol && (span.x > plane_tol || span.z > plane_tol) {
        Some(('y', centroid.y))
    } else {
        None
    };
    let at = format!("at ({:.3}, {:.3}, {:.3}) [{bad_count} bad edges", centroid.x, centroid.y, centroid.z);
    if imported_edges {
        let hint = match max_incident {
            1 => "The imported surface is open. Use | repair() to cap holes or | solidify(t) to give it thickness",
            2 => "Check face winding in the imported mesh or run | repair() to unify orientation",
            _ => "Run | repair() to prune non-manifold edges shared by more than two faces",
        };
        return Some(match plane {
            Some((axis, coord)) => format!("{at}, coplanar at {axis}={coord:.3}]. {hint}"),
            None => format!("{at}, span=[{:.3},{:.3},{:.3}]]. {hint}", span.x, span.y, span.z),
        });
    }
    Some(match plane {
        Some((a, c)) => format!("{at}, coplanar at {a}={c:.3}; extend cutter/overlap past {a}={c:.3} by +{delta:.3}]"),
        None => format!(
            "{at}, span=[{:.3},{:.3},{:.3}]]; extend cutter/overlap by +{delta:.3} or nudge seam slightly",
            span.x, span.y, span.z
        ),
    })
}

/// Looks for a surface sample of `probe` (vertices and face centroids) that is decisively inside
/// (`want_inside`) or outside `container`: on the wanted side and at least 0.1% of the probe's
/// thinnest dimension away from the container's surface, so touching or coincident surfaces
/// never count. Returns the container/probe size ratio when such a sample exists.
fn surface_sample_decisive(container: &PolyMesh, probe: &PolyMesh, want_inside: bool) -> Option<f64> {
    let (bb_c, bb_p) = (container.aabb(), probe.aabb());
    if !bb_c.is_valid() || !bb_p.is_valid() || probe.signed_volume().abs() <= 0.0 || container.signed_volume().abs() <= 0.0 {
        return None;
    }
    let sp = bb_p.size();
    let p_max = sp.x.max(sp.y).max(sp.z);
    if !p_max.is_finite() || p_max <= 0.0 {
        return None;
    }
    let mut p_min = p_max;
    for d in [sp.x, sp.y, sp.z] {
        if d > p_max * 1e-12 && d < p_min {
            p_min = d;
        }
    }
    // Work in probe-sized coordinates so the ray tolerances are small against the probe.
    let c = bb_p.center();
    let inv = 1.0 / p_min;
    let to_local = |p: Vec3| (p - c) * inv;
    let mut tris: Vec<Tri> = Vec::with_capacity(container.faces.len() * 2);
    for fi in 0..container.faces.len() {
        for [i, j, k] in container.triangulate_face(fi) {
            if let Some(t) = Tri::from_verts(
                to_local(container.verts[i]),
                to_local(container.verts[j]),
                to_local(container.verts[k]),
            ) {
                tris.push(t);
            }
        }
    }
    let bvh = TriBvh::build(&tris);
    let delta = 1e-3;
    let mut near: Vec<u32> = Vec::new();
    let v_stride = (probe.verts.len() / 48).max(1);
    let f_stride = (probe.faces.len() / 48).max(1);
    let samples = probe
        .verts
        .iter()
        .step_by(v_stride)
        .copied()
        .chain((0..probe.faces.len()).step_by(f_stride).map(|fi| probe.face_centroid(fi)));
    for p in samples {
        if !p.is_finite() {
            continue;
        }
        let q = to_local(p);
        if bvh.point_inside(&tris, q) != want_inside {
            continue;
        }
        bvh.query_aabb(&Aabb { min: q, max: q }, delta, &mut near);
        let clear = near.iter().all(|&ti| {
            let t = &tris[ti as usize];
            (crate::spatial::closest_pt_on_tri(q, t.v[0], t.v[1], t.v[2]) - q).len_sq() > delta * delta
        });
        if clear {
            let sc = bb_c.size();
            return Some(sc.x.max(sc.y).max(sc.z) / p_min);
        }
    }
    None
}

fn boolean_op_unchecked(
    a: &PolyMesh,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
    arrangement: bool,
) -> Result<(PolyMesh, Provenance), String> {
    let (res, prov, _) =
        boolean_op_unchecked_core(OperandA::Borrowed(a), b, op, b_name, op_id, arrangement)?;
    Ok((res, prov))
}

// A shared face, edge or vertex has zero volume. Use strict comparisons here
// so even a very thin positive overlap still reaches the splitter.
fn bounds_share_volume(a: &Aabb, b: &Aabb) -> bool {
    let lo = a.min.max(b.min);
    let hi = a.max.min(b.max);
    lo.x < hi.x && lo.y < hi.y && lo.z < hi.z
}

/// Rotation-invariant effective wall/sheet thickness `2 * |vol| / surface_area`.
/// For a plate or tilted thin sheet of thickness `t` this equals `t`; for a cube or sphere of
/// diameter `d` it equals `d / 3` (well inside `BOOL_FEATURE_RATIO`).
fn mesh_effective_thickness(mesh: &PolyMesh) -> Option<f64> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return None;
    }
    let o = mesh.verts[0];
    let mut vol6 = 0.0_f64;
    let mut area2 = 0.0_f64;
    for f in &mesh.faces {
        let fv = &f.verts;
        if fv.len() < 3 {
            continue;
        }
        let a = mesh.verts[fv[0]] - o;
        for i in 1..(fv.len() - 1) {
            let b = mesh.verts[fv[i]] - o;
            let c = mesh.verts[fv[i + 1]] - o;
            area2 += (b - a).cross(c - a).len();
            vol6 += a.dot(b.cross(c));
        }
    }
    if !area2.is_finite() || area2 <= 1e-30 || !vol6.is_finite() {
        return None;
    }
    let t = (2.0 / 3.0) * vol6.abs() / area2;
    (t > 0.0 && t.is_finite()).then_some(t)
}

fn boolean_op_unchecked_core(
    a_op: OperandA<'_>,
    b: &PolyMesh,
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
    arrangement: bool,
) -> Result<(PolyMesh, Provenance, Option<SavedSplice>), String> {
    let op_id = {
        let a = a_op.as_ref();
        if a.faces.is_empty() {
            op_id
        } else {
            let max_a = a.faces.iter().map(|f| f.op_id).max().unwrap_or(0);
            op_id.max(max_a.saturating_add(1))
        }
    };
    let (bb_a, a_valid) = {
        let a = a_op.as_ref();
        let bb = a.aabb();
        (bb, bb.is_valid())
    };
    let bb_b = b.aabb();
    if !a_valid || !bb_b.is_valid() {
        return Ok((
            match op {
                BoolOp::Union => {
                    if a_valid {
                        match a_op {
                            OperandA::Borrowed(a) => a.clone(),
                            OperandA::Owned(a) => a.clone(),
                        }
                    } else {
                        b.clone()
                    }
                }
                BoolOp::Difference => match a_op {
                    OperandA::Borrowed(a) => a.clone(),
                    OperandA::Owned(a) => a.clone(),
                },
                BoolOp::Intersect => PolyMesh::new(),
            },
            Provenance::default(),
            None,
        ));
    }

    let cmin = bb_a.min.min(bb_b.min);
    let cmax = bb_a.max.max(bb_b.max);
    let center = (cmin + cmax) * 0.5;
    let ext = cmax - cmin;
    let scale = ext.x.max(ext.y).max(ext.z).max(1e-9);
    let rel_eps = 1e-5 * scale;

    // Unions still need to merge coincident faces.
    if !bb_a.overlaps(&bb_b, rel_eps)
        || (op != BoolOp::Union && !bounds_share_volume(&bb_a, &bb_b))
    {
        return Ok((
            match op {
                BoolOp::Union => {
                    let mut out = a_op.as_ref().clone();
                    let start_f = out.faces.len();
                    out.append_mesh(b);
                    for f in &mut out.faces[start_f..] {
                        f.op_id = op_id;
                    }
                    out
                }
                BoolOp::Difference => a_op.as_ref().clone(),
                BoolOp::Intersect => PolyMesh::new(),
            },
            Provenance::default(),
            None,
        ));
    }

    if let Some(result) = boxes::combine(a_op.as_ref(), b, [bb_a, bb_b], op, b_name, op_id) {
        return Ok((result, Provenance::default(), None));
    }
    if let Some(result) =
        boxes::single_plane_slab_cut(a_op.as_ref(), b, [bb_a, bb_b], op, b_name, op_id)
    {
        return Ok((result, Provenance::default(), None));
    }

    // The kernel's weld/coplanarity tolerances are absolute in normalized space, so they must
    // be small against the smallest operand feature, not against the combined extent: a 2 mm
    // cutter in a 10 m part normalized to the part would fall below them and be dropped whole.
    // When the extents are far apart, normalize to the thinnest operand dimension instead.
    let feature = {
        let floor = scale * 1e-12;
        let mut f = scale;
        for bb in [&bb_a, &bb_b] {
            let s = bb.size();
            for d in [s.x, s.y, s.z] {
                if d > floor && d < f {
                    f = d;
                }
            }
        }
        // Tilted thin sheets and shells can have large axis-aligned AABB extents even when their
        // physical thickness is tiny (#832). Include rotation-invariant `2 * |vol| / area`.
        for m in [a_op.as_ref(), b] {
            if m.faces.len() <= 4096 {
                if let Some(t) = mesh_effective_thickness(m) {
                    if t > floor && t < f {
                        f = t;
                    }
                }
            }
        }
        f
    };
    let extreme_ratio = scale > BOOL_FEATURE_RATIO * feature;
    let scale = if extreme_ratio {
        (feature * BOOL_FEATURE_RATIO).max(scale / BOOL_MAX_NORM_EXTENT)
    } else {
        scale
    };
    // Normalize operands around their combined AABB center whenever the geometry is far from unit
    // scale, far from the origin, or has an extreme part/tool feature ratio. Only tool `b` is
    // cloned up front: `LocalPatch` maps `a`'s selected vertices on demand without cloning `a`.
    let needs_norm = !(0.25..=8.0).contains(&scale) || center.len() > 1e3 || extreme_ratio;
    let inv_scale = 1.0 / scale;
    let nf_frame = if needs_norm {
        NormFrame {
            center,
            scale,
            inv_scale,
            active: true,
        }
    } else {
        NormFrame::IDENTITY
    };
    let bn_buf;
    let b_ref: &PolyMesh = if needs_norm {
        let mut bn = b.clone();
        for v in &mut bn.verts {
            *v = (*v - center) * inv_scale;
        }
        bn_buf = bn;
        &bn_buf
    } else {
        b
    };

    let unnormalize = |mut m: PolyMesh| -> PolyMesh {
        if needs_norm {
            for v in &mut m.verts {
                *v = *v * scale + center;
            }
        }
        m
    };

    let tag_str = b_name.map(|n| format!("bool:{n}"));

    // Output-sensitive fast path: rebuild only the faces of A near B and splice them back onto
    // the untouched rest (see `LocalPatch`). Intersect keeps nothing of A outside B, so it gains
    // little. Order of attempts: localized exact, global exact (when a localized failure could
    // depend on the patch boundary), then the same deterministic tool nudges localized and finally
    // global, so an exact result is always preferred.
    let to_world = |p: Vec3| nf_frame.to_world(p);
    let norm = needs_norm.then_some((scale, center));
    let try_local = !matches!(op, BoolOp::Intersect);

    #[derive(Clone, Copy)]
    enum LocalFail {
        CannotLocalize,
        BoundaryIssue,
        InteriorGrazing,
    }

    let local_step =
        |a_ref: &PolyMesh, tool: &PolyMesh, wide: bool, arr: bool| -> Result<(LocalPatch, PreparedSplice), LocalFail> {
            let Some(lp) = LocalPatch::select(a_ref, tool, &nf_frame, wide) else {
                return Err(LocalFail::CannotLocalize);
            };
            let mut prep = PreparedCsgA::with_faces(a_ref, tool, &nf_frame, Some(&lp));
            prep.arrangement = arr;
            let (m, bad) = prep.run(tool, op, tag_str.as_deref(), op_id);
            if prep
                .bvh_a
                .needed_fallback
                .load(std::sync::atomic::Ordering::Relaxed)
            {
                return Err(LocalFail::BoundaryIssue);
            }
            if bad != 0 {
                if bad_edges_near_frozen(&m, &prep.frozen) {
                    return Err(LocalFail::BoundaryIssue);
                }
                return Err(LocalFail::InteriorGrazing);
            }
            match lp.prepare_splice(a_ref, m, to_world) {
                Some(ps) => Ok((lp, ps)),
                None => Err(LocalFail::BoundaryIssue),
            }
        };

    let local_attempt =
        |a_ref: &PolyMesh, tool: &PolyMesh| -> Result<(LocalPatch, PreparedSplice), LocalFail> {
            let first = local_step(a_ref, tool, false, arrangement);
            match first {
                Ok(_) | Err(LocalFail::CannotLocalize) => first,
                Err(LocalFail::BoundaryIssue) => match local_step(a_ref, tool, true, arrangement) {
                    Ok(res) => Ok(res),
                    Err(LocalFail::InteriorGrazing) if arrangement => {
                        local_step(a_ref, tool, true, false)
                    }
                    other => other,
                },
                Err(LocalFail::InteriorGrazing) => {
                    if arrangement {
                        match local_step(a_ref, tool, false, false) {
                            Ok(res) => Ok(res),
                            Err(LocalFail::BoundaryIssue) => local_step(a_ref, tool, true, false),
                            other => other,
                        }
                    } else {
                        Err(LocalFail::InteriorGrazing)
                    }
                }
            }
        };

    let mut skip_global_exact = false;
    if try_local {
        let exact_local = local_attempt(a_op.as_ref(), b_ref);
        match exact_local {
            Ok((lp, ps)) => {
                let kept = lp.keep.len();
                return Ok(match a_op {
                    OperandA::Owned(a_mut) => {
                        let (r, old_sigs, saved) = lp.finish_splice_owned(a_mut, ps, op_id);
                        (
                            r,
                            Provenance {
                                kept_prefix: kept,
                                rebuilt_from: lp.patch,
                                old_sigs: Some(old_sigs),
                                proof: Proof::GivenA,
                                nudge: None,
                            },
                            Some(saved),
                        )
                    }
                    OperandA::Borrowed(a_ref) => {
                        let r = lp.finish_splice_borrowed(a_ref, ps, op_id);
                        (
                            r,
                            Provenance {
                                kept_prefix: kept,
                                rebuilt_from: lp.patch,
                                old_sigs: None,
                                proof: Proof::GivenA,
                                nudge: None,
                            },
                            None,
                        )
                    }
                });
            }
            Err(LocalFail::InteriorGrazing) => {
                // Both `arrangement=true` and `arrangement=false` failed strictly inside the patch
                // far from any frozen seam vertex, with complete parity-ray coverage: global_exact
                // would subdivide the exact same interior triangles and hit the same grazing seam.
                skip_global_exact = true;
            }
            Err(LocalFail::CannotLocalize | LocalFail::BoundaryIssue) => {}
        }
    }

    let a = a_op.as_ref();
    let make_global_prep = |arr: bool| -> PreparedCsgA<'_> {
        let mut p = PreparedCsgA::with_faces(a, b_ref, &nf_frame, None);
        p.arrangement = arr;
        p
    };

    let mut prep_a_opt: Option<PreparedCsgA<'_>> = None;
    let (mut res, mut bad0) = if skip_global_exact {
        (PolyMesh::new(), usize::MAX)
    } else {
        let mut prep_a = make_global_prep(arrangement);
        let global_exact = |prep_a: &mut PreparedCsgA, tool: &PolyMesh| {
            let (res, mut bad) = prep_a.run(tool, op, tag_str.as_deref(), op_id);
            if bad == 0 && !res.faces.is_empty() {
                // Edge counts miss pinched (bow-tie) vertices; those deserve the retries too.
                bad = pinched_vertex_count(&res, None);
            }
            (res, bad)
        };
        let (mut r, mut b0) = global_exact(&mut prep_a, b_ref);
        if b0 != 0 && arrangement {
            // The exact split hands what it cannot prove to the plane splitter triangle by
            // triangle; where the two meet badly, plane-split everything (and keep doing so for
            // the global retries below).
            prep_a.arrangement = false;
            (r, b0) = global_exact(&mut prep_a, b_ref);
        }
        // A mesh edge can graze a box face's internal diagonal (#455, #805).
        // Retry with opposite box diagonals before perturbation moves the requested cut planes.
        if b0 != 0 && matches!(op, BoolOp::Intersect | BoolOp::Difference) {
            if let Some(alt) = boxes::alternate_diagonals(b_ref) {
                for use_arr in [arrangement, false] {
                    prep_a.arrangement = use_arr;
                    let (candidate, bad) = global_exact(&mut prep_a, &alt);
                    if bad == 0 && !candidate.faces.is_empty() {
                        r = candidate;
                        b0 = 0;
                        break;
                    }
                    if !arrangement {
                        break;
                    }
                }
                prep_a.arrangement = false;
            }
        }
        if b0 == 0 && !r.faces.is_empty() {
            return Ok((
                unnormalize(r),
                Provenance {
                    proof: Proof::Whole,
                    ..Default::default()
                },
                None,
            ));
        }
        // A clean empty result is a real answer for cut/intersect (the tool swallows the part, or the
        // operands only touch). Perturbing the tool here would leave a zero-thickness skin behind.
        // `silent_noop_reason` separately rejects an empty result that the geometry contradicts.
        if b0 == 0 && r.faces.is_empty() && !matches!(op, BoolOp::Union) {
            return Ok((r, Provenance::default(), None));
        }
        prep_a_opt = Some(prep_a);
        (r, b0)
    };
    let _ = (&mut res, &mut bad0);

    // Deterministic perturbation retry on grazing curved seams (only reached when exact pass has bad/unoriented edges).
    // On a union whose operands touch, a nudge away from a flush face can detach the tool into a
    // separate shell; prefer a nudge that merges at least one shell, keeping a detached clean
    // result only as fallback if every nudge detaches.
    let union_detached_limit = matches!(op, BoolOp::Union)
        .then(|| connected_face_groups(a).len() + connected_face_groups(b).len());
    let is_detached_union = |m: &PolyMesh| {
        union_detached_limit.is_some_and(|lim| connected_face_groups(m).len() >= lim)
    };
    let mut detached_fallback: Option<(PolyMesh, Provenance)> = None;
    let reporting = TOOL_NUDGES.with(|n| n.borrow().is_some());
    // Compute exact failing-edge centroid & coplanar fix hint lazily ONLY if reporting is active.
    let failure_diag = if reporting {
        extract_boolean_failure_hint(a, b, op, (!res.faces.is_empty()).then_some(&res), norm)
    } else {
        BooleanFailureHint::default()
    };
    let nudge = |bp: &PolyMesh, k, kind| {
        reporting.then(|| {
            ToolNudge::with_diag(b_ref, bp, norm, op_id, k, kind, Some(op), failure_diag)
        })
    };
    let mut bp = b_ref.clone();
    if try_local {
        for k in 0..TOOL_PERTURBATIONS.len() {
            perturb_tool(b_ref, k, &mut bp, norm);
            if let Ok((lp, ps)) = local_attempt(a, &bp) {
                let kept = lp.keep.len();
                let r = lp.finish_splice_borrowed(a, ps, op_id);
                let mut prov = Provenance {
                    kept_prefix: kept,
                    rebuilt_from: lp.patch,
                    old_sigs: None,
                    proof: Proof::GivenA,
                    nudge: None,
                };
                if is_detached_union(&r) {
                    prov.nudge = nudge(&bp, k, ToolNudgeKind::Detached);
                    detached_fallback.get_or_insert((r, prov));
                    continue;
                }
                prov.nudge = nudge(&bp, k, ToolNudgeKind::Localized);
                return Ok((r, prov, None));
            }
        }
    }
    let prep_a = match prep_a_opt {
        Some(ref mut p) => p,
        None => prep_a_opt.insert(make_global_prep(false)),
    };
    let mut best = res;
    let mut best_bad = bad0;
    let mut best_moved: Option<ToolNudge> = None;
    for k in 0..TOOL_PERTURBATIONS.len() {
        perturb_tool(b_ref, k, &mut bp, norm);
        let (cand, mut bad) = prep_a.run(&bp, op, tag_str.as_deref(), op_id);
        if bad == 0 && !cand.faces.is_empty() {
            bad = pinched_vertex_count(&cand, None);
        }
        if bad == 0 && !cand.faces.is_empty() {
            // The tool was nudged by up to ~1e-4 of its size. A cut/intersect result no thicker
            // than that nudge is the nudge itself (coincident or merely touching operands), not
            // geometry: the true result is empty.
            if !matches!(op, BoolOp::Union) {
                let area: f64 = (0..cand.faces.len()).map(|fi| cand.face_area(fi)).sum();
                let bs = bp.aabb().size();
                let b_ext = bs.x.max(bs.y).max(bs.z);
                let thickness = 2.0 * cand.signed_volume().abs() / area.max(1e-300);
                if thickness < 5e-4 * b_ext + 1e-4 {
                    let prov = Provenance {
                        nudge: nudge(&bp, k, ToolNudgeKind::ThinResultSuppressed),
                        ..Default::default()
                    };
                    return Ok((PolyMesh::new(), prov, None));
                }
            }
            let out = unnormalize(cand);
            let mut prov = Provenance {
                proof: Proof::Whole,
                ..Default::default()
            };
            if is_detached_union(&out) {
                prov.nudge = nudge(&bp, k, ToolNudgeKind::Detached);
                detached_fallback.get_or_insert((out, prov));
                continue;
            }
            prov.nudge = nudge(&bp, k, ToolNudgeKind::Global);
            return Ok((out, prov, None));
        }
        if bad < best_bad {
            best_bad = bad;
            best = cand;
            best_moved = nudge(&bp, k, ToolNudgeKind::BestEffort);
        }
    }
    if let Some((out, prov)) = detached_fallback {
        return Ok((out, prov, None));
    }
    let prov = Provenance {
        nudge: best_moved,
        ..Default::default()
    };
    Ok((unnormalize(best), prov, None))
}

/// True when any bad or unoriented non-seam edge of `mesh` lies near a frozen seam vertex (`<= 5e-4`),
/// meaning the frozen patch boundary could have constrained cleanup around that edge.
fn bad_edges_near_frozen(mesh: &PolyMesh, fz: &Frozen) -> bool {
    if fz.keys.is_empty() || mesh.faces.is_empty() {
        return true;
    }
    let fmask = fz.mask(&mesh.verts);
    let mut half_edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    for f in &mesh.faces {
        let n = f.verts.len();
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u == v {
                continue;
            }
            if u < v {
                half_edges.push(((u as u64) << 33) | ((v as u64) << 1));
            } else {
                half_edges.push(((v as u64) << 33) | ((u as u64) << 1) | 1);
            }
        }
    }
    sort_by_vertex(&mut half_edges, |&key| (key >> 33) as usize);
    let frozen_pts: Vec<Vec3> = fz
        .keys
        .iter()
        .map(|&k| {
            Vec3::new(
                f64::from_bits(k[0]),
                f64::from_bits(k[1]),
                f64::from_bits(k[2]),
            )
        })
        .collect();
    let near_sq = (5e-4_f64).powi(2);
    let near_frozen = |vi: usize| -> bool {
        if is_frozen(&fmask, vi) {
            return true;
        }
        let p = mesh.verts[vi];
        frozen_pts.iter().any(|&fp| (p - fp).len_sq() <= near_sq)
    };
    let mut i = 0;
    let m = half_edges.len();
    while i < m {
        let ek = half_edges[i] >> 1;
        let mut j = i + 1;
        while j < m && (half_edges[j] >> 1) == ek {
            j += 1;
        }
        if (j - i) == 1 && fz.seam_edge(&fmask, &mesh.verts, ek) {
            i = j;
            continue;
        }
        if (j - i) != 2 || (half_edges[i] ^ half_edges[i + 1]) != 1 {
            let u = (ek >> 32) as usize;
            let v = (ek & 0xFFFF_FFFF) as usize;
            if near_frozen(u) || near_frozen(v) {
                return true;
            }
        }
        i = j;
    }
    false
}

/// Stable machine-readable warning/error marker. This describes operand perturbation, not a
/// certificate or bound on the Boolean output's geometric error.
pub const BOOLEAN_APPROXIMATE_CODE: &str = "SCULTA_BOOLEAN_APPROXIMATE";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolNudgeKind {
    Localized,
    Global,
    Detached,
    BestEffort,
    ThinResultSuppressed,
}

impl ToolNudgeKind {
    /// Whether the returned geometry came from a perturbed tool. `ThinResultSuppressed` returns
    /// no geometry at all (the sliver the nudge produced is discarded and the true result is
    /// taken to be empty), so it is reported but does not make a result approximate.
    pub fn perturbs_result(self) -> bool {
        !matches!(self, Self::ThinResultSuppressed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToolNudge {
    pub op_id: u32,
    pub attempt: usize,
    pub kind: ToolNudgeKind,
    /// Largest measured working-space tool vertex displacement converted to model units.
    /// None means the measurement was nonfinite or otherwise unavailable.
    pub displacement: Option<f64>,
    /// Approximate model-space centroid `(x, y, z)` of the failing/grazing seam before perturbation.
    pub failure_centroid: Option<[f64; 3]>,
    /// Detected coplanar axis & model-space coordinate (e.g. `('z', 0.2)`) when operands share a plane.
    pub coplanar_plane: Option<(char, f64)>,
    /// Recommended cutter extension or overlap increase in model units to clear the grazing seam.
    pub suggested_delta: Option<f64>,
    /// Boolean operation kind that triggered the perturbation retry.
    pub op: Option<BoolOp>,
}

#[derive(Clone, Copy, Default)]
struct BooleanFailureHint {
    centroid: Option<[f64; 3]>,
    plane: Option<(char, f64)>,
    delta: Option<f64>,
}

impl ToolNudge {
    #[expect(clippy::too_many_arguments, reason = "internal constructor packing boolean failure diagnostics into Copy ToolNudge")]
    fn with_diag(
        b: &PolyMesh,
        bp: &PolyMesh,
        norm: Option<(f64, Vec3)>,
        op_id: u32,
        attempt: usize,
        kind: ToolNudgeKind,
        op: Option<BoolOp>,
        diag: BooleanFailureHint,
    ) -> Self {
        let displacement = nudge_distance(b, bp, norm);
        Self {
            op_id,
            attempt,
            kind,
            displacement,
            failure_centroid: diag.centroid,
            coplanar_plane: diag.plane,
            suggested_delta: diag.delta,
            op,
        }
    }
}

/// Extract model-space `(centroid, coplanar_plane, suggested_delta)` for a grazing/coplanar boolean
/// that fell back to perturbation retry. Only called when nudge reporting is active.
fn extract_boolean_failure_hint(
    a: &PolyMesh,
    b: &PolyMesh,
    _op: BoolOp,
    failed_res: Option<&PolyMesh>,
    norm: Option<(f64, Vec3)>,
) -> BooleanFailureHint {
    let to_model = |p: Vec3| -> Vec3 {
        match norm {
            Some((scale, center)) => p * scale + center,
            None => p,
        }
    };
    let (bb_a, bb_b) = (a.aabb(), b.aabb());
    if !bb_a.is_valid() || !bb_b.is_valid() {
        return BooleanFailureHint::default();
    }
    let ext = bb_a.max.max(bb_b.max) - bb_a.min.min(bb_b.min);
    let scale = ext.x.max(ext.y).max(ext.z).max(1e-9);
    let plane_tol = 1e-4 * scale;
    let delta = (0.02 * scale).clamp(1e-3, 1.0);

    // 1. Prefer exact centroid & plane of bad edges from the failed unperturbed pass.
    let mut centroid: Option<Vec3> = None;
    let mut plane: Option<(char, f64)> = None;
    if let Some(mesh) = failed_res {
        let half_edges = sorted_half_edges(mesh);
        let mut sum = Vec3::ZERO;
        let mut bad_bb = Aabb::empty();
        let mut bad_count = 0usize;
        let mut i = 0;
        let m = half_edges.len();
        while i < m {
            let (u, v, _, _) = half_edges[i];
            let mut j = i + 1;
            let mut dir_sum: i32 = half_edges[i].2 as i32;
            while j < m && half_edges[j].0 == u && half_edges[j].1 == v {
                dir_sum += half_edges[j].2 as i32;
                j += 1;
            }
            if j - i != 2 || dir_sum != 0 {
                let pu = to_model(mesh.verts[u as usize]);
                let pv = to_model(mesh.verts[v as usize]);
                if pu.is_finite() && pv.is_finite() {
                    sum += (pu + pv) * 0.5;
                    bad_bb.include(pu);
                    bad_bb.include(pv);
                    bad_count += 1;
                }
            }
            i = j;
        }
        if bad_count > 0 && bad_bb.is_valid() {
            let c = sum * (1.0 / bad_count as f64);
            centroid = Some(c);
            let span = bad_bb.size();
            if span.z <= plane_tol && (span.x > plane_tol || span.y > plane_tol) {
                plane = Some(('z', c.z));
            } else if span.x <= plane_tol && (span.y > plane_tol || span.z > plane_tol) {
                plane = Some(('x', c.x));
            } else if span.y <= plane_tol && (span.x > plane_tol || span.z > plane_tol) {
                plane = Some(('y', c.y));
            }
        }
    }

    // 2. Fall back to operand overlap center & coplanar bounding planes (covers localized retries).
    if plane.is_none() {
        let axes = ['x', 'y', 'z'];
        let a_min = [bb_a.min.x, bb_a.min.y, bb_a.min.z];
        let a_max = [bb_a.max.x, bb_a.max.y, bb_a.max.z];
        let b_min = [bb_b.min.x, bb_b.min.y, bb_b.min.z];
        let b_max = [bb_b.max.x, bb_b.max.y, bb_b.max.z];
        for k in 0..3 {
            if (a_min[k] - b_min[k]).abs() <= plane_tol || (a_min[k] - b_max[k]).abs() <= plane_tol {
                plane = Some((axes[k], a_min[k]));
                break;
            }
            if (a_max[k] - b_max[k]).abs() <= plane_tol || (a_max[k] - b_min[k]).abs() <= plane_tol {
                plane = Some((axes[k], a_max[k]));
                break;
            }
        }
    }
    if centroid.is_none() {
        let ov_min = bb_a.min.max(bb_b.min);
        let ov_max = bb_a.max.min(bb_b.max);
        let c = Vec3::new(
            0.5 * (ov_min.x.min(ov_max.x) + ov_min.x.max(ov_max.x)),
            0.5 * (ov_min.y.min(ov_max.y) + ov_min.y.max(ov_max.y)),
            0.5 * (ov_min.z.min(ov_max.z) + ov_min.z.max(ov_max.z)),
        );
        if c.is_finite() {
            centroid = Some(c);
        }
    }
    BooleanFailureHint {
        centroid: centroid.map(|c| [c.x, c.y, c.z]),
        plane,
        delta: Some(delta),
    }
}

thread_local! {
    static TOOL_NUDGES: std::cell::RefCell<Option<Vec<ToolNudge>>> = const { std::cell::RefCell::new(None) };
}

// Restore the parent capture even during unwinding. Do not leave process-lifetime ambient events.
struct NudgeScope(Option<Vec<ToolNudge>>);
impl Drop for NudgeScope {
    fn drop(&mut self) {
        TOOL_NUDGES.with(|n| *n.borrow_mut() = self.0.take());
    }
}

/// Capture accepted Boolean tool perturbations for this call, isolated from the next
/// unrelated caller. Nested calls are isolated: their owner must handle their returned report.
/// A failed operation never publishes a partial report. Do not ignore the returned report.
pub fn with_tool_nudge_report<T, E>(f: impl FnOnce() -> Result<T, E>) -> Result<(T, Vec<ToolNudge>), E> {
    let parent = TOOL_NUDGES.with(|n| n.replace(Some(Vec::new())));
    let scope = NudgeScope(parent);
    let result = f();
    let events = TOOL_NUDGES.with(|n| n.borrow_mut().take().unwrap_or_default());
    drop(scope);
    result.map(|value| (value, events))
}

// A failed batch must discard the events from earlier successful subgroups.
fn report_nudges_in_scope<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let mark = TOOL_NUDGES.with(|n| n.borrow().as_ref().map(Vec::len));
    let result = f();
    if let (Err(_), Some(mark)) = (&result, mark) {
        TOOL_NUDGES.with(|n| {
            if let Some(events) = n.borrow_mut().as_mut() {
                events.truncate(mark);
            }
        });
    }
    result
}

/// Aggregate operand displacement only. Topology/volume/output Hausdorff error are not bounded
/// by this value; multiple operations can compound error. No nearest rounding presented as a bound.
pub fn tool_nudge_warning(events: &[ToolNudge]) -> Option<String> {
    if events.is_empty() {
        return None;
    }
    let d = events.iter().try_fold(0.0_f64, |m, event| {
        event
            .displacement
            .filter(|d| d.is_finite() && *d >= 0.0)
            .map(|d| m.max(d))
    });
    let distance = d.map_or_else(|| "unknown".to_string(), |d| format!("{d:.9e}"));
    let suppressed = events
        .iter()
        .filter(|e| e.kind == ToolNudgeKind::ThinResultSuppressed)
        .count();
    let mut message = format!(
        "{BOOLEAN_APPROXIMATE_CODE}: Boolean used a shifted tool. Maximum measured vertex displacement={distance} model units. Output error can be larger, and contact or topology may change."
    );
    if suppressed > 0 {
        message.push_str(&format!(" (thin-result suppressions={suppressed})"));
    }
    if let Some(ev) = events
        .iter()
        .find(|e| e.kind.perturbs_result() && (e.failure_centroid.is_some() || e.coplanar_plane.is_some()))
    {
        if let Some([x, y, z]) = ev.failure_centroid {
            message.push_str(&format!(" Failing seam near ({x:.3}, {y:.3}, {z:.3})"));
        }
        let delta = ev.suggested_delta.unwrap_or(0.02);
        let action = match ev.op {
            Some(BoolOp::Difference) => "extend cutter past",
            Some(BoolOp::Union) => "increase overlap past",
            Some(BoolOp::Intersect) => "widen overlap past",
            None => "extend cutter/overlap past",
        };
        if let Some((ax, coord)) = ev.coplanar_plane {
            message.push_str(&format!(
                " [coplanar at {ax}={coord:.3}; fix: {action} {ax}={coord:.3} by +{delta:.3}, offset the cutter by a small epsilon, or split it]"
            ));
        } else if ev.failure_centroid.is_some() {
            message.push_str(&format!(
                " [fix: {action} grazing seam by +{delta:.3}, offset the cutter by a small epsilon, or split it]"
            ));
        }
    } else if events.iter().any(|e| e.kind.perturbs_result()) {
        message.push_str(
            " [fix: offset the cutter by a small epsilon, extend the cutter past the body, or split it]",
        );
    }
    Some(message)
}

fn nudge_distance(b: &PolyMesh, bp: &PolyMesh, norm: Option<(f64, Vec3)>) -> Option<f64> {
    if b.verts.len() != bp.verts.len() || b.verts.is_empty() {
        return None;
    }
    let scale = norm.map_or(1.0, |(scale, _)| scale);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    b.verts.iter().zip(&bp.verts).try_fold(0.0_f64, |max, (&u, &v)| {
        let d = v - u;
        let moved = d.x.hypot(d.y).hypot(d.z) * scale;
        moved.is_finite().then_some(max.max(moved))
    })
}

fn record_tool_nudge(event: ToolNudge) {
    TOOL_NUDGES.with(|n| {
        if let Some(events) = n.borrow_mut().as_mut() {
            events.push(event);
        }
    });
}

/// Deterministic `(shift, scale, euler degrees)` nudges of the tool for retrying grazing seams.
const TOOL_PERTURBATIONS: [(Vec3, f64, (f64, f64, f64)); 4] = [
    (Vec3 { x: 1.37e-5, y: -2.11e-5, z: 1.73e-5 }, 1.0 + 1.9e-5, (0.0, 0.0, 0.0)),
    (Vec3 { x: -2.91e-5, y: 1.63e-5, z: -1.49e-5 }, 1.0 - 2.3e-5, (0.0, 0.0, 0.0)),
    (Vec3 { x: 3.13e-5, y: 2.71e-5, z: -2.29e-5 }, 1.0 + 3.7e-5, (0.013, -0.017, 0.011)),
    (Vec3 { x: -4.19e-5, y: -3.53e-5, z: 2.81e-5 }, 1.0 - 4.1e-5, (-0.019, 0.014, -0.016)),
];

/// Write `TOOL_PERTURBATIONS[k]` of working-space tool `b` into `bp` (same topology as `b`).
/// `to_world_scale` / `world_center` describe the working-space normalization, so analytic
/// surfaces (stored in world space) move with the vertices.
fn perturb_tool(b: &PolyMesh, k: usize, bp: &mut PolyMesh, to_world_scale: Option<(f64, Vec3)>) {
    let (shift, sc, (rx, ry, rz)) = TOOL_PERTURBATIONS[k];
    let c = b.aabb().center();
    let rot = if rx != 0.0 || ry != 0.0 || rz != 0.0 {
        Some(Vec3::euler_xyz_deg_matrix(rx, ry, rz))
    } else {
        None
    };
    for (dst, &src) in bp.verts.iter_mut().zip(&b.verts) {
        let mut rel = (src - c) * sc;
        if let Some(ref m) = rot {
            rel = rel.mul_mat3(m);
        }
        *dst = c + rel + shift;
    }
    if !b.surfaces.is_empty() {
        let (w_pivot, w_shift) = match to_world_scale {
            Some((scale, center)) => (c * scale + center, shift * scale),
            None => (c, shift),
        };
        bp.surfaces.clear();
        bp.surfaces.reserve(b.surfaces.len());
        for s in &b.surfaces {
            bp.surfaces.push(s.similarity_transformed(w_pivot, sc, rot.as_ref(), w_shift).unwrap_or(*s));
        }
    }
}

/// Apply a pairwise-disjoint group of tools in one batch, consuming owned `a` so localized splices
/// move kept faces in place and falling back to binary-split sub-batches on any bad seam.
fn apply_disjoint_group_owned(
    a: PolyMesh,
    a_certs: (bool, bool),
    group: &[&PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    if group.is_empty() {
        return Ok((a, a_certs));
    }
    if group.len() == 1 {
        return boolean_op_owned_step(a, a_certs, group[0], op, b_name, op_id, false)
            .map_err(|e| e.1);
    }
    let mut merged = group[0].clone();
    for t in &group[1..] {
        merged.append_mesh(t);
    }
    let a = match boolean_op_owned_step(a, a_certs, &merged, op, b_name, op_id, true) {
        Ok(ok) => return Ok(ok),
        Err(boxed) => boxed.0,
    };
    // Automatic binary-split fallback so multi-hole batches never fail when sequential cuts pass!
    let mid = group.len() / 2;
    let (left, left_certs) =
        apply_disjoint_group_owned(a, a_certs, &group[..mid], op, b_name, op_id)?;
    apply_disjoint_group_owned(left, left_certs, &group[mid..], op, b_name, op_id)
}

/// Batch boolean of `a` with multiple tool meshes.
/// Pairwise-disjoint tools are clustered spatially (up to 4 tools / 256 faces per pass) into
/// compact BVH boolean passes with automatic binary-split fallback on any grazing seam, while
/// overlapping tools run sequentially.
pub fn boolean_batch(
    a: &PolyMesh,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<PolyMesh, String> {
    let (mut res, certs) = boolean_batch_certified(a, None, tools, op, b_name, op_id)?;
    res.add_certificates(certs.0, certs.1);
    Ok(res)
}

/// Like [`boolean_batch`], taking optional pre-verified certificates on `a` and returning
/// `(result, (si_certified, manifold_certified))` without hashing `result` up front.
#[doc(hidden)]
pub fn boolean_batch_certified(
    a: &PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    if tools.is_empty() {
        let certs = known_a_certs.unwrap_or_else(|| a.certificates());
        return Ok((a.clone(), certs));
    }
    if tools.len() == 1 {
        return boolean_op_certified(a, known_a_certs, &tools[0], op, b_name, op_id);
    }
    let certs = known_a_certs.unwrap_or_else(|| a.certificates());
    boolean_batch_owned_certified(a.clone(), Some(certs), tools, op, b_name, op_id)
}

/// Like [`boolean_batch_certified`], consuming uniquely owned `a` so every localized sub-batch
/// moves kept faces in place without cloning `a`.
#[doc(hidden)]
pub fn boolean_batch_owned_certified(
    acc: PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    report_nudges_in_scope(|| boolean_batch_owned_certified_inner(acc, known_a_certs, tools, op, b_name, op_id))
}

fn boolean_batch_owned_certified_inner(
    mut acc: PolyMesh,
    known_a_certs: Option<(bool, bool)>,
    tools: &[PolyMesh],
    op: BoolOp,
    b_name: Option<&str>,
    op_id: u32,
) -> Result<(PolyMesh, (bool, bool)), String> {
    let mut acc_certs = known_a_certs.unwrap_or_else(|| acc.certificates());
    if tools.is_empty() {
        return Ok((acc, acc_certs));
    }
    if tools.len() == 1 {
        return boolean_op_owned_certified(acc, Some(acc_certs), &tools[0], op, b_name, op_id);
    }
    if op == BoolOp::Intersect {
        for t in tools {
            (acc, acc_certs) =
                boolean_op_owned_certified(acc, Some(acc_certs), t, op, b_name, op_id)?;
        }
        return Ok((acc, acc_certs));
    }
    // Partition tools into bounded, spatially compact pairwise-disjoint batches (keeps 4-hole
    // clusters tight for LocalPatch & root-AABB rejection instead of spanning opposite plate edges).
    const MAX_BATCH_TOOLS: usize = 32;
    const MAX_BATCH_FACES: usize = 2048;
    let target_bounds = acc.aabb();
    let target_scale = target_bounds.size().len().max(1e-6);
    let disj_eps = (1e-4_f64).min(1e-4 * target_scale);
    let bbs: Vec<Aabb> = tools.iter().map(|t| t.aabb()).collect();
    let dims: Vec<f64> = bbs.iter().map(|bb| bb.size().len()).collect();
    // Discard tangent cutters before grouping. A merged tool's bounds can
    // overlap the target even when one of its cutters only touches it.
    let mut used: Vec<bool> = bbs.iter()
        .map(|bb| op == BoolOp::Difference && !bounds_share_volume(&target_bounds, bb))
        .collect();
    for i in 0..tools.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group: Vec<&PolyMesh> = vec![&tools[i]];
        let mut group_faces = tools[i].faces.len();
        let mut batch_bbs = vec![bbs[i]];
        let mut group_bb = bbs[i];
        let mut min_tool_dim = dims[i];
        while group.len() < MAX_BATCH_TOOLS {
            let mut best: Option<(usize, Aabb, f64, f64)> = None;
            for j in (i + 1)..tools.len() {
                if used[j] || group_faces + tools[j].faces.len() > MAX_BATCH_FACES {
                    continue;
                }
                if batch_bbs.iter().any(|bb| bb.overlaps(&bbs[j], disj_eps)) {
                    continue;
                }
                let mut next_bb = group_bb;
                next_bb.include(bbs[j].min);
                next_bb.include(bbs[j].max);
                let span_sq = next_bb.size().len_sq();
                let next_min = min_tool_dim.min(dims[j]);
                // Avoid merging tiny tools across a huge span that would defeat extreme_ratio normalization.
                if next_min * next_min < (0.04 * 0.04) * span_sq {
                    continue;
                }
                if best.is_none_or(|(_, _, _, best_sq)| span_sq < best_sq) {
                    best = Some((j, next_bb, next_min, span_sq));
                }
            }
            let Some((j, next_bb, next_min, _)) = best else {
                break;
            };
            group.push(&tools[j]);
            group_faces += tools[j].faces.len();
            batch_bbs.push(bbs[j]);
            group_bb = next_bb;
            min_tool_dim = next_min;
            used[j] = true;
        }
        (acc, acc_certs) = apply_disjoint_group_owned(acc, acc_certs, &group, op, b_name, op_id)?;
    }
    Ok((acc, acc_certs))
}

#[inline]
fn clip_poly_2d_halfplane(
    poly: &[(f64, f64)],
    a: (f64, f64),
    b: (f64, f64),
) -> SmallVec<[(f64, f64); 8]> {
    let mut out: SmallVec<[(f64, f64); 8]> = SmallVec::new();
    let n = poly.len();
    if n == 0 {
        return out;
    }
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let side = |p: (f64, f64)| -> f64 { dx * (p.1 - a.1) - dy * (p.0 - a.0) };
    let mut prev = poly[n - 1];
    let mut prev_s = side(prev);
    for &curr in poly {
        let curr_s = side(curr);
        let prev_in = prev_s >= 0.0;
        let curr_in = curr_s >= 0.0;
        if curr_in {
            if !prev_in {
                let denom = prev_s - curr_s;
                if denom.abs() > 1e-18 {
                    let t = prev_s / denom;
                    out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
                }
            }
            out.push(curr);
        } else if prev_in {
            let denom = prev_s - curr_s;
            if denom.abs() > 1e-18 {
                let t = prev_s / denom;
                out.push((prev.0 + (curr.0 - prev.0) * t, prev.1 + (curr.1 - prev.1) * t));
            }
        }
        prev = curr;
        prev_s = curr_s;
    }
    out
}

fn coplanar_tris_overlap_area(a: &[Vec3; 3], b: &[Vec3; 3], n: Vec3) -> f64 {
    let drop_axis = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        0
    } else if n.y.abs() >= n.z.abs() {
        1
    } else {
        2
    };
    let proj = |p: Vec3| -> (f64, f64) {
        match drop_axis {
            0 => (p.y, p.z),
            1 => (p.z, p.x),
            _ => (p.x, p.y),
        }
    };
    let mut pa = [proj(a[0]), proj(a[1]), proj(a[2])];
    let mut pb = [proj(b[0]), proj(b[1]), proj(b[2])];
    let cross2 = |p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)| -> f64 {
        (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0)
    };
    if cross2(pa[0], pa[1], pa[2]) < 0.0 {
        pa.swap(1, 2);
    }
    if cross2(pb[0], pb[1], pb[2]) < 0.0 {
        pb.swap(1, 2);
    }
    // Separating-edge reject: when one triangle lies wholly in the closed outer half-plane of an
    // edge of the other, the overlap has zero area, which is what clipping would also return
    // (up to round-off far below any caller's area threshold) at several times the cost.
    let outside = |t: &[(f64, f64); 3], o: &[(f64, f64); 3]| {
        (0..3).any(|i| {
            let (e0, e1) = (t[i], t[(i + 1) % 3]);
            o.iter().all(|&q| cross2(e0, e1, q) <= 0.0)
        })
    };
    if outside(&pa, &pb) || outside(&pb, &pa) {
        return 0.0;
    }
    let mut poly: SmallVec<[(f64, f64); 8]> = SmallVec::from_slice(&pa);
    for i in 0..3 {
        poly = clip_poly_2d_halfplane(&poly, pb[i], pb[(i + 1) % 3]);
        if poly.len() < 3 {
            return 0.0;
        }
    }
    let mut area2 = 0.0;
    for i in 0..poly.len() {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % poly.len()];
        area2 += p0.0 * p1.1 - p1.0 * p0.1;
    }
    0.5 * area2.abs()
}

fn tri_plane_overlap_interval(tri: &[Vec3; 3], dists: [f64; 3], line_dir: Vec3, eps: f64) -> Option<(f64, f64)> {
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for k in 0..3 {
        if dists[k].abs() <= eps {
            let t = tri[k].dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
        let kn = (k + 1) % 3;
        if (dists[k] > eps && dists[kn] < -eps) || (dists[k] < -eps && dists[kn] > eps) {
            let frac = dists[k] / (dists[k] - dists[kn]);
            let p = tri[k] + (tri[kn] - tri[k]) * frac;
            let t = p.dot(line_dir);
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
    }
    if count > 0 {
        Some((tmin, tmax))
    } else {
        None
    }
}

fn tris_overlap_3d(a: &Tri, b: &Tri, scale: f64, distinct_solids: bool) -> bool {
    let s = scale.max(1e-9);
    let plane_eps = 1e-7 * s;
    let da = [
        b.normal.dot(a.v[0]) - b.w,
        b.normal.dot(a.v[1]) - b.w,
        b.normal.dot(a.v[2]) - b.w,
    ];
    if (da[0] > plane_eps && da[1] > plane_eps && da[2] > plane_eps)
        || (da[0] < -plane_eps && da[1] < -plane_eps && da[2] < -plane_eps)
    {
        return false;
    }
    let db = [
        a.normal.dot(b.v[0]) - a.w,
        a.normal.dot(b.v[1]) - a.w,
        a.normal.dot(b.v[2]) - a.w,
    ];
    if (db[0] > plane_eps && db[1] > plane_eps && db[2] > plane_eps)
        || (db[0] < -plane_eps && db[1] < -plane_eps && db[2] < -plane_eps)
    {
        return false;
    }
    let line_dir = a.normal.cross(b.normal);
    if line_dir.len_sq() < 1e-6 {
        // Parallel or nearly parallel planes: only count as overlapping if genuinely coplanar
        // and their 2D projections share positive area.
        // The broad phase pads bounds. A real gap between the unpadded
        // triangles rules out contact even when it is below plane_eps.
        if !a.aabb.overlaps(&b.aabb, 0.0) {
            return false;
        }
        if da.iter().any(|d| d.abs() > plane_eps) || db.iter().any(|d| d.abs() > plane_eps) {
            return false;
        }
        let area = coplanar_tris_overlap_area(&a.v, &b.v, a.normal);
        let area_eps = 1e-10 * s * s;
        return area > area_eps;
    }
    // Non-parallel planes: a triangle strictly on one side of the other's plane cannot intersect it.
    if (da[0] > 0.0 && da[1] > 0.0 && da[2] > 0.0)
        || (da[0] < 0.0 && da[1] < 0.0 && da[2] < 0.0)
        || (db[0] > 0.0 && db[1] > 0.0 && db[2] > 0.0)
        || (db[0] < 0.0 && db[1] < 0.0 && db[2] < 0.0)
    {
        return false;
    }
    // An edge can touch the interior of a face without penetrating it. The face then
    // straddles the edge triangle's plane, but the edge triangle lies entirely outside.
    // An inward adjacent triangle (a genuine crossing) still gets tested independently.
    let exact_eps = 1e-12 * s;
    let outside = |ds: &[f64; 3]| ds.iter().all(|&x| x >= -exact_eps) && ds.iter().any(|&x| x > exact_eps);
    if outside(&da) || outside(&db) {
        return false;
    }
    // Neither triangle reaches both sides of the other's plane: they can only meet along their
    // boundaries, e.g. where two solids touch along an edge (#190). Only two distinct positive
    // shells can both occupy the interior wedge. A cavity has reversed winding, so its inner
    // side is material belonging to the surrounding shell. Crossings still use the interval test.
    let straddles = |d: &[f64; 3]| d.iter().any(|&x| x > exact_eps) && d.iter().any(|&x| x < -exact_eps);
    if !straddles(&da) && !straddles(&db) {
        let inner = |d: &[f64; 3]| d.iter().all(|&x| x <= exact_eps) && d.iter().any(|&x| x < -exact_eps);
        if !distinct_solids || !(inner(&da) && inner(&db)) {
            return false;
        }
    }
    let d = line_dir.normalized();
    let Some((ta0, ta1)) = tri_plane_overlap_interval(&a.v, da, d, exact_eps) else {
        return false;
    };
    let Some((tb0, tb1)) = tri_plane_overlap_interval(&b.v, db, d, exact_eps) else {
        return false;
    };
    ta0.max(tb0) < ta1.min(tb1) - plane_eps
}

pub(crate) fn connected_face_groups(mesh: &PolyMesh) -> Vec<Vec<usize>> {
    let n_faces = mesh.faces.len();
    // 1. Sort-based face-edge Union-Find to partition connected shell components
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(n_faces * 4);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let n = f.verts.len();
        let fi32 = fi as u32;
        for i in 0..n {
            let u = f.verts[i];
            let v = f.verts[(i + 1) % n];
            if u != v {
                let (a, b) = if u < v { (u as u32, v as u32) } else { (v as u32, u as u32) };
                edges.push((a, b, fi32));
            }
        }
    }
    edges.sort_unstable_by_key(|&(a, b, _)| ((a as u64) << 32) | (b as u64));

    let mut parent: Vec<u32> = (0..n_faces as u32).collect();
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };
    let mut i = 0;
    let m = edges.len();
    while i < m {
        let (u, v, f0) = edges[i];
        let mut j = i + 1;
        while j < m && edges[j].0 == u && edges[j].1 == v {
            let ra = find(&mut parent, f0);
            let rb = find(&mut parent, edges[j].2);
            if ra != rb {
                parent[rb as usize] = ra;
            }
            j += 1;
        }
        i = j;
    }

    let mut root_to_cid = vec![u32::MAX; n_faces];
    let mut comp_faces: Vec<Vec<usize>> = Vec::new();
    for fi in 0..n_faces {
        let r = find(&mut parent, fi as u32) as usize;
        if root_to_cid[r] == u32::MAX {
            root_to_cid[r] = comp_faces.len() as u32;
            comp_faces.push(Vec::new());
        }
        comp_faces[root_to_cid[r] as usize].push(fi);
    }

    comp_faces
}

/// Fast per-component AABB + BVH inter-shell overlap check for multi-component meshes.
/// Zero cost for single-component meshes; cleanly permits valid negative-volume inner cavities
/// (e.g. closed `shell(..., open_top=false)`) whose triangles do not intersect the outer shell.
pub fn has_overlapping_components(mesh: &PolyMesh) -> bool {
    check_overlapping_components(mesh) == OverlapCheck::Overlap
}

/// Shells of `mesh` that bound a sealed void inside its own material, as
/// `box(4, 4, 4) | cut(box(2, 2, 2))` leaves: inward-facing (negative signed volume) and
/// enclosed by the other shells (their winding number at one of its vertices is about 1).
/// They belong to the body around them, so lint does not count them as floating shells.
pub(crate) fn count_sealed_cavities(mesh: &PolyMesh) -> usize {
    let groups = connected_face_groups(mesh);
    if groups.len() < 2 {
        return 0;
    }
    let shells: Vec<(Vec<[Vec3; 3]>, Aabb)> = groups
        .iter()
        .map(|faces| {
            let mut bounds = Aabb::empty();
            let tris = faces
                .iter()
                .flat_map(|&fi| mesh.triangulate_face(fi))
                .map(|[a, b, c]| {
                    let t = [mesh.verts[a], mesh.verts[b], mesh.verts[c]];
                    t.iter().for_each(|&v| bounds.include(v));
                    t
                })
                .collect();
            (tris, bounds)
        })
        .collect();
    (0..shells.len())
        .filter(|&ci| {
            let Some(&[p, _, _]) = shells[ci].0.first() else {
                return false;
            };
            // Signed volume about one of the shell's own vertices: no far-origin precision loss.
            let vol6: f64 = shells[ci].0.iter().map(|t| (t[0] - p).dot((t[1] - p).cross(t[2] - p))).sum();
            if vol6 >= 0.0 {
                return false;
            }
            // A closed shell has winding number 0 outside its bounds, so only those around `p` count.
            let angle: f64 = shells
                .iter()
                .enumerate()
                .filter(|&(cj, (_, b))| cj != ci && b.overlaps(&Aabb { min: p, max: p }, 0.0))
                .flat_map(|(_, (tris, _))| tris)
                .map(|t| half_solid_angle(t, p))
                .sum();
            angle / (2.0 * PI) > 0.5
        })
        .count()
}

/// Multi-shell overlap check in near-linear time: shells are labelled by union-find, then a
/// single triangle BVH finds candidate pairs across shells. A work budget bounds pathological
/// layouts; when it runs out the result is `Unverified` instead of a multi-minute stall.
pub fn check_overlapping_components(mesh: &PolyMesh) -> OverlapCheck {
    let n_faces = mesh.faces.len();
    if n_faces < 2 {
        return OverlapCheck::Clear;
    }

    let comp_faces = connected_face_groups(mesh);
    let nc = comp_faces.len();
    if nc <= 1 {
        return OverlapCheck::Clear;
    }

    // 2. Per-component scale-invariant signed compactness (vol / area^1.5) and global bounds.
    //    Computing per component in local normalized coordinates prevents micro-scale underflow,
    //    macro-scale overflow, and distant-origin precision loss.
    let mut comp_vols: Vec<f64> = Vec::with_capacity(nc);
    let mut global_bb = Aabb::empty();
    for c_faces in &comp_faces {
        let mut comp_bb = Aabb::empty();
        for &fi in c_faces {
            for &vi in &mesh.faces[fi].verts {
                let p = mesh.verts[vi];
                comp_bb.include(p);
                global_bb.include(p);
            }
        }
        if !comp_bb.is_valid() {
            comp_vols.push(0.0);
            continue;
        }
        let c_ext = comp_bb.size().x.max(comp_bb.size().y).max(comp_bb.size().z);
        if !c_ext.is_finite() || c_ext <= 0.0 {
            comp_vols.push(0.0);
            continue;
        }
        let c_orig = comp_bb.min;
        let c_inv = 1.0 / c_ext;
        let mut vol6 = 0.0;
        let mut area2 = 0.0;
        for &fi in c_faces {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let va = (mesh.verts[a] - c_orig) * c_inv;
                let vb = (mesh.verts[b] - c_orig) * c_inv;
                let vc = (mesh.verts[c] - c_orig) * c_inv;
                vol6 += va.dot(vb.cross(vc));
                area2 += (vb - va).cross(vc - va).len();
            }
        }
        let area = 0.5 * area2;
        let compactness = if area > 0.0 && area.is_finite() && vol6.is_finite() {
            (vol6 / 6.0) / area.powf(1.5)
        } else {
            0.0
        };
        comp_vols.push(compactness);
    }
    if !global_bb.is_valid() {
        return OverlapCheck::Clear;
    }

    // 3. One BVH over every triangle (tagged with its shell id) instead of a shell-pair loop:
    //    O(T log T + candidate pairs). A first pass runs in world axes; if thin diagonal shells
    //    make the axis-aligned boxes useless, retry in the dominant edge frame, then deterministic
    //    45-degree / golden-angle orthonormal fallback frames (handling isotropic +/-45 deg fins).
    if let Some(r) = overlap_pass(mesh, &comp_faces, &comp_vols, &global_bb, None, OVERLAP_WORLD_BUDGET) {
        return r;
    }
    let frame = dominant_edge_frame(mesh);
    if let Some(r) = overlap_pass(mesh, &comp_faces, &comp_vols, &global_bb, Some(frame), OVERLAP_WORLD_BUDGET) {
        return r;
    }
    for fb in fallback_overlap_frames() {
        if let Some(r) = overlap_pass(mesh, &comp_faces, &comp_vols, &global_bb, Some(fb), OVERLAP_WORLD_BUDGET) {
            return r;
        }
    }
    match overlap_pass(mesh, &comp_faces, &comp_vols, &global_bb, Some(frame), OVERLAP_FRAME_BUDGET) {
        Some(r) => r,
        None => OverlapCheck::Unverified,
    }
}

/// Outcome of the multi-shell overlap check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapCheck {
    /// No two shells cross, overlap or contain each other.
    Clear,
    /// At least two shells cross, overlap coplanar, or one solid sits inside another.
    Overlap,
    /// The work budget ran out before the mesh could be cleared (pathological shell layout).
    Unverified,
}

/// Candidate triangle-pair / BVH-node visits allowed for the world-axis pass.
const OVERLAP_WORLD_BUDGET: u64 = 6_000_000;
/// Candidate visits allowed for the retry in the dominant-direction frame.
const OVERLAP_FRAME_BUDGET: u64 = 40_000_000;

/// Orthonormal frame whose first axis is the dominant direction of the mesh's longest
/// triangle edges (power iteration on their length-weighted covariance). Deterministic.
fn dominant_edge_frame(mesh: &PolyMesh) -> [Vec3; 3] {
    let mut c = [[0.0f64; 3]; 3];
    for fi in 0..mesh.faces.len() {
        for [a, b, cc] in mesh.triangulate_face(fi) {
            let p = [mesh.verts[a], mesh.verts[b], mesh.verts[cc]];
            let mut best = Vec3::ZERO;
            for k in 0..3 {
                let e = p[(k + 1) % 3] - p[k];
                if e.len_sq() > best.len_sq() {
                    best = e;
                }
            }
            let l = best.len();
            if !l.is_finite() || l < 1e-300 {
                continue;
            }
            let d = [best.x, best.y, best.z];
            for (r, row) in c.iter_mut().enumerate() {
                let dr = d[r] / l;
                for (s, cell) in row.iter_mut().enumerate() {
                    *cell += dr * d[s];
                }
            }
        }
    }
    let mut v = Vec3::new(0.6123, 0.5231, 0.5929).normalized();
    for _ in 0..64 {
        let w = Vec3::new(
            c[0][0] * v.x + c[0][1] * v.y + c[0][2] * v.z,
            c[1][0] * v.x + c[1][1] * v.y + c[1][2] * v.z,
            c[2][0] * v.x + c[2][1] * v.y + c[2][2] * v.z,
        );
        let l = w.len();
        if !l.is_finite() || l < 1e-300 {
            break;
        }
        v = w / l;
    }
    let helper = if v.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let u = v.cross(helper).normalized();
    let w = v.cross(u).normalized();
    [v, u, w]
}

/// Deterministic fallback orthonormal frames for layouts whose edge covariance is isotropic
/// (e.g. balanced +/-45 deg fins in XY, XZ, or YZ, or skewed 3D diagonals).
fn fallback_overlap_frames() -> [[Vec3; 3]; 4] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    let g0 = Vec3::new(1.0, phi, 1.0 / phi).normalized();
    let g1 = g0.cross(Vec3::new(-phi, 1.0, 0.0)).normalized();
    let g2 = g0.cross(g1).normalized();
    [
        [Vec3::new(s, s, 0.0), Vec3::new(-s, s, 0.0), Vec3::new(0.0, 0.0, 1.0)],
        [Vec3::new(s, 0.0, s), Vec3::new(0.0, 1.0, 0.0), Vec3::new(-s, 0.0, s)],
        [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, s, s), Vec3::new(0.0, -s, s)],
        [g0, g1, g2],
    ]
}

/// One pass of the multi-shell overlap check. `None` means the work budget ran out.
fn overlap_pass(
    mesh: &PolyMesh,
    comp_faces: &[Vec<usize>],
    comp_vols: &[f64],
    global_bb: &Aabb,
    frame: Option<[Vec3; 3]>,
    budget: u64,
) -> Option<OverlapCheck> {
    let nc = comp_faces.len();
    let extent = global_bb.size().x.max(global_bb.size().y).max(global_bb.size().z);
    if !extent.is_finite() || extent <= 0.0 {
        return Some(OverlapCheck::Clear);
    }
    let center = (global_bb.min + global_bb.max) * 0.5;
    let shift = if center.x.abs().max(center.y.abs()).max(center.z.abs()) > 2.0 * extent {
        center
    } else {
        Vec3::ZERO
    };
    let inv_scale = 1.0 / extent;
    let aabb_eps = 1e-6;
    let xf = |p: Vec3| -> Vec3 {
        let q = (p - shift) * inv_scale;
        match &frame {
            Some(f) => Vec3::new(q.dot(f[0]), q.dot(f[1]), q.dot(f[2])),
            None => q,
        }
    };

    // Parallel `tri_comp` sidecar holds shell id (`4 B` per tri); `first_tri[c]` is the first triangle of shell c.
    let mut tris: Vec<Tri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut tri_comp: Vec<u32> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut first_tri: Vec<u32> = vec![u32::MAX; nc];
    for (cid, c_faces) in comp_faces.iter().enumerate() {
        for &fi in c_faces {
            for [a, b, c] in mesh.triangulate_face(fi) {
                if let Some(t) =
                    Tri::from_verts_rel(xf(mesh.verts[a]), xf(mesh.verts[b]), xf(mesh.verts[c]))
                {
                    if first_tri[cid] == u32::MAX {
                        first_tri[cid] = tris.len() as u32;
                    }
                    tris.push(t);
                    tri_comp.push(cid as u32);
                }
            }
        }
    }
    let bvh = TriBvh::build(&tris);
    let mut work: u64 = 0;

    // Triangle-triangle crossing or coplanar face overlap between different shells
    let mut hits: Vec<u32> = Vec::with_capacity(32);
    for (i, ta) in tris.iter().enumerate() {
        bvh.query_aabb(&ta.aabb, aabb_eps, &mut hits);
        work += hits.len() as u64 + 1;
        let ca = tri_comp[i];
        for &j in &hits {
            let j = j as usize;
            if j <= i {
                continue;
            }
            let cb = tri_comp[j];
            if cb == ca {
                continue;
            }
            let distinct_solids = comp_vols[ca as usize] > 0.0 && comp_vols[cb as usize] > 0.0;
            if tris_overlap_3d(ta, &tris[j], 1.0, distinct_solids) {
                return Some(OverlapCheck::Overlap);
            }
        }
        if work > budget {
            return None;
        }
    }

    // Solid-inside-solid full containment (valid negative-volume inner cavities are skipped):
    // one ray per positive shell through the shared BVH, crossing parity counted per other shell.
    const RAYS: [Vec3; 3] = [
        Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 },
        Vec3 { x: 0.3917284512, y: 0.8129471638, z: 0.4309184726 },
        Vec3 { x: 0.5521938476, y: 0.2917463851, z: 0.7809815432 },
    ];
    let n_pos = comp_vols.iter().filter(|v| **v > 1e-12).count();
    if n_pos < 2 {
        return Some(OverlapCheck::Clear);
    }
    let mut crossings: Vec<u32> = vec![0; nc];
    let mut touched: Vec<u32> = Vec::new();
    let max_ray_pad = if bvh.root_aabb.is_valid() {
        1e-4_f64.max(1e-5 * bvh.root_aabb.size().len())
    } else {
        1e-4
    };
    for ci in 0..nc {
        if comp_vols[ci] <= 1e-12 || first_tri[ci] == u32::MAX {
            continue;
        }
        let p = tris[first_tri[ci] as usize].centroid();
        let p_lo = p + Vec3::splat(max_ray_pad);
        let p_hi = p - Vec3::splat(max_ray_pad);
        let mut resolved = false;
        for ray_dir in &RAYS {
            let inv_dir = Vec3::new(1.0 / ray_dir.x, 1.0 / ray_dir.y, 1.0 / ray_dir.z);
            for &t in &touched {
                crossings[t as usize] = 0;
            }
            touched.clear();
            let mut budget_exceeded = false;
            let completed = bvh.bvh.traverse_pos_ray(p_lo, p_hi, inv_dir, |leaf| {
                work += 1;
                if work > budget {
                    budget_exceeded = true;
                    return false;
                }
                for &ti in leaf {
                    let ti_usize = ti as usize;
                    let cj = tri_comp[ti_usize] as usize;
                    if cj == ci || comp_vols[cj] <= 1e-12 {
                        continue;
                    }
                    let t = &tris[ti_usize];
                    let tri_pad = aabb_ray_pad(&t.aabb);
                    if !ray_hits_aabb_padded(p, inv_dir, &t.aabb, tri_pad) {
                        continue;
                    }
                    match ray_tri_intersect(p, *ray_dir, t.v[0], t.v[1], t.v[2]) {
                        RayHit::Hit => {
                            if crossings[cj] == 0 {
                                touched.push(cj as u32);
                            }
                            crossings[cj] += 1;
                        }
                        RayHit::Graze => return false,
                        RayHit::Miss => {}
                    }
                }
                true
            });
            if budget_exceeded || work > budget {
                return None;
            }
            if completed {
                resolved = true;
                break;
            }
        }
        if resolved {
            if touched.iter().any(|&t| crossings[t as usize] & 1 == 1) {
                return Some(OverlapCheck::Overlap);
            }
        } else {
            // Every ray grazed an edge or vertex: exact generalized winding number per shell.
            work += tris.len() as u64;
            if work > budget {
                return None;
            }
            let mut wn: Vec<f64> = vec![0.0; nc];
            for (ti, t) in tris.iter().enumerate() {
                let cj = tri_comp[ti] as usize;
                if cj == ci || comp_vols[cj] <= 1e-12 {
                    continue;
                }
                wn[cj] += tri_half_solid_angle(t, p);
            }
            let inv_2pi = 1.0 / (2.0 * PI);
            if wn.iter().any(|w| (w * inv_2pi).abs() > 0.5) {
                return Some(OverlapCheck::Overlap);
            }
        }
    }

    Some(OverlapCheck::Clear)
}

/// Returns `true` when a multi-shell watertight mesh contains a negative-volume shell that is
/// NOT enclosed inside an odd number of positive-volume shells (i.e. an inside-out outer shell
/// rather than a legitimate internal cavity such as `box(4,4,4) | cut(box(2,2,2))`, #819).
pub fn has_inverted_outer_shell(mesh: &PolyMesh) -> bool {
    let comp_faces = connected_face_groups(mesh);
    let nc = comp_faces.len();
    if nc <= 1 {
        return false;
    }

    let mut comp_vols: Vec<f64> = Vec::with_capacity(nc);
    let mut global_bb = Aabb::empty();
    for c_faces in &comp_faces {
        let mut comp_bb = Aabb::empty();
        for &fi in c_faces {
            for &vi in &mesh.faces[fi].verts {
                let p = mesh.verts[vi];
                comp_bb.include(p);
                global_bb.include(p);
            }
        }
        if !comp_bb.is_valid() {
            comp_vols.push(0.0);
            continue;
        }
        let c_ext = comp_bb.size().x.max(comp_bb.size().y).max(comp_bb.size().z);
        if !c_ext.is_finite() || c_ext <= 0.0 {
            comp_vols.push(0.0);
            continue;
        }
        let c_orig = comp_bb.min;
        let c_inv = 1.0 / c_ext;
        let mut vol6 = 0.0;
        let mut area2 = 0.0;
        for &fi in c_faces {
            for [a, b, c] in mesh.triangulate_face(fi) {
                let va = (mesh.verts[a] - c_orig) * c_inv;
                let vb = (mesh.verts[b] - c_orig) * c_inv;
                let vc = (mesh.verts[c] - c_orig) * c_inv;
                vol6 += va.dot(vb.cross(vc));
                area2 += (vb - va).cross(vc - va).len();
            }
        }
        let area = 0.5 * area2;
        let compactness = if area > 0.0 && area.is_finite() && vol6.is_finite() {
            (vol6 / 6.0) / area.powf(1.5)
        } else {
            0.0
        };
        comp_vols.push(compactness);
    }

    if !comp_vols.iter().any(|&v| v < -1e-12) {
        return false;
    }
    if !global_bb.is_valid() {
        return false;
    }
    let ext = global_bb.size();
    let max_ext = ext.x.max(ext.y).max(ext.z).max(1e-9);
    let inv_s = 1.0 / max_ext;
    let orig = global_bb.min;
    let xf = |p: Vec3| (p - orig) * inv_s;

    let mut pos_tris: Vec<Tri> = Vec::new();
    let mut pos_tri_comp: Vec<u32> = Vec::new();
    let mut neg_probes: Vec<Vec3> = Vec::new();
    for (cid, c_faces) in comp_faces.iter().enumerate() {
        if comp_vols[cid] > 1e-12 {
            for &fi in c_faces {
                for [a, b, c] in mesh.triangulate_face(fi) {
                    if let Some(t) = Tri::from_verts_rel(
                        xf(mesh.verts[a]),
                        xf(mesh.verts[b]),
                        xf(mesh.verts[c]),
                    ) {
                        pos_tris.push(t);
                        pos_tri_comp.push(cid as u32);
                    }
                }
            }
        } else if comp_vols[cid] < -1e-12 {
            'find_probe: for &fi in c_faces {
                for [a, b, c] in mesh.triangulate_face(fi) {
                    if let Some(t) = Tri::from_verts_rel(
                        xf(mesh.verts[a]),
                        xf(mesh.verts[b]),
                        xf(mesh.verts[c]),
                    ) {
                        neg_probes.push(t.centroid());
                        break 'find_probe;
                    }
                }
            }
        }
    }
    if neg_probes.is_empty() {
        return false;
    }
    if pos_tris.is_empty() {
        return true;
    }

    const RAYS: [Vec3; 3] = [
        Vec3 { x: 0.7310552815, y: 0.5178911243, z: 0.4442371891 },
        Vec3 { x: 0.3917284512, y: 0.8129471638, z: 0.4309184726 },
        Vec3 { x: 0.5521938476, y: 0.2917463851, z: 0.7809815432 },
    ];
    let bvh = TriBvh::build(&pos_tris);
    let max_ray_pad = if bvh.root_aabb.is_valid() {
        1e-4_f64.max(1e-5 * bvh.root_aabb.size().len())
    } else {
        1e-4
    };
    let mut crossings: Vec<u32> = vec![0; nc];
    let mut touched: Vec<u32> = Vec::new();

    for p in neg_probes {
        let p_lo = p + Vec3::splat(max_ray_pad);
        let p_hi = p - Vec3::splat(max_ray_pad);
        let mut resolved = false;
        for ray_dir in &RAYS {
            let inv_dir = Vec3::new(1.0 / ray_dir.x, 1.0 / ray_dir.y, 1.0 / ray_dir.z);
            for &t in &touched {
                crossings[t as usize] = 0;
            }
            touched.clear();
            let completed = bvh.bvh.traverse_pos_ray(p_lo, p_hi, inv_dir, |leaf| {
                for &ti in leaf {
                    let ti_usize = ti as usize;
                    let cj = pos_tri_comp[ti_usize] as usize;
                    let t = &pos_tris[ti_usize];
                    let tri_pad = aabb_ray_pad(&t.aabb);
                    if !ray_hits_aabb_padded(p, inv_dir, &t.aabb, tri_pad) {
                        continue;
                    }
                    match ray_tri_intersect(p, *ray_dir, t.v[0], t.v[1], t.v[2]) {
                        RayHit::Hit => {
                            if crossings[cj] == 0 {
                                touched.push(cj as u32);
                            }
                            crossings[cj] += 1;
                        }
                        RayHit::Graze => return false,
                        RayHit::Miss => {}
                    }
                }
                true
            });
            if completed {
                resolved = true;
                break;
            }
        }
        let enclosed_count = if resolved {
            touched.iter().filter(|&&t| crossings[t as usize] & 1 == 1).count()
        } else {
            let mut wn: Vec<f64> = vec![0.0; nc];
            for (ti, t) in pos_tris.iter().enumerate() {
                wn[pos_tri_comp[ti] as usize] += tri_half_solid_angle(t, p);
            }
            let inv_2pi = 1.0 / (2.0 * PI);
            wn.iter().filter(|w| (*w * inv_2pi).abs() > 0.5).count()
        };
        if enclosed_count % 2 == 0 {
            return true;
        }
    }
    false
}

/// Check a caller-supplied list of face index pairs for intersection using the exact unit frame,
/// pair predicate, and argument order of the world-axis pass of [`check_self_intersections`] (#828).
///
/// Returning `true` proves the mesh is self-intersecting; returning `false` says nothing about
/// unlisted pairs. Out-of-range, duplicate, self, and vertex-adjacent pairs are skipped.
pub fn face_pairs_self_intersect(mesh: &PolyMesh, pairs: &[(usize, usize)]) -> bool {
    if pairs.is_empty() || mesh.faces.len() < 2 {
        return false;
    }
    let Some(frame) = SiFrame::new(mesh.aabb()) else {
        return false;
    };
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    for &(a_raw, b_raw) in pairs {
        if a_raw == b_raw || a_raw >= nf || b_raw >= nf {
            continue;
        }
        let (fa, fb) = if a_raw < b_raw { (a_raw, b_raw) } else { (b_raw, a_raw) };
        let va_slice = &mesh.faces[fa].verts;
        let vb_slice = &mesh.faces[fb].verts;
        if va_slice.len() == 3 && vb_slice.len() == 3 {
            let va = [va_slice[0], va_slice[1], va_slice[2]];
            let vb = [vb_slice[0], vb_slice[1], vb_slice[2]];
            if va[0] >= nv || va[1] >= nv || va[2] >= nv
                || vb[0] >= nv || vb[1] >= nv || vb[2] >= nv
            {
                continue;
            }
            if va[0] == vb[0] || va[0] == vb[1] || va[0] == vb[2]
                || va[1] == vb[0] || va[1] == vb[1] || va[1] == vb[2]
                || va[2] == vb[0] || va[2] == vb[1] || va[2] == vb[2]
            {
                continue;
            }
            let Some(ta) = frame.triangle([mesh.verts[va[0]], mesh.verts[va[1]], mesh.verts[va[2]]]) else {
                continue;
            };
            let Some(tb) = frame.triangle([mesh.verts[vb[0]], mesh.verts[vb[1]], mesh.verts[vb[2]]]) else {
                continue;
            };
            if ta.aabb.overlaps(&tb.aabb, SI_AABB_EPS) && si_pair_overlaps(va, &ta, vb, &tb) {
                return true;
            }
        } else {
            for va in mesh.triangulate_face(fa) {
                if va[0] >= nv || va[1] >= nv || va[2] >= nv {
                    continue;
                }
                let Some(ta) = frame.triangle([mesh.verts[va[0]], mesh.verts[va[1]], mesh.verts[va[2]]]) else {
                    continue;
                };
                for vb in mesh.triangulate_face(fb) {
                    if vb[0] >= nv || vb[1] >= nv || vb[2] >= nv {
                        continue;
                    }
                    if va[0] == vb[0] || va[0] == vb[1] || va[0] == vb[2]
                        || va[1] == vb[0] || va[1] == vb[1] || va[1] == vb[2]
                        || va[2] == vb[0] || va[2] == vb[1] || va[2] == vb[2]
                    {
                        continue;
                    }
                    let Some(tb) = frame.triangle([mesh.verts[vb[0]], mesh.verts[vb[1]], mesh.verts[vb[2]]]) else {
                        continue;
                    };
                    if ta.aabb.overlaps(&tb.aabb, SI_AABB_EPS) && si_pair_overlaps(va, &ta, vb, &tb) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Fast BVH-accelerated geometric self-intersection detector for a single mesh.
/// Checks every pair of non-adjacent triangles (sharing zero vertex indices and no coincident
/// vertex coordinates) whose AABBs overlap, returning `true` if any pair crosses or overlaps in 3D.
pub fn has_self_intersections(mesh: &PolyMesh) -> bool {
    check_self_intersections(mesh, u64::MAX) == OverlapCheck::Overlap
}

/// Candidate triangle-pair visits the strict/observe self-intersection check may spend.
pub const SELF_INTERSECTION_BUDGET: u64 = 40_000_000;

/// `has_self_intersections` with a work budget (candidate triangle pairs visited). Returns
/// `Unverified` when the budget runs out before the mesh could be cleared.
pub fn check_self_intersections(mesh: &PolyMesh, budget: u64) -> OverlapCheck {
    check_self_intersections_with_witness(mesh, budget).0
}

/// Same as [`check_self_intersections`], also returning the world-space midpoint of the first
/// self-intersecting triangle pair when `OverlapCheck::Overlap` is found.
pub fn check_self_intersections_with_witness(mesh: &PolyMesh, budget: u64) -> (OverlapCheck, Option<Vec3>) {
    if mesh.self_intersection_certified() {
        return (OverlapCheck::Clear, None);
    }
    // On large meshes (>= 100k faces) a short world-frame probe would always exhaust its budget
    // and trigger up to 6 redundant BVH rebuilds; spend the full budget on the world frame first
    // (#823). Smaller diagonal meshes still probe rotated frames cheaply first.
    if mesh.faces.len() >= 100_000 {
        let first = self_intersection_pass(mesh, None, budget);
        if first.0 != OverlapCheck::Unverified || budget <= OVERLAP_WORLD_BUDGET {
            return first;
        }
        let probe = budget.min(OVERLAP_WORLD_BUDGET);
        let dom = dominant_edge_frame(mesh);
        let second = self_intersection_pass(mesh, Some(dom), probe);
        if second.0 != OverlapCheck::Unverified {
            return second;
        }
        return first;
    }
    // World axes first; thin diagonal geometry that defeats axis-aligned boxes gets fast
    // probes in the dominant edge frame and deterministic fallback frames before spending the
    // full budget.
    let probe = budget.min(OVERLAP_WORLD_BUDGET);
    let first = self_intersection_pass(mesh, None, probe);
    if first.0 != OverlapCheck::Unverified || budget <= OVERLAP_WORLD_BUDGET {
        return first;
    }
    let dom = dominant_edge_frame(mesh);
    let second = self_intersection_pass(mesh, Some(dom), probe);
    if second.0 != OverlapCheck::Unverified {
        return second;
    }
    for fb in fallback_overlap_frames() {
        let r = self_intersection_pass(mesh, Some(fb), probe);
        if r.0 != OverlapCheck::Unverified {
            return r;
        }
    }
    self_intersection_pass(mesh, Some(dom), budget)
}

/// Verdict of [`certify_from_operand`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SiVerdict {
    /// Proven free of self-intersections.
    Clear,
    /// A pair of faces passes through each other.
    Overlap,
    /// Not proven either way (budget, or no certified operand to start from).
    Unknown,
}

/// AABB padding (in the unit-extent frame) of the self-intersection candidate search.
const SI_AABB_EPS: f64 = 1e-6;

/// Unit-extent transform shared by the strict validator and the collapse guard.
#[derive(Clone, Copy)]
struct SiFrame {
    shift: Vec3,
    inv_scale: f64,
}

impl SiFrame {
    fn new(bb: Aabb) -> Option<Self> {
        let size = bb.size();
        let extent = size.x.max(size.y).max(size.z);
        if !extent.is_finite() || extent <= 0.0 {
            return None;
        }
        let center = bb.center();
        let shift = if center.x.abs().max(center.y.abs()).max(center.z.abs()) > 2.0 * extent {
            center
        } else {
            Vec3::ZERO
        };
        Some(Self { shift, inv_scale: 1.0 / extent })
    }

    fn point(self, p: Vec3) -> Vec3 {
        (p - self.shift) * self.inv_scale
    }

    fn triangle(self, points: [Vec3; 3]) -> Option<Tri> {
        let [a, b, c] = points.map(|p| self.point(p));
        Tri::from_verts_rel(a, b, c)
    }
}

/// The pair predicate of the self-intersection check, shared by the full pass and the
/// incremental certifier so both reach the same verdict on every pair: triangles sharing a
/// vertex index or a coincident (unwelded) vertex position are adjacent, not intersecting.
#[inline]
fn si_pair_overlaps(vi: [usize; 3], ti: &Tri, vj: [usize; 3], tj: &Tri) -> bool {
    if vi[0] == vj[0] || vi[0] == vj[1] || vi[0] == vj[2]
        || vi[1] == vj[0] || vi[1] == vj[1] || vi[1] == vj[2]
        || vi[2] == vj[0] || vi[2] == vj[1] || vi[2] == vj[2]
    {
        return false;
    }
    // `tris_overlap_3d`'s own first test (`tj` strictly on one side of `ti`'s plane, at scale 1):
    // both this and the weld skip below answer "no overlap", so testing it first only saves time.
    let plane_eps = 1e-7;
    let d = [ti.normal.dot(tj.v[0]) - ti.w, ti.normal.dot(tj.v[1]) - ti.w, ti.normal.dot(tj.v[2]) - ti.w];
    if (d[0] > plane_eps && d[1] > plane_eps && d[2] > plane_eps) || (d[0] < -plane_eps && d[1] < -plane_eps && d[2] < -plane_eps) {
        return false;
    }
    let weld_sq = (1e-5_f64).powi(2);
    for p in &ti.v {
        for q in &tj.v {
            if (*p - *q).len_sq() <= weld_sq {
                return false;
            }
        }
    }
    tris_overlap_3d(ti, tj, 1.0, false)
}

#[derive(Clone, Copy)]
struct IndexedSiTri {
    id: usize,
    verts: [usize; 3],
    tri: Tri,
}

impl IndexedSiTri {
    fn overlaps(&self, other: &Self) -> bool {
        // Match the full pass's argument order, including on nearly coplanar pairs.
        let (a, b) = if self.id < other.id { (self, other) } else { (other, self) };
        si_pair_overlaps(a.verts, &a.tri, b.verts, &b.tri)
    }
}

/// Inclusive ranges in the collapse grid. Geometry outside the original box
/// maps to its boundary cells so a moving triangle can never escape the index.
#[derive(Clone, Copy)]
struct SiCells {
    lo: [usize; 3],
    hi: [usize; 3],
}

impl SiCells {
    fn indices(self, dims: [usize; 3], offset: usize) -> impl Iterator<Item = usize> {
        (self.lo[2]..=self.hi[2]).flat_map(move |z| {
            (self.lo[1]..=self.hi[1]).flat_map(move |y| {
                let row = offset + (z * dims[1] + y) * dims[0];
                (row + self.lo[0])..=(row + self.hi[0])
            })
        })
    }

    fn count(self) -> usize {
        (0..3).map(|i| self.hi[i] - self.lo[i] + 1).product()
    }

    fn coarse(self) -> Self {
        Self { lo: self.lo.map(|v| v / 4), hi: self.hi.map(|v| v / 4) }
    }
}

const FINE_CELL_LIMIT: usize = 64;

/// Small faces occupy fine buckets and a coarse directory for large queries.
/// Wide faces only occupy the second set of coarse buckets. Both query sizes
/// can thus find both face sizes without enumerating a large fine-cell volume.
struct CollapseGrid {
    origin: Vec3,
    scale: [f64; 3],
    fine: [usize; 3],
    coarse: [usize; 3],
    small_offset: usize,
    wide_offset: usize,
    global: usize,
}

impl CollapseGrid {
    fn new(frame: SiFrame, bb: Aabb, faces: usize) -> Self {
        let size = bb.size() * frame.inv_scale;
        let spans = [size.x, size.y, size.z];
        let width = (faces as f64).cbrt().ceil().clamp(1.0, 64.0) as usize;
        let fine = spans.map(|span| if span > SI_AABB_EPS { width } else { 1 });
        let scale = std::array::from_fn(|i| {
            if fine[i] == 1 { 0.0 } else { fine[i] as f64 / spans[i] }
        });
        let coarse = fine.map(|n| n.div_ceil(4));
        let small_offset = fine.iter().product();
        let coarse_len: usize = coarse.iter().product();
        let wide_offset = small_offset + coarse_len;
        let global = wide_offset + coarse_len;
        Self { origin: frame.point(bb.min), scale, fine, coarse, small_offset, wide_offset, global }
    }

    fn cells(&self, bb: Aabb, padding: f64) -> SiCells {
        let cell = |p: Vec3| {
            let q = p - self.origin;
            let coords = [q.x, q.y, q.z];
            std::array::from_fn(|i| {
                ((coords[i] * self.scale[i]) as usize).min(self.fine[i] - 1)
            })
        };
        let pad = Vec3::splat(padding);
        SiCells { lo: cell(bb.min - pad), hi: cell(bb.max + pad) }
    }

    fn storage_buckets(&self, bb: Aabb) -> impl Iterator<Item = usize> {
        let fine = self.cells(bb, 0.0);
        let coarse = fine.coarse();
        let small = fine.count() <= FINE_CELL_LIMIT;
        // Even a cap spanning an entire plane fits in <= 16 * 16 coarse cells.
        let global = coarse.count() > 512;
        let offset = if small { self.small_offset } else { self.wide_offset };
        let dims = self.fine;
        let coarse_dims = self.coarse;
        small.then_some(fine).into_iter().flat_map(move |c| c.indices(dims, 0))
            .chain((!global).then_some(coarse).into_iter().flat_map(move |c| c.indices(coarse_dims, offset)))
            .chain(global.then_some(self.global))
    }

    fn query_buckets(&self, bb: Aabb, padding: f64) -> impl Iterator<Item = usize> {
        let fine = self.cells(bb, padding);
        let coarse = fine.coarse();
        let small_faces = if fine.count() <= FINE_CELL_LIMIT {
            fine.indices(self.fine, 0)
        } else {
            coarse.indices(self.coarse, self.small_offset)
        };
        small_faces.chain(coarse.indices(self.coarse, self.wide_offset))
            .chain(std::iter::once(self.global))
    }
}

/// Each membership links a bucket slot to a face slot and vice versa, so a
/// swap-removal can repair the displaced face's link in constant time.
pub(crate) struct CollapseIndex {
    frame: SiFrame,
    grid: CollapseGrid,
    faces: Vec<Option<IndexedSiTri>>,
    buckets: Vec<Vec<(usize, usize)>>,
    memberships: Vec<Vec<(usize, usize)>>,
    visited: Vec<u64>,
    query: u64,
}

impl CollapseIndex {
    pub(crate) fn new(
        bb: Aabb,
        points: &[Vec3],
        triangles: impl ExactSizeIterator<Item = [usize; 3]>,
    ) -> Option<Self> {
        let frame = SiFrame::new(bb)?;
        let len = triangles.len();
        let grid = CollapseGrid::new(frame, bb, len);
        let mut index = Self {
            frame,
            buckets: vec![Vec::new(); grid.global + 1],
            grid,
            faces: vec![None; len],
            memberships: vec![Vec::new(); len],
            visited: vec![0; len],
            query: 0,
        };
        for (id, verts) in triangles.enumerate() {
            if let Some(tri) = frame.triangle(verts.map(|vi| points[vi])) {
                index.replace(id, Some(IndexedSiTri { id, verts, tri }));
            }
        }
        Some(index)
    }

    fn hits_unchanged(&mut self, face: &IndexedSiTri, u: usize, v: usize) -> bool {
        let pad = 2.0 * SI_AABB_EPS;
        self.query = self.query.wrapping_add(1);
        if self.query == 0 {
            self.visited.fill(0);
            self.query = 1;
        }
        for cell in self.grid.query_buckets(face.tri.aabb, pad) {
            for &(id, _) in &self.buckets[cell] {
                if self.visited[id] == self.query {
                    continue;
                }
                self.visited[id] = self.query;
                if let Some(old) = &self.faces[id] {
                    if !old.verts.contains(&u) && !old.verts.contains(&v)
                        && old.tri.aabb.overlaps(&face.tri.aabb, pad) && face.overlaps(old)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn replace(&mut self, id: usize, face: Option<IndexedSiTri>) {
        while let Some((cell, slot)) = self.memberships[id].pop() {
            let bucket = &mut self.buckets[cell];
            bucket.swap_remove(slot);
            if let Some(&(moved, link)) = bucket.get(slot) {
                self.memberships[moved][link].1 = slot;
            }
        }
        if let Some(new) = &face {
            let links = &mut self.memberships[id];
            for cell in self.grid.storage_buckets(new.tri.aabb) {
                let bucket = &mut self.buckets[cell];
                bucket.push((id, links.len()));
                links.push((cell, bucket.len() - 1));
            }
        }
        self.faces[id] = face;
    }

    /// Check the patch against unchanged geometry before committing it. Every
    /// surviving patch face shares u, so the validator skips intra-patch pairs.
    pub(crate) fn try_collapse(
        &mut self,
        u: usize,
        v: usize,
        new_p: Vec3,
        points: &[Vec3],
        incident: impl Iterator<Item = (usize, [usize; 3])>,
    ) -> bool {
        let mut patch: Vec<IndexedSiTri> = Vec::new();
        let mut removed = SmallVec::<[usize; 2]>::new();
        for (id, verts) in incident {
            if verts.contains(&u) && verts.contains(&v) {
                if !removed.contains(&id) {
                    removed.push(id);
                }
                continue;
            }
            let verts = verts.map(|vi| if vi == v { u } else { vi });
            let coords = verts.map(|vi| if vi == u { new_p } else { points[vi] });
            let Some(tri) = self.frame.triangle(coords) else { return false };
            let face = IndexedSiTri { id, verts, tri };
            if self.hits_unchanged(&face, u, v) {
                return false;
            }
            patch.push(face);
        }
        for id in removed {
            self.replace(id, None);
        }
        for face in patch {
            self.replace(face.id, Some(face));
        }
        true
    }
}

/// Exact-geometry signature of one face for [`certify_from_operand`]: a triangle is keyed
/// rotation-invariantly (its triangulation is itself), any larger polygon in its stored vertex
/// order (the order `triangulate_face` reads).
fn face_geom_signature(mesh: &PolyMesh, fi: usize) -> u128 {
    let fv = &mesh.faces[fi].verts;
    let key = |vi: usize| {
        let p = mesh.verts[vi];
        (p.x.to_bits(), p.y.to_bits(), p.z.to_bits())
    };
    let start = if fv.len() == 3 {
        (0..3).min_by_key(|&k| key(fv[k])).unwrap_or(0)
    } else {
        0
    };
    let mut a: u64 = 0x6A09_E667_F3BC_C908 ^ fv.len() as u64;
    let mut b: u64 = 0xBB67_AE85_84CA_A73B;
    for k in 0..fv.len() {
        let (x, y, z) = key(fv[(start + k) % fv.len()]);
        for w in [x, y, z] {
            a = (a.rotate_left(23) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b = (b ^ w.rotate_left(31)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29);
        }
    }
    (u128::from(a ^ (b >> 7)) << 64) | u128::from(b ^ a.rotate_left(13))
}

/// Which faces of a boolean's result may repeat faces of operand A verbatim (same positions,
/// same vertex order), for [`certify_from_operand`].
#[derive(Default)]
pub(crate) struct Provenance {
    /// Travels with the candidate until certification selects the final result.
    nudge: Option<ToolNudge>,
    /// The leading `kept_prefix` faces are copies of faces of A (0 = unknown).
    kept_prefix: usize,
    /// With a known prefix: the faces of A the remaining faces were rebuilt from.
    rebuilt_from: Vec<usize>,
    /// Optional precomputed geometry signatures of `rebuilt_from` when `prev` was consumed in place.
    old_sigs: Option<Vec<u128>>,
    /// The result was proven a closed, oriented, pinch-free 2-manifold: outright (`Proof::Whole`)
    /// or given that operand A is one (`Proof::GivenA`, a localized splice).
    proof: Proof,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Proof {
    #[default]
    None,
    Whole,
    GivenA,
}

/// Faces at most this many may be proven clean from scratch when an uncertified operand
/// enters a boolean (primitives and small tools), so chains starting from a primitive certify.
const SI_CERTIFY_SMALL_FACES: usize = 1024;

/// Prove `res` free of self-intersections incrementally from operand `prev` and, on success,
/// certify it so strict validation skips the full O(N log N) check.
///
/// Sound because every face of `res` whose exact geometry (positions, and vertex order for
/// polygons) also occurs in certified `prev` was already checked against every other such
/// face; only pairs involving a *new* face can intersect, and those are all tested here with the
/// same frame, tolerances and pair predicate as [`check_self_intersections`]. Cost scales with
/// the new faces and the old faces near them, not with the whole part.
///
/// `prov` says which faces of `res` may be verbatim faces of `prev` (see [`Provenance`]).
/// True if `res` is proven free of self-intersections; `prev_certified` says `prev` is.
pub(crate) fn certify_from_operand(prev: &PolyMesh, prev_certified: bool, res: &PolyMesh, prov: &Provenance) -> SiVerdict {
    if res.faces.len() < 2 {
        return SiVerdict::Unknown;
    }
    // A small result is cheaper to prove from scratch, which also starts certification for
    // chains whose first operands were never checked.
    let prove_small = |m: &PolyMesh| {
        if m.faces.len() > SI_CERTIFY_SMALL_FACES {
            return SiVerdict::Unknown;
        }
        match self_intersection_pass(m, None, OVERLAP_WORLD_BUDGET).0 {
            OverlapCheck::Clear => SiVerdict::Clear,
            OverlapCheck::Overlap => SiVerdict::Overlap,
            OverlapCheck::Unverified => SiVerdict::Unknown,
        }
    };
    let prev_ok = prev_certified
        || (prev.faces.len() <= SI_CERTIFY_SMALL_FACES
            && self_intersection_pass(prev, None, OVERLAP_WORLD_BUDGET).0 == OverlapCheck::Clear);
    if !prev_ok {
        return prove_small(res);
    }
    // Faces of `res` past the verbatim prefix are old iff their exact geometry is one of the
    // candidate faces of `prev` (the rebuilt patch, or all of `prev` when unknown).
    let prefix = prov.kept_prefix.min(res.faces.len());
    let mut old: Vec<u128> = if let Some(ref sigs) = prov.old_sigs {
        sigs.clone()
    } else if prefix > 0 {
        prov.rebuilt_from
            .iter()
            .map(|&fi| face_geom_signature(prev, fi))
            .collect()
    } else {
        (0..prev.faces.len())
            .map(|fi| face_geom_signature(prev, fi))
            .collect()
    };
    old.sort_unstable();
    let is_new_tail: Vec<bool> = (prefix..res.faces.len())
        .map(|fi| old.binary_search(&face_geom_signature(res, fi)).is_err())
        .collect();
    let n_new = is_new_tail.iter().filter(|&&n| n).count();
    if n_new == 0 {
        return SiVerdict::Clear;
    }
    // The incremental check below never tests more pairs than the full check it replaces.

    // Same unit-extent frame as `self_intersection_pass(res, None, ..)`.
    let bb = res.aabb();
    if !bb.is_valid() {
        return SiVerdict::Unknown;
    }
    let extent = bb.size().x.max(bb.size().y).max(bb.size().z);
    if !extent.is_finite() || extent <= 0.0 {
        return SiVerdict::Unknown;
    }
    let center = (bb.min + bb.max) * 0.5;
    let shift = if center.x.abs().max(center.y.abs()).max(center.z.abs()) > 2.0 * extent {
        center
    } else {
        Vec3::ZERO
    };
    let inv_scale = 1.0 / extent;
    let xf = |p: Vec3| (p - shift) * inv_scale;

    // BVH over the new triangles only; old faces are pre-filtered in world space against the
    // new-triangle root box before any vertex transform or BVH descent.
    let mut tris: Vec<Tri> = Vec::with_capacity(n_new);
    let mut tri_v: Vec<[usize; 3]> = Vec::with_capacity(n_new);
    for (off, &new_flag) in is_new_tail.iter().enumerate() {
        if !new_flag {
            continue;
        }
        let fi = prefix + off;
        let fv = &res.faces[fi].verts;
        if fv.len() == 3 {
            let (a, b, c) = (fv[0], fv[1], fv[2]);
            if a != b && b != c && c != a {
                if let Some(t) =
                    Tri::from_verts_rel(xf(res.verts[a]), xf(res.verts[b]), xf(res.verts[c]))
                {
                    tris.push(t);
                    tri_v.push([a, b, c]);
                }
            }
        } else {
            for [a, b, c] in res.triangulate_face(fi) {
                if a == b || b == c || c == a {
                    continue;
                }
                if let Some(t) =
                    Tri::from_verts_rel(xf(res.verts[a]), xf(res.verts[b]), xf(res.verts[c]))
                {
                    tris.push(t);
                    tri_v.push([a, b, c]);
                }
            }
        }
    }
    if tris.is_empty() {
        return SiVerdict::Clear;
    }
    let bvh = TriBvh::build(&tris);
    let mut work = PairWork::default();
    let found = work.check(crate::threads::map_ranges(tris.len(), tris.len(), |range| {
        let mut hits: Vec<u32> = Vec::with_capacity(32);
        let mut work = PairWork::default();
        for i in range {
            bvh.query_aabb(&tris[i].aabb, SI_AABB_EPS, &mut hits);
            if work.add(hits.len()) {
                break;
            }
            for &j in &hits {
                let j = j as usize;
                if j > i && si_pair_overlaps(tri_v[i], &tris[i], tri_v[j], &tris[j]) {
                    work.overlap = true;
                    return work;
                }
            }
        }
        work
    }));
    if let Some(verdict) = found {
        return verdict;
    }

    // World-space prefilter box of `bvh.root_aabb` padded by `SI_AABB_EPS` (+ tiny ULP margin).
    let w_pad = Vec3::splat((SI_AABB_EPS + 1e-12) * extent);
    let w_root = Aabb {
        min: bvh.root_aabb.min * extent + shift - w_pad,
        max: bvh.root_aabb.max * extent + shift + w_pad,
    };

    let found = work.check(crate::threads::map_ranges(res.faces.len(), res.faces.len() / 8, |range| {
        let mut hits: Vec<u32> = Vec::with_capacity(32);
        let mut work = PairWork::default();
        for fi in range {
            if fi >= prefix && is_new_tail[fi - prefix] {
                continue;
            }
            let fv = &res.faces[fi].verts;
            if fv.len() == 3 {
                let (a, b, c) = (fv[0], fv[1], fv[2]);
                let (pa, pb, pc) = (res.verts[a], res.verts[b], res.verts[c]);
                let fmin_x = pa.x.min(pb.x).min(pc.x);
                let fmax_x = pa.x.max(pb.x).max(pc.x);
                if fmax_x < w_root.min.x || fmin_x > w_root.max.x {
                    continue;
                }
                let fmin_y = pa.y.min(pb.y).min(pc.y);
                let fmax_y = pa.y.max(pb.y).max(pc.y);
                if fmax_y < w_root.min.y || fmin_y > w_root.max.y {
                    continue;
                }
                let fmin_z = pa.z.min(pb.z).min(pc.z);
                let fmax_z = pa.z.max(pb.z).max(pc.z);
                if fmax_z < w_root.min.z || fmin_z > w_root.max.z || a == b || b == c || c == a {
                    continue;
                }
                let (xa, xb, xc) = (xf(pa), xf(pb), xf(pc));
                let fb = Aabb {
                    min: xa.min(xb).min(xc),
                    max: xa.max(xb).max(xc),
                };
                bvh.query_aabb(&fb, SI_AABB_EPS, &mut hits);
                if hits.is_empty() {
                    continue;
                }
                if work.add(hits.len()) {
                    return work;
                }
                let Some(t) = Tri::from_verts_rel(xa, xb, xc) else {
                    continue;
                };
                for &j in &hits {
                    let j = j as usize;
                    if si_pair_overlaps([a, b, c], &t, tri_v[j], &tris[j]) {
                        work.overlap = true;
                        return work;
                    }
                }
                continue;
            }
            let mut fb_w = Aabb::empty();
            for &vi in fv {
                fb_w.include(res.verts[vi]);
            }
            if !fb_w.overlaps(&w_root, 0.0) {
                continue;
            }
            let fb = Aabb {
                min: xf(fb_w.min),
                max: xf(fb_w.max),
            };
            bvh.query_aabb(&fb, SI_AABB_EPS, &mut hits);
            if hits.is_empty() {
                continue;
            }
            for [a, b, c] in res.triangulate_face(fi) {
                if a == b || b == c || c == a {
                    continue;
                }
                let Some(t) =
                    Tri::from_verts_rel(xf(res.verts[a]), xf(res.verts[b]), xf(res.verts[c]))
                else {
                    continue;
                };
                bvh.query_aabb(&t.aabb, SI_AABB_EPS, &mut hits);
                if work.add(hits.len()) {
                    return work;
                }
                for &j in &hits {
                    let j = j as usize;
                    if si_pair_overlaps([a, b, c], &t, tri_v[j], &tris[j]) {
                        work.overlap = true;
                        return work;
                    }
                }
            }
        }
        work
    }));
    found.unwrap_or(SiVerdict::Clear)
}

/// Pairs that a run of faces needed tested, up to the first overlap.
#[derive(Default)]
struct PairWork {
    pairs: u64,
    overlap: bool,
}

impl PairWork {
    /// Count a query that found `hits` pairs. True when they are more than the budget allows.
    fn add(&mut self, hits: usize) -> bool {
        self.pairs = self.pairs.saturating_add(hits as u64 + 1);
        self.pairs > SELF_INTERSECTION_BUDGET
    }

    /// Continue with consecutive runs, and return the verdict if one of them settles it, as if
    /// they were tested in order.
    fn check(&mut self, runs: Vec<Self>) -> Option<SiVerdict> {
        for run in runs {
            self.pairs = self.pairs.saturating_add(run.pairs);
            if self.pairs > SELF_INTERSECTION_BUDGET {
                return Some(SiVerdict::Unknown);
            }
            if run.overlap {
                return Some(SiVerdict::Overlap);
            }
        }
        None
    }
}

fn self_intersection_pass(mesh: &PolyMesh, frame: Option<[Vec3; 3]>, budget: u64) -> (OverlapCheck, Option<Vec3>) {
    if mesh.faces.len() < 2 {
        return (OverlapCheck::Clear, None);
    }
    let Some(unit) = SiFrame::new(mesh.aabb()) else {
        return (OverlapCheck::Clear, None);
    };
    let xf = |p: Vec3| -> Vec3 {
        let q = unit.point(p);
        match &frame {
            Some(f) => Vec3::new(q.dot(f[0]), q.dot(f[1]), q.dot(f[2])),
            None => q,
        }
    };
    let aabb_eps = SI_AABB_EPS;

    // Transform vertices once (24 B/vert) and store only index triples (12 B/tri) instead of
    // copying 152 B `Tri` structs up front, avoiding the 2 GiB wasm32 single-allocation trap
    // above ~7M triangles (#817).
    let nv = mesh.verts.len();
    let xf_verts: Vec<Vec3> = mesh.verts.iter().map(|&p| xf(p)).collect();
    let est_tris: usize = mesh
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum();
    let mut tri_v: Vec<[u32; 3]> = Vec::with_capacity(est_tris);
    let mut cent_keys: Vec<[f32; 3]> = Vec::with_capacity(est_tris);

    let mut push_tri = |a: usize, b: usize, c: usize| {
        if a == b || b == c || c == a || a >= nv || b >= nv || c >= nv {
            return;
        }
        let (pa, pb, pc) = (xf_verts[a], xf_verts[b], xf_verts[c]);
        let e1 = pb - pa;
        let e2 = pc - pa;
        let max_e2 = e1.len_sq().max(e2.len_sq()).max((pc - pb).len_sq());
        if !max_e2.is_finite() || max_e2 <= 1e-24 {
            return;
        }
        let n = e1.cross(e2);
        if n.len_sq() < 1e-20 * max_e2 * max_e2 {
            return;
        }
        tri_v.push([a as u32, b as u32, c as u32]);
        let s = pa + pb + pc;
        cent_keys.push([s.x as f32, s.y as f32, s.z as f32]);
    };

    for (fi, f) in mesh.faces.iter().enumerate() {
        let fv = &f.verts;
        if fv.len() == 3 {
            push_tri(fv[0], fv[1], fv[2]);
        } else if fv.len() > 3 {
            for [a, b, c] in mesh.triangulate_face(fi) {
                push_tri(a, b, c);
            }
        }
    }

    let nt = tri_v.len();
    if nt < 2 {
        return (OverlapCheck::Clear, None);
    }

    let bvh = Bvh4::build(
        nt,
        |i| {
            let [a, b, c] = tri_v[i];
            let (pa, pb, pc) = (xf_verts[a as usize], xf_verts[b as usize], xf_verts[c as usize]);
            Aabb {
                min: pa.min(pb).min(pc),
                max: pa.max(pb).max(pc),
            }
        },
        |i| {
            let c = cent_keys[i];
            Vec3::new(c[0] as f64, c[1] as f64, c[2] as f64)
        },
    );
    drop(cent_keys);

    let mut work: u64 = 0;
    let mut verdict = OverlapCheck::Clear;
    let mut witness_out: Option<Vec3> = None;

    // Walk the BVH against itself so every overlapping leaf pair is tested once (#823).
    bvh.for_each_self_overlap_leaf_pair(aabb_eps, |la, lb, same_leaf| {
        for (p_idx, &id_a_u32) in la.iter().enumerate() {
            let q_start = if same_leaf { p_idx + 1 } else { 0 };
            let id_a = id_a_u32 as usize;
            let va_u32 = tri_v[id_a];
            let mut ta_cache: Option<Tri> = None;
            for &id_b_u32 in &lb[q_start..] {
                work = work.saturating_add(1);
                if work > budget {
                    verdict = OverlapCheck::Unverified;
                    return false;
                }
                let id_b = id_b_u32 as usize;
                let vb_u32 = tri_v[id_b];
                if va_u32[0] == vb_u32[0]
                    || va_u32[0] == vb_u32[1]
                    || va_u32[0] == vb_u32[2]
                    || va_u32[1] == vb_u32[0]
                    || va_u32[1] == vb_u32[1]
                    || va_u32[1] == vb_u32[2]
                    || va_u32[2] == vb_u32[0]
                    || va_u32[2] == vb_u32[1]
                    || va_u32[2] == vb_u32[2]
                {
                    continue;
                }
                let ta = match ta_cache {
                    Some(ref t) => t,
                    None => {
                        let Some(t) = Tri::from_verts_rel(
                            xf_verts[va_u32[0] as usize],
                            xf_verts[va_u32[1] as usize],
                            xf_verts[va_u32[2] as usize],
                        ) else {
                            break;
                        };
                        ta_cache.insert(t)
                    }
                };
                let (pb0, pb1, pb2) = (
                    xf_verts[vb_u32[0] as usize],
                    xf_verts[vb_u32[1] as usize],
                    xf_verts[vb_u32[2] as usize],
                );
                let bmin = pb0.min(pb1).min(pb2);
                let bmax = pb0.max(pb1).max(pb2);
                if bmax.x + aabb_eps < ta.aabb.min.x
                    || bmin.x - aabb_eps > ta.aabb.max.x
                    || bmax.y + aabb_eps < ta.aabb.min.y
                    || bmin.y - aabb_eps > ta.aabb.max.y
                    || bmax.z + aabb_eps < ta.aabb.min.z
                    || bmin.z - aabb_eps > ta.aabb.max.z
                {
                    continue;
                }
                let Some(tb) = Tri::from_verts_rel(pb0, pb1, pb2) else {
                    continue;
                };
                let va = [va_u32[0] as usize, va_u32[1] as usize, va_u32[2] as usize];
                let vb = [vb_u32[0] as usize, vb_u32[1] as usize, vb_u32[2] as usize];
                // Preserve canonical argument order (lower triangle index first) on borderline pairs.
                let overlaps = if id_a < id_b {
                    si_pair_overlaps(va, ta, vb, &tb)
                } else {
                    si_pair_overlaps(vb, &tb, va, ta)
                };
                if overlaps {
                    let witness = (mesh.verts[va[0]]
                        + mesh.verts[va[1]]
                        + mesh.verts[va[2]]
                        + mesh.verts[vb[0]]
                        + mesh.verts[vb[1]]
                        + mesh.verts[vb[2]])
                        * (1.0 / 6.0);
                    verdict = OverlapCheck::Overlap;
                    witness_out = Some(witness);
                    return false;
                }
            }
        }
        true
    });

    (verdict, witness_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nudge_scope_isolation_failure_and_nonfinite_measurement() {
        let event = ToolNudge {
            op_id: 1,
            attempt: 0,
            kind: ToolNudgeKind::ThinResultSuppressed,
            displacement: Some(0.25),
            failure_centroid: None,
            coplanar_plane: None,
            suggested_delta: None,
            op: None,
        };
        let (_, outer) = with_tool_nudge_report(|| {
            record_tool_nudge(event);
            let (_, inner) = with_tool_nudge_report(|| {
                record_tool_nudge(event);
                Ok::<(), String>(())
            })
            .expect("inner");
            assert_eq!(inner, vec![event]);
            let failed = with_tool_nudge_report(|| {
                record_tool_nudge(event);
                Err::<(), _>("discard")
            });
            assert!(failed.is_err());
            #[cfg(not(target_arch = "wasm32"))]
            {
                let unwind = std::panic::catch_unwind(|| {
                    let _ = with_tool_nudge_report::<(), String>(|| {
                        record_tool_nudge(event);
                        panic!("scope unwind")
                    });
                });
                assert!(unwind.is_err());
            }
            Ok::<(), String>(())
        })
        .expect("outer");
        assert_eq!(outer, vec![event]);
        let (_, next) = with_tool_nudge_report(|| Ok::<(), String>(())).expect("next");
        assert!(next.is_empty());
        assert!(tool_nudge_warning(&outer)
            .expect("warning")
            .contains("thin-result suppressions=1"));
        let unknown = ToolNudge {
            displacement: None,
            ..event
        };
        assert!(tool_nudge_warning(&[event, unknown])
            .expect("warning")
            .contains("displacement=unknown"));
        let mut a = PolyMesh::new();
        a.add_vert(Vec3::ZERO);
        let mut b = PolyMesh::new();
        b.add_vert(Vec3::new(3.0, 4.0, 0.0));
        assert_eq!(nudge_distance(&a, &b, Some((10.0, Vec3::ZERO))), Some(50.0));
        b.verts[0].x = f64::NAN;
        assert_eq!(nudge_distance(&a, &b, None), None);
    }

    #[test]
    fn point_in_tri_tolerance_is_a_distance_even_past_a_short_edge() {
        // A long sliver whose short edge, 1e-4 long, closes it at x = 1.
        let t = Tri::from_verts(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1e-4, 0.0),
        )
        .unwrap();
        assert!(point_in_tri_3d(Vec3::new(0.999, 0.5e-4, 0.0), &t));
        // 1e-4 past the short edge, within the wedge of the long ones: outside.
        assert!(!point_in_tri_3d(Vec3::new(1.0001, 0.5e-4, 0.0), &t));
        // 1e-3 past its sharp corner, within 1e-7 of both long edges' lines: outside.
        assert!(!point_in_tri_3d(Vec3::new(-1e-3, -0.5e-7, 0.0), &t));
        // Within 1e-7 of an edge: in.
        assert!(point_in_tri_3d(Vec3::new(0.5, -0.5e-7, 0.0), &t) && point_in_tri_3d(Vec3::new(-0.5e-7, 0.0, 0.0), &t));
    }

    #[test]
    fn local_and_global_booleans_give_the_same_vertex_colors() {
        // A painted sphere (512 faces, enough to localize) with a small box added at its top.
        let sphere = crate::primitives::make_sphere(1.0, 32, 16, 1);
        let params = crate::ops::VColorParams {
            low: Some([0.9, 0.2, 0.1, 1.0]),
            high: Some([0.1, 0.3, 0.9, 1.0]),
            ..Default::default()
        };
        let a = crate::ops::op_vcolor(&sphere, &params).unwrap();
        let mut b = crate::primitives::make_box(0.3, 0.3, 0.3, 2);
        b.translate(Vec3::new(0.1, 0.0, 0.95));
        let (local, prov, _) =
            boolean_op_unchecked_core(OperandA::Borrowed(&a), &b, BoolOp::Union, Some("box"), 3, true).unwrap();
        assert!(prov.kept_prefix > 0, "the local splice ran");
        let mut prep = PreparedCsgA::with_faces(&a, &b, &NormFrame::IDENTITY, None);
        let (global, bad) = prep.run(&b, BoolOp::Union, Some("bool:box"), 3);
        assert_eq!(bad, 0);
        // Every corner of a face from the sphere has a color, and both results give each position
        // the same one.
        let corners = |m: &PolyMesh| {
            let mut out: Vec<([i64; 3], [f32; 4])> = Vec::new();
            for f in m.faces.iter().filter(|f| !f.tags.iter().any(|t| t.as_str() == "bool:box")) {
                assert_eq!(f.colors.len(), f.verts.len());
                for (&vi, &c) in f.verts.iter().zip(&f.colors) {
                    let p = m.verts[vi];
                    out.push(([p.x, p.y, p.z].map(|x| (x * 1e6).round() as i64), c));
                }
            }
            out.sort_by_key(|e| e.0);
            out
        };
        let (cl, cg) = (corners(&local), corners(&global));
        let mut matched = 0;
        for (k, c) in &cg {
            if let Ok(i) = cl.binary_search_by_key(k, |e| e.0) {
                assert!((0..4).all(|j| (cl[i].1[j] - c[j]).abs() < 1e-5), "{:?} vs {c:?}", cl[i].1);
                matched += 1;
            }
        }
        assert!(matched > cg.len() / 2, "{matched} of {} corners found in both", cg.len());
    }

    #[test]
    fn actionable_bad_edge_pair_and_self_intersection_diagnostics() {
        // 1. Open box missing top face at z = +0.5 -> pinpoints centroid & coplanar plane
        let mut open_box = crate::primitives::make_box(2.0, 2.0, 1.0, 1);
        open_box.faces.retain(|f| !f.tags.iter().any(|t| t == "top"));
        let bad_diag = diagnose_bad_edges(&open_box).expect("open box must report bad edges");
        assert!(bad_diag.contains("at (0.000, 0.000, 0.500)"), "{bad_diag}");
        assert!(bad_diag.contains("coplanar at z=0.500"), "{bad_diag}");
        assert!(bad_diag.contains("extend cutter/overlap past z=0.500"), "{bad_diag}");

        // Scene::set_part surfaces the diagnostic in InvariantViolation
        let mut scene = crate::scene::Scene::new();
        scene.strict_manifold = true;
        let err = scene.set_part("open", open_box).unwrap_err().to_string();
        assert!(err.contains("invariant violation on 'open'"), "{err}");
        assert!(err.contains("coplanar at z=0.500"), "{err}");

        // 2. Coplanar boolean pair detection
        let plate = crate::primitives::make_box(4.0, 2.0, 0.4, 1);
        let cutter = crate::primitives::make_cylinder(0.5, 0.4, 24, 2);
        let pair_diag = diagnose_boolean_pair(&plate, &cutter, BoolOp::Difference)
            .expect("coplanar caps must be diagnosed");
        assert!(pair_diag.contains("z=-0.200 (min)") && pair_diag.contains("z=0.200 (max)"), "{pair_diag}");
        assert!(pair_diag.contains("extend cutter past coplanar face"), "{pair_diag}");

        // 3. Self-intersecting mesh witness coordinates in Scene::set_part (folded 3-ring loft passes through bottom)
        let sq = vec![(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let mut pinched = crate::primitives::make_loft(&[(0.0, sq.clone()), (1.0, sq.clone()), (2.0, sq)], 4, 2)
            .expect("loft builds 3-ring box");
        for v in &mut pinched.verts {
            if v.z > 1.5 {
                v.z = -0.5;
            }
        }
        let (ov, witness) = check_self_intersections_with_witness(&pinched, SELF_INTERSECTION_BUDGET);
        assert_eq!(ov, OverlapCheck::Overlap);
        let pt = witness.expect("expected self-intersection witness point");
        assert!(pt.is_finite() && pt.len() < 2.0, "unexpected witness {pt:?}");
        let err2 = scene.set_part("pinched", pinched).unwrap_err().to_string();
        assert!(err2.contains("self-intersecting surface") && err2.contains("near ("), "{err2}");
    }

    #[test]
    fn open_imported_surface_gets_a_solidify_hint_not_a_cutter_hint() {
        // A one-triangle OBJ: three boundary edges that came from the file, not from a boolean.
        let tri = crate::import::read_obj_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
        let diag = diagnose_bad_edges(&tri).expect("an open triangle has bad edges");
        assert!(diag.contains("at (0.333, 0.333, 0.000) [3 bad edges, coplanar at z=0.000"), "{diag}");
        assert!(diag.contains("| solidify(t)") && !diag.contains("cutter"), "{diag}");
        let mut scene = crate::scene::Scene::new();
        scene.strict_manifold = true;
        let err = scene.set_part("p", tri).unwrap_err().to_string();
        assert!(err.contains("| solidify(t)") && !err.contains("cutter"), "{err}");

        // An imported box with no top: the same hint, with the plane still named.
        let open_box = crate::import::read_obj_bytes(
            b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
              f 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
        )
        .unwrap();
        let diag = diagnose_bad_edges(&open_box).expect("an open box has bad edges");
        assert!(diag.contains("coplanar at z=1.000") && diag.contains("| solidify(t)") && !diag.contains("cutter"), "{diag}");

        // Bad edges that touch a face Sculta made (a boolean seam) keep the cutter hint.
        let mut mixed = open_box;
        let seam = mixed.faces.iter().position(|f| f.verts.iter().any(|&v| mixed.verts[v].z > 0.5)).unwrap();
        mixed.faces[seam].tags.clear();
        let diag = diagnose_bad_edges(&mixed).expect("still open");
        assert!(diag.contains("extend cutter/overlap past z=1.000"), "{diag}");

        // Three imported triangles on one edge: non-manifold, not open, so solidify is not the answer.
        let fin = crate::import::read_obj_bytes(b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 -1 0\nv 0 0 1\nf 1 2 3\nf 2 1 4\nf 1 2 5\n").unwrap();
        let diag = diagnose_bad_edges(&fin).expect("a fin of three triangles has bad edges");
        assert!(diag.contains("more than two faces") && !diag.contains("solidify"), "{diag}");

        let flipped = crate::import::read_obj_bytes(
            b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 4 3\n",
        ).unwrap();
        let diag = diagnose_bad_edges(&flipped).unwrap();
        assert!(diag.contains("face winding") && !diag.contains("cutter") && !diag.contains("solidify"), "{diag}");
    }
}
