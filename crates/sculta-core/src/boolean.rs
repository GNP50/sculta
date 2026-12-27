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

/// Precomputed outward-rounded `f32` inverse-direction intervals for [`INSIDE_RAYS`], avoiding
/// 6 `f64_to_f32_down`/`up` calls per `point_inside` query.
static INSIDE_RAYS_INV32: std::sync::LazyLock<[([f32; 3], [f32; 3]); 2]> =
    std::sync::LazyLock::new(|| {
        INSIDE_RAYS.map(|(_, inv)| {
            (
                [
                    crate::bvh4::f64_to_f32_down(inv.x * (1.0 - 2.0e-6)),
                    crate::bvh4::f64_to_f32_down(inv.y * (1.0 - 2.0e-6)),
                    crate::bvh4::f64_to_f32_down(inv.z * (1.0 - 2.0e-6)),
                ],
                [
                    crate::bvh4::f64_to_f32_up(inv.x * (1.0 + 2.0e-6)),
                    crate::bvh4::f64_to_f32_up(inv.y * (1.0 + 2.0e-6)),
                    crate::bvh4::f64_to_f32_up(inv.z * (1.0 + 2.0e-6)),
                ],
            )
        })
    });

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
        #[cfg(not(target_arch = "wasm32"))]
        let bvh = Bvh4::build_parallel(tris.len(), |i| tris[i].aabb, |i| tris[i].center_sum());
        #[cfg(target_arch = "wasm32")]
        let bvh = Bvh4::build(tris.len(), |i| tris[i].aabb, |i| tris[i].center_sum());
        Self::from_bvh(bvh)
    }

    /// Build a [`TriBvh`] with 16-byte `f32` centroid keys for order-independent boolean
    /// self-intersection checks (`certify_from_operand`, `self_intersection_pass`).
    fn build_si(tris: &[Tri]) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let bvh = Bvh4::build_parallel_f32(tris.len(), |i| tris[i].aabb, |i| tris[i].center_sum());
        #[cfg(target_arch = "wasm32")]
        let bvh = Bvh4::build_f32(tris.len(), |i| tris[i].aabb, |i| tris[i].center_sum());
        Self::from_bvh(bvh)
    }

    fn from_bvh(bvh: Bvh4) -> Self {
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
        let inv32 = &*INSIDE_RAYS_INV32;
        for (ri, &(ray_dir, inv_dir)) in INSIDE_RAYS.iter().enumerate() {
            let mut hits = 0u32;
            let (inv_lo, inv_hi) = inv32[ri];
            // On ARM64 the out-of-line callback reloads the ray and tolerances for
            // every short leaf. Keep them in the traversal loop across leaves.
            let completed = self.bvh.traverse_pos_ray_inv32(
                p_lo,
                p_hi,
                inv_lo,
                inv_hi,
                #[cfg_attr(target_arch = "aarch64", inline(always))]
                |leaf| {
                    let mut visit = |lt: &Tri| {
                        match ray_tri_intersect(p, ray_dir, lt.v[0], lt.v[1], lt.v[2]) {
                            RayHit::Hit => hits += 1,
                            RayHit::Graze => return false,
                            RayHit::Miss => {}
                        }
                        true
                    };
                    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                    let leaf = if uniform {
                        let mut rem = leaf;
                        while let [a, b, tail @ ..] = rem {
                            let a = &tris[*a as usize];
                            let b = &tris[*b as usize];
                            let mask = ray_pair_mask(p_lo, p_hi, inv_dir, &a.aabb, &b.aabb);
                            if mask & 1 != 0 && !visit(a) {
                                return false;
                            }
                            if mask & 2 != 0 && !visit(b) {
                                return false;
                            }
                            rem = tail;
                        }
                        rem
                    } else {
                        leaf
                    };
                    for &ti in leaf {
                        let lt = &tris[ti as usize];
                        let hit_bb = if uniform {
                            ray_hits_aabb_preshifted(p_lo, p_hi, inv_dir, &lt.aabb)
                        } else {
                            ray_hits_aabb_padded(p, inv_dir, &lt.aabb, aabb_ray_pad(&lt.aabb))
                        };
                        if hit_bb && !visit(lt) {
                            return false;
                        }
                    }
                    true
                },
            );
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

/// Compute two positive-ray slab tests using the same f64 endpoints as the scalar path.
/// Each result bit corresponds to a triangle in leaf order.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn ray_pair_mask(p_lo: Vec3, p_hi: Vec3, inv_d: Vec3, a: &Aabb, b: &Aabb) -> u8 {
    use core::arch::aarch64::{
        vcgeq_f64, vdupq_n_f64, vgetq_lane_u64, vld1q_f64, vmaxnmq_f64, vminnmq_f64, vmulq_f64,
        vpmaxnmq_f64, vpminnmq_f64, vsetq_lane_f64, vsubq_f64, vzip1q_f64, vzip2q_f64,
    };

    let pair = |x, y| {
        // SAFETY: NEON is enabled by the target configuration.
        let low = unsafe { vdupq_n_f64(x) };
        // SAFETY: NEON is enabled and lane 1 is in bounds.
        unsafe { vsetq_lane_f64::<1>(y, low) }
    };
    let load2 = |bb: &Aabb, off: usize| {
        let ptr = (bb as *const Aabb).cast::<f64>().wrapping_add(off);
        // SAFETY: NEON is enabled, `Aabb` is `#[repr(C)]` with 6 contiguous `f64`s
        // (`min.{x,y,z}`, `max.{x,y,z}`), and `off` is `0`, `2`, or `4`.
        unsafe { vld1q_f64(ptr) }
    };
    let p_xy = pair(p_lo.x, p_lo.y);
    let d_xy = pair(inv_d.x, inv_d.y);
    let p_zx = pair(p_lo.z, p_hi.x);
    let d_zx = pair(inv_d.z, inv_d.x);
    let p_yz = pair(p_hi.y, p_hi.z);
    let d_yz = pair(inv_d.y, inv_d.z);
    let slab = |v, p, d| {
        // SAFETY: NEON is enabled. Match the scalar subtraction before scaling.
        let delta = unsafe { vsubq_f64(v, p) };
        // SAFETY: NEON is enabled.
        unsafe { vmulq_f64(delta, d) }
    };
    let axy = slab(load2(a, 0), p_xy, d_xy);
    let bxy = slab(load2(b, 0), p_xy, d_xy);
    let azx = slab(load2(a, 2), p_zx, d_zx);
    let bzx = slab(load2(b, 2), p_zx, d_zx);
    let ayz = slab(load2(a, 4), p_yz, d_yz);
    let byz = slab(load2(b, 4), p_yz, d_yz);
    // Pairwise reductions put one triangle in each lane.
    // SAFETY: NEON is enabled.
    let xy_max = unsafe { vpmaxnmq_f64(axy, bxy) };
    // SAFETY: NEON is enabled. The first lane of each middle pair is min.z.
    let z_min = unsafe { vzip1q_f64(azx, bzx) };
    // SAFETY: NEON is enabled.
    let near = unsafe { vmaxnmq_f64(xy_max, z_min) };
    // SAFETY: NEON is enabled. The second lane of each middle pair is max.x.
    let x_max = unsafe { vzip2q_f64(azx, bzx) };
    // SAFETY: NEON is enabled.
    let yz_min = unsafe { vpminnmq_f64(ayz, byz) };
    // SAFETY: NEON is enabled.
    let far = unsafe { vminnmq_f64(x_max, yz_min) };
    // SAFETY: NEON is enabled.
    let zero = unsafe { vdupq_n_f64(0.0) };
    // SAFETY: NEON is enabled.
    let start = unsafe { vmaxnmq_f64(near, zero) };
    // SAFETY: NEON is enabled.
    let hit = unsafe { vcgeq_f64(far, start) };
    // SAFETY: NEON is enabled and the vector contains two lanes.
    let first = unsafe { vgetq_lane_u64::<0>(hit) };
    // SAFETY: NEON is enabled and lane 1 exists.
    let second = unsafe { vgetq_lane_u64::<1>(hit) };
    (first as u8 & 1) | (second as u8 & 2)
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

// On ARM64 keep the ray and triangle coordinates in registers across the leaf test.
#[cfg_attr(target_arch = "aarch64", inline(always))]
#[cfg_attr(not(target_arch = "aarch64"), inline)]
fn ray_tri_intersect(orig: Vec3, dir: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> RayHit {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    let sa = a.abs();
    if sa < 1e-11 {
        // Ray parallel to triangle plane
        let dist = (orig - v0).dot(e1.cross(e2).normalized()).abs();
        return if dist < 1e-7 { RayHit::Graze } else { RayHit::Miss };
    }
    // Defer the 10-cycle `1.0 / a` division until conservative sign-flipped bounds pass.
    // A 1e-5 margin (10x wider than 1e-6) guarantees zero false rejects near Hit/Graze
    // boundaries, and NaN never satisfies `<`/`>`, falling through to the exact division path.
    let s = orig - v0;
    let su = s.dot(h);
    let signed_u = if a > 0.0 { su } else { -su };
    let lo_lim = -1e-5 * sa;
    let hi_lim = (1.0 + 1e-5) * sa;
    if signed_u < lo_lim || signed_u > hi_lim {
        return RayHit::Miss;
    }
    let q = s.cross(e1);
    let sv = dir.dot(q);
    let signed_v = if a > 0.0 { sv } else { -sv };
    if signed_v < lo_lim || signed_u + signed_v > (1.0 + 2e-5) * sa {
        return RayHit::Miss;
    }
    let st = e2.dot(q);
    let signed_t = if a > 0.0 { st } else { -st };
    if signed_t < lo_lim {
        return RayHit::Miss;
    }
    let f = 1.0 / a;
    let u = f * su;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return RayHit::Miss;
    }
    let v = f * sv;
    let uv = u + v;
    let t = f * st;
    // Both v and t use the same lower bounds for misses and grazes.
    let min_vt = t.min(v);
    if min_vt < -1e-6 || uv > 1.0 + 1e-6 {
        return RayHit::Miss;
    }
    if min_vt.min(u) < 1e-6 || uv > 1.0 - 1e-6 {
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

/// Project onto one axis, preserving `Vec3::dot`'s operation order at plane boundaries.
#[inline]
fn project_vertices(v: &[Vec3; 3], axis: Vec3) -> [f64; 3] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vaddq_f64, vgetq_lane_f64, vld3q_f64, vmulq_n_f64};

        // SAFETY: Vec3 is repr(C) with three contiguous f64 fields. LD3 reads
        // the first two vertices and deinterleaves them into x, y and z pairs.
        let p = unsafe { vld3q_f64(v.as_ptr().cast()) };
        // SAFETY: NEON is enabled. Keep multiplication separate from addition.
        let x = unsafe { vmulq_n_f64(p.0, axis.x) };
        // SAFETY: NEON is enabled.
        let y = unsafe { vmulq_n_f64(p.1, axis.y) };
        // SAFETY: NEON is enabled.
        let z = unsafe { vmulq_n_f64(p.2, axis.z) };
        // SAFETY: NEON is enabled.
        let xy = unsafe { vaddq_f64(x, y) };
        // SAFETY: NEON is enabled.
        let dot = unsafe { vaddq_f64(xy, z) };
        // SAFETY: NEON is enabled and both lane indices are in range.
        let a = unsafe { vgetq_lane_f64::<0>(dot) };
        // SAFETY: NEON is enabled and lane 1 exists.
        let b = unsafe { vgetq_lane_f64::<1>(dot) };
        [a, b, axis.dot(v[2])]
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        v.map(|p| axis.dot(p))
    }
}

/// All three vertices must be strictly beyond the tolerance on the same side.
/// Check magnitudes separately so signed zeros and NaNs never count as separated.
#[inline]
fn separated_by_plane([a, b, c]: [f64; 3]) -> bool {
    let same_side = (a.is_sign_negative() == b.is_sign_negative())
        & (a.is_sign_negative() == c.is_sign_negative());
    (a.abs() > PLANE_EPS) & (b.abs() > PLANE_EPS) & (c.abs() > PLANE_EPS) & same_side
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

/// Compact 28-byte conservative `f32` AABB + pool index for streaming plane-clip rejection
/// without moving 208-byte `PolyVerts` across cuts that do not touch the polygon.
#[derive(Clone, Copy)]
struct PolySlot {
    min: [f32; 3],
    max: [f32; 3],
    idx: u32,
}

impl PolySlot {
    #[inline(always)]
    fn from_aabb(bb: &Aabb, idx: u32) -> Self {
        Self {
            min: [
                crate::bvh4::f64_to_f32_down(bb.min.x),
                crate::bvh4::f64_to_f32_down(bb.min.y),
                crate::bvh4::f64_to_f32_down(bb.min.z),
            ],
            max: [
                crate::bvh4::f64_to_f32_up(bb.max.x),
                crate::bvh4::f64_to_f32_up(bb.max.y),
                crate::bvh4::f64_to_f32_up(bb.max.z),
            ],
            idx,
        }
    }

    #[inline(always)]
    fn disjoint_f32(&self, cmin: [f32; 3], cmax: [f32; 3]) -> bool {
        self.max[0] < cmin[0]
            || self.min[0] > cmax[0]
            || self.max[1] < cmin[1]
            || self.min[1] > cmax[1]
            || self.max[2] < cmin[2]
            || self.min[2] > cmax[2]
    }
}

/// Split a convex polygon in `poly_pool[slot.idx]` by plane `(n, w)` ONLY IF its AABB overlaps
/// `cut_aabb` AND its cut segment along `line_dir` overlaps `[seg_lo, seg_hi]` (within `1e-5`).
/// Polygons that do not split remain untouched in `poly_pool` with zero `PolyVerts` copies.
#[inline]
fn split_poly_slot_guarded(
    slot: PolySlot,
    cut: &CutPlane,
    poly_pool: &mut Vec<PolyVerts>,
    poly_aabbs: &mut Vec<Aabb>,
    out: &mut Vec<PolySlot>,
) {
    let idx = slot.idx as usize;
    let p_bb = poly_aabbs[idx];
    if !p_bb.overlaps(&cut.aabb, 1e-5) {
        out.push(slot);
        return;
    }
    let poly = &poly_pool[idx];
    let len = poly.len();
    let mut has_pos = false;
    let mut has_neg = false;
    let mut dists: SmallVec<[f64; 8]> = SmallVec::with_capacity(len);
    for &v in poly {
        let d = cut.n.dot(v) - cut.w;
        dists.push(d);
        if d > PLANE_EPS {
            has_pos = true;
        } else if d < -PLANE_EPS {
            has_neg = true;
        }
    }
    if !(has_pos && has_neg) {
        out.push(slot);
        return;
    }

    // Fast pre-check: compute the cut interval [p_lo, p_hi] AND cache crossing points so we never divide/lerp twice!
    let mut p_lo = f64::INFINITY;
    let mut p_hi = f64::NEG_INFINITY;
    let mut crossings: SmallVec<[(usize, Vec3); 2]> = SmallVec::new();
    for i in 0..len {
        let di = dists[i];
        if di.abs() <= PLANE_EPS {
            let t = cut.line_dir.dot(poly[i]);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
        let j = if i + 1 < len { i + 1 } else { 0 };
        let dj = dists[j];
        if (di > PLANE_EPS && dj < -PLANE_EPS) || (di < -PLANE_EPS && dj > PLANE_EPS) {
            let s = (di / (di - dj)).clamp(0.0, 1.0);
            let p = poly[i].lerp(poly[j], s);
            crossings.push((i, p));
            let t = cut.line_dir.dot(p);
            p_lo = p_lo.min(t);
            p_hi = p_hi.max(t);
        }
    }
    if p_hi < cut.seg_lo - 1e-5 || p_lo > cut.seg_hi + 1e-5 {
        out.push(slot);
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
    match (front.len() >= 3, back.len() >= 3) {
        (true, true) => {
            poly_pool[idx] = front;
            poly_aabbs[idx] = f_bb;
            out.push(PolySlot::from_aabb(&f_bb, slot.idx));
            let new_idx = poly_pool.len() as u32;
            poly_pool.push(back);
            poly_aabbs.push(b_bb);
            out.push(PolySlot::from_aabb(&b_bb, new_idx));
        }
        (true, false) => {
            poly_pool[idx] = front;
            poly_aabbs[idx] = f_bb;
            out.push(PolySlot::from_aabb(&f_bb, slot.idx));
        }
        (false, true) => {
            poly_pool[idx] = back;
            poly_aabbs[idx] = b_bb;
            out.push(PolySlot::from_aabb(&b_bb, slot.idx));
        }
        (false, false) => {}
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
#[expect(
    clippy::too_many_arguments,
    reason = "local plane-splitting stage using reusable thread-local polygon pool buffers"
)]
fn subdivide_tri_local(
    ta: &Tri,
    cands: &[u32],
    other_tris: &[Tri],
    poly_pool: &mut Vec<PolyVerts>,
    poly_aabbs: &mut Vec<Aabb>,
    poly_a: &mut Vec<PolySlot>,
    poly_b: &mut Vec<PolySlot>,
    cuts: &mut Vec<CutPlane>,
    coplanar_cands: &mut Vec<u32>,
) -> bool {
    poly_pool.clear();
    poly_aabbs.clear();
    poly_a.clear();
    cuts.clear();
    coplanar_cands.clear();

    for &ci in cands {
        let tb = &other_tris[ci as usize];
        // `query_aabb` returns all 1..4 triangles sharing a hit BVH leaf box; skip individual
        // non-overlapping triangles before projecting vertices onto `ta`'s plane.
        if !ta.aabb.overlaps(&tb.aabb, 1e-5) {
            continue;
        }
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
    poly_pool.push(init);
    poly_aabbs.push(ta.aabb);
    poly_a.push(PolySlot::from_aabb(&ta.aabb, 0));

    let mut did_split = false;
    for cut in cuts.iter() {
        // Hard OOM guard on pathological/self-intersecting fuzzed meshes
        if poly_a.len() >= 4096 {
            break;
        }
        let cmin = [
            crate::bvh4::f64_to_f32_down(cut.aabb.min.x - 1e-5),
            crate::bvh4::f64_to_f32_down(cut.aabb.min.y - 1e-5),
            crate::bvh4::f64_to_f32_down(cut.aabb.min.z - 1e-5),
        ];
        let cmax = [
            crate::bvh4::f64_to_f32_up(cut.aabb.max.x + 1e-5),
            crate::bvh4::f64_to_f32_up(cut.aabb.max.y + 1e-5),
            crate::bvh4::f64_to_f32_up(cut.aabb.max.z + 1e-5),
        ];
        let prev_len = poly_a.len();
        poly_b.clear();
        for &slot in poly_a.iter() {
            if slot.disjoint_f32(cmin, cmax) {
                poly_b.push(slot);
            } else {
                split_poly_slot_guarded(slot, cut, poly_pool, poly_aabbs, poly_b);
            }
        }
        if poly_b.len() > prev_len {
            did_split = true;
        }
        std::mem::swap(poly_a, poly_b);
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
        if (c.w - w).abs() < 1e-6 && c.n.dot(n) > 1.0 - 1e-8 {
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

/// Bounded 3-slot pool of warm `Vec<Tri>` buffers (`<= 16,384` tris each) shared between
/// `extract_tris` and `PreparedCsgA` so medium allocations (`~450 KiB`) skip repeated macOS
/// `medium_malloc` + `madvise` kernel round-trips across booleans.
static TRIS_POOL: std::sync::Mutex<Vec<Vec<Tri>>> = std::sync::Mutex::new(Vec::new());

fn take_tri_buf(cap: usize) -> Vec<Tri> {
    if let Ok(mut pool) = TRIS_POOL.try_lock() {
        if let Some(mut v) = pool.pop() {
            v.clear();
            v.reserve(cap);
            return v;
        }
    }
    Vec::with_capacity(cap)
}

fn recycle_tri_buf(mut v: Vec<Tri>) {
    v.clear();
    if v.capacity() >= 256 && v.capacity() <= 16_384 {
        if let Ok(mut pool) = TRIS_POOL.try_lock() {
            if pool.len() < 3 {
                pool.push(v);
            }
        }
    }
}

thread_local! {
    static OUT_TRIS_SCRATCH: std::cell::RefCell<Vec<OutTri>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_out_tris_buf(cap: usize) -> Vec<OutTri> {
    OUT_TRIS_SCRATCH.with(|cell| {
        let mut v = cell.take();
        v.clear();
        v.reserve(cap);
        v
    })
}

fn recycle_out_tris_buf(mut v: Vec<OutTri>) {
    v.clear();
    if v.capacity() <= 32_768 {
        OUT_TRIS_SCRATCH.with(|cell| {
            *cell.borrow_mut() = v;
        });
    }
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
    let nf = mesh.faces.len();
    let emit_face = |fi: usize, tid: u32, out: &mut Vec<Tri>, meta: &mut Vec<TriMeta>| {
        let f = &mesh.faces[fi];
        let (mat_id, surface) = remap_face_refs(f, mat_remap, surf_offset);
        let tm = TriMeta {
            tag_idx: tid,
            mat_id,
            surface,
            lineage: f.lineage,
        };
        if let &[a, b, c] = f.verts.as_slice() {
            if let Some(tri) = Tri::from_verts(
                nf_frame.to_norm(mesh.verts[a]),
                nf_frame.to_norm(mesh.verts[b]),
                nf_frame.to_norm(mesh.verts[c]),
            ) {
                out.push(tri);
                meta.push(tm);
            }
        } else {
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
    };

    let cap = nf * 2;
    let mut out = take_tri_buf(cap);
    let mut meta = Vec::with_capacity(cap);
    let mut last: Option<(usize, u32, u32)> = None;
    for (fi, f) in mesh.faces.iter().enumerate() {
        let face_op_id = override_op_id.unwrap_or(f.op_id);
        let tid = if let Some((prev_fi, prev_op, prev_tid)) = last {
            if prev_op == face_op_id && mesh.faces[prev_fi].tags.as_slice() == f.tags.as_slice() {
                prev_tid
            } else {
                let t = intern_tags(&f.tags, extra_tag, face_op_id, tag_table);
                last = Some((fi, face_op_id, t));
                t
            }
        } else {
            let t = intern_tags(&f.tags, extra_tag, face_op_id, tag_table);
            last = Some((fi, face_op_id, t));
            t
        };
        let tid = ColorSrc::intern(mesh, fi, nf_frame, tid, color_srcs);
        emit_face(fi, tid, &mut out, &mut meta);
    }
    (out, meta)
}

/// Where triangle `v` meets a plane (signed vertex distances `d`), as the extent of those points
/// along a line: `(lo, lo_ref, hi, hi_ref)` with params `t = dir . p`, from the vertices'
/// projections `pv`. A ref is a vertex (`0..3`) or an edge crossing (`3 + edge`); only the two
/// end points a segment keeps are then built in 3D by [`plane_meet_point`].
/// Call only after [`separated_by_plane`] returns false for these distances.
#[inline(always)]
fn plane_meet_extent(d: [f64; 3], pv: [f64; 3]) -> Option<(f64, u8, f64, u8)> {
    if (d[0].abs() > PLANE_EPS) & (d[1].abs() > PLANE_EPS) & (d[2].abs() > PLANE_EPS) {
        // The caller has ruled out separation. With no vertex in the tolerance
        // band, exactly two edges cross the plane.
        let [a, b, c] = d.map(f64::is_sign_negative);
        debug_assert!((a != b) | (a != c));
        // Keep the indices constant so both projections can stay in registers.
        // In cyclic order the first crossing is 01 or 12, the last 12 or 20.
        let cross = |u: usize, v: usize| pv[u] + (pv[v] - pv[u]) * (d[u] / (d[u] - d[v]));
        let first = if a == b { (cross(1, 2), 4) } else { (cross(0, 1), 3) };
        let last = if a == c { (cross(1, 2), 4) } else { (cross(2, 0), 5) };
        if first.0.is_finite() && last.0.is_finite() {
            // Strict comparisons retain the first edge for ties, including signed zero.
            let lo = if last.0 < first.0 { last } else { first };
            let hi = if last.0 > first.0 { last } else { first };
            return Some((lo.0, lo.1, hi.0, hi.1));
        }
    }

    plane_meet_extent_general(d, pv)
}

#[cold]
fn plane_meet_extent_general(d: [f64; 3], pv: [f64; 3]) -> Option<(f64, u8, f64, u8)> {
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

/// Split edges longer than the positive finite `split_len` into equal pieces if they touch
/// the other operand's bounds. Skip seam edges of a localized rebuild. Starting from the
/// lexicographically smaller endpoint gives both adjacent triangles bit-identical points,
/// keeping the rebuilt region graded to the tool without introducing T-junctions.
fn long_edge_points(t: &Tri, split_len: f64, near: &Aabb, fz: &Frozen, out: &mut SmallVec<[Vec3; 16]>) {
    out.clear();
    // The box diagonal bounds all three edges. Compare lengths just as the
    // edge loop does so rounding at the split threshold stays identical.
    if (t.aabb.max - t.aabb.min).len() <= split_len {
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
        // `query_aabb` returns all 1..4 triangles sharing a hit BVH leaf box; skip individual
        // non-overlapping triangles before projecting vertices onto `t`'s plane.
        if !t.aabb.overlaps(&tb.aabb, 1e-5) {
            continue;
        }
        let d = project_vertices(&tb.v, t.normal).map(|x| x - t.w);
        if separated_by_plane(d) {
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
        let e = project_vertices(&t.v, tb.normal).map(|x| x - tb.w);
        if separated_by_plane(e) {
            continue;
        }
        let dir = t.normal.cross(tb.normal);
        let dl = dir.len();
        if dl < ARR_MIN_SIN {
            // Planes meeting at a grazing angle: the meeting line is ill-conditioned.
            return false;
        }
        let dir = dir / dl;
        // Both projections are independent of the edge crossings.
        let pa = project_vertices(&t.v, dir);
        let pb = project_vertices(&tb.v, dir);
        let Some((alo, alr, ahi, ahr)) = plane_meet_extent(e, pa) else {
            continue;
        };
        let Some((blo, blr, bhi, bhr)) = plane_meet_extent(d, pb) else {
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
        if hi_t - lo_t <= 0.5 * ARR_MERGE || (hi_p - lo_p).len_sq() <= ARR_MERGE * ARR_MERGE {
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
    #[inline(always)]
    fn vec3_bit_slot(p: Vec3) -> usize {
        let mut h = p.x.to_bits()
            ^ p.y.to_bits().rotate_left(21)
            ^ p.z.to_bits().rotate_left(42);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        ((h ^ (h >> 33)) as usize) & 511
    }
    // Inserted points, merged within the weld distance, with the CDT index of each.
    // For normal triangles (`<= 256` endpoints), keep the 512-slot exact-bit `end_hash` table
    // (`<= 50.6%` load factor) plus `end_u` NEON scan with zero heap allocation. For dense
    // arrangements (`> 256` endpoints, up to `ARR_MAX_POINTS = 4096`, #763), switch to a 3D
    // spatial hash grid so lookups stay O(1) without overflowing the 512-slot `end_hash`.
    let total_inputs = steiner.len().saturating_add(segs.len().saturating_mul(2));
    let use_grid = total_inputs > 256;
    let inv_merge = 1.0 / ARR_MERGE;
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
    let ends = &mut scratch.ends;
    let end_u = &mut scratch.end_u;
    let end_hash = &mut scratch.end_hash;
    ends.clear();
    end_u.clear();
    let gen_tag = if !use_grid {
        scratch.end_hash_gen = scratch.end_hash_gen.wrapping_add(1);
        if scratch.end_hash_gen == 0 {
            end_hash.fill(0);
            scratch.end_hash_gen = 1;
        }
        let tag = u32::from(scratch.end_hash_gen) << 16;
        for (k, &v) in t.v.iter().enumerate() {
            let mut s = vec3_bit_slot(v);
            while (end_hash[s] & 0xFFFF_0000) == tag {
                s = (s + 1) & 511;
            }
            end_hash[s] = tag | (k as u32);
            ends.push((v, k as u32));
            end_u.push(comp(v, ax));
        }
        tag
    } else {
        for (k, &v) in t.v.iter().enumerate() {
            ends.push((v, k as u32));
            end_u.push(comp(v, ax));
        }
        // Multi-cutter batch fast reject: when a giant face intersects enough segments to possibly
        // exceed `ARR_MAX_POINTS`, count unique welded points first before spending thousands of
        // incremental CDT insertions + edge flips that would only be discarded on overflow.
        if segs.len().saturating_add(steiner.len()) >= ARR_MAX_POINTS {
            let mut unique_cnt = 3usize;
            let merge_sq_pre = ARR_MERGE * ARR_MERGE;
            let mut pre_grid: FastMap<(i64, i64, i64), SmallVec<[usize; 2]>> =
                crate::fasthash::map_with_capacity(ARR_MAX_POINTS);
            for (idx, &(v, _)) in ends.iter().enumerate() {
                if let Some(c) = cell_of(v) {
                    pre_grid.entry(c).or_default().push(idx);
                }
            }
            let mut probe_add = |p: Vec3| -> bool {
                if let Some((cx, cy, cz)) = cell_of(p) {
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if let Some(bucket) = pre_grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                    for &ei in bucket {
                                        if (ends[ei].0 - p).len_sq() <= merge_sq_pre {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if unique_cnt >= ARR_MAX_POINTS {
                        return false;
                    }
                    let ei = ends.len();
                    ends.push((p, unique_cnt as u32));
                    end_u.push(comp(p, ax));
                    pre_grid.entry((cx, cy, cz)).or_default().push(ei);
                    unique_cnt += 1;
                    true
                } else {
                    let pu = comp(p, ax);
                    for (i, &eu) in end_u.iter().enumerate() {
                        if (eu - pu).abs() <= ARR_MERGE
                            && (ends[i].0 - p).len_sq() <= merge_sq_pre
                        {
                            return true;
                        }
                    }
                    if unique_cnt >= ARR_MAX_POINTS {
                        return false;
                    }
                    ends.push((p, unique_cnt as u32));
                    end_u.push(pu);
                    unique_cnt += 1;
                    true
                }
            };
            let mut overflow = false;
            for &p in steiner {
                if !probe_add(p) {
                    overflow = true;
                    break;
                }
            }
            if !overflow {
                for &(p, q) in segs {
                    if !probe_add(p) || !probe_add(q) {
                        overflow = true;
                        break;
                    }
                }
            }
            if overflow {
                return false;
            }
            ends.truncate(3);
            end_u.truncate(3);
        }
        0
    };
    let mut grid: FastMap<(i64, i64, i64), SmallVec<[usize; 2]>> = if use_grid {
        let mut g: FastMap<(i64, i64, i64), SmallVec<[usize; 2]>> =
            crate::fasthash::map_with_capacity(total_inputs.min(ARR_MAX_POINTS));
        for (idx, &(v, _)) in ends.iter().enumerate() {
            if let Some(c) = cell_of(v) {
                g.entry(c).or_default().push(idx);
            }
        }
        g
    } else {
        FastMap::default()
    };
    let inv_l0 = 1.0 / l0.max(1e-300);
    let inv_l1 = 1.0 / l1.max(1e-300);
    let inv_l2 = 1.0 / l2.max(1e-300);
    let edges = [
        (t.v[0], e0, inv_l0 * inv_l0),
        (t.v[1], e1, inv_l1 * inv_l1),
        (t.v[2], e2, inv_l2 * inv_l2),
    ];
    let on_line_sq = ARR_ON_LINE * ARR_ON_LINE;
    let is_interior = |p: Vec3| -> bool {
        edges.iter().all(|&(a, ab, inv_len_sq)| {
            let c_sq = (p - a).cross(ab).len_sq();
            c_sq * inv_len_sq > on_line_sq
        })
    };
    let merge_sq = ARR_MERGE * ARR_MERGE;
    let mut insert = |p: Vec3| -> Option<u32> {
        let pu = comp(p, ax);
        let mut slot = 0usize;
        if use_grid {
            if let Some((cx, cy, cz)) = cell_of(p) {
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &ei in bucket {
                                    let (e, evi) = ends[ei];
                                    if (e - p).len_sq() <= merge_sq {
                                        return Some(evi);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (i, &eu) in end_u.iter().enumerate() {
                    if (eu - pu).abs() <= ARR_MERGE {
                        let (e, vi) = ends[i];
                        if (e - p).len_sq() <= merge_sq {
                            return Some(vi);
                        }
                    }
                }
            }
        } else {
            // O(1) exact-bit hit check: because every inserted point in `ends` was already proven
            // strictly > `ARR_MERGE` from all earlier entries, an exact-equal match `e == p` is
            // mathematically guaranteed to be the unique first match in `ends`.
            slot = vec3_bit_slot(p);
            loop {
                let entry = end_hash[slot];
                if (entry & 0xFFFF_0000) != gen_tag {
                    break;
                }
                let (e, vi) = ends[(entry & 0xFFFF) as usize];
                if e.x == p.x && e.y == p.y && e.z == p.z {
                    return Some(vi);
                }
                slot = (slot + 1) & 511;
            }
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{
                    vabdq_f64, vcleq_f64, vdupq_n_f64, vld1q_f64, vmaxvq_u32, vorrq_u64,
                    vreinterpretq_u32_u64,
                };
                // SAFETY: baseline aarch64 NEON dup.
                let vpu = unsafe { vdupq_n_f64(pu) };
                // SAFETY: baseline aarch64 NEON dup.
                let vtol = unsafe { vdupq_n_f64(ARR_MERGE) };
                let mut quads = end_u.chunks_exact(4);
                for (ci, quad) in quads.by_ref().enumerate() {
                    let ptr = quad.as_ptr();
                    // SAFETY: `quad` has 4 contiguous `f64` elements.
                    let v0 = unsafe { vld1q_f64(ptr) };
                    // SAFETY: `ptr.add(2)` points to elements `2..4` of `quad`.
                    let ptr1 = unsafe { ptr.add(2) };
                    // SAFETY: elements `2..4` of `quad`.
                    let v1 = unsafe { vld1q_f64(ptr1) };
                    // SAFETY: exact IEEE-754 `|eu - pu|` on lanes 0..2.
                    let d0 = unsafe { vabdq_f64(v0, vpu) };
                    // SAFETY: exact IEEE-754 `|eu - pu| <= ARR_MERGE` on lanes 0..2.
                    let h0 = unsafe { vcleq_f64(d0, vtol) };
                    // SAFETY: exact IEEE-754 `|eu - pu|` on lanes 2..4.
                    let d1 = unsafe { vabdq_f64(v1, vpu) };
                    // SAFETY: exact IEEE-754 `|eu - pu| <= ARR_MERGE` on lanes 2..4.
                    let h1 = unsafe { vcleq_f64(d1, vtol) };
                    // SAFETY: bitwise OR of both match masks.
                    let any = unsafe { vorrq_u64(h0, h1) };
                    // SAFETY: reinterpret `u64x2` as `u32x4`.
                    let any_u32 = unsafe { vreinterpretq_u32_u64(any) };
                    // SAFETY: horizontal max is non-zero iff any of the 4 lanes matched.
                    if unsafe { vmaxvq_u32(any_u32) } != 0 {
                        let base = ci * 4;
                        for (off, &eu) in quad.iter().enumerate() {
                            if (eu - pu).abs() <= ARR_MERGE {
                                let (e, vi) = ends[base + off];
                                if (e - p).len_sq() <= merge_sq {
                                    return Some(vi);
                                }
                            }
                        }
                    }
                }
                let rem = quads.remainder();
                let base = end_u.len() - rem.len();
                for (off, &eu) in rem.iter().enumerate() {
                    if (eu - pu).abs() <= ARR_MERGE {
                        let (e, vi) = ends[base + off];
                        if (e - p).len_sq() <= merge_sq {
                            return Some(vi);
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for (i, &eu) in end_u.iter().enumerate() {
                    if (eu - pu).abs() <= ARR_MERGE {
                        let (e, vi) = ends[i];
                        if (e - p).len_sq() <= merge_sq {
                            return Some(vi);
                        }
                    }
                }
            }
        }
        if scratch.cdt.p.len() >= ARR_MAX_POINTS {
            return None;
        }
        let vi = scratch.cdt.insert(to2(p))?;
        if vi as usize == scratch.pts3.len() {
            scratch.pts3.push(p);
        } else if vi as usize > scratch.pts3.len() {
            return None;
        }
        let ei = ends.len();
        ends.push((p, vi));
        end_u.push(pu);
        if use_grid {
            if let Some(c) = cell_of(p) {
                grid.entry(c).or_default().push(ei);
            }
        } else {
            end_hash[slot] = gen_tag | (ei as u32);
        }
        Some(vi)
    };
    // Insert boundary points first to limit flips. Defer just the interior
    // endpoints, preserving the original order within both groups.
    for &p in steiner {
        if insert(p).is_none() {
            return false;
        }
    }
    let interior = &mut scratch.interior;
    interior.clear();
    let seg_idx = &mut scratch.seg_idx;
    seg_idx.clear();
    for &(p, q) in segs {
        for point in [p, q] {
            if is_interior(point) {
                interior.push((seg_idx.len(), point));
                seg_idx.push(u32::MAX);
            } else if let Some(vi) = insert(point) {
                seg_idx.push(vi);
            } else {
                return false;
            }
        }
    }
    for &(slot, p) in interior.iter() {
        let Some(vi) = insert(p) else {
            return false;
        };
        seg_idx[slot] = vi;
    }
    if scratch.constrain_segments().is_none() {
        return false;
    }
    let nt = scratch.cdt.t.len();
    // For split faces, choose a representative while checking the tiling so
    // each triangle's area is computed once. Whole faces need no classification.
    scratch.rep.clear();
    if !segs.is_empty() {
        let n_regions = scratch.compute_regions();
        scratch.rep.resize(n_regions, (0.0, 0));
    }
    let mut area_sum = 0.0;
    for ti in 0..nt {
        let a2 = scratch.cdt.area2(ti);
        if a2 <= 0.0 || a2.is_nan() {
            return false;
        }
        area_sum += a2;
        if !segs.is_empty() {
            // A strict comparison keeps the earliest triangle on equal areas.
            let rep = &mut scratch.rep[scratch.label[ti] as usize];
            if a2 > rep.0 {
                *rep = (a2, ti);
            }
        }
    }
    let total = scratch.cdt.area2_of_corners();
    let err = (area_sum - total).abs();
    if err > 1e-9 * total.abs() || err.is_nan() {
        return false;
    }
    // Only deferred endpoints can be interior. Steiner points bypassed the
    // interior test, so keep the full check whenever they were supplied.
    if steiner.is_empty() && scratch.interior.is_empty() {
        return true;
    }
    // An odd number of constraint edges at an interior vertex means a dangling
    // curve. Each corner touches the two edges opposite the other corners.
    scratch.deg.clear();
    scratch.deg.resize(scratch.cdt.p.len(), 0);
    for (&[a, b, c], &fx) in scratch.cdt.t.iter().zip(&scratch.cdt.fixed) {
        let fa = u32::from((fx & 1) != 0);
        let fb = u32::from((fx & 2) != 0);
        let fc = u32::from((fx & 4) != 0);
        scratch.deg[a as usize] += fb + fc;
        scratch.deg[b as usize] += fc + fa;
        scratch.deg[c as usize] += fa + fb;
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
#[expect(clippy::too_many_arguments, reason = "per-triangle split stage of process_csg_side")]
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
    cdt_scratch.keep.clear();
    cdt_scratch.keep.reserve(cdt_scratch.rep.len());
    for &(_, ti) in &cdt_scratch.rep {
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

// Both operands and subsequent cuts on this thread share the splitting buffers.
// The BVH query, arrangement and plane splitter clear their own inputs before use.
struct SplitScratch {
    cands: Vec<u32>,
    poly_pool: Vec<PolyVerts>,
    poly_aabbs: Vec<Aabb>,
    poly_a: Vec<PolySlot>,
    poly_b: Vec<PolySlot>,
    cuts: Vec<CutPlane>,
    coplanar_cands: Vec<u32>,
    segs: Vec<(Vec3, Vec3)>,
    steiner: SmallVec<[Vec3; 16]>,
    cdt_scratch: crate::cdt::CdtScratch,
}

thread_local! {
    static SPLIT_SCRATCH: std::cell::RefCell<SplitScratch> = std::cell::RefCell::new(SplitScratch {
        cands: Vec::with_capacity(32),
        poly_pool: Vec::new(),
        poly_aabbs: Vec::new(),
        poly_a: Vec::new(),
        poly_b: Vec::new(),
        cuts: Vec::new(),
        coplanar_cands: Vec::with_capacity(8),
        segs: Vec::with_capacity(32),
        steiner: SmallVec::new(),
        cdt_scratch: crate::cdt::CdtScratch::with_capacity(64, 128),
    });
}

#[expect(clippy::too_many_arguments, reason = "one side of the split stage, run on two threads")]
fn process_csg_side(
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
    SPLIT_SCRATCH.with_borrow_mut(|scratch| {
        let SplitScratch {
            cands,
            poly_pool,
            poly_aabbs,
            poly_a,
            poly_b,
            cuts,
            coplanar_cands,
            segs,
            steiner,
            cdt_scratch,
        } = scratch;
        let root_bb = other_bvh.root_aabb;
        // Grading is disabled for the tool and the plane splitter. Both sides
        // share this buffer, so discard any points left by the previous side.
        let grade_edges = split_len.is_finite() && split_len > 0.0;
        steiner.clear();

        for (ti, t) in src_tris.iter().enumerate() {
            // Ultra-fast root-AABB rejection: guaranteed strictly outside opposing solid -> zero BVH/ray work!
            if !t.aabb.overlaps(&root_bb, 1e-5) {
                if let Some(flip) = keep_decision(op, is_a, Loc::Outside) {
                    push_out_tri(&src_meta[ti], t.v, flip, out_tris);
                }
                continue;
            }
            let tm = &src_meta[ti];
            if grade_edges {
                long_edge_points(t, split_len, &root_bb, fz, steiner);
            }
            other_bvh.query_aabb(&t.aabb, 1e-5, cands);
            if cands.is_empty() {
                let loc = if other_bvh.point_inside(other_tris, t.centroid()) {
                    Loc::Inside
                } else {
                    Loc::Outside
                };
                if let Some(flip) = keep_decision(op, is_a, loc) {
                    emit_whole_tri(t, tm, steiner, flip, out_tris, cdt_scratch);
                }
                continue;
            }
            if arrangement
                && split_tri_arrangement(
                    t,
                    tm,
                    cands,
                    other_tris,
                    other_bvh,
                    op,
                    is_a,
                    steiner,
                    out_tris,
                    segs,
                    coplanar_cands,
                    cdt_scratch,
                )
            {
                continue;
            }
            subdivide_tri_local(
                t,
                cands,
                other_tris,
                poly_pool,
                poly_aabbs,
                poly_a,
                poly_b,
                cuts,
                coplanar_cands,
            );
            if poly_a.is_empty() {
                // No cutting plane intersected `t` — classify `t.centroid()` directly without polygon emission
                let loc = classify_point_vs_mesh(t.centroid(), t.normal, other_tris, other_bvh, coplanar_cands);
                if let Some(flip) = keep_decision(op, is_a, loc) {
                    push_out_tri(tm, t.v, flip, out_tris);
                }
                continue;
            }
            for &slot in poly_a.iter() {
                let poly = &poly_pool[slot.idx as usize];
                let mut c = Vec3::ZERO;
                for &v in poly {
                    c += v;
                }
                c = c / (poly.len() as f64);
                let loc = classify_point_vs_mesh(c, t.normal, other_tris, other_bvh, coplanar_cands);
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

        // Drop spilled polygons and release outlier allocations on long-lived
        // workers. The triangulation itself is bounded by ARR_MAX_POINTS.
        fn recycle<T>(items: &mut Vec<T>) {
            items.clear();
            if items.capacity() * std::mem::size_of::<T>() > 16 * 1024 {
                *items = Vec::new();
            }
        }
        recycle(poly_pool);
        recycle(poly_aabbs);
        recycle(poly_a);
        recycle(poly_b);
        recycle(cuts);
        recycle(cands);
        recycle(coplanar_cands);
        recycle(segs);
        recycle(&mut cdt_scratch.ends);
        recycle(&mut cdt_scratch.interior);
        recycle(&mut cdt_scratch.seg_idx);
    });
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
    /// Optional pre-extracted/prebuilt B operand from concurrent global A+B setup; consumed on the
    /// first `run()` call so retries fall back to extracting the perturbed tool normally.
    prebuilt_b: Option<(Vec<Tri>, Vec<TriMeta>, TriBvh)>,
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

impl Drop for PreparedCsgA<'_> {
    fn drop(&mut self) {
        recycle_tri_buf(std::mem::take(&mut self.tris_a));
        if let Some((tb, _, _)) = self.prebuilt_b.take() {
            recycle_tri_buf(tb);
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
                (t, m, n, Frozen::empty())
            }
            Some(lp) => {
                let (mut t, m) = extract_tris_of(a, &lp.patch, nf_frame, &mut tag_table, &mut color_srcs);
                let n = t.len();
                extract_tris_geom_only(a, &lp.classify, nf_frame, &mut t);
                let keys = lp.seam_keys.iter().map(|&(k, _)| k).collect();
                (t, m, n, Frozen::new(keys, lp.seam_edges.clone()))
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
            prebuilt_b: None,
        }
    }

    /// Global-boolean setup overlapping `extract_tris` + `Bvh4` construction for both operands A
    /// and B across the 4-thread CSG pool (producing bit-identical `tag_table`, `color_srcs`,
    /// `meta_b`, and `Bvh4` trees). Falls back to [`Self::with_faces`] on WASM or small meshes.
    #[cfg(not(target_arch = "wasm32"))]
    fn with_faces_and_b(
        a: &'a PolyMesh,
        b: &PolyMesh,
        nf_frame: &NormFrame,
        b_tag: Option<&str>,
        op_id: u32,
    ) -> Self {
        if a.faces.len() + b.faces.len() < 512 {
            return Self::with_faces(a, b, nf_frame, None);
        }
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
        let b_surf_offset = a.surfaces.len() as u32;
        let b_remap_slice: &[u16] = if b.materials.is_empty() && !merged_mats.is_empty() {
            &[0]
        } else {
            b_mat_remap.as_slice()
        };

        // Phase 1 (2 threads): extract triangles + root-split BVH items for A and B concurrently.
        let ((tris_a, meta_a, mut tag_table, mut color_srcs, split_a), (tris_b, mut meta_b, b_tags, b_colors, split_b)) =
            csg_worker::join(
                || {
                    let mut tt = Vec::with_capacity(16);
                    let mut cs = Vec::new();
                    let (t, m) = extract_tris(a, nf_frame, None, &[], 0, None, &mut tt, &mut cs);
                    let sp = Bvh4::prep_split(t.len(), |i| t[i].center_sum());
                    (t, m, tt, cs, sp)
                },
                || {
                    let mut tt = Vec::with_capacity(16);
                    let mut cs = Vec::new();
                    let (t, m) = extract_tris(
                        b,
                        &NormFrame::IDENTITY,
                        b_tag,
                        b_remap_slice,
                        b_surf_offset,
                        Some(op_id),
                        &mut tt,
                        &mut cs,
                    );
                    let sp = Bvh4::prep_split(t.len(), |i| t[i].center_sum());
                    (t, m, tt, cs, sp)
                },
            );

        let n_src_a = tris_a.len();
        let tag_table_a_len = tag_table.len();
        let color_srcs_a_len = color_srcs.len();

        // Phase 2 (4 threads): build both BVH4 trees simultaneously in one `join4` barrier.
        let (bvh_a, bvh_b) = match (split_a, split_b) {
            (Some(sa), Some(sb)) => {
                let (ba, bb) = Bvh4::build_pair_from_splits(
                    sa,
                    &|i| tris_a[i].aabb,
                    sb,
                    &|i| tris_b[i].aabb,
                );
                (TriBvh::from_bvh(ba), TriBvh::from_bvh(bb))
            }
            _ => (TriBvh::build(&tris_a), TriBvh::build(&tris_b)),
        };

        // Merge B's local `tag_table` and `color_srcs` in exact sequential order so `meta_b`
        // produces bit-identical provenance and corner colors.
        let mut prebuilt_b = None;
        if !tris_a.is_empty()
            && !tris_b.is_empty()
            && color_srcs_a_len + b_colors.len() < COLOR_SRC_BIT as usize
        {
            let mut tag_remap: SmallVec<[u32; 8]> = SmallVec::with_capacity(b_tags.len());
            for (tags, oid) in b_tags {
                if let Some(pos) = tag_table
                    .iter()
                    .position(|(existing, eoid)| *eoid == oid && existing.as_slice() == tags.as_slice())
                {
                    tag_remap.push(pos as u32);
                } else {
                    let id = tag_table.len() as u32;
                    tag_table.push((tags, oid));
                    tag_remap.push(id);
                }
            }
            for mut cs in b_colors {
                cs.tag_idx = tag_remap[cs.tag_idx as usize];
                color_srcs.push(cs);
            }
            let identity = color_srcs_a_len == 0
                && tag_remap.iter().enumerate().all(|(i, &dst)| dst as usize == i);
            if !identity {
                for tm in &mut meta_b {
                    if tm.tag_idx & COLOR_SRC_BIT != 0 {
                        let ci = (tm.tag_idx & !COLOR_SRC_BIT) as usize;
                        tm.tag_idx = COLOR_SRC_BIT | (color_srcs_a_len + ci) as u32;
                    } else {
                        tm.tag_idx = tag_remap[tm.tag_idx as usize];
                    }
                }
            }
            prebuilt_b = Some((tris_b, meta_b, bvh_b));
        }

        Self {
            a,
            nf_frame: *nf_frame,
            tris_a,
            meta_a,
            bvh_a,
            n_src_a,
            frozen: Frozen::empty(),
            localized: false,
            arrangement: true,
            tag_table,
            tag_table_a_len,
            color_srcs,
            color_srcs_a_len,
            merged_mats,
            b_mat_remap,
            prebuilt_b,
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

        let (tris_b, meta_b, bvh_b) = if let Some(pre) = self.prebuilt_b.take() {
            pre
        } else {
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
            (tris_b, meta_b, bvh_b)
        };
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

        let side_a = |out: &mut Vec<OutTri>| {
            process_csg_side(src_a, meta_a, &tris_b, &bvh_b, op, true, split_len, fz, arr, out);
        };
        let side_b = |out: &mut Vec<OutTri>| {
            process_csg_side(
                &tris_b, &meta_b, tris_a, bvh_a, op, false, f64::INFINITY, &NO_FROZEN, arr, out,
            );
        };
        let total = src_a.len() + tris_b.len();
        let mut out_tris = take_out_tris_buf(total);
        #[cfg(not(target_arch = "wasm32"))]
        if total >= 4_000 {
            // Dynamic lock-free work-stealing across 16 contiguous chunks (8 of A + 8 of B)
            // using persistent warm chunk buffers in `csg_worker::Pool`: eliminates straggler
            // barrier waits and per-call chunk allocations while preserving bit-identical order.
            const CHUNKS_PER_SIDE: usize = csg_worker::MAX_CHUNKS / 2;
            let na = src_a.len();
            let nb = tris_b.len();
            csg_worker::join_chunks4(&mut out_tris, csg_worker::MAX_CHUNKS, |ci, out| {
                if ci < CHUNKS_PER_SIDE {
                    let s = ci * na / CHUNKS_PER_SIDE;
                    let e = (ci + 1) * na / CHUNKS_PER_SIDE;
                    if s < e {
                        process_csg_side(
                            &src_a[s..e],
                            &meta_a[s..e],
                            &tris_b,
                            &bvh_b,
                            op,
                            true,
                            split_len,
                            fz,
                            arr,
                            out,
                        );
                    }
                } else {
                    let bi = ci - CHUNKS_PER_SIDE;
                    let s = bi * nb / CHUNKS_PER_SIDE;
                    let e = (bi + 1) * nb / CHUNKS_PER_SIDE;
                    if s < e {
                        process_csg_side(
                            &tris_b[s..e],
                            &meta_b[s..e],
                            tris_a,
                            bvh_a,
                            op,
                            false,
                            f64::INFINITY,
                            &NO_FROZEN,
                            arr,
                            out,
                        );
                    }
                }
            });
        } else {
            // Keep A before B without allocating and copying a second triangle list.
            side_a(&mut out_tris);
            side_b(&mut out_tris);
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Keep A before B without allocating and copying a second triangle list.
            side_a(&mut out_tris);
            side_b(&mut out_tris);
        }

        let (mut m, bad) = assemble_clean_mesh(out_tris, &self.tag_table, &self.color_srcs, op_id, &self.frozen);
        recycle_tri_buf(tris_b);
        self.set_output_metadata(&mut m, Some(b));
        (m, bad)
    }
}

/// Persistent 3-worker helper pool (4 threads total including the caller, mirroring
/// `render::quad_pool`) for parallelizing large CSG split, BVH4 build, and dual-tree
/// self-overlap phases without per-boolean OS pthread create/join churn while keeping
/// `SPLIT_SCRATCH` TLS and worker `Vec<OutTri>` buffers warm across calls. Falls back safely
/// when already busy (concurrent/nested callers) or if thread spawn fails.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod csg_worker {
    use super::OutTri;
    use std::cell::UnsafeCell;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};

    const N_WORKERS: usize = 3;
    pub(super) const MAX_CHUNKS: usize = 16;

    type JobFn = unsafe fn(*mut (), &mut Vec<OutTri>);

    #[derive(Clone, Copy)]
    struct JobSlot {
        ptr: *mut (),
        func: Option<JobFn>,
    }
    // SAFETY: Ownership of each `JobSlot.ptr` transfers exclusively to its assigned worker
    // between publishing a new `gen` and waiting for `done == active` inside `JoinGuard::drop`.
    unsafe impl Send for JobSlot {}
    // SAFETY: Each worker `wi` only reads `slots[wi]`.
    unsafe impl Sync for JobSlot {}

    struct WorkerGate {
        state: Mutex<(u64, JobSlot)>,
        wake: Condvar,
    }

    struct OutSlot(UnsafeCell<Vec<OutTri>>);
    // SAFETY: Worker `wi` mutates `outs[wi]` exclusively between observing a new `gen` and
    // incrementing `done` (Release); the caller accesses it only after acquiring `done == active`
    // and before releasing `busy`.
    unsafe impl Sync for OutSlot {}

    struct PanicSlot(UnsafeCell<Option<Box<dyn std::any::Any + Send>>>);
    // SAFETY: Same strict Acquire/Release handoff per worker slot `wi`.
    unsafe impl Sync for PanicSlot {}

    struct Pool {
        busy: AtomicBool,
        active: AtomicUsize,
        gates: [WorkerGate; N_WORKERS],
        done: AtomicUsize,
        done_lock: Mutex<()>,
        wake_main: Condvar,
        outs: [OutSlot; N_WORKERS],
        chunks: [OutSlot; MAX_CHUNKS],
        panics: [PanicSlot; N_WORKERS],
    }

    static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();

    fn get() -> Option<&'static Pool> {
        *POOL.get_or_init(|| {
            let empty_slot = JobSlot {
                ptr: std::ptr::null_mut(),
                func: None,
            };
            let make_gate = || WorkerGate {
                state: Mutex::new((0, empty_slot)),
                wake: Condvar::new(),
            };
            let pool: &'static Pool = Box::leak(Box::new(Pool {
                busy: AtomicBool::new(false),
                active: AtomicUsize::new(0),
                gates: [make_gate(), make_gate(), make_gate()],
                done: AtomicUsize::new(0),
                done_lock: Mutex::new(()),
                wake_main: Condvar::new(),
                outs: std::array::from_fn(|_| OutSlot(UnsafeCell::new(Vec::new()))),
                chunks: std::array::from_fn(|_| OutSlot(UnsafeCell::new(Vec::new()))),
                panics: std::array::from_fn(|_| PanicSlot(UnsafeCell::new(None))),
            }));
            for wi in 0..N_WORKERS {
                if std::thread::Builder::new()
                    .name(format!("sculta-csg-{wi}"))
                    .spawn(move || worker_loop(pool, wi))
                    .is_err()
                {
                    return None;
                }
            }
            Some(pool)
        })
    }

    fn worker_loop(pool: &'static Pool, wi: usize) {
        let mut seen = 0u64;
        let gate = &pool.gates[wi];
        loop {
            let slot = {
                let mut g = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                while g.0 == seen {
                    g = gate.wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                seen = g.0;
                g.1
            };
            if let Some(f) = slot.func {
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: Caller pinned the job closure on its stack and waits in `JoinGuard`
                    // until `done == active`; worker `wi` has exclusive access to `outs[wi]`.
                    let out = unsafe { &mut *pool.outs[wi].0.get() };
                    // SAFETY: `f` matches the concrete closure type at `slot.ptr` and runs once.
                    unsafe { f(slot.ptr, out) };
                }));
                if let Err(payload) = outcome {
                    // SAFETY: Worker `wi` has exclusive access to `panics[wi]` until `done` bump.
                    unsafe { *pool.panics[wi].0.get() = Some(payload) };
                }
            }
            let target = pool.active.load(Ordering::Relaxed);
            if pool.done.fetch_add(1, Ordering::AcqRel) + 1 == target {
                let _g = pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                pool.wake_main.notify_one();
            }
        }
    }

    struct JoinGuard {
        pool: &'static Pool,
        active: usize,
        joined: bool,
    }

    impl JoinGuard {
        fn wait(&mut self) {
            if !self.joined {
                if self.pool.done.load(Ordering::Acquire) < self.active {
                    let mut g = self.pool.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                    while self.pool.done.load(Ordering::Acquire) < self.active {
                        g = self.pool.wake_main.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                }
                self.joined = true;
            }
        }
    }

    impl Drop for JoinGuard {
        fn drop(&mut self) {
            self.wait();
            for slot in self.pool.outs.iter().take(self.active) {
                // SAFETY: All active workers finished (`done == active` acquired).
                let out = unsafe { &mut *slot.0.get() };
                out.clear();
                if out.capacity() > 65_536 {
                    *out = Vec::new();
                }
            }
            for slot in &self.pool.chunks {
                // SAFETY: All active workers finished (`done == active` acquired).
                let chunk = unsafe { &mut *slot.0.get() };
                chunk.clear();
                if chunk.capacity() > 16_384 {
                    *chunk = Vec::new();
                }
            }
            self.pool.busy.store(false, Ordering::Release);
        }
    }

    fn take_first_panic(pool: &Pool, active: usize) -> Option<Box<dyn std::any::Any + Send>> {
        for slot in pool.panics.iter().take(active) {
            // SAFETY: Caller has acquired `done == active` via `JoinGuard::wait`.
            if let Some(p) = unsafe { (*slot.0.get()).take() } {
                return Some(p);
            }
        }
        None
    }

    fn try_acquire() -> Option<&'static Pool> {
        let pool = get()?;
        pool.busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| pool)
    }

    fn dispatch_one(pool: &'static Pool, slot0: JobSlot) -> JoinGuard {
        // SAFETY: `busy` acquired and worker 0 is idle before publishing next `gen`.
        unsafe { *pool.panics[0].0.get() = None };
        pool.active.store(1, Ordering::Relaxed);
        pool.done.store(0, Ordering::Relaxed);
        {
            let mut g = pool.gates[0].state.lock().unwrap_or_else(|e| e.into_inner());
            g.1 = slot0;
            g.0 = g.0.wrapping_add(1);
            pool.gates[0].wake.notify_one();
        }
        JoinGuard {
            pool,
            active: 1,
            joined: false,
        }
    }

    fn dispatch(pool: &'static Pool, slots: [JobSlot; N_WORKERS]) -> JoinGuard {
        for slot in &pool.panics {
            // SAFETY: `busy` acquired and all workers are idle before publishing next `gen`.
            unsafe { *slot.0.get() = None };
        }
        pool.active.store(N_WORKERS, Ordering::Relaxed);
        pool.done.store(0, Ordering::Relaxed);
        for (wi, job) in slots.into_iter().enumerate() {
            let mut g = pool.gates[wi].state.lock().unwrap_or_else(|e| e.into_inner());
            g.1 = job;
            g.0 = g.0.wrapping_add(1);
            pool.gates[wi].wake.notify_one();
        }
        JoinGuard {
            pool,
            active: N_WORKERS,
            joined: false,
        }
    }

    /// Run `b` on worker 0 while executing `a` on the calling thread (without waking workers 1..2),
    /// returning `(a(), b())`. Falls back to sequential execution when busy or unavailable.
    pub(crate) fn join<A, B, FA, FB>(a: FA, b: FB) -> (A, B)
    where
        FA: FnOnce() -> A,
        FB: FnOnce() -> B + Send,
        B: Send,
    {
        if let Some(pool) = try_acquire() {
            let mut slot1: (Option<FB>, Option<B>) = (Some(b), None);
            unsafe fn run_one<F: FnOnce() -> R, R>(ptr: *mut (), _out: &mut Vec<OutTri>) {
                // SAFETY: `ptr` points to `(Option<F>, Option<R>)` on caller's stack.
                let s = unsafe { &mut *ptr.cast::<(Option<F>, Option<R>)>() };
                if let Some(f) = s.0.take() {
                    s.1 = Some(f());
                }
            }
            let mut guard = dispatch_one(
                pool,
                JobSlot {
                    ptr: (&mut slot1 as *mut (Option<FB>, Option<B>)).cast(),
                    func: Some(run_one::<FB, B>),
                },
            );
            let ra = a();
            guard.wait();
            if let Some(p) = take_first_panic(pool, 1) {
                drop(guard);
                std::panic::resume_unwind(p);
            }
            drop(guard);
            return (ra, slot1.1.expect("csg_worker completed without storing result"));
        }
        (a(), b())
    }

    /// Run 4 closures concurrently (`f0` on the calling thread, `f1..=f3` on the 3 persistent
    /// helper threads). Falls back to sequential execution when busy or unavailable.
    pub(crate) fn join4<R0, R1, R2, R3, F0, F1, F2, F3>(
        f0: F0,
        f1: F1,
        f2: F2,
        f3: F3,
    ) -> (R0, R1, R2, R3)
    where
        F0: FnOnce() -> R0,
        F1: FnOnce() -> R1 + Send,
        F2: FnOnce() -> R2 + Send,
        F3: FnOnce() -> R3 + Send,
        R1: Send,
        R2: Send,
        R3: Send,
    {
        if let Some(pool) = try_acquire() {
            let mut s1: (Option<F1>, Option<R1>) = (Some(f1), None);
            let mut s2: (Option<F2>, Option<R2>) = (Some(f2), None);
            let mut s3: (Option<F3>, Option<R3>) = (Some(f3), None);
            unsafe fn run_one<F: FnOnce() -> R, R>(ptr: *mut (), _out: &mut Vec<OutTri>) {
                // SAFETY: `ptr` points to `(Option<F>, Option<R>)` on caller's stack.
                let s = unsafe { &mut *ptr.cast::<(Option<F>, Option<R>)>() };
                if let Some(f) = s.0.take() {
                    s.1 = Some(f());
                }
            }
            let mut guard = dispatch(
                pool,
                [
                    JobSlot { ptr: (&mut s1 as *mut (Option<F1>, Option<R1>)).cast(), func: Some(run_one::<F1, R1>) },
                    JobSlot { ptr: (&mut s2 as *mut (Option<F2>, Option<R2>)).cast(), func: Some(run_one::<F2, R2>) },
                    JobSlot { ptr: (&mut s3 as *mut (Option<F3>, Option<R3>)).cast(), func: Some(run_one::<F3, R3>) },
                ],
            );
            let r0 = f0();
            guard.wait();
            if let Some(p) = take_first_panic(pool, N_WORKERS) {
                drop(guard);
                std::panic::resume_unwind(p);
            }
            drop(guard);
            return (
                r0,
                s1.1.expect("worker 0 missing result"),
                s2.1.expect("worker 1 missing result"),
                s3.1.expect("worker 2 missing result"),
            );
        }
        (f0(), f1(), f2(), f3())
    }

    /// Run `side_b` on worker 0 while executing `side_a` on the calling thread (without waking
    /// workers 1..2), appending `side_b`'s emitted triangles to `out_a` in order.
    #[cfg(test)]
    pub(super) fn join_sides<FA, FB>(out_a: &mut Vec<OutTri>, cap_b: usize, side_a: FA, side_b: FB)
    where
        FA: FnOnce(&mut Vec<OutTri>),
        FB: FnOnce(&mut Vec<OutTri>) + Send,
    {
        if let Some(pool) = try_acquire() {
            let mut jb = Some(side_b);
            unsafe fn run_out<F: FnOnce(&mut Vec<OutTri>)>(ptr: *mut (), out: &mut Vec<OutTri>) {
                // SAFETY: `ptr` points to `Option<F>` populated by the caller and called once.
                if let Some(f) = unsafe { (*ptr.cast::<Option<F>>()).take() } {
                    f(out);
                }
            }
            // SAFETY: `busy` acquired and worker 0 is idle before dispatch.
            let out0 = unsafe { &mut *pool.outs[0].0.get() };
            out0.clear();
            out0.reserve(cap_b);
            let mut guard = dispatch_one(
                pool,
                JobSlot {
                    ptr: (&mut jb as *mut Option<FB>).cast(),
                    func: Some(run_out::<FB>),
                },
            );
            side_a(out_a);
            guard.wait();
            if let Some(p) = take_first_panic(pool, 1) {
                drop(guard);
                std::panic::resume_unwind(p);
            }
            // SAFETY: `guard.wait()` acquired `done == 1`.
            let out0 = unsafe { &mut *pool.outs[0].0.get() };
            out_a.append(out0);
            return;
        }
        side_a(out_a);
        side_b(out_a);
    }

    /// Dynamically distribute `n_chunks` (`<= MAX_CHUNKS`) triangle-emitting tasks across all 4
    /// threads (caller + 3 persistent workers) via a lock-free atomic cursor, writing each chunk
    /// into its warm persistent pool buffer and appending `0..n_chunks` to `out_a` in exact order.
    pub(super) fn join_chunks4<F>(out_a: &mut Vec<OutTri>, n_chunks: usize, run_chunk: F)
    where
        F: Fn(usize, &mut Vec<OutTri>) + Sync,
    {
        let n_chunks = n_chunks.min(MAX_CHUNKS);
        if let Some(pool) = try_acquire() {
            for slot in pool.chunks.iter().take(n_chunks) {
                // SAFETY: `busy` acquired and all workers are idle before dispatch.
                unsafe { (*slot.0.get()).clear() };
            }
            let next = AtomicUsize::new(0);
            struct Ctx<'a, F> {
                pool: &'static Pool,
                next: &'a AtomicUsize,
                n_chunks: usize,
                run_chunk: &'a F,
            }
            let ctx = Ctx {
                pool,
                next: &next,
                n_chunks,
                run_chunk: &run_chunk,
            };
            fn work<F: Fn(usize, &mut Vec<OutTri>) + Sync>(ctx: &Ctx<'_, F>) {
                loop {
                    let ci = ctx.next.fetch_add(1, Ordering::Relaxed);
                    if ci >= ctx.n_chunks {
                        break;
                    }
                    // SAFETY: `ci` is uniquely claimed by this thread via `fetch_add(1)`.
                    let out = unsafe { &mut *ctx.pool.chunks[ci].0.get() };
                    (ctx.run_chunk)(ci, out);
                }
            }
            unsafe fn run_ctx<F: Fn(usize, &mut Vec<OutTri>) + Sync>(
                ptr: *mut (),
                _out: &mut Vec<OutTri>,
            ) {
                // SAFETY: `ptr` points to live `Ctx<F>` on caller's stack until `JoinGuard::wait`.
                let ctx = unsafe { &*ptr.cast::<Ctx<'_, F>>() };
                work(ctx);
            }
            let ptr = (&ctx as *const Ctx<'_, F>).cast_mut().cast::<()>();
            let slot = JobSlot {
                ptr,
                func: Some(run_ctx::<F>),
            };
            let mut guard = dispatch(pool, [slot, slot, slot]);
            work(&ctx);
            guard.wait();
            if let Some(p) = take_first_panic(pool, N_WORKERS) {
                drop(guard);
                std::panic::resume_unwind(p);
            }
            let total: usize = pool
                .chunks
                .iter()
                .take(n_chunks)
                .map(|slot| {
                    // SAFETY: `guard.wait()` acquired `done == N_WORKERS`.
                    unsafe { (*slot.0.get()).len() }
                })
                .sum();
            out_a.reserve(total);
            for slot in pool.chunks.iter().take(n_chunks) {
                // SAFETY: `guard.wait()` acquired `done == N_WORKERS`.
                let chunk = unsafe { &mut *slot.0.get() };
                out_a.append(chunk);
            }
            return;
        }
        for ci in 0..n_chunks {
            run_chunk(ci, out_a);
        }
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
    /// Open-addressed hash slots into `patch_vkeys` keyed by `position_hash(key)` for O(1) remap.
    patch_vslots: Vec<u32>,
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
        let windows = connected_component_aabbs(b, LOCAL_MAX_WINDOWS);
        if windows.is_empty() {
            return None;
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
            if let &[i, j, k] = f.verts.as_slice() {
                let (pa, pb, pc) = (*a.verts.get(i)?, *a.verts.get(j)?, *a.verts.get(k)?);
                let fb_w = Aabb {
                    min: pa.min(pb).min(pc),
                    max: pa.max(pb).max(pc),
                };
                face_bb_w.push(fb_w);
                if fb_w.max.x < all_pad_world.min.x
                    || fb_w.min.x > all_pad_world.max.x
                    || fb_w.max.y < all_pad_world.min.y
                    || fb_w.min.y > all_pad_world.max.y
                    || fb_w.max.z < all_pad_world.min.z
                    || fb_w.min.z > all_pad_world.max.z
                {
                    continue;
                }
                let t = [nf_frame.to_norm(pa), nf_frame.to_norm(pb), nf_frame.to_norm(pc)];
                let fb = Aabb {
                    min: t[0].min(t[1]).min(t[2]),
                    max: t[0].max(t[1]).max(t[2]),
                };
                in_patch[fi] = padded
                    .iter()
                    .any(|w| w.overlaps(&fb, 0.0) && tri_overlaps_aabb(&t, w));
                continue;
            }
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
        let mut seam_keys: Vec<([u64; 3], usize)> = Vec::new();
        let mut patch_vkeys: Vec<([u64; 3], usize)> = Vec::new();
        for v in 0..nv {
            if used_patch[v] {
                let key = Frozen::key(nf_frame.to_norm(a.verts[v]));
                patch_vkeys.push((key, v));
                if used_keep[v] {
                    seam_keys.push((key, v));
                }
            }
        }
        seam_keys.sort_unstable();
        // Exact splicing needs every patch position to name exactly one vertex of A, and no kept
        // vertex to sit on a seam position. Build the O(1) remap table while detecting duplicates.
        let p_cap = (patch_vkeys.len() * 2 + 1).next_power_of_two().max(16);
        let p_mask = p_cap - 1;
        let mut patch_vslots: Vec<u32> = vec![u32::MAX; p_cap];
        for (idx, &(key, _)) in patch_vkeys.iter().enumerate() {
            let mut slot = position_hash(key) & p_mask;
            loop {
                let cur = patch_vslots[slot];
                if cur == u32::MAX {
                    patch_vslots[slot] = idx as u32;
                    break;
                }
                if patch_vkeys[cur as usize].0 == key {
                    return None;
                }
                slot = (slot + 1) & p_mask;
            }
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
                {
                    let key = Frozen::key(nf_frame.to_norm(p));
                    let mut slot = position_hash(key) & p_mask;
                    loop {
                        let cur = patch_vslots[slot];
                        if cur == u32::MAX {
                            break;
                        }
                        let (pk, pv) = patch_vkeys[cur as usize];
                        if pk == key {
                            if used_keep[pv] {
                                return None;
                            }
                            break;
                        }
                        slot = (slot + 1) & p_mask;
                    }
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
        let ray_cut = ray_min_world - Vec3::splat(world_ray_slack);
        let classify: Vec<usize> = keep
            .iter()
            .copied()
            .filter(|&fi| {
                let fb_w = face_bb_w[fi];
                if fb_w.max.x < ray_cut.x || fb_w.max.y < ray_cut.y || fb_w.max.z < ray_cut.z {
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
            patch_vslots,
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
        // Every seam vertex is a unique entry of `patch_vkeys` with index `< orig_nv`:
        // 0 = non-seam, 1 = seam not yet matched in `patch_verts`, 2 = seam matched.
        // Tracking seam survival by original vertex index avoids a second `binary_search`
        // per patch vertex and reuses the same buffer as `is_seam` below.
        let mut seam_state = vec![0u8; orig_nv];
        for &(_, v) in &self.seam_keys {
            seam_state[v] = 1;
        }
        let mut seam_remaining = self.seam_keys.len();
        let p_mask = self.patch_vslots.len() - 1;
        let mut remap: Vec<usize> = Vec::with_capacity(patch_verts.len());
        for &p in &patch_verts {
            let key = Frozen::key(p);
            let mut slot = position_hash(key) & p_mask;
            let mut found = None;
            loop {
                let cur = self.patch_vslots[slot];
                if cur == u32::MAX {
                    break;
                }
                let entry = self.patch_vkeys[cur as usize];
                if entry.0 == key {
                    found = Some(entry.1);
                    break;
                }
                slot = (slot + 1) & p_mask;
            }
            if let Some(orig_v) = found {
                remap.push(orig_v);
                if seam_state[orig_v] == 1 {
                    seam_state[orig_v] = 2;
                    seam_remaining -= 1;
                }
            } else {
                remap.push(orig_nv + new_world_verts.len());
                new_world_verts.push(to_world(p));
            }
        }
        // A seam vertex the patch lost (merged or collapsed away) would leave a T-junction.
        if seam_remaining != 0 {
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
                if u != v && u < orig_nv && v < orig_nv && seam_state[u] != 0 && seam_state[v] != 0 {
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
    let nv = mesh.verts.len();
    if only.is_none()
        && nv < u32::MAX as usize
        && mesh.faces.len().saturating_mul(3) < u32::MAX as usize
        && mesh
            .faces
            .iter()
            .all(|f| matches!(f.verts.as_slice(), &[a, b, c] if a < nv && b < nv && c < nv))
    {
        return pinched_vertex_count_tris(mesh);
    }
    pinched_vertex_count_faces(mesh.faces.iter(), mesh.faces.len(), only)
}

struct PinchedScratch {
    head: Vec<u32>,
    nodes: Vec<[u32; 3]>,
    active: Vec<u32>,
    fan: Vec<(u32, u32)>,
}

thread_local! {
    static PINCHED_SCRATCH: std::cell::RefCell<PinchedScratch> = const {
        std::cell::RefCell::new(PinchedScratch {
            head: Vec::new(),
            nodes: Vec::new(),
            active: Vec::new(),
            fan: Vec::new(),
        })
    };
}

#[inline]
fn fan_is_single_cycle(fan: &mut [(u32, u32)]) -> bool {
    let deg = fan.len();
    if deg <= 16 {
        let start = fan[0].0;
        let mut cur = fan[0].1;
        let mut steps = 1usize;
        while cur != start && steps < deg {
            if let Some(&(_, nxt)) = fan.iter().find(|&&(p, _)| p == cur) {
                cur = nxt;
                steps += 1;
            } else {
                break;
            }
        }
        cur == start && steps == deg
    } else {
        fan.sort_unstable();
        !fan.windows(2).any(|w| w[0].0 == w[1].0) && {
            let start = fan[0].0;
            let mut cur = fan[0].1;
            let mut steps = 1usize;
            while cur != start && steps < deg {
                match fan.binary_search_by(|w| w.0.cmp(&cur)) {
                    Ok(k) => {
                        cur = fan[k].1;
                        steps += 1;
                    }
                    Err(_) => break,
                }
            }
            cur == start && steps == deg
        }
    }
}

/// O(V + F) unsorted pinched-vertex count for closed triangle meshes via an intrusive per-vertex
/// wedge list. For `deg <= 16` (the vast majority of vertices), walking `prev -> next` by linear
/// scan is exact by determinism: reaching `start` in `deg` steps forces all visited `prev`
/// indices to be pairwise distinct, ruling out duplicate `prev` entries without sorting.
fn pinched_vertex_count_tris(mesh: &PolyMesh) -> usize {
    const NONE: u32 = u32::MAX;
    let nv = mesh.verts.len();
    let nc = mesh.faces.len() * 3;
    let mut scratch = PINCHED_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            PinchedScratch {
                head: Vec::new(),
                nodes: Vec::new(),
                active: Vec::new(),
                fan: Vec::new(),
            },
        )
    });
    if scratch.head.len() < nv {
        scratch.head.resize(nv, NONE);
    }
    scratch.nodes.clear();
    if scratch.nodes.capacity() < nc {
        scratch.nodes.reserve(nc);
    }
    for f in &mesh.faces {
        let [a, b, c] = [f.verts[0], f.verts[1], f.verts[2]];
        for (v, prev, next) in [(a, c, b), (b, a, c), (c, b, a)] {
            let idx = scratch.nodes.len() as u32;
            scratch.nodes.push([prev as u32, next as u32, scratch.head[v]]);
            scratch.head[v] = idx;
        }
    }
    let mut pinched = 0usize;
    // Reset each touched `head` entry back to `NONE` in-place so TLS `head` always remains all-`NONE`
    // for subsequent `pinched_vertex_count_tris` and `pinched_vertex_count_faces` calls.
    for slot in &mut scratch.head[..nv] {
        let h0 = std::mem::replace(slot, NONE);
        if h0 == NONE {
            continue;
        }
        scratch.fan.clear();
        let mut idx = h0;
        while idx != NONE {
            let [prev, next, link] = scratch.nodes[idx as usize];
            scratch.fan.push((prev, next));
            idx = link;
        }
        if !fan_is_single_cycle(&mut scratch.fan) {
            pinched += 1;
        }
    }
    if scratch.head.capacity() <= 32_768 && scratch.nodes.capacity() <= 98_304 {
        PINCHED_SCRATCH.with(|cell| {
            *cell.borrow_mut() = scratch;
        });
    }
    pinched
}

fn pinched_vertex_count_faces<'a>(
    faces: impl Iterator<Item = &'a Face>,
    face_hint: usize,
    only: Option<&[bool]>,
) -> usize {
    const NONE: u32 = u32::MAX;
    if let Some(mask) = only {
        let nv = mask.len();
        if nv < NONE as usize && face_hint.saturating_mul(4) < NONE as usize {
            let mut scratch = PINCHED_SCRATCH.with(|cell| {
                std::mem::replace(
                    &mut *cell.borrow_mut(),
                    PinchedScratch {
                        head: Vec::new(),
                        nodes: Vec::new(),
                        active: Vec::new(),
                        fan: Vec::new(),
                    },
                )
            });
            if scratch.head.len() < nv {
                scratch.head.resize(nv, NONE);
            }
            scratch.nodes.clear();
            scratch.active.clear();
            let mut overflow = false;
            for f in faces {
                let verts = f.verts.as_slice();
                let n = verts.len();
                if n == 3 {
                    let [a, b, c] = [verts[0], verts[1], verts[2]];
                    if a >= NONE as usize || b >= NONE as usize || c >= NONE as usize {
                        overflow = true;
                        break;
                    }
                    for (v, prev, next) in [(a, c, b), (b, a, c), (c, b, a)] {
                        if v < nv && mask[v] {
                            let h = scratch.head[v];
                            if h == NONE {
                                scratch.active.push(v as u32);
                            }
                            let idx = scratch.nodes.len() as u32;
                            scratch.nodes.push([prev as u32, next as u32, h]);
                            scratch.head[v] = idx;
                        }
                    }
                } else {
                    for i in 0..n {
                        let v = verts[i];
                        if v < nv && mask[v] {
                            let prev = verts[(i + n - 1) % n];
                            let next = verts[(i + 1) % n];
                            if prev >= NONE as usize || next >= NONE as usize {
                                overflow = true;
                                break;
                            }
                            let h = scratch.head[v];
                            if h == NONE {
                                scratch.active.push(v as u32);
                            }
                            let idx = scratch.nodes.len() as u32;
                            scratch.nodes.push([prev as u32, next as u32, h]);
                            scratch.head[v] = idx;
                        }
                    }
                    if overflow {
                        break;
                    }
                }
            }
            if !overflow {
                let mut pinched = 0usize;
                for &v in &scratch.active {
                    let mut idx = scratch.head[v as usize];
                    scratch.head[v as usize] = NONE;
                    scratch.fan.clear();
                    while idx != NONE {
                        let [prev, next, link] = scratch.nodes[idx as usize];
                        scratch.fan.push((prev, next));
                        idx = link;
                    }
                    if !fan_is_single_cycle(&mut scratch.fan) {
                        pinched += 1;
                    }
                }
                if scratch.head.capacity() <= 32_768 && scratch.nodes.capacity() <= 98_304 {
                    PINCHED_SCRATCH.with(|cell| {
                        *cell.borrow_mut() = scratch;
                    });
                }
                return pinched;
            }
            for &v in &scratch.active {
                scratch.head[v as usize] = NONE;
            }
            if scratch.head.capacity() <= 32_768 && scratch.nodes.capacity() <= 98_304 {
                PINCHED_SCRATCH.with(|cell| {
                    *cell.borrow_mut() = scratch;
                });
            }
            return usize::MAX;
        }
    }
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
    sort_by_vertex(&mut wedges, |wedge| wedge.0);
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
fn conform_touching_edges_with_edges(
    mesh: &mut PolyMesh,
    fz: &Frozen,
) -> (bool, Option<TriangleEdges>) {
    let frozen = fz.mask(&mesh.verts);
    let mut changed = false;
    let all_tris = mesh.faces.iter().all(|f| f.verts.len() == 3);
    for pass in 0..4 {
        let mut unbalanced: Vec<u64> = Vec::new();
        let mut pass_edges: Option<TriangleEdges> = None;
        if all_tris {
            // O(V + E) radix-sorted triangle edges avoid O(E log E) quicksort and, when already
            // balanced (the common case after T-junction repair), pass straight to `split_touching_solids`.
            let edges = triangle_edges(mesh);
            let mut i = 0;
            while i < edges.len() {
                let ek = edges[i].0;
                let mut j = i;
                let mut sum = 0i32;
                while j < edges.len() && edges[j].0 == ek {
                    sum += if edges[j].1.forward() { 1 } else { -1 };
                    j += 1;
                }
                if sum != 0 && !fz.seam_edge(&frozen, &mesh.verts, ek) {
                    unbalanced.push(ek);
                }
                i = j;
            }
            if pass == 0 && unbalanced.is_empty() && edges.len() == mesh.faces.len() * 3 {
                return (false, Some(edges));
            }
            if unbalanced.is_empty() {
                pass_edges = (edges.len() == mesh.faces.len() * 3).then_some(edges);
            }
        } else {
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
        }
        if unbalanced.is_empty() || unbalanced.len() > 4096 {
            return (changed, pass_edges);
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
            return (changed, None);
        }
        changed = true;
    }
    (changed, None)
}

/// Keep winding in the low bit so sorting still breaks ties by corner index.
/// This uses the padding of a (u64, u32) edge record on 64-bit targets.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct DirectedCorner(u64);

impl DirectedCorner {
    fn new(h: u32, u: usize, v: usize) -> Self {
        Self((u64::from(h) << 1) | u64::from(u < v))
    }

    fn index(self) -> u32 {
        (self.0 >> 1) as u32
    }

    fn forward(self) -> bool {
        self.0 & 1 != 0
    }
}

/// Sorted by undirected vertex pair, then outgoing corner (3 * face + local edge).
type TriangleEdges = Vec<(u64, DirectedCorner)>;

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
/// later repairs. Return the count of bad or inconsistently wound edges after splitting.
/// A clean, unchanged triangle mesh can also reuse the sorted edges for sliver repair.
fn split_touching_solids(mesh: &mut PolyMesh, fz: &Frozen) -> (usize, Option<TriangleEdges>) {
    let (bad, edges, _) = split_touching_solids_impl(mesh, fz, None, false);
    (bad, edges)
}

fn split_touching_solids_impl(
    mesh: &mut PolyMesh,
    fz: &Frozen,
    pre_edges: Option<TriangleEdges>,
    keep_bad_edges: bool,
) -> (usize, Option<TriangleEdges>, bool) {
    const NONE: u32 = u32::MAX;
    let nv = mesh.verts.len();
    // Triangles have a fixed stride. Only polygons need offsets and a corner-to-face map.
    let triangles = pre_edges.is_some() || mesh.faces.iter().all(|f| f.verts.len() == 3);
    let mut base = Vec::new();
    let mut he_face = Vec::new();
    let (nh, keys) = if triangles {
        (
            3 * mesh.faces.len(),
            pre_edges.unwrap_or_else(|| triangle_edges(mesh)),
        )
    } else {
        let nh = mesh.faces.iter().map(|f| f.verts.len()).sum();
        base.reserve(mesh.faces.len() + 1);
        he_face.reserve(nh);
        let mut keys = TriangleEdges::with_capacity(nh);
        for (fi, f) in mesh.faces.iter().enumerate() {
            base.push(he_face.len() as u32);
            let n = f.verts.len();
            for k in 0..n {
                let (u, v) = (f.verts[k], f.verts[(k + 1) % n]);
                let h = he_face.len() as u32;
                he_face.push(fi as u32);
                if u != v && u < nv && v < nv {
                    let key = ((u.min(v) as u64) << 32) | u.max(v) as u64;
                    keys.push((key, DirectedCorner::new(h, u, v)));
                }
            }
        }
        base.push(nh as u32);
        sort_by_vertex(&mut keys, |edge| (edge.0 >> 32) as usize);
        (nh, keys)
    };
    if nh == 0 {
        return (usize::from(mesh.faces.is_empty()), None, false);
    }
    let face_start = |fi: usize| if triangles { (fi * 3) as u32 } else { base[fi] };
    let face_of = |h: u32| if triangles { (h / 3) as usize } else { he_face[h as usize] as usize };
    let he_verts = |h: u32| -> (usize, usize) {
        let fi = face_of(h);
        let f = &mesh.faces[fi].verts;
        let k = (h - face_start(fi)) as usize;
        (f[k], f[(k + 1) % f.len()])
    };
    let next_he = |h: u32| -> u32 {
        let fi = face_of(h);
        if h + 1 == face_start(fi + 1) { face_start(fi) } else { h + 1 }
    };

    // Crossing an outgoing half-edge and advancing once in the opposite
    // face gives the next corner at the original vertex. Reuse warm TLS scratch to avoid
    // per-boolean medium-heap allocations and `madvise` churn.
    let mut split_scratch = SPLIT_TOUCHING_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            SplitTouchingScratch {
                fan_next: Vec::new(),
                blocked: Vec::new(),
                seen: Vec::new(),
            },
        )
    });
    split_scratch.fan_next.clear();
    split_scratch.fan_next.resize(nh, NONE);
    split_scratch.blocked.clear();
    split_scratch.blocked.resize(nv, false);
    let fan_next = &mut split_scratch.fan_next;
    let blocked = &mut split_scratch.blocked;
    // Non-manifold edges: half-edges sorted by angle around the edge, starting with one that has
    // solid on its positive-angle side, so pairs (0,1),(2,3).. bound solid and (1,2)..(m-1,0) gaps.
    let mut nm_fans: Vec<SmallVec<[u32; 8]>> = Vec::new();
    let mut normals: Vec<Option<Vec3>> = Vec::new();
    let fmask = fz.mask(&mesh.verts);
    let mut bad = 0;
    let mut i = 0;
    while i < keys.len() {
        let mut j = i + 1;
        while j < keys.len() && keys[j].0 == keys[i].0 {
            j += 1;
        }
        let group = &keys[i..j];
        i = j;
        if let &[(_, a), (_, b)] = group {
            if a.forward() != b.forward() {
                fan_next[a.index() as usize] = next_he(b.index());
                fan_next[b.index() as usize] = next_he(a.index());
                continue;
            }
        }
        // The paired case above already checked winding. A lone half-edge is valid
        // only on the seam of a localized rebuild.
        if group.len() == 1 && fz.seam_edge(&fmask, &mesh.verts, group[0].0) {
            blocked[(group[0].0 >> 32) as usize] = true;
            blocked[group[0].0 as u32 as usize] = true;
            continue;
        }
        bad += 1;
        if group.len() < 4 {
            continue;
        }
        let fwd = group.iter().filter(|edge| edge.1.forward()).count();
        if 2 * fwd != group.len() {
            continue;
        }
        let lo = (group[0].0 >> 32) as usize;
        let hi = (group[0].0 & 0xFFFF_FFFF) as usize;
        let d = (mesh.verts[hi] - mesh.verts[lo]).normalized();
        if d.len_sq() < 0.5 {
            continue;
        }
        // (angle around the edge, solid on the positive-angle side, half-edge)
        let mut fan: SmallVec<[(f64, bool, u32); 8]> = SmallVec::new();
        if normals.is_empty() {
            normals.resize(mesh.faces.len(), None);
        }
        let mut r = Vec3::ZERO;
        for &(_, corner) in group {
            let h = corner.index();
            let fi = face_of(h);
            let n = *normals[fi].get_or_insert_with(|| mesh.face_normal(fi));
            let e = if corner.forward() { d } else { -d };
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

    // With complete triangle edges, zero bad groups means every edge is
    // paired or on the seam. Each non-seam corner then has one successor
    // and one predecessor at the same vertex, so its fan is a closed cycle.
    if triangles && bad == 0 && keys.len() == nh && nh <= u32::MAX as usize {
        split_triangle_fans(mesh, &mut split_scratch.fan_next, &split_scratch.blocked, &mut split_scratch.seen);
        put_split_touching_scratch(split_scratch);
        if mesh.verts.len() != nv {
            return (count_bad_or_unoriented_edges(mesh, fz), None, true);
        }
        debug_assert_eq!(count_bad_or_unoriented_edges(mesh, fz), 0);
        return (0, Some(keys), false);
    }

    // Corner `c` (same index as its outgoing half-edge) sits at vertex `f[k]`. Corners sharing a
    // paired edge at that vertex form one fan; a vertex touching an unpaired edge is not split.
    let mut solid_pairs = vec![true; nm_fans.len()];
    let mut parent: Vec<u32> = Vec::new();
    for attempt in 0..2 {
        for (fan, &solid) in nm_fans.iter().zip(&solid_pairs) {
            let m = fan.len();
            let off = if solid { 0 } else { 1 };
            for t in (0..m).step_by(2) {
                let (a, b) = (fan[(t + off) % m], fan[(t + off + 1) % m]);
                split_scratch.fan_next[a as usize] = next_he(b);
                split_scratch.fan_next[b as usize] = next_he(a);
            }
        }
        parent.clear();
        parent.extend(0..nh as u32);
        split_scratch.blocked.fill(false);
        for h in 0..nh as u32 {
            let next = split_scratch.fan_next[h as usize];
            if next == NONE {
                let (u, v) = he_verts(h);
                if u < nv && v < nv {
                    split_scratch.blocked[u] = true;
                    split_scratch.blocked[v] = true;
                }
                continue;
            }
            crate::invariants::dsu_union(&mut parent, h, next);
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
            if v >= nv || split_scratch.blocked[v] {
                continue;
            }
            let r = crate::invariants::dsu_find(&mut parent, face_start(fi) + k as u32);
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
    put_split_touching_scratch(split_scratch);
    // Reuse the sorted groups only when they still describe every half-edge.
    if split || keys.len() != nh {
        (count_bad_or_unoriented_edges(mesh, fz), None, split)
    } else {
        debug_assert_eq!(bad, count_bad_or_unoriented_edges(mesh, fz));
        (bad, ((bad == 0 || keep_bad_edges) && triangles).then_some(keys), false)
    }
}

struct SplitTouchingScratch {
    fan_next: Vec<u32>,
    blocked: Vec<bool>,
    seen: Vec<bool>,
}

thread_local! {
    static SPLIT_TOUCHING_SCRATCH: std::cell::RefCell<SplitTouchingScratch> = const {
        std::cell::RefCell::new(SplitTouchingScratch {
            fan_next: Vec::new(),
            blocked: Vec::new(),
            seen: Vec::new(),
        })
    };
}

#[inline]
fn put_split_touching_scratch(scratch: SplitTouchingScratch) {
    if scratch.fan_next.capacity() <= 65_536 && scratch.blocked.capacity() <= 32_768 {
        SPLIT_TOUCHING_SCRATCH.with(|cell| {
            *cell.borrow_mut() = scratch;
        });
    }
}

/// Visit each closed fan once, consuming its successor links. Starting in
/// corner order preserves the original vertex and the order of its copies.
fn split_triangle_fans(
    mesh: &mut PolyMesh,
    fan_next: &mut [u32],
    blocked: &[bool],
    seen: &mut Vec<bool>,
) {
    seen.clear();
    seen.resize(mesh.verts.len(), false);
    for start in 0..fan_next.len() {
        if fan_next[start] == u32::MAX {
            continue;
        }
        let v = mesh.faces[start / 3].verts[start % 3];
        if blocked[v] {
            continue;
        }
        let split = seen[v];
        seen[v] = true;
        let copy = mesh.verts.len();
        if split {
            mesh.verts.push(mesh.verts[v]);
        }
        let mut h = start;
        loop {
            if split {
                mesh.faces[h / 3].verts[h % 3] = copy;
            }
            h = std::mem::replace(&mut fan_next[h], u32::MAX) as usize;
            if h == start {
                break;
            }
        }
    }
}

#[inline]
fn position_hash(k: [u64; 3]) -> usize {
    let h = k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ k[1].rotate_left(21).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ k[2].rotate_left(42).wrapping_mul(0x94D0_49BB_1331_11EB);
    (h ^ (h >> 32)) as usize
}

thread_local! {
    static INTERN_SLOTS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    static ASSEMBLE_ENTRIES: std::cell::RefCell<Vec<TriangleEntry>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Weld and cancel compact index triples before materializing the much larger Faces.
fn assemble_triangles(out_tris: &[OutTri]) -> PolyMesh {
    let mut m = PolyMesh::new();
    m.verts.reserve(out_tris.len() + 4);
    // Pre-collapse bit-identical `[u64; 3]` vertex positions as triangles are unpacked (canonical
    // `plane_meet_point` and `long_edge_points` emit exact shared endpoints across edges, shrinking
    // the weld input vertex count ~5-6x while preserving first-seen vertex ordering).
    // Closed manifold meshes have V ≈ F/2, so `2 * F` slots (~25% load) keeps the table inside L1
    // instead of sizing for `3 * F` distinct corners; reuse warm TLS storage across booleans.
    let cap = (out_tris.len() * 2 + 1).next_power_of_two().max(64);
    let mut exact_slots = INTERN_SLOTS.with(|cell| {
        let mut buf = cell.take();
        buf.clear();
        buf.resize(cap, u32::MAX);
        buf
    });
    #[cold]
    #[inline(never)]
    fn grow_exact_slots(verts: &[Vec3], exact_slots: &mut Vec<u32>) {
        let new_cap = exact_slots.len() * 2;
        let mask = new_cap - 1;
        let mut next = vec![u32::MAX; new_cap];
        for (id, &p) in verts.iter().enumerate() {
            let mut slot = position_hash(Frozen::key(p)) & mask;
            while next[slot] != u32::MAX {
                slot = (slot + 1) & mask;
            }
            next[slot] = id as u32;
        }
        *exact_slots = next;
    }
    #[inline(always)]
    fn intern_vert(p: Vec3, verts: &mut Vec<Vec3>, exact_slots: &mut Vec<u32>) -> u32 {
        let key = Frozen::key(p);
        let mask = exact_slots.len() - 1;
        let mut slot = position_hash(key) & mask;
        loop {
            let entry = exact_slots[slot];
            if entry == u32::MAX {
                let id = verts.len() as u32;
                verts.push(p);
                exact_slots[slot] = id;
                if verts.len() * 4 >= exact_slots.len() * 3 {
                    grow_exact_slots(verts, exact_slots);
                }
                return id;
            }
            let [x, y, z] = Frozen::key(verts[entry as usize]);
            if (x == key[0]) & (y == key[1]) & (z == key[2]) {
                return entry;
            }
            slot = (slot + 1) & mask;
        }
    }
    let mut entries = ASSEMBLE_ENTRIES.with(|cell| cell.take());
    entries.clear();
    if entries.capacity() < out_tris.len() {
        entries.reserve(out_tris.len());
    }
    for (idx, ot) in out_tris.iter().enumerate() {
        let ids = ot.v.map(|p| intern_vert(p, &mut m.verts, &mut exact_slots));
        entries.push((ids, idx as u32));
    }
    if exact_slots.capacity() <= 65_536 {
        INTERN_SLOTS.with(|cell| {
            *cell.borrow_mut() = exact_slots;
        });
    }

    let welded = crate::mesh::weld_remap(&m.verts, 1e-6);
    m.verts = welded.verts;
    entries.retain_mut(|(ids, source)| {
        let [a, b, c] = ids.map(|i| welded.remap[i as usize]);
        if a == b || b == c || c == a {
            return false;
        }
        // Match weld_and_clean's triangle area test.
        let ab = m.verts[b] - m.verts[a];
        let ac = m.verts[c] - m.verts[a];
        if ab.cross(ac).len_sq() > 1e-24 {
            (*ids, *source) = triangle_entry(a, b, c, *source);
            true
        } else {
            false
        }
    });

    // Preserve the original numbering: discard vertices orphaned by welding,
    // but keep vertices whose last face disappears during cancellation.
    if entries.len() != out_tris.len() {
        let mut compact = vec![u32::MAX; m.verts.len()];
        for &(ids, _) in &entries {
            for id in ids {
                compact[id as usize] = 0;
            }
        }
        let mut next = 0;
        for (old, slot) in compact.iter_mut().enumerate() {
            if *slot != u32::MAX {
                m.verts[next] = m.verts[old];
                *slot = next as u32;
                next += 1;
            }
        }
        m.verts.truncate(next);
        for (ids, _) in &mut entries {
            *ids = ids.map(|i| compact[i as usize]);
        }
    }

    // Stash tag_idx in op_id until cleanup finishes. The first surviving source
    // supplies provenance even when the net winding is opposite to its own.
    m.faces.reserve(entries.len());
    emit_uncancelled(&mut entries, |source, verts| {
        let ot = &out_tris[source];
        let mut f = Face::new(SmallVec::from_slice(&verts), ot.lineage, ot.tag_idx);
        f.mat_id = ot.mat_id;
        f.surface = ot.surface;
        m.faces.push(f);
    });
    if entries.capacity() <= 32_768 {
        entries.clear();
        ASSEMBLE_ENTRIES.with(|cell| {
            *cell.borrow_mut() = entries;
        });
    }
    m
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
    out_tris: Vec<OutTri>,
    tag_table: &[(SmallVec<[Tag; 2]>, u32)],
    color_srcs: &[ColorSrc],
    fallback_op_id: u32,
    fz: &Frozen,
) -> (PolyMesh, usize) {
    let mut m = assemble_triangles(&out_tris);
    recycle_out_tris_buf(out_tris);
    let (mut bad, mut sorted_edges, mut did_split) = split_touching_solids_impl(&mut m, fz, None, true);
    if bad > 0 {
        let init_edges = sorted_edges.take();
        eliminate_t_junctions_with_edges(&mut m, 1e-5, fz, init_edges.as_deref());
        drop(init_edges);
        cancel_opposing_and_dup_tris(&mut m);
        let (conformed, conform_edges) = conform_touching_edges_with_edges(&mut m, fz);
        let pre_split = if conformed {
            cancel_opposing_and_dup_tris(&mut m);
            None
        } else {
            conform_edges
        };
        let (new_bad, new_edges, split2) = split_touching_solids_impl(&mut m, fz, pre_split, false);
        bad = new_bad;
        sorted_edges = new_edges;
        did_split |= split2;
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
    let mut slivers_changed = false;
    let mut reused_edges = sorted_edges;
    let pinned = if bad == 0 && did_split {
        coincident_vertex_mask(&m)
    } else {
        Vec::new()
    };
    if bad == 0 && m.faces.len() > 12 {
        let mut undo = FaceVertsUndo::new();
        let (changed, edges) =
            unfold_coplanar_slivers(&mut m, Some(&mut undo), reused_edges.take(), &pinned);
        slivers_changed = changed;
        if changed && has_bad_edges(&m, fz, edges.as_ref()) {
            for (fi, verts) in undo {
                m.faces[fi].verts = verts;
            }
            reused_edges = None;
        } else {
            reused_edges = edges;
        }
    }
    if bad == 0 && m.faces.len() > 24 {
        simplify_assembled_mesh(&mut m, fz, slivers_changed, reused_edges, &pinned);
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
            // Assembly leaves tags empty. Fill the inline slots directly for
            // short lists and let SmallVec allocate once for longer lists.
            debug_assert!(f.tags.is_empty());
            if tags.len() <= 2 {
                for tag in tags {
                    f.tags.push(tag.clone());
                }
            } else {
                f.tags = tags.clone();
            }
        } else {
            f.op_id = fallback_op_id;
        }
    }
    (m, bad)
}

/// Simplify before resolving the assembly's temporary tag indices and corner colors.
fn simplify_assembled_mesh(
    m: &mut PolyMesh,
    fz: &Frozen,
    slivers_changed: bool,
    initial_edges: Option<TriangleEdges>,
    pinned: &[bool],
) {
    // Verify we can snapshot triangles losslessly before touching `m`, and delay the actual
    // clone until a simplification or flip pass is about to mutate the mesh.
    for f in &m.faces {
        debug_assert!(f.tags.is_empty() && f.colors.is_empty() && f.uvs.is_empty());
        let &[a, b, c] = f.verts.as_slice() else { return };
        // Any high bit in the three indices would be lost on conversion.
        if u32::try_from(a | b | c).is_err() {
            return;
        }
    }
    type SavedFace = ([u32; 3], crate::mesh::LineageId, u32, u16, Option<crate::analytic::SurfaceRef>);
    let mut saved: Option<(Vec<SavedFace>, Vec<Vec3>)> = None;
    let capture = |mesh: &PolyMesh, saved: &mut Option<(Vec<SavedFace>, Vec<Vec3>)>| {
        if saved.is_some() {
            return;
        }
        let mut faces = Vec::with_capacity(mesh.faces.len());
        for f in &mesh.faces {
            if let &[a, b, c] = f.verts.as_slice() {
                faces.push(([a as u32, b as u32, c as u32], f.lineage, f.op_id, f.mat_id, f.surface));
            }
        }
        *saved = Some((faces, mesh.verts.clone()));
    };
    let mut changed = simplify_coplanar_mesh_with(m, fz, pinned, |mesh| capture(mesh, &mut saved));
    let mut edges = if changed { None } else { initial_edges };
    // Repeat only if simplification mutated the mesh or the first sliver pass hit its pass cap
    // without converging (`edges.is_none()`). When `changed == false` and `edges.is_some()`, the
    // first `unfold_coplanar_slivers` already exited at a fixed point on this exact mesh.
    if changed || (slivers_changed && edges.is_none()) {
        capture(m, &mut saved);
        let (flipped, sorted) = unfold_coplanar_slivers(m, None, edges.take(), pinned);
        changed |= flipped;
        edges = sorted;
    }
    // Check edge manifoldness before Delaunay flipping so we reuse the already-sorted `edges`.
    // `delaunay_flip_coplanar` only flips interior manifold edges into absent diagonals, so it
    // preserves the exact set of bad/unoriented edges and never needs a second full edge sort.
    if changed && has_bad_edges(m, fz, edges.as_ref()) {
        if let Some((saved_faces, saved_verts)) = saved {
            m.verts = saved_verts;
            m.faces.clear();
            m.faces.extend(saved_faces.into_iter().map(|(tri, lineage, op_id, mat_id, surface)| {
                let verts = SmallVec::from_slice(&tri.map(|i| i as usize));
                let mut face = Face::new(verts, lineage, op_id);
                face.mat_id = mat_id;
                face.surface = surface;
                face
            }));
        }
        return;
    }
    // Localized rebuilds only: a whole-mesh boolean keeps its established triangulation,
    // which later operators (bevel, selectors) are tuned against.
    if !fz.keys.is_empty() {
        let flipped = delaunay_flip_coplanar(m, edges.as_ref(), pinned);
        debug_assert!(!flipped || !has_bad_edges(m, fz, None));
        let _ = flipped;
    }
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

// Retain up to 65,536 corners (~1 MiB temp edges + counts) on the calling thread so dense
// meshes (e.g. 48x32 spheres at ~18k corners) reuse warm buffers without `madvise` churn.
const MAX_CACHED_CORNERS: usize = 65_536;

#[derive(Default)]
struct EdgeSortScratch {
    counts: Vec<u32>,
    tmp: TriangleEdges,
}

thread_local! {
    static EDGE_SORT_SCRATCH: std::cell::RefCell<EdgeSortScratch> = const {
        std::cell::RefCell::new(EdgeSortScratch { counts: Vec::new(), tmp: Vec::new() })
    };
}

fn triangle_edges(mesh: &PolyMesh) -> TriangleEdges {
    let nv = mesh.verts.len();
    let n = mesh.faces.len() * 3;
    // Avoid full vertex tables for small or sparse patches. The counts and
    // outgoing corner indices must also fit in u32.
    if n < 256 || nv > n / 2 || n > u32::MAX as usize {
        let mut edges = collect_triangle_edges(mesh, |_, _| {});
        sort_by_vertex(&mut edges, |edge| (edge.0 >> 32) as usize);
        return edges;
    }

    // An outlier must not evict or enlarge this worker's reusable buffers.
    if n > MAX_CACHED_CORNERS {
        return sort_triangle_edges(mesh, &mut EdgeSortScratch::default());
    }
    EDGE_SORT_SCRATCH.with_borrow_mut(|scratch| sort_triangle_edges(mesh, scratch))
}

fn sort_triangle_edges(mesh: &PolyMesh, scratch: &mut EdgeSortScratch) -> TriangleEdges {
    let nv = mesh.verts.len();
    let EdgeSortScratch { counts, tmp } = scratch;
    // Reset all counts, but keep the allocation. Reserve exactly so growing a
    // cached patch cannot double the buffers beyond the per-worker limit.
    counts.clear();
    counts.reserve_exact(2 * nv);
    counts.resize(2 * nv, 0);
    let (low, high) = counts.split_at_mut(nv);
    let mut edges = collect_triangle_edges(mesh, |lo, hi| {
        low[lo] += 1;
        high[hi] += 1;
    });
    // Turn both endpoint histograms into independent write cursors in one pass.
    let (mut lo, mut hi) = (0, 0);
    for (l, h) in low.iter_mut().zip(high.iter_mut()) {
        let next = (lo + *l, hi + *h);
        *l = lo;
        *h = hi;
        (lo, hi) = next;
    }

    // Corners arrive in increasing index order. Two stable passes, first
    // by the larger endpoint and then by the smaller, preserve that tie-break.
    // The first scatter overwrites every active slot, even on a smaller mesh.
    if tmp.len() < edges.len() {
        tmp.reserve_exact(edges.len() - tmp.len());
        tmp.resize(edges.len(), (0, DirectedCorner(0)));
    }
    let tmp = &mut tmp[..edges.len()];
    for &edge in &edges {
        let slot = &mut high[edge.0 as u32 as usize];
        tmp[*slot as usize] = edge;
        *slot += 1;
    }
    for &edge in tmp.iter() {
        let slot = &mut low[(edge.0 >> 32) as usize];
        edges[*slot as usize] = edge;
        *slot += 1;
    }
    edges
}

fn collect_triangle_edges(mesh: &PolyMesh, mut count: impl FnMut(usize, usize)) -> TriangleEdges {
    let mut edges = Vec::with_capacity(mesh.faces.len() * 3);
    for (fi, f) in mesh.faces.iter().enumerate() {
        let &[a, b, c] = f.verts.as_slice() else {
            continue;
        };
        for (ei, (u, v)) in [(a, b), (b, c), (c, a)].into_iter().enumerate() {
            if u != v && u < mesh.verts.len() && v < mesh.verts.len() {
                let (lo, hi) = (u.min(v), u.max(v));
                count(lo, hi);
                let key = ((lo as u64) << 32) | hi as u64;
                edges.push((key, DirectedCorner::new((3 * fi + ei) as u32, u, v)));
            }
        }
    }
    edges
}

/// Reuse complete, current triangle groups when available. A lone edge
/// is allowed only on the seam of a localized rebuild.
fn has_bad_edges(mesh: &PolyMesh, fz: &Frozen, edges: Option<&TriangleEdges>) -> bool {
    let Some(edges) = edges else {
        return count_bad_or_unoriented_edges(mesh, fz) > 0;
    };
    let fmask = fz.mask(&mesh.verts);
    for group in edges.chunk_by(|a, b| a.0 == b.0) {
        match group {
            [(_, a), (_, b)] if a.forward() != b.forward() => {}
            [(key, _)] if fz.seam_edge(&fmask, &mesh.verts, *key) => {}
            _ => return true,
        }
    }
    mesh.faces.is_empty()
}

/// Unfold 180°-folded coplanar sliver triangles across shared interior manifold edges via exact
/// zero-geometry-change edge flips `(a, b) -> (c, d)`. Preserves manifoldness, winding, and volume
/// while eliminating self-intersections caused by seam snapping across ultra-thin coplanar wedges.
/// When `undo` is provided, records the original vertex list of each face before its first edit.
/// Returns the sorted edges only if the last pass left a complete triangle list unchanged.
fn unfold_coplanar_slivers(
    mesh: &mut PolyMesh,
    mut undo: Option<&mut FaceVertsUndo>,
    mut sorted_edges: Option<TriangleEdges>,
    pinned: &[bool],
) -> (bool, Option<TriangleEdges>) {
    let nf = mesh.faces.len();
    if nf < 4 {
        return (false, None);
    }
    const NEXT3: [usize; 3] = [1, 2, 0];
    const PREV3: [usize; 3] = [2, 0, 1];
    let mut ever_saved = if undo.is_some() {
        vec![false; nf]
    } else {
        Vec::new()
    };
    let mut any_changed = false;
    for _pass in 0..4 {
        // Only the first pass can use the original topology. A flip changes both rings.
        let edge_inc = sorted_edges.take().unwrap_or_else(|| triangle_edges(mesh));
        let has_edge = |u: usize, v: usize| -> bool {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            let ek = (lo << 32) | hi;
            edge_inc.binary_search_by_key(&ek, |edge| edge.0).is_ok()
        };

        let mut flipped_face: Vec<bool> = Vec::new();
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
                let h1 = edge_inc[i].1.index() as usize;
                let h2 = edge_inc[i + 1].1.index() as usize;
                let (f1, e1) = (h1 / 3, h1 % 3);
                let (f2, e2) = (h2 / 3, h2 % 3);
                let face1 = &mesh.faces[f1];
                let face2 = &mesh.faces[f2];
                if (!flipped_any || (!flipped_face[f1] && !flipped_face[f2]))
                    && face1.mat_id == face2.mat_id
                    && face1.op_id == face2.op_id
                    && face1.lineage == face2.lineage
                    && face1.surface == face2.surface
                {
                    let a = face1.verts[e1];
                    let b = face1.verts[NEXT3[e1]];
                    let c = face1.verts[PREV3[e1]];
                    let a2 = face2.verts[e2];
                    let b2 = face2.verts[NEXT3[e2]];
                    let d = face2.verts[PREV3[e2]];
                    // Must be consistently opposed half-edges: f1 has (a -> b), f2 has (b -> a)
                    if a2 == b
                        && b2 == a
                        && c != d
                        && !(is_frozen(pinned, a) && is_frozen(pinned, b))
                    {
                        let pa = mesh.verts[a];
                        let pb = mesh.verts[b];
                        let pc = mesh.verts[c];
                        let pd = mesh.verts[d];
                        let ab = pb - pa;
                        let n1 = ab.cross(pc - pa);
                        let n2 = (-ab).cross(pd - pb);
                        let l1_sq = n1.len_sq();
                        let l2_sq = n2.len_sq();
                        let dot = n1.dot(n2);
                        // Sqrt-free guard with conservative margins before exact `sqrt` checks:
                        // skips >99.9% of healthy interior edges without any ULP boundary change.
                        let maybe_folded = dot < 0.0
                            && l1_sq > 0.0
                            && l2_sq > 0.0
                            && dot * dot >= 0.99 * l1_sq * l2_sq;
                        let maybe_cap = l2_sq <= 1e-19 * l1_sq || l1_sq <= 1e-19 * l2_sq;
                        if !(maybe_folded || maybe_cap) {
                            i = j;
                            continue;
                        }
                        let l1 = l1_sq.sqrt();
                        let l2 = l2_sq.sqrt();
                        let is_folded =
                            l1 > 1e-18 && l2 > 1e-18 && dot < -(1.0 - 1e-4) * l1 * l2;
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
                                        if flipped_face.is_empty() {
                                            flipped_face.resize(nf, false);
                                        }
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
            // Only a pass without flips still describes the current topology.
            return (any_changed, (edge_inc.len() == 3 * nf).then_some(edge_inc));
        }
    }
    (any_changed, None)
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

    fn reset(&mut self, n_edges: usize) {
        let cap = (n_edges.saturating_mul(2)).next_power_of_two().max(64);
        self.slots.clear();
        self.slots.resize(cap, Self::EMPTY);
        self.mask = cap - 1;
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

struct FlipScratch {
    twin: Vec<u32>,
    edge_set: FlipEdgeSet,
    queue: std::collections::VecDeque<u32>,
    in_queue: Vec<bool>,
}

thread_local! {
    static FLIP_SCRATCH: std::cell::RefCell<FlipScratch> = const {
        std::cell::RefCell::new(FlipScratch {
            twin: Vec::new(),
            edge_set: FlipEdgeSet { slots: Vec::new(), mask: 0 },
            queue: std::collections::VecDeque::new(),
            in_queue: Vec::new(),
        })
    };
}

/// Delaunay edge flips between coplanar triangles of one planar region (same material, tag and
/// analytic surface) using a single-build half-edge twin table and dirty-edge worklist.
fn delaunay_flip_coplanar(
    mesh: &mut PolyMesh,
    sorted_edges: Option<&TriangleEdges>,
    pinned: &[bool],
) -> bool {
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
    let fresh;
    let edge_inc = if let Some(edges) = sorted_edges {
        edges
    } else {
        fresh = triangle_edges(mesh);
        &fresh
    };

    let n_he = nf * 3;
    FLIP_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let FlipScratch {
            twin,
            edge_set,
            queue,
            in_queue,
        } = &mut *s;
        twin.clear();
        twin.resize(n_he, u32::MAX);
        queue.clear();
        queue.reserve(nf);
        in_queue.clear();
        in_queue.resize(n_he, false);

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
            let mut j = i + 1;
            while j < edge_inc.len() && edge_inc[j].0 == ek {
                j += 1;
            }
            if j - i == 2 {
                let h1 = edge_inc[i].1.index();
                let h2 = edge_inc[i + 1].1.index();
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

        let mut edge_set_built = false;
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
            // Test geometric improvement in L1 before building/probing the undirected edge hash set
            // (>90% of interior edges are already locally Delaunay).
            if !flip_improves_coplanar(mesh.verts[a], mesh.verts[b], mesh.verts[c], mesh.verts[d]) {
                continue;
            }
            if !edge_set_built {
                edge_set.reset(edge_inc.len() / 2 + 16);
                let mut k = 0;
                while k < edge_inc.len() {
                    let ek = edge_inc[k].0;
                    edge_set.insert(ek);
                    k += 1;
                    while k < edge_inc.len() && edge_inc[k].0 == ek {
                        k += 1;
                    }
                }
                edge_set_built = true;
            }
            let cd_key = ukey(c, d);
            if edge_set.contains(cd_key) {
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
        if twin.capacity() > 65_536 {
            *twin = Vec::new();
        }
        if edge_set.slots.capacity() > 65_536 {
            edge_set.slots = Vec::new();
            edge_set.mask = 0;
        }
        if queue.capacity() > 65_536 {
            *queue = std::collections::VecDeque::new();
        }
        if in_queue.capacity() > 65_536 {
            *in_queue = Vec::new();
        }
        flips > 0
    })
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
    // Sqrt-free coplanar facing pre-filter with 10x conservative margin (exact check below).
    let n1_dot_n2 = n1.dot(n2);
    if n1_dot_n2 <= 0.0 || n1_dot_n2 * n1_dot_n2 < (1.0 - 1e-11) * (1.0 - 1e-11) * l1_sq * l2_sq {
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
#[cfg(test)]
fn simplify_coplanar_mesh(mesh: &mut PolyMesh, fz: &Frozen) -> bool {
    simplify_coplanar_mesh_with(mesh, fz, &[], |_| {})
}

fn simplify_coplanar_mesh_with(
    mesh: &mut PolyMesh,
    fz: &Frozen,
    pinned: &[bool],
    mut before_commit: impl FnMut(&PolyMesh),
) -> bool {
    let nv = mesh.verts.len();
    let nf = mesh.faces.len();
    if nf < 12 || nv < 8 || nv > u32::MAX as usize {
        return false;
    }
    const NONE: u32 = u32::MAX;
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
    // Keep the changing triangle indices, metadata, and original normal packed together
    // so the 3-pass collapse loop never touches the much larger `mesh.faces` array.
    struct CollapseTri {
        verts: [u32; 3],
        op_id: u32,
        lineage: LineageId,
        mat_id: u16,
        surface: Option<SurfaceRef>,
        normal: Vec3,
    }
    let mut triangles = Vec::with_capacity(nf);
    // Single-pass candidate pre-filter packed per vertex: `[deg_or_rejected, first_face,
    // second_plane_face, second_surf_face]`. On strictly curved shells no vertex has `<= 2`
    // distinct incident planes, so we return early without allocating `v_faces` or scratch maps.
    let mut v_info = vec![[0u32, NONE, NONE, NONE]; nv];
    let mut has_non_tri = false;
    let can_prefilter = nf < (NONE as usize) / 3;

    for (fi, f) in mesh.faces.iter().enumerate() {
        let &[i, j, k] = f.verts.as_slice() else {
            triangles.push(CollapseTri {
                verts: [0; 3],
                op_id: 0,
                lineage: 0,
                mat_id: 0,
                surface: None,
                normal: Vec3::ZERO,
            });
            has_non_tri = true;
            continue;
        };
        let verts_u = [i, j, k];
        let [a, b, c] = verts_u.map(|v| mesh.verts[v]);
        let n = (b - a).cross(c - a).normalized();
        triangles.push(CollapseTri {
            verts: [i as u32, j as u32, k as u32],
            op_id: f.op_id,
            lineage: f.lineage,
            mat_id: f.mat_id,
            surface: f.surface,
            normal: n,
        });
        if !can_prefilter {
            continue;
        }
        let deg_bad = n.len_sq() < 0.5;
        for vi in verts_u {
            let info = &mut v_info[vi];
            if info[0] == NONE {
                continue;
            }
            if is_frozen(&fmask, vi) || deg_bad {
                info[0] = NONE;
                continue;
            }
            let first = info[1];
            if first == NONE {
                info[1] = fi as u32;
                info[0] = 1;
                continue;
            }
            let f0 = &triangles[first as usize];
            if f.mat_id != f0.mat_id {
                info[0] = NONE;
                continue;
            }
            if f.surface != f0.surface {
                let s2 = info[3];
                if s2 == NONE {
                    info[3] = fi as u32;
                } else if f.surface != triangles[s2 as usize].surface {
                    info[0] = NONE;
                    continue;
                }
            }
            let src = f.op_id;
            let lin = f.lineage;
            let p2 = info[2];
            if f0.normal.dot(n) > 1.0 - 1e-6 {
                let s0 = f0.op_id;
                if f0.lineage != lin || (s0 != src && (s0 | src) & COLOR_SRC_BIT != 0) {
                    info[0] = NONE;
                    continue;
                }
            } else if p2 == NONE {
                info[2] = fi as u32;
            } else if triangles[p2 as usize].normal.dot(n) > 1.0 - 1e-6 {
                let t2 = &triangles[p2 as usize];
                let s1 = t2.op_id;
                if t2.lineage != lin || (s1 != src && (s1 | src) & COLOR_SRC_BIT != 0) {
                    info[0] = NONE;
                    continue;
                }
            } else {
                info[0] = NONE;
                continue;
            }
            info[0] = info[0].saturating_add(1);
        }
    }

    // `0` = clean, `1` = prefilter-verified candidate (`v_info[u]` holds exact 1..2 planes),
    // `2` = dirty after a neighboring collapse (must re-verify incident planes/surfaces).
    let mut dirty_v = vec![0u8; nv];
    let mut any_candidate = false;
    if can_prefilter {
        for (dirty, info) in dirty_v.iter_mut().zip(v_info.iter()) {
            let deg = info[0];
            if deg != NONE && deg >= 3 && !(info[3] != NONE && info[2] == NONE) {
                *dirty = 1;
                any_candidate = true;
            }
        }
        if !any_candidate {
            return false;
        }
    } else {
        dirty_v.fill(2);
    }

    let mut alive = vec![true; nf];
    let mut v_faces: Vec<SmallVec<[u32; 8]>> = vec![SmallVec::new(); nv];
    for (fi, t) in triangles.iter().enumerate() {
        if has_non_tri && mesh.faces[fi].verts.len() != 3 {
            alive[fi] = false;
            continue;
        }
        for vi in t.verts {
            v_faces[vi as usize].push(fi as u32);
        }
    }

    let mut total_collapsed = 0usize;
    let mut nbrs_u: SmallVec<[usize; 16]> = SmallVec::new();
    // A fresh stamp distinguishes each neighbor collection and each link test.
    let mut neighbor_stamp = vec![0u32; nv];
    let mut stamp = 0u32;
    let mut needs_prune = vec![false; nv];

    for _pass in 0..3 {
        let mut pass_collapsed = 0usize;
        for u in 0..nv {
            let state = dirty_v[u];
            if state == 0 {
                continue;
            }
            dirty_v[u] = 0;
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
            // A third distinct plane makes this a corner, so two slots suffice.
            let mut planes = [(Vec3::ZERO, 0u32, 0 as LineageId); 2];
            let mut count = 0;
            if state == 1 {
                // Untouched since the prefilter pass: `v_info[u]` already verified material,
                // surface count, non-degenerate normals, lineage, COLOR_SRC_BIT, and <= 2 planes.
                let info = v_info[u];
                let t0 = &triangles[info[1] as usize];
                planes[0] = (t0.normal, t0.op_id, t0.lineage);
                count = 1;
                if info[2] != NONE {
                    let t1 = &triangles[info[2] as usize];
                    planes[1] = (t1.normal, t1.op_id, t1.lineage);
                    count = 2;
                }
            } else {
                // Check distinct plane normals, consistent material, and analytic surface groups across incident faces of `u`
                let first = v_faces[u][0] as usize;
                let mat0 = triangles[first].mat_id;
                let surface0 = triangles[first].surface;
                // None is itself a surface group. Keep a separate outer option
                // to distinguish it from an unused second slot.
                let mut second_surface = None;
                let mut skip = false;
                for &fi32 in &v_faces[u] {
                    let t = &triangles[fi32 as usize];
                    if t.mat_id != mat0 {
                        skip = true;
                        break;
                    }
                    if t.surface != surface0 && *second_surface.get_or_insert(t.surface) != t.surface {
                        skip = true;
                        break;
                    }
                    let n = t.normal;
                    if n.len_sq() < 0.5 {
                        skip = true;
                        break;
                    }
                    // A collapse reshapes the faces of one plane among themselves; between two source
                    // faces with distinct lineages (or a colored source), that would cross a chart boundary.
                    let src = t.op_id;
                    let lin = t.lineage;
                    match planes[..count].iter().find(|(p, _, _)| p.dot(n) > 1.0 - 1e-6) {
                        Some(&(_, s, l))
                            if l != lin || (s != src && (s | src) & COLOR_SRC_BIT != 0) =>
                        {
                            skip = true;
                            break;
                        }
                        Some(_) => {}
                        None if count == 2 => {
                            skip = true;
                            break;
                        }
                        None => {
                            planes[count] = (n, src, lin);
                            count += 1;
                        }
                    }
                }
                if skip || count == 0 || (second_surface.is_some() && count < 2) {
                    continue;
                }
            }
            let plane_srcs = &planes[..count];

            // Deduplicate before sorting using the same stamps as the link test.
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                neighbor_stamp.fill(0);
                stamp = 1;
            }
            nbrs_u.clear();
            let u32_idx = u as u32;
            for &fi32 in &v_faces[u] {
                for &vi32 in &triangles[fi32 as usize].verts {
                    if vi32 != u32_idx && neighbor_stamp[vi32 as usize] != stamp {
                        neighbor_stamp[vi32 as usize] = stamp;
                        nbrs_u.push(vi32 as usize);
                    }
                }
            }
            if nbrs_u.len() <= 16 {
                for idx in 1..nbrs_u.len() {
                    let cur = nbrs_u[idx];
                    let mut j = idx;
                    while j > 0 && nbrs_u[j - 1] > cur {
                        nbrs_u[j] = nbrs_u[j - 1];
                        j -= 1;
                    }
                    nbrs_u[j] = cur;
                }
            } else {
                nbrs_u.sort_unstable();
            }

            let pu = mesh.verts[u];
            let mut target_v = None;
            let mut shared_pair = [0usize; 2];

            'try_nbr: for &v in &nbrs_u {
                if is_frozen(&fmask, v) {
                    continue;
                }
                let dir = mesh.verts[v] - pu;
                let dlen_sq = dir.len_sq();
                if dlen_sq < 1e-20 {
                    continue;
                }
                // Exact zero-error plane/ridge constraint without sqrt/div:
                // `|p . (dir / dlen)| > 1e-5` iff `(p . dir)^2 > 1e-10 * dlen_sq`.
                let plane_lim = 1e-10 * dlen_sq;
                if plane_srcs.iter().any(|(p, _, _)| {
                    let dp = p.dot(dir);
                    dp * dp > plane_lim
                }) {
                    continue;
                }
                // Count shared alive faces between u and v (must be exactly 2)
                let v32 = v as u32;
                let mut scnt = 0usize;
                for &fi32 in &v_faces[u] {
                    let fv = &triangles[fi32 as usize].verts;
                    if fv[0] == v32 || fv[1] == v32 || fv[2] == v32 {
                        if scnt == 2 {
                            continue 'try_nbr;
                        }
                        shared_pair[scnt] = fi32 as usize;
                        scnt += 1;
                    }
                }
                if scnt != 2 {
                    continue;
                }

                // Ensure every remaining triangle incident to `u` stays valid & unflipped after `u -> v`
                // BEFORE loading/pruning/stamping cold `v_faces[v]` for the link condition.
                let pv = mesh.verts[v];
                for &fi32 in &v_faces[u] {
                    let fi = fi32 as usize;
                    if fi == shared_pair[0] || fi == shared_pair[1] {
                        continue;
                    }
                    let fv = &triangles[fi].verts;
                    let a = if fv[0] == u32_idx { pv } else { mesh.verts[fv[0] as usize] };
                    let b = if fv[1] == u32_idx { pv } else { mesh.verts[fv[1] as usize] };
                    let c = if fv[2] == u32_idx { pv } else { mesh.verts[fv[2] as usize] };
                    let cross = (b - a).cross(c - a);
                    let cl_sq = cross.len_sq();
                    let dot = cross.dot(triangles[fi].normal);
                    if cl_sq < 1e-20 || dot <= 0.0 || dot * dot < cl_sq * ((1.0 - 1e-4) * (1.0 - 1e-4)) {
                        continue 'try_nbr;
                    }
                }

                // Only prune `v_faces[v]` when one of `v`'s faces was actually killed
                if needs_prune[v] {
                    v_faces[v].retain(|fi| alive[*fi as usize]);
                    needs_prune[v] = false;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    neighbor_stamp.fill(0);
                    stamp = 1;
                }
                for &fi32 in &v_faces[v] {
                    for &vi32 in &triangles[fi32 as usize].verts {
                        if vi32 != v32 {
                            neighbor_stamp[vi32 as usize] = stamp;
                        }
                    }
                }
                let mut common = 0usize;
                for &vi in &nbrs_u {
                    if neighbor_stamp[vi] == stamp {
                        common += 1;
                        if common > 2 {
                            continue 'try_nbr;
                        }
                    }
                }
                if common != 2 {
                    continue;
                }

                target_v = Some(v);
                break;
            }

            if let Some(v) = target_v {
                let v32 = v as u32;
                alive[shared_pair[0]] = false;
                alive[shared_pair[1]] = false;
                for &dead_fi in &shared_pair {
                    for &vi32 in &triangles[dead_fi].verts {
                        let vi = vi32 as usize;
                        needs_prune[vi] = true;
                        if !is_frozen(&fmask, vi) {
                            dirty_v[vi] = 2;
                        }
                    }
                }
                let moved = std::mem::take(&mut v_faces[u]);
                for fi32 in moved {
                    let fi = fi32 as usize;
                    if !alive[fi] {
                        continue;
                    }
                    for vi32 in &mut triangles[fi].verts {
                        if *vi32 == u32_idx {
                            *vi32 = v32;
                        } else if !is_frozen(&fmask, *vi32 as usize) {
                            dirty_v[*vi32 as usize] = 2;
                        }
                    }
                    v_faces[v].push(fi32);
                }
                dirty_v[v] = 2;
                pass_collapsed += 1;
                total_collapsed += 1;
            }
        }
        if pass_collapsed == 0 {
            break;
        }
    }

    if total_collapsed > 0 {
        before_commit(mesh);
        // Commit surviving triangles in face order, preserving their provenance.
        let mut idx = 0usize;
        mesh.faces.retain_mut(|f| {
            let keep = alive[idx];
            if keep {
                let tv = triangles[idx].verts;
                f.verts.copy_from_slice(&[tv[0] as usize, tv[1] as usize, tv[2] as usize]);
            }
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
    /// Seam edges as canonically ordered endpoint key pairs.
    edges: Vec<([u64; 3], [u64; 3])>,
    /// Open-addressed hash slots into `keys` for O(1) `mask()` lookups.
    key_slots: Vec<u32>,
    /// Open-addressed hash slots into `edges` for O(1) `seam_edge()` lookups.
    edge_slots: Vec<u32>,
}

static NO_FROZEN: Frozen = Frozen::empty();

#[inline]
fn edge_pos_hash(a: [u64; 3], b: [u64; 3]) -> usize {
    position_hash(a) ^ position_hash(b).rotate_left(17)
}

impl Frozen {
    const fn empty() -> Self {
        Self {
            keys: Vec::new(),
            edges: Vec::new(),
            key_slots: Vec::new(),
            edge_slots: Vec::new(),
        }
    }

    fn new(keys: Vec<[u64; 3]>, edges: Vec<([u64; 3], [u64; 3])>) -> Self {
        let key_slots = if keys.is_empty() {
            Vec::new()
        } else {
            let cap = (keys.len() * 2 + 1).next_power_of_two().max(16);
            let mask = cap - 1;
            let mut slots = vec![u32::MAX; cap];
            for (idx, &k) in keys.iter().enumerate() {
                let mut s = position_hash(k) & mask;
                while slots[s] != u32::MAX {
                    if keys[slots[s] as usize] == k {
                        break;
                    }
                    s = (s + 1) & mask;
                }
                if slots[s] == u32::MAX {
                    slots[s] = idx as u32;
                }
            }
            slots
        };
        let edge_slots = if edges.is_empty() {
            Vec::new()
        } else {
            let cap = (edges.len() * 2 + 1).next_power_of_two().max(16);
            let mask = cap - 1;
            let mut slots = vec![u32::MAX; cap];
            for (idx, &(ku, kv)) in edges.iter().enumerate() {
                let mut s = edge_pos_hash(ku, kv) & mask;
                while slots[s] != u32::MAX {
                    if edges[slots[s] as usize] == (ku, kv) {
                        break;
                    }
                    s = (s + 1) & mask;
                }
                if slots[s] == u32::MAX {
                    slots[s] = idx as u32;
                }
            }
            slots
        };
        Self {
            keys,
            edges,
            key_slots,
            edge_slots,
        }
    }

    #[inline]
    fn key(p: Vec3) -> [u64; 3] {
        [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]
    }

    /// Per-vertex frozen flags for `verts` (empty, i.e. all false, when nothing is frozen).
    fn mask(&self, verts: &[Vec3]) -> Vec<bool> {
        if self.key_slots.is_empty() {
            return Vec::new();
        }
        let mask = self.key_slots.len() - 1;
        verts
            .iter()
            .map(|&p| {
                let k = Self::key(p);
                let mut s = position_hash(k) & mask;
                loop {
                    let cur = self.key_slots[s];
                    if cur == u32::MAX {
                        return false;
                    }
                    if self.keys[cur as usize] == k {
                        return true;
                    }
                    s = (s + 1) & mask;
                }
            })
            .collect()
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
        if mask.is_empty()
            || self.edge_slots.is_empty()
            || !is_frozen(mask, u)
            || !is_frozen(mask, v)
        {
            return false;
        }
        let (ku, kv) = (Self::key(verts[u]), Self::key(verts[v]));
        let pair = if ku <= kv { (ku, kv) } else { (kv, ku) };
        let emask = self.edge_slots.len() - 1;
        let mut s = edge_pos_hash(pair.0, pair.1) & emask;
        loop {
            let cur = self.edge_slots[s];
            if cur == u32::MAX {
                return false;
            }
            if self.edges[cur as usize] == pair {
                return true;
            }
            s = (s + 1) & emask;
        }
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
    sort_by_vertex(&mut edges, |key| (key >> 32) as usize);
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

type TriangleEntry = ([u32; 3], u32);

#[inline]
fn triangle_entry(a: usize, b: usize, c: usize, source: u32) -> TriangleEntry {
    // All three vertices are distinct. The parity of the three pairwise
    // inversions gives the winding relative to the sorted vertex triple.
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    let mid = a ^ b ^ c ^ lo ^ hi;
    let odd = (a > b) ^ (a > c) ^ (b > c);
    let key = [lo as u32, mid as u32, hi as u32];
    (key, (source << 1) | u32::from(!odd))
}

/// Sort-based deterministic opposing/duplicate triangle cancellation (16B packed entries, zero String clones).
fn cancel_opposing_and_dup_tris(mesh: &mut PolyMesh) {
    let mut old_faces: Vec<Face> = std::mem::take(&mut mesh.faces);
    // Pack ([a, b, c]: [u32; 3], idx_sign: u32) = 16 bytes (half the size of ([usize; 3], u32, i32))
    let mut entries: Vec<TriangleEntry> = Vec::with_capacity(old_faces.len());
    for (idx, f) in old_faces.iter().enumerate() {
        if let &[a, b, c] = f.verts.as_slice() {
            if a != b && b != c && c != a {
                entries.push(triangle_entry(a, b, c, idx as u32));
            }
        }
    }
    mesh.faces.reserve(entries.len());
    emit_uncancelled(&mut entries, |source, verts| {
        let mut face = std::mem::replace(&mut old_faces[source], Face::new(SmallVec::new(), 0, 0));
        face.verts = SmallVec::from_slice(&verts);
        mesh.faces.push(face);
    });
}

struct EmitScratch {
    ends: Vec<u32>,
    out: Vec<TriangleEntry>,
}

thread_local! {
    static EMIT_SCRATCH: std::cell::RefCell<EmitScratch> = const {
        std::cell::RefCell::new(EmitScratch {
            ends: Vec::new(),
            out: Vec::new(),
        })
    };
}

fn emit_uncancelled(entries: &mut [TriangleEntry], mut emit: impl FnMut(usize, [usize; 3])) {
    #[inline(always)]
    fn bc_key(e: &TriangleEntry) -> u64 {
        (u64::from(e.0[1]) << 32) | u64::from(e.0[2])
    }
    #[inline(always)]
    fn less_bc(a: &TriangleEntry, b: &TriangleEntry) -> bool {
        let ka = bc_key(a);
        let kb = bc_key(b);
        ka < kb || (ka == kb && a.1 < b.1)
    }

    let n = entries.len();
    if n < 64 || n > u32::MAX as usize {
        entries.sort_unstable();
        let mut i = 0;
        while i < n {
            let key = entries[i].0;
            let rep_idx = (entries[i].1 >> 1) as usize;
            let mut cnt: i32 = if (entries[i].1 & 1) != 0 { 1 } else { -1 };
            let mut j = i + 1;
            while j < n && entries[j].0 == key {
                cnt += if (entries[j].1 & 1) != 0 { 1 } else { -1 };
                j += 1;
            }
            if cnt != 0 {
                let [a, b, c] = key.map(|v| v as usize);
                emit(rep_idx, if cnt > 0 { [a, b, c] } else { [a, c, b] });
            }
            i = j;
        }
        return;
    }

    let max_vertex = entries.iter().map(|&(k, _)| k[0] as usize).max().unwrap_or(0);
    if max_vertex >= n.saturating_mul(4) {
        entries.sort_unstable();
        let mut i = 0;
        while i < n {
            let key = entries[i].0;
            let rep_idx = (entries[i].1 >> 1) as usize;
            let mut cnt: i32 = if (entries[i].1 & 1) != 0 { 1 } else { -1 };
            let mut j = i + 1;
            while j < n && entries[j].0 == key {
                cnt += if (entries[j].1 & 1) != 0 { 1 } else { -1 };
                j += 1;
            }
            if cnt != 0 {
                let [a, b, c] = key.map(|v| v as usize);
                emit(rep_idx, if cnt > 0 { [a, b, c] } else { [a, c, b] });
            }
            i = j;
        }
        return;
    }

    let mut scratch = EMIT_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            EmitScratch {
                ends: Vec::new(),
                out: Vec::new(),
            },
        )
    });
    scratch.ends.clear();
    scratch.ends.resize(max_vertex + 1, 0);
    for &(key, _) in entries.iter() {
        scratch.ends[key[0] as usize] += 1;
    }
    let mut offset = 0u32;
    for slot in &mut scratch.ends {
        let count = *slot;
        *slot = offset;
        offset += count;
    }
    scratch.out.clear();
    if scratch.out.capacity() < n {
        scratch.out.reserve(n);
    }
    {
        let spare = &mut scratch.out.spare_capacity_mut()[..n];
        for &entry in entries.iter() {
            let slot = &mut scratch.ends[entry.0[0] as usize];
            spare[*slot as usize].write(entry);
            *slot += 1;
        }
    }
    // SAFETY: `scratch.ends` was the exact prefix sum of bucket counts over `entries[..n]`,
    // so every slot in `0..n` was written once.
    unsafe {
        scratch.out.set_len(n);
    }

    // Within each vertex bucket `lo..hi`, `key[0]` is identical; sort and cancel using packed `(b, c)`.
    let out = &mut scratch.out;
    let mut lo = 0usize;
    for &end in &scratch.ends {
        let hi = end as usize;
        let len = hi - lo;
        if len == 0 {
            continue;
        }
        if len == 1 {
            let (key, src) = out[lo];
            let [a, b, c] = key.map(|v| v as usize);
            emit((src >> 1) as usize, if (src & 1) != 0 { [a, b, c] } else { [a, c, b] });
            lo = hi;
            continue;
        }
        match len {
            2 => {
                if less_bc(&out[lo + 1], &out[lo]) {
                    out.swap(lo, lo + 1);
                }
            }
            3 => {
                if less_bc(&out[lo + 1], &out[lo]) {
                    out.swap(lo, lo + 1);
                }
                if less_bc(&out[lo + 2], &out[lo + 1]) {
                    out.swap(lo + 1, lo + 2);
                    if less_bc(&out[lo + 1], &out[lo]) {
                        out.swap(lo, lo + 1);
                    }
                }
            }
            4 => {
                if less_bc(&out[lo + 1], &out[lo]) {
                    out.swap(lo, lo + 1);
                }
                if less_bc(&out[lo + 3], &out[lo + 2]) {
                    out.swap(lo + 2, lo + 3);
                }
                if less_bc(&out[lo + 2], &out[lo]) {
                    out.swap(lo, lo + 2);
                }
                if less_bc(&out[lo + 3], &out[lo + 1]) {
                    out.swap(lo + 1, lo + 3);
                }
                if less_bc(&out[lo + 2], &out[lo + 1]) {
                    out.swap(lo + 1, lo + 2);
                }
            }
            _ => out[lo..hi].sort_unstable_by(|a, b| bc_key(a).cmp(&bc_key(b)).then_with(|| a.1.cmp(&b.1))),
        }
        let mut i = lo;
        while i < hi {
            let (key, src) = out[i];
            let kbc = bc_key(&out[i]);
            let rep_idx = (src >> 1) as usize;
            let mut cnt: i32 = if (src & 1) != 0 { 1 } else { -1 };
            let mut j = i + 1;
            while j < hi && bc_key(&out[j]) == kbc {
                cnt += if (out[j].1 & 1) != 0 { 1 } else { -1 };
                j += 1;
            }
            if cnt != 0 {
                let [a, b, c] = key.map(|v| v as usize);
                emit(rep_idx, if cnt > 0 { [a, b, c] } else { [a, c, b] });
            }
            i = j;
        }
        lo = hi;
    }

    if scratch.ends.capacity() <= 32_768 && scratch.out.capacity() <= 32_768 {
        EMIT_SCRATCH.with(|cell| {
            *cell.borrow_mut() = scratch;
        });
    }
}

/// Fast single-pass packed-u64 boundary edge & vertex extraction (zero HashMaps).
fn collect_bad_edges_and_verts(mesh: &PolyMesh, fz: &Frozen) -> (Vec<u64>, Vec<usize>, Vec<bool>) {
    let edges = sorted_undirected_edges(mesh);
    bad_edges_of_sorted(mesh, fz, &edges)
}

/// Every face edge `(lo << 32) | hi`, once per face side, sorted.
fn sorted_undirected_edges(mesh: &PolyMesh) -> Vec<u64> {
    let nv = mesh.verts.len();
    let mut edges: Vec<u64> = Vec::with_capacity(mesh.faces.len() * 3);
    #[inline(always)]
    fn push_edge(edges: &mut Vec<u64>, u: usize, v: usize) {
        if u != v {
            let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
            edges.push((lo << 32) | hi);
        }
    }
    for f in &mesh.faces {
        if let &[a, b, c] = f.verts.as_slice() {
            push_edge(&mut edges, a, b);
            push_edge(&mut edges, b, c);
            push_edge(&mut edges, c, a);
        } else {
            let n = f.verts.len();
            for i in 0..n {
                push_edge(&mut edges, f.verts[i], f.verts[if i + 1 < n { i + 1 } else { 0 }]);
            }
        }
    }
    // Skip `sort_by_vertex`'s `max_v` pass when `nv` bounds all lower endpoints and reuse TLS
    // bucket counts to avoid per-call histogram allocation in `eliminate_t_junctions`.
    let n = edges.len();
    if n < 2 || nv == 0 || nv > (1 << 22) || n > u32::MAX as usize {
        sort_by_vertex(&mut edges, |key| (key >> 32) as usize);
        return edges;
    }
    thread_local! {
        static EDGE_SORT_ENDS: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    EDGE_SORT_ENDS.with(|cell| {
        let mut ends = cell.borrow_mut();
        ends.clear();
        ends.resize(nv, 0);
        let mut in_bounds = true;
        for &k in &edges {
            let lo = (k >> 32) as usize;
            if lo < nv {
                ends[lo] += 1;
            } else {
                in_bounds = false;
                break;
            }
        }
        if !in_bounds {
            if ends.capacity() > 65_536 {
                *ends = Vec::new();
            }
            drop(ends);
            sort_by_vertex(&mut edges, |key| (key >> 32) as usize);
            return;
        }
        let mut offset = 0u32;
        for count in ends.iter_mut() {
            let len = *count;
            *count = offset;
            offset += len;
        }
        let mut out: Vec<u64> = Vec::with_capacity(n);
        {
            let spare = &mut out.spare_capacity_mut()[..n];
            for &key in &edges {
                let slot = &mut ends[(key >> 32) as usize];
                spare[*slot as usize].write(key);
                *slot += 1;
            }
        }
        // SAFETY: `ends` was the exact prefix sum of bucket counts over `edges[..n]`, so every
        // slot in `0..n` was written once.
        unsafe { out.set_len(n) };
        let mut lo = 0usize;
        for &end in ends.iter() {
            let hi = end as usize;
            match hi - lo {
                0 | 1 => {}
                2 => {
                    if out[lo + 1] < out[lo] {
                        out.swap(lo, lo + 1);
                    }
                }
                3 => {
                    if out[lo + 1] < out[lo] {
                        out.swap(lo, lo + 1);
                    }
                    if out[lo + 2] < out[lo + 1] {
                        out.swap(lo + 1, lo + 2);
                        if out[lo + 1] < out[lo] {
                            out.swap(lo, lo + 1);
                        }
                    }
                }
                4 => {
                    if out[lo + 1] < out[lo] {
                        out.swap(lo, lo + 1);
                    }
                    if out[lo + 3] < out[lo + 2] {
                        out.swap(lo + 2, lo + 3);
                    }
                    if out[lo + 2] < out[lo] {
                        out.swap(lo, lo + 2);
                    }
                    if out[lo + 3] < out[lo + 1] {
                        out.swap(lo + 1, lo + 3);
                    }
                    if out[lo + 2] < out[lo + 1] {
                        out.swap(lo + 1, lo + 2);
                    }
                }
                _ => out[lo..hi].sort_unstable(),
            }
            lo = hi;
        }
        if ends.capacity() > 65_536 {
            *ends = Vec::new();
        }
        edges = out;
    });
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

/// Compact 4-wide SIMD 3D point-BVH over boundary vertex indices for O(log B + k) T-junction queries.
/// Stores boundary vertex positions contiguously in L1-friendly order alongside compact `u32` indices
/// to avoid double-indirection gathers into the full mesh vertex array on every leaf test.
struct PointBvh {
    bvh: Bvh4,
    verts: Vec<u32>,
    pts: Vec<Vec3>,
}

impl PointBvh {
    fn build(positions: &[Vec3], indices: &[usize]) -> Self {
        let mut verts = Vec::with_capacity(indices.len());
        let mut pts = Vec::with_capacity(indices.len());
        for &vi in indices {
            verts.push(vi as u32);
            pts.push(positions[vi]);
        }
        let bvh = Bvh4::build(
            pts.len(),
            |i| {
                let p = pts[i];
                Aabb { min: p, max: p }
            },
            |i| pts[i],
        );
        Self { bvh, verts, pts }
    }

    #[inline]
    fn for_each_in_aabb_excluding(
        &self,
        q: &Aabb,
        pad: f64,
        tri: [usize; 3],
        mut f: impl FnMut(usize, Vec3),
    ) {
        let min_x = q.min.x - pad;
        let min_y = q.min.y - pad;
        let min_z = q.min.z - pad;
        let max_x = q.max.x + pad;
        let max_y = q.max.y + pad;
        let max_z = q.max.z + pad;
        let t0 = tri[0] as u32;
        let t1 = tri[1] as u32;
        let t2 = tri[2] as u32;
        let pts = self.pts.as_slice();
        let verts = self.verts.as_slice();
        self.bvh.for_each_aabb_overlap(q, pad, |leaf| {
            for &i in leaf {
                let idx = i as usize;
                let v = verts[idx];
                if v == t0 || v == t1 || v == t2 {
                    continue;
                }
                let p = pts[idx];
                if p.x >= min_x
                    && p.x <= max_x
                    && p.y >= min_y
                    && p.y <= max_y
                    && p.z >= min_z
                    && p.z <= max_z
                {
                    f(v as usize, p);
                }
            }
        });
    }

    fn query_aabb_excluding(&self, q: &Aabb, pad: f64, tri: [usize; 3], out: &mut Vec<(usize, Vec3)>) {
        out.clear();
        self.for_each_in_aabb_excluding(q, pad, tri, |v, p| out.push((v, p)));
    }
}

/// 3D point-BVH incremental T-junction resolver: splits boundary/unmatched triangle edges passing
/// through seam vertices, with an automatic full-edge fallback if a pinch sits on an interior edge.
fn eliminate_t_junctions(mesh: &mut PolyMesh, seg_tol: f64, fz: &Frozen) {
    eliminate_t_junctions_with_edges(mesh, seg_tol, fz, None);
}

fn eliminate_t_junctions_with_edges(
    mesh: &mut PolyMesh,
    seg_tol: f64,
    fz: &Frozen,
    mut initial_edges: Option<&[(u64, DirectedCorner)]>,
) {
    let seg_tol_sq = seg_tol * seg_tol;
    let end_tol_sq = (seg_tol * 0.25).max(1e-6).powi(2);
    let pad = seg_tol.max(1e-4);
    let max_faces = (mesh.faces.len() * 4 + 2048).min(250_000);
    let mut prev_bverts: Vec<usize> = Vec::new();
    let mut face_is_new: Vec<bool> = vec![true; mesh.faces.len()];
    let mut cand_verts: Vec<(usize, Vec3)> = Vec::with_capacity(32);
    let mut bad_edges_only = true;
    // Reuse pass topology (`bad_*` CSR, `bverts`, `bad_mask`, saturated CSR, `bvh_all`) across
    // the `bad_edges_only -> !bad_edges_only` transition when the mesh did not change.
    struct TJunPassTopo {
        bad_start: Vec<u32>,
        bad_hi: Vec<u32>,
        bverts: Vec<usize>,
        bad_mask: Vec<bool>,
        sat_start: Vec<u32>,
        sat_hi: Vec<u32>,
        bvh_all: Option<PointBvh>,
    }
    let mut cached_topo: Option<TJunPassTopo> = None;

    for pass in 0..8 {
        if mesh.faces.len() >= max_faces {
            return;
        }
        let topo = if let Some(t) = cached_topo.take() {
            t
        } else {
            let owned_undir;
            let pre_edges = initial_edges.take();
            let (n_edges, edge_key_at): (usize, Option<&[(u64, DirectedCorner)]>) =
                if let Some(pre) = pre_edges {
                    owned_undir = Vec::new();
                    (pre.len(), Some(pre))
                } else {
                    owned_undir = sorted_undirected_edges(mesh);
                    (owned_undir.len(), None)
                };
            let n_v = mesh.verts.len();
            let fmask = fz.mask(&mesh.verts);
            // Single pass over sorted undirected edges: collect bad-edge CSR, bad-vertex list/mask,
            // and saturated-edge (`count >= 2`) CSR together without an intermediate `bad_edges` Vec.
            let mut bad_start: Vec<u32> = vec![0; n_v + 1];
            let mut bad_hi: Vec<u32> = Vec::new();
            let mut bverts: Vec<usize> = Vec::new();
            let mut bad_mask = vec![false; n_v];
            let mut sat_start: Vec<u32> = vec![0; n_v + 1];
            let mut sat_hi: Vec<u32> = Vec::with_capacity(n_edges / 2);
            {
                let mut idx = 0;
                while idx < n_edges {
                    let ek = match edge_key_at {
                        Some(pre) => pre[idx].0,
                        None => owned_undir[idx],
                    };
                    let mut end = idx + 1;
                    match edge_key_at {
                        Some(pre) => {
                            while end < n_edges && pre[end].0 == ek {
                                end += 1;
                            }
                        }
                        None => {
                            while end < n_edges && owned_undir[end] == ek {
                                end += 1;
                            }
                        }
                    }
                    let count = end - idx;
                    let lo = (ek >> 32) as usize;
                    let hi = (ek & 0xFFFF_FFFF) as usize;
                    if count >= 2 && lo < n_v {
                        sat_start[lo + 1] += 1;
                        sat_hi.push(hi as u32);
                    }
                    if count != 2 && !(count == 1 && fz.seam_edge(&fmask, &mesh.verts, ek)) {
                        if lo < n_v {
                            bad_start[lo + 1] += 1;
                            bad_hi.push(hi as u32);
                        }
                        if !bad_mask[lo] {
                            bad_mask[lo] = true;
                            bverts.push(lo);
                        }
                        if !bad_mask[hi] {
                            bad_mask[hi] = true;
                            bverts.push(hi);
                        }
                    }
                    idx = end;
                }
            }
            if bverts.is_empty() {
                return;
            }
            bverts.sort_unstable();
            for k in 0..n_v {
                bad_start[k + 1] += bad_start[k];
                sat_start[k + 1] += sat_start[k];
            }
            let bvh_all = if bverts.len() > 16 {
                Some(PointBvh::build(&mesh.verts, &bverts))
            } else {
                None
            };
            TJunPassTopo {
                bad_start,
                bad_hi,
                bverts,
                bad_mask,
                sat_start,
                sat_hi,
                bvh_all,
            }
        };
        let n_v = mesh.verts.len();
        let bad_start = &topo.bad_start;
        let bad_hi = &topo.bad_hi;
        let bverts = &topo.bverts;
        let bad_mask = &topo.bad_mask;
        let sat_start = &topo.sat_start;
        let sat_hi = &topo.sat_hi;
        let bvh_all = &topo.bvh_all;
        let is_bad_edge = |u: usize, v: usize| -> bool {
            if !bad_mask[u] || !bad_mask[v] {
                return false;
            }
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            lo < n_v && bad_hi[bad_start[lo] as usize..bad_start[lo + 1] as usize].contains(&(hi as u32))
        };
        let is_sat = |u: usize, v: usize| -> bool {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            lo < n_v && sat_hi[sat_start[lo] as usize..sat_start[lo + 1] as usize].contains(&(hi as u32))
        };
        let mut pass_new_dir: HashSet<u64> = HashSet::new();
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

        #[cfg(not(target_arch = "wasm32"))]
        let nf_cur = mesh.faces.len();

        // Shared edge-split evaluator used in parallel for both `bad_edges_only` pre-scanning and
        // the `!bad_edges_only` full-mesh fallback.
        type EdgeSplitProposal = (usize, SmallVec<[(f64, usize); 4]>);
        let eval_face = |tri: [usize; 3],
                         edge_bad_flags: [bool; 3],
                         bad_edge_cnt: usize,
                         use_bvh_new: bool,
                         pass_dir_opt: Option<&HashSet<u64>>,
                         cand_buf: &mut Vec<(usize, Vec3)>|
         -> Option<EdgeSplitProposal> {
            let p0 = mesh.verts[tri[0]];
            let p1 = mesh.verts[tri[1]];
            let p2 = mesh.verts[tri[2]];
            let active_bvh = if use_bvh_new {
                bvh_new.as_ref()
            } else {
                bvh_all.as_ref()
            };
            // Common single-bad-edge + BVH path: test contiguous L1-resident `PointBvh::pts`
            // directly in the leaf callback without staging into `cand_buf` or gathering `mesh.verts`.
            let fused_single_edge = bad_edge_cnt == 1 && active_bvh.is_some();
            if !fused_single_edge {
                if let Some(bvh) = active_bvh {
                    let query_bb = Aabb {
                        min: p0.min(p1).min(p2),
                        max: p0.max(p1).max(p2),
                    };
                    bvh.query_aabb_excluding(&query_bb, pad, tri, cand_buf);
                    if cand_buf.is_empty() {
                        return None;
                    }
                } else if bverts.is_empty() {
                    return None;
                }
            }
            let mut n_orig_cache: Option<(Vec3, f64)> = None;

            for ei in 0..3 {
                if !edge_bad_flags[ei] {
                    continue;
                }
                let a_id = tri[ei];
                let b_id = tri[(ei + 1) % 3];
                let c_id = tri[(ei + 2) % 3];
                let a = mesh.verts[a_id];
                let b = mesh.verts[b_id];
                let ab = b - a;
                let ab_len_sq = ab.len_sq();
                if ab_len_sq < end_tol_sq * 4.0 {
                    continue;
                }
                let e_min = a.min(b) - Vec3::splat(pad);
                let e_max = a.max(b) + Vec3::splat(pad);
                let mut inv_ab_len_sq = 0.0f64;
                let mut t_eps = 0.0f64;
                let mut hits: SmallVec<[(f64, usize); 4]> = SmallVec::new();
                if fused_single_edge {
                    if let Some(bvh) = active_bvh {
                        let edge_bb = Aabb { min: a.min(b), max: a.max(b) };
                        bvh.for_each_in_aabb_excluding(&edge_bb, pad, tri, |bv, q| {
                            let qa = q - a;
                            if qa.len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                                return;
                            }
                            let dot = qa.dot(ab);
                            if dot <= 0.0 || dot >= ab_len_sq {
                                return;
                            }
                            if inv_ab_len_sq == 0.0 {
                                inv_ab_len_sq = 1.0 / ab_len_sq;
                                t_eps = (1e-5_f64).min(1e-5 * inv_ab_len_sq.sqrt());
                            }
                            let t = dot * inv_ab_len_sq;
                            if t > t_eps && t < 1.0 - t_eps {
                                let proj = a + ab * t;
                                if (q - proj).len_sq() < seg_tol_sq && !is_sat(bv, c_id) {
                                    hits.push((t, bv));
                                }
                            }
                        });
                    }
                } else if active_bvh.is_some() {
                    for &(bv, q) in cand_buf.iter() {
                        if q.x < e_min.x
                            || q.x > e_max.x
                            || q.y < e_min.y
                            || q.y > e_max.y
                            || q.z < e_min.z
                            || q.z > e_max.z
                        {
                            continue;
                        }
                        let qa = q - a;
                        if qa.len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                            continue;
                        }
                        let dot = qa.dot(ab);
                        if dot <= 0.0 || dot >= ab_len_sq {
                            continue;
                        }
                        if inv_ab_len_sq == 0.0 {
                            inv_ab_len_sq = 1.0 / ab_len_sq;
                            t_eps = (1e-5_f64).min(1e-5 * inv_ab_len_sq.sqrt());
                        }
                        let t = dot * inv_ab_len_sq;
                        if t > t_eps && t < 1.0 - t_eps {
                            let proj = a + ab * t;
                            if (q - proj).len_sq() < seg_tol_sq && !is_sat(bv, c_id) {
                                hits.push((t, bv));
                            }
                        }
                    }
                } else {
                    for &bv in bverts.as_slice() {
                        if bv == tri[0] || bv == tri[1] || bv == tri[2] {
                            continue;
                        }
                        let q = mesh.verts[bv];
                        if q.x < e_min.x
                            || q.x > e_max.x
                            || q.y < e_min.y
                            || q.y > e_max.y
                            || q.z < e_min.z
                            || q.z > e_max.z
                        {
                            continue;
                        }
                        let qa = q - a;
                        if qa.len_sq() <= end_tol_sq || (q - b).len_sq() <= end_tol_sq {
                            continue;
                        }
                        let dot = qa.dot(ab);
                        if dot <= 0.0 || dot >= ab_len_sq {
                            continue;
                        }
                        if inv_ab_len_sq == 0.0 {
                            inv_ab_len_sq = 1.0 / ab_len_sq;
                            t_eps = (1e-5_f64).min(1e-5 * inv_ab_len_sq.sqrt());
                        }
                        let t = dot * inv_ab_len_sq;
                        if t > t_eps && t < 1.0 - t_eps {
                            let proj = a + ab * t;
                            if (q - proj).len_sq() < seg_tol_sq && !is_sat(bv, c_id) {
                                hits.push((t, bv));
                            }
                        }
                    }
                }
                if !hits.is_empty() {
                    let (n_orig, min_dot) = match n_orig_cache {
                        Some(pair) => pair,
                        None => {
                            let n_o = (p1 - p0).cross(p2 - p0);
                            let orig_area2_sq = n_o.len_sq();
                            if orig_area2_sq < 1e-24 {
                                return None;
                            }
                            let pair = (n_o, 1e-10 * orig_area2_sq);
                            n_orig_cache = Some(pair);
                            pair
                        }
                    };
                    let c_pt = mesh.verts[c_id];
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
                    let has_dir = |u: usize, v: usize| -> bool {
                        pass_dir_opt.is_some_and(|s| s.contains(&(((u as u64) << 32) | (v as u64))))
                    };
                    while let Some(&(_, first_bv)) = filtered.first() {
                        if is_sat(a_id, first_bv) || has_dir(a_id, first_bv) {
                            filtered.remove(0);
                        } else {
                            break;
                        }
                    }
                    while let Some(&(_, last_bv)) = filtered.last() {
                        if is_sat(last_bv, b_id) || has_dir(last_bv, b_id) {
                            filtered.pop();
                        } else {
                            break;
                        }
                    }
                    if !filtered.is_empty() {
                        let mut valid_orient = true;
                        let mut prev_id = a_id;
                        let mut prev_pt = a;
                        for &(_, bv) in &filtered {
                            if is_sat(prev_id, bv) || has_dir(prev_id, bv) {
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
                        if valid_orient
                            && (is_sat(prev_id, b_id)
                                || has_dir(prev_id, b_id)
                                || (b - prev_pt).cross(c_pt - prev_pt).dot(n_orig) <= min_dot)
                        {
                            valid_orient = false;
                        }
                        if valid_orient {
                            return Some((ei, filtered));
                        }
                    }
                }
            }
            None
        };

        if bad_edges_only {
            // Parallel Phase 1: pre-evaluate candidate faces with `pass_new_dir = None` into
            // sparse per-thread Vecs (zero dense `nf_cur` allocation), then commit in exact
            // face order in Phase 2 (re-evaluating rare `pass_new_dir` collisions sequentially).
            type BadProposal = (usize, [bool; 3], usize, EdgeSplitProposal);
            #[cfg(not(target_arch = "wasm32"))]
            let mut sparse_props: Vec<BadProposal> = Vec::new();
            #[cfg(target_arch = "wasm32")]
            let sparse_props: Vec<BadProposal> = Vec::new();
            let used_parallel = {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if nf_cur >= 256 && bad_hi.len() >= 128 && bverts.len() > 16 {
                        let scan_bad = |lo: usize, hi: usize| -> Vec<BadProposal> {
                            let mut local_cand: Vec<(usize, Vec3)> = Vec::with_capacity(32);
                            let mut out = Vec::new();
                            for (off, f) in mesh.faces[lo..hi].iter().enumerate() {
                                let fi = lo + off;
                                if f.verts.len() != 3 {
                                    continue;
                                }
                                let tri = [f.verts[0], f.verts[1], f.verts[2]];
                                if !bad_mask[tri[0]] && !bad_mask[tri[1]] && !bad_mask[tri[2]] {
                                    continue;
                                }
                                let e0 = is_bad_edge(tri[0], tri[1]);
                                let e1 = is_bad_edge(tri[1], tri[2]);
                                let e2 = is_bad_edge(tri[2], tri[0]);
                                let cnt = usize::from(e0) + usize::from(e1) + usize::from(e2);
                                if cnt == 0 {
                                    continue;
                                }
                                let flags = [e0, e1, e2];
                                if let Some(prop) = eval_face(tri, flags, cnt, false, None, &mut local_cand) {
                                    out.push((fi, flags, cnt, prop));
                                }
                            }
                            out
                        };
                        let q1 = nf_cur / 4;
                        let q2 = nf_cur / 2;
                        let q3 = (3 * nf_cur) / 4;
                        let (v0, v1, v2, v3) = csg_worker::join4(
                            || scan_bad(0, q1),
                            || scan_bad(q1, q2),
                            || scan_bad(q2, q3),
                            || scan_bad(q3, nf_cur),
                        );
                        sparse_props.reserve(v0.len() + v1.len() + v2.len() + v3.len());
                        sparse_props.extend(v0);
                        sparse_props.extend(v1);
                        sparse_props.extend(v2);
                        sparse_props.extend(v3);
                        true
                    } else {
                        false
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    false
                }
            };

            let old_faces = std::mem::take(&mut mesh.faces);
            let mut prop_iter = sparse_props.into_iter().peekable();
            for (fi_old, f) in old_faces.into_iter().enumerate() {
                if f.verts.len() != 3 || new_faces.len() >= max_faces {
                    if used_parallel && prop_iter.peek().is_some_and(|p| p.0 == fi_old) {
                        prop_iter.next();
                    }
                    new_faces.push(f);
                    next_is_new.push(false);
                    continue;
                }
                let tri = [f.verts[0], f.verts[1], f.verts[2]];
                let best_edge = if used_parallel {
                    if prop_iter.peek().is_some_and(|p| p.0 == fi_old) {
                        let (_, flags, cnt, (ei, hits)) = prop_iter.next().expect("peeked proposal");
                        // Verify none of the proposed directed sub-edges collided with `pass_new_dir`.
                        let a = tri[ei];
                        let b = tri[(ei + 1) % 3];
                        let mut collides = false;
                        if !pass_new_dir.is_empty() {
                            let mut prev = a;
                            for &(_, bv) in &hits {
                                if pass_new_dir.contains(&(((prev as u64) << 32) | (bv as u64))) {
                                    collides = true;
                                    break;
                                }
                                prev = bv;
                            }
                            if !collides && pass_new_dir.contains(&(((prev as u64) << 32) | (b as u64))) {
                                collides = true;
                            }
                        }
                        if !collides {
                            Some((ei, hits))
                        } else {
                            eval_face(tri, flags, cnt, false, Some(&pass_new_dir), &mut cand_verts)
                        }
                    } else {
                        None
                    }
                } else {
                    if !bad_mask[tri[0]] && !bad_mask[tri[1]] && !bad_mask[tri[2]] {
                        new_faces.push(f);
                        next_is_new.push(false);
                        continue;
                    }
                    let e0 = is_bad_edge(tri[0], tri[1]);
                    let e1 = is_bad_edge(tri[1], tri[2]);
                    let e2 = is_bad_edge(tri[2], tri[0]);
                    let cnt = usize::from(e0) + usize::from(e1) + usize::from(e2);
                    if cnt == 0 {
                        new_faces.push(f);
                        next_is_new.push(false);
                        continue;
                    }
                    eval_face(tri, [e0, e1, e2], cnt, false, Some(&pass_new_dir), &mut cand_verts)
                };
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
            }
        } else {
            let scan_chunk = |base: usize, out_slice: &mut [Option<DeferredSplit>]| {
                let mut local_cand: Vec<(usize, Vec3)> = Vec::with_capacity(32);
                for (off, slot) in out_slice.iter_mut().enumerate() {
                    let fi_old = base + off;
                    let f_ref = &mesh.faces[fi_old];
                    if f_ref.verts.len() != 3 {
                        continue;
                    }
                    let is_new = face_is_new.get(fi_old).copied().unwrap_or(true);
                    if !is_new && bvh_new.is_none() {
                        continue;
                    }
                    let tri = [f_ref.verts[0], f_ref.verts[1], f_ref.verts[2]];
                    if let Some((ei, hits)) = eval_face(tri, [true; 3], 3, !is_new, None, &mut local_cand) {
                        let u = tri[ei];
                        let v = tri[(ei + 1) % 3];
                        let is_bad = is_bad_edge(u, v);
                        let hit_ids: SmallVec<[usize; 4]> = hits.iter().map(|&(_, bv)| bv).collect();
                        *slot = Some((ei, hit_ids, is_bad));
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            if nf_cur >= 256 {
                let q1 = nf_cur / 4;
                let q2 = nf_cur / 2;
                let q3 = (3 * nf_cur) / 4;
                let (left, right) = deferred_splits.split_at_mut(q2);
                let (s0, s1) = left.split_at_mut(q1);
                let (s2, s3) = right.split_at_mut(q3 - q2);
                csg_worker::join4(
                    || scan_chunk(0, s0),
                    || scan_chunk(q1, s1),
                    || scan_chunk(q2, s2),
                    || scan_chunk(q3, s3),
                );
            } else {
                scan_chunk(0, &mut deferred_splits);
            }
            #[cfg(target_arch = "wasm32")]
            scan_chunk(0, &mut deferred_splits);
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
        if !did_split {
            if bad_edges_only {
                // Rare fallback: check interior edges in case a seam vertex sits on a count==2 edge.
                // Mesh did not change, so preserve `topo` (`bad_edges`, `sat_*`, `bvh_all`) directly!
                prev_bverts = topo.bverts.clone();
                cached_topo = Some(topo);
                bad_edges_only = false;
                face_is_new.fill(true);
                continue;
            }
            break;
        }
        prev_bverts = topo.bverts;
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
            unfold_coplanar_slivers(mesh, None, None, &[]);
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
        sort_by_vertex(&mut edge_inc, |edge| (edge.0 >> 32) as usize);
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

/// Group dense topology records by their leading vertex, then sort each small bucket.
/// The vertex projection must be monotone in the record's natural ordering.
fn sort_by_vertex<T: Copy + Ord>(keys: &mut Vec<T>, vertex: impl Fn(T) -> usize) {
    let n = keys.len();
    if n < 64 || n > u32::MAX as usize {
        keys.sort_unstable();
        return;
    }
    let max_vertex = keys.iter().copied().map(&vertex).max().unwrap_or(0);
    if max_vertex >= n.saturating_mul(4) {
        // A local patch can contain just a few of a much larger mesh's vertices.
        keys.sort_unstable();
        return;
    }

    // Counts become write cursors, then exclusive ends. Reuse the same allocation.
    let mut ends = vec![0u32; max_vertex + 1];
    for &key in keys.iter() {
        ends[vertex(key)] += 1;
    }
    let mut offset = 0u32;
    for slot in &mut ends {
        let count = *slot;
        *slot = offset;
        offset += count;
    }
    debug_assert_eq!(offset as usize, n);
    let mut out: Vec<T> = Vec::with_capacity(n);
    {
        let spare = &mut out.spare_capacity_mut()[..n];
        for &key in keys.iter() {
            let slot = &mut ends[vertex(key)];
            spare[*slot as usize].write(key);
            *slot += 1;
        }
    }
    // SAFETY: `ends` was the exact exclusive prefix sum of the bucket histogram over `keys[..n]`,
    // so the scatter loop wrote each index in `0..n` exactly once.
    unsafe {
        out.set_len(n);
    }
    let mut lo = 0;
    for end in ends {
        let hi = end as usize;
        match hi - lo {
            0 | 1 => {}
            2 => {
                if out[lo + 1] < out[lo] {
                    out.swap(lo, lo + 1);
                }
            }
            3 => {
                if out[lo + 1] < out[lo] {
                    out.swap(lo, lo + 1);
                }
                if out[lo + 2] < out[lo + 1] {
                    out.swap(lo + 1, lo + 2);
                    if out[lo + 1] < out[lo] {
                        out.swap(lo, lo + 1);
                    }
                }
            }
            4 => {
                if out[lo + 1] < out[lo] {
                    out.swap(lo, lo + 1);
                }
                if out[lo + 3] < out[lo + 2] {
                    out.swap(lo + 2, lo + 3);
                }
                if out[lo + 2] < out[lo] {
                    out.swap(lo, lo + 2);
                }
                if out[lo + 3] < out[lo + 1] {
                    out.swap(lo + 1, lo + 3);
                }
                if out[lo + 2] < out[lo + 1] {
                    out.swap(lo + 1, lo + 2);
                }
            }
            _ => out[lo..hi].sort_unstable(),
        }
        lo = hi;
    }
    *keys = out;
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
    sort_by_vertex(&mut half_edges, |key| (key >> 33) as usize);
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
            && self_intersection_pass(&a, None, OVERLAP_WORLD_BUDGET, false).0
                == OverlapCheck::Clear);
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
    // Triangles of `b`, built for the first cylinder that needs them and shared by the others.
    let mut b_tris: Option<Vec<[Vec3; 3]>> = None;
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
        // Only a distance below `radius` matters, so farther triangles are skipped.
        let tris = b_tris.get_or_insert_with(|| {
            (0..b.faces.len())
                .flat_map(|fi| b.triangulate_face(fi))
                .map(|t| t.map(|i| b.verts[i]))
                .collect()
        });
        let d_axis = min_dist_tris_to_segment(tris, c_lo, c_hi, radius);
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

/// Minimum Euclidean distance from any of `tris` to line segment `[seg_a, seg_b]`, or infinity
/// when it is above `max_dist`.
fn min_dist_tris_to_segment(tris: &[[Vec3; 3]], seg_a: Vec3, seg_b: Vec3, max_dist: f64) -> f64 {
    let ab = seg_b - seg_a;
    let ab2 = ab.len_sq();
    let (seg_min, seg_max) = (seg_a.min(seg_b), seg_a.max(seg_b));
    let sample_steps = 16usize;
    let mut best_d2 = f64::INFINITY;
    // Slightly above `max_dist`, so that rounding cannot drop a triangle at that distance.
    let max_d2 = max_dist * max_dist * (1.0 + 1e-9);
    for tri in tris {
        // The gap between the bounding boxes is a lower bound of the distance.
        let tri_min = tri[0].min(tri[1]).min(tri[2]);
        let tri_max = tri[0].max(tri[1]).max(tri[2]);
        let gap = (tri_min - seg_max).max(seg_min - tri_max).max(Vec3::splat(0.0));
        if gap.len_sq() * (1.0 - 1e-9) > best_d2.min(max_d2) {
            continue;
        }
        // Sample segment endpoints + intermediate stations, plus project triangle vertices onto segment.
        for k in 0..=sample_steps {
            let t = (k as f64) / (sample_steps as f64);
            let q = seg_a + ab * t;
            if let Some((d2, _)) = crate::spatial::closest_barycentric_on_tri(q, tri) {
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        }
        if ab2 > 1e-24 {
            for &tv in tri {
                let t = ((tv - seg_a).dot(ab) / ab2).clamp(0.0, 1.0);
                let q = seg_a + ab * t;
                if let Some((d2, _)) = crate::spatial::closest_barycentric_on_tri(q, tri) {
                    if d2 < best_d2 {
                        best_d2 = d2;
                    }
                }
            }
        }
    }
    if best_d2 > max_d2 {
        return f64::INFINITY;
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
        #[cfg(not(target_arch = "wasm32"))]
        let mut prep_a = {
            let mut p = PreparedCsgA::with_faces_and_b(a, b_ref, &nf_frame, tag_str.as_deref(), op_id);
            p.arrangement = arrangement;
            p
        };
        #[cfg(target_arch = "wasm32")]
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
    sort_by_vertex(&mut half_edges, |key| (key >> 33) as usize);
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
    let (mut pa, mut pb) = if n.x.abs() >= n.y.abs() && n.x.abs() >= n.z.abs() {
        (
            [(a[0].y, a[0].z), (a[1].y, a[1].z), (a[2].y, a[2].z)],
            [(b[0].y, b[0].z), (b[1].y, b[1].z), (b[2].y, b[2].z)],
        )
    } else if n.y.abs() >= n.z.abs() {
        (
            [(a[0].z, a[0].x), (a[1].z, a[1].x), (a[2].z, a[2].x)],
            [(b[0].z, b[0].x), (b[1].z, b[1].x), (b[2].z, b[2].x)],
        )
    } else {
        (
            [(a[0].x, a[0].y), (a[1].x, a[1].y), (a[2].x, a[2].y)],
            [(b[0].x, b[0].y), (b[1].x, b[1].y), (b[2].x, b[2].y)],
        )
    };
    #[inline(always)]
    fn cross2(p0: (f64, f64), p1: (f64, f64), p2: (f64, f64)) -> f64 {
        (p1.0 - p0.0) * (p2.1 - p0.1) - (p1.1 - p0.1) * (p2.0 - p0.0)
    }
    // Separating-edge reject: hoist edge deltas `(dx, dy)` once per edge and short-circuit on
    // the first vertex strictly on the inner half-plane.
    #[inline(always)]
    fn separated_2d(t: &[(f64, f64); 3], o: &[(f64, f64); 3]) -> bool {
        for (e0, e1) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let dx = e1.0 - e0.0;
            let dy = e1.1 - e0.1;
            if dx * (o[0].1 - e0.1) - dy * (o[0].0 - e0.0) <= 0.0
                && dx * (o[1].1 - e0.1) - dy * (o[1].0 - e0.0) <= 0.0
                && dx * (o[2].1 - e0.1) - dy * (o[2].0 - e0.0) <= 0.0
            {
                return true;
            }
        }
        false
    }
    if cross2(pa[0], pa[1], pa[2]) < 0.0 {
        pa.swap(1, 2);
    }
    if separated_2d(&pa, &pb) {
        return 0.0;
    }
    if cross2(pb[0], pb[1], pb[2]) < 0.0 {
        pb.swap(1, 2);
    }
    if separated_2d(&pb, &pa) {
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

#[inline(never)]
fn non_parallel_interval_overlaps(
    a: &[Vec3; 3],
    da: [f64; 3],
    b: &[Vec3; 3],
    db: [f64; 3],
    line_dir: Vec3,
    line_dir_sq: f64,
    exact_eps: f64,
) -> bool {
    let pa = project_vertices(a, line_dir);
    let pb = project_vertices(b, line_dir);
    let pa_min = pa[0].min(pa[1]).min(pa[2]);
    let pa_max = pa[0].max(pa[1]).max(pa[2]);
    let pb_min = pb[0].min(pb[1]).min(pb[2]);
    let pb_max = pb[0].max(pb[1]).max(pb[2]);
    let env_gap = pa_max.min(pb_max) - pa_min.max(pb_min);
    let thresh_sq = (PLANE_EPS * PLANE_EPS) * line_dir_sq;
    if env_gap <= 0.0 || env_gap * env_gap <= thresh_sq {
        return false;
    }
    let Some((ta0, ta1)) = tri_plane_overlap_interval_proj(pa, da, exact_eps) else {
        return false;
    };
    // `[tb0, tb1]` is a sub-interval of `[pb_min, pb_max]`; reject before computing `tb`'s
    // plane intersections (up to 2 FP divisions) when `ta` already clears `b`'s envelope.
    let gap_a = ta1.min(pb_max) - ta0.max(pb_min);
    if gap_a <= 0.0 || gap_a * gap_a <= thresh_sq {
        return false;
    }
    let Some((tb0, tb1)) = tri_plane_overlap_interval_proj(pb, db, exact_eps) else {
        return false;
    };
    let gap = ta1.min(tb1) - ta0.max(tb0);
    gap > 0.0 && gap * gap > thresh_sq
}

#[inline]
fn tri_plane_overlap_interval_proj(proj: [f64; 3], dists: [f64; 3], eps: f64) -> Option<(f64, f64)> {
    let mut tmin = f64::INFINITY;
    let mut tmax = f64::NEG_INFINITY;
    let mut count = 0usize;
    for (k, kn) in [(0usize, 1usize), (1, 2), (2, 0)] {
        let dk = dists[k];
        if dk.abs() <= eps {
            let t = proj[k];
            tmin = tmin.min(t);
            tmax = tmax.max(t);
            count += 1;
        }
        let dkn = dists[kn];
        if (dk > eps && dkn < -eps) || (dk < -eps && dkn > eps) {
            let frac = dk / (dk - dkn);
            // By linearity of the dot product, `(tri[k] + (tri[kn] - tri[k]) * frac).dot(d)`
            // equals `proj[k] + (proj[kn] - proj[k]) * frac` in 2 scalar FLOPs instead of 14.
            let t = proj[k] + (proj[kn] - proj[k]) * frac;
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

/// Both the shell and self-intersection passes supply unit-scale coordinates.
fn tris_overlap_3d(a: &Tri, b: &Tri, distinct_solids: bool) -> bool {
    let db = project_vertices(&b.v, a.normal).map(|x| x - a.w);
    if separated_by_plane(db) {
        return false;
    }
    let da = project_vertices(&a.v, b.normal).map(|x| x - b.w);
    if separated_by_plane(da) {
        return false;
    }
    let line_dir = a.normal.cross(b.normal);
    let line_dir_sq = line_dir.len_sq();
    if line_dir_sq < 1e-6 {
        // Parallel or nearly parallel planes: only count as overlapping if genuinely coplanar
        // and their 2D projections share positive area.
        // The broad phase pads bounds. A real gap between the unpadded
        // triangles rules out contact even when it is below PLANE_EPS.
        if !a.aabb.overlaps(&b.aabb, 0.0) {
            return false;
        }
        if da.iter().any(|d| d.abs() > PLANE_EPS) || db.iter().any(|d| d.abs() > PLANE_EPS) {
            return false;
        }
        let area = coplanar_tris_overlap_area(&a.v, &b.v, a.normal);
        let area_eps = 1e-10;
        return area > area_eps;
    }
    // Non-parallel planes: collapse the 4 repeated scans over `da` and `db` into min/max bounds
    // (safe because non-finite distances are checked first).
    if !(da[0] + da[1] + da[2] + db[0] + db[1] + db[2]).is_finite() {
        return false;
    }
    let min_a = da[0].min(da[1]).min(da[2]);
    let max_a = da[0].max(da[1]).max(da[2]);
    let min_b = db[0].min(db[1]).min(db[2]);
    let max_b = db[0].max(db[1]).max(db[2]);
    if min_a > 0.0 || max_a < 0.0 || min_b > 0.0 || max_b < 0.0 {
        return false;
    }
    // An edge can touch the interior of a face without penetrating it. The face then
    // straddles the edge triangle's plane, but the edge triangle lies entirely outside.
    // An inward adjacent triangle (a genuine crossing) still gets tested independently.
    let exact_eps = 1e-12;
    let out_a = min_a >= -exact_eps && max_a > exact_eps;
    let out_b = min_b >= -exact_eps && max_b > exact_eps;
    if out_a || out_b {
        return false;
    }
    // Neither triangle reaches both sides of the other's plane: they can only meet along their
    // boundaries, e.g. where two solids touch along an edge (#190). Only two distinct positive
    // shells can both occupy the interior wedge. A cavity has reversed winding, so its inner
    // side is material belonging to the surrounding shell. Crossings still use the interval test.
    let straddle_a = max_a > exact_eps && min_a < -exact_eps;
    let straddle_b = max_b > exact_eps && min_b < -exact_eps;
    if !straddle_a && !straddle_b {
        let inner_a = max_a <= exact_eps && min_a < -exact_eps;
        let inner_b = max_b <= exact_eps && min_b < -exact_eps;
        if !distinct_solids || !(inner_a && inner_b) {
            return false;
        }
    }
    // Project along unnormalized `line_dir` (length `l >= 1e-3`) in an outlined helper so the
    // hot early-rejection paths of `tris_overlap_3d` keep minimal register pressure.
    non_parallel_interval_overlaps(&a.v, da, &b.v, db, line_dir, line_dir_sq, exact_eps)
}

struct ConnScratch {
    parent: Vec<u32>,
    head: Vec<u32>,
    touched: Vec<u32>,
    next: Vec<u32>,
    edge_hi: Vec<u32>,
    edge_fi: Vec<u32>,
}

thread_local! {
    static CONN_SCRATCH: std::cell::RefCell<ConnScratch> = const {
        std::cell::RefCell::new(ConnScratch {
            parent: Vec::new(),
            head: Vec::new(),
            touched: Vec::new(),
            next: Vec::new(),
            edge_hi: Vec::new(),
            edge_fi: Vec::new(),
        })
    };
}

/// Union faces of `mesh` by shared undirected edges into `parent[0..n_faces]`, returning the
/// component count. Reuses warm TLS scratch (`head` is always restored to all-`u32::MAX`).
fn union_connected_faces(mesh: &PolyMesh, scratch: &mut ConnScratch) -> usize {
    let n_faces = mesh.faces.len();
    scratch.parent.clear();
    scratch.parent.extend(0..n_faces as u32);
    let find = |parent: &mut [u32], mut x: u32| -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    };
    let mut components = n_faces;
    let nv = mesh.verts.len();
    let total_corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();

    if nv <= (1 << 24) && total_corners < u32::MAX as usize && n_faces <= u32::MAX as usize {
        if scratch.head.len() < nv {
            scratch.head.resize(nv, u32::MAX);
        }
        scratch.touched.clear();
        scratch.next.clear();
        scratch.edge_hi.clear();
        scratch.edge_fi.clear();
        'outer: for (fi, f) in mesh.faces.iter().enumerate() {
            let fv = &f.verts;
            let n = fv.len();
            if n < 2 {
                continue;
            }
            let fi32 = fi as u32;
            let mut prev = fv[n - 1];
            for &curr in fv {
                if prev != curr {
                    let (lo, hi) = if prev < curr {
                        (prev, curr as u32)
                    } else {
                        (curr, prev as u32)
                    };
                    let mut idx = scratch.head[lo];
                    let mut matched = false;
                    while idx != u32::MAX {
                        let iu = idx as usize;
                        if scratch.edge_hi[iu] == hi {
                            let ra = find(&mut scratch.parent, scratch.edge_fi[iu]);
                            let rb = find(&mut scratch.parent, fi32);
                            if ra != rb {
                                scratch.parent[rb as usize] = ra;
                                components -= 1;
                                if components == 1 {
                                    break 'outer;
                                }
                            }
                            matched = true;
                            break;
                        }
                        idx = scratch.next[iu];
                    }
                    if !matched {
                        let old_h = scratch.head[lo];
                        if old_h == u32::MAX {
                            scratch.touched.push(lo as u32);
                        }
                        let slot = scratch.edge_hi.len() as u32;
                        scratch.edge_hi.push(hi);
                        scratch.edge_fi.push(fi32);
                        scratch.next.push(old_h);
                        scratch.head[lo] = slot;
                    }
                }
                prev = curr;
            }
        }
        for &lo in &scratch.touched {
            scratch.head[lo as usize] = u32::MAX;
        }
    } else {
        let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(total_corners);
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
        let mut i = 0;
        let m = edges.len();
        while i < m {
            let (u, v, f0) = edges[i];
            let mut j = i + 1;
            while j < m && edges[j].0 == u && edges[j].1 == v {
                let ra = find(&mut scratch.parent, f0);
                let rb = find(&mut scratch.parent, edges[j].2);
                if ra != rb {
                    scratch.parent[rb as usize] = ra;
                    components -= 1;
                }
                j += 1;
            }
            i = j;
        }
    }
    components
}

fn take_conn_scratch() -> ConnScratch {
    CONN_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            ConnScratch {
                parent: Vec::new(),
                head: Vec::new(),
                touched: Vec::new(),
                next: Vec::new(),
                edge_hi: Vec::new(),
                edge_fi: Vec::new(),
            },
        )
    })
}

fn put_conn_scratch(scratch: ConnScratch) {
    if scratch.parent.capacity() <= 32_768
        && scratch.head.capacity() <= 32_768
        && scratch.edge_hi.capacity() <= 65_536
    {
        CONN_SCRATCH.with(|cell| {
            *cell.borrow_mut() = scratch;
        });
    }
}

/// Fast per-component AABBs for `LocalPatch::select`: skips allocating `Vec<Vec<usize>>`
/// completely on single-component tools (`components == 1`) or `components > max_windows`.
fn connected_component_aabbs(mesh: &PolyMesh, max_windows: usize) -> Vec<Aabb> {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return Vec::new();
    }
    let mut scratch = take_conn_scratch();
    let components = union_connected_faces(mesh, &mut scratch);
    let out = if components == 1 {
        let mut bb = Aabb::empty();
        for f in &mesh.faces {
            for &vi in &f.verts {
                bb.include(mesh.verts[vi]);
            }
        }
        if bb.is_valid() {
            vec![bb]
        } else {
            Vec::new()
        }
    } else if components > max_windows {
        let bb = mesh.aabb();
        if bb.is_valid() {
            vec![bb]
        } else {
            Vec::new()
        }
    } else {
        let find = |parent: &mut [u32], mut x: u32| -> u32 {
            while parent[x as usize] != x {
                let gp = parent[parent[x as usize] as usize];
                parent[x as usize] = gp;
                x = gp;
            }
            x
        };
        let mut root_to_cid = vec![u32::MAX; n_faces];
        let mut bbs: Vec<Aabb> = Vec::with_capacity(components);
        for (fi, f) in mesh.faces.iter().enumerate() {
            let r = find(&mut scratch.parent, fi as u32) as usize;
            let cid = if root_to_cid[r] == u32::MAX {
                let id = bbs.len() as u32;
                root_to_cid[r] = id;
                bbs.push(Aabb::empty());
                id as usize
            } else {
                root_to_cid[r] as usize
            };
            let bb = &mut bbs[cid];
            for &vi in &f.verts {
                bb.include(mesh.verts[vi]);
            }
        }
        bbs.retain(Aabb::is_valid);
        if bbs.len() > max_windows {
            vec![mesh.aabb()]
        } else {
            bbs
        }
    };
    put_conn_scratch(scratch);
    out
}

pub(crate) fn connected_face_groups(mesh: &PolyMesh) -> Vec<Vec<usize>> {
    let n_faces = mesh.faces.len();
    if n_faces == 0 {
        return Vec::new();
    }
    let mut scratch = take_conn_scratch();
    let components = union_connected_faces(mesh, &mut scratch);
    let out = if components == 1 {
        vec![(0..n_faces).collect()]
    } else {
        let find = |parent: &mut [u32], mut x: u32| -> u32 {
            while parent[x as usize] != x {
                let gp = parent[parent[x as usize] as usize];
                parent[x as usize] = gp;
                x = gp;
            }
            x
        };
        let mut root_to_cid = vec![u32::MAX; n_faces];
        let mut comp_faces: Vec<Vec<usize>> = Vec::with_capacity(components);
        for fi in 0..n_faces {
            let r = find(&mut scratch.parent, fi as u32) as usize;
            if root_to_cid[r] == u32::MAX {
                root_to_cid[r] = comp_faces.len() as u32;
                comp_faces.push(Vec::new());
            }
            comp_faces[root_to_cid[r] as usize].push(fi);
        }
        comp_faces
    };
    put_conn_scratch(scratch);
    out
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
            if tris_overlap_3d(ta, &tris[j], distinct_solids) {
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
    check_self_intersections_impl(mesh, budget, false).0
}

/// Same as [`check_self_intersections`], also returning the world-space midpoint of the first
/// self-intersecting triangle pair when `OverlapCheck::Overlap` is found.
pub fn check_self_intersections_with_witness(mesh: &PolyMesh, budget: u64) -> (OverlapCheck, Option<Vec3>) {
    check_self_intersections_impl(mesh, budget, true)
}

fn check_self_intersections_impl(
    mesh: &PolyMesh,
    budget: u64,
    need_witness: bool,
) -> (OverlapCheck, Option<Vec3>) {
    if mesh.self_intersection_certified() {
        return (OverlapCheck::Clear, None);
    }
    // On large meshes (>= 100k faces) a short world-frame probe would always exhaust its budget
    // and trigger up to 6 redundant BVH rebuilds; spend the full budget on the world frame first
    // (#823). Smaller diagonal meshes still probe rotated frames cheaply first.
    if mesh.faces.len() >= 100_000 {
        let first = self_intersection_pass(mesh, None, budget, need_witness);
        if first.0 != OverlapCheck::Unverified || budget <= OVERLAP_WORLD_BUDGET {
            return first;
        }
        let probe = budget.min(OVERLAP_WORLD_BUDGET);
        let dom = dominant_edge_frame(mesh);
        let second = self_intersection_pass(mesh, Some(dom), probe, need_witness);
        if second.0 != OverlapCheck::Unverified {
            return second;
        }
        return first;
    }
    // World axes first; thin diagonal geometry that defeats axis-aligned boxes gets fast
    // probes in the dominant edge frame and deterministic fallback frames before spending the
    // full budget.
    let probe = budget.min(OVERLAP_WORLD_BUDGET);
    let first = self_intersection_pass(mesh, None, probe, need_witness);
    if first.0 != OverlapCheck::Unverified || budget <= OVERLAP_WORLD_BUDGET {
        return first;
    }
    let dom = dominant_edge_frame(mesh);
    let second = self_intersection_pass(mesh, Some(dom), probe, need_witness);
    if second.0 != OverlapCheck::Unverified {
        return second;
    }
    for fb in fallback_overlap_frames() {
        let r = self_intersection_pass(mesh, Some(fb), probe, need_witness);
        if r.0 != OverlapCheck::Unverified {
            return r;
        }
    }
    self_intersection_pass(mesh, Some(dom), budget, need_witness)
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

/// Allow the search padding on both triangles, as in the collapse grid.
const SI_PAIR_PAD: f64 = 2.0 * SI_AABB_EPS;

/// Evaluate all axes together so the compiler can reuse the padding and
/// schedule independent comparisons without a branch for every bound.
#[inline]
fn si_bounds_overlap(a: &Aabb, b: &Aabb) -> bool {
    (a.min.x <= b.max.x + SI_PAIR_PAD)
        & (a.max.x >= b.min.x - SI_PAIR_PAD)
        & (a.min.y <= b.max.y + SI_PAIR_PAD)
        & (a.max.y >= b.min.y - SI_PAIR_PAD)
        & (a.min.z <= b.max.z + SI_PAIR_PAD)
        & (a.max.z >= b.min.z - SI_PAIR_PAD)
}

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
#[inline(always)]
fn si_pair_overlaps(vi: [usize; 3], ti: &Tri, vj: [usize; 3], tj: &Tri) -> bool {
    // Triangle fans often share the first vertex. Reject those pairs before
    // loading bounds, then evaluate the remaining index and bounds tests together.
    if vi[0] == vj[0] || vi[0] == vj[1] || vi[0] == vj[2] {
        return false;
    }
    // A BVH leaf can contain up to four triangles. Its bounds may overlap
    // even when this pair is far apart. Filter after charging the whole leaf
    // to the work budget, before projecting vertices onto the two planes.
    if vj.contains(&vi[1]) | vj.contains(&vi[2]) | !si_bounds_overlap(&tj.aabb, &ti.aabb) {
        return false;
    }
    si_geometry_overlaps(ti, tj)
}

#[inline(always)]
fn si_pair_overlaps_u32(vi: [u32; 3], ti: &Tri, vj: [u32; 3], tj: &Tri) -> bool {
    if vi[0] == vj[0] || vi[0] == vj[1] || vi[0] == vj[2] {
        return false;
    }
    if (vi[1] == vj[0])
        | (vi[1] == vj[1])
        | (vi[1] == vj[2])
        | (vi[2] == vj[0])
        | (vi[2] == vj[1])
        | (vi[2] == vj[2])
        | !si_bounds_overlap(&tj.aabb, &ti.aabb)
    {
        return false;
    }
    si_geometry_overlaps(ti, tj)
}

/// The index and padded bounds checks have already passed. Keep the order
/// of the two triangles identical for scalar and bitset queries.
#[inline(always)]
fn si_geometry_overlaps(ti: &Tri, tj: &Tri) -> bool {
    // Only geometric overlaps need the nine position comparisons for unwelded
    // neighbors. Keep the original triangle order for coplanar clipping.
    if !tris_overlap_3d(ti, tj, false) {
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
    true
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
}

/// Compact fine-cell box key (`fine` dims are clamped `<= 64`, so every coord fits in `u8`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct FineCellKey {
    lo: [u8; 3],
    hi: [u8; 3],
}

impl FineCellKey {
    #[inline(always)]
    fn from_cells(c: SiCells) -> Self {
        Self {
            lo: [c.lo[0] as u8, c.lo[1] as u8, c.lo[2] as u8],
            hi: [c.hi[0] as u8, c.hi[1] as u8, c.hi[2] as u8],
        }
    }

    #[inline(always)]
    fn to_cells(self) -> SiCells {
        SiCells {
            lo: [self.lo[0] as usize, self.lo[1] as usize, self.lo[2] as usize],
            hi: [self.hi[0] as usize, self.hi[1] as usize, self.hi[2] as usize],
        }
    }
}

/// Compact 36-byte filter metadata per indexed triangle (`verts` + outward-rounded `f32` AABB)
/// so `CollapseIndex::hits_unchanged` rejects ~98% of bucket entries on a single cache line
/// without touching the 192-byte `IndexedSiTri`.
#[derive(Clone, Copy)]
struct SiTriMeta {
    verts: [u32; 3],
    min: [f32; 3],
    max: [f32; 3],
}

impl SiTriMeta {
    const EMPTY: Self = Self {
        verts: [u32::MAX; 3],
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    #[inline(always)]
    fn from_tri(verts: [usize; 3], aabb: &Aabb) -> Self {
        Self {
            verts: [verts[0] as u32, verts[1] as u32, verts[2] as u32],
            min: [
                crate::bvh4::f64_to_f32_down(aabb.min.x),
                crate::bvh4::f64_to_f32_down(aabb.min.y),
                crate::bvh4::f64_to_f32_down(aabb.min.z),
            ],
            max: [
                crate::bvh4::f64_to_f32_up(aabb.max.x),
                crate::bvh4::f64_to_f32_up(aabb.max.y),
                crate::bvh4::f64_to_f32_up(aabb.max.z),
            ],
        }
    }
}

/// Each membership links a bucket slot to a face slot and vice versa, so a
/// swap-removal can repair the displaced face's link in constant time.
pub(crate) struct CollapseIndex {
    frame: SiFrame,
    grid: CollapseGrid,
    faces: Vec<Option<IndexedSiTri>>,
    face_meta: Vec<SiTriMeta>,
    face_cells: Vec<Option<FineCellKey>>,
    buckets: Vec<Vec<(u32, u32)>>,
    memberships: Vec<Vec<(u32, u32)>>,
    visited: Vec<u32>,
    query: u32,
    wide_count: usize,
    global_count: usize,
    patch: Vec<IndexedSiTri>,
}

impl CollapseIndex {
    pub(crate) fn new(
        bb: Aabb,
        points: &[Vec3],
        triangles: impl ExactSizeIterator<Item = [usize; 3]>,
    ) -> Option<Self> {
        let frame = SiFrame::new(bb)?;
        let len = triangles.len();
        if len >= u32::MAX as usize || points.len() >= u32::MAX as usize {
            return None;
        }
        let grid = CollapseGrid::new(frame, bb, len);
        let mut index = Self {
            frame,
            buckets: vec![Vec::new(); grid.global + 1],
            grid,
            faces: vec![None; len],
            face_meta: vec![SiTriMeta::EMPTY; len],
            face_cells: vec![None; len],
            memberships: vec![Vec::new(); len],
            visited: vec![0; len],
            query: 0,
            wide_count: 0,
            global_count: 0,
            patch: Vec::with_capacity(16),
        };
        for (id, verts) in triangles.enumerate() {
            if let Some(tri) = frame.triangle(verts.map(|vi| points[vi])) {
                index.replace(id, Some(IndexedSiTri { id, verts, tri }));
            }
        }
        Some(index)
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments, reason = "hot bucket scanner with precomputed f32 bounds")]
    fn scan_bucket(
        &mut self,
        cell: usize,
        face: &IndexedSiTri,
        u: u32,
        v: u32,
        fv: [u32; 3],
        qmin: [f32; 3],
        qmax: [f32; 3],
    ) -> bool {
        let q = self.query;
        for &(id_u32, _) in &self.buckets[cell] {
            let id = id_u32 as usize;
            if self.visited[id] == q {
                continue;
            }
            self.visited[id] = q;
            let meta = self.face_meta[id];
            if meta.max[0] < qmin[0]
                || meta.min[0] > qmax[0]
                || meta.max[1] < qmin[1]
                || meta.min[1] > qmax[1]
                || meta.max[2] < qmin[2]
                || meta.min[2] > qmax[2]
            {
                continue;
            }
            let mv = meta.verts;
            if mv[0] == u
                || mv[1] == u
                || mv[2] == u
                || mv[0] == v
                || mv[1] == v
                || mv[2] == v
                || mv[0] == fv[0]
                || mv[1] == fv[0]
                || mv[2] == fv[0]
                || mv[0] == fv[1]
                || mv[1] == fv[1]
                || mv[2] == fv[1]
                || mv[0] == fv[2]
                || mv[1] == fv[2]
                || mv[2] == fv[2]
            {
                continue;
            }
            if let Some(old) = &self.faces[id] {
                if face.overlaps(old) {
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments, reason = "hot 3D cell box scanner with precomputed f32 bounds")]
    fn scan_cells(
        &mut self,
        cells: SiCells,
        dims: [usize; 3],
        offset: usize,
        face: &IndexedSiTri,
        u: u32,
        v: u32,
        fv: [u32; 3],
        qmin: [f32; 3],
        qmax: [f32; 3],
    ) -> bool {
        for z in cells.lo[2]..=cells.hi[2] {
            for y in cells.lo[1]..=cells.hi[1] {
                let row = offset + (z * dims[1] + y) * dims[0];
                for cell in (row + cells.lo[0])..=(row + cells.hi[0]) {
                    if !self.buckets[cell].is_empty()
                        && self.scan_bucket(cell, face, u, v, fv, qmin, qmax)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn hits_unchanged(&mut self, face: &IndexedSiTri, u: usize, v: usize) -> bool {
        self.query = self.query.wrapping_add(1);
        if self.query == 0 {
            self.visited.fill(0);
            self.query = 1;
        }
        let u32_u = u as u32;
        let u32_v = v as u32;
        let fv = [face.verts[0] as u32, face.verts[1] as u32, face.verts[2] as u32];
        let qmin = [
            crate::bvh4::f64_to_f32_down(face.tri.aabb.min.x - SI_PAIR_PAD),
            crate::bvh4::f64_to_f32_down(face.tri.aabb.min.y - SI_PAIR_PAD),
            crate::bvh4::f64_to_f32_down(face.tri.aabb.min.z - SI_PAIR_PAD),
        ];
        let qmax = [
            crate::bvh4::f64_to_f32_up(face.tri.aabb.max.x + SI_PAIR_PAD),
            crate::bvh4::f64_to_f32_up(face.tri.aabb.max.y + SI_PAIR_PAD),
            crate::bvh4::f64_to_f32_up(face.tri.aabb.max.z + SI_PAIR_PAD),
        ];
        let fine = self.grid.cells(face.tri.aabb, SI_PAIR_PAD);
        let coarse = fine.coarse();
        let fine_dims = self.grid.fine;
        let coarse_dims = self.grid.coarse;
        if fine.count() <= FINE_CELL_LIMIT {
            if self.scan_cells(fine, fine_dims, 0, face, u32_u, u32_v, fv, qmin, qmax) {
                return true;
            }
        } else if self.scan_cells(
            coarse,
            coarse_dims,
            self.grid.small_offset,
            face,
            u32_u,
            u32_v,
            fv,
            qmin,
            qmax,
        ) {
            return true;
        }
        if self.wide_count > 0
            && self.scan_cells(
                coarse,
                coarse_dims,
                self.grid.wide_offset,
                face,
                u32_u,
                u32_v,
                fv,
                qmin,
                qmax,
            )
        {
            return true;
        }
        if self.global_count > 0
            && self.scan_bucket(self.grid.global, face, u32_u, u32_v, fv, qmin, qmax)
        {
            return true;
        }
        false
    }

    fn replace(&mut self, id: usize, face: Option<IndexedSiTri>) {
        if let Some(new) = &face {
            self.face_meta[id] = SiTriMeta::from_tri(new.verts, &new.tri.aabb);
            let new_fine = self.grid.cells(new.tri.aabb, 0.0);
            let new_key = FineCellKey::from_cells(new_fine);
            if self.face_cells[id] == Some(new_key) {
                // Identical cell footprint: storage buckets are unchanged, update geometry in O(1).
                self.faces[id] = face;
                return;
            }
            if let Some(old_key) = self.face_cells[id].take() {
                let old_fine = old_key.to_cells();
                let old_coarse = old_fine.coarse();
                if old_coarse.count() > 512 {
                    self.global_count -= 1;
                } else if old_fine.count() > FINE_CELL_LIMIT {
                    self.wide_count -= 1;
                }
                while let Some((cell, slot)) = self.memberships[id].pop() {
                    let bucket = &mut self.buckets[cell as usize];
                    let slot = slot as usize;
                    bucket.swap_remove(slot);
                    if let Some(&(moved, link)) = bucket.get(slot) {
                        self.memberships[moved as usize][link as usize].1 = slot as u32;
                    }
                }
            }
            let coarse = new_fine.coarse();
            let small = new_fine.count() <= FINE_CELL_LIMIT;
            let global = coarse.count() > 512;
            if global {
                self.global_count += 1;
            } else if !small {
                self.wide_count += 1;
            }
            let links = &mut self.memberships[id];
            let id_u32 = id as u32;
            let mut push_cell = |cell: usize| {
                let bucket = &mut self.buckets[cell];
                bucket.push((id_u32, links.len() as u32));
                links.push((cell as u32, (bucket.len() - 1) as u32));
            };
            if small {
                let dims = self.grid.fine;
                for z in new_fine.lo[2]..=new_fine.hi[2] {
                    for y in new_fine.lo[1]..=new_fine.hi[1] {
                        let row = (z * dims[1] + y) * dims[0];
                        for cell in (row + new_fine.lo[0])..=(row + new_fine.hi[0]) {
                            push_cell(cell);
                        }
                    }
                }
            }
            if !global {
                let offset = if small {
                    self.grid.small_offset
                } else {
                    self.grid.wide_offset
                };
                let dims = self.grid.coarse;
                for z in coarse.lo[2]..=coarse.hi[2] {
                    for y in coarse.lo[1]..=coarse.hi[1] {
                        let row = offset + (z * dims[1] + y) * dims[0];
                        for cell in (row + coarse.lo[0])..=(row + coarse.hi[0]) {
                            push_cell(cell);
                        }
                    }
                }
            } else {
                push_cell(self.grid.global);
            }
            self.face_cells[id] = Some(new_key);
            self.faces[id] = face;
            return;
        }
        self.face_meta[id] = SiTriMeta::EMPTY;
        if let Some(old_key) = self.face_cells[id].take() {
            let old_fine = old_key.to_cells();
            let old_coarse = old_fine.coarse();
            if old_coarse.count() > 512 {
                self.global_count -= 1;
            } else if old_fine.count() > FINE_CELL_LIMIT {
                self.wide_count -= 1;
            }
            while let Some((cell, slot)) = self.memberships[id].pop() {
                let bucket = &mut self.buckets[cell as usize];
                let slot = slot as usize;
                bucket.swap_remove(slot);
                if let Some(&(moved, link)) = bucket.get(slot) {
                    self.memberships[moved as usize][link as usize].1 = slot as u32;
                }
            }
        }
        self.faces[id] = None;
    }

    /// Check the patch against unchanged geometry before committing it. Every
    /// surviving patch face shares u, so the validator skips intra-patch pairs.
    pub(crate) fn try_collapse(
        &mut self,
        u: usize,
        v: usize,
        new_p: Vec3,
        points: &[Vec3],
        incident: &[(usize, [usize; 3])],
    ) -> bool {
        self.patch.clear();
        let mut removed = SmallVec::<[usize; 2]>::new();
        for &(id, verts) in incident {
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
            self.patch.push(face);
        }
        for id in removed {
            self.replace(id, None);
        }
        let mut patch = std::mem::take(&mut self.patch);
        for face in patch.drain(..) {
            self.replace(face.id, Some(face));
        }
        self.patch = patch;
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
    let mut a: u64 = 0x6A09_E667_F3BC_C908 ^ fv.len() as u64;
    let mut b: u64 = 0xBB67_AE85_84CA_A73B;
    let mut mix = |(x, y, z): (u64, u64, u64)| {
        for w in [x, y, z] {
            a = (a.rotate_left(23) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b = (b ^ w.rotate_left(31)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F).rotate_left(29);
        }
    };
    if let &[i, j, k] = fv.as_slice() {
        // Read each key once. Start at the first minimum and preserve winding.
        let [p, q, r] = [i, j, k].map(key);
        let vertices = if p <= q && p <= r {
            [p, q, r]
        } else if q <= r {
            [q, r, p]
        } else {
            [r, p, q]
        };
        for v in vertices {
            mix(v);
        }
    } else {
        for &vi in fv {
            mix(key(vi));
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

/// Prove a small triangle result clear using spatial bins in the unit frame.
/// Each bit denotes a new triangle. A query intersects six masks to find all
/// candidates, then applies the same ordered pair predicate as the BVH path.
/// A possible overlap goes back to the BVH for the authoritative verdict.
fn small_si_clear(
    tris: &[Tri],
    tri_v: &[[u32; 3]],
    res: &PolyMesh,
    prefix: usize,
    is_new_tail: &[bool],
    frame: SiFrame,
    origin: Vec3,
) -> bool {
    // Each result triangle can query at most all new triangles plus one
    // unit of overhead. Only bypass the BVH when it cannot exhaust its budget.
    let n = res.faces.len();
    // Bound the incidence table even when the mesh has many unused vertices.
    if n > SI_CERTIFY_SMALL_FACES
        || res.verts.len() > 3 * SI_CERTIFY_SMALL_FACES
        || n as u64 * (n as u64 + 1) > SELF_INTERSECTION_BUDGET
        || res.faces.iter().any(|f| f.verts.len() != 3)
    {
        return false;
    }
    debug_assert!(tris.len() <= n);
    // Match bitset width to `tris.len()` so small localized cuts (<=64 or <=128 new triangles)
    // keep the 64-bin axis masks to 3–6 KiB in L1 with 1–2 unrolled words.
    const MAX_WORDS: usize = SI_CERTIFY_SMALL_FACES.div_ceil(64);
    if tris.len() <= 64 {
        binned_si_clear::<64, 1>(tris, tri_v, res, prefix, is_new_tail, frame, origin)
    } else if tris.len() <= 128 {
        binned_si_clear::<64, 2>(tris, tri_v, res, prefix, is_new_tail, frame, origin)
    } else if tris.len() <= 4 * 64 {
        binned_si_clear::<64, 4>(tris, tri_v, res, prefix, is_new_tail, frame, origin)
    } else {
        binned_si_clear::<32, MAX_WORDS>(tris, tri_v, res, prefix, is_new_tail, frame, origin)
    }
}

fn binned_si_clear<const BINS: usize, const WORDS: usize>(
    tris: &[Tri],
    tri_v: &[[u32; 3]],
    res: &PolyMesh,
    prefix: usize,
    is_new_tail: &[bool],
    frame: SiFrame,
    origin: Vec3,
) -> bool {
    let cell = |p: Vec3| {
        let v = (p - origin) * BINS as f64;
        [v.x, v.y, v.z].map(|x| (x as usize).min(BINS - 1))
    };
    // Each vertex owns one row of new-triangle bits, in the same order as
    // the axis masks. Old faces can query these rows without being inserted.
    let words = tris.len().div_ceil(64);
    let mut incident = vec![0u64; res.verts.len() * words];
    let mut starts = [[[0u64; WORDS]; BINS]; 3];
    let mut ends = starts;
    let mut root = Aabb::empty();
    for (i, t) in tris.iter().enumerate() {
        root.min = root.min.min(t.aabb.min);
        root.max = root.max.max(t.aabb.max);
        let bit = 1u64 << (i % 64);
        for v in tri_v[i] {
            incident[v as usize * words + i / 64] |= bit;
        }
        let lo = cell(t.aabb.min);
        let hi = cell(t.aabb.max);
        for axis in 0..3 {
            starts[axis][lo[axis]][i / 64] |= bit;
            ends[axis][hi[axis]][i / 64] |= bit;
        }
    }
    // Prefix and suffix unions give all triangles starting at or before a
    // bin and ending at or after it. Rounding both sides with the same
    // monotone cell function can add candidates but cannot lose an overlap.
    for axis in 0..3 {
        for b in 1..BINS {
            for k in 0..words {
                starts[axis][b][k] |= starts[axis][b - 1][k];
                ends[axis][BINS - 1 - b][k] |= ends[axis][BINS - b][k];
            }
        }
    }
    for (i, t) in tris.iter().enumerate() {
        let v = tri_v[i];
        let first = i + 1;
        let [lx, ly, lz] = cell(t.aabb.min - Vec3::splat(SI_PAIR_PAD));
        let [hx, hy, hz] = cell(t.aabb.max + Vec3::splat(SI_PAIR_PAD));
        for k in first / 64..words {
            let mut mask = starts[0][hx][k] & ends[0][lx][k]
                & starts[1][hy][k] & ends[1][ly][k]
                & starts[2][hz][k] & ends[2][lz][k];
            if k == first / 64 {
                mask &= u64::MAX << (first % 64);
            }
            // Reject exactly the shared-index pairs skipped by si_pair_overlaps.
            let [a, b, c] = v.map(|vi| incident[vi as usize * words + k]);
            mask &= !(a | b | c);
            while mask != 0 {
                let j = k * 64 + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if si_bounds_overlap(&tris[j].aabb, &t.aabb) && si_geometry_overlaps(t, &tris[j]) {
                    return false;
                }
            }
        }
    }
    if tris.len() == res.faces.len() {
        return true;
    }
    // World-space prefilter box of `root` padded by `SI_PAIR_PAD` (+ tiny ULP margin) so old
    // faces far from the new patch skip `frame.point` transforms completely.
    let extent = 1.0 / frame.inv_scale;
    let w_pad = Vec3::splat((SI_PAIR_PAD + 1e-11) * extent);
    let w_root = Aabb {
        min: root.min * extent + frame.shift - w_pad,
        max: root.max * extent + frame.shift + w_pad,
    };
    // Old faces only need testing against new ones, with the old face first.
    // Query the spatial bitset and exact AABB overlap before constructing `Tri::from_verts_rel`
    // so old faces with no non-incident overlapping candidates skip normal/sqrt work completely.
    for (i, f) in res.faces.iter().enumerate() {
        if i >= prefix && is_new_tail[i - prefix] {
            continue;
        }
        let v = [f.verts[0], f.verts[1], f.verts[2]];
        let (pa, pb, pc) = (res.verts[v[0]], res.verts[v[1]], res.verts[v[2]]);
        if pa.x.max(pb.x).max(pc.x) < w_root.min.x || pa.x.min(pb.x).min(pc.x) > w_root.max.x {
            continue;
        }
        if pa.y.max(pb.y).max(pc.y) < w_root.min.y || pa.y.min(pb.y).min(pc.y) > w_root.max.y {
            continue;
        }
        if pa.z.max(pb.z).max(pc.z) < w_root.min.z || pa.z.min(pb.z).min(pc.z) > w_root.max.z {
            continue;
        }
        let [a, b, c] = [frame.point(pa), frame.point(pb), frame.point(pc)];
        let bb = Aabb { min: a.min(b).min(c), max: a.max(b).max(c) };
        if !si_bounds_overlap(&root, &bb) {
            continue;
        }
        let [lx, ly, lz] = cell(bb.min - Vec3::splat(SI_PAIR_PAD));
        let [hx, hy, hz] = cell(bb.max + Vec3::splat(SI_PAIR_PAD));
        let mut tri_opt: Option<Option<Tri>> = None;
        'words: for k in 0..words {
            let mut mask = starts[0][hx][k] & ends[0][lx][k]
                & starts[1][hy][k] & ends[1][ly][k]
                & starts[2][hz][k] & ends[2][lz][k];
            if mask == 0 {
                continue;
            }
            let [ia, ib, ic] = v.map(|vi| incident[vi * words + k]);
            mask &= !(ia | ib | ic);
            while mask != 0 {
                let j = k * 64 + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if !si_bounds_overlap(&tris[j].aabb, &bb) {
                    continue;
                }
                let t_ref = tri_opt.get_or_insert_with(|| Tri::from_verts_rel(a, b, c));
                let Some(t) = t_ref.as_ref() else {
                    break 'words;
                };
                if si_geometry_overlaps(t, &tris[j]) {
                    return false;
                }
            }
        }
    }
    true
}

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
    if res.faces.len() < 2 || res.verts.len() >= u32::MAX as usize {
        return SiVerdict::Unknown;
    }
    // A small result is cheaper to prove from scratch, which also starts certification for
    // chains whose first operands were never checked.
    let prove_small = |m: &PolyMesh| {
        if m.faces.len() > SI_CERTIFY_SMALL_FACES {
            return SiVerdict::Unknown;
        }
        match self_intersection_pass(m, None, OVERLAP_WORLD_BUDGET, false).0 {
            OverlapCheck::Clear => SiVerdict::Clear,
            OverlapCheck::Overlap => SiVerdict::Overlap,
            OverlapCheck::Unverified => SiVerdict::Unknown,
        }
    };
    let prev_ok = prev_certified
        || (prev.faces.len() <= SI_CERTIFY_SMALL_FACES
            && self_intersection_pass(prev, None, OVERLAP_WORLD_BUDGET, false).0
                == OverlapCheck::Clear);
    if !prev_ok {
        return prove_small(res);
    }
    // Faces of `res` past the verbatim prefix are old iff their exact geometry is one of the
    // candidate faces of `prev` (the rebuilt patch, or all of `prev` when unknown).
    let prefix = prov.kept_prefix.min(res.faces.len());
    let tail_all_tris = res.faces[prefix..].iter().all(|f| f.verts.len() == 3);
    // When `res[prefix..]` contains only triangles, non-triangle faces of `prev` can never match.
    // Track the exact AABB of vertices belonging to `old` faces so tail faces strictly outside it
    // skip `face_geom_signature` and binary search completely (NaN coordinates never trigger `<`/`>`).
    let mut old_bb: Option<Aabb> = None;
    let mut old: Vec<u128> = if let Some(ref sigs) = prov.old_sigs {
        sigs.clone()
    } else if prefix > 0 {
        let mut sigs = Vec::with_capacity(prov.rebuilt_from.len());
        for &fi in &prov.rebuilt_from {
            if tail_all_tris && prev.faces[fi].verts.len() != 3 {
                continue;
            }
            sigs.push(face_geom_signature(prev, fi));
        }
        sigs
    } else {
        let mut bb = Aabb::empty();
        let mut sigs = Vec::with_capacity(prev.faces.len());
        for fi in 0..prev.faces.len() {
            let fv = &prev.faces[fi].verts;
            if tail_all_tris && fv.len() != 3 {
                continue;
            }
            for &vi in fv {
                bb.include(prev.verts[vi]);
            }
            sigs.push(face_geom_signature(prev, fi));
        }
        old_bb = Some(bb);
        sigs
    };
    old.sort_unstable();
    let tail_len = res.faces.len() - prefix;
    let is_new_tail: Vec<bool> = if old.is_empty() {
        vec![true; tail_len]
    } else if let Some(obb) = old_bb {
        (prefix..res.faces.len())
            .map(|fi| {
                let fv = &res.faces[fi].verts;
                if let Some(&v0) = fv.first() {
                    let p = res.verts[v0];
                    if p.x < obb.min.x
                        || p.x > obb.max.x
                        || p.y < obb.min.y
                        || p.y > obb.max.y
                        || p.z < obb.min.z
                        || p.z > obb.max.z
                    {
                        return true;
                    }
                }
                old.binary_search(&face_geom_signature(res, fi)).is_err()
            })
            .collect()
    } else {
        (prefix..res.faces.len())
            .map(|fi| old.binary_search(&face_geom_signature(res, fi)).is_err())
            .collect()
    };
    let n_new = is_new_tail.iter().filter(|&&n| n).count();
    if n_new == 0 {
        return SiVerdict::Clear;
    }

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

    struct SiCertScratch {
        tris: Vec<Tri>,
        tri_v: Vec<[u32; 3]>,
        hits: Vec<u32>,
        new_fis: Vec<u32>,
    }
    thread_local! {
        static SI_CERT_SCRATCH: std::cell::RefCell<SiCertScratch> = const {
            std::cell::RefCell::new(SiCertScratch {
                tris: Vec::new(),
                tri_v: Vec::new(),
                hits: Vec::new(),
                new_fis: Vec::new(),
            })
        };
    }
    struct SiScratchGuard(SiCertScratch);
    impl Drop for SiScratchGuard {
        fn drop(&mut self) {
            self.0.tris.clear();
            if self.0.tris.capacity() > 16_384 {
                self.0.tris = Vec::new();
            }
            self.0.tri_v.clear();
            if self.0.tri_v.capacity() > 16_384 {
                self.0.tri_v = Vec::new();
            }
            self.0.hits.clear();
            if self.0.hits.capacity() > 4_096 {
                self.0.hits = Vec::new();
            }
            self.0.new_fis.clear();
            if self.0.new_fis.capacity() > 16_384 {
                self.0.new_fis = Vec::new();
            }
            let s = std::mem::replace(
                &mut self.0,
                SiCertScratch {
                    tris: Vec::new(),
                    tri_v: Vec::new(),
                    hits: Vec::new(),
                    new_fis: Vec::new(),
                },
            );
            SI_CERT_SCRATCH.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
    let mut scratch = SiScratchGuard(SI_CERT_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            SiCertScratch {
                tris: Vec::new(),
                tri_v: Vec::new(),
                hits: Vec::new(),
                new_fis: Vec::new(),
            },
        )
    }));
    let SiCertScratch {
        tris,
        tri_v,
        hits,
        new_fis,
    } = &mut scratch.0;
    tris.clear();
    tris.reserve(n_new);
    tri_v.clear();
    tri_v.reserve(n_new);
    hits.clear();
    if hits.capacity() < 32 {
        hits.reserve(32);
    }

    #[cfg(not(target_arch = "wasm32"))]
    let built_parallel = if tail_all_tris && n_new >= 1_024 {
        new_fis.clear();
        new_fis.reserve(n_new);
        for (off, &new_flag) in is_new_tail.iter().enumerate() {
            if new_flag {
                new_fis.push((prefix + off) as u32);
            }
        }
        let m = new_fis.len();
        let q1 = m / 4;
        let q2 = m / 2;
        let q3 = (3 * m) / 4;
        let (f0, frest) = new_fis.split_at(q1);
        let (f1, frest) = frest.split_at(q2 - q1);
        let (f2, f3) = frest.split_at(q3 - q2);
        let t_spare = &mut tris.spare_capacity_mut()[..m];
        let v_spare = &mut tri_v.spare_capacity_mut()[..m];
        let (t0, trest) = t_spare.split_at_mut(q1);
        let (t1, trest) = trest.split_at_mut(q2 - q1);
        let (t2, t3) = trest.split_at_mut(q3 - q2);
        let (v0, vrest) = v_spare.split_at_mut(q1);
        let (v1, vrest) = vrest.split_at_mut(q2 - q1);
        let (v2, v3) = vrest.split_at_mut(q3 - q2);
        let dummy = Tri {
            v: [Vec3::ZERO; 3],
            normal: Vec3::ZERO,
            w: 0.0,
            aabb: Aabb::empty(),
        };
        let fill_chunk = |fis: &[u32],
                          ts: &mut [std::mem::MaybeUninit<Tri>],
                          vs: &mut [std::mem::MaybeUninit<[u32; 3]>]|
         -> bool {
            let mut any_degen = false;
            for ((&fi32, dst_t), dst_v) in fis.iter().zip(ts.iter_mut()).zip(vs.iter_mut()) {
                let fv = &res.faces[fi32 as usize].verts;
                let (a, b, c) = (fv[0], fv[1], fv[2]);
                if a != b && b != c && c != a {
                    if let Some(t) =
                        Tri::from_verts_rel(xf(res.verts[a]), xf(res.verts[b]), xf(res.verts[c]))
                    {
                        dst_t.write(t);
                        dst_v.write([a as u32, b as u32, c as u32]);
                        continue;
                    }
                }
                dst_t.write(dummy);
                dst_v.write([u32::MAX; 3]);
                any_degen = true;
            }
            any_degen
        };
        let (d0, d1, d2, d3) = csg_worker::join4(
            || fill_chunk(f0, t0, v0),
            || fill_chunk(f1, t1, v1),
            || fill_chunk(f2, t2, v2),
            || fill_chunk(f3, t3, v3),
        );
        // SAFETY: Every slot in `0..m` was initialized by `fill_chunk` across the 4 disjoint ranges.
        unsafe { tris.set_len(m) };
        // SAFETY: Every slot in `0..m` was initialized by `fill_chunk` across the 4 disjoint ranges.
        unsafe { tri_v.set_len(m) };
        if d0 || d1 || d2 || d3 {
            let mut w = 0usize;
            for r in 0..m {
                if tri_v[r][0] != u32::MAX {
                    if w != r {
                        tris[w] = tris[r];
                        tri_v[w] = tri_v[r];
                    }
                    w += 1;
                }
            }
            tris.truncate(w);
            tri_v.truncate(w);
        }
        true
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let built_parallel = {
        let _ = new_fis;
        false
    };

    if !built_parallel {
        for (off, &new_flag) in is_new_tail.iter().enumerate() {
            if !new_flag {
                continue;
            }
            let fi = prefix + off;
            let fv = &res.faces[fi].verts;
            if let &[a, b, c] = fv.as_slice() {
                if a != b && b != c && c != a {
                    if let Some(t) =
                        Tri::from_verts_rel(xf(res.verts[a]), xf(res.verts[b]), xf(res.verts[c]))
                    {
                        tris.push(t);
                        tri_v.push([a as u32, b as u32, c as u32]);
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
                        tri_v.push([a as u32, b as u32, c as u32]);
                    }
                }
            }
        }
    }
    if tris.is_empty() {
        return SiVerdict::Clear;
    }
    if small_si_clear(tris, tri_v, res, prefix, &is_new_tail, SiFrame { shift, inv_scale }, xf(bb.min)) {
        return SiVerdict::Clear;
    }
    let bvh = TriBvh::build_si(tris);
    let mut work: u64 = 0;
    let n_tris = tris.len() as u64;
    let n_all: u64 = res
        .faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2) as u64)
        .sum();
    if n_all.saturating_mul(n_all + 1) <= SELF_INTERSECTION_BUDGET {
        // When worst-case quadratic work across the whole result cannot exhaust the budget,
        // dual-tree self-overlap visits every overlapping unordered pair once without
        // per-triangle root descents or scratch `hits` copying, returning the identical verdict.
        #[cfg(not(target_arch = "wasm32"))]
        let (found_overlap, pairs_checked) = if tris.len() >= 1_000 {
            let (found, pairs) = bvh.bvh.for_each_self_overlap_parallel(SI_AABB_EPS, |i, j| {
                let (i, j) = if i < j { (i as usize, j as usize) } else { (j as usize, i as usize) };
                !si_pair_overlaps_u32(tri_v[i], &tris[i], tri_v[j], &tris[j])
            });
            (found, pairs)
        } else {
            let mut found = false;
            let mut pairs = 0u64;
            bvh.bvh.for_each_self_overlap(SI_AABB_EPS, |i, j| {
                pairs += 1;
                let (i, j) = if i < j { (i as usize, j as usize) } else { (j as usize, i as usize) };
                if si_pair_overlaps_u32(tri_v[i], &tris[i], tri_v[j], &tris[j]) {
                    found = true;
                    return false;
                }
                true
            });
            (found, pairs)
        };
        #[cfg(target_arch = "wasm32")]
        let (found_overlap, pairs_checked) = {
            let mut found = false;
            let mut pairs = 0u64;
            bvh.bvh.for_each_self_overlap(SI_AABB_EPS, |i, j| {
                pairs += 1;
                let (i, j) = if i < j { (i as usize, j as usize) } else { (j as usize, i as usize) };
                if si_pair_overlaps_u32(tri_v[i], &tris[i], tri_v[j], &tris[j]) {
                    found = true;
                    return false;
                }
                true
            });
            (found, pairs)
        };
        if found_overlap {
            return SiVerdict::Overlap;
        }
        work = pairs_checked.saturating_mul(2).saturating_add(n_tris);
    } else {
        for i in 0..tris.len() {
            bvh.query_aabb(&tris[i].aabb, SI_AABB_EPS, hits);
            work = work.saturating_add(hits.len() as u64 + 1);
            if work > SELF_INTERSECTION_BUDGET {
                return SiVerdict::Unknown;
            }
            for &j in hits.iter() {
                let j = j as usize;
                if j > i && si_pair_overlaps_u32(tri_v[i], &tris[i], tri_v[j], &tris[j]) {
                    return SiVerdict::Overlap;
                }
            }
        }
    }

    // World-space prefilter box of `bvh.root_aabb` padded by `SI_AABB_EPS` (+ tiny ULP margin).
    let w_pad = Vec3::splat((SI_AABB_EPS + 1e-12) * extent);
    let w_root = Aabb {
        min: bvh.root_aabb.min * extent + shift - w_pad,
        max: bvh.root_aabb.max * extent + shift + w_pad,
    };

    for fi in 0..res.faces.len() {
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
            bvh.query_aabb(&fb, SI_AABB_EPS, hits);
            if hits.is_empty() {
                continue;
            }
            work = work.saturating_add(hits.len() as u64 + 1);
            if work > SELF_INTERSECTION_BUDGET {
                return SiVerdict::Unknown;
            }
            let Some(t) = Tri::from_verts_rel(xa, xb, xc) else {
                continue;
            };
            let v_u32 = [a as u32, b as u32, c as u32];
            for &j in hits.iter() {
                let j = j as usize;
                if si_pair_overlaps_u32(v_u32, &t, tri_v[j], &tris[j]) {
                    return SiVerdict::Overlap;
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
        bvh.query_aabb(&fb, SI_AABB_EPS, hits);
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
            bvh.query_aabb(&t.aabb, SI_AABB_EPS, hits);
            work = work.saturating_add(hits.len() as u64 + 1);
            if work > SELF_INTERSECTION_BUDGET {
                return SiVerdict::Unknown;
            }
            let v_u32 = [a as u32, b as u32, c as u32];
            for &j in hits.iter() {
                let j = j as usize;
                if si_pair_overlaps_u32(v_u32, &t, tri_v[j], &tris[j]) {
                    return SiVerdict::Overlap;
                }
            }
        }
    }
    SiVerdict::Clear
}

/// Triangle soups can give every corner a separate index. Reuse exact matches
/// in the validator's scratch indices so adjacent pairs skip geometric clipping.
/// A collision only loses a shortcut. The pair predicate still checks positions.
fn reuse_coincident_indices(verts: &[Vec3], indices: &mut [[usize; 3]]) {
    let capacity = indices.len().min(65536).next_power_of_two();
    let mut slots = vec![usize::MAX; capacity];
    for id in indices.iter_mut().flatten() {
        let key = Frozen::key(verts[*id]);
        let slot = &mut slots[position_hash(key) & (capacity - 1)];
        if *slot != usize::MAX && Frozen::key(verts[*slot]) == key {
            *id = *slot;
        } else {
            *slot = *id;
        }
    }
}

/// A trailing fan has no internal pairs to test: all its triangles share a
/// vertex. Peel off further fans only when their bounds miss the entire tail.
/// Keep every triangle in the tree for queries from earlier faces.
fn si_query_count(tris: &[Tri], indices: &[[usize; 3]], budget: u64) -> usize {
    let n = tris.len() as u64;
    // A query visits at most n triangles and costs one extra unit. If the
    // budget could run out, retain the exact visit counts and witness order.
    if n.saturating_mul(n + 1) > budget {
        return tris.len();
    }
    const MIN_FAN: usize = 8;
    let mut end = tris.len();
    let mut tail = Aabb::empty();
    while end >= MIN_FAN {
        let last = indices[end - 1];
        let mut start = end;
        for hub in last {
            if !indices[end - MIN_FAN].contains(&hub) {
                continue;
            }
            let mut i = end - 1;
            while i > 0 && indices[i - 1].contains(&hub) {
                i -= 1;
            }
            start = start.min(i);
        }
        if end - start < MIN_FAN {
            break;
        }
        let mut fan = Aabb::empty();
        for t in &tris[start..end] {
            fan.include(t.aabb.min);
            fan.include(t.aabb.max);
        }
        if si_bounds_overlap(&tail, &fan) {
            break;
        }
        tail.include(fan.min);
        tail.include(fan.max);
        end = start;
    }
    end
}

/// Lean self-intersection pass that avoids copying 152 B `Tri` structs up front, preventing the
/// 2 GiB wasm32 single-allocation trap above ~7M triangles (#817) while walking the BVH against
/// itself (#823).
fn self_intersection_pass_lean(
    mesh: &PolyMesh,
    xf: impl Fn(Vec3) -> Vec3,
    budget: u64,
    aabb_eps: f64,
) -> (OverlapCheck, Option<Vec3>) {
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

fn self_intersection_pass(
    mesh: &PolyMesh,
    frame: Option<[Vec3; 3]>,
    budget: u64,
    need_witness: bool,
) -> (OverlapCheck, Option<Vec3>) {
    let mut work: u64 = 0;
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

    // On huge meshes (or large wasm32 meshes where 152 B/tri `Vec<Tri>` risks the 2 GiB single
    // allocation trap, #817), stream triangles on demand via the lean leaf-pair BVH walk (#823).
    const LEAN_SI_FACE_THRESHOLD: usize = if cfg!(target_arch = "wasm32") {
        100_000
    } else {
        1_000_000
    };
    if mesh.faces.len() >= LEAN_SI_FACE_THRESHOLD {
        return self_intersection_pass_lean(mesh, xf, budget, aabb_eps);
    }

    struct SiPassScratch {
        tris: Vec<Tri>,
        tri_v: Vec<[usize; 3]>,
        hits: Vec<u32>,
    }
    thread_local! {
        static SI_PASS_SCRATCH: std::cell::RefCell<SiPassScratch> = const {
            std::cell::RefCell::new(SiPassScratch {
                tris: Vec::new(),
                tri_v: Vec::new(),
                hits: Vec::new(),
            })
        };
    }
    struct SiPassGuard(SiPassScratch);
    impl Drop for SiPassGuard {
        fn drop(&mut self) {
            self.0.tris.clear();
            if self.0.tris.capacity() > 16_384 {
                self.0.tris = Vec::new();
            }
            self.0.tri_v.clear();
            if self.0.tri_v.capacity() > 16_384 {
                self.0.tri_v = Vec::new();
            }
            self.0.hits.clear();
            if self.0.hits.capacity() > 4_096 {
                self.0.hits = Vec::new();
            }
            let s = std::mem::replace(
                &mut self.0,
                SiPassScratch {
                    tris: Vec::new(),
                    tri_v: Vec::new(),
                    hits: Vec::new(),
                },
            );
            SI_PASS_SCRATCH.with(|cell| {
                *cell.borrow_mut() = s;
            });
        }
    }
    let mut scratch = SiPassGuard(SI_PASS_SCRATCH.with(|cell| {
        std::mem::replace(
            &mut *cell.borrow_mut(),
            SiPassScratch {
                tris: Vec::new(),
                tri_v: Vec::new(),
                hits: Vec::new(),
            },
        )
    }));
    let SiPassScratch { tris, tri_v, hits } = &mut scratch.0;
    tris.clear();
    tris.reserve(mesh.faces.len() * 2);
    tri_v.clear();
    tri_v.reserve(mesh.faces.len() * 2);
    #[inline(always)]
    fn newell_edge_si(a: Vec3, b: Vec3) -> Vec3 {
        Vec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        )
    }
    #[cfg(not(target_arch = "wasm32"))]
    let built_parallel = if mesh.faces.len() >= 1_024 {
        let nf = mesh.faces.len();
        let mut total_slots = 0usize;
        let mut slot_starts: Vec<usize> = Vec::with_capacity(nf + 1);
        slot_starts.push(0);
        for f in &mesh.faces {
            total_slots += f.verts.len().saturating_sub(2);
            slot_starts.push(total_slots);
        }
        tris.reserve(total_slots);
        tri_v.reserve(total_slots);
        let q1 = nf / 4;
        let q2 = nf / 2;
        let q3 = (3 * nf) / 4;
        let (s1, s2, s3) = (slot_starts[q1], slot_starts[q2], slot_starts[q3]);
        let t_spare = &mut tris.spare_capacity_mut()[..total_slots];
        let v_spare = &mut tri_v.spare_capacity_mut()[..total_slots];
        let (t0, trest) = t_spare.split_at_mut(s1);
        let (t1, trest) = trest.split_at_mut(s2 - s1);
        let (t2, t3) = trest.split_at_mut(s3 - s2);
        let (v0, vrest) = v_spare.split_at_mut(s1);
        let (v1, vrest) = vrest.split_at_mut(s2 - s1);
        let (v2, v3) = vrest.split_at_mut(s3 - s2);
        let dummy = Tri {
            v: [Vec3::ZERO; 3],
            normal: Vec3::ZERO,
            w: 0.0,
            aabb: Aabb::empty(),
        };
        let fill_faces = |f_start: usize,
                          f_end: usize,
                          ts: &mut [std::mem::MaybeUninit<Tri>],
                          vs: &mut [std::mem::MaybeUninit<[usize; 3]>]|
         -> bool {
            struct TriSlotWriter<'a> {
                ts: &'a mut [std::mem::MaybeUninit<Tri>],
                vs: &'a mut [std::mem::MaybeUninit<[usize; 3]>],
                pos: usize,
                any_skipped: bool,
                dummy: Tri,
            }
            impl TriSlotWriter<'_> {
                #[inline(always)]
                fn push(&mut self, idx: [usize; 3], pts: [Vec3; 3]) {
                    let [a, b, c] = idx;
                    if a != b && b != c && c != a {
                        if let Some(t) = Tri::from_verts_rel(pts[0], pts[1], pts[2]) {
                            self.ts[self.pos].write(t);
                            self.vs[self.pos].write(idx);
                            self.pos += 1;
                            return;
                        }
                    }
                    self.ts[self.pos].write(self.dummy);
                    self.vs[self.pos].write([usize::MAX; 3]);
                    self.pos += 1;
                    self.any_skipped = true;
                }
            }
            let mut wr = TriSlotWriter {
                ts,
                vs,
                pos: 0,
                any_skipped: false,
                dummy,
            };
            for fi in f_start..f_end {
                let f = &mesh.faces[fi];
                let expected = f.verts.len().saturating_sub(2);
                let start_pos = wr.pos;
                match *f.verts.as_slice() {
                    [a, b, c] => {
                        wr.push([a, b, c], [xf(mesh.verts[a]), xf(mesh.verts[b]), xf(mesh.verts[c])]);
                    }
                    [i0, i1, i2, i3] => {
                        let v0 = mesh.verts[i0];
                        let v1 = mesh.verts[i1];
                        let v2 = mesh.verts[i2];
                        let v3 = mesh.verts[i3];
                        let e1 = v1 - v0;
                        let e2 = v2 - v0;
                        let e3 = v3 - v0;
                        let norm = newell_edge_si(Vec3::ZERO, e1)
                            + newell_edge_si(e1, e2)
                            + newell_edge_si(e2, e3)
                            + newell_edge_si(e3, Vec3::ZERO);
                        let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
                        let split02_ok = e1.cross(e2).dot(normal) >= 0.0
                            && e2.cross(e3).dot(normal) >= 0.0;
                        let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                            && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
                        let use_02 = match (split02_ok, split13_ok) {
                            (true, false) => true,
                            (false, true) => false,
                            _ => e2.len_sq() <= (v1 - v3).len_sq(),
                        };
                        let (x0, x1, x2, x3) = (xf(v0), xf(v1), xf(v2), xf(v3));
                        if use_02 {
                            wr.push([i0, i1, i2], [x0, x1, x2]);
                            wr.push([i0, i2, i3], [x0, x2, x3]);
                        } else {
                            wr.push([i1, i2, i3], [x1, x2, x3]);
                            wr.push([i1, i3, i0], [x1, x3, x0]);
                        }
                    }
                    _ if expected > 0 => {
                        for [a, b, c] in mesh.triangulate_face(fi) {
                            if wr.pos - start_pos < expected {
                                wr.push(
                                    [a, b, c],
                                    [xf(mesh.verts[a]), xf(mesh.verts[b]), xf(mesh.verts[c])],
                                );
                            }
                        }
                        while wr.pos - start_pos < expected {
                            wr.ts[wr.pos].write(wr.dummy);
                            wr.vs[wr.pos].write([usize::MAX; 3]);
                            wr.pos += 1;
                            wr.any_skipped = true;
                        }
                    }
                    _ => {}
                }
            }
            debug_assert_eq!(wr.pos, wr.ts.len());
            wr.any_skipped
        };
        let (d0, d1, d2, d3) = csg_worker::join4(
            || fill_faces(0, q1, t0, v0),
            || fill_faces(q1, q2, t1, v1),
            || fill_faces(q2, q3, t2, v2),
            || fill_faces(q3, nf, t3, v3),
        );
        // SAFETY: Every slot in `0..total_slots` was initialized across the 4 disjoint chunks.
        unsafe { tris.set_len(total_slots) };
        // SAFETY: Every slot in `0..total_slots` was initialized across the 4 disjoint chunks.
        unsafe { tri_v.set_len(total_slots) };
        if d0 || d1 || d2 || d3 {
            let mut w = 0usize;
            for r in 0..total_slots {
                if tri_v[r][0] != usize::MAX {
                    if w != r {
                        tris[w] = tris[r];
                        tri_v[w] = tri_v[r];
                    }
                    w += 1;
                }
            }
            tris.truncate(w);
            tri_v.truncate(w);
        }
        true
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let built_parallel = false;
    if !built_parallel {
        for (fi, f) in mesh.faces.iter().enumerate() {
            match *f.verts.as_slice() {
                [a, b, c] => {
                    if a == b || b == c || c == a {
                        continue;
                    }
                    if let Some(t) =
                        Tri::from_verts_rel(xf(mesh.verts[a]), xf(mesh.verts[b]), xf(mesh.verts[c]))
                    {
                        tris.push(t);
                        tri_v.push([a, b, c]);
                    }
                }
                [i0, i1, i2, i3] => {
                    let v0 = mesh.verts[i0];
                    let v1 = mesh.verts[i1];
                    let v2 = mesh.verts[i2];
                    let v3 = mesh.verts[i3];
                    let e1 = v1 - v0;
                    let e2 = v2 - v0;
                    let e3 = v3 - v0;
                    let norm = newell_edge_si(Vec3::ZERO, e1)
                        + newell_edge_si(e1, e2)
                        + newell_edge_si(e2, e3)
                        + newell_edge_si(e3, Vec3::ZERO);
                    let normal = if norm.len_sq() > 1e-30 { norm } else { Vec3::ZERO };
                    let split02_ok = e1.cross(e2).dot(normal) >= 0.0
                        && e2.cross(e3).dot(normal) >= 0.0;
                    let split13_ok = (v2 - v1).cross(v3 - v1).dot(normal) >= 0.0
                        && (v3 - v1).cross(v0 - v1).dot(normal) >= 0.0;
                    let use_02 = match (split02_ok, split13_ok) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => e2.len_sq() <= (v1 - v3).len_sq(),
                    };
                    let (x0, x1, x2, x3) = (xf(v0), xf(v1), xf(v2), xf(v3));
                    let pair = if use_02 {
                        [([i0, i1, i2], x0, x1, x2), ([i0, i2, i3], x0, x2, x3)]
                    } else {
                        [([i1, i2, i3], x1, x2, x3), ([i1, i3, i0], x1, x3, x0)]
                    };
                    for ([a, b, c], xa, xb, xc) in pair {
                        if a == b || b == c || c == a {
                            continue;
                        }
                        if let Some(t) = Tri::from_verts_rel(xa, xb, xc) {
                            tris.push(t);
                            tri_v.push([a, b, c]);
                        }
                    }
                }
                _ => {
                    for [a, b, c] in mesh.triangulate_face(fi) {
                        if a == b || b == c || c == a {
                            continue;
                        }
                        if let Some(t) =
                            Tri::from_verts_rel(xf(mesh.verts[a]), xf(mesh.verts[b]), xf(mesh.verts[c]))
                        {
                            tris.push(t);
                            tri_v.push([a, b, c]);
                        }
                    }
                }
            }
        }
    }

    let nt = tri_v.len();
    if nt < 2 {
        return (OverlapCheck::Clear, None);
    }
    // Closed indexed surfaces typically have about twice as many triangles
    // as vertices. Only pay for the position cache on vertex-heavy inputs.
    if mesh.verts.len() > nt {
        reuse_coincident_indices(&mesh.verts, tri_v);
    }
    let queries = si_query_count(tris, tri_v, budget);
    if queries == 0 {
        return (OverlapCheck::Clear, None);
    }
    if queries == nt && (nt as u64).saturating_mul(nt as u64 + 1) <= budget && nt <= 48 {
        // Fast zero-allocation pairwise scan for small meshes (boxes, low-seg cylinders, etc.),
        // skipping TriBvh heap construction; falls through on overlap for exact witness order.
        let mut found = false;
        'small_si: for i in 0..nt {
            let ti = &tris[i];
            let vi = tri_v[i];
            for j in (i + 1)..nt {
                let tj = &tris[j];
                if ti.aabb.overlaps(&tj.aabb, aabb_eps)
                    && si_pair_overlaps(vi, ti, tri_v[j], tj)
                {
                    found = true;
                    break 'small_si;
                }
            }
        }
        if !found {
            return (OverlapCheck::Clear, None);
        }
    }
    let bvh = TriBvh::build_si(tris);
    let base_work = (nt as u64).saturating_mul(2);
    if queries == nt && budget >= base_work {
        // Dual-tree self-overlap visits every overlapping unordered leaf-triangle pair once
        // without per-triangle root descents or scratch `hits` copying. In the scalar loop, each
        // triangle `i` pays `+1` for its query plus `1` for its own self-hit (`2 * nt`), and each
        // overlapping unordered pair `(i, j)` contributes at most `2` hits (`i` sees `j` and `j`
        // sees `i`), so `work_scalar <= 2 * pairs + 2 * nt`. Staying within
        // `pair_budget = (budget - 2 * nt) / 2` therefore guarantees the exact scalar loop would
        // stay within `budget`. On overlap with `need_witness`, or on budget exhaustion, fall
        // through to the exact index-ordered loop below for bit-identical witness & budget checks.
        let pair_budget = if (nt as u64).saturating_mul(nt as u64 + 1) <= budget {
            // Worst-case quadratic work cannot exceed `budget`, so disable atomic work accounting.
            u64::MAX
        } else {
            (budget - base_work) / 2
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (found_overlap, budget_hit, _) = if nt >= 512 {
            bvh.bvh
                .for_each_self_overlap_parallel_budgeted(aabb_eps, pair_budget, |i, j| {
                    let (i, j) = if i < j {
                        (i as usize, j as usize)
                    } else {
                        (j as usize, i as usize)
                    };
                    !si_pair_overlaps(tri_v[i], &tris[i], tri_v[j], &tris[j])
                })
        } else {
            bvh.bvh
                .for_each_self_overlap_budgeted(aabb_eps, pair_budget, |i, j| {
                    let (i, j) = if i < j {
                        (i as usize, j as usize)
                    } else {
                        (j as usize, i as usize)
                    };
                    !si_pair_overlaps(tri_v[i], &tris[i], tri_v[j], &tris[j])
                })
        };
        #[cfg(target_arch = "wasm32")]
        let (found_overlap, budget_hit, _) =
            bvh.bvh
                .for_each_self_overlap_budgeted(aabb_eps, pair_budget, |i, j| {
                    let (i, j) = if i < j {
                        (i as usize, j as usize)
                    } else {
                        (j as usize, i as usize)
                    };
                    !si_pair_overlaps(tri_v[i], &tris[i], tri_v[j], &tris[j])
                });
        if !budget_hit {
            if !found_overlap {
                return (OverlapCheck::Clear, None);
            }
            if !need_witness {
                return (OverlapCheck::Overlap, None);
            }
        }
    }
    hits.clear();
    if hits.capacity() < 32 {
        hits.reserve(32);
    }

    for i in 0..queries {
        let vi = tri_v[i];
        let ti = &tris[i];
        bvh.query_aabb(&ti.aabb, aabb_eps, hits);
        work = work.saturating_add(hits.len() as u64 + 1);
        if work > budget {
            return (OverlapCheck::Unverified, None);
        }
        for &j_u32 in hits.iter() {
            let j = j_u32 as usize;
            if j <= i {
                continue;
            }
            let vj = tri_v[j];
            if si_pair_overlaps(vi, ti, vj, &tris[j]) {
                let witness = (mesh.verts[vi[0]]
                    + mesh.verts[vi[1]]
                    + mesh.verts[vi[2]]
                    + mesh.verts[vj[0]]
                    + mesh.verts[vj[1]]
                    + mesh.verts[vj[2]])
                    * (1.0 / 6.0);
                return (OverlapCheck::Overlap, Some(witness));
            }
        }
    }
    (OverlapCheck::Clear, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_triangle_preserves_miss_and_graze_boundaries() {
        // For this unit triangle, x and y are the barycentric coordinates
        // and the distance along the ray is exactly t.
        let cast = |u, v, t: f64| {
            ray_tri_intersect(Vec3::new(u, v, -t), Vec3::Z, Vec3::ZERO, Vec3::X, Vec3::Y)
        };
        let eps = 1e-6_f64;
        let above = f64::from_bits(eps.to_bits() + 1);
        let below = f64::from_bits(eps.to_bits() - 1);
        for axis in 0..3 {
            let probe = |value| {
                let mut coords = [0.25; 3];
                coords[axis] = value;
                cast(coords[0], coords[1], coords[2])
            };
            assert!(matches!(probe(-above), RayHit::Miss));
            assert!(matches!(probe(-eps), RayHit::Graze));
            assert!(matches!(probe(below), RayHit::Graze));
            assert!(matches!(probe(eps), RayHit::Hit));
        }
        let edge = |sum: f64| cast(0.25, sum - 0.25, 1.0);
        let next = |x: f64| f64::from_bits(x.to_bits() + 1);
        assert!(matches!(edge(1.0 - eps), RayHit::Hit));
        assert!(matches!(edge(next(1.0 - eps)), RayHit::Graze));
        assert!(matches!(edge(1.0 + eps), RayHit::Graze));
        assert!(matches!(edge(next(1.0 + eps)), RayHit::Miss));

        // A miss on one axis takes precedence over grazing another.
        assert!(matches!(cast(0.25, 0.0, -above), RayHit::Miss));
        assert!(matches!(cast(0.25, -above, 0.0), RayHit::Miss));
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[test]
    fn paired_ray_bounds_match_scalar_at_slab_boundaries() {
        let origin = Vec3::new(-1.0, 2.0, 0.5);
        let eps = Vec3::splat(1e-4);
        let unit = Vec3::splat(1.0);
        // The first two boxes touch and just miss a diagonal ray, respectively.
        let boxes = [
            Aabb {
                min: Vec3::X,
                max: unit,
            },
            Aabb {
                min: Vec3::X,
                max: Vec3::new(1.0, 1.0 - f64::EPSILON, 1.0),
            },
            Aabb {
                min: -unit,
                max: Vec3::splat(-0.0),
            },
            Aabb {
                min: -unit,
                max: -Vec3::splat(f64::MIN_POSITIVE),
            },
            Aabb {
                min: origin,
                max: origin + eps,
            },
            Aabb {
                min: origin + Vec3::Z,
                max: origin + unit,
            },
        ];
        for (lo, hi) in [(Vec3::ZERO, Vec3::ZERO), (origin + eps, origin - eps)] {
            for inv in [unit, INSIDE_RAYS[0].1, INSIDE_RAYS[1].1] {
                for a in &boxes {
                    for b in &boxes {
                        let hit = |bb| u8::from(ray_hits_aabb_preshifted(lo, hi, inv, bb));
                        assert_eq!(ray_pair_mask(lo, hi, inv, a, b), hit(a) | (hit(b) << 1));
                    }
                }
            }
        }
    }

    #[test]
    fn partial_parity_retries_grazing_rays_before_requesting_the_full_solid() {
        let bounds = Aabb { min: Vec3::splat(-1.0), max: Vec3::splat(1.0) };
        let [(first, _), (second, _)] = INSIDE_RAYS;
        let dx = Vec3::X * 0.05;
        let dy = Vec3::Y * 0.05;
        let corner = |p| Tri::from_verts(p, p + dx, p + dy).expect("nondegenerate corner");
        let face = Tri::from_verts(second - dx - dy, second + dx, second + dy)
            .expect("nondegenerate face");

        // The first ray meets a vertex. The second hits the interior of a face.
        let tris = [corner(first), face];
        let patch = TriBvh::build(&tris).into_partial(bounds);
        assert!(patch.point_inside(&tris, Vec3::ZERO));
        assert!(!patch.needed_fallback.load(std::sync::atomic::Ordering::Relaxed));

        // Both rays meet vertices. A partial tree cannot decide the winding number.
        let tris = [corner(first), corner(second)];
        let patch = TriBvh::build(&tris).into_partial(bounds);
        assert!(!patch.point_inside(&tris, Vec3::ZERO));
        assert!(patch.needed_fallback.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn triangle_projections_match_scalar_dot_bits() {
        let v = [
            Vec3::new(1.0 + f64::EPSILON, -1.0, PLANE_EPS),
            Vec3::new(-1.0e120, 1.0e120, -PLANE_EPS),
            Vec3::new(-0.0, 0.0, -0.0),
        ];
        for axis in [Vec3::Z, -Vec3::X, Vec3::new(1.0 - f64::EPSILON, 1.0, 0.3)] {
            for vertices in [v, [v[2], v[0], v[1]], [v[1], v[2], v[0]]] {
                let expected = vertices.map(|p| axis.dot(p).to_bits());
                assert_eq!(project_vertices(&vertices, axis).map(f64::to_bits), expected);
            }
        }
    }

    #[test]
    fn cylinder_fans_skip_only_queries_that_cannot_change_the_verdict() {
        let mesh = crate::primitives::make_cylinder(0.5, 1.0, 128, 1).triangulated();
        let indices: Vec<_> = mesh
            .faces
            .iter()
            .map(|f| [f.verts[0], f.verts[1], f.verts[2]])
            .collect();
        let mut tris: Vec<_> = indices
            .iter()
            .map(|ids| {
                let [a, b, c] = ids.map(|i| mesh.verts[i]);
                Tri::from_verts_rel(a, b, c).unwrap()
            })
            .collect();
        assert_eq!(si_query_count(&tris, &indices, u64::MAX), 256);
        assert_eq!(si_query_count(&tris, &indices, 1000), tris.len());
        // The two caps still share no indices when their bounds overlap.
        // The earlier one must now be tested against the later one.
        tris[256].aabb.max.z = 0.5;
        assert_eq!(si_query_count(&tris, &indices, u64::MAX), 382);
    }

    #[test]
    fn earlier_faces_can_still_intersect_a_trailing_fan() {
        let mut mesh = crate::primitives::make_cylinder(0.5, 1.0, 32, 1);
        let a = mesh.verts.len();
        mesh.verts.extend([
            Vec3::new(0.08, 0.11, 0.25),
            Vec3::new(0.08, 0.11, 0.75),
            Vec3::new(0.3, 0.19, 0.75),
        ]);
        mesh.faces
            .insert(0, Face::new(SmallVec::from_slice(&[a, a + 1, a + 2]), 0, 0));
        let hit = self_intersection_pass(&mesh, None, u64::MAX, true);
        assert_eq!(hit.0, OverlapCheck::Overlap);
        assert!(hit.1.is_some());
        assert_eq!(hit, self_intersection_pass(&mesh, None, 500, true));
        assert_eq!(
            self_intersection_pass(&mesh, None, u64::MAX, false).0,
            OverlapCheck::Overlap
        );
    }

    #[test]
    fn si_bounds_include_the_padding_on_every_axis() {
        let origin = Aabb { min: Vec3::ZERO, max: Vec3::ZERO };
        let outside = f64::from_bits(SI_PAIR_PAD.to_bits() + 1);
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for sign in [-1.0, 1.0] {
                for (gap, expected) in [(SI_PAIR_PAD, true), (outside, false)] {
                    let p = axis * (sign * gap);
                    let point = Aabb { min: p, max: p };
                    assert_eq!(si_bounds_overlap(&point, &origin), expected);
                    assert_eq!(si_bounds_overlap(&origin, &point), expected);
                }
            }
        }
    }

    #[test]
    fn disjoint_triangles_in_a_shared_leaf_still_count_toward_the_budget() {
        let mut mesh = PolyMesh::new();
        for i in 0..5 {
            let p = Vec3::X * (3.0 * f64::from(i));
            let a = mesh.verts.len();
            mesh.verts.extend([p, p + Vec3::X, p + Vec3::Y]);
            mesh.faces.push(Face::new(SmallVec::from_slice(&[a, a + 1, a + 2]), 0, 0));
        }
        // Five queries, five self hits and two hits from the two-triangle leaf.
        assert_eq!(self_intersection_pass(&mesh, None, 11, true), (OverlapCheck::Unverified, None));
        assert_eq!(self_intersection_pass(&mesh, None, 12, true), (OverlapCheck::Clear, None));
    }

    #[test]
    fn coincident_indices_preserve_exact_positions_even_on_hash_collisions() {
        // A single triangle forces all three corners into the same slot.
        let verts = [Vec3::X, Vec3::X, Vec3::X + Vec3::Y * 1e-9];
        let mut indices = [[0, 1, 2]];
        reuse_coincident_indices(&verts, &mut indices);
        assert_eq!(indices, [[0, 0, 2]]);
    }

    #[test]
    fn face_signatures_rotate_triangles_only_and_keep_the_first_minimum() {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::ZERO];
        for indices in [
            vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1], vec![0, 2, 1],
            vec![0, 1, 2, 3], vec![1, 2, 3, 0],
            vec![0, 1, 4], vec![4, 0, 1], vec![1, 4, 0],
        ] {
            mesh.faces.push(Face::new(indices, 0, 0));
        }
        let sig = |fi| face_geom_signature(&mesh, fi);
        assert_eq!(sig(0), sig(1));
        assert_eq!(sig(0), sig(2));
        assert_ne!(sig(0), sig(3));
        assert_ne!(sig(4), sig(5));
        // Equal coordinates at two corners must retain the original tie break.
        assert_ne!(sig(6), sig(7));
        assert_eq!(sig(7), sig(8));
    }

    #[test]
    fn incremental_certification_checks_the_full_extent_of_new_faces() {
        let mut prev = PolyMesh::new();
        prev.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y];
        prev.faces.push(Face::new(vec![0, 1, 2], 0, 0));
        let mut mesh = prev.clone();
        let far = Vec3::X * 100.0;
        mesh.verts.extend([
            far, far + Vec3::X, far + Vec3::Y,
            Vec3::new(0.25, 0.25, -0.5),
            Vec3::new(0.25, 0.25, 0.5),
            Vec3::new(0.75, 0.25, 0.0),
        ]);
        mesh.faces.push(Face::new(vec![3, 4, 5], 0, 0));
        let prov = Provenance { kept_prefix: 1, ..Provenance::default() };
        assert_eq!(certify_from_operand(&prev, true, &mesh, &prov), SiVerdict::Clear);
        mesh.faces.push(Face::new(vec![6, 7, 8], 0, 0));
        assert_eq!(certify_from_operand(&prev, true, &mesh, &prov), SiVerdict::Overlap);
        mesh.faces.swap(1, 2);
        assert_eq!(certify_from_operand(&prev, true, &mesh, &prov), SiVerdict::Overlap);
    }

    #[test]
    fn incremental_certification_checks_crossings_across_mask_words() {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::ZERO, Vec3::X, Vec3::Y,
            Vec3::new(0.25, 0.25, -0.5),
            Vec3::new(0.25, 0.25, 0.5),
            Vec3::new(0.75, 0.25, 0.0),
            Vec3::Z, Vec3::X + Vec3::Z, Vec3::Y + Vec3::Z,
        ];
        let face = |a| Face::new(vec![a, a + 1, a + 2], 0, 0);
        let empty = PolyMesh::new();
        let mut prev = mesh.clone();
        prev.faces.push(face(0));
        // Place the only crossing pair across word boundaries. Check both
        // new-new and old-new ordering, including a verbatim prefix.
        for (i, j) in [
            (0, 63),
            (63, 64),
            (64, 128),
            (0, 255),
            (0, 256),
            (255, 256),
            (0, SI_CERTIFY_SMALL_FACES - 1),
        ] {
            mesh.faces = vec![face(6); j + 1];
            mesh.faces[i] = face(0);
            let prove = |prev: &PolyMesh, res: &PolyMesh, kept_prefix| {
                let prov = Provenance { kept_prefix, ..Provenance::default() };
                certify_from_operand(prev, true, res, &prov)
            };
            assert_eq!(prove(&empty, &mesh, 0), SiVerdict::Clear);
            mesh.faces[j] = face(3);
            assert_eq!(prove(&empty, &mesh, 0), SiVerdict::Overlap);
            assert_eq!(prove(&prev, &mesh, 0), SiVerdict::Overlap);
            if i == 0 {
                assert_eq!(prove(&prev, &mesh, 1), SiVerdict::Overlap);
            }
        }
    }

    #[test]
    fn incidence_masks_only_remove_the_shared_triangle_bits() {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::new(0.25, 0.25, -0.5),
            Vec3::new(0.25, 0.25, 0.5),
            Vec3::new(0.75, 0.25, 0.0),
        ];
        let frame = SiFrame { shift: Vec3::ZERO, inv_scale: 1.0 };
        let crossing = frame.triangle([mesh.verts[3], mesh.verts[4], mesh.verts[5]]).unwrap();
        // Keep the geometry crossing while varying only the index sets. The
        // prefix triangle queries every word, including the partial last one.
        for n in [65, 256, 257] {
            mesh.faces = vec![Face::new(vec![3, 4, 5], 0, 0); n + 1];
            mesh.faces[0] = Face::new(vec![0, 1, 2], 0, 0);
            let tris = vec![crossing; n];
            let flags = vec![true; n];
            let clear = |ids: &[[u32; 3]]| {
                small_si_clear(&tris, ids, &mesh, 1, &flags, frame, Vec3::ZERO)
            };
            for shared in 0u32..3 {
                for corner in 0..3 {
                    let mut ids = vec![[3u32, 4, 5]; n];
                    for row in &mut ids {
                        row[corner] = shared;
                    }
                    assert!(clear(&ids));
                    ids[n - 1] = [3, 4, 5];
                    assert!(!clear(&ids));
                }
            }
        }
    }

    #[test]
    fn self_intersection_skips_shared_indices_in_every_corner_pair() {
        // Keep the geometry crossing so only the index check can reject the pair.
        let a = Tri::from_verts(Vec3::ZERO, Vec3::X, Vec3::Y).unwrap();
        let b = Tri::from_verts(
            Vec3::new(0.25, 0.25, -0.5),
            Vec3::new(0.25, 0.25, 0.5),
            Vec3::new(0.75, 0.25, 0.0),
        )
        .unwrap();
        let vi = [0, 1, 2];
        assert!(si_pair_overlaps(vi, &a, [3, 4, 5], &b));
        let vi32 = [0u32, 1, 2];
        assert!(si_pair_overlaps_u32(vi32, &a, [3, 4, 5], &b));
        for shared in vi {
            for corner in 0..3 {
                let mut vj = [3, 4, 5];
                vj[corner] = shared;
                assert!(!si_pair_overlaps(vi, &a, vj, &b));
                let vj32 = [vj[0] as u32, vj[1] as u32, vj[2] as u32];
                assert!(!si_pair_overlaps_u32(vi32, &a, vj32, &b));
            }
        }
    }

    #[test]
    fn self_intersection_excludes_unwelded_neighbors_at_the_position_tolerance() {
        let a = Tri::from_verts(Vec3::ZERO, Vec3::X, Vec3::Y).unwrap();
        let tol = 1e-5_f64;
        for (offset, expected) in [
            (0.0, false),
            (tol, false),
            (f64::from_bits(tol.to_bits() + 1), true),
        ] {
            let b = Tri::from_verts(
                Vec3::X * offset,
                Vec3::new(0.6, 0.1, 0.0),
                Vec3::new(0.1, 0.6, 0.0),
            )
            .unwrap();
            // The area overlaps even when a vertex makes this pair adjacent.
            assert!(tris_overlap_3d(&a, &b, false));
            for (p, q) in [(&a, &b), (&b, &a)] {
                assert_eq!(si_pair_overlaps([0, 1, 2], p, [3, 4, 5], q), expected);
            }
        }
    }

    #[test]
    fn triangle_overlap_distinguishes_a_small_gap_from_a_crossing() {
        let a = Tri::from_verts(Vec3::ZERO, Vec3::X, Vec3::Y).unwrap();
        let gap = Vec3::Z * (PLANE_EPS * 0.5);
        let parallel = Tri::from_verts(gap, Vec3::X + gap, Vec3::Y + gap).unwrap();
        let crossing = Tri::from_verts(
            Vec3::new(0.25, 0.25, -0.5),
            Vec3::new(0.25, 0.25, 0.5),
            Vec3::new(0.75, 0.25, 0.0),
        )
        .unwrap();
        for distinct in [false, true] {
            assert!(!tris_overlap_3d(&a, &parallel, distinct));
            assert!(tris_overlap_3d(&a, &crossing, distinct));
        }
        assert!(si_pair_overlaps([0, 1, 2], &a, [3, 4, 5], &crossing));
    }

    #[test]
    fn plane_separation_preserves_strict_comparisons_for_nonfinite_distances() {
        for side in [-1.0, 1.0] {
            for i in 0..3 {
                let mut d = [side; 3];
                d[i] = side * f64::INFINITY;
                assert!(separated_by_plane(d));
                d[i] = -d[i];
                assert!(!separated_by_plane(d));
                d[i] = f64::NAN.copysign(side);
                assert!(!separated_by_plane(d));
            }
        }
    }

    #[test]
    fn plane_crossings_match_general_scan_at_tolerance_and_ties() {
        let outside = f64::from_bits(PLANE_EPS.to_bits() + 1);
        let samples = [-2.0, -outside, -PLANE_EPS, -0.0, 0.0, PLANE_EPS, outside, 3.0];
        for a in samples {
            for b in samples {
                for c in samples {
                    let d = [a, b, c];
                    let separated = d.iter().all(|&x| x > PLANE_EPS)
                        || d.iter().all(|&x| x < -PLANE_EPS);
                    assert_eq!(separated_by_plane(d), separated);
                    for pv in [
                        [2.5, -1.0, 0.3],
                        [-1.0, 3.0, 2.0],
                        [4.0; 3],
                        [-0.0, 0.0, -0.0],
                        // Overflow on just one crossing must still run the general scan.
                        [f64::MAX, -f64::MAX, 0.0],
                        [0.0, f64::MAX, -f64::MAX],
                        [-f64::MAX, 0.0, f64::MAX],
                    ] {
                        let bits = |(x, i, y, j): (f64, u8, f64, u8)| (x.to_bits(), i, y.to_bits(), j);
                        let extent = if separated { None } else { plane_meet_extent(d, pv) };
                        assert_eq!(
                            extent.map(bits),
                            plane_meet_extent_general(d, pv).map(bits),
                            "d={d:?}, pv={pv:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn arrangement_distinguishes_disjoint_touching_short_and_overlapping_intervals() {
        let a = Tri::from_verts(Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0).unwrap();
        // At y = 0.5 the first triangle covers x in [0, 1.5]. The second
        // crosses z = 0 at x in [start, start + 1], with no vertex on the plane.
        let mut segs = Vec::new();
        let mut coplanar = Vec::new();
        for start in [2.0, 1.5, 1.5 - ARR_MERGE * 0.25, 1.0] {
            let b = Tri::from_verts(
                Vec3::new(start - 0.5, 0.5, -1.0),
                Vec3::new(start + 1.5, 0.5, -1.0),
                Vec3::new(start + 0.5, 0.5, 1.0),
            )
            .unwrap();
            let ok = arrangement_segments(&a, &[0], &[b], &mut segs, &mut coplanar);
            assert!(coplanar.is_empty());
            assert_eq!(ok, start >= 1.5 || start == 1.0);
            if start == 1.0 {
                assert_eq!(segs, [(Vec3::new(1.0, 0.5, 0.0), Vec3::new(1.5, 0.5, 0.0))]);
            } else if ok {
                assert!(segs.is_empty());
            }
        }
    }

    #[test]
    fn arrangement_welds_to_the_first_endpoint_within_tolerance() {
        let t = Tri::from_verts(Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0).unwrap();
        let mut scratch = crate::cdt::CdtScratch::with_capacity(8, 8);
        let a = Vec3::X * 0.5;
        let b = Vec3::X * (0.5 + 1.5 * ARR_MERGE);
        // Both endpoints are within tolerance of p, but b is closer.
        let p = Vec3::X * (0.5 + 0.9 * ARR_MERGE);
        for endpoints in [[a, b], [b, a]] {
            assert!(arrangement_cdt(&t, &[(p, Vec3::Y)], &endpoints, &mut scratch));
            let start = scratch.seg_idx[0] as usize;
            assert_eq!(scratch.pts3[start], endpoints[0]);
        }
    }

    #[test]
    fn edge_grading_preserves_the_split_threshold_and_clears_old_points() {
        let t = Tri::from_verts(Vec3::ZERO, Vec3::X * 3.0, Vec3::Y * 4.0).unwrap();
        let mut points = SmallVec::new();
        let below = f64::from_bits(5.0_f64.to_bits() - 1);
        long_edge_points(&t, below, &t.aabb, &NO_FROZEN, &mut points);
        assert_eq!(points.as_slice(), &[Vec3::new(1.5, 2.0, 0.0)]);
        long_edge_points(&t, 5.0, &t.aabb, &NO_FROZEN, &mut points);
        assert!(points.is_empty());
    }

    #[test]
    fn arrangement_rechecks_interior_degree_after_boundary_only_cuts() {
        let t = Tri::from_verts(Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0).unwrap();
        let mut scratch = crate::cdt::CdtScratch::with_capacity(8, 8);
        let mid = Vec3::new(0.5, 0.5, 0.0);
        let spokes = [(Vec3::X, mid), (mid, Vec3::Y), (mid, Vec3::new(1.0, 1.0, 0.0))];
        // Two spokes form a through cut. A third makes the interior degree odd.
        assert!(arrangement_cdt(&t, &spokes[..2], &[], &mut scratch));
        assert!(arrangement_cdt(&t, &[(Vec3::X, Vec3::Y)], &[], &mut scratch));
        assert!(!arrangement_cdt(&t, &spokes, &[], &mut scratch));
        assert!(arrangement_cdt(&t, &spokes[..2], &[], &mut scratch));
    }

    #[test]
    fn arrangement_uses_first_largest_triangle_per_region() {
        let t = Tri::from_verts(Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0).unwrap();
        let mut scratch = crate::cdt::CdtScratch::with_capacity(8, 8);
        let cut = [(Vec3::X, Vec3::Y)];
        let extra = Vec3::new(1.0, 1.0, 0.0);
        // The midpoint splits the larger region into three equal-area triangles.
        for steiner in [&[extra][..], &[], &[extra]] {
            assert!(arrangement_cdt(&t, &cut, steiner, &mut scratch));
            assert_eq!(scratch.rep.len(), 2);
            for (region, &rep) in scratch.rep.iter().enumerate() {
                let mut expected = (0.0, 0);
                for (ti, &label) in scratch.label.iter().enumerate() {
                    let area = scratch.cdt.area2(ti);
                    if label as usize == region && area > expected.0 {
                        expected = (area, ti);
                    }
                }
                assert_eq!(rep, expected);
            }
            if !steiner.is_empty() {
                assert_eq!(scratch.cdt.t.len(), 4);
                assert!(scratch.rep.iter().all(|&(area, _)| area == 1.0));
            }
            assert!(arrangement_cdt(&t, &[], &[extra], &mut scratch));
            assert!(scratch.rep.is_empty());
        }
    }

    #[test]
    fn arrangement_preserves_boundary_order_after_a_failed_split() {
        let t = Tri {
            v: [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0],
            normal: Vec3::Z,
            w: 0.0,
            aabb: Aabb { min: Vec3::ZERO, max: Vec3::new(2.0, 2.0, 0.0) },
        };
        let mut scratch = crate::cdt::CdtScratch::with_capacity(4, 4);
        let mid = Vec3::new(0.5, 0.5, 0.0);
        let extra = Vec3::new(1.0, 1.0, 0.0);
        let segs = [(mid, Vec3::X), (Vec3::Y, mid)];
        // An interior endpoint is dangling until both segments are present.
        assert!(!arrangement_cdt(&t, &segs[..1], &[], &mut scratch));
        assert!(arrangement_cdt(&t, &segs, &[extra], &mut scratch));
        assert_eq!(&scratch.pts3[3..], &[extra, Vec3::X, Vec3::Y, mid]);
        assert_eq!(scratch.compute_regions(), 2);
        assert!(arrangement_cdt(&t, &[], &[extra], &mut scratch));
        assert_eq!(&scratch.pts3[3..], &[extra]);
        assert_eq!(scratch.compute_regions(), 1);
    }

    #[test]
    fn coplanar_collapse_preserves_face_order_across_inline_capacity() {
        for degree in [12, 13, 32] {
            let mut mesh = PolyMesh::new();
            mesh.verts.push(Vec3::ZERO);
            for i in 0..degree {
                let angle = 2.0 * PI * i as f64 / degree as f64;
                mesh.verts.push(Vec3::new(angle.cos(), angle.sin(), 0.0));
                let ids = vec![0, i + 1, (i + 1) % degree + 1];
                mesh.faces.push(Face::new(ids, 1, i as u32));
            }
            // Only the center and the first rim vertex can participate.
            let mut keys: Vec<_> = mesh.verts[2..].iter().copied().map(Frozen::key).collect();
            keys.sort_unstable();
            let frozen = Frozen::new(keys, Vec::new());
            assert!(simplify_coplanar_mesh(&mut mesh, &frozen));
            assert_eq!(mesh.verts.len(), degree);
            assert_eq!(mesh.faces.len(), degree - 2);
            for (i, f) in mesh.faces.iter().enumerate() {
                assert_eq!(f.verts.as_slice(), &[0, i + 1, i + 2]);
                assert_eq!(f.lineage, 1);
                assert_eq!(f.op_id, (i + 1) as u32);
            }
        }
    }

    #[test]
    fn assembly_restores_inline_and_spilled_tags_in_order() {
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        let faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
        let table = [0, 1, 2, 5].map(|len| {
            let tags = (0..len).map(|i| Tag::from(format!("tag-{i}"))).collect();
            (tags, 100 + len)
        });
        let tris = faces.iter().enumerate().map(|(i, ids)| OutTri {
            v: ids.map(|j| points[j]),
            tag_idx: if i == 2 { COLOR_SRC_BIT } else { i as u32 },
            lineage: i as u64,
            mat_id: 0,
            surface: None,
        }).collect();
        let color = [0.25, 0.5, 0.75, 1.0];
        let src = ColorSrc {
            tag_idx: 2,
            tris: smallvec::smallvec![(faces[2].map(|j| points[j]), [color; 3])],
        };
        let (mesh, bad) = assemble_clean_mesh(tris, &table, &[src], 99, &NO_FROZEN);
        assert_eq!(bad, 0);
        assert_eq!(mesh.faces.len(), 4);
        for face in &mesh.faces {
            let (tags, op_id) = &table[face.lineage as usize];
            assert_eq!(&face.tags, tags);
            assert_eq!(face.op_id, *op_id);
            if face.lineage == 2 {
                assert_eq!(face.colors, [color; 3]);
            } else {
                assert!(face.colors.is_empty());
            }
        }
    }

    #[test]
    fn failed_assembly_simplification_restores_geometry_and_provenance() {
        // The center of each square can collapse, but its open boundary
        // forces the assembled mesh to roll back after compaction.
        let mut mesh = PolyMesh::new();
        for i in 0..7 {
            let p = Vec3::X * (2 * i) as f64;
            let start = mesh.verts.len();
            mesh.verts.extend([
                p, p + Vec3::X, p + Vec3::X + Vec3::Y, p + Vec3::Y,
                p + (Vec3::X + Vec3::Y) * 0.5,
            ]);
            for k in 0..4 {
                let ids = vec![start + k, start + (k + 1) % 4, start + 4];
                let mut f = Face::new(ids, i as u64, COLOR_SRC_BIT | i);
                f.mat_id = i as u16;
                f.surface = Some(SurfaceRef::new(i, i % 2 == 0));
                mesh.faces.push(f);
            }
        }
        let mut reduced = mesh.clone();
        assert!(simplify_coplanar_mesh(&mut reduced, &NO_FROZEN));
        assert!(reduced.verts.len() < mesh.verts.len());
        assert!(count_bad_or_unoriented_edges(&reduced, &NO_FROZEN) > 0);
        let before = serde_json::to_vec(&mesh).unwrap();
        simplify_assembled_mesh(&mut mesh, &NO_FROZEN, false, None, &[]);
        assert_eq!(serde_json::to_vec(&mesh).unwrap(), before);
    }

    #[test]
    fn cached_edges_match_full_winding_check() {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z];
        for ids in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
            mesh.faces.push(Face::new(ids.to_vec(), 1, 0));
        }
        let check = |m: &PolyMesh, fz: &Frozen, bad| {
            let edges = triangle_edges(m);
            assert_eq!(has_bad_edges(m, fz, Some(&edges)), bad);
            assert_eq!(has_bad_edges(m, fz, None), bad);
        };
        check(&mesh, &NO_FROZEN, false);
        mesh.faces[0].verts.swap(1, 2);
        check(&mesh, &NO_FROZEN, true);
        mesh.faces[0].verts.swap(1, 2);
        mesh.faces.push(mesh.faces[0].clone());
        check(&mesh, &NO_FROZEN, true);
        mesh.faces.pop();
        mesh.faces.pop();
        check(&mesh, &NO_FROZEN, true);
        let mut keys: Vec<_> = mesh.verts[1..].iter().copied().map(Frozen::key).collect();
        keys.sort_unstable();
        let edges = vec![(keys[0], keys[1]), (keys[0], keys[2]), (keys[1], keys[2])];
        check(&mesh, &Frozen::new(keys, edges), false);
    }

    #[test]
    fn triangle_entry_preserves_source_and_winding_for_all_permutations() {
        let [a, b, c] = [0, 17, u32::MAX as usize];
        let key = [0, 17, u32::MAX];
        for [u, v, w] in [[a, b, c], [b, c, a], [c, a, b]] {
            assert_eq!(triangle_entry(u, v, w, 23), (key, 47));
            assert_eq!(triangle_entry(u, w, v, 23), (key, 46));
        }
    }

    #[test]
    fn assembly_compacts_before_cancellation_and_keeps_first_source() {
        let tri = |v, tag_idx: u32| OutTri {
            v,
            tag_idx,
            lineage: u64::from(tag_idx) + 100,
            mat_id: tag_idx as u16 + 10,
            surface: Some(SurfaceRef {
                id: tag_idx,
                same_sense: true,
            }),
        };
        let [a, b, c] = [Vec3::ZERO, Vec3::Y, Vec3::X];
        let d = c * 2.0;
        let tris = [
            tri([-c, -c + c * 1e-8, b - c], 1), // Collapses in the weld.
            tri([a, b, c], 2),
            tri([c * 1e-8, c, b], 3),
            tri([a, c, b], 4),
            tri([d, d + b, d + c], 5),
            tri([d, d + c, d + b], 6),
        ];
        let m = assemble_triangles(&tris);
        assert_eq!(m.verts, [a, b, c, d, d + b, d + c]);
        assert_eq!(m.faces.len(), 1);
        let face = &m.faces[0];
        assert_eq!(face.verts.as_slice(), &[0, 2, 1]);
        assert_eq!((face.op_id, face.lineage, face.mat_id), (2, 102, 12));
        assert_eq!(face.surface, tris[1].surface);
    }

    #[test]
    fn assembly_accepts_three_distinct_positions_per_triangle() {
        let tris: Vec<_> = (0..32)
            .map(|i| {
                let p = Vec3::Z * f64::from(i);
                OutTri {
                    v: [p, p + Vec3::X, p + Vec3::Y],
                    tag_idx: 0,
                    lineage: 0,
                    mat_id: 0,
                    surface: None,
                }
            })
            .collect();
        let m = assemble_triangles(&tris);
        assert_eq!(m.verts.len(), 96);
        assert_eq!(m.faces.len(), 32);
    }

    #[test]
    fn directed_corner_keeps_full_index_and_sort_order() {
        for h in [0, 1, u32::MAX / 2, u32::MAX - 1, u32::MAX] {
            let forward = DirectedCorner::new(h, 3, 7);
            let reverse = DirectedCorner::new(h, 7, 3);
            assert_eq!(forward.index(), h);
            assert_eq!(reverse.index(), h);
            assert!(forward.forward());
            assert!(!reverse.forward());
            if h < u32::MAX {
                assert!(forward < DirectedCorner::new(h + 1, 7, 3));
            }
        }
    }

    #[test]
    fn triangle_edges_keep_corner_order_for_repeated_and_reversed_edges() {
        let mut mesh = PolyMesh::new();
        mesh.verts.resize(32, Vec3::ZERO);
        for i in 0..96 {
            let v = 2 + i * 17 % 30;
            let ids = if i % 2 == 0 { [1, 0, v] } else { [0, 1, v] };
            mesh.faces.push(Face::new(SmallVec::from_slice(&ids), 0, 0));
        }
        // Skipped and degenerate faces must not renumber later corners.
        mesh.faces[3].verts.push(5);
        mesh.faces[7].verts[0] = 1;
        mesh.faces[9].verts[0] = usize::MAX;
        for nv in [32, 512] {
            mesh.verts.resize(nv, Vec3::ZERO);
            let mut expected = collect_triangle_edges(&mesh, |_, _| {});
            expected.sort_unstable();
            assert_eq!(triangle_edges(&mesh), expected);
        }
    }

    #[test]
    fn triangle_sort_reuses_scratch_across_sizes_without_stale_edges() {
        let mut mesh = PolyMesh::new();
        mesh.verts.resize(48, Vec3::ZERO);
        let mut saved = None;
        let outlier = MAX_CACHED_CORNERS / 3 + 10;
        for nf in [192, 96, outlier, 128, 320, 97] {
            mesh.faces.clear();
            for i in 0..nf {
                let ids = [i % 48, (i + 1) % 48, (i * 5 + nf) % 48];
                mesh.faces.push(Face::new(ids.to_vec(), 0, 0));
            }
            // Different numbers of emitted edges exercise both ends of the scratch slice.
            mesh.faces[0].verts[1] = usize::MAX;
            mesh.faces[1].verts.push(2);
            let mut expected = collect_triangle_edges(&mesh, |_, _| {});
            expected.sort_unstable();
            let edges = triangle_edges(&mesh);
            assert_eq!(edges, expected);
            let capacity =
                EDGE_SORT_SCRATCH.with_borrow(|s| (s.counts.capacity(), s.tmp.capacity()));
            if nf == 192 || nf == 320 {
                saved = Some(capacity);
            } else {
                assert_eq!(Some(capacity), saved);
            }
        }
    }

    #[test]
    fn triangle_fans_split_in_corner_order_and_keep_seam_vertices_shared() {
        let mut mesh = PolyMesh::new();
        mesh.verts = vec![Vec3::ZERO];
        for scale in [1.0, -1.0, 2.0] {
            let a = mesh.verts.len();
            let (b, c) = (a + 1, a + 2);
            mesh.verts.extend([Vec3::X * scale, Vec3::Y * scale, Vec3::Z * scale]);
            for ids in [[0, b, a], [0, a, c], [0, c, b], [a, b, c]] {
                mesh.faces.push(Face::new(ids.to_vec(), 0, 0));
            }
        }
        let mut closed = mesh.clone();
        let (bad, edges) = split_touching_solids(&mut closed, &NO_FROZEN);
        assert_eq!(bad, 0);
        assert!(edges.is_none());
        assert_eq!(&closed.verts[10..], &[Vec3::ZERO, Vec3::ZERO]);
        for (shell, expected) in closed.faces.chunks_exact(4).zip([0, 10, 11]) {
            assert!(shell[..3].iter().all(|f| f.verts[0] == expected));
        }

        // A missing face in the last fan blocks the shared vertex, even
        // though the closed fans appear first in the corner scan.
        let missing = mesh.faces.remove(8);
        let mut keys: Vec<_> = missing.verts.iter().map(|&v| Frozen::key(mesh.verts[v])).collect();
        keys.sort_unstable();
        let edges = vec![(keys[0], keys[1]), (keys[0], keys[2]), (keys[1], keys[2])];
        let expected = triangle_edges(&mesh);
        let (bad, cached) = split_touching_solids(&mut mesh, &Frozen::new(keys, edges));
        assert_eq!(bad, 0);
        assert_eq!(mesh.verts.len(), 10);
        assert_eq!(cached, Some(expected));
    }

    #[test]
    fn split_reuses_only_unchanged_triangle_edges() {
        let mut mesh = crate::primitives::make_box(2.0, 2.0, 1.0, 1);
        assert!(split_touching_solids(&mut mesh, &NO_FROZEN).1.is_none());
        let mut mesh = mesh.triangulated();
        let (bad, edges) = split_touching_solids(&mut mesh, &NO_FROZEN);
        assert_eq!(bad, 0);
        assert_eq!(edges.unwrap(), triangle_edges(&mesh));
        mesh.faces[0].verts.reverse();
        assert!(split_touching_solids(&mut mesh, &NO_FROZEN).1.is_none());
    }

    #[test]
    fn split_edge_counts_match_full_check_with_winding_and_seams() {
        let mut mesh = crate::primitives::make_box(2.0, 2.0, 1.0, 1);
        let check = |mesh: &mut PolyMesh, fz: &Frozen, expected| {
            let (bad, _) = split_touching_solids(mesh, fz);
            assert_eq!(bad, expected);
            assert_eq!(bad, count_bad_or_unoriented_edges(mesh, fz));
        };
        check(&mut mesh, &NO_FROZEN, 0);
        mesh.faces[0].verts.reverse();
        check(&mut mesh, &NO_FROZEN, 4);
        let missing = mesh.faces.remove(0);
        check(&mut mesh, &NO_FROZEN, 4);

        // A patch may leave a single half-edge on each designated seam.
        let [u, v] = [missing.verts[0], missing.verts[1]];
        let mut keys = vec![Frozen::key(mesh.verts[u]), Frozen::key(mesh.verts[v])];
        keys.sort_unstable();
        let edges = vec![(keys[0], keys[1])];
        check(&mut mesh, &Frozen::new(keys, edges), 3);
    }

    #[test]
    fn vertex_buckets_match_total_order_for_dense_and_sparse_records() {
        for n in [0usize, 1, 255, 256, 257, 4096] {
            for stride in [0, 1, 7, 1024] {
                let mut keys: Vec<_> = (0..n)
                    .rev()
                    .map(|i| ((i * 37 % 83) * stride, i % 11, i % 5))
                    .collect();
                let mut expected = keys.clone();
                expected.sort_unstable();
                sort_by_vertex(&mut keys, |key| key.0);
                assert_eq!(keys, expected, "n={n}, stride={stride}");
            }
        }
    }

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

    #[test]
    fn pinched_vertex_count_tris_matches_general_path() {
        let sphere = crate::primitives::make_sphere(1.0, 24, 16, 1);
        // `make_sphere` contains quads; the public helper dispatches to the general path.
        assert_eq!(pinched_vertex_count(&sphere, None), 0);
        // Triangulate to exercise the all-triangle intrusive-list fast path (including deg=24 poles).
        let mut tri_sphere = PolyMesh::new();
        tri_sphere.verts = sphere.verts.clone();
        for fi in 0..sphere.faces.len() {
            for tri in sphere.triangulate_face(fi) {
                tri_sphere.faces.push(Face::new(SmallVec::from_slice(&tri), 1, 1));
            }
        }
        assert_eq!(
            pinched_vertex_count_tris(&tri_sphere),
            pinched_vertex_count_faces(tri_sphere.faces.iter(), tri_sphere.faces.len(), None)
        );
        // Merge two tetrahedra at a single shared vertex (bowtie / pinched vertex).
        let mut bow = PolyMesh::new();
        bow.verts.extend([
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        ]);
        for tri in [
            [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
            [0, 4, 5], [0, 6, 4], [0, 5, 6], [4, 6, 5],
        ] {
            bow.faces.push(Face::new(SmallVec::from_slice(&tri), 1, 1));
        }
        assert_eq!(pinched_vertex_count_tris(&bow), 1);
        assert_eq!(
            pinched_vertex_count_tris(&bow),
            pinched_vertex_count_faces(bow.faces.iter(), bow.faces.len(), None)
        );
        // Duplicate `prev` in a 3-wedge fan must also register as pinched.
        let mut dup = PolyMesh::new();
        dup.verts.extend([Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z]);
        for tri in [[0, 1, 2], [0, 2, 1], [0, 3, 1]] {
            dup.faces.push(Face::new(SmallVec::from_slice(&tri), 1, 1));
        }
        assert_eq!(
            pinched_vertex_count_tris(&dup),
            pinched_vertex_count_faces(dup.faces.iter(), dup.faces.len(), None)
        );
        // Also check high-degree (>16) fan on the triangulated sphere pole.
        tri_sphere.faces.truncate(tri_sphere.faces.len() - 1);
        assert_eq!(
            pinched_vertex_count_tris(&tri_sphere),
            pinched_vertex_count_faces(tri_sphere.faces.iter(), tri_sphere.faces.len(), None)
        );
        // Immediately follow a larger `pinched_vertex_count_tris` call with masked
        // `pinched_vertex_count_faces` calls on a smaller mesh on the same thread to prove
        // TLS `PINCHED_SCRATCH.head` is cleaned back to `NONE` between calls.
        let mask_all = vec![true; bow.verts.len()];
        assert_eq!(
            pinched_vertex_count_faces(bow.faces.iter(), bow.faces.len(), Some(&mask_all)),
            1
        );
        let mut mask_no_pinch = vec![true; bow.verts.len()];
        mask_no_pinch[0] = false;
        assert_eq!(
            pinched_vertex_count_faces(bow.faces.iter(), bow.faces.len(), Some(&mask_no_pinch)),
            0
        );
    }

    #[test]
    fn emit_uncancelled_bucket_sort_matches_reference_order_and_cancellation() {
        let mut entries: Vec<TriangleEntry> = Vec::new();
        let mut src = 0u32;
        for a in 0u32..24 {
            let count = match a % 7 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 4,
                5 => 5,
                _ => 7,
            };
            for k in (0..count).rev() {
                let b = a + 1 + k;
                let c = a + 10 + (k ^ 1);
                entries.push(triangle_entry(a as usize, b as usize, c as usize, src));
                src += 1;
            }
            if a % 4 == 2 {
                entries.push(triangle_entry(
                    a as usize,
                    (a + 10 + 1) as usize,
                    (a + 1) as usize,
                    src,
                ));
                src += 1;
            }
            if a % 5 == 3 {
                entries.push(triangle_entry(
                    a as usize,
                    (a + 1) as usize,
                    (a + 10 + 1) as usize,
                    src,
                ));
                src += 1;
            }
        }
        assert!(entries.len() >= 64);

        let mut ref_entries = entries.clone();
        ref_entries.sort_unstable();
        let mut expected = Vec::new();
        let mut i = 0;
        while i < ref_entries.len() {
            let key = ref_entries[i].0;
            let rep = (ref_entries[i].1 >> 1) as usize;
            let mut cnt: i32 = if (ref_entries[i].1 & 1) != 0 { 1 } else { -1 };
            let mut j = i + 1;
            while j < ref_entries.len() && ref_entries[j].0 == key {
                cnt += if (ref_entries[j].1 & 1) != 0 { 1 } else { -1 };
                j += 1;
            }
            if cnt != 0 {
                let [a, b, c] = key.map(|v| v as usize);
                expected.push((rep, if cnt > 0 { [a, b, c] } else { [a, c, b] }));
            }
            i = j;
        }

        let mut got = Vec::new();
        emit_uncancelled(&mut entries, |rep, verts| got.push((rep, verts)));
        assert_eq!(got, expected);
    }

    #[test]
    fn simplify_coplanar_fast_skip_curved_shell() {
        let raw = crate::primitives::make_sphere(1.0, 16, 12, 1);
        let mut sphere = PolyMesh::new();
        sphere.verts = raw.verts.clone();
        for fi in 0..raw.faces.len() {
            for tri in raw.triangulate_face(fi) {
                sphere.faces.push(Face::new(SmallVec::from_slice(&tri), 1, 1));
            }
        }
        let orig_v = sphere.verts.clone();
        let orig_f = sphere.faces.len();
        let mut committed = false;
        let changed = simplify_coplanar_mesh_with(&mut sphere, &NO_FROZEN, &[], |_| {
            committed = true;
        });
        assert!(!changed);
        assert!(!committed);
        assert_eq!(sphere.verts, orig_v);
        assert_eq!(sphere.faces.len(), orig_f);
    }

    #[test]
    fn assemble_triangles_grows_intern_table_for_disconnected_soup() {
        let mut tris = Vec::new();
        for i in 0..200 {
            let x = i as f64 * 10.0;
            tris.push(OutTri {
                v: [
                    Vec3::new(x, 0.0, 0.0),
                    Vec3::new(x + 1.0, 0.0, 0.0),
                    Vec3::new(x, 1.0, 0.0),
                ],
                lineage: 1,
                tag_idx: 0,
                mat_id: 0,
                surface: None,
            });
        }
        let m = assemble_triangles(&tris);
        assert_eq!(m.faces.len(), 200);
        assert_eq!(m.verts.len(), 600);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn csg_worker_handles_concurrent_calls_and_panic_propagation() {
        // Concurrent callers: one takes the persistent worker, the other falls back safely.
        let (a, b) = (
            crate::primitives::make_sphere(1.0, 12, 8, 1),
            {
                let mut s = crate::primitives::make_sphere(1.0, 12, 8, 2);
                s.translate(Vec3::new(0.5, 0.0, 0.0));
                s
            },
        );
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for _ in 0..4 {
                hs.push(s.spawn(|| {
                    let mut out = Vec::new();
                    csg_worker::join_sides(
                        &mut out,
                        4,
                        |oa| oa.push(OutTri {
                            v: [Vec3::ZERO, Vec3::X, Vec3::Y],
                            lineage: 1,
                            tag_idx: 0,
                            mat_id: 0,
                            surface: None,
                        }),
                        |ob| {
                            let _ = (&a, &b);
                            ob.push(OutTri {
                                v: [Vec3::ZERO, Vec3::Y, Vec3::Z],
                                lineage: 2,
                                tag_idx: 0,
                                mat_id: 0,
                                surface: None,
                            });
                        },
                    );
                    assert_eq!(out.len(), 2);
                    assert_eq!(out[0].lineage, 1);
                    assert_eq!(out[1].lineage, 2);
                }));
            }
            for h in hs {
                h.join().unwrap();
            }
        });
        // Panic inside side_b propagates cleanly and leaves worker usable.
        let caught = std::panic::catch_unwind(|| {
            let mut out = Vec::new();
            csg_worker::join_sides(&mut out, 0, |_| {}, |_| panic!("side_b boom"));
        });
        assert!(caught.is_err());
        let mut out = Vec::new();
        csg_worker::join_sides(&mut out, 0, |_| {}, |ob| {
            ob.push(OutTri {
                v: [Vec3::ZERO, Vec3::X, Vec3::Z],
                lineage: 3,
                tag_idx: 0,
                mat_id: 0,
                surface: None,
            });
        });
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn sort_by_vertex_small_buckets_match_std_sort() {
        // Cover bucket sizes 0, 1, 2 (both orders), 3 (all 6 permutations), and 4+.
        let mut records: Vec<(usize, u32)> = Vec::new();
        let mut v = 0usize;
        for perm in [
            [1u32, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1],
        ] {
            for x in perm {
                records.push((v, x));
            }
            v += 1;
        }
        for pair in [[1u32, 2], [2, 1], [5, 5]] {
            records.push((v, pair[0]));
            records.push((v, pair[1]));
            v += 1;
        }
        // Cover all 24 permutations of a 4-element bucket.
        for a in 0u32..4 {
            for b in 0u32..4 {
                if b == a { continue; }
                for c in 0u32..4 {
                    if c == a || c == b { continue; }
                    let d = 6 - a - b - c;
                    for x in [a, b, c, d] {
                        records.push((v, x));
                    }
                    v += 1;
                }
            }
        }
        // Also verify small-N counting sort (n = 80, above the 64 threshold).
        let mut small: Vec<(usize, u32)> = (0..80).map(|i| (i % 20, ((i * 7) % 13) as u32)).collect();
        let mut small_exp = small.clone();
        small_exp.sort_unstable();
        sort_by_vertex(&mut small, |r| r.0);
        assert_eq!(small, small_exp);
        // Pad with mixed 1/2/3/4/5-entry buckets.
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..400 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            records.push((v + ((s >> 32) as usize % 180), (s >> 16) as u32));
        }
        let mut expected = records.clone();
        expected.sort_unstable();
        sort_by_vertex(&mut records, |r| r.0);
        assert_eq!(records, expected);
    }

    #[test]
    fn extract_tris_fast_paths_on_quad_sphere() {
        let sphere = crate::primitives::make_sphere(1.0, 48, 32, 1);
        assert!(sphere.faces.len() >= 1_024);
        let mut tags = Vec::new();
        let mut colors = Vec::new();
        let (tris, meta) = extract_tris(
            &sphere,
            &NormFrame::IDENTITY,
            Some("s"),
            &[],
            0,
            None,
            &mut tags,
            &mut colors,
        );
        assert_eq!(tris.len(), meta.len());
        assert_eq!(tris.len(), 48 * 2 + 48 * 30 * 2);
        assert_eq!(tags.len(), 1);
    }

    #[test]
    fn certify_from_operand_old_bb_and_tri_filter_preserve_classification() {
        // Quad-only cube `prev` vs triangulated cube `res`: `tail_all_tris` filters out all
        // quad faces of `prev` so `old` is empty and all triangles of `res` are verified as new.
        let prev_box = crate::primitives::make_box(2.0, 2.0, 2.0, 1);
        assert!(prev_box.faces.iter().all(|f| f.verts.len() == 4));
        let res_box = prev_box.triangulated();
        assert_eq!(
            certify_from_operand(&prev_box, true, &res_box, &Provenance::default()),
            SiVerdict::Clear
        );

        // Mixed quad + polar-triangle sphere `prev` vs triangulated `res` (exact same geometry):
        // polar triangles match inside `old_bb` while equatorial triangles fall outside or miss.
        let prev_sphere = crate::primitives::make_sphere(1.0, 12, 8, 1);
        let res_sphere = prev_sphere.triangulated();
        assert_eq!(
            certify_from_operand(&prev_sphere, true, &res_sphere, &Provenance::default()),
            SiVerdict::Clear
        );
    }

    #[test]
    fn simplify_assembled_mesh_delaunay_preserves_manifoldness() {
        // Multi-hole localized cut exercises `unfold_coplanar_slivers` -> `simplify_assembled_mesh`
        // with `!fz.keys.is_empty()` and `delaunay_flip_coplanar`, verifying the post-flip
        // `debug_assert!(!has_bad_edges(...))` and clean manifold output.
        let mut plate = crate::primitives::make_box(6.0, 4.0, 0.5, 1);
        for (idx, (x, y)) in [(-1.5, 0.0), (1.5, 0.0), (0.0, 0.8)].into_iter().enumerate() {
            let mut hole = crate::primitives::make_cylinder(0.4, 1.0, 24, 2 + idx as u32);
            hole.translate(Vec3::new(x, y, 0.0));
            plate = boolean_op(&plate, &hole, BoolOp::Difference, None, 10 + idx as u32).unwrap();
        }
        assert_eq!(count_bad_or_unoriented_edges(&plate, &NO_FROZEN), 0);
        let inv = crate::invariants::MeshInvariants::compute_known(&plate, false);
        assert!(inv.watertight);
        assert_eq!(inv.non_manifold_edges, 0);
        assert_eq!(inv.boundary_edges, 0);
    }

    #[test]
    fn small_si_clear_word_tiers_and_lazy_old_tri_detect_clear_and_overlap() {
        // Test <=64 (WORDS=1), 65..=128 (WORDS=2), and 129..=256 (WORDS=4) tiers in `small_si_clear`.
        for (seg, ring) in [(8usize, 4usize), (12, 5), (16, 8)] {
            let s = crate::primitives::make_sphere(1.0, seg, ring, 1).triangulated();
            assert_eq!(
                certify_from_operand(&s, true, &s, &Provenance::default()),
                SiVerdict::Clear
            );
            // Force all faces through `small_si_clear` (prefix = 0, empty `old` via a mismatched box `prev`).
            let other = crate::primitives::make_box(5.0, 5.0, 5.0, 1);
            assert_eq!(
                certify_from_operand(&other, true, &s, &Provenance::default()),
                SiVerdict::Clear
            );
        }
        // Verify an overlapping new triangle against an old prefix face is caught via lazy `Tri::from_verts_rel`.
        let mut m = crate::primitives::make_box(2.0, 2.0, 2.0, 1).triangulated();
        let prefix = m.faces.len();
        let base = m.verts.len();
        m.verts.extend([
            Vec3::new(-0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.5),
        ]);
        m.faces.push(Face::new(vec![base, base + 1, base + 2], 99, 99));
        let prev = crate::primitives::make_box(2.0, 2.0, 2.0, 1).triangulated();
        let prov = Provenance {
            kept_prefix: prefix,
            ..Provenance::default()
        };
        assert_eq!(certify_from_operand(&prev, true, &m, &prov), SiVerdict::Overlap);
    }

    #[test]
    fn tris_overlap_3d_unnormalized_line_dir_and_nan_match_exact_boundaries() {
        let t1 = Tri::from_verts(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        // Crossing triangle penetrating strictly through interior of t1.
        let t_cross = Tri::from_verts(
            Vec3::new(0.2, 0.2, -0.5),
            Vec3::new(0.6, 0.2, -0.5),
            Vec3::new(0.4, 0.2, 0.5),
        )
        .unwrap();
        assert!(tris_overlap_3d(&t1, &t_cross, false));
        // Disjoint along the intersection line (`x` beyond `t1`).
        let t_miss = Tri::from_verts(
            Vec3::new(2.0, 0.2, -0.5),
            Vec3::new(2.5, 0.2, -0.5),
            Vec3::new(2.2, 0.2, 0.5),
        )
        .unwrap();
        assert!(!tris_overlap_3d(&t1, &t_miss, false));
        // Non-finite vertex must safely return false without panicking.
        let mut t_nan = t_cross;
        t_nan.v[0].x = f64::NAN;
        assert!(!tris_overlap_3d(&t1, &t_nan, false));
    }

    #[test]
    fn ray_tri_intersect_deferred_div_matches_exact_boundaries() {
        let dir = Vec3::new(0.0, 0.0, 1.0);
        let tri_pos = (
            Vec3::new(0.0, 0.0, 2.0),
            Vec3::new(1.0, 0.0, 2.0),
            Vec3::new(0.0, 1.0, 2.0),
        );
        // Reversed winding gives negative determinant `a < 0`.
        let tri_neg = (tri_pos.0, tri_pos.2, tri_pos.1);
        for (v0, v1, v2) in [tri_pos, tri_neg] {
            // Interior hit
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, 0.25, 0.0), dir, v0, v1, v2),
                RayHit::Hit
            ));
            // Clear misses (outside u, outside v, behind origin)
            assert!(matches!(
                ray_tri_intersect(Vec3::new(-0.1, 0.25, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.7, 0.7, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, 0.25, 3.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            // Boundary graze inside [-1e-6, 1e-6] and miss just outside (-1.5e-6)
            assert!(matches!(
                ray_tri_intersect(Vec3::new(5e-7, 0.25, 0.0), dir, v0, v1, v2),
                RayHit::Graze
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(-1.5e-6, 0.25, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            // Exercise `v`, `u+v`, and `t` near-boundary grazes and misses inside the 1e-5 pre-reject band.
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, 5e-7, 0.0), dir, v0, v1, v2),
                RayHit::Graze
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, -2e-6, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.5, 0.5 + 5e-7, 0.0), dir, v0, v1, v2),
                RayHit::Graze
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.5, 0.5 + 2e-6, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, 0.25, 2.0 + 5e-7), dir, v0, v1, v2),
                RayHit::Graze
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(0.25, 0.25, 2.0 + 2e-6), dir, v0, v1, v2),
                RayHit::Miss
            ));
            assert!(matches!(
                ray_tri_intersect(Vec3::new(f64::NAN, 0.25, 0.0), dir, v0, v1, v2),
                RayHit::Miss
            ));
        }
    }

    #[test]
    fn connected_component_aabbs_matches_face_groups_and_cleans_scratch() {
        let single = crate::primitives::make_cylinder(0.5, 1.0, 24, 1);
        let single_bbs = connected_component_aabbs(&single, LOCAL_MAX_WINDOWS);
        assert_eq!(single_bbs.len(), 1);
        assert_eq!(single_bbs[0].min, single.aabb().min);
        assert_eq!(single_bbs[0].max, single.aabb().max);

        // Two disjoint boxes -> two component AABBs matching `connected_face_groups`.
        let mut two = crate::primitives::make_box(1.0, 1.0, 1.0, 1);
        let mut second = crate::primitives::make_box(0.5, 0.5, 0.5, 2);
        second.translate(Vec3::new(5.0, 0.0, 0.0));
        let voff = two.verts.len();
        two.verts.extend(&second.verts);
        for f in &second.faces {
            let mut nf = f.clone();
            for vi in &mut nf.verts {
                *vi += voff;
            }
            two.faces.push(nf);
        }
        let bbs = connected_component_aabbs(&two, LOCAL_MAX_WINDOWS);
        let groups = connected_face_groups(&two);
        assert_eq!(bbs.len(), 2);
        assert_eq!(groups.len(), 2);
        // Over-limit collapses to a single full-mesh AABB.
        let collapsed = connected_component_aabbs(&two, 1);
        assert_eq!(collapsed.len(), 1);
        assert_eq!(collapsed[0].min, two.aabb().min);
        assert_eq!(collapsed[0].max, two.aabb().max);
        // Subsequent smaller single-component call on the same thread must see clean TLS `head`.
        let small = crate::primitives::make_box(2.0, 2.0, 2.0, 3);
        let small_bbs = connected_component_aabbs(&small, LOCAL_MAX_WINDOWS);
        assert_eq!(small_bbs.len(), 1);
        assert_eq!(small_bbs[0].min, small.aabb().min);
        assert_eq!(small_bbs[0].max, small.aabb().max);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn csg_worker_join_chunks4_and_join_sides_preserve_exact_order() {
        let mk = |tag_idx: u32| OutTri {
            v: [Vec3::ZERO, Vec3::X, Vec3::Y],
            tag_idx,
            lineage: u64::from(tag_idx),
            mat_id: 0,
            surface: None,
        };
        let mut out = Vec::new();
        csg_worker::join_chunks4(&mut out, csg_worker::MAX_CHUNKS, |ci, dst| {
            for k in 0..4u32 {
                dst.push(mk((ci as u32) * 4 + k));
            }
        });
        let got: Vec<u32> = out.iter().map(|t| t.tag_idx).collect();
        let expected: Vec<u32> = (0..(csg_worker::MAX_CHUNKS as u32 * 4)).collect();
        assert_eq!(got, expected);

        let mut out2 = Vec::new();
        csg_worker::join_sides(
            &mut out2,
            8,
            |a| {
                for i in 0..5 {
                    a.push(mk(i));
                }
            },
            |b| {
                for i in 5..12 {
                    b.push(mk(i));
                }
            },
        );
        let got2: Vec<u32> = out2.iter().map(|t| t.tag_idx).collect();
        assert_eq!(got2, (0..12).collect::<Vec<u32>>());
    }

    #[test]
    fn unfold_and_flip_sqrt_free_guards_preserve_exact_semantics() {
        // Non-coplanar ridge must be rejected by `flip_improves_coplanar`.
        assert!(!flip_improves_coplanar(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.5, 0.0, 1.0),
        ));
        // Coplanar convex quad violating Delaunay must still flip.
        assert!(flip_improves_coplanar(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(1.0, 0.3, 0.0),
            Vec3::new(1.0, -0.3, 0.0),
        ));
    }

    #[test]
    fn frozen_hash_tables_and_flip_scratch_reuse_match_exact_semantics() {
        let verts = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
        ];
        let k0 = Frozen::key(verts[0]);
        let k1 = Frozen::key(verts[1]);
        let pair = if k0 <= k1 { (k0, k1) } else { (k1, k0) };
        let fz = Frozen::new(vec![k0, k1], vec![pair]);
        let mask = fz.mask(&verts);
        assert_eq!(mask, vec![true, true, false, false]);
        assert!(fz.seam_edge(&mask, &verts, 1));
        assert!(!fz.seam_edge(&mask, &verts, 2));
        assert!(!fz.seam_edge(&mask, &verts, (1u64 << 32) | 3));

        // Repeated calls to `delaunay_flip_coplanar` must cleanly reset TLS `FLIP_SCRATCH`.
        for _ in 0..3 {
            let mut m = PolyMesh::new();
            m.verts = vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(1.0, 0.3, 0.0),
                Vec3::new(1.0, -0.3, 0.0),
                Vec3::new(1.0, 0.0, -1.0),
            ];
            for ids in [[0, 1, 2], [1, 0, 3], [0, 3, 4], [3, 1, 4], [1, 2, 4], [2, 0, 4]] {
                m.faces.push(Face::new(ids.to_vec(), 1, 0));
            }
            assert!(delaunay_flip_coplanar(&mut m, None, &[]));
            assert!(!delaunay_flip_coplanar(&mut m, None, &[]));
        }
    }

    #[test]
    fn batch_multi_hole_cut_poly_slot_pool_and_bvh4_point_t_junctions_are_watertight() {
        let mut plate = crate::primitives::make_box(120.0, 120.0, 4.0, 1);
        plate.translate(Vec3::new(0.0, 0.0, 2.0));
        let mut cutters = PolyMesh::new();
        for i in 0..24 {
            let a = std::f64::consts::TAU * (i as f64) / 24.0;
            let mut c = crate::primitives::make_cylinder(3.0, 8.0, 16, (10 + i) as u32);
            c.translate(Vec3::new(42.0 * a.cos(), 42.0 * a.sin(), 2.0));
            cutters.append_mesh(&c);
        }
        let res = boolean_op(&plate, &cutters, BoolOp::Difference, None, 100).expect("batch cut 24");
        let inv = crate::invariants::MeshInvariants::compute(&res);
        assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0);
        assert_eq!(inv.genus, 24);
        assert!(inv.volume > 50_000.0 && inv.volume < 57_600.0);
    }

    #[test]
    fn budgeted_self_overlap_arr_overflow_and_cancel_tris_paths() {
        // 1. Budgeted dual-tree self-overlap when nt*(nt+1) > budget (48x32 sphere has 2,976 tris).
        let sph = crate::primitives::make_sphere(1.0, 48, 32, 1);
        let nt: usize = sph.faces.iter().map(|f| f.verts.len().saturating_sub(2)).sum();
        assert!(nt > 2_500);
        assert_eq!(
            self_intersection_pass(&sph, None, OVERLAP_WORLD_BUDGET, true),
            (OverlapCheck::Clear, None)
        );
        // Tiny budget must still report Unverified on the budgeted dual-tree path.
        let (st_tiny, _) = self_intersection_pass(&sph, None, (nt as u64) * 2 + 16, false);
        assert_eq!(st_tiny, OverlapCheck::Unverified);

        // Adding a penetrating triangle must detect Overlap and return a witness.
        let mut bad = sph;
        let v0 = bad.add_vert(Vec3::new(-1.5, 0.0, 0.0));
        let v1 = bad.add_vert(Vec3::new(1.5, 0.2, 0.0));
        let v2 = bad.add_vert(Vec3::new(0.0, -0.2, 1.5));
        bad.faces.push(Face::new(vec![v0, v1, v2], 2, 0));
        let (st_hit, wit) = self_intersection_pass(&bad, None, OVERLAP_WORLD_BUDGET, true);
        assert_eq!(st_hit, OverlapCheck::Overlap);
        assert!(wit.is_some());

        // 2. `arrangement_cdt` overflow pre-count guard when segs + steiner >= ARR_MAX_POINTS.
        let tri = Tri::from_verts(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
        )
        .expect("valid base tri");
        let steiner: Vec<Vec3> = (0..(ARR_MAX_POINTS + 18))
            .map(|i| {
                let x = 0.1 + (i % 70) as f64 * 0.05;
                let y = 0.1 + (i / 70) as f64 * 0.05;
                Vec3::new(x, y, 0.0)
            })
            .collect();
        let mut scratch = crate::cdt::CdtScratch::with_capacity(64, 128);
        assert!(!arrangement_cdt(&tri, &[], &steiner, &mut scratch));

        // 3. `cancel_opposing_and_dup_tris` in-place `mem::take` path.
        let mut m = PolyMesh::new();
        m.verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        m.faces.push(Face::new(vec![0, 1, 2], 1, 0));
        m.faces.push(Face::new(vec![0, 2, 1], 1, 0)); // opposes [0,1,2] -> cancels
        m.faces.push(Face::new(vec![0, 1, 3], 1, 0));
        m.faces.push(Face::new(vec![0, 1, 3], 1, 0)); // duplicate -> collapses to 1
        cancel_opposing_and_dup_tris(&mut m);
        assert_eq!(m.faces.len(), 1);
        assert_eq!(m.faces[0].verts.as_slice(), &[0, 1, 3]);
    }

    #[test]
    fn parallel_t_junction_and_coplanar_interval_envelope_exactness() {
        // 1. Exercise parallel `eliminate_t_junctions` (`nf >= 256`, `bad >= 128`, CSR `bad_*`)
        //    on a 24-hole batch cut and verify watertight genus-24 output.
        let mut plate = crate::primitives::make_box(120.0, 120.0, 4.0, 1);
        plate.translate(Vec3::new(0.0, 0.0, 2.0));
        let mut cutters = PolyMesh::new();
        for i in 0..24 {
            let a = std::f64::consts::TAU * (i as f64) / 24.0;
            let mut c = crate::primitives::make_cylinder(3.0, 8.0, 16, (10 + i) as u32);
            c.translate(Vec3::new(42.0 * a.cos(), 42.0 * a.sin(), 2.0));
            cutters.append_mesh(&c);
        }
        let res = boolean_op(&plate, &cutters, BoolOp::Difference, None, 310).expect("cut24");
        let (wt, bnd, nm) = crate::invariants::MeshInvariants::check_manifold_closure(&res);
        assert!(wt && bnd == 0 && nm == 0);

        // 2. Verify `coplanar_tris_overlap_area` and `tris_overlap_3d` disjoint/overlapping envelopes.
        let t_a = Tri::from_verts(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let t_disj = Tri::from_verts(
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
        )
        .unwrap();
        let t_over = Tri::from_verts(
            Vec3::new(0.1, 0.1, 0.0),
            Vec3::new(0.9, 0.1, 0.0),
            Vec3::new(0.1, 0.9, 0.0),
        )
        .unwrap();
        assert_eq!(coplanar_tris_overlap_area(&t_a.v, &t_disj.v, Vec3::Z), 0.0);
        assert!(coplanar_tris_overlap_area(&t_a.v, &t_over.v, Vec3::Z) > 0.2);

        let t_cross = Tri::from_verts(
            Vec3::new(0.25, 0.25, -1.0),
            Vec3::new(0.25, 0.25, 1.0),
            Vec3::new(0.5, 0.25, 0.0),
        )
        .unwrap();
        let t_miss = Tri::from_verts(
            Vec3::new(5.0, 0.25, -1.0),
            Vec3::new(5.0, 0.25, 1.0),
            Vec3::new(6.0, 0.25, 0.0),
        )
        .unwrap();
        assert!(tris_overlap_3d(&t_a, &t_cross, false));
        assert!(!tris_overlap_3d(&t_a, &t_miss, false));
    }

    #[test]
    fn simplify_coplanar_reordered_check_preserves_manifold() {
        // Dense 18-hole cut exercises `simplify_coplanar_mesh_with`'s reordered
        // face-validity-before-link check and `vi32 != v32` stamp skipping.
        let mut plate = crate::primitives::make_box(100.0, 100.0, 4.0, 1);
        plate.translate(Vec3::new(0.0, 0.0, 2.0));
        let mut ring = PolyMesh::new();
        for i in 0..18 {
            let a = std::f64::consts::TAU * (i as f64) / 18.0;
            let mut c = crate::primitives::make_cylinder(2.5, 8.0, 12, (20 + i) as u32);
            c.translate(Vec3::new(35.0 * a.cos(), 35.0 * a.sin(), 2.0));
            ring.append_mesh(&c);
        }
        let res = boolean_op(&plate, &ring, BoolOp::Difference, None, 400).expect("cut18");
        let inv = crate::invariants::MeshInvariants::compute(&res);
        assert!(inv.watertight && inv.boundary_edges == 0 && inv.non_manifold_edges == 0);
        assert_eq!(inv.genus, 18);
    }

    #[test]
    fn point_bvh_query_aabb_excluding_omits_triangle_corners_and_keeps_interior_hits() {
        let pts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(5.0, 5.0, 5.0),
        ];
        let bvh = PointBvh::build(&pts, &[0, 1, 2, 3, 4]);
        let q = Aabb {
            min: Vec3::new(0.0, 0.0, 0.0),
            max: Vec3::new(2.0, 2.0, 0.0),
        };
        let mut out = Vec::new();
        bvh.query_aabb_excluding(&q, 1e-4, [0, 1, 2], &mut out);
        assert_eq!(out, vec![(3, pts[3])]);
        // Querying a triangle whose AABB only holds its own vertices returns empty immediately.
        bvh.query_aabb_excluding(&q, 1e-4, [0, 3, 1], &mut out);
        assert_eq!(out, vec![(2, pts[2])]);
        let q_isolated = Aabb {
            min: Vec3::new(4.9, 4.9, 4.9),
            max: Vec3::new(5.1, 5.1, 5.1),
        };
        bvh.query_aabb_excluding(&q_isolated, 1e-4, [4, 0, 1], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn delaunay_lazy_edge_set_and_overlap_early_rejects_match_exact_results() {
        // 1. Coplanar triangle overlap with deferred cross2(pb): disjoint CW/CCW vs overlapping.
        let n = Vec3::Z;
        let a = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        // CW disjoint triangle separated by an edge of `a` (triggers early return before cross2(pb)).
        let b_disj_cw = [
            Vec3::new(2.0, 2.0, 0.0),
            Vec3::new(2.0, 3.0, 0.0),
            Vec3::new(3.0, 2.0, 0.0),
        ];
        assert_eq!(coplanar_tris_overlap_area(&a, &b_disj_cw, n), 0.0);
        // CW overlapping triangle (must still normalize `pb` winding and return exact overlap area).
        let b_ov_cw = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.5, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
        ];
        assert!((coplanar_tris_overlap_area(&a, &b_ov_cw, n) - 0.125).abs() < 1e-12);

        // 2. Non-parallel early `gap_a` reject: `pa` overlaps `pb`'s line envelope (`y in [-1, 1]`
        // vs `[0.2, 1.5]`), but `ta`'s `z=0` plane slice (`y in [-0.5, 0.0]`) clears `pb_min = 0.2`.
        let ta = Tri::from_verts_rel(
            Vec3::new(0.0, -1.0, -1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(0.0, -0.5, 0.0),
        )
        .unwrap();
        let tb = Tri::from_verts_rel(
            Vec3::new(-0.5, 0.2, 0.0),
            Vec3::new(0.5, 0.2, 0.0),
            Vec3::new(0.5, 1.5, 0.0),
        )
        .unwrap();
        assert!(!tris_overlap_3d(&ta, &tb, false));
        let ta_hit = Tri::from_verts_rel(
            Vec3::new(0.0, 0.4, -1.0),
            Vec3::new(0.0, 0.4, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        assert!(tris_overlap_3d(&ta_hit, &tb, false));

        // 3. `delaunay_flip_coplanar` lazy `edge_set`: 0-flip regular patch vs non-Delaunay quad.
        let mut reg = crate::primitives::make_box(2.0, 2.0, 1.0, 1).triangulated();
        assert!(!delaunay_flip_coplanar(&mut reg, None, &[]));
        let mut skew = PolyMesh::new();
        let v0 = skew.add_vert(Vec3::new(0.0, 0.0, 0.0));
        let v1 = skew.add_vert(Vec3::new(4.0, 0.0, 0.0));
        let v2 = skew.add_vert(Vec3::new(2.0, 0.4, 0.0));
        let v3 = skew.add_vert(Vec3::new(2.0, -0.4, 0.0));
        let v4 = skew.add_vert(Vec3::new(2.0, 0.0, -2.0));
        // Long diagonal `(v0, v1)` across narrow diamond should flip to short diagonal `(v3, v2)`.
        let f0 = skew.add_face(SmallVec::from_slice(&[v0, v1, v2]), 1, None);
        let f1 = skew.add_face(SmallVec::from_slice(&[v0, v3, v1]), 1, None);
        skew.faces[f1].lineage = skew.faces[f0].lineage;
        skew.add_face(SmallVec::from_slice(&[v0, v2, v4]), 2, None);
        skew.add_face(SmallVec::from_slice(&[v2, v1, v4]), 2, None);
        skew.add_face(SmallVec::from_slice(&[v1, v3, v4]), 2, None);
        skew.add_face(SmallVec::from_slice(&[v3, v0, v4]), 2, None);
        assert!(delaunay_flip_coplanar(&mut skew, None, &[]));
        assert!(crate::invariants::MeshInvariants::check_manifold_closure(&skew).0);
    }

    #[test]
    fn self_intersection_parallel_quad_pass_and_sorted_undirected_edges_match_reference() {
        // 1. High-face-count quad-dominant sphere (>1,024 faces) exercises parallel 4-way
        //    `self_intersection_pass`, inline 4-vert quad fast path, and `SI_PASS_SCRATCH` reuse.
        let sph = crate::primitives::make_sphere(1.0, 48, 32, 1);
        assert!(sph.faces.len() >= 1_024);
        assert_eq!(self_intersection_pass(&sph, None, OVERLAP_WORLD_BUDGET, true).0, OverlapCheck::Clear);
        assert_eq!(self_intersection_pass(&sph, None, OVERLAP_WORLD_BUDGET, true).0, OverlapCheck::Clear);

        // Two overlapping quad spheres (>1,024 faces) must still detect Overlap with finite witness.
        let mut sph2 = sph.clone();
        let mut other = crate::primitives::make_sphere(1.0, 24, 16, 2);
        other.translate(Vec3::new(0.5, 0.0, 0.0));
        sph2.append_mesh(&other);
        let (ov, wit) = self_intersection_pass(&sph2, None, OVERLAP_WORLD_BUDGET, true);
        assert_eq!(ov, OverlapCheck::Overlap);
        assert!(wit.is_some_and(|p| p.is_finite()));

        // 2. `sorted_undirected_edges` TLS bucket sort matches exact reference sort on mixed mesh.
        let got = sorted_undirected_edges(&sph);
        let mut expected = Vec::new();
        for f in &sph.faces {
            let n = f.verts.len();
            for i in 0..n {
                let u = f.verts[i];
                let v = f.verts[(i + 1) % n];
                if u != v {
                    let (lo, hi) = if u < v { (u as u64, v as u64) } else { (v as u64, u as u64) };
                    expected.push((lo << 32) | hi);
                }
            }
        }
        expected.sort_unstable();
        assert_eq!(got, expected);
    }
}
