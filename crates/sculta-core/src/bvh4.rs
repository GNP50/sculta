//! Cache-aligned 4-wide SoA AABB Bounding Volume Hierarchy (`Bvh4` / `BvhNode4`).
//!
//! Each [`BvhNode4`] packs 4 child AABBs in `[f32; 4]` Structure-of-Arrays layout (`128 B` = two
//! 64-byte cache lines) with IEEE-754 outward rounding (`min` rounded toward `-inf`, `max` toward
//! `+inf`). All 4 children are tested simultaneously in 128-bit [`F32x4`] registers (`aarch64`
//! NEON, `wasm32` `simd128`, `x86_64` SSE2, or scalar fallback) while leaf geometry continues to
//! evaluate in full `f64` precision.

use crate::math::{Aabb, Vec3};
use crate::simd::{F32x4, Mask32x4};
use smallvec::SmallVec;

/// Sentinel child index marking an unused lane in [`BvhNode4`].
pub const EMPTY_CHILD: u32 = u32::MAX;

/// Maximum leaf size stored inline in a parent [`BvhNode4`] lane.
const MAX_LEAF_SIZE: usize = 4;

/// Safe coordinate magnitude for `f32` squared-distance and slab arithmetic (`(2e18)^2 * 3 < f32::MAX`).
const F32_DIST_SAFE_LIMIT: f64 = 1.0e18;

/// 128-byte (2-cache-line) 4-wide Structure-of-Arrays BVH node.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct BvhNode4 {
    pub min_x: [f32; 4],
    pub max_x: [f32; 4],
    pub min_y: [f32; 4],
    pub max_y: [f32; 4],
    pub min_z: [f32; 4],
    pub max_z: [f32; 4],
    /// For lane `k`:
    /// - `count[k] > 0`: leaf slice `indices[child[k] .. child[k] + count[k]]`.
    /// - `count[k] == 0 && child[k] != EMPTY_CHILD`: internal child node `nodes[child[k]]`.
    /// - `count[k] == 0 && child[k] == EMPTY_CHILD`: empty lane.
    pub child: [u32; 4],
    pub count: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<BvhNode4>() == 128);

impl BvhNode4 {
    pub const EMPTY: Self = Self {
        min_x: [f32::INFINITY; 4],
        max_x: [f32::NEG_INFINITY; 4],
        min_y: [f32::INFINITY; 4],
        max_y: [f32::NEG_INFINITY; 4],
        min_z: [f32::INFINITY; 4],
        max_z: [f32::NEG_INFINITY; 4],
        child: [EMPTY_CHILD; 4],
        count: [0; 4],
    };

    #[inline]
    fn set_bounds(&mut self, lane: usize, bb: &Aabb) {
        self.min_x[lane] = f64_to_f32_down(bb.min.x);
        self.max_x[lane] = f64_to_f32_up(bb.max.x);
        self.min_y[lane] = f64_to_f32_down(bb.min.y);
        self.max_y[lane] = f64_to_f32_up(bb.max.y);
        self.min_z[lane] = f64_to_f32_down(bb.min.z);
        self.max_z[lane] = f64_to_f32_up(bb.max.z);
    }
}

#[inline]
fn next_up_f32(f: f32) -> f32 {
    if f.is_nan() || f == f32::INFINITY {
        return f;
    }
    if f == f32::NEG_INFINITY {
        return f32::MIN;
    }
    if f == 0.0 {
        return f32::from_bits(1);
    }
    let bits = f.to_bits();
    if f > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

#[inline]
fn next_down_f32(f: f32) -> f32 {
    -next_up_f32(-f)
}

/// Outward-round `v` toward `-infinity` in `f32`: `(f64_to_f32_down(v) as f64) <= v` for all finite `v`.
#[inline]
pub fn f64_to_f32_down(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) > v {
        next_down_f32(f)
    } else {
        f
    }
}

/// Outward-round `v` toward `+infinity` in `f32`: `(f64_to_f32_up(v) as f64) >= v` for all finite `v`.
#[inline]
pub fn f64_to_f32_up(v: f64) -> f32 {
    let f = v as f32;
    if (f as f64) < v {
        next_up_f32(f)
    } else {
        f
    }
}

#[inline]
fn coords_fit_f32(v: Vec3) -> bool {
    v.x.abs() <= F32_DIST_SAFE_LIMIT
        && v.y.abs() <= F32_DIST_SAFE_LIMIT
        && v.z.abs() <= F32_DIST_SAFE_LIMIT
}

#[inline]
fn aabb_fits_f32(bb: &Aabb) -> bool {
    bb.is_valid() && coords_fit_f32(bb.min) && coords_fit_f32(bb.max)
}

/// Flat 4-wide SoA Bounding Volume Hierarchy over indexed primitives.
#[derive(Clone, Debug)]
pub struct Bvh4 {
    pub nodes: Vec<BvhNode4>,
    pub indices: Vec<u32>,
    pub root_aabb: Aabb,
    f32_dist_safe: bool,
}

impl Bvh4 {
    /// Construct an empty [`Bvh4`].
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            indices: Vec::new(),
            root_aabb: Aabb::empty(),
            f32_dist_safe: true,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Override `root_aabb` (used by partial classification BVHs whose root box spans the full solid).
    pub fn with_root_aabb(mut self, full_bounds: Aabb) -> Self {
        if !self.nodes.is_empty() {
            self.f32_dist_safe = self.f32_dist_safe && aabb_fits_f32(&full_bounds);
            self.root_aabb = full_bounds;
        }
        self
    }

    /// Build a 4-wide [`Bvh4`] over `len` primitives using `aabb_of(i)` and `center_key_of(i)`
    /// (which may be any positive scalar multiple of the centroid, e.g. `v0 + v1 + v2` or `min + max`).
    ///
    /// Boxes and centers are evaluated once per primitive up front, so one compiled builder serves
    /// every caller.
    pub fn build(
        len: usize,
        aabb_of: impl Fn(usize) -> Aabb,
        center_key_of: impl Fn(usize) -> Vec3,
    ) -> Self {
        let aabbs: Vec<Aabb> = (0..len).map(aabb_of).collect();
        let centers: Vec<Vec3> = (0..len).map(center_key_of).collect();
        Self::build_from(&aabbs, &centers)
    }

    fn build_from(aabbs: &[Aabb], centers: &[Vec3]) -> Self {
        let len = aabbs.len();
        if len == 0 {
            return Self::empty();
        }
        let mut indices: Vec<u32> = (0..len as u32).collect();
        let mut nodes: Vec<BvhNode4> = Vec::with_capacity(len / 8 + 2);
        let (_, root_aabb) =
            Self::build_rec(&mut nodes, &mut indices, 0, len, aabbs, centers);
        let f32_dist_safe = aabb_fits_f32(&root_aabb);
        Self {
            nodes,
            indices,
            root_aabb,
            f32_dist_safe,
        }
    }

    fn partition_2way(
        indices: &mut [u32],
        start: usize,
        end: usize,
        centers: &[Vec3],
    ) -> usize {
        let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &idx in &indices[start..end] {
            let c = centers[idx as usize];
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + (end - start) / 2;
        indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            let ca = centers[a as usize];
            let cb = centers[b as usize];
            let (va, vb) = match axis {
                0 => (ca.x, cb.x),
                1 => (ca.y, cb.y),
                _ => (ca.z, cb.z),
            };
            va.total_cmp(&vb).then_with(|| a.cmp(&b))
        });
        mid
    }

    fn range_aabb(indices: &[u32], start: usize, end: usize, aabbs: &[Aabb]) -> Aabb {
        let mut bb = Aabb::empty();
        for &idx in &indices[start..end] {
            let tbb = aabbs[idx as usize];
            bb.min = bb.min.min(tbb.min);
            bb.max = bb.max.max(tbb.max);
        }
        bb
    }

    fn build_rec(
        nodes: &mut Vec<BvhNode4>,
        indices: &mut [u32],
        start: usize,
        end: usize,
        aabbs: &[Aabb],
        centers: &[Vec3],
    ) -> (u32, Aabb) {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode4::EMPTY);

        let count = end - start;
        let mut ranges: SmallVec<[(usize, usize); 4]> = SmallVec::new();
        if count <= 4 {
            for k in 0..count {
                ranges.push((start + k, start + k + 1));
            }
        } else {
            let mid = Self::partition_2way(indices, start, end, centers);
            if mid - start >= 2 {
                let lm = Self::partition_2way(indices, start, mid, centers);
                ranges.push((start, lm));
                ranges.push((lm, mid));
            } else {
                ranges.push((start, mid));
            }
            if end - mid >= 2 {
                let rm = Self::partition_2way(indices, mid, end, centers);
                ranges.push((mid, rm));
                ranges.push((rm, end));
            } else {
                ranges.push((mid, end));
            }
        }

        let mut node = BvhNode4::EMPTY;
        let mut union_bb = Aabb::empty();
        for (lane, &(lo, hi)) in ranges.iter().enumerate() {
            let len = hi - lo;
            let child_bb = if len <= MAX_LEAF_SIZE {
                node.child[lane] = lo as u32;
                node.count[lane] = len as u32;
                Self::range_aabb(indices, lo, hi, aabbs)
            } else {
                let (c_idx, c_bb) =
                    Self::build_rec(nodes, indices, lo, hi, aabbs, centers);
                node.child[lane] = c_idx;
                node.count[lane] = 0;
                c_bb
            };
            node.set_bounds(lane, &child_bb);
            union_bb.min = union_bb.min.min(child_bb.min);
            union_bb.max = union_bb.max.max(child_bb.max);
        }

        nodes[node_idx as usize] = node;
        (node_idx, union_bb)
    }

    /// Visit every leaf slice whose parent lane AABB overlaps `query` padded by `eps`.
    #[inline]
    pub fn for_each_aabb_overlap(
        &self,
        query: &Aabb,
        eps: f64,
        mut visit_leaf: impl FnMut(&[u32]),
    ) {
        if self.nodes.is_empty() || !query.is_valid() || eps.is_nan() {
            return;
        }
        let qmin = query.min - Vec3::splat(eps);
        let qmax = query.max + Vec3::splat(eps);
        if qmin.x > qmax.x || qmin.y > qmax.y || qmin.z > qmax.z {
            return;
        }
        let rb = &self.root_aabb;
        if rb.max.x < qmin.x
            || rb.min.x > qmax.x
            || rb.max.y < qmin.y
            || rb.min.y > qmax.y
            || rb.max.z < qmin.z
            || rb.min.z > qmax.z
        {
            return;
        }

        let qmin_x = F32x4::splat(f64_to_f32_down(qmin.x));
        let qmax_x = F32x4::splat(f64_to_f32_up(qmax.x));
        let qmin_y = F32x4::splat(f64_to_f32_down(qmin.y));
        let qmax_y = F32x4::splat(f64_to_f32_up(qmax.y));
        let qmin_z = F32x4::splat(f64_to_f32_down(qmin.z));
        let qmax_z = F32x4::splat(f64_to_f32_up(qmax.z));

        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let hit_mask = F32x4::load_slice(&node.max_x)
                .ge(qmin_x)
                .and(qmax_x.ge(F32x4::load_slice(&node.min_x)))
                .and(F32x4::load_slice(&node.max_y).ge(qmin_y))
                .and(qmax_y.ge(F32x4::load_slice(&node.min_y)))
                .and(F32x4::load_slice(&node.max_z).ge(qmin_z))
                .and(qmax_z.ge(F32x4::load_slice(&node.min_z)));
            let mut mask = hit_mask.bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    visit_leaf(&self.indices[s..s + cnt as usize]);
                } else {
                    stack.push(c);
                }
            }
        }
    }

    /// Collect candidate primitive indices whose leaf lane AABB overlaps `query` padded by `eps`.
    #[inline]
    pub fn query_aabb(&self, query: &Aabb, eps: f64, out: &mut Vec<u32>) {
        out.clear();
        self.for_each_aabb_overlap(query, eps, |leaf| {
            out.extend_from_slice(leaf);
        });
    }

    /// Traverse all leaf slices hit by an axis-aligned ray starting at `origin` along `+axis`
    /// (`positive == true`) or `-axis` (`positive == false`), where `axis` is `0` (X), `1` (Y),
    /// or `2` (Z), with transverse AABB padding `pad >= 0`.
    ///
    /// `visit_leaf` returns `true` to continue traversal or `false` to abort early (e.g. on first
    /// occluding hit). Returns `false` iff `visit_leaf` aborted early.
    #[inline]
    pub fn traverse_axis_ray(
        &self,
        origin: Vec3,
        axis: usize,
        positive: bool,
        pad: f64,
        mut visit_leaf: impl FnMut(&[u32]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || pad.is_nan() {
            return true;
        }
        let rb = &self.root_aabb;
        let root_hit = match axis {
            0 => {
                origin.y >= rb.min.y - pad
                    && origin.y <= rb.max.y + pad
                    && origin.z >= rb.min.z - pad
                    && origin.z <= rb.max.z + pad
                    && if positive {
                        rb.max.x >= origin.x - pad
                    } else {
                        rb.min.x <= origin.x + pad
                    }
            }
            1 => {
                origin.x >= rb.min.x - pad
                    && origin.x <= rb.max.x + pad
                    && origin.z >= rb.min.z - pad
                    && origin.z <= rb.max.z + pad
                    && if positive {
                        rb.max.y >= origin.y - pad
                    } else {
                        rb.min.y <= origin.y + pad
                    }
            }
            _ => {
                origin.x >= rb.min.x - pad
                    && origin.x <= rb.max.x + pad
                    && origin.y >= rb.min.y - pad
                    && origin.y <= rb.max.y + pad
                    && if positive {
                        rb.max.z >= origin.z - pad
                    } else {
                        rb.min.z <= origin.z + pad
                    }
            }
        };
        if !root_hit {
            return true;
        }

        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        if !self.f32_dist_safe
            || !coords_fit_f32(origin)
            || !pad.is_finite()
            || pad.abs() > F32_DIST_SAFE_LIMIT
        {
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                            return false;
                        }
                    } else {
                        stack.push(c);
                    }
                }
            }
            return true;
        }

        let ox_lo = F32x4::splat(f64_to_f32_down(origin.x - pad));
        let ox_hi = F32x4::splat(f64_to_f32_up(origin.x + pad));
        let oy_lo = F32x4::splat(f64_to_f32_down(origin.y - pad));
        let oy_hi = F32x4::splat(f64_to_f32_up(origin.y + pad));
        let oz_lo = F32x4::splat(f64_to_f32_down(origin.z - pad));
        let oz_hi = F32x4::splat(f64_to_f32_up(origin.z + pad));

        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let hit_mask = match (axis, positive) {
                (0, true) => F32x4::load_slice(&node.max_x)
                    .ge(ox_lo)
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (0, false) => ox_hi
                    .ge(F32x4::load_slice(&node.min_x))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (1, true) => F32x4::load_slice(&node.max_y)
                    .ge(oy_lo)
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (1, false) => oy_hi
                    .ge(F32x4::load_slice(&node.min_y))
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_z).ge(oz_lo))
                    .and(oz_hi.ge(F32x4::load_slice(&node.min_z))),
                (_, true) => F32x4::load_slice(&node.max_z)
                    .ge(oz_lo)
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y))),
                (_, false) => oz_hi
                    .ge(F32x4::load_slice(&node.min_z))
                    .and(F32x4::load_slice(&node.max_x).ge(ox_lo))
                    .and(ox_hi.ge(F32x4::load_slice(&node.min_x)))
                    .and(F32x4::load_slice(&node.max_y).ge(oy_lo))
                    .and(oy_hi.ge(F32x4::load_slice(&node.min_y))),
            };
            let mut mask = hit_mask.bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                        return false;
                    }
                } else {
                    stack.push(c);
                }
            }
        }
        true
    }

    /// Walk the BVH against itself so every unordered pair of overlapping leaf slices (padded by
    /// `eps`) is visited exactly once (#823).
    ///
    /// Calls `visit(leaf_a, leaf_b, same_leaf)`. Returning `false` aborts traversal early.
    /// Returns `true` if traversal completed without aborting.
    pub fn for_each_self_overlap_leaf_pair(
        &self,
        eps: f64,
        mut visit: impl FnMut(&[u32], &[u32], bool) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || eps.is_nan() {
            return true;
        }
        #[derive(Clone, Copy)]
        struct LaneBox {
            min_x: f32,
            max_x: f32,
            min_y: f32,
            max_y: f32,
            min_z: f32,
            max_z: f32,
            child: u32,
            count: u32,
        }
        #[inline]
        fn load_lane(node: &BvhNode4, lane: usize) -> LaneBox {
            LaneBox {
                min_x: node.min_x[lane],
                max_x: node.max_x[lane],
                min_y: node.min_y[lane],
                max_y: node.max_y[lane],
                min_z: node.min_z[lane],
                max_z: node.max_z[lane],
                child: node.child[lane],
                count: node.count[lane],
            }
        }
        #[inline]
        fn lane_overlap_mask(a: LaneBox, node_b: &BvhNode4, eps: f64) -> u8 {
            let qmin_x = F32x4::splat(f64_to_f32_down(a.min_x as f64 - eps));
            let qmax_x = F32x4::splat(f64_to_f32_up(a.max_x as f64 + eps));
            let qmin_y = F32x4::splat(f64_to_f32_down(a.min_y as f64 - eps));
            let qmax_y = F32x4::splat(f64_to_f32_up(a.max_y as f64 + eps));
            let qmin_z = F32x4::splat(f64_to_f32_down(a.min_z as f64 - eps));
            let qmax_z = F32x4::splat(f64_to_f32_up(a.max_z as f64 + eps));
            F32x4::load_slice(&node_b.max_x)
                .ge(qmin_x)
                .and(qmax_x.ge(F32x4::load_slice(&node_b.min_x)))
                .and(F32x4::load_slice(&node_b.max_y).ge(qmin_y))
                .and(qmax_y.ge(F32x4::load_slice(&node_b.min_y)))
                .and(F32x4::load_slice(&node_b.max_z).ge(qmin_z))
                .and(qmax_z.ge(F32x4::load_slice(&node_b.min_z)))
                .bitmask()
        }
        enum Task {
            Same(u32),
            Pair(LaneBox, LaneBox),
        }

        let mut stack: Vec<Task> = Vec::with_capacity(64);
        stack.push(Task::Same(0));
        while let Some(task) = stack.pop() {
            match task {
                Task::Same(ni) => {
                    let node = &self.nodes[ni as usize];
                    for a in 0..4usize {
                        if node.child[a] == EMPTY_CHILD {
                            continue;
                        }
                        let la = load_lane(node, a);
                        if la.count > 0 {
                            let s = la.child as usize;
                            let sl = &self.indices[s..s + la.count as usize];
                            if !visit(sl, sl, true) {
                                return false;
                            }
                        } else {
                            stack.push(Task::Same(la.child));
                        }
                        let mut mask = lane_overlap_mask(la, node, eps) & (!((1u8 << (a + 1)) - 1));
                        while mask != 0 {
                            let b = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if node.child[b] != EMPTY_CHILD {
                                stack.push(Task::Pair(la, load_lane(node, b)));
                            }
                        }
                    }
                }
                Task::Pair(a, b) => match (a.count > 0, b.count > 0) {
                    (true, true) => {
                        let sa = a.child as usize;
                        let sb = b.child as usize;
                        let sla = &self.indices[sa..sa + a.count as usize];
                        let slb = &self.indices[sb..sb + b.count as usize];
                        if !visit(sla, slb, false) {
                            return false;
                        }
                    }
                    (true, false) => {
                        let nb = &self.nodes[b.child as usize];
                        let mut mask = lane_overlap_mask(a, nb, eps);
                        while mask != 0 {
                            let j = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if nb.child[j] != EMPTY_CHILD {
                                stack.push(Task::Pair(a, load_lane(nb, j)));
                            }
                        }
                    }
                    (false, true) => {
                        let na = &self.nodes[a.child as usize];
                        let mut mask = lane_overlap_mask(b, na, eps);
                        while mask != 0 {
                            let i = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if na.child[i] != EMPTY_CHILD {
                                stack.push(Task::Pair(load_lane(na, i), b));
                            }
                        }
                    }
                    (false, false) => {
                        let na = &self.nodes[a.child as usize];
                        let nb = &self.nodes[b.child as usize];
                        for i in 0..4usize {
                            if na.child[i] == EMPTY_CHILD {
                                continue;
                            }
                            let la = load_lane(na, i);
                            let mut mask = lane_overlap_mask(la, nb, eps);
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                if nb.child[j] != EMPTY_CHILD {
                                    stack.push(Task::Pair(la, load_lane(nb, j)));
                                }
                            }
                        }
                    }
                },
            }
        }
        true
    }

    /// Traverse all leaf slices hit by a positive-octant ray (`inv_dir > 0` on all 3 axes) with
    /// pre-shifted origin bounds `p_lo = p + pad`, `p_hi = p - pad`.
    ///
    /// `visit_leaf` returns `true` to continue traversal or `false` to abort early (e.g. on a
    /// grazing ray hit). Returns `false` iff `visit_leaf` aborted early.
    #[inline]
    pub fn traverse_pos_ray(
        &self,
        p_lo: Vec3,
        p_hi: Vec3,
        inv_dir: Vec3,
        mut visit_leaf: impl FnMut(&[u32]) -> bool,
    ) -> bool {
        if self.nodes.is_empty() {
            return true;
        }
        let mut stack: SmallVec<[u32; 64]> = SmallVec::new();
        if !self.f32_dist_safe || !coords_fit_f32(p_lo) || !coords_fit_f32(p_hi) {
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &self.nodes[ni as usize];
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                            return false;
                        }
                    } else {
                        stack.push(c);
                    }
                }
            }
            return true;
        }

        let zero = F32x4::splat(0.0);
        let p_lo_x = F32x4::splat(f64_to_f32_up(p_lo.x));
        let p_lo_y = F32x4::splat(f64_to_f32_up(p_lo.y));
        let p_lo_z = F32x4::splat(f64_to_f32_up(p_lo.z));
        let p_hi_x = F32x4::splat(f64_to_f32_down(p_hi.x));
        let p_hi_y = F32x4::splat(f64_to_f32_down(p_hi.y));
        let p_hi_z = F32x4::splat(f64_to_f32_down(p_hi.z));

        let inv_dx_lo = F32x4::splat(f64_to_f32_down(inv_dir.x * (1.0 - 2.0e-6)));
        let inv_dy_lo = F32x4::splat(f64_to_f32_down(inv_dir.y * (1.0 - 2.0e-6)));
        let inv_dz_lo = F32x4::splat(f64_to_f32_down(inv_dir.z * (1.0 - 2.0e-6)));
        let inv_dx_hi = F32x4::splat(f64_to_f32_up(inv_dir.x * (1.0 + 2.0e-6)));
        let inv_dy_hi = F32x4::splat(f64_to_f32_up(inv_dir.y * (1.0 + 2.0e-6)));
        let inv_dz_hi = F32x4::splat(f64_to_f32_up(inv_dir.z * (1.0 + 2.0e-6)));

        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.nodes[ni as usize];
            let tx0 = (F32x4::load_slice(&node.min_x) - p_lo_x).max(zero) * inv_dx_lo;
            let ty0 = (F32x4::load_slice(&node.min_y) - p_lo_y).max(zero) * inv_dy_lo;
            let tz0 = (F32x4::load_slice(&node.min_z) - p_lo_z).max(zero) * inv_dz_lo;
            let tx1 = (F32x4::load_slice(&node.max_x) - p_hi_x) * inv_dx_hi;
            let ty1 = (F32x4::load_slice(&node.max_y) - p_hi_y) * inv_dy_hi;
            let tz1 = (F32x4::load_slice(&node.max_z) - p_hi_z) * inv_dz_hi;
            let tmin = tx0.max(ty0).max(tz0);
            let tmax = tx1.min(ty1).min(tz1);
            let mut mask = tmax.ge(tmin).bitmask();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if !visit_leaf(&self.indices[s..s + cnt as usize]) {
                        return false;
                    }
                } else {
                    stack.push(c);
                }
            }
        }
        true
    }

    /// Branch-and-bound closest-distance traversal against `query`, ordered nearest-child-first.
    ///
    /// When `allow_equal` is `false`, prunes subtrees with lower-bound `d2 >= *best_d2`; when `true`,
    /// prunes subtrees with `d2 > *best_d2`. `visit_leaf` may tighten `*best_d2` and return `true`
    /// to stop immediately (e.g. exact `d2 == 0.0` contact or threshold hit).
    pub fn traverse_closest(
        &self,
        query: &Aabb,
        best_d2: &mut f64,
        allow_equal: bool,
        mut visit_leaf: impl FnMut(&[u32], &mut f64) -> bool,
    ) -> bool {
        if self.nodes.is_empty() || !query.is_valid() {
            return false;
        }
        let root_d2 = aabb_dist_sq_f64(query, &self.root_aabb);
        if if allow_equal {
            root_d2 > *best_d2
        } else {
            root_d2 >= *best_d2
        } {
            return false;
        }

        let use_simd = self.f32_dist_safe && aabb_fits_f32(query);
        let zero = F32x4::splat(0.0);
        // Scale down by `1 - 8*eps_f32` so `(d2_f32 as f64)` is strictly a lower bound on exact `f64` squared distance.
        let lb_scale = F32x4::splat(1.0 - 8.0 * f32::EPSILON);
        let qmin_x = F32x4::splat(f64_to_f32_down(query.min.x));
        let qmax_x = F32x4::splat(f64_to_f32_up(query.max.x));
        let qmin_y = F32x4::splat(f64_to_f32_down(query.min.y));
        let qmax_y = F32x4::splat(f64_to_f32_up(query.max.y));
        let qmin_z = F32x4::splat(f64_to_f32_down(query.min.z));
        let qmax_z = F32x4::splat(f64_to_f32_up(query.max.z));

        let mut stack: SmallVec<[(u32, f64); 64]> = SmallVec::new();
        stack.push((0, root_d2));
        while let Some((ni, node_d2)) = stack.pop() {
            if if allow_equal {
                node_d2 > *best_d2
            } else {
                node_d2 >= *best_d2
            } {
                continue;
            }
            let node = &self.nodes[ni as usize];
            let d2_lanes: [f64; 4] = if use_simd {
                let dx = (F32x4::load_slice(&node.min_x) - qmax_x)
                    .max(qmin_x - F32x4::load_slice(&node.max_x))
                    .max(zero);
                let dy = (F32x4::load_slice(&node.min_y) - qmax_y)
                    .max(qmin_y - F32x4::load_slice(&node.max_y))
                    .max(zero);
                let dz = (F32x4::load_slice(&node.min_z) - qmax_z)
                    .max(qmin_z - F32x4::load_slice(&node.max_z))
                    .max(zero);
                let d2 = (dx * dx + dy * dy + dz * dz) * lb_scale;
                d2.to_array().map(f64::from)
            } else {
                [0.0; 4]
            };

            let mut internal: SmallVec<[(u32, f64); 4]> = SmallVec::new();
            for (lane, &lb) in d2_lanes.iter().enumerate() {
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                if if allow_equal {
                    lb > *best_d2
                } else {
                    lb >= *best_d2
                } {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    if visit_leaf(&self.indices[s..s + cnt as usize], best_d2) {
                        return true;
                    }
                } else {
                    internal.push((c, lb));
                }
            }

            // Push farthest internal children first so the closest child pops next, re-filtering
            // against any `*best_d2` improvement discovered in sibling leaves above.
            sort_farthest_first(&mut internal);
            for (c, lb) in internal {
                if if allow_equal {
                    lb <= *best_d2
                } else {
                    lb < *best_d2
                } {
                    stack.push((c, lb));
                }
            }
        }
        false
    }

    /// Nearest-hit ordered ray traversal for arbitrary normalized `dir` (positive, negative, or
    /// zero components) and AABB padding `pad`. `visit_leaf` updates `*best_t` when closer hits are found.
    pub fn traverse_ray_ordered(
        &self,
        origin: Vec3,
        dir: Vec3,
        pad: f64,
        best_t: &mut f64,
        mut visit_leaf: impl FnMut(&[u32], &mut f64),
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let Some(root_tmin) = ray_aabb_tmin_f64(origin, dir, &self.root_aabb, *best_t, pad) else {
            return;
        };

        let use_simd =
            self.f32_dist_safe && coords_fit_f32(origin) && pad.is_finite() && pad.abs() <= F32_DIST_SAFE_LIMIT;
        let zero = F32x4::splat(0.0);
        let all_true = zero.ge(zero);

        let axes = [
            RayAxisPrep::new(origin.x, dir.x, pad),
            RayAxisPrep::new(origin.y, dir.y, pad),
            RayAxisPrep::new(origin.z, dir.z, pad),
        ];

        let mut stack: SmallVec<[(u32, f64); 64]> = SmallVec::new();
        stack.push((0, root_tmin));
        while let Some((ni, node_tmin)) = stack.pop() {
            if node_tmin > *best_t {
                continue;
            }
            let node = &self.nodes[ni as usize];
            if !use_simd {
                for lane in 0..4 {
                    let c = node.child[lane];
                    if c == EMPTY_CHILD {
                        continue;
                    }
                    let cnt = node.count[lane];
                    if cnt > 0 {
                        let s = c as usize;
                        visit_leaf(&self.indices[s..s + cnt as usize], best_t);
                    } else {
                        stack.push((c, 0.0));
                    }
                }
                continue;
            }

            let best_f32 = if *best_t >= (f32::MAX as f64) {
                F32x4::splat(f32::INFINITY)
            } else {
                F32x4::splat(f64_to_f32_up(*best_t))
            };

            let mut tmin = zero;
            let mut tmax = best_f32;
            let mut ok_mask: Mask32x4 = all_true;

            for (axis_prep, (min_arr, max_arr)) in axes.iter().zip([
                (&node.min_x, &node.max_x),
                (&node.min_y, &node.max_y),
                (&node.min_z, &node.max_z),
            ]) {
                let bmin = F32x4::load_slice(min_arr);
                let bmax = F32x4::load_slice(max_arr);
                match *axis_prep {
                    RayAxisPrep::Planar { o_lo, o_hi } => {
                        ok_mask = ok_mask.and(bmax.ge(o_lo)).and(o_hi.ge(bmin));
                    }
                    RayAxisPrep::Pos {
                        o_near,
                        o_far,
                        inv_lo,
                        inv_hi,
                    } => {
                        let t0 = (bmin - o_near).max(zero) * inv_lo;
                        let t1 = (bmax - o_far) * inv_hi;
                        tmin = tmin.max(t0);
                        tmax = tmax.min(t1);
                    }
                    RayAxisPrep::Neg {
                        o_near,
                        o_far,
                        inv_lo,
                        inv_hi,
                    } => {
                        let t0 = (o_near - bmax).max(zero) * inv_lo;
                        let t1 = (o_far - bmin) * inv_hi;
                        tmin = tmin.max(t0);
                        tmax = tmax.min(t1);
                    }
                }
            }

            let hit_mask = ok_mask.and(tmax.ge(tmin)).and(best_f32.ge(tmin));
            let mut mask = hit_mask.bitmask();
            if mask == 0 {
                continue;
            }
            let tmin_lanes = tmin.to_array();
            let mut internal: SmallVec<[(u32, f64); 4]> = SmallVec::new();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let c = node.child[lane];
                if c == EMPTY_CHILD {
                    continue;
                }
                let lb = tmin_lanes[lane] as f64;
                if lb > *best_t {
                    continue;
                }
                let cnt = node.count[lane];
                if cnt > 0 {
                    let s = c as usize;
                    visit_leaf(&self.indices[s..s + cnt as usize], best_t);
                } else {
                    internal.push((c, lb));
                }
            }
            sort_farthest_first(&mut internal);
            for (c, lb) in internal {
                if lb <= *best_t {
                    stack.push((c, lb));
                }
            }
        }
    }
}

/// Stable descending sort of at most four `(child, lower bound)` entries.
#[inline]
fn sort_farthest_first(lanes: &mut [(u32, f64)]) {
    for i in 1..lanes.len() {
        let mut j = i;
        while j > 0 && lanes[j].1.total_cmp(&lanes[j - 1].1).is_gt() {
            lanes.swap(j, j - 1);
            j -= 1;
        }
    }
}

#[derive(Clone, Copy)]
enum RayAxisPrep {
    Planar {
        o_lo: F32x4,
        o_hi: F32x4,
    },
    Pos {
        o_near: F32x4,
        o_far: F32x4,
        inv_lo: F32x4,
        inv_hi: F32x4,
    },
    Neg {
        o_near: F32x4,
        o_far: F32x4,
        inv_lo: F32x4,
        inv_hi: F32x4,
    },
}

impl RayAxisPrep {
    #[inline]
    fn new(o: f64, d: f64, pad: f64) -> Self {
        if d.abs() < 1e-15 {
            Self::Planar {
                o_lo: F32x4::splat(f64_to_f32_down(o - pad)),
                o_hi: F32x4::splat(f64_to_f32_up(o + pad)),
            }
        } else if d > 0.0 {
            let inv = 1.0 / d;
            Self::Pos {
                o_near: F32x4::splat(f64_to_f32_up(o + pad)),
                o_far: F32x4::splat(f64_to_f32_down(o - pad)),
                inv_lo: F32x4::splat(f64_to_f32_down(inv * (1.0 - 2.0e-6))),
                inv_hi: F32x4::splat(f64_to_f32_up(inv * (1.0 + 2.0e-6))),
            }
        } else {
            let neg_inv = 1.0 / (-d);
            Self::Neg {
                o_near: F32x4::splat(f64_to_f32_down(o - pad)),
                o_far: F32x4::splat(f64_to_f32_up(o + pad)),
                inv_lo: F32x4::splat(f64_to_f32_down(neg_inv * (1.0 - 2.0e-6))),
                inv_hi: F32x4::splat(f64_to_f32_up(neg_inv * (1.0 + 2.0e-6))),
            }
        }
    }
}

#[inline]
fn aabb_dist_sq_f64(a: &Aabb, b: &Aabb) -> f64 {
    let dx = (a.min.x - b.max.x).max(b.min.x - a.max.x).max(0.0);
    let dy = (a.min.y - b.max.y).max(b.min.y - a.max.y).max(0.0);
    let dz = (a.min.z - b.max.z).max(b.min.z - a.max.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn ray_aabb_tmin_f64(origin: Vec3, dir: Vec3, bb: &Aabb, best_t: f64, pad: f64) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = best_t;
    for (o, d, bmin, bmax) in [
        (origin.x, dir.x, bb.min.x, bb.max.x),
        (origin.y, dir.y, bb.min.y, bb.max.y),
        (origin.z, dir.z, bb.min.z, bb.max.z),
    ] {
        if d.abs() < 1e-15 {
            if o < bmin - pad || o > bmax + pad {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let mut t0 = (bmin - pad - o) * inv;
            let mut t1 = (bmax + pad - o) * inv;
            if t0 > t1 {
                std::mem::swap(&mut t0, &mut t1);
            }
            tmin = tmin.max(t0);
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    (tmin <= best_t).then_some(tmin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outward_f32_rounding_encloses_exact_f64_across_scales() {
        let samples = [
            0.0,
            -0.0,
            1.0e-300,
            -1.0e-300,
            1.0e-45,
            -1.0e-45,
            1.0 / 3.0,
            -1.0 / 3.0,
            std::f64::consts::PI,
            -std::f64::consts::PI,
            1.0e20,
            -1.0e20,
            1.0e60,
            -1.0e60,
        ];
        for v in samples {
            let lo = f64_to_f32_down(v) as f64;
            let hi = f64_to_f32_up(v) as f64;
            assert!(lo <= v, "down({v}) = {lo} > {v}");
            assert!(hi >= v, "up({v}) = {hi} < {v}");
        }
    }

    #[test]
    fn bvh4_overlap_and_closest_match_brute_force() {
        let boxes: Vec<Aabb> = (0..97)
            .map(|i| {
                let x = ((i * 37) % 29) as f64 * 0.5 - 7.0;
                let y = ((i * 53) % 31) as f64 * 0.5 - 7.5;
                let z = ((i * 71) % 23) as f64 * 0.5 - 5.5;
                Aabb {
                    min: Vec3::new(x, y, z),
                    max: Vec3::new(x + 0.45, y + 0.35, z + 0.55),
                }
            })
            .collect();
        let bvh = Bvh4::build(
            boxes.len(),
            |i| boxes[i],
            |i| boxes[i].min + boxes[i].max,
        );

        let q = Aabb {
            min: Vec3::new(-2.1, -1.8, -3.0),
            max: Vec3::new(3.2, 2.4, 1.7),
        };
        let mut cands = Vec::new();
        bvh.query_aabb(&q, 1e-4, &mut cands);
        for (i, bb) in boxes.iter().enumerate() {
            if bb.overlaps(&q, 1e-4) {
                assert!(
                    cands.contains(&(i as u32)),
                    "Bvh4 missed overlapping box {i}"
                );
            }
        }

        let probe = Aabb {
            min: Vec3::new(4.123, -3.456, 2.789),
            max: Vec3::new(4.123, -3.456, 2.789),
        };
        let exact_best = boxes
            .iter()
            .map(|bb| aabb_dist_sq_f64(&probe, bb))
            .fold(f64::INFINITY, f64::min);
        let mut bvh_best = f64::INFINITY;
        bvh.traverse_closest(&probe, &mut bvh_best, false, |leaf, best| {
            for &idx in leaf {
                let d2 = aabb_dist_sq_f64(&probe, &boxes[idx as usize]);
                if d2 < *best {
                    *best = d2;
                }
            }
            false
        });
        assert!(
            (bvh_best - exact_best).abs() <= 1e-12,
            "bvh_best={bvh_best} exact_best={exact_best}"
        );
    }
}
