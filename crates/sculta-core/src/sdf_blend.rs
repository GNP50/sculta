//! Pure-Rust Localized Signed Distance Field (SDF) Smooth Boolean Blending
//! ("Fillet Any Boolean": `smooth_add`, `smooth_cut`, `smooth_intersect`).
//!
//! Combines Sculta's fast exact X-scanline Jordan-curve sign rasterizer with `Bvh4`
//! exact triangle distances, C¹ polynomial smooth-min/max blending (`k = radius`),
//! `Q_3` manifold topology guarantee (`WT=ok NM=0 B=0`), and Newton-Raphson zero-level
//! surface projection for smooth organic/cast fillets without external dependencies.

use crate::bvh4::Bvh4;
use crate::invariants::MeshInvariants;
use crate::math::{Aabb, Vec3};
use crate::mesh::PolyMesh;
use crate::spatial::closest_pt_on_tri;
use smallvec::smallvec;

/// Smooth SDF boolean operation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmoothBoolOp {
    /// Smooth filleted union (`smin(da, db, radius)`).
    Union,
    /// Smooth filleted difference (`smax(da, -db, radius)`).
    Difference,
    /// Smooth filleted intersection (`smax(da, db, radius)`).
    Intersection,
}

#[inline]
fn aabb_contains(bb: &Aabb, p: Vec3) -> bool {
    p.x >= bb.min.x
        && p.x <= bb.max.x
        && p.y >= bb.min.y
        && p.y <= bb.max.y
        && p.z >= bb.min.z
        && p.z <= bb.max.z
}

struct SdfMesh {
    tris: Vec<[Vec3; 3]>,
    tri_aabbs: Vec<Aabb>,
    bvh: Bvh4,
    bounds: Aabb,
}

impl SdfMesh {
    fn build(mesh: &PolyMesh) -> Result<Self, String> {
        let mut tris = Vec::with_capacity(mesh.faces.len() * 2);
        let mut tri_aabbs = Vec::with_capacity(mesh.faces.len() * 2);
        let mut bounds = Aabb::empty();
        for fi in 0..mesh.faces.len() {
            for [ia, ib, ic] in mesh.triangulate_face(fi) {
                let a = mesh.verts[ia];
                let b = mesh.verts[ib];
                let c = mesh.verts[ic];
                let ab = Aabb {
                    min: a.min(b).min(c),
                    max: a.max(b).max(c),
                };
                bounds.min = bounds.min.min(ab.min);
                bounds.max = bounds.max.max(ab.max);
                tris.push([a, b, c]);
                tri_aabbs.push(ab);
            }
        }
        if tris.is_empty() {
            return Err("smooth boolean: empty mesh".into());
        }
        let bvh = Bvh4::build(tri_aabbs.len(), |i| tri_aabbs[i], |i| tri_aabbs[i].center());
        Ok(Self {
            tris,
            tri_aabbs,
            bvh,
            bounds,
        })
    }

    #[inline]
    fn unsigned_dist(&self, p: Vec3) -> f64 {
        self.unsigned_dist_within(p, f64::INFINITY)
    }

    /// [`Self::unsigned_dist`] given an upper bound on the answer, which prunes the search. A
    /// bound that turns out too small falls back to the unbounded search.
    fn unsigned_dist_within(&self, p: Vec3, bound: f64) -> f64 {
        let pbb = Aabb { min: p, max: p };
        let start_d2 = bound * bound;
        let mut best_d2 = start_d2;
        self.bvh
            .traverse_closest(&pbb, &mut best_d2, false, |leaf, cur| {
                for &ti in leaf {
                    let ab = &self.tri_aabbs[ti as usize];
                    let dx = (ab.min.x - p.x).max(p.x - ab.max.x).max(0.0);
                    let dy = (ab.min.y - p.y).max(p.y - ab.max.y).max(0.0);
                    let dz = (ab.min.z - p.z).max(p.z - ab.max.z).max(0.0);
                    if dx * dx + dy * dy + dz * dz >= *cur {
                        continue;
                    }
                    let t = &self.tris[ti as usize];
                    let q = closest_pt_on_tri(p, t[0], t[1], t[2]);
                    let d2 = (q - p).len_sq();
                    if d2 < *cur {
                        *cur = d2;
                    }
                }
                false
            });
        if best_d2 >= start_d2 && start_d2 < f64::INFINITY {
            return self.unsigned_dist_within(p, f64::INFINITY);
        }
        best_d2.sqrt()
    }

    /// Exact point-in-solid parity using +X raycast against BVH (jittered to avoid vertex/edge grazes).
    fn is_inside_point(&self, p: Vec3) -> bool {
        if !aabb_contains(&self.bounds, p) {
            return false;
        }
        let py = p.y + 1.137e-9;
        let pz = p.z + 2.713e-9;
        let ray_bb = Aabb {
            min: Vec3::new(p.x, py, pz),
            max: Vec3::new(self.bounds.max.x + 1e-6, py, pz),
        };
        let mut cands = Vec::new();
        self.bvh.query_aabb(&ray_bb, 0.0, &mut cands);
        let mut winding = 0i32;
        for ti in cands {
            let [v0, v1, v2] = self.tris[ti as usize];
            let d1y = v1.y - v0.y;
            let d1z = v1.z - v0.z;
            let d2y = v2.y - v0.y;
            let d2z = v2.z - v0.z;
            let det = d1y * d2z - d1z * d2y;
            if det.abs() < 1e-18 {
                continue;
            }
            let ry = py - v0.y;
            let rz = pz - v0.z;
            let inv = 1.0 / det;
            let u = (ry * d2z - rz * d2y) * inv;
            let v = (d1y * rz - d1z * ry) * inv;
            if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                let x_hit = v0.x + u * (v1.x - v0.x) + v * (v2.x - v0.x);
                if x_hit > p.x {
                    winding += if det < 0.0 { 1 } else { -1 };
                }
            }
        }
        winding != 0
    }

    #[inline]
    fn signed_dist(&self, p: Vec3) -> f64 {
        let d = self.unsigned_dist(p);
        if self.is_inside_point(p) {
            -d
        } else {
            d
        }
    }
}

/// Fast X-scanline Jordan-curve inside/outside grid for a triangle list (same O(T*proj + N^3)
/// method as `remesh_voxel`, avoiding per-grid-point raycasts!).
fn rasterize_inside_grid(
    tris: &[[Vec3; 3]],
    origin: Vec3,
    nx: usize,
    ny: usize,
    nz: usize,
    h: f64,
) -> Vec<bool> {
    let inv_h = 1.0 / h;
    let eps_y = 1.137e-7 * h;
    let eps_z = 2.713e-7 * h;
    let mut scanlines: Vec<Vec<(f64, i32)>> = vec![Vec::new(); ny * nz];

    for &[v0, v1, v2] in tris {
        let min_y = v0.y.min(v1.y).min(v2.y);
        let max_y = v0.y.max(v1.y).max(v2.y);
        let min_z = v0.z.min(v1.z).min(v2.z);
        let max_z = v0.z.max(v1.z).max(v2.z);
        let y_lo =
            (((min_y - origin.y) * inv_h).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let y_hi =
            (((max_y - origin.y) * inv_h).ceil() as isize).clamp(0, ny as isize - 1) as usize;
        let z_lo =
            (((min_z - origin.z) * inv_h).floor() as isize).clamp(0, nz as isize - 1) as usize;
        let z_hi =
            (((max_z - origin.z) * inv_h).ceil() as isize).clamp(0, nz as isize - 1) as usize;

        let d1y = v1.y - v0.y;
        let d1z = v1.z - v0.z;
        let d2y = v2.y - v0.y;
        let d2z = v2.z - v0.z;
        let det = d1y * d2z - d1z * d2y;
        if det.abs() < 1e-18 {
            continue;
        }
        let inv_det = 1.0 / det;
        let d1x = v1.x - v0.x;
        let d2x = v2.x - v0.x;
        let delta = if det < 0.0 { 1 } else { -1 };

        let a_u = d2z * inv_det;
        let b_u = -d2y * inv_det;
        let a_v = -d1z * inv_det;
        let b_v = d1y * inv_det;
        let du_dy = a_u * h;
        let dv_dy = a_v * h;
        let ry0 = (origin.y + eps_y - v0.y) + (y_lo as f64) * h;
        let rz_base = origin.z + eps_z - v0.z;
        let u_base = ry0 * a_u;
        let v_base = ry0 * a_v;

        for iz in z_lo..=z_hi {
            let rz = rz_base + (iz as f64) * h;
            let mut u = u_base + rz * b_u;
            let mut v = v_base + rz * b_v;
            let row = iz * ny;
            for iy in y_lo..=y_hi {
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    let x_hit = v0.x + u * d1x + v * d2x;
                    scanlines[row + iy].push((x_hit, delta));
                }
                u += du_dy;
                v += dv_dy;
            }
        }
    }

    let mut inside = vec![false; nx * ny * nz];
    for iz in 1..(nz - 1) {
        let row_off = iz * ny;
        for iy in 1..(ny - 1) {
            let xs = &mut scanlines[row_off + iy];
            if xs.len() < 2 {
                continue;
            }
            xs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let base = (iz * ny + iy) * nx;
            let mut winding = 0i32;
            for k in 0..(xs.len() - 1) {
                winding += xs[k].1;
                if winding != 0 {
                    let ix0 = (((xs[k].0 - origin.x) * inv_h).ceil() as isize)
                        .clamp(1, nx as isize - 2) as usize;
                    let ix1 = (((xs[k + 1].0 - origin.x) * inv_h).floor() as isize)
                        .clamp(1, nx as isize - 2) as usize;
                    if ix0 <= ix1 {
                        for ix in ix0..=ix1 {
                            inside[base + ix] = true;
                        }
                    }
                }
            }
        }
    }
    inside
}

/// C¹ quadratic polynomial smooth-min with exact finite support `|a - b| < k`.
#[inline]
fn smin_poly(a: f64, b: f64, k: f64) -> f64 {
    if k <= 1e-12 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn combine_sdf(da: f64, db: f64, op: SmoothBoolOp, k: f64) -> f64 {
    match op {
        SmoothBoolOp::Union => smin_poly(da, db, k),
        SmoothBoolOp::Difference => -smin_poly(-da, db, k),
        SmoothBoolOp::Intersection => -smin_poly(-da, -db, k),
    }
}

const fn is_connected_q3(sub: u8) -> bool {
    if sub == 0 {
        return true;
    }
    let start = sub.trailing_zeros() as u8;
    let mut vis = 1u8 << start;
    let mut frontier = vis;
    while frontier != 0 {
        let mut next = 0u8;
        let mut f = frontier;
        while f != 0 {
            let c = f.trailing_zeros() as u8;
            f &= f - 1;
            next |= (1u8 << (c ^ 1)) | (1u8 << (c ^ 2)) | (1u8 << (c ^ 4));
        }
        frontier = next & sub & !vis;
        vis |= frontier;
    }
    vis == sub
}

const MANIFOLD_MASK: [bool; 256] = {
    let mut tbl = [false; 256];
    let mut m = 0usize;
    while m < 256 {
        let b = m as u8;
        tbl[m] = b == 0 || b == 255 || (is_connected_q3(b) && is_connected_q3(!b));
        m += 1;
    }
    tbl
};

/// Execute a smooth SDF boolean (`Union`, `Difference`, or `Intersection`) between `a` and `b`
/// with smooth fillet radius `radius`.
///
/// - `voxel_size`: `0.0` selects an automatic resolution from `radius` and bounding-box scale.
/// - Returns a guaranteed watertight, zero-non-manifold (`WT=ok NM=0 B=0`) `PolyMesh`.
///
/// # Errors
/// Returns an error if `radius < 0`, `voxel_size < 0`, either mesh is empty, or the smooth
/// boolean produces an empty solid.
pub fn smooth_boolean(
    a: &PolyMesh,
    b: &PolyMesh,
    op: SmoothBoolOp,
    radius: f64,
    voxel_size: f64,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!(
            "smooth boolean: radius must be finite and >= 0 (got {radius})"
        ));
    }
    if !voxel_size.is_finite() || voxel_size < 0.0 {
        return Err(format!(
            "smooth boolean: voxel_size must be finite and >= 0 (got {voxel_size})"
        ));
    }
    let sdf_a = SdfMesh::build(a)?;
    let sdf_b = SdfMesh::build(b)?;

    // Domain bounds depend on the operation: Difference and Intersection live inside A's bounds!
    let pad = radius * 1.25;
    let domain = match op {
        SmoothBoolOp::Union => Aabb {
            min: sdf_a.bounds.min.min(sdf_b.bounds.min) - Vec3::splat(pad),
            max: sdf_a.bounds.max.max(sdf_b.bounds.max) + Vec3::splat(pad),
        },
        SmoothBoolOp::Difference => Aabb {
            min: sdf_a.bounds.min - Vec3::splat(pad * 0.5),
            max: sdf_a.bounds.max + Vec3::splat(pad * 0.5),
        },
        SmoothBoolOp::Intersection => Aabb {
            min: sdf_a.bounds.min.max(sdf_b.bounds.min) - Vec3::splat(pad),
            max: sdf_a.bounds.max.min(sdf_b.bounds.max) + Vec3::splat(pad),
        },
    };
    let sz = domain.size();
    if sz.x <= 1e-12 || sz.y <= 1e-12 || sz.z <= 1e-12 {
        return Err("smooth boolean: empty domain".into());
    }
    let max_axis = sz.x.max(sz.y).max(sz.z);
    let diag = sz.len();

    let mut h = if voxel_size > 1e-6 {
        voxel_size
    } else if radius > 1e-6 {
        (radius / 2.5).clamp(max_axis / 72.0, diag / 28.0)
    } else {
        diag / 32.0
    };
    if max_axis / h > 96.0 {
        h = max_axis / 96.0;
    }

    let nx = ((sz.x / h).ceil() as usize + 5).max(6);
    let ny = ((sz.y / h).ceil() as usize + 5).max(6);
    let nz = ((sz.z / h).ceil() as usize + 5).max(6);
    let center = domain.center();
    let origin = Vec3::new(
        center.x - 0.5 * ((nx - 1) as f64) * h,
        center.y - 0.5 * ((ny - 1) as f64) * h,
        center.z - 0.5 * ((nz - 1) as f64) * h,
    );

    // 1. Fast exact sign grids via X-scanline parity.
    let in_a = rasterize_inside_grid(&sdf_a.tris, origin, nx, ny, nz, h);
    let in_b = rasterize_inside_grid(&sdf_b.tris, origin, nx, ny, nz, h);

    // 2. Evaluate exact combined SDF on grid points that can affect the zero-isosurface:
    //    any point adjacent to a sign boundary OR inside the smooth blend overlap band.
    let k = radius * 2.0; // so `smin_poly` fillet radius matches intuitive geometric radius `radius`
    let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let total = nx * ny * nz;
    let mut phi = vec![0.0f64; total];
    let mut inside = vec![false; total];

    let blend_box = Aabb {
        min: sdf_a.bounds.min.max(sdf_b.bounds.min) - Vec3::splat(k + 2.0 * h),
        max: sdf_a.bounds.max.min(sdf_b.bounds.max) + Vec3::splat(k + 2.0 * h),
    };
    let near_a_box = Aabb {
        min: sdf_a.bounds.min - Vec3::splat(2.0 * h),
        max: sdf_a.bounds.max + Vec3::splat(2.0 * h),
    };
    let near_b_box = Aabb {
        min: sdf_b.bounds.min - Vec3::splat(2.0 * h),
        max: sdf_b.bounds.max + Vec3::splat(2.0 * h),
    };

    let has_neighbor_flip = |grid: &[bool], x: usize, y: usize, z: usize| -> bool {
        let c = grid[idx3(x, y, z)];
        for dz in -1isize..=1 {
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let nx_i = (x as isize + dx).clamp(0, nx as isize - 1) as usize;
                    let ny_i = (y as isize + dy).clamp(0, ny as isize - 1) as usize;
                    let nz_i = (z as isize + dz).clamp(0, nz as isize - 1) as usize;
                    if grid[idx3(nx_i, ny_i, nz_i)] != c {
                        return true;
                    }
                }
            }
        }
        false
    };

    for z in 1..(nz - 1) {
        let pz = origin.z + (z as f64) * h;
        for y in 1..(ny - 1) {
            let py = origin.y + (y as f64) * h;
            // Distances at the last evaluated point of this row: the distance field is
            // 1-Lipschitz, so they bound the next point's distances by the step between them.
            let mut last: Option<(f64, f64, f64)> = None;
            for x in 1..(nx - 1) {
                let px = origin.x + (x as f64) * h;
                let p = Vec3::new(px, py, pz);
                let id = idx3(x, y, z);
                let ia = in_a[id];
                let ib = in_b[id];
                let in_blend = aabb_contains(&blend_box, p);
                let near_surf = in_blend
                    || (aabb_contains(&near_a_box, p) && has_neighbor_flip(&in_a, x, y, z))
                    || (aabb_contains(&near_b_box, p) && has_neighbor_flip(&in_b, x, y, z));

                let val = if near_surf {
                    let bound = |d: f64, step: f64| (d + step) * (1.0 + 1e-9) + 1e-9 * h;
                    let (bound_a, bound_b) = last
                        .map_or((f64::INFINITY, f64::INFINITY), |(lx, da, db)| {
                            (bound(da, px - lx), bound(db, px - lx))
                        });
                    let da_abs = sdf_a.unsigned_dist_within(p, bound_a);
                    let db_abs = sdf_b.unsigned_dist_within(p, bound_b);
                    last = Some((px, da_abs, db_abs));
                    let da = if ia { -da_abs } else { da_abs };
                    let db = if ib { -db_abs } else { db_abs };
                    combine_sdf(da, db, op, k)
                } else {
                    let raw_in = match op {
                        SmoothBoolOp::Union => ia || ib,
                        SmoothBoolOp::Difference => ia && !ib,
                        SmoothBoolOp::Intersection => ia && ib,
                    };
                    if raw_in {
                        -10.0 * h
                    } else {
                        10.0 * h
                    }
                };
                phi[id] = val;
                inside[id] = val <= 0.0;
            }
        }
    }
    // Keep outer boundary strictly outside (`phi > 0`, `inside = false`) so B=0 is guaranteed.
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                if x == 0 || y == 0 || z == 0 || x == nx - 1 || y == ny - 1 || z == nz - 1 {
                    let id = idx3(x, y, z);
                    phi[id] = 10.0 * h;
                    inside[id] = false;
                }
            }
        }
    }

    // 3. Monotone Q_3 manifold topology repair (guarantees 0 non-manifold edges & 0 pinch verts).
    let max_passes = (nx + ny + nz).max(64);
    for _ in 0..max_passes {
        let mut changed = false;
        for z in 0..(nz - 1) {
            let z0_in = z >= 1 && z <= nz - 2;
            let z1_in = z < nz - 2;
            for y in 0..(ny - 1) {
                let y0_in = y >= 1 && y <= ny - 2;
                let y1_in = y < ny - 2;
                for x in 0..(nx - 1) {
                    let mut mask = 0u8;
                    if inside[idx3(x, y, z)] {
                        mask |= 1;
                    }
                    if inside[idx3(x + 1, y, z)] {
                        mask |= 2;
                    }
                    if inside[idx3(x, y + 1, z)] {
                        mask |= 4;
                    }
                    if inside[idx3(x + 1, y + 1, z)] {
                        mask |= 8;
                    }
                    if inside[idx3(x, y, z + 1)] {
                        mask |= 16;
                    }
                    if inside[idx3(x + 1, y, z + 1)] {
                        mask |= 32;
                    }
                    if inside[idx3(x, y + 1, z + 1)] {
                        mask |= 64;
                    }
                    if inside[idx3(x + 1, y + 1, z + 1)] {
                        mask |= 128;
                    }
                    if MANIFOLD_MASK[mask as usize] {
                        continue;
                    }
                    let x0_in = x >= 1 && x <= nx - 2;
                    let x1_in = x < nx - 2;
                    let mut interior = 0u8;
                    if x0_in && y0_in && z0_in {
                        interior |= 1;
                    }
                    if x1_in && y0_in && z0_in {
                        interior |= 2;
                    }
                    if x0_in && y1_in && z0_in {
                        interior |= 4;
                    }
                    if x1_in && y1_in && z0_in {
                        interior |= 8;
                    }
                    if x0_in && y0_in && z1_in {
                        interior |= 16;
                    }
                    if x1_in && y0_in && z1_in {
                        interior |= 32;
                    }
                    if x0_in && y1_in && z1_in {
                        interior |= 64;
                    }
                    if x1_in && y1_in && z1_in {
                        interior |= 128;
                    }
                    let avail = interior & !mask;
                    let mut best_add = avail;
                    let mut best_cnt = avail.count_ones() + 1;
                    let mut sub = avail;
                    while sub != 0 {
                        let cnt = sub.count_ones();
                        if cnt <= best_cnt
                            && MANIFOLD_MASK[(mask | sub) as usize]
                            && (cnt < best_cnt || sub < best_add)
                        {
                            best_cnt = cnt;
                            best_add = sub;
                        }
                        sub = (sub - 1) & avail;
                    }
                    if best_add != 0 {
                        if best_add & 1 != 0 {
                            inside[idx3(x, y, z)] = true;
                        }
                        if best_add & 2 != 0 {
                            inside[idx3(x + 1, y, z)] = true;
                        }
                        if best_add & 4 != 0 {
                            inside[idx3(x, y + 1, z)] = true;
                        }
                        if best_add & 8 != 0 {
                            inside[idx3(x + 1, y + 1, z)] = true;
                        }
                        if best_add & 16 != 0 {
                            inside[idx3(x, y, z + 1)] = true;
                        }
                        if best_add & 32 != 0 {
                            inside[idx3(x + 1, y, z + 1)] = true;
                        }
                        if best_add & 64 != 0 {
                            inside[idx3(x, y + 1, z + 1)] = true;
                        }
                        if best_add & 128 != 0 {
                            inside[idx3(x + 1, y + 1, z + 1)] = true;
                        }
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // 4. Surface Nets dual vertex placement + Newton projection onto exact smooth SDF f(p)=0!
    let eval_exact = |p: Vec3| -> f64 {
        let da = sdf_a.signed_dist(p);
        let db = sdf_b.signed_dist(p);
        combine_sdf(da, db, op, k)
    };

    let mut out = PolyMesh::new();
    out.materials = a.materials.clone();
    let b_mat_offset = out.materials.len() as u16;
    out.materials.extend(b.materials.iter().cloned());
    out.smooth_angle_deg = a.smooth_angle_deg;
    out.weighted_normals = a.weighted_normals;

    let mut cell_vert = vec![u32::MAX; total];
    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    for z in 0..(nz - 1) {
        let pz0 = origin.z + (z as f64) * h;
        for y in 0..(ny - 1) {
            let py0 = origin.y + (y as f64) * h;
            for x in 0..(nx - 1) {
                let c_ids = [
                    idx3(x, y, z),
                    idx3(x + 1, y, z),
                    idx3(x, y + 1, z),
                    idx3(x + 1, y + 1, z),
                    idx3(x, y, z + 1),
                    idx3(x + 1, y, z + 1),
                    idx3(x, y + 1, z + 1),
                    idx3(x + 1, y + 1, z + 1),
                ];
                let mut mask = 0u8;
                for (bit, &cid) in c_ids.iter().enumerate() {
                    if inside[cid] {
                        mask |= 1u8 << bit;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let px0 = origin.x + (x as f64) * h;
                let corners = [
                    Vec3::new(px0, py0, pz0),
                    Vec3::new(px0 + h, py0, pz0),
                    Vec3::new(px0, py0 + h, pz0),
                    Vec3::new(px0 + h, py0 + h, pz0),
                    Vec3::new(px0, py0, pz0 + h),
                    Vec3::new(px0 + h, py0, pz0 + h),
                    Vec3::new(px0, py0 + h, pz0 + h),
                    Vec3::new(px0 + h, py0 + h, pz0 + h),
                ];
                let mut sum = Vec3::ZERO;
                let mut cnt = 0usize;
                for &(ea, eb) in &CUBE_EDGES {
                    if ((mask >> ea) & 1) != ((mask >> eb) & 1) {
                        let fa = phi[c_ids[ea]];
                        let fb = phi[c_ids[eb]];
                        let denom = fa - fb;
                        let t = if denom.abs() > 1e-12 {
                            (fa / denom).clamp(0.05, 0.95)
                        } else {
                            0.5
                        };
                        sum += corners[ea].lerp(corners[eb], t);
                        cnt += 1;
                    }
                }
                let mut p = sum * (1.0 / (cnt as f64));

                // 2 Newton-Raphson projection steps onto exact smooth SDF zero-isosurface (clamped to cell).
                let eps_g = h * 0.05;
                let inv_2eps = 0.5 / eps_g;
                for _ in 0..2 {
                    let f0 = eval_exact(p);
                    if f0.abs() < h * 1e-4 {
                        break;
                    }
                    let gx = (eval_exact(p + Vec3::new(eps_g, 0.0, 0.0))
                        - eval_exact(p - Vec3::new(eps_g, 0.0, 0.0)))
                        * inv_2eps;
                    let gy = (eval_exact(p + Vec3::new(0.0, eps_g, 0.0))
                        - eval_exact(p - Vec3::new(0.0, eps_g, 0.0)))
                        * inv_2eps;
                    let gz = (eval_exact(p + Vec3::new(0.0, 0.0, eps_g))
                        - eval_exact(p - Vec3::new(0.0, 0.0, eps_g)))
                        * inv_2eps;
                    let g = Vec3::new(gx, gy, gz);
                    let g2 = g.len_sq();
                    if g2 < 1e-12 {
                        break;
                    }
                    let step = g * (f0 / g2);
                    let max_step = h * 0.45;
                    let sl = step.len();
                    let clamped_step = if sl > max_step {
                        step * (max_step / sl)
                    } else {
                        step
                    };
                    let cand = p - clamped_step;
                    p = Vec3::new(
                        cand.x.clamp(px0 + h * 0.02, px0 + h * 0.98),
                        cand.y.clamp(py0 + h * 0.02, py0 + h * 0.98),
                        cand.z.clamp(pz0 + h * 0.02, pz0 + h * 0.98),
                    );
                }

                let vi = out.add_vert(p) as u32;
                cell_vert[c_ids[0]] = vi;
            }
        }
    }

    // 5. Emit Surface Nets dual quads across every interior sign-change grid edge.
    let has_mats = !out.materials.is_empty();
    let pick_mat = |verts: &[Vec3], quad: [usize; 4]| -> u16 {
        if !has_mats {
            return 0;
        }
        let c = (verts[quad[0]] + verts[quad[1]] + verts[quad[2]] + verts[quad[3]]) * 0.25;
        let da = sdf_a.unsigned_dist(c);
        let db = sdf_b.unsigned_dist(c);
        if db < da && !b.materials.is_empty() {
            b_mat_offset
        } else {
            0
        }
    };

    let mut emit_quad = |q: [u32; 4], flip: bool| {
        if q.contains(&u32::MAX) {
            return;
        }
        let ring = if flip {
            [q[0] as usize, q[3] as usize, q[2] as usize, q[1] as usize]
        } else {
            [q[0] as usize, q[1] as usize, q[2] as usize, q[3] as usize]
        };
        let mid = pick_mat(&out.verts, ring);
        let fi = out.add_face(
            smallvec![ring[0], ring[1], ring[2], ring[3]],
            op_id,
            Some("smooth"),
        );
        out.faces[fi].mat_id = mid;
    };

    for z in 1..(nz - 1) {
        for y in 1..(ny - 1) {
            for x in 1..(nx - 1) {
                let c0 = inside[idx3(x, y, z)];
                // +X edge
                if x + 1 < nx - 1 {
                    let c1 = inside[idx3(x + 1, y, z)];
                    if c0 != c1 {
                        let q = [
                            cell_vert[idx3(x, y - 1, z - 1)],
                            cell_vert[idx3(x, y, z - 1)],
                            cell_vert[idx3(x, y, z)],
                            cell_vert[idx3(x, y - 1, z)],
                        ];
                        emit_quad(q, !c0);
                    }
                }
                // +Y edge
                if y + 1 < ny - 1 {
                    let c1 = inside[idx3(x, y + 1, z)];
                    if c0 != c1 {
                        let q = [
                            cell_vert[idx3(x - 1, y, z - 1)],
                            cell_vert[idx3(x - 1, y, z)],
                            cell_vert[idx3(x, y, z)],
                            cell_vert[idx3(x, y, z - 1)],
                        ];
                        emit_quad(q, !c0);
                    }
                }
                // +Z edge
                if z + 1 < nz - 1 {
                    let c1 = inside[idx3(x, y, z + 1)];
                    if c0 != c1 {
                        let q = [
                            cell_vert[idx3(x - 1, y - 1, z)],
                            cell_vert[idx3(x, y - 1, z)],
                            cell_vert[idx3(x, y, z)],
                            cell_vert[idx3(x - 1, y, z)],
                        ];
                        emit_quad(q, !c0);
                    }
                }
            }
        }
    }

    if out.faces.is_empty() {
        return Err("smooth boolean produced an empty mesh".into());
    }
    let inv = MeshInvariants::compute(&out);
    if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
        out.flip_winding();
    }
    Ok(out)
}
