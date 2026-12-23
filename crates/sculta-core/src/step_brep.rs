//! Polyhedral-witnessed implicit lifting for pure-Rust analytic B-Rep STEP (ISO 10303-21 AP214).
//!
//! Sculta's watertight [`PolyMesh`] serves as a certified topological homotopy witness:
//! 1. Each mesh face carries an optional [`SurfaceRef`] into [`PolyMesh::surfaces`].
//! 2. Faces are validated geometrically against their analytic surface and clustered across
//!    manifold edges into topological B-Rep face regions (untagged faces stay planar facets).
//! 3. Boundary half-edges between distinct regions form maximal chains whose corner vertices are
//!    snapped via 3×3 Newton-Raphson (`f_a = f_b = f_c = 0`) and whose edges lift to closed-form
//!    `LINE`, `CIRCLE`, `ELLIPSE`, or C1 Hermite cubic `B_SPLINE_CURVE_WITH_KNOTS` projected onto
//!    `{f_a = 0, f_b = 0}` via Levenberg-Marquardt damped 2×3 Gauss-Newton.
//! 4. Every `EDGE_CURVE` is shared by exactly two `ORIENTED_EDGE`s with opposite senses (`.T.` /
//!    `.F.`), guaranteeing a watertight `CLOSED_SHELL` / `MANIFOLD_SOLID_BREP` with zero external
//!    CAD kernel dependencies.

use crate::analytic::{
    intersection_tangent, ortho_ref_dir, project_2_surfaces, snap_3_surfaces, AnalyticSurface,
    SurfaceRef,
};
use crate::fasthash::{map_with_capacity, FastMap};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;

/// Table keyed by a directed edge `(from, to)`.
type EdgeMap<V> = FastMap<(usize, usize), V>;

/// Metadata returned when emitting one `MANIFOLD_SOLID_BREP` solid into STEP.
pub(crate) struct StepSolidInfo {
    pub msb_id: usize,
    /// `(advanced_face_entity_id, mesh_mat_id)` for every emitted `ADVANCED_FACE`.
    pub face_mats: Vec<(usize, u16)>,
}

/// Work triangle extracted from `PolyMesh`, carrying validated canonical surface assignment.
struct WorkTri {
    v: [usize; 3],
    surf: Option<SurfaceRef>,
    mat_id: u16,
    /// Non-zero for zero-depth imprinted/split planar regions so coplanar split faces stay
    /// distinct `ADVANCED_FACE`s in STEP instead of merging back across imprinted curves (#793).
    split_id: u32,
}

/// Connected component of triangles sharing one canonical analytic surface (or one untagged facet).
struct BRepRegion {
    surf: Option<SurfaceRef>,
    tris: Vec<usize>,
}

/// Directed maximal boundary chain along a region's perimeter.
#[derive(Clone)]
struct DirChain {
    /// Vertex indices `[v_0, v_1, ..., v_m]`. Closed loops have `v_m == v_0` and `is_closed == true`.
    verts: Vec<usize>,
    is_closed: bool,
    reg_left: usize,
    reg_right: usize,
}

/// Deduplicated undirected B-Rep edge linking two regions.
struct BRepEdge {
    /// Canonical vertex polyline `[v_0, ..., v_m]` (start -> end).
    verts: Vec<usize>,
    is_closed: bool,
    reg_a: usize,
    reg_b: usize,
    step_edge_curve_id: usize,
}

/// Closed sequence of oriented B-Rep edge indices forming one face bound.
struct BRepLoop {
    /// `(edge_idx, same_sense_vs_canonical_edge)`
    edges: Vec<(usize, bool)>,
    /// Representative polyline of snapped/mesh vertices for outer-vs-hole area classification.
    sample_pts: Vec<Vec3>,
}

struct StepWriter<'a> {
    out: &'a mut String,
    next_id: &'a mut usize,
}

impl<'a> StepWriter<'a> {
    #[inline]
    fn alloc(&mut self) -> usize {
        let id = *self.next_id;
        *self.next_id += 1;
        id
    }

    fn point(&mut self, p: Vec3) -> usize {
        let id = self.alloc();
        let _ = writeln!(
            self.out,
            "#{id}=CARTESIAN_POINT('',({:.8},{:.8},{:.8}));",
            clean_zero(p.x),
            clean_zero(p.y),
            clean_zero(p.z),
        );
        id
    }

    fn direction(&mut self, d: Vec3) -> usize {
        let u = if d.len_sq() > 1e-24 {
            d.normalized()
        } else {
            Vec3::X
        };
        let id = self.alloc();
        let _ = writeln!(
            self.out,
            "#{id}=DIRECTION('',({:.8},{:.8},{:.8}));",
            clean_zero(u.x),
            clean_zero(u.y),
            clean_zero(u.z),
        );
        id
    }

    fn axis2(&mut self, origin: Vec3, axis: Vec3, ref_dir: Vec3) -> usize {
        let a = if axis.len_sq() > 1e-24 {
            axis.normalized()
        } else {
            Vec3::Z
        };
        let r = ortho_ref_dir(a, Some(ref_dir));
        let p_id = self.point(origin);
        let a_id = self.direction(a);
        let r_id = self.direction(r);
        let ax_id = self.alloc();
        let _ = writeln!(
            self.out,
            "#{ax_id}=AXIS2_PLACEMENT_3D('',#{p_id},#{a_id},#{r_id});"
        );
        ax_id
    }

    fn vertex_point(&mut self, p: Vec3) -> (usize, usize) {
        let cp_id = self.point(p);
        let vp_id = self.alloc();
        let _ = writeln!(self.out, "#{vp_id}=VERTEX_POINT('',#{cp_id});");
        (cp_id, vp_id)
    }

    fn surface(&mut self, surf: &AnalyticSurface) -> usize {
        match *surf {
            AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                let ax = self.axis2(origin, normal, ref_dir);
                let id = self.alloc();
                let _ = writeln!(self.out, "#{id}=PLANE('',#{ax});");
                id
            }
            AnalyticSurface::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let ax = self.axis2(origin, axis, ref_dir);
                let id = self.alloc();
                let _ = writeln!(self.out, "#{id}=CYLINDRICAL_SURFACE('',#{ax},{radius:.10});");
                id
            }
            AnalyticSurface::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                let ax = self.axis2(origin, axis, ref_dir);
                let id = self.alloc();
                let _ = writeln!(
                    self.out,
                    "#{id}=CONICAL_SURFACE('',#{ax},{base_radius:.10},{semi_angle:.10});"
                );
                id
            }
            AnalyticSurface::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let ax = self.axis2(center, axis, ref_dir);
                let id = self.alloc();
                let _ = writeln!(self.out, "#{id}=SPHERICAL_SURFACE('',#{ax},{radius:.10});");
                id
            }
            AnalyticSurface::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let ax = self.axis2(center, axis, ref_dir);
                let id = self.alloc();
                let _ = writeln!(
                    self.out,
                    "#{id}=TOROIDAL_SURFACE('',#{ax},{major_radius:.10},{minor_radius:.10});"
                );
                id
            }
        }
    }

    fn line_curve(&mut self, cp_start: usize, p_start: Vec3, p_end: Vec3) -> usize {
        let diff = p_end - p_start;
        let dir_id = self.direction(diff);
        let vec_id = self.alloc();
        let _ = writeln!(self.out, "#{vec_id}=VECTOR('',#{dir_id},1.0);");
        let line_id = self.alloc();
        let _ = writeln!(self.out, "#{line_id}=LINE('',#{cp_start},#{vec_id});");
        line_id
    }

    fn circle_curve(&mut self, center: Vec3, axis: Vec3, ref_dir: Vec3, radius: f64) -> usize {
        let ax = self.axis2(center, axis, ref_dir);
        let id = self.alloc();
        let _ = writeln!(self.out, "#{id}=CIRCLE('',#{ax},{radius:.10});");
        id
    }

    fn ellipse_curve(
        &mut self,
        center: Vec3,
        axis: Vec3,
        major_dir: Vec3,
        semi_major: f64,
        semi_minor: f64,
    ) -> usize {
        let ax = self.axis2(center, axis, major_dir);
        let id = self.alloc();
        let _ = writeln!(
            self.out,
            "#{id}=ELLIPSE('',#{ax},{semi_major:.10},{semi_minor:.10});"
        );
        id
    }

    fn write_id_list(&mut self, ids: &[usize]) {
        for (i, &eid) in ids.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            let _ = write!(self.out, "#{eid}");
        }
    }

    fn bspline_cubic_curve(
        &mut self,
        ctrl_pts: &[Vec3],
        knots: &[f64],
        mults: &[usize],
        closed: bool,
    ) -> usize {
        let mut cp_ids = Vec::with_capacity(ctrl_pts.len());
        for &p in ctrl_pts {
            cp_ids.push(self.point(p));
        }
        let closed_flag = if closed { ".T." } else { ".F." };
        let id = self.alloc();
        let _ = write!(self.out, "#{id}=B_SPLINE_CURVE_WITH_KNOTS('',3,(");
        self.write_id_list(&cp_ids);
        let _ = write!(self.out, "),.UNSPECIFIED.,{closed_flag},.F.,(");
        for (i, &m) in mults.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            let _ = write!(self.out, "{m}");
        }
        self.out.push_str("),(");
        for (i, &u) in knots.iter().enumerate() {
            if i > 0 {
                self.out.push(',');
            }
            let _ = write!(self.out, "{u:.10}");
        }
        self.out.push_str("),.UNSPECIFIED.);\n");
        id
    }

    fn edge_curve(&mut self, vp_start: usize, vp_end: usize, curve_id: usize) -> usize {
        let id = self.alloc();
        let _ = writeln!(
            self.out,
            "#{id}=EDGE_CURVE('',#{vp_start},#{vp_end},#{curve_id},.T.);"
        );
        id
    }

    fn oriented_edge(&mut self, ec_id: usize, same_sense: bool) -> usize {
        let id = self.alloc();
        let ss = if same_sense { ".T." } else { ".F." };
        let _ = writeln!(self.out, "#{id}=ORIENTED_EDGE('',*,*,#{ec_id},{ss});");
        id
    }

    fn edge_loop(&mut self, oe_ids: &[usize]) -> usize {
        let id = self.alloc();
        let _ = write!(self.out, "#{id}=EDGE_LOOP('',(");
        self.write_id_list(oe_ids);
        self.out.push_str("));\n");
        id
    }

    fn vertex_loop(&mut self, vp_id: usize) -> usize {
        let id = self.alloc();
        let _ = writeln!(self.out, "#{id}=VERTEX_LOOP('',#{vp_id});");
        id
    }

    fn face_bound(&mut self, loop_id: usize, outer: bool) -> usize {
        let id = self.alloc();
        let kw = if outer {
            "FACE_OUTER_BOUND"
        } else {
            "FACE_BOUND"
        };
        let _ = writeln!(self.out, "#{id}={kw}('',#{loop_id},.T.);");
        id
    }

    fn advanced_face(&mut self, bound_ids: &[usize], surf_id: usize, same_sense: bool) -> usize {
        let id = self.alloc();
        let ss = if same_sense { ".T." } else { ".F." };
        let _ = write!(self.out, "#{id}=ADVANCED_FACE('',(");
        self.write_id_list(bound_ids);
        let _ = writeln!(self.out, "),#{surf_id},{ss});");
        id
    }
}

#[inline]
fn clean_zero(x: f64) -> f64 {
    if x.abs() < 1e-13 { 0.0 } else { x }
}

fn step_escape_str(s: &str) -> String {
    s.chars()
        .map(|c| if c == '\'' || c.is_control() { '_' } else { c })
        .collect()
}

/// Maximum legitimate chord sagitta for a `segs >= 16` polyhedral mesh face split by CSG.
fn surface_validation_tol(surf: &AnalyticSurface, char_len: f64) -> (f64, f64) {
    let base = 1e-4 * char_len;
    // Chord sagitta of an inscribed 16-gon is R * (1 - cos(pi/16)) ~= 0.0192 * R.
    // A CSG split point on a chord face can sit inward by up to ~0.025 * R (negative signed dist)
    // and outward by at most `base`.
    match *surf {
        AnalyticSurface::Plane { .. } => (base, base),
        AnalyticSurface::Cylinder { radius, .. } | AnalyticSurface::Sphere { radius, .. } => {
            (base.max(0.036 * radius), base)
        }
        AnalyticSurface::Cone {
            base_radius,
            semi_angle,
            ..
        } => {
            let eff_r = base_radius.max(char_len * 0.25 * semi_angle.sin());
            (base.max(0.036 * eff_r), base)
        }
        AnalyticSurface::Torus {
            major_radius,
            minor_radius,
            ..
        } => (base.max(0.036 * (major_radius + minor_radius)), base),
    }
}

/// Attempt to lift `mesh` into a watertight analytic B-Rep STEP solid (`MANIFOLD_SOLID_BREP`).
///
/// Returns `Some(msb_entity_id)` when the mesh is closed, manifold, and carries at least one
/// geometrically validated [`AnalyticSurface`]. Returns `None` without mutating `out` or `next_id`
/// if the mesh has no analytic surfaces, is non-manifold/open, or fails geometric lifting
/// verification—allowing callers to fall back seamlessly to faceted planar STEP export.
pub(crate) fn append_analytic_step_solid(
    mesh: &PolyMesh,
    solid_name: &str,
    out: &mut String,
    next_id: &mut usize,
) -> Option<StepSolidInfo> {
    if mesh.verts.is_empty()
        || mesh.faces.is_empty()
        || mesh.surfaces.is_empty()
        || !mesh.faces.iter().any(|f| f.surface.is_some())
    {
        return None;
    }

    let bb = mesh.aabb();
    if !bb.is_valid() {
        return None;
    }
    let char_len = bb.size().len().max(1.0);
    let merge_tol = 1e-6 * char_len;

    // 1. Canonicalize equivalent oriented surfaces (merges coplanar planes & coincident quadrics
    //    from distinct CSG operands into single B-Rep faces).
    let mut canon_surfs: Vec<AnalyticSurface> = Vec::new();
    let (mut canon_planes, mut canon_quadrics): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
    let mut canon_map: HashMap<(u32, bool), SurfaceRef> = HashMap::new();
    let mut canonicalize = |sr: SurfaceRef| -> Option<SurfaceRef> {
        if let Some(&mapped) = canon_map.get(&(sr.id, sr.same_sense)) {
            return Some(mapped);
        }
        let s = *mesh.surfaces.get(sr.id as usize)?;
        if !s.is_valid() {
            return None;
        }
        // A plane only ever matches a plane and a quadric a quadric, so search one list.
        let is_plane = matches!(s, AnalyticSurface::Plane { .. });
        let same_kind = if is_plane { &mut canon_planes } else { &mut canon_quadrics };
        let found = same_kind.iter().copied().find(|&idx| {
            let existing = &canon_surfs[idx as usize];
            if is_plane {
                existing.same_oriented_plane(true, &s, sr.same_sense, merge_tol)
            } else {
                existing.same_oriented_quadric(true, &s, true, merge_tol)
            }
        });
        if let Some(idx) = found {
            let mapped = SurfaceRef::new(idx, is_plane || sr.same_sense);
            canon_map.insert((sr.id, sr.same_sense), mapped);
            return Some(mapped);
        }
        // Normalize Plane so stored normal matches its effective outward orientation (`same_sense = true`).
        let (stored, sense) = match s {
            AnalyticSurface::Plane {
                origin,
                normal,
                ref_dir,
            } if !sr.same_sense => {
                let n = -normal;
                (
                    AnalyticSurface::Plane {
                        origin,
                        normal: n,
                        ref_dir: ortho_ref_dir(n, Some(ref_dir)),
                    },
                    true,
                )
            }
            _ => (s, sr.same_sense),
        };
        let new_id = canon_surfs.len() as u32;
        same_kind.push(new_id);
        canon_surfs.push(stored);
        let mapped = SurfaceRef::new(new_id, sense);
        canon_map.insert((sr.id, sr.same_sense), mapped);
        Some(mapped)
    };

    // Pre-canonicalize all face surface refs so `canon_surfs` can be frozen before validation.
    let face_canon_surfs: Vec<Option<SurfaceRef>> = mesh
        .faces
        .iter()
        .map(|f| f.surface.and_then(&mut canonicalize))
        .collect();
    let canon_surfs = canon_surfs;

    // 2. Triangulate & validate every triangle against its tagged AnalyticSurface.
    let mut tris: Vec<WorkTri> = Vec::with_capacity(mesh.faces.len() * 2);
    let mut any_valid_analytic = false;
    for (fi, canon_sr) in face_canon_surfs.iter().copied().enumerate() {
        for [a, b, c] in mesh.triangulate_face(fi) {
            if a == b || b == c || c == a {
                continue;
            }
            let pa = mesh.verts[a];
            let pb = mesh.verts[b];
            let pc = mesh.verts[c];
            let cross = (pb - pa).cross(pc - pa);
            let cl = cross.len();
            if !cl.is_finite() || cl <= 1e-24 {
                continue;
            }
            let n_tri = cross / cl;
            let centroid = (pa + pb + pc) * (1.0 / 3.0);
            let validated = canon_sr.filter(|sr| {
                let s = &canon_surfs[sr.id as usize];
                let (in_tol, out_tol) = surface_validation_tol(s, char_len);
                let in_band = |p: Vec3| {
                    let d = s.signed_distance(p);
                    d >= -in_tol && d <= out_tol
                };
                let d_ok = in_band(pa) && in_band(pb) && in_band(pc);
                let n_surf = s.oriented_normal(centroid, sr.same_sense);
                d_ok && n_tri.dot(n_surf) > 0.65
            });
            if validated.is_some() {
                any_valid_analytic = true;
            }
            let f = &mesh.faces[fi];
            let split_id = if f.has_tag("imprint") || f.has_tag("imprint_split") {
                f.surface.map_or(0, |sr| sr.id + 1)
            } else {
                0
            };
            tris.push(WorkTri {
                v: [a, b, c],
                surf: validated,
                mat_id: f.mat_id,
                split_id,
            });
        }
    }
    if !any_valid_analytic || tris.len() < 4 {
        return None;
    }

    // 3. Build manifold half-edge table: every directed edge `(u, v)` must appear once with a
    //    unique opposite twin `(v, u)`. Non-manifold/open meshes fall back to faceted STEP.
    let mut half_edge_tri: EdgeMap<usize> = map_with_capacity(tris.len() * 3);
    for (ti, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let u = t.v[k];
            let v = t.v[(k + 1) % 3];
            if half_edge_tri.insert((u, v), ti).is_some() {
                return None;
            }
        }
    }
    for &(u, v) in half_edge_tri.keys() {
        if !half_edge_tri.contains_key(&(v, u)) {
            return None;
        }
    }

    // 4. Cluster connected manifold triangles sharing the same validated `SurfaceRef` into
    //    B-Rep face regions. Untagged (`None`) triangles remain individual planar facets.
    let mut tri_region = vec![usize::MAX; tris.len()];
    let mut regions: Vec<BRepRegion> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    for start in 0..tris.len() {
        if tri_region[start] != usize::MAX {
            continue;
        }
        let reg_id = regions.len();
        let surf = tris[start].surf;
        let split_id = tris[start].split_id;
        if surf.is_none() {
            tri_region[start] = reg_id;
            regions.push(BRepRegion {
                surf: None,
                tris: vec![start],
            });
            continue;
        }
        tri_region[start] = reg_id;
        queue.push_back(start);
        let mut r_tris = Vec::new();
        while let Some(ti) = queue.pop_front() {
            r_tris.push(ti);
            let tv = tris[ti].v;
            for k in 0..3 {
                let nbr = half_edge_tri[&(tv[(k + 1) % 3], tv[k])];
                if tri_region[nbr] == usize::MAX
                    && tris[nbr].surf == surf
                    && tris[nbr].split_id == split_id
                {
                    tri_region[nbr] = reg_id;
                    queue.push_back(nbr);
                }
            }
        }
        regions.push(BRepRegion { surf, tris: r_tris });
    }

    // Buffer into a staging string so any abort leaves caller's `out` and `next_id` untouched.
    let mut stage = String::with_capacity(mesh.verts.len() * 80 + regions.len() * 512 + 512);
    let mut stage_id = *next_id;

    // Special case: closed periodic solid with zero boundary edges (complete Sphere or Torus).
    if regions.len() == 1 {
        if let Some(sr) = regions[0].surf {
            let mut w = StepWriter {
                out: &mut stage,
                next_id: &mut stage_id,
            };
            let default_mat = mesh.faces[0].mat_id;
            let info_opt = match canon_surfs[sr.id as usize] {
                AnalyticSurface::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius,
                } => Some(emit_full_sphere_solid(
                    &mut w,
                    solid_name,
                    center,
                    axis,
                    ref_dir,
                    radius,
                    sr.same_sense,
                    default_mat,
                )),
                AnalyticSurface::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                } => Some(emit_full_torus_solid(
                    &mut w,
                    solid_name,
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius,
                    sr.same_sense,
                    default_mat,
                )),
                _ => None,
            };
            if let Some(info) = info_opt {
                out.push_str(&stage);
                *next_id = stage_id;
                return Some(info);
            }
        }
        return None;
    }

    // 5. Extract all B-Rep boundary half-edges `(u -> v)` where `reg_left != reg_right`.
    //    Store per-region outgoing boundary edges and per-vertex incident region/edge counts.
    let mut boundary_he: BTreeMap<(usize, usize), (usize, usize)> = BTreeMap::new();
    let mut vert_regions: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); mesh.verts.len()];
    let mut vert_undir_deg: Vec<usize> = vec![0; mesh.verts.len()];
    let mut reg_out_edges: Vec<BTreeMap<usize, Vec<usize>>> = vec![BTreeMap::new(); regions.len()];

    for (ti_l, t) in tris.iter().enumerate() {
        let rl = tri_region[ti_l];
        for k in 0..3 {
            let u = t.v[k];
            let v = t.v[(k + 1) % 3];
            let ti_r = half_edge_tri[&(v, u)];
            let rr = tri_region[ti_r];
            if rl != rr {
                boundary_he.insert((u, v), (rl, rr));
                vert_regions[u].insert(rl);
                vert_regions[u].insert(rr);
                vert_regions[v].insert(rl);
                vert_regions[v].insert(rr);
                if u < v {
                    vert_undir_deg[u] += 1;
                    vert_undir_deg[v] += 1;
                }
                reg_out_edges[rl].entry(u).or_default().push(v);
            }
        }
    }
    if boundary_he.is_empty() {
        return None;
    }

    // Helper: given an incoming boundary half-edge `(u -> v)` on region `rl`, walk the manifold
    // triangle fan of `rl` around vertex `v` to find the unique non-crossing outgoing boundary
    // half-edge `(v -> w)` of `rl`.
    let next_boundary_vert = |rl: usize, u: usize, v: usize| -> Option<usize> {
        trace_fan_next(&tris, &half_edge_tri, &tri_region, rl, u, v)
    };

    // 6. Identify true B-Rep topological corner vertices:
    //    - incident to >= 3 distinct regions, OR
    //    - undirected boundary degree != 2 (pinch / saddle vertex), OR
    //    - sharp tangent kink (> ~45 deg) between the two incident boundary chords.
    let mut is_brep_vert = vec![false; mesh.verts.len()];
    for vi in 0..mesh.verts.len() {
        if vert_undir_deg[vi] == 0 {
            continue;
        }
        if vert_regions[vi].len() >= 3 || vert_undir_deg[vi] != 2 {
            is_brep_vert[vi] = true;
            continue;
        }
        // Check turning angle across degree-2 boundary vertex.
        let mut nbrs: [usize; 2] = [0; 2];
        let mut cnt = 0usize;
        for &rl in &vert_regions[vi] {
            if let Some(outs) = reg_out_edges[rl].get(&vi) {
                for &w in outs {
                    if cnt < 2 && (cnt == 0 || nbrs[0] != w) {
                        nbrs[cnt] = w;
                        cnt += 1;
                    }
                }
            }
        }
        if cnt == 2 {
            let d0 = (mesh.verts[vi] - mesh.verts[nbrs[0]]).normalized();
            let d1 = (mesh.verts[nbrs[1]] - mesh.verts[vi]).normalized();
            if d0.dot(d1) < 0.70 {
                is_brep_vert[vi] = true;
            }
        }
    }

    // 7. Trace maximal directed boundary chains for every region, preserving exact manifold loop
    //    ordering around pinch vertices via the triangle-fan successor rule.
    let mut visited_he: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut reg_dir_chains: Vec<Vec<DirChain>> = vec![Vec::new(); regions.len()];

    // 7a. First trace all open chains starting from B-Rep corner vertices.
    for (&(u0, v0), &(rl, rr)) in &boundary_he {
        if !is_brep_vert[u0] || visited_he.contains(&(u0, v0)) {
            continue;
        }
        let mut verts = vec![u0, v0];
        visited_he.insert((u0, v0));
        let mut prev = u0;
        let mut curr = v0;
        let mut is_closed = false;
        while !is_brep_vert[curr] {
            let next = next_boundary_vert(rl, prev, curr)?;
            let &(nrl, nrr) = boundary_he.get(&(curr, next))?;
            if nrl != rl || nrr != rr || visited_he.contains(&(curr, next)) {
                return None;
            }
            visited_he.insert((curr, next));
            verts.push(next);
            prev = curr;
            curr = next;
            if curr == u0 {
                is_closed = true;
                break;
            }
        }
        if curr == u0 {
            is_closed = true;
        }
        reg_dir_chains[rl].push(DirChain {
            verts,
            is_closed,
            reg_left: rl,
            reg_right: rr,
        });
    }

    // 7b. Next trace any remaining closed loops with zero B-Rep corner vertices (e.g., full 360°
    //     cylinder cap circles, through-hole circles, or closed cross-drill SSI loops).
    for (&(u0, v0), &(rl, rr)) in &boundary_he {
        if visited_he.contains(&(u0, v0)) {
            continue;
        }
        let mut verts = vec![u0, v0];
        visited_he.insert((u0, v0));
        let mut prev = u0;
        let mut curr = v0;
        while curr != u0 {
            let next = next_boundary_vert(rl, prev, curr)?;
            let &(nrl, nrr) = boundary_he.get(&(curr, next))?;
            if nrl != rl || nrr != rr || visited_he.contains(&(curr, next)) {
                return None;
            }
            visited_he.insert((curr, next));
            verts.push(next);
            prev = curr;
            curr = next;
        }
        // Canonicalize closed loop start to its minimum mesh vertex index so twin loops on
        // `rl` and `rr` share the exact same single `VERTEX_POINT`!
        let ring = &verts[..verts.len() - 1];
        let min_pos = ring
            .iter()
            .enumerate()
            .min_by_key(|&(_, &vi)| vi)
            .map(|(i, _)| i)?;
        let mut rotated = Vec::with_capacity(verts.len());
        rotated.extend_from_slice(&ring[min_pos..]);
        rotated.extend_from_slice(&ring[..min_pos]);
        rotated.push(ring[min_pos]);
        is_brep_vert[ring[min_pos]] = true;
        reg_dir_chains[rl].push(DirChain {
            verts: rotated,
            is_closed: true,
            reg_left: rl,
            reg_right: rr,
        });
    }

    // 8. Deduplicate directed chains into canonical undirected B-Rep edges shared by twin regions.
    //    Key a directed chain by `(first_half_edge)` and match against its exact reverse twin
    //    `(last_v, second_to_last_v)`!
    let mut he_to_edge: EdgeMap<(usize, bool)> = EdgeMap::default();
    let mut brep_edges: Vec<BRepEdge> = Vec::new();
    let mut reg_oriented_chains: Vec<Vec<(usize, bool, usize, usize)>> =
        vec![Vec::new(); regions.len()];

    for rl in 0..regions.len() {
        for ch in &reg_dir_chains[rl] {
            if ch.verts.len() < 2 {
                return None;
            }
            let first_he = (ch.verts[0], ch.verts[1]);
            let rev_first_he = (ch.verts[ch.verts.len() - 1], ch.verts[ch.verts.len() - 2]);
            let (e_idx, same_sense) = if let Some(&(idx, _)) = he_to_edge.get(&rev_first_he) {
                // Verify twin matches exact reversed vertex sequence.
                let canonical = &brep_edges[idx].verts;
                if canonical.len() != ch.verts.len()
                    || !canonical
                        .iter()
                        .rev()
                        .zip(ch.verts.iter())
                        .all(|(a, b)| a == b)
                {
                    return None;
                }
                he_to_edge.insert(first_he, (idx, false));
                (idx, false)
            } else {
                let idx = brep_edges.len();
                brep_edges.push(BRepEdge {
                    verts: ch.verts.clone(),
                    is_closed: ch.is_closed,
                    reg_a: ch.reg_left,
                    reg_b: ch.reg_right,
                    step_edge_curve_id: 0,
                });
                he_to_edge.insert(first_he, (idx, true));
                (idx, true)
            };
            let v_start = ch.verts[0];
            let v_end = *ch.verts.last()?;
            reg_oriented_chains[rl].push((e_idx, same_sense, v_start, v_end));
        }
    }

    // Verify every single B-Rep edge has exact twin usage (1 `.T.` + 1 `.F.`).
    let mut edge_use_counts = vec![(0u8, 0u8); brep_edges.len()];
    for chains in &reg_oriented_chains {
        for &(e_idx, ss, _, _) in chains {
            if ss {
                edge_use_counts[e_idx].0 += 1;
            } else {
                edge_use_counts[e_idx].1 += 1;
            }
        }
    }
    if edge_use_counts.iter().any(|&(t, f)| t != 1 || f != 1) {
        return None;
    }

    // 9. Snap all B-Rep corner vertices onto their exact analytic surface intersections.
    let mut snapped_vert: HashMap<usize, Vec3> = HashMap::new();
    let max_snap = 0.03 * char_len;
    for vi in 0..mesh.verts.len() {
        if !is_brep_vert[vi] {
            continue;
        }
        let seed = mesh.verts[vi];
        // If this vertex touches ANY untagged planar facet, keep its exact polyhedral position so
        // adjacent planar facets never tilt out of plane.
        let touches_untagged = vert_regions[vi]
            .iter()
            .any(|&ri| regions[ri].surf.is_none());
        if touches_untagged {
            snapped_vert.insert(vi, seed);
            continue;
        }
        // Collect unique analytic surfaces incident to `vi`.
        let mut inc_surfs: Vec<AnalyticSurface> = Vec::new();
        let mut seen_ids: Vec<u32> = Vec::new();
        for &ri in &vert_regions[vi] {
            if let Some(sr) = regions[ri].surf {
                if !seen_ids.contains(&sr.id) {
                    seen_ids.push(sr.id);
                    inc_surfs.push(canon_surfs[sr.id as usize]);
                }
            }
        }
        let p_final = if inc_surfs.len() >= 3 {
            // Pick the 3 best-conditioned incident surfaces maximizing |det([g0, g1, g2])|.
            let mut best_triple: Option<(usize, usize, usize, f64)> = None;
            let k = inc_surfs.len().min(8);
            for a in 0..k {
                let ga = inc_surfs[a].unit_normal(seed);
                for b in (a + 1)..k {
                    let gb = inc_surfs[b].unit_normal(seed);
                    let ab = ga.cross(gb);
                    for (off, sc) in inc_surfs[(b + 1)..k].iter().enumerate() {
                        let c = b + 1 + off;
                        let det = ab.dot(sc.unit_normal(seed)).abs();
                        if best_triple.is_none_or(|bt| det > bt.3) {
                            best_triple = Some((a, b, c, det));
                        }
                    }
                }
            }
            if let Some((ia, ib, ic, _)) = best_triple.filter(|bt| bt.3 > 1e-4) {
                snap_3_surfaces(
                    &inc_surfs[ia],
                    &inc_surfs[ib],
                    &inc_surfs[ic],
                    seed,
                    max_snap,
                )
                .filter(|&p| {
                    inc_surfs
                        .iter()
                        .all(|s| s.signed_distance(p).abs() <= 1e-6 * char_len)
                })
                .unwrap_or(seed)
            } else {
                project_2_surfaces(&inc_surfs[0], &inc_surfs[1], seed, max_snap)
            }
        } else if inc_surfs.len() == 2 {
            project_2_surfaces(&inc_surfs[0], &inc_surfs[1], seed, max_snap)
        } else if inc_surfs.len() == 1 {
            let proj = inc_surfs[0].project_point(seed);
            if (proj - seed).len() <= max_snap {
                proj
            } else {
                seed
            }
        } else {
            seed
        };
        snapped_vert.insert(vi, p_final);
    }

    // 10. Emit STEP VERTEX_POINT entities for every B-Rep corner vertex (in deterministic index order).
    let mut w = StepWriter {
        out: &mut stage,
        next_id: &mut stage_id,
    };
    let mut vert_step_ids: HashMap<usize, (usize, usize)> = HashMap::with_capacity(snapped_vert.len());
    let mut sorted_bverts: Vec<usize> = snapped_vert.keys().copied().collect();
    sorted_bverts.sort_unstable();
    for vi in sorted_bverts {
        let (cp_id, vp_id) = w.vertex_point(snapped_vert[&vi]);
        vert_step_ids.insert(vi, (cp_id, vp_id));
    }

    // 11. Emit STEP EDGE_CURVE entities for every canonical B-Rep edge (LINE / CIRCLE / ELLIPSE /
    //     C1 Hermite cubic B_SPLINE_CURVE_WITH_KNOTS).
    let curve_tol = 2e-4 * char_len;
    let region_plane = |ri: usize| -> Option<AnalyticSurface> {
        let t = &tris[*regions[ri].tris.first()?];
        let p0 = mesh.verts[t.v[0]];
        let p1 = mesh.verts[t.v[1]];
        let p2 = mesh.verts[t.v[2]];
        let n = (p1 - p0).cross(p2 - p0).normalized();
        (n.len_sq() >= 0.5).then(|| AnalyticSurface::Plane {
            origin: p0,
            normal: n,
            ref_dir: ortho_ref_dir(n, Some(p1 - p0)),
        })
    };
    for edge in &mut brep_edges {
        let v_start = edge.verts[0];
        let v_end = *edge.verts.last()?;
        let (cp_start, vp_start) = vert_step_ids[&v_start];
        let (_, vp_end) = vert_step_ids[&v_end];
        let p_start = snapped_vert[&v_start];
        let p_end = snapped_vert[&v_end];

        let surf_a = regions[edge.reg_a]
            .surf
            .map(|sr| canon_surfs[sr.id as usize]);
        let surf_b = regions[edge.reg_b]
            .surf
            .map(|sr| canon_surfs[sr.id as usize]);

        // When an untagged planar facet borders a curved analytic surface, pass its exact facet
        // Plane so the seam edge lifts to an exact Plane∩Quadric CIRCLE/ELLIPSE arc (zero sagitta!).
        let eff_a = surf_a.or_else(|| surf_b.and_then(|_| region_plane(edge.reg_a)));
        let eff_b = surf_b.or_else(|| surf_a.and_then(|_| region_plane(edge.reg_b)));

        let curve_id = lift_edge_curve(
            &mut w,
            mesh,
            &edge.verts,
            edge.is_closed,
            cp_start,
            p_start,
            p_end,
            eff_a.as_ref(),
            eff_b.as_ref(),
            surf_a.is_none() || surf_b.is_none(),
            char_len,
            curve_tol,
        )?;
        edge.step_edge_curve_id = w.edge_curve(vp_start, vp_end, curve_id);
    }

    // 12. Emit STEP surfaces and ADVANCED_FACEs for every B-Rep region.
    let mut canon_surf_step_id: Vec<Option<usize>> = vec![None; canon_surfs.len()];
    let mut face_ids: Vec<usize> = Vec::with_capacity(regions.len());
    let mut face_mats: Vec<(usize, u16)> = Vec::with_capacity(regions.len());

    for (ri, region) in regions.iter().enumerate() {
        // Assemble directed B-Rep chains of `ri` into closed `EDGE_LOOP`s using exact manifold
        // triangle-fan pairing at any pinch vertex.
        let loops = assemble_region_loops(
            ri,
            &reg_dir_chains[ri],
            &reg_oriented_chains[ri],
            &snapped_vert,
            mesh,
            &tris,
            &half_edge_tri,
            &tri_region,
        )?;
        if loops.is_empty() {
            return None;
        }

        // Determine surface entity and outer-bound index.
        let (surf_step_id, same_sense, outer_idx) = if let Some(sr) = region.surf {
            let sid = match canon_surf_step_id[sr.id as usize] {
                Some(id) => id,
                None => {
                    let id = w.surface(&canon_surfs[sr.id as usize]);
                    canon_surf_step_id[sr.id as usize] = Some(id);
                    id
                }
            };
            let surf = &canon_surfs[sr.id as usize];
            let outer_i = pick_outer_loop_index(surf, sr.same_sense, &loops);
            (sid, sr.same_sense, outer_i)
        } else {
            // Untagged single triangle facet -> exact PLANE.
            let t = &tris[region.tris[0]];
            let p0 = mesh.verts[t.v[0]];
            let p1 = mesh.verts[t.v[1]];
            let p2 = mesh.verts[t.v[2]];
            let n = (p1 - p0).cross(p2 - p0).normalized();
            if n.len_sq() < 0.5 {
                return None;
            }
            let pl = AnalyticSurface::Plane {
                origin: p0,
                normal: n,
                ref_dir: ortho_ref_dir(n, Some(p1 - p0)),
            };
            (w.surface(&pl), true, Some(0))
        };

        let mut bound_ids = Vec::with_capacity(loops.len() + 1);
        for (li, lp) in loops.iter().enumerate() {
            let mut oe_ids = Vec::with_capacity(lp.edges.len());
            for &(e_idx, ss) in &lp.edges {
                oe_ids.push(w.oriented_edge(brep_edges[e_idx].step_edge_curve_id, ss));
            }
            let el_id = w.edge_loop(&oe_ids);
            let is_outer = outer_idx == Some(li);
            bound_ids.push(w.face_bound(el_id, is_outer));
        }

        // Conical apex / spherical pole interior singular vertex -> ISO 10303-21 VERTEX_LOOP.
        if let Some(sr) = region.surf {
            if let Some(apex_pt) = find_interior_singular_apex(
                &canon_surfs[sr.id as usize],
                &region.tris,
                &tris,
                mesh,
                &is_brep_vert,
                char_len,
            ) {
                let (_, vp_apex) = w.vertex_point(apex_pt);
                let vl_id = w.vertex_loop(vp_apex);
                bound_ids.push(w.face_bound(vl_id, false));
            }
        }

        let af_id = w.advanced_face(&bound_ids, surf_step_id, same_sense);
        face_ids.push(af_id);
        let dominant_mat = dominant_region_mat(&region.tris, &tris);
        face_mats.push((af_id, dominant_mat));
    }

    if face_ids.is_empty() {
        return None;
    }

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    let _ = write!(w.out, "#{sh_id}=CLOSED_SHELL('',(");
    w.write_id_list(&face_ids);
    w.out.push_str("));\n");
    let _ = writeln!(
        w.out,
        "#{msb_id}=MANIFOLD_SOLID_BREP('{}',#{sh_id});",
        step_escape_str(solid_name)
    );

    out.push_str(&stage);
    *next_id = stage_id;
    Some(StepSolidInfo { msb_id, face_mats })
}

fn dominant_region_mat(region_tris: &[usize], tris: &[WorkTri]) -> u16 {
    let first = region_tris.first().map(|&ti| tris[ti].mat_id).unwrap_or(0);
    if region_tris.iter().all(|&ti| tris[ti].mat_id == first) {
        return first;
    }
    let mut counts: BTreeMap<u16, usize> = BTreeMap::new();
    for &ti in region_tris {
        *counts.entry(tris[ti].mat_id).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(m, _)| m)
        .unwrap_or(first)
}

/// Walk the manifold triangle fan of `rl` around vertex `v`, arriving via interior edge `(u -> v)`,
/// until hitting the outgoing boundary half-edge `(v -> w)` of `rl`.
fn trace_fan_next(
    tris: &[WorkTri],
    half_edge_tri: &EdgeMap<usize>,
    tri_region: &[usize],
    rl: usize,
    mut u: usize,
    v: usize,
) -> Option<usize> {
    let mut ti = *half_edge_tri.get(&(u, v))?;
    for _ in 0..256 {
        if tri_region[ti] != rl {
            return None;
        }
        let tv = tris[ti].v;
        let x = if tv[0] == u && tv[1] == v {
            tv[2]
        } else if tv[1] == u && tv[2] == v {
            tv[0]
        } else if tv[2] == u && tv[0] == v {
            tv[1]
        } else {
            return None;
        };
        let twin_ti = *half_edge_tri.get(&(x, v))?;
        if tri_region[twin_ti] != rl {
            return Some(x);
        }
        u = x;
        ti = twin_ti;
    }
    None
}

/// Assemble a region's directed B-Rep edge chains into disjoint closed `BRepLoop`s.
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn assemble_region_loops(
    rl: usize,
    dir_chains: &[DirChain],
    oriented_chains: &[(usize, bool, usize, usize)],
    snapped_vert: &HashMap<usize, Vec3>,
    mesh: &PolyMesh,
    tris: &[WorkTri],
    half_edge_tri: &EdgeMap<usize>,
    tri_region: &[usize],
) -> Option<Vec<BRepLoop>> {
    let n = dir_chains.len();
    let mut used = vec![false; n];
    // Map `(first_vert, second_vert)` -> chain index for exact fan-driven continuation at pinch verts.
    let mut start_he_to_chain: EdgeMap<usize> = map_with_capacity(n);
    for (ci, ch) in dir_chains.iter().enumerate() {
        start_he_to_chain.insert((ch.verts[0], ch.verts[1]), ci);
    }

    let mut loops = Vec::new();
    for start_ci in 0..n {
        if used[start_ci] {
            continue;
        }
        let mut loop_edges = Vec::new();
        let mut sample_pts = Vec::new();
        let start_v = oriented_chains[start_ci].2;
        let mut ci = start_ci;
        loop {
            if used[ci] {
                return None;
            }
            used[ci] = true;
            let (e_idx, ss, _, v_end) = oriented_chains[ci];
            loop_edges.push((e_idx, ss));
            let cv = &dir_chains[ci].verts;
            for (k, &vi) in cv.iter().enumerate() {
                if k + 1 == cv.len() {
                    continue;
                }
                let pt = snapped_vert.get(&vi).copied().unwrap_or(mesh.verts[vi]);
                sample_pts.push(pt);
            }
            if v_end == start_v {
                break;
            }
            // Find the exact next outgoing half-edge at `v_end` by fanning across `rl`'s triangles.
            let prev_v = cv[cv.len() - 2];
            let next_v = trace_fan_next(tris, half_edge_tri, tri_region, rl, prev_v, v_end)?;
            ci = *start_he_to_chain.get(&(v_end, next_v))?;
        }
        loops.push(BRepLoop {
            edges: loop_edges,
            sample_pts,
        });
    }
    Some(loops)
}

/// Choose which loop on an `ADVANCED_FACE` should be marked `FACE_OUTER_BOUND`.
///
/// For planes, computes 2D signed area around the face's outward normal: the positive-area (CCW)
/// loop with largest area is the outer boundary, while negative-area (CW) loops are inner holes.
/// For curved surfaces, picks the loop with the largest 3D bounding extent.
fn pick_outer_loop_index(
    surf: &AnalyticSurface,
    same_sense: bool,
    loops: &[BRepLoop],
) -> Option<usize> {
    if loops.len() == 1 {
        return Some(0);
    }
    if let AnalyticSurface::Plane {
        origin,
        normal,
        ref_dir,
    } = *surf
    {
        let n = if same_sense { normal } else { -normal };
        let u_ax = ortho_ref_dir(n, Some(ref_dir));
        let v_ax = n.cross(u_ax).normalized();
        let mut best_pos: Option<(usize, f64)> = None;
        for (li, lp) in loops.iter().enumerate() {
            let m = lp.sample_pts.len();
            if m < 3 {
                continue;
            }
            let mut area2 = 0.0;
            for i in 0..m {
                let a = lp.sample_pts[i] - origin;
                let b = lp.sample_pts[(i + 1) % m] - origin;
                let (ax, ay) = (a.dot(u_ax), a.dot(v_ax));
                let (bx, by) = (b.dot(u_ax), b.dot(v_ax));
                area2 += ax * by - ay * bx;
            }
            if area2 > 0.0 && best_pos.is_none_or(|bp| area2 > bp.1) {
                best_pos = Some((li, area2));
            }
        }
        return best_pos.map(|(idx, _)| idx).or(Some(0));
    }

    // Curved surfaces (e.g. cylinder with 2 cap loops + side holes): pick largest spatial span.
    let mut best_i = 0usize;
    let mut best_span = -1.0_f64;
    for (li, lp) in loops.iter().enumerate() {
        let mut bb = crate::math::Aabb::empty();
        for &p in &lp.sample_pts {
            bb.include(p);
        }
        let span = if bb.is_valid() { bb.size().len() } else { 0.0 };
        if span > best_span {
            best_span = span;
            best_i = li;
        }
    }
    Some(best_i)
}

/// Detect an interior singular cone apex (radius == 0) not lying on any boundary edge so it can be
/// emitted as an ISO 10303-21 `VERTEX_LOOP`.
fn find_interior_singular_apex(
    surf: &AnalyticSurface,
    region_tris: &[usize],
    tris: &[WorkTri],
    mesh: &PolyMesh,
    is_brep_vert: &[bool],
    char_len: f64,
) -> Option<Vec3> {
    let AnalyticSurface::Cone {
        origin,
        axis,
        base_radius,
        semi_angle,
        ..
    } = *surf
    else {
        return None;
    };
    let apex = origin - axis * (base_radius / semi_angle.tan());
    let tol = 1e-4 * char_len;
    for &ti in region_tris {
        for &vi in &tris[ti].v {
            if !is_brep_vert[vi] && (mesh.verts[vi] - apex).len() <= tol {
                return Some(apex);
            }
        }
    }
    None
}

/// Lift one B-Rep edge chain onto the exact geometric curve entity (`LINE`, `CIRCLE`, `ELLIPSE`,
/// or C1 Hermite cubic `B_SPLINE_CURVE_WITH_KNOTS`).
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn lift_edge_curve(
    w: &mut StepWriter<'_>,
    mesh: &PolyMesh,
    verts: &[usize],
    is_closed: bool,
    cp_start: usize,
    p_start: Vec3,
    p_end: Vec3,
    surf_a: Option<&AnalyticSurface>,
    surf_b: Option<&AnalyticSurface>,
    has_untagged_side: bool,
    char_len: f64,
    curve_tol: f64,
) -> Option<usize> {
    // Both sides untagged -> straight LINE segment (every untagged triangle edge has len 2).
    let (Some(sa), Some(sb)) = (surf_a, surf_b) else {
        if is_closed || verts.len() > 2 {
            return None;
        }
        return Some(w.line_curve(cp_start, p_start, p_end));
    };

    // Build polyline with snapped endpoints and original interior witnesses.
    let mut poly: Vec<Vec3> = Vec::with_capacity(verts.len());
    for (k, &vi) in verts.iter().enumerate() {
        if k == 0 {
            poly.push(p_start);
        } else if k + 1 == verts.len() {
            poly.push(p_end);
        } else {
            poly.push(mesh.verts[vi]);
        }
    }

    // 1. Plane ∩ Plane -> LINE (if collinear).
    if matches!(sa, AnalyticSurface::Plane { .. }) && matches!(sb, AnalyticSurface::Plane { .. }) {
        if !is_closed && is_polyline_collinear(&poly, curve_tol) {
            return Some(w.line_curve(cp_start, p_start, p_end));
        }
        return None;
    }

    // 2. Closed-form analytic intersection (LINE / CIRCLE / ELLIPSE) for Plane∩Quadric,
    //    equal-radius intersecting cylinders, and coaxial quadric pairs.
    if let Some(curve_id) = try_closed_form_curve(w, sa, sb, &poly, is_closed, cp_start, curve_tol) {
        return Some(curve_id);
    }

    // 2b. Tangent/ruling straight-line intersection between curved surfaces -> exact LINE.
    if !is_closed && is_polyline_collinear(&poly, curve_tol) {
        let mid = (p_start + p_end) * 0.5;
        if sa.signed_distance(mid).abs() <= curve_tol && sb.signed_distance(mid).abs() <= curve_tol {
            return Some(w.line_curve(cp_start, p_start, p_end));
        }
    }

    // 3. General curved-curved SSI (e.g. cyl∩cyl, cyl∩cone, cone∩plane oblique, torus∩cyl):
    //    Project witness polyline onto {f_a = 0, f_b = 0} with adaptive midpoint bisection and
    //    emit a C1 piecewise cubic Hermite B_SPLINE_CURVE_WITH_KNOTS.
    if let Some(curve_id) =
        lift_implicit_hermite_bspline(w, sa, sb, &poly, is_closed, char_len, curve_tol)
    {
        return Some(curve_id);
    }

    // Fallback for short straight edges on mixed untagged-facet seams where exact endpoints sit
    // slightly off the quadric due to upstream polyhedral chord sagitta.
    if has_untagged_side && !is_closed && verts.len() == 2 {
        return Some(w.line_curve(cp_start, p_start, p_end));
    }
    None
}

fn is_polyline_collinear(poly: &[Vec3], tol: f64) -> bool {
    if poly.len() <= 2 {
        return true;
    }
    let a = poly[0];
    let b = poly[poly.len() - 1];
    let ab = b - a;
    let len = ab.len();
    if len <= 1e-12 {
        return false;
    }
    let dir = ab / len;
    poly[1..poly.len() - 1].iter().all(|&p| {
        let d = p - a;
        let perp = d - dir * d.dot(dir);
        perp.len() <= tol
    })
}

/// Orient a circle/ellipse plane normal `axis` so that `poly` progresses CCW around `axis`.
fn orient_ccw_axis(center: Vec3, axis: Vec3, poly: &[Vec3]) -> Vec3 {
    let a = axis.normalized();
    let mut signed_sweep = 0.0;
    for seg in poly.windows(2) {
        let r0 = seg[0] - center;
        let r1 = seg[1] - center;
        signed_sweep += r0.cross(r1).dot(a);
    }
    if signed_sweep < 0.0 { -a } else { a }
}

/// Verify all points in `poly` lie on a circle `(center, axis, radius)` within `tol`.
fn verify_circle_poly(center: Vec3, axis: Vec3, radius: f64, poly: &[Vec3], tol: f64) -> bool {
    if !radius.is_finite() || radius <= 1e-9 {
        return false;
    }
    let a = axis.normalized();
    poly.iter().all(|&p| {
        let d = p - center;
        let z = d.dot(a);
        let r = (d - a * z).len();
        z.abs() <= tol && (r - radius).abs() <= tol
    })
}

/// Verify all points in `poly` lie on an ellipse `(center, axis, major_dir, a, b)` within `tol`.
fn verify_ellipse_poly(
    center: Vec3,
    axis: Vec3,
    major_dir: Vec3,
    semi_major: f64,
    semi_minor: f64,
    poly: &[Vec3],
    tol: f64,
) -> bool {
    if !semi_major.is_finite()
        || !semi_minor.is_finite()
        || semi_minor <= 1e-9
        || semi_major < semi_minor - 1e-12
    {
        return false;
    }
    let z_ax = axis.normalized();
    let x_ax = major_dir.normalized();
    let y_ax = z_ax.cross(x_ax).normalized();
    poly.iter().all(|&p| {
        let d = p - center;
        let z = d.dot(z_ax);
        if z.abs() > tol {
            return false;
        }
        let u = d.dot(x_ax);
        let v = d.dot(y_ax);
        let q = (u / semi_major).hypot(v / semi_minor);
        // Approximate Euclidean radial distance to ellipse: |q - 1| * semi_minor
        ((q - 1.0).abs() * semi_minor) <= tol * 2.0
    })
}

/// Try exact closed-form `LINE`, `CIRCLE`, or `ELLIPSE` lifting for `sa ∩ sb`.
fn try_closed_form_curve(
    w: &mut StepWriter<'_>,
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    poly: &[Vec3],
    is_closed: bool,
    cp_start: usize,
    tol: f64,
) -> Option<usize> {
    let p_start = poly[0];
    let p_end = *poly.last()?;

    // Normalize Plane-first ordering when one operand is a Plane.
    let (s0, s1) = match (sa, sb) {
        (_, AnalyticSurface::Plane { .. }) if !matches!(sa, AnalyticSurface::Plane { .. }) => {
            (sb, sa)
        }
        _ => (sa, sb),
    };

    match (*s0, *s1) {
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Cylinder {
                origin: co,
                axis: ca,
                radius: r,
                ..
            },
        ) => {
            let denom = ca.dot(pn);
            if denom.abs() < 1e-8 {
                // Plane parallel to cylinder axis -> generator LINE.
                if !is_closed && is_polyline_collinear(poly, tol) {
                    return Some(w.line_curve(cp_start, p_start, p_end));
                }
                return None;
            }
            let t = (po - co).dot(pn) / denom;
            let center = co + ca * t;
            if denom.abs() > 1.0 - 1e-8 {
                // Plane perpendicular to cylinder axis -> exact CIRCLE.
                if verify_circle_poly(center, ca, r, poly, tol) {
                    let axis = orient_ccw_axis(center, ca, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some(w.circle_curve(center, axis, ref_dir, r));
                }
            } else {
                // Oblique plane ∩ cylinder -> exact ELLIPSE!
                let minor_dir = pn.cross(ca).normalized();
                let major_dir = pn.cross(minor_dir).normalized();
                let semi_minor = r;
                let semi_major = r / denom.abs();
                let axis = orient_ccw_axis(center, pn, poly);
                if verify_ellipse_poly(center, axis, major_dir, semi_major, semi_minor, poly, tol) {
                    return Some(w.ellipse_curve(center, axis, major_dir, semi_major, semi_minor));
                }
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Cone {
                origin: co,
                axis: ca,
                base_radius,
                semi_angle,
                ..
            },
        ) => {
            let denom = ca.dot(pn);
            if denom.abs() > 1.0 - 1e-8 {
                let z = (po - co).dot(pn) / denom;
                let center = co + ca * z;
                let r = base_radius + z * semi_angle.tan();
                if r > 1e-9 && verify_circle_poly(center, ca, r, poly, tol) {
                    let axis = orient_ccw_axis(center, ca, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some(w.circle_curve(center, axis, ref_dir, r));
                }
            } else if !is_closed && is_polyline_collinear(poly, tol) {
                return Some(w.line_curve(cp_start, p_start, p_end));
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Sphere {
                center: sc,
                radius: r,
                ..
            },
        ) => {
            let d = (po - sc).dot(pn);
            let r2 = r * r - d * d;
            if r2 > 1e-18 {
                let cr = r2.sqrt();
                let center = sc + pn * d;
                if verify_circle_poly(center, pn, cr, poly, tol) {
                    let axis = orient_ccw_axis(center, pn, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some(w.circle_curve(center, axis, ref_dir, cr));
                }
            }
            None
        }
        (
            AnalyticSurface::Plane {
                origin: po,
                normal: pn,
                ..
            },
            AnalyticSurface::Torus {
                center: tc,
                axis: ta,
                major_radius,
                minor_radius,
                ..
            },
        ) => {
            if ta.dot(pn).abs() > 1.0 - 1e-8 {
                let z = (po - tc).dot(ta);
                let rem = minor_radius * minor_radius - z * z;
                if rem >= -1e-12 {
                    let dr = rem.max(0.0).sqrt();
                    let center = tc + ta * z;
                    let r_sample = ((p_start - center) - ta * (p_start - center).dot(ta)).len();
                    let r_outer = major_radius + dr;
                    let r_inner = major_radius - dr;
                    let cr = if (r_sample - r_outer).abs() <= (r_sample - r_inner).abs() {
                        r_outer
                    } else {
                        r_inner
                    };
                    if verify_circle_poly(center, ta, cr, poly, tol) {
                        let axis = orient_ccw_axis(center, ta, poly);
                        let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                        return Some(w.circle_curve(center, axis, ref_dir, cr));
                    }
                }
            } else if ta.dot(pn).abs() < 1e-8 && (po - tc).dot(pn).abs() <= tol {
                // Meridian plane containing the torus axis -> exact meridian CIRCLE of radius `minor_radius`.
                let rad_dir = pn.cross(ta).normalized();
                let side = if (p_start - tc).dot(rad_dir) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let center = tc + rad_dir * (side * major_radius);
                if verify_circle_poly(center, pn, minor_radius, poly, tol) {
                    let axis = orient_ccw_axis(center, pn, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some(w.circle_curve(center, axis, ref_dir, minor_radius));
                }
            }
            None
        }
        // Intersecting equal-radius cylinders -> exact planar ELLIPSE in one of the two bisector planes!
        (
            AnalyticSurface::Cylinder {
                origin: oa,
                axis: aa,
                radius: ra,
                ..
            },
            AnalyticSurface::Cylinder {
                origin: ob,
                axis: ab,
                radius: rb,
                ..
            },
        ) if (ra - rb).abs() <= tol && aa.cross(ab).len() > 1e-6 => {
            // Check whether the two cylinder axes intersect (minimum skew distance <= tol).
            let cross = aa.cross(ab);
            let denom = cross.len_sq();
            let diff = ob - oa;
            let skew = diff.dot(cross).abs() / denom.sqrt();
            if skew <= tol {
                let t_a = diff.cross(ab).dot(cross) / denom;
                let center = oa + aa * t_a;
                let minor_dir = cross.normalized();
                // Try both bisector planes (aa + ab) and (aa - ab).
                for bis_raw in [aa + ab, aa - ab] {
                    if bis_raw.len_sq() < 1e-12 {
                        continue;
                    }
                    let pn = bis_raw.normalized();
                    let cos_ang = aa.dot(pn).abs();
                    if cos_ang <= 1e-6 {
                        continue;
                    }
                    let semi_minor = 0.5 * (ra + rb);
                    let semi_major = semi_minor / cos_ang;
                    let major_dir = pn.cross(minor_dir).normalized();
                    let axis = orient_ccw_axis(center, pn, poly);
                    if verify_ellipse_poly(center, axis, major_dir, semi_major, semi_minor, poly, tol)
                    {
                        return Some(w.ellipse_curve(
                            center,
                            axis,
                            major_dir,
                            semi_major,
                            semi_minor,
                        ));
                    }
                }
            }
            None
        }
        // Coaxial quadric-quadric intersections (e.g. cylinder∩cone, cone∩cone, cyl∩sphere, sphere∩sphere)
        (
            AnalyticSurface::Sphere {
                center: ca,
                radius: ra,
                ..
            },
            AnalyticSurface::Sphere {
                center: cb,
                radius: rb,
                ..
            },
        ) => {
            let diff = cb - ca;
            let d = diff.len();
            if d > 1e-9 && d < ra + rb && d > (ra - rb).abs() {
                let ax = diff / d;
                let x = (d * d - rb * rb + ra * ra) / (2.0 * d);
                let cr2 = ra * ra - x * x;
                if cr2 > 1e-18 {
                    let cr = cr2.sqrt();
                    let center = ca + ax * x;
                    if verify_circle_poly(center, ax, cr, poly, tol) {
                        let axis = orient_ccw_axis(center, ax, poly);
                        let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                        return Some(w.circle_curve(center, axis, ref_dir, cr));
                    }
                }
            }
            None
        }
        _ => {
            // Exact coaxial circle solver (handles Cylinder∩Cone, Cylinder∩Sphere, Cone∩Sphere,
            // Cone∩Cone, Torus∩Cylinder, Torus∩Cone, Torus∩Sphere with zero chord bias).
            if let Some((ax, ax_orig)) = shared_revolution_axis(s0, s1, tol) {
                let z_hint: f64 = poly.iter().map(|&p| (p - ax_orig).dot(ax)).sum::<f64>()
                    / (poly.len() as f64);
                let (z_exact, r_exact) =
                    exact_coaxial_circle(s0, s1, ax, ax_orig, z_hint).unwrap_or_else(|| {
                        let c = ax_orig + ax * z_hint;
                        let r_mean = poly
                            .iter()
                            .map(|&p| {
                                let d = p - c;
                                (d - ax * d.dot(ax)).len()
                            })
                            .sum::<f64>()
                            / (poly.len() as f64);
                        (z_hint, r_mean)
                    });
                let center = ax_orig + ax * z_exact;
                if verify_circle_poly(center, ax, r_exact, poly, tol) {
                    let axis = orient_ccw_axis(center, ax, poly);
                    let ref_dir = ortho_ref_dir(axis, Some(p_start - center));
                    return Some(w.circle_curve(center, axis, ref_dir, r_exact));
                }
            }
            None
        }
    }
}

fn shared_revolution_axis(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    tol: f64,
) -> Option<(Vec3, Vec3)> {
    let rev_axis = |s: &AnalyticSurface| -> Option<(Vec3, Vec3)> {
        match *s {
            AnalyticSurface::Cylinder { origin, axis, .. }
            | AnalyticSurface::Cone { origin, axis, .. } => Some((axis, origin)),
            AnalyticSurface::Torus { center, axis, .. } => Some((axis, center)),
            _ => None,
        }
    };
    match (rev_axis(sa), rev_axis(sb)) {
        (Some((aa, oa)), Some((ab, ob))) => {
            if aa.dot(ab).abs() > 1.0 - 1e-8 {
                let d = ob - oa;
                if (d - aa * d.dot(aa)).len() <= tol {
                    return Some((aa, oa));
                }
            }
            None
        }
        (Some((aa, oa)), None) => {
            if let AnalyticSurface::Sphere { center, .. } = *sb {
                let d = center - oa;
                if (d - aa * d.dot(aa)).len() <= tol {
                    return Some((aa, oa));
                }
            }
            None
        }
        (None, Some((ab, ob))) => {
            if let AnalyticSurface::Sphere { center, .. } = *sa {
                let d = center - ob;
                if (d - ab * d.dot(ab)).len() <= tol {
                    return Some((ab, ob));
                }
            }
            None
        }
        _ => None,
    }
}

/// Solve the exact `(z, radius)` along shared revolution axis `(ax, ax_orig)` for coaxial
/// quadric pairs (`Cylinder∩Cone`, `Cylinder∩Sphere`, `Cone∩Cone`, `Cone∩Sphere`,
/// `Torus∩Cylinder`), choosing the root nearest `z_hint`.
fn exact_coaxial_circle(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    ax: Vec3,
    ax_orig: Vec3,
    z_hint: f64,
) -> Option<(f64, f64)> {
    // Express a coaxial cone's radius as linear function r(z) = r0 + slope * z along (ax, ax_orig).
    let cone_linear = |s: &AnalyticSurface| -> Option<(f64, f64)> {
        if let AnalyticSurface::Cone {
            origin,
            axis,
            base_radius,
            semi_angle,
            ..
        } = *s
        {
            let dir_sign = if axis.dot(ax) >= 0.0 { 1.0 } else { -1.0 };
            let z0 = (origin - ax_orig).dot(ax);
            let slope = dir_sign * semi_angle.tan();
            Some((base_radius - slope * z0, slope))
        } else {
            None
        }
    };

    let pick_nearest = |cands: &[(f64, f64)]| -> Option<(f64, f64)> {
        cands
            .iter()
            .copied()
            .filter(|&(z, r)| z.is_finite() && r.is_finite() && r > 1e-9)
            .min_by(|a, b| (a.0 - z_hint).abs().total_cmp(&(b.0 - z_hint).abs()))
    };

    match (*sa, *sb) {
        (AnalyticSurface::Cylinder { radius, .. }, AnalyticSurface::Cone { .. })
        | (AnalyticSurface::Cone { .. }, AnalyticSurface::Cylinder { radius, .. }) => {
            let (r0, slope) = cone_linear(sa).or_else(|| cone_linear(sb))?;
            if slope.abs() < 1e-12 {
                return None;
            }
            Some(((radius - r0) / slope, radius))
        }
        (AnalyticSurface::Cone { .. }, AnalyticSurface::Cone { .. }) => {
            let (ra0, sa_sl) = cone_linear(sa)?;
            let (rb0, sb_sl) = cone_linear(sb)?;
            let ds = sa_sl - sb_sl;
            if ds.abs() < 1e-12 {
                return None;
            }
            let z = (rb0 - ra0) / ds;
            let r = ra0 + sa_sl * z;
            (r > 1e-9).then_some((z, r))
        }
        (AnalyticSurface::Cylinder { radius: cr, .. }, AnalyticSurface::Sphere { center, radius: sr, .. })
        | (AnalyticSurface::Sphere { center, radius: sr, .. }, AnalyticSurface::Cylinder { radius: cr, .. }) => {
            let dz2 = sr * sr - cr * cr;
            if dz2 < -1e-12 {
                return None;
            }
            let dz = dz2.max(0.0).sqrt();
            let zc = (center - ax_orig).dot(ax);
            pick_nearest(&[(zc + dz, cr), (zc - dz, cr)])
        }
        (AnalyticSurface::Cone { .. }, AnalyticSurface::Sphere { center, radius: sr, .. })
        | (AnalyticSurface::Sphere { center, radius: sr, .. }, AnalyticSurface::Cone { .. }) => {
            // (r0 + s*z)^2 + (z - zc)^2 = sr^2
            let (r0, sl) = cone_linear(sa).or_else(|| cone_linear(sb))?;
            let zc = (center - ax_orig).dot(ax);
            let a = 1.0 + sl * sl;
            let b = 2.0 * (r0 * sl - zc);
            let c = r0 * r0 + zc * zc - sr * sr;
            let disc = b * b - 4.0 * a * c;
            if disc < -1e-10 {
                return None;
            }
            let sdisc = disc.max(0.0).sqrt();
            let z1 = (-b + sdisc) / (2.0 * a);
            let z2 = (-b - sdisc) / (2.0 * a);
            pick_nearest(&[(z1, r0 + sl * z1), (z2, r0 + sl * z2)])
        }
        (
            AnalyticSurface::Cylinder { radius: cr, .. },
            AnalyticSurface::Torus {
                center,
                major_radius,
                minor_radius,
                ..
            },
        )
        | (
            AnalyticSurface::Torus {
                center,
                major_radius,
                minor_radius,
                ..
            },
            AnalyticSurface::Cylinder { radius: cr, .. },
        ) => {
            let dr = cr - major_radius;
            let dz2 = minor_radius * minor_radius - dr * dr;
            if dz2 < -1e-12 {
                return None;
            }
            let dz = dz2.max(0.0).sqrt();
            let zc = (center - ax_orig).dot(ax);
            pick_nearest(&[(zc + dz, cr), (zc - dz, cr)])
        }
        _ => None,
    }
}

/// Project a curved-curved surface-intersection witness polyline onto `{f_a = 0, f_b = 0}`,
/// adaptively bisect high-curvature chords, and emit a C1 piecewise cubic Hermite
/// `B_SPLINE_CURVE_WITH_KNOTS` using exact implicit tangents `grad(f_a) × grad(f_b)`.
fn lift_implicit_hermite_bspline(
    w: &mut StepWriter<'_>,
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    poly: &[Vec3],
    is_closed: bool,
    char_len: f64,
    curve_tol: f64,
) -> Option<usize> {
    if poly.len() < 2 {
        return None;
    }
    let max_proj = 0.03 * char_len;
    let bisect_tol = 2e-6 * char_len;
    let min_seg = 1e-7 * char_len;

    // Project every interior vertex onto `{f_a = 0, f_b = 0}` while keeping snapped endpoints exact.
    let mut pts: Vec<Vec3> = Vec::with_capacity(poly.len());
    for (k, &p) in poly.iter().enumerate() {
        let q = if k == 0 || k + 1 == poly.len() {
            p
        } else {
            project_2_surfaces(sa, sb, p, max_proj)
        };
        if !q.is_finite() {
            return None;
        }
        if pts.last().is_none_or(|&prev| (q - prev).len() > min_seg) {
            pts.push(q);
        }
    }
    if is_closed {
        if let Some(&first) = pts.first() {
            if pts.last().is_none_or(|&last| (last - first).len() > min_seg) {
                pts.push(first);
            } else if let Some(last_mut) = pts.last_mut() {
                *last_mut = first;
            }
        }
    } else if let Some(&end_pt) = poly.last() {
        if let Some(last_mut) = pts.last_mut() {
            *last_mut = end_pt;
        }
    }
    if pts.len() < 2 {
        return None;
    }

    // Adaptive midpoint bisection (up to 4 passes, capped at 256 segments).
    for _pass in 0..4 {
        if pts.len() >= 256 {
            break;
        }
        let mut refined = Vec::with_capacity(pts.len() * 2);
        let mut inserted = false;
        for seg in pts.windows(2) {
            refined.push(seg[0]);
            let chord = (seg[1] - seg[0]).len();
            if chord > bisect_tol * 4.0 && refined.len() < 256 {
                let mid = (seg[0] + seg[1]) * 0.5;
                let mid_proj = project_2_surfaces(sa, sb, mid, chord * 0.5);
                if mid_proj.is_finite()
                    && (mid_proj - mid).len() > bisect_tol
                    && (mid_proj - seg[0]).len() > min_seg
                    && (seg[1] - mid_proj).len() > min_seg
                {
                    refined.push(mid_proj);
                    inserted = true;
                }
            }
        }
        refined.push(*pts.last()?);
        pts = refined;
        if !inserted {
            break;
        }
    }

    // Verify all projected curve knots lie on BOTH surfaces within tolerance.
    for &p in &pts {
        if sa.signed_distance(p).abs() > curve_tol || sb.signed_distance(p).abs() > curve_tol {
            return None;
        }
    }

    let n_segs = pts.len() - 1;
    let mut tangents: Vec<Vec3> = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let hint = if is_closed && (i == 0 || i == n_segs) {
            pts[1] - pts[n_segs - 1]
        } else if i == 0 {
            pts[1] - pts[0]
        } else if i == n_segs {
            pts[n_segs] - pts[n_segs - 1]
        } else {
            pts[i + 1] - pts[i - 1]
        };
        tangents.push(intersection_tangent(sa, sb, pts[i], hint));
    }
    if is_closed {
        tangents[n_segs] = tangents[0];
    }

    // Convert C1 piecewise cubic Hermite into a single clamped degree-3 B_SPLINE_CURVE_WITH_KNOTS:
    // Control points = 3 * n_segs + 1; knot multiplicities = [4, 3, ..., 3, 4].
    let mut ctrl_pts: Vec<Vec3> = Vec::with_capacity(3 * n_segs + 1);
    let mut knots: Vec<f64> = Vec::with_capacity(n_segs + 1);
    let mut mults: Vec<usize> = Vec::with_capacity(n_segs + 1);
    let mut u_acc = 0.0_f64;
    knots.push(0.0);
    mults.push(4);
    ctrl_pts.push(pts[0]);

    for k in 0..n_segs {
        let h = (pts[k + 1] - pts[k]).len().max(1e-12);
        let p1 = pts[k] + tangents[k] * (h / 3.0);
        let p2 = pts[k + 1] - tangents[k + 1] * (h / 3.0);
        ctrl_pts.push(p1);
        ctrl_pts.push(p2);
        ctrl_pts.push(pts[k + 1]);
        u_acc += h;
        knots.push(u_acc);
        mults.push(if k + 1 == n_segs { 4 } else { 3 });
    }

    Some(w.bspline_cubic_curve(&ctrl_pts, &knots, &mults, is_closed))
}

/// Emit a complete closed `SPHERICAL_SURFACE` solid as 2 hemispherical `ADVANCED_FACE`s sharing
/// 2 semicircular equatorial `CIRCLE` edges (zero closed edges, zero pole singularities).
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn emit_full_sphere_solid(
    w: &mut StepWriter<'_>,
    solid_name: &str,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    radius: f64,
    same_sense: bool,
    mat_id: u16,
) -> StepSolidInfo {
    let z = axis.normalized();
    let x = ortho_ref_dir(z, Some(ref_dir));
    let (_, v_pos) = w.vertex_point(center + x * radius);
    let (_, v_neg) = w.vertex_point(center - x * radius);

    // Front semicircle (+X -> +Y -> -X) and back semicircle (-X -> -Y -> +X), both CCW around +Z.
    let c_front = w.circle_curve(center, z, x, radius);
    let c_back = w.circle_curve(center, z, -x, radius);
    let ec_front = w.edge_curve(v_pos, v_neg, c_front);
    let ec_back = w.edge_curve(v_neg, v_pos, c_back);

    let surf_id = w.surface(&AnalyticSurface::Sphere {
        center,
        axis: z,
        ref_dir: x,
        radius,
    });

    // North hemisphere: outer loop winds CCW around +Z (front .T., back .T.).
    let n_oe0 = w.oriented_edge(ec_front, true);
    let n_oe1 = w.oriented_edge(ec_back, true);
    let n_el = w.edge_loop(&[n_oe0, n_oe1]);
    let n_fb = w.face_bound(n_el, true);
    let f_north = w.advanced_face(&[n_fb], surf_id, same_sense);

    // South hemisphere: outer loop winds CW around +Z (back .F., front .F.).
    let s_oe0 = w.oriented_edge(ec_back, false);
    let s_oe1 = w.oriented_edge(ec_front, false);
    let s_el = w.edge_loop(&[s_oe0, s_oe1]);
    let s_fb = w.face_bound(s_el, true);
    let f_south = w.advanced_face(&[s_fb], surf_id, same_sense);

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    let _ = writeln!(w.out, "#{sh_id}=CLOSED_SHELL('',(#{f_north},#{f_south}));");
    let _ = writeln!(
        w.out,
        "#{msb_id}=MANIFOLD_SOLID_BREP('{}',#{sh_id});",
        step_escape_str(solid_name)
    );
    StepSolidInfo {
        msb_id,
        face_mats: vec![(f_north, mat_id), (f_south, mat_id)],
    }
}

/// Emit a complete closed `TOROIDAL_SURFACE` solid as 4 clean quadrant `ADVANCED_FACE`s bounded by
/// 8 semicircular `CIRCLE` arcs (4 equatorial + 4 meridional) sharing 4 `VERTEX_POINT`s.
#[expect(
    clippy::too_many_arguments,
    reason = "STEP curve emission takes surface pair, witness endpoints, and writer state"
)]
fn emit_full_torus_solid(
    w: &mut StepWriter<'_>,
    solid_name: &str,
    center: Vec3,
    axis: Vec3,
    ref_dir: Vec3,
    major_r: f64,
    minor_r: f64,
    same_sense: bool,
    mat_id: u16,
) -> StepSolidInfo {
    let z = axis.normalized();
    let x = ortho_ref_dir(z, Some(ref_dir));
    let y = z.cross(x).normalized();

    // 4 vertices at (u in {0, pi}, v in {0, pi}):
    // v_o0 = (u=0, outer), v_o1 = (u=pi, outer), v_i0 = (u=0, inner), v_i1 = (u=pi, inner).
    let (_, v_o0) = w.vertex_point(center + x * (major_r + minor_r));
    let (_, v_o1) = w.vertex_point(center - x * (major_r + minor_r));
    let (_, v_i0) = w.vertex_point(center + x * (major_r - minor_r));
    let (_, v_i1) = w.vertex_point(center - x * (major_r - minor_r));

    // 4 equatorial semicircular arcs (CCW around +Z):
    let ec_o_pos = {
        let c = w.circle_curve(center, z, x, major_r + minor_r);
        w.edge_curve(v_o0, v_o1, c)
    };
    let ec_o_neg = {
        let c = w.circle_curve(center, z, -x, major_r + minor_r);
        w.edge_curve(v_o1, v_o0, c)
    };
    let ec_i_pos = {
        let c = w.circle_curve(center, z, x, major_r - minor_r);
        w.edge_curve(v_i0, v_i1, c)
    };
    let ec_i_neg = {
        let c = w.circle_curve(center, z, -x, major_r - minor_r);
        w.edge_curve(v_i1, v_i0, c)
    };

    // 4 meridional semicircular tube cross-section arcs:
    // At u = 0 (tube center = center + x * major_r), plane normal = -y:
    //   increasing v goes +x -> +z -> -x (top half: v_o0 -> v_i0, bottom half: v_i0 -> v_o0).
    let tc0 = center + x * major_r;
    let ec_m0_top = {
        let c = w.circle_curve(tc0, -y, x, minor_r);
        w.edge_curve(v_o0, v_i0, c)
    };
    let ec_m0_bot = {
        let c = w.circle_curve(tc0, -y, -x, minor_r);
        w.edge_curve(v_i0, v_o0, c)
    };
    // At u = pi (tube center = center - x * major_r), plane normal = +y:
    //   increasing v goes -x -> +z -> +x (top half: v_o1 -> v_i1, bottom half: v_i1 -> v_o1).
    let tc1 = center - x * major_r;
    let ec_m1_top = {
        let c = w.circle_curve(tc1, y, -x, minor_r);
        w.edge_curve(v_o1, v_i1, c)
    };
    let ec_m1_bot = {
        let c = w.circle_curve(tc1, y, x, minor_r);
        w.edge_curve(v_i1, v_o1, c)
    };

    let surf_id = w.surface(&AnalyticSurface::Torus {
        center,
        axis: z,
        ref_dir: x,
        major_radius: major_r,
        minor_radius: minor_r,
    });

    // 4 patches covering (u in [0,pi] / [pi,2pi]) × (v in [0,pi] top / [pi,2pi] bottom),
    // oriented CCW around outward normal (du × dv -> +u then +v then -u then -v):
    let patches: [[(usize, bool); 4]; 4] = [
        // u in [0, pi], v in [0, pi] (top-front): v_o0 -> v_o1 -> v_i1 -> v_i0 -> v_o0
        [(ec_o_pos, true), (ec_m1_top, true), (ec_i_pos, false), (ec_m0_top, false)],
        // u in [pi, 2pi], v in [0, pi] (top-back): v_o1 -> v_o0 -> v_i0 -> v_i1 -> v_o1
        [(ec_o_neg, true), (ec_m0_top, true), (ec_i_neg, false), (ec_m1_top, false)],
        // u in [0, pi], v in [pi, 2pi] (bot-front): v_i0 -> v_i1 -> v_o1 -> v_o0 -> v_i0
        [(ec_i_pos, true), (ec_m1_bot, true), (ec_o_pos, false), (ec_m0_bot, false)],
        // u in [pi, 2pi], v in [pi, 2pi] (bot-back): v_i1 -> v_i0 -> v_o0 -> v_o1 -> v_i1
        [(ec_i_neg, true), (ec_m0_bot, true), (ec_o_neg, false), (ec_m1_bot, false)],
    ];

    let mut f_ids = Vec::with_capacity(4);
    for edges in patches {
        let oe: Vec<usize> = edges
            .iter()
            .map(|&(ec, ss)| w.oriented_edge(ec, ss))
            .collect();
        let el = w.edge_loop(&oe);
        let fb = w.face_bound(el, true);
        f_ids.push(w.advanced_face(&[fb], surf_id, same_sense));
    }

    let sh_id = w.alloc();
    let msb_id = w.alloc();
    let _ = write!(w.out, "#{sh_id}=CLOSED_SHELL('',(");
    w.write_id_list(&f_ids);
    w.out.push_str("));\n");
    let _ = writeln!(
        w.out,
        "#{msb_id}=MANIFOLD_SOLID_BREP('{}',#{sh_id});",
        step_escape_str(solid_name)
    );
    StepSolidInfo {
        msb_id,
        face_mats: f_ids.into_iter().map(|id| (id, mat_id)).collect(),
    }
}
