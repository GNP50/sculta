//! Small constrained Delaunay triangulation of one triangle with interior points and segments,
//! used by the boolean split step to cut a triangle exactly along its intersection segments.
//!
//! Every routine reports failure instead of guessing: the caller then falls back to the plane
//! splitter. Buffers live in [`CdtScratch`] so repeated per-triangle splits make zero heap
//! allocations, and each vertex tracks an incident triangle (`v_tri`) for O(degree) fan walks.

use crate::math::Vec3;
use std::collections::VecDeque;

const NONE: u32 = u32::MAX;

#[inline]
fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let ad = adx * adx + ady * ady;
    let bd = bdx * bdx + bdy * bdy;
    let cd = cdx * cdx + cdy * cdy;
    adx * (bdy * cd - bd * cdy) - ady * (bdx * cd - bd * cdx) + ad * (bdx * cdy - bdy * cdx)
}

/// Reusable working memory for [`Cdt`] and the boolean arrangement split stage.
pub(crate) struct CdtScratch {
    pub cdt: Cdt,
    pub pts3: Vec<Vec3>,
    pub deg: Vec<u32>,
    pub label: Vec<u32>,
    pub rep: Vec<(f64, usize)>,
    pub keep: Vec<Option<bool>>,
    region_stack: Vec<usize>,
    constrain_queue: VecDeque<(u32, u32)>,
}

impl CdtScratch {
    pub fn with_capacity(points: usize, tris: usize) -> Self {
        Self {
            cdt: Cdt::with_capacity(points, tris),
            pts3: Vec::with_capacity(points),
            deg: Vec::with_capacity(points),
            label: Vec::with_capacity(tris),
            rep: Vec::with_capacity(16),
            keep: Vec::with_capacity(16),
            region_stack: Vec::with_capacity(tris),
            constrain_queue: VecDeque::with_capacity(32),
        }
    }

    /// Label connected triangle regions separated by `fixed` edges into `self.label`,
    /// returning the number of distinct regions (`0..n_regions`).
    pub fn compute_regions(&mut self) -> usize {
        let nt = self.cdt.t.len();
        self.label.clear();
        self.label.resize(nt, NONE);
        self.region_stack.clear();
        let mut next = 0u32;
        for s in 0..nt {
            if self.label[s] != NONE {
                continue;
            }
            self.label[s] = next;
            self.region_stack.push(s);
            while let Some(t) = self.region_stack.pop() {
                let nb = self.cdt.nb[t];
                let fx = self.cdt.fixed[t];
                for k in 0..3 {
                    let n = nb[k];
                    if n != NONE && !fx[k] && self.label[n as usize] == NONE {
                        self.label[n as usize] = next;
                        self.region_stack.push(n as usize);
                    }
                }
            }
            next += 1;
        }
        next as usize
    }

    #[inline]
    pub fn constrain(&mut self, a: u32, b: u32) -> Option<()> {
        self.cdt
            .constrain_with_queue(a, b, &mut self.constrain_queue)
    }
}

/// Up to this many points it is faster to look at each one than to use a [`PointGrid`].
const GRID_MIN_POINTS: usize = 48;

/// Points sorted into square cells, about one point per cell.
#[derive(Default)]
struct PointGrid {
    /// How many points it was built from; 0 when it is out of date.
    points: usize,
    min: [f64; 2],
    inv_cell: [f64; 2],
    side: usize,
    /// Where each cell starts in `items`, and one more for the end.
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl PointGrid {
    /// A point outside the bounds belongs to the nearest cell. The index never decreases as `v`
    /// grows, so the cells between two corners hold every point between them.
    #[inline]
    fn index(&self, v: f64, axis: usize) -> usize {
        // `as` saturates: negative to 0.
        (((v - self.min[axis]) * self.inv_cell[axis]) as usize).min(self.side - 1)
    }

    fn cell(&self, p: [f64; 2]) -> usize {
        self.index(p[1], 1) * self.side + self.index(p[0], 0)
    }

    fn build(&mut self, p: &[[f64; 2]]) {
        self.points = p.len();
        self.side = (p.len() as f64).sqrt() as usize + 1;
        for axis in 0..2 {
            let (lo, hi) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), q| {
                (lo.min(q[axis]), hi.max(q[axis]))
            });
            self.min[axis] = lo;
            self.inv_cell[axis] = self.side as f64 / (hi - lo).max(1e-300);
        }
        self.starts.clear();
        self.starts.resize(self.side * self.side + 1, 0);
        for &q in p {
            let cell = self.cell(q);
            self.starts[cell] += 1;
        }
        let mut end = 0;
        for start in &mut self.starts {
            end += *start;
            *start = end;
        }
        self.items.clear();
        self.items.resize(p.len(), 0);
        for (i, &q) in p.iter().enumerate() {
            let cell = self.cell(q);
            self.starts[cell] -= 1;
            self.items[self.starts[cell] as usize] = i as u32;
        }
    }

    fn for_each_in(&self, min: [f64; 2], max: [f64; 2], visit: &mut impl FnMut(u32)) {
        let (x0, x1) = (self.index(min[0], 0), self.index(max[0], 0));
        for y in self.index(min[1], 1)..=self.index(max[1], 1) {
            let row = y * self.side;
            let items = self.starts[row + x0] as usize..self.starts[row + x1 + 1] as usize;
            self.items[items].iter().copied().for_each(&mut *visit);
        }
    }
}

/// Counter-clockwise triangles over `p`; `nb[t][i]` is the triangle across the edge opposite
/// vertex `i` of `t`, `fixed[t][i]` marks that edge as a constraint (or the outer boundary).
pub(crate) struct Cdt {
    pub p: Vec<[f64; 2]>,
    pub t: Vec<[u32; 3]>,
    nb: Vec<[u32; 3]>,
    pub fixed: Vec<[bool; 3]>,
    /// One currently valid incident triangle index per vertex `0..p.len()`.
    v_tri: Vec<u32>,
    legalize_stack: Vec<(u32, usize)>,
    /// `p` by position, for finding the points on a segment.
    grid: PointGrid,
    /// Distance below which a point counts as on a line.
    tol: f64,
    last: usize,
}

impl Cdt {
    pub fn with_capacity(points: usize, tris: usize) -> Self {
        Self {
            p: Vec::with_capacity(points),
            t: Vec::with_capacity(tris),
            nb: Vec::with_capacity(tris),
            fixed: Vec::with_capacity(tris),
            v_tri: Vec::with_capacity(points),
            legalize_stack: Vec::with_capacity(32),
            grid: PointGrid::default(),
            tol: 0.0,
            last: 0,
        }
    }

    /// Reset in-place from one counter-clockwise triangle; its edges are the fixed outer boundary.
    pub fn reset(&mut self, c: [[f64; 2]; 3], tol: f64) -> bool {
        let o = orient(c[0], c[1], c[2]);
        if o <= 0.0 || o.is_nan() {
            return false;
        }
        self.p.clear();
        self.p.extend_from_slice(&c);
        self.grid.points = 0;
        self.t.clear();
        self.t.push([0, 1, 2]);
        self.nb.clear();
        self.nb.push([NONE; 3]);
        self.fixed.clear();
        self.fixed.push([true; 3]);
        self.v_tri.clear();
        self.v_tri.extend_from_slice(&[0, 0, 0]);
        self.legalize_stack.clear();
        self.tol = tol;
        self.last = 0;
        true
    }

    #[inline]
    fn pt(&self, v: u32) -> [f64; 2] {
        self.p[v as usize]
    }

    /// Signed distance of `q` from the edge opposite vertex `i` of `t` (positive inside).
    #[inline]
    fn edge_dist(&self, t: usize, i: usize, q: [f64; 2]) -> f64 {
        let tri = self.t[t];
        let a = self.pt(tri[(i + 1) % 3]);
        let b = self.pt(tri[(i + 2) % 3]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        if len_sq <= 0.0 {
            return f64::NAN;
        }
        orient(a, b, q) / len_sq.sqrt()
    }

    /// Fast test for whether `edge_dist(t, i, q) < -self.tol`, returning `None` on NaN / zero-length edge.
    /// Avoids `sqrt()` whenever `orient(a, b, q) >= 0.0` (the common inside-edge case).
    #[inline]
    fn edge_outside(&self, t: usize, i: usize, q: [f64; 2]) -> Option<bool> {
        let tri = self.t[t];
        let a = self.pt(tri[(i + 1) % 3]);
        let b = self.pt(tri[(i + 2) % 3]);
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        let o = orient(a, b, q);
        if len_sq <= 0.0 || o.is_nan() {
            return None;
        }
        if o >= 0.0 {
            return Some(false);
        }
        Some(o / len_sq.sqrt() < -self.tol)
    }

    fn locate(&mut self, q: [f64; 2]) -> Option<usize> {
        let mut t = self.last.min(self.t.len() - 1);
        'walk: for _ in 0..(4 * self.t.len() + 8) {
            for i in 0..3 {
                if self.edge_outside(t, i, q)? {
                    let n = self.nb[t][i];
                    if n == NONE {
                        return None;
                    }
                    t = n as usize;
                    continue 'walk;
                }
            }
            self.last = t;
            return Some(t);
        }
        // A walk can cycle on near-degenerate input: scan instead.
        let found =
            (0..self.t.len()).find(|&t| (0..3).all(|i| self.edge_dist(t, i, q) >= -self.tol))?;
        self.last = found;
        Some(found)
    }

    #[inline]
    fn replace_nb(&mut self, t: u32, old: u32, new: u32) {
        if t == NONE {
            return;
        }
        let n = &mut self.nb[t as usize];
        for k in n.iter_mut() {
            if *k == old {
                *k = new;
                return;
            }
        }
    }

    /// Insert `q`; returns its vertex index (an existing one if `q` coincides with a vertex).
    pub fn insert(&mut self, q: [f64; 2]) -> Option<u32> {
        let t = self.locate(q)?;
        let d = [
            self.edge_dist(t, 0, q),
            self.edge_dist(t, 1, q),
            self.edge_dist(t, 2, q),
        ];
        let mut on = [0usize; 3];
        let mut n_on = 0usize;
        for (i, &di) in d.iter().enumerate() {
            if di <= self.tol {
                on[n_on] = i;
                n_on += 1;
            }
        }
        let v = self.p.len() as u32;
        match n_on {
            0 => {
                self.p.push(q);
                self.split_tri(t, v);
            }
            1 => {
                self.p.push(q);
                self.split_edge(t, on[0], v)?;
            }
            _ => {
                // On two edges: the shared corner.
                let k = (0..3).find(|&k| !on[..n_on].contains(&k))?;
                return Some(self.t[t][k]);
            }
        }
        Some(v)
    }

    fn split_tri(&mut self, t: usize, v: u32) {
        let [a, b, c] = self.t[t];
        let [na, nbb, nc] = self.nb[t];
        let [fa, fb, fc] = self.fixed[t];
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let t2 = t1 + 1;
        self.t[t] = [a, b, v];
        self.nb[t] = [t1, t2, nc];
        self.fixed[t] = [false, false, fc];
        self.t.push([b, c, v]);
        self.nb.push([t2, t0, na]);
        self.fixed.push([false, false, fa]);
        self.t.push([c, a, v]);
        self.nb.push([t0, t1, nbb]);
        self.fixed.push([false, false, fb]);
        self.replace_nb(na, t0, t1);
        self.replace_nb(nbb, t0, t2);
        self.v_tri[a as usize] = t0;
        self.v_tri[b as usize] = t0;
        self.v_tri[c as usize] = t1;
        self.v_tri.push(t0);
        self.legalize_stack.clear();
        self.legalize_stack
            .extend_from_slice(&[(t0, 2), (t1, 2), (t2, 2)]);
        self.legalize();
    }

    fn split_edge(&mut self, t: usize, i: usize, v: u32) -> Option<()> {
        let tri = self.t[t];
        let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
        let u = self.nb[t][i];
        let u_info = if u != NONE {
            let ut = self.t[u as usize];
            let j = (0..3).find(|&j| ut[j] != b && ut[j] != c)?;
            if ut[(j + 1) % 3] != c || ut[(j + 2) % 3] != b {
                return None;
            }
            Some((ut[j], j))
        } else {
            None
        };
        let f = self.fixed[t][i];
        let n_ab = self.nb[t][(i + 2) % 3];
        let f_ab = self.fixed[t][(i + 2) % 3];
        let n_ca = self.nb[t][(i + 1) % 3];
        let f_ca = self.fixed[t][(i + 1) % 3];
        let t0 = t as u32;
        let t1 = self.t.len() as u32;
        let (u0, u1) = if u == NONE { (NONE, NONE) } else { (u, t1 + 1) };
        // T0 = [a, b, v], T1 = [a, v, c]
        self.t[t] = [a, b, v];
        self.nb[t] = [u1, t1, n_ab];
        self.fixed[t] = [f, false, f_ab];
        self.t.push([a, v, c]);
        self.nb.push([u0, n_ca, t0]);
        self.fixed.push([f, f_ca, false]);
        self.replace_nb(n_ca, t0, t1);
        self.v_tri[a as usize] = t0;
        self.v_tri[b as usize] = t0;
        self.v_tri[c as usize] = t1;
        self.v_tri.push(t0);
        self.legalize_stack.clear();
        self.legalize_stack.push((t0, 2));
        self.legalize_stack.push((t1, 1));
        if let Some((d, j)) = u_info {
            let n_dc = self.nb[u as usize][(j + 2) % 3];
            let f_dc = self.fixed[u as usize][(j + 2) % 3];
            let n_bd = self.nb[u as usize][(j + 1) % 3];
            let f_bd = self.fixed[u as usize][(j + 1) % 3];
            // U0 = [d, c, v], U1 = [d, v, b]
            self.t[u as usize] = [d, c, v];
            self.nb[u as usize] = [t1, u1, n_dc];
            self.fixed[u as usize] = [f, false, f_dc];
            self.t.push([d, v, b]);
            self.nb.push([t0, n_bd, u0]);
            self.fixed.push([f, f_bd, false]);
            self.replace_nb(n_bd, u0, u1);
            self.v_tri[d as usize] = u0;
            self.legalize_stack.push((u0, 2));
            self.legalize_stack.push((u1, 1));
        }
        self.legalize();
        Some(())
    }

    /// Flip the edge opposite vertex `k` of `t`: `t = [w, b, c]`, neighbour `[d, c, b]` become
    /// `t = [w, b, d]` and `u = [w, d, c]`. Returns `u`.
    fn flip(&mut self, t: usize, k: usize) -> Option<usize> {
        let tri = self.t[t];
        let (w, b, c) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
        let u = self.nb[t][k];
        if u == NONE {
            return None;
        }
        let ui = u as usize;
        let ut = self.t[ui];
        let j = (0..3).find(|&j| ut[j] != b && ut[j] != c)?;
        let d = ut[j];
        let (x1, fx1) = (self.nb[t][(k + 1) % 3], self.fixed[t][(k + 1) % 3]);
        let (x2, fx2) = (self.nb[t][(k + 2) % 3], self.fixed[t][(k + 2) % 3]);
        let (y1, fy1) = (self.nb[ui][(j + 1) % 3], self.fixed[ui][(j + 1) % 3]);
        let (y2, fy2) = (self.nb[ui][(j + 2) % 3], self.fixed[ui][(j + 2) % 3]);
        self.t[t] = [w, b, d];
        self.nb[t] = [y1, u, x2];
        self.fixed[t] = [fy1, false, fx2];
        self.t[ui] = [w, d, c];
        self.nb[ui] = [y2, x1, t as u32];
        self.fixed[ui] = [fy2, fx1, false];
        self.replace_nb(x1, t as u32, u);
        self.replace_nb(y1, u, t as u32);
        self.v_tri[w as usize] = t as u32;
        self.v_tri[b as usize] = t as u32;
        self.v_tri[d as usize] = t as u32;
        self.v_tri[c as usize] = u;
        Some(ui)
    }

    fn legalize(&mut self) {
        let mut guard = 0usize;
        while let Some((t, k)) = self.legalize_stack.pop() {
            guard += 1;
            if guard > 64 * self.t.len() + 64 {
                self.legalize_stack.clear();
                return;
            }
            let t = t as usize;
            if self.fixed[t][k] {
                continue;
            }
            let u = self.nb[t][k];
            if u == NONE {
                continue;
            }
            let tri = self.t[t];
            let (b, c) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[u as usize];
            let Some(j) = (0..3).find(|&j| ut[j] != b && ut[j] != c) else {
                continue;
            };
            let d = self.pt(ut[j]);
            let (pw, pb, pc) = (self.pt(tri[k]), self.pt(b), self.pt(c));
            // Flip only into two strictly positive triangles.
            if incircle(pw, pb, pc, d) > 0.0 && orient(pw, pb, d) > 0.0 && orient(pw, d, pc) > 0.0 {
                if let Some(ui) = self.flip(t, k) {
                    self.legalize_stack.push((t as u32, 0));
                    self.legalize_stack.push((ui as u32, 0));
                }
            }
        }
    }

    #[inline]
    fn corner_of(&self, t: usize, v: u32) -> Option<usize> {
        let tri = self.t[t];
        if tri[0] == v {
            Some(0)
        } else if tri[1] == v {
            Some(1)
        } else if tri[2] == v {
            Some(2)
        } else {
            None
        }
    }

    /// Locate undirected edge `(a, b)` in O(degree(a)) by walking the triangle fan around `a`.
    fn find_edge(&self, a: u32, b: u32) -> Option<(usize, usize)> {
        if let Some(&t0_u32) = self.v_tri.get(a as usize) {
            let t0 = t0_u32 as usize;
            if t0 < self.t.len() {
                if let Some(pos0) = self.corner_of(t0, a) {
                    let cap = self.t.len();
                    let mut cur = t0;
                    let mut pos = pos0;
                    let mut hit_boundary = false;
                    let mut clean_walk = true;
                    for step in 0..=cap {
                        if step > 0 && cur == t0 {
                            return None;
                        }
                        if step == cap {
                            clean_walk = false;
                            break;
                        }
                        let tri = self.t[cur];
                        let n1 = (pos + 1) % 3;
                        let n2 = (pos + 2) % 3;
                        if tri[n1] == b {
                            return Some((cur, n2));
                        }
                        if tri[n2] == b {
                            return Some((cur, n1));
                        }
                        let next_t = self.nb[cur][n2];
                        if next_t == NONE {
                            hit_boundary = true;
                            break;
                        }
                        cur = next_t as usize;
                        let Some(np) = self.corner_of(cur, a) else {
                            clean_walk = false;
                            break;
                        };
                        pos = np;
                    }
                    if clean_walk && hit_boundary {
                        let mut cur = self.nb[t0][(pos0 + 1) % 3];
                        let mut steps = 0usize;
                        while cur != NONE {
                            if cur as usize == t0 || steps >= cap {
                                clean_walk = false;
                                break;
                            }
                            steps += 1;
                            let ci = cur as usize;
                            let Some(cpos) = self.corner_of(ci, a) else {
                                clean_walk = false;
                                break;
                            };
                            let tri = self.t[ci];
                            let n1 = (cpos + 1) % 3;
                            let n2 = (cpos + 2) % 3;
                            if tri[n1] == b {
                                return Some((ci, n2));
                            }
                            if tri[n2] == b {
                                return Some((ci, n1));
                            }
                            cur = self.nb[ci][n1];
                        }
                        if clean_walk {
                            return None;
                        }
                    }
                }
            }
        }
        self.find_edge_scan(a, b)
    }

    fn find_edge_scan(&self, a: u32, b: u32) -> Option<(usize, usize)> {
        for (ti, tri) in self.t.iter().enumerate() {
            for k in 0..3 {
                let (u, v) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                if (u == a && v == b) || (u == b && v == a) {
                    return Some((ti, k));
                }
            }
        }
        None
    }

    fn mark_fixed(&mut self, t: usize, k: usize) {
        self.fixed[t][k] = true;
        let u = self.nb[t][k];
        if u != NONE {
            let tri = self.t[t];
            let (b, c) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[u as usize];
            if let Some(j) = (0..3).find(|&j| ut[j] != b && ut[j] != c) {
                self.fixed[u as usize][j] = true;
            }
        }
    }

    /// Strict crossing of segment `a-b` and segment `u-v` (no shared or touching endpoints).
    #[inline]
    fn crosses(&self, a: u32, b: u32, u: u32, v: u32) -> bool {
        if u == a || u == b || v == a || v == b {
            return false;
        }
        let (pa, pb, pu, pv) = (self.pt(a), self.pt(b), self.pt(u), self.pt(v));
        let o1 = orient(pa, pb, pu);
        let o2 = orient(pa, pb, pv);
        let o3 = orient(pu, pv, pa);
        let o4 = orient(pu, pv, pb);
        ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
            && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
    }

    /// Collect crossing edges along `a -> b` by walking from `a`'s fan across `nb` to `b` in O(crossings).
    /// Returns `Some(false)` if a fixed crossing edge is encountered (constraint recovery impossible),
    /// `Some(true)` if the walk reached `b` cleanly, or `None` if a degenerate geometry requires full scan fallback.
    fn collect_crossings_walk(
        &self,
        a: u32,
        b: u32,
        queue: &mut VecDeque<(u32, u32)>,
    ) -> Option<bool> {
        let t0 = *self.v_tri.get(a as usize)? as usize;
        if t0 >= self.t.len() {
            return None;
        }
        let pos0 = self.corner_of(t0, a)?;
        let cap = self.t.len();

        // Find the unique triangle in `a`'s fan whose opposite edge crosses `a -> b`.
        let mut start_hit: Option<(usize, usize)> = None;
        let mut cur = t0;
        let mut pos = pos0;
        let mut hit_boundary = false;
        for step in 0..=cap {
            if step > 0 && cur == t0 {
                break;
            }
            if step == cap {
                return None;
            }
            let tri = self.t[cur];
            let (u, v) = (tri[(pos + 1) % 3], tri[(pos + 2) % 3]);
            if self.crosses(a, b, u, v) {
                start_hit = Some((cur, pos));
                break;
            }
            let next_t = self.nb[cur][(pos + 2) % 3];
            if next_t == NONE {
                hit_boundary = true;
                break;
            }
            cur = next_t as usize;
            pos = self.corner_of(cur, a)?;
        }
        if start_hit.is_none() && hit_boundary {
            let mut c = self.nb[t0][(pos0 + 1) % 3];
            let mut steps = 0usize;
            while c != NONE {
                if c as usize == t0 || steps >= cap {
                    return None;
                }
                steps += 1;
                let ci = c as usize;
                let cpos = self.corner_of(ci, a)?;
                let tri = self.t[ci];
                let (u, v) = (tri[(cpos + 1) % 3], tri[(cpos + 2) % 3]);
                if self.crosses(a, b, u, v) {
                    start_hit = Some((ci, cpos));
                    break;
                }
                c = self.nb[ci][(cpos + 1) % 3];
            }
        }
        let (mut tri_idx, mut exit_k) = start_hit?;
        queue.clear();
        for _ in 0..=cap {
            if self.fixed[tri_idx][exit_k] {
                return Some(false);
            }
            let tri = self.t[tri_idx];
            let (u, v) = (tri[(exit_k + 1) % 3], tri[(exit_k + 2) % 3]);
            queue.push_back((u, v));
            let next_u32 = self.nb[tri_idx][exit_k];
            if next_u32 == NONE {
                queue.clear();
                return None;
            }
            let next_idx = next_u32 as usize;
            let ntri = self.t[next_idx];
            let enter_k = (0..3).find(|&j| ntri[j] != u && ntri[j] != v)?;
            let opp_v = ntri[enter_k];
            if opp_v == b {
                return Some(true);
            }
            let k1 = (enter_k + 1) % 3;
            let k2 = (enter_k + 2) % 3;
            let c1 = self.crosses(a, b, ntri[(k1 + 1) % 3], ntri[(k1 + 2) % 3]);
            let c2 = self.crosses(a, b, ntri[(k2 + 1) % 3], ntri[(k2 + 2) % 3]);
            match (c1, c2) {
                (true, false) => {
                    tri_idx = next_idx;
                    exit_k = k1;
                }
                (false, true) => {
                    tri_idx = next_idx;
                    exit_k = k2;
                }
                _ => {
                    queue.clear();
                    return None;
                }
            }
        }
        queue.clear();
        None
    }

    /// Make `a-b` an edge of the triangulation by edge flips (no new vertices) and fix it.
    fn constrain_with_queue(
        &mut self,
        a: u32,
        b: u32,
        queue: &mut VecDeque<(u32, u32)>,
    ) -> Option<()> {
        if a == b {
            return Some(());
        }
        let (pa, pb) = (self.pt(a), self.pt(b));
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len_sq = dx * dx + dy * dy;
        let len = len_sq.sqrt();
        if len <= self.tol {
            return None;
        }
        let tol_cross = self.tol * len;
        let inv_len_sq = 1.0 / len_sq;
        let s_eps = self.tol / len;
        let min_x = pa[0].min(pb[0]) - self.tol;
        let max_x = pa[0].max(pb[0]) + self.tol;
        let min_y = pa[1].min(pb[1]) - self.tol;
        let max_y = pa[1].max(pb[1]) + self.tol;
        let small = self.p.len() <= GRID_MIN_POINTS;
        if !small && self.grid.points != self.p.len() {
            self.grid.build(&self.p);
        }
        // A vertex lying on the segment splits it.
        let mut on_seg: Option<(f64, u32)> = None;
        let mut visit = |w: u32| {
            if w == a || w == b {
                return;
            }
            let pw = self.pt(w);
            if pw[0] < min_x || pw[0] > max_x || pw[1] < min_y || pw[1] > max_y {
                return;
            }
            if orient(pa, pb, pw).abs() > tol_cross {
                return;
            }
            let s = ((pw[0] - pa[0]) * dx + (pw[1] - pa[1]) * dy) * inv_len_sq;
            // The first along the segment, and the lowest index where two are level.
            if s > s_eps
                && (1.0 - s) > s_eps
                && on_seg.is_none_or(|(s0, w0)| s < s0 || (s == s0 && w < w0))
            {
                on_seg = Some((s, w));
            }
        };
        if small {
            (0..self.p.len() as u32).for_each(visit);
        } else {
            self.grid.for_each_in([min_x, min_y], [max_x, max_y], &mut visit);
        }
        if let Some((_, w)) = on_seg {
            self.constrain_with_queue(a, w, queue)?;
            return self.constrain_with_queue(w, b, queue);
        }
        if let Some((t, k)) = self.find_edge(a, b) {
            self.mark_fixed(t, k);
            return Some(());
        }
        match self.collect_crossings_walk(a, b, queue) {
            Some(false) => return None,
            Some(true) => {}
            None => {
                queue.clear();
                for (ti, tri) in self.t.iter().enumerate() {
                    for k in 0..3 {
                        let n = self.nb[ti][k];
                        if n != NONE && (n as usize) < ti {
                            continue;
                        }
                        let (u, v) = (tri[(k + 1) % 3], tri[(k + 2) % 3]);
                        if self.crosses(a, b, u, v) {
                            if self.fixed[ti][k] {
                                return None;
                            }
                            queue.push_back((u, v));
                        }
                    }
                }
            }
        }
        let mut stall = 0usize;
        let cap = 64 * (self.t.len() + 4);
        let mut steps = 0usize;
        while let Some((u, v)) = queue.pop_front() {
            steps += 1;
            if steps > cap || stall > queue.len() + 1 {
                return None;
            }
            let (t, k) = self.find_edge(u, v)?;
            let tri = self.t[t];
            let n = self.nb[t][k];
            if n == NONE {
                return None;
            }
            let (w, eb, ec) = (tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]);
            let ut = self.t[n as usize];
            let j = (0..3).find(|&j| ut[j] != eb && ut[j] != ec)?;
            let d = ut[j];
            let (pw, peb, pec, pd) = (self.pt(w), self.pt(eb), self.pt(ec), self.pt(d));
            if !(orient(pw, peb, pd) > 0.0 && orient(pw, pd, pec) > 0.0) {
                queue.push_back((u, v));
                stall += 1;
                continue;
            }
            stall = 0;
            self.flip(t, k)?;
            if self.crosses(a, b, w, d) {
                queue.push_back((w, d));
            }
        }
        let (t, k) = self.find_edge(a, b)?;
        self.mark_fixed(t, k);
        Some(())
    }

    /// Twice the area of the starting triangle (its three corners are points 0, 1, 2).
    #[inline]
    pub fn area2_of_corners(&self) -> f64 {
        orient(self.p[0], self.p[1], self.p[2])
    }

    /// Twice the area of triangle `t` (positive for a valid triangulation).
    #[inline]
    pub fn area2(&self, t: usize) -> f64 {
        let tri = self.t[t];
        orient(self.pt(tri[0]), self.pt(tri[1]), self.pt(tri[2]))
    }
}
