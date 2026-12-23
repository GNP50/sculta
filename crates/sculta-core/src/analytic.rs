//! Exact analytic surface metadata tracked alongside [`crate::mesh::PolyMesh`].
//!
//! Sculta's polyhedral CSG kernel remains the sole topological and homotopy oracle. Primitives tag
//! faces with an optional [`SurfaceRef`] into [`crate::mesh::PolyMesh::surfaces`]; rigid/uniform
//! transforms update those records in closed form and CSG boolean splits inherit `(id, same_sense)`
//! verbatim. At STEP export time ([`crate::step_brep`]), the polyhedral boundary graph lifts these
//! exact implicit surfaces into watertight ISO 10303-21 `MANIFOLD_SOLID_BREP` solids without
//! embedding a B-Rep boolean kernel.

use crate::math::Vec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_2;

/// Minimum radial segment count for a revolved/cylindrical primitive to be tagged as a curved
/// analytic quadric. Coarser prisms (e.g. a 6-sided hex nut `cyl(..., segs=6)`) are tagged as
/// individual planar faces so they export as crisp flat `PLANE`s rather than cylinders.
pub const MIN_ANALYTIC_CURVED_SEGS: usize = 16;

/// Reference from a [`crate::mesh::Face`] to an [`AnalyticSurface`] entry on its owning mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SurfaceRef {
    /// Index into `PolyMesh::surfaces`.
    pub id: u32,
    /// `true` when the face's outward solid normal agrees with the surface's canonical outward
    /// normal (`ADVANCED_FACE(..., .T.)`); `false` for interior/inverted faces such as drilled
    /// cylindrical bores (`ADVANCED_FACE(..., .F.)`).
    pub same_sense: bool,
}

impl SurfaceRef {
    /// Create a new surface reference with explicit orientation agreement.
    #[inline]
    #[must_use]
    pub const fn new(id: u32, same_sense: bool) -> Self {
        Self { id, same_sense }
    }

    /// Return the same surface reference with inverted orientation sense.
    #[inline]
    #[must_use]
    pub const fn flipped(self) -> Self {
        Self {
            id: self.id,
            same_sense: !self.same_sense,
        }
    }
}

/// Exact implicit/parametric surface primitive aligned with ISO 10303-21 (STEP AP214).
///
/// Every variant defines a smooth signed-distance function `f(p) = 0` whose canonical gradient
/// points outward when `(ref_dir, axis × ref_dir, axis)` forms a right-handed frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnalyticSurface {
    /// Planar surface `dot(normal, p - origin) = 0`.
    Plane {
        origin: Vec3,
        normal: Vec3,
        ref_dir: Vec3,
    },
    /// Right circular cylinder of `radius` around `(origin, axis)`.
    Cylinder {
        origin: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        radius: f64,
    },
    /// Right circular cone (`CONICAL_SURFACE`): at axial coordinate `z = dot(p - origin, axis)`,
    /// radius is `base_radius + z * tan(semi_angle)`, with `base_radius >= 0` and
    /// `semi_angle in (0, pi/2)`. `axis` always points in the direction of *increasing* radius,
    /// matching ISO 10303-21 Part 42.
    Cone {
        origin: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        base_radius: f64,
        semi_angle: f64,
    },
    /// Sphere of `radius` centered at `center`.
    Sphere {
        center: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        radius: f64,
    },
    /// Torus with `major_radius > minor_radius > 0` centered at `center` with revolution `axis`.
    Torus {
        center: Vec3,
        axis: Vec3,
        ref_dir: Vec3,
        major_radius: f64,
        minor_radius: f64,
    },
}

/// Construct a deterministic unit vector orthogonal to unit vector `axis`.
#[inline]
#[must_use]
pub fn ortho_ref_dir(axis: Vec3, preferred: Option<Vec3>) -> Vec3 {
    if let Some(p) = preferred {
        let proj = p - axis * p.dot(axis);
        if proj.len_sq() > 1e-18 {
            return proj.normalized();
        }
    }
    let fallback = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    fallback.cross(axis).normalized()
}

impl AnalyticSurface {
    /// Construct a normalized [`AnalyticSurface::Plane`].
    #[must_use]
    pub fn plane(origin: Vec3, normal: Vec3) -> Self {
        let n = normal.normalized();
        let ref_dir = ortho_ref_dir(n, None);
        Self::Plane {
            origin,
            normal: n,
            ref_dir,
        }
    }

    /// Construct a normalized [`AnalyticSurface::Cylinder`].
    #[must_use]
    pub fn cylinder(origin: Vec3, axis: Vec3, radius: f64) -> Self {
        let a = axis.normalized();
        let ref_dir = ortho_ref_dir(a, Some(Vec3::X));
        Self::Cylinder {
            origin,
            axis: a,
            ref_dir,
            radius,
        }
    }

    /// Construct a normalized [`AnalyticSurface::Cone`] from a Z-like axis segment
    /// `(origin_at_small_end, axis_toward_large_end, base_radius >= 0, semi_angle)`.
    #[must_use]
    pub fn cone(origin: Vec3, axis: Vec3, base_radius: f64, semi_angle: f64) -> Self {
        let a = axis.normalized();
        let ref_dir = ortho_ref_dir(a, Some(Vec3::X));
        Self::Cone {
            origin,
            axis: a,
            ref_dir,
            base_radius: base_radius.max(0.0),
            semi_angle: semi_angle.clamp(1e-7, FRAC_PI_2 - 1e-7),
        }
    }

    /// Construct a normalized [`AnalyticSurface::Sphere`].
    #[must_use]
    pub fn sphere(center: Vec3, radius: f64) -> Self {
        Self::Sphere {
            center,
            axis: Vec3::Z,
            ref_dir: Vec3::X,
            radius,
        }
    }

    /// Construct a normalized [`AnalyticSurface::Torus`].
    #[must_use]
    pub fn torus(center: Vec3, axis: Vec3, major_radius: f64, minor_radius: f64) -> Self {
        let a = axis.normalized();
        let ref_dir = ortho_ref_dir(a, Some(Vec3::X));
        Self::Torus {
            center,
            axis: a,
            ref_dir,
            major_radius,
            minor_radius,
        }
    }

    /// Returns `true` if all stored parameters are finite and strictly valid.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                origin.is_finite()
                    && normal.is_finite()
                    && ref_dir.is_finite()
                    && normal.len_sq() > 0.5
                    && ref_dir.len_sq() > 0.5
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                origin.is_finite()
                    && axis.is_finite()
                    && ref_dir.is_finite()
                    && axis.len_sq() > 0.5
                    && radius.is_finite()
                    && radius > 1e-9
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                origin.is_finite()
                    && axis.is_finite()
                    && ref_dir.is_finite()
                    && axis.len_sq() > 0.5
                    && base_radius.is_finite()
                    && base_radius >= 0.0
                    && semi_angle.is_finite()
                    && semi_angle > 1e-7
                    && semi_angle < FRAC_PI_2 - 1e-7
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                center.is_finite()
                    && axis.is_finite()
                    && ref_dir.is_finite()
                    && radius.is_finite()
                    && radius > 1e-9
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                center.is_finite()
                    && axis.is_finite()
                    && ref_dir.is_finite()
                    && major_radius.is_finite()
                    && minor_radius.is_finite()
                    && minor_radius > 1e-9
                    && major_radius > minor_radius + 1e-9
            }
        }
    }

    /// Exact Euclidean signed distance `f(p)` (`0` on the surface, positive outside).
    #[must_use]
    pub fn signed_distance(&self, p: Vec3) -> f64 {
        match *self {
            Self::Plane { origin, normal, .. } => (p - origin).dot(normal),
            Self::Cylinder {
                origin,
                axis,
                radius,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                radial.len() - radius
            }
            Self::Cone {
                origin,
                axis,
                base_radius,
                semi_angle,
                ..
            } => {
                let d = p - origin;
                let z = d.dot(axis);
                let radial = (d - axis * z).len();
                let (sa, ca) = semi_angle.sin_cos();
                // Exact perpendicular signed distance to the cone's generator line:
                // (r - r_0) * cos(alpha) - z * sin(alpha)
                (radial - base_radius) * ca - z * sa
            }
            Self::Sphere { center, radius, .. } => (p - center).len() - radius,
            Self::Torus {
                center,
                axis,
                major_radius,
                minor_radius,
                ..
            } => {
                let d = p - center;
                let z = d.dot(axis);
                let r_xy = (d - axis * z).len();
                (r_xy - major_radius).hypot(z) - minor_radius
            }
        }
    }

    /// Canonical outward unit normal `grad f(p)` (unit length everywhere away from singular axes).
    #[must_use]
    pub fn unit_normal(&self, p: Vec3) -> Vec3 {
        match *self {
            Self::Plane { normal, .. } => normal,
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                if radial.len_sq() > 1e-24 {
                    radial.normalized()
                } else {
                    ref_dir
                }
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                semi_angle,
                ..
            } => {
                let d = p - origin;
                let radial = d - axis * d.dot(axis);
                let er = if radial.len_sq() > 1e-24 {
                    radial.normalized()
                } else {
                    ref_dir
                };
                let (sa, ca) = semi_angle.sin_cos();
                (er * ca - axis * sa).normalized()
            }
            Self::Sphere { center, axis, .. } => {
                let d = p - center;
                if d.len_sq() > 1e-24 {
                    d.normalized()
                } else {
                    axis
                }
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                ..
            } => {
                let d = p - center;
                let z = d.dot(axis);
                let radial = d - axis * z;
                let er = if radial.len_sq() > 1e-24 {
                    radial.normalized()
                } else {
                    ref_dir
                };
                let tube_center = center + er * major_radius;
                let to_p = p - tube_center;
                if to_p.len_sq() > 1e-24 {
                    to_p.normalized()
                } else {
                    er
                }
            }
        }
    }

    /// Outward solid normal taking [`SurfaceRef::same_sense`] into account.
    #[inline]
    #[must_use]
    pub fn oriented_normal(&self, p: Vec3, same_sense: bool) -> Vec3 {
        let n = self.unit_normal(p);
        if same_sense { n } else { -n }
    }

    /// Exact closed-form orthogonal projection of `p` onto this surface.
    #[must_use]
    pub fn project_point(&self, p: Vec3) -> Vec3 {
        let f = self.signed_distance(p);
        let n = self.unit_normal(p);
        p - n * f
    }

    /// Translate the surface by `delta`.
    #[must_use]
    pub fn translated(&self, delta: Vec3) -> Self {
        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => Self::Plane {
                origin: origin + delta,
                normal,
                ref_dir,
            },
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => Self::Cylinder {
                origin: origin + delta,
                axis,
                ref_dir,
                radius,
            },
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => Self::Cone {
                origin: origin + delta,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            },
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => Self::Sphere {
                center: center + delta,
                axis,
                ref_dir,
                radius,
            },
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => Self::Torus {
                center: center + delta,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            },
        }
    }

    /// Rotate the surface by proper orthogonal 3×3 matrix `m`.
    #[must_use]
    pub fn rotated_mat3(&self, m: &[[f64; 3]; 3]) -> Self {
        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                let n = normal.mul_mat3(m).normalized();
                Self::Plane {
                    origin: origin.mul_mat3(m),
                    normal: n,
                    ref_dir: ortho_ref_dir(n, Some(ref_dir.mul_mat3(m))),
                }
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let a = axis.mul_mat3(m).normalized();
                Self::Cylinder {
                    origin: origin.mul_mat3(m),
                    axis: a,
                    ref_dir: ortho_ref_dir(a, Some(ref_dir.mul_mat3(m))),
                    radius,
                }
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                let a = axis.mul_mat3(m).normalized();
                Self::Cone {
                    origin: origin.mul_mat3(m),
                    axis: a,
                    ref_dir: ortho_ref_dir(a, Some(ref_dir.mul_mat3(m))),
                    base_radius,
                    semi_angle,
                }
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let a = axis.mul_mat3(m).normalized();
                Self::Sphere {
                    center: center.mul_mat3(m),
                    axis: a,
                    ref_dir: ortho_ref_dir(a, Some(ref_dir.mul_mat3(m))),
                    radius,
                }
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let a = axis.mul_mat3(m).normalized();
                Self::Torus {
                    center: center.mul_mat3(m),
                    axis: a,
                    ref_dir: ortho_ref_dir(a, Some(ref_dir.mul_mat3(m))),
                    major_radius,
                    minor_radius,
                }
            }
        }
    }

    /// Apply component-wise scale `s` (including reflections when `s.x * s.y * s.z < 0`).
    ///
    /// Returns `None` if a non-uniform scale turns a circular quadric into an unsupported
    /// elliptical/ellipsoidal surface (allowing callers to demote just those faces to facets).
    /// Canonical outward normals are preserved even across reflections, so `SurfaceRef::same_sense`
    /// remains unchanged.
    #[must_use]
    pub fn scaled(&self, s: Vec3) -> Option<Self> {
        let ax = s.x.abs();
        let ay = s.y.abs();
        let az = s.z.abs();
        let max_s = ax.max(ay).max(az);
        if !max_s.is_finite() || ax < 1e-12 || ay < 1e-12 || az < 1e-12 {
            return None;
        }
        let scale_pt = |p: Vec3| Vec3::new(p.x * s.x, p.y * s.y, p.z * s.z);
        let is_uniform = (ax - ay).abs() <= 1e-9 * max_s && (ay - az).abs() <= 1e-9 * max_s;

        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => {
                // Covariant normal transform: n' = (S^{-T} n).normalized(), preserving outward
                // direction even across reflections (where scale_pt reverses orientation and
                // PolyMesh::scale reverses face winding to restore outward normals).
                let inv_n = Vec3::new(normal.x / s.x, normal.y / s.y, normal.z / s.z);
                if inv_n.len_sq() < 1e-24 {
                    return None;
                }
                let n = inv_n.normalized();
                let r = ortho_ref_dir(n, Some(scale_pt(ref_dir)));
                Some(Self::Plane {
                    origin: scale_pt(origin),
                    normal: n,
                    ref_dir: r,
                })
            }
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                if is_uniform {
                    let a = scale_pt(axis).normalized();
                    let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                    return Some(Self::Cylinder {
                        origin: scale_pt(origin),
                        axis: a,
                        ref_dir: r,
                        radius: radius * ax,
                    });
                }
                // Also preserve axis-aligned cylinders stretched along their axis when the two
                // perpendicular scale factors match (e.g. scaling a Z-cylinder by (1, 1, 2)).
                let perp_scale = if axis.x.abs() > 1.0 - 1e-9 && (ay - az).abs() <= 1e-9 * max_s {
                    Some(ay)
                } else if (axis.y.abs() > 1.0 - 1e-9 && (ax - az).abs() <= 1e-9 * max_s)
                    || (axis.z.abs() > 1.0 - 1e-9 && (ax - ay).abs() <= 1e-9 * max_s)
                {
                    Some(ax)
                } else {
                    None
                }?;
                let a = scale_pt(axis).normalized();
                let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                Some(Self::Cylinder {
                    origin: scale_pt(origin),
                    axis: a,
                    ref_dir: r,
                    radius: radius * perp_scale,
                })
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                if is_uniform {
                    let a = scale_pt(axis).normalized();
                    let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                    return Some(Self::Cone {
                        origin: scale_pt(origin),
                        axis: a,
                        ref_dir: r,
                        base_radius: base_radius * ax,
                        semi_angle,
                    });
                }
                // Preserve axis-aligned cones stretched along their axis with uniform radial scale.
                let (axial_scale, radial_scale) =
                    if axis.x.abs() > 1.0 - 1e-9 && (ay - az).abs() <= 1e-9 * max_s {
                        Some((ax, ay))
                    } else if axis.y.abs() > 1.0 - 1e-9 && (ax - az).abs() <= 1e-9 * max_s {
                        Some((ay, ax))
                    } else if axis.z.abs() > 1.0 - 1e-9 && (ax - ay).abs() <= 1e-9 * max_s {
                        Some((az, ax))
                    } else {
                        None
                    }?;
                let new_angle = (semi_angle.tan() * (radial_scale / axial_scale)).atan();
                if !(1e-7..FRAC_PI_2 - 1e-7).contains(&new_angle) {
                    return None;
                }
                let a = scale_pt(axis).normalized();
                let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                Some(Self::Cone {
                    origin: scale_pt(origin),
                    axis: a,
                    ref_dir: r,
                    base_radius: base_radius * radial_scale,
                    semi_angle: new_angle,
                })
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                if !is_uniform {
                    return None;
                }
                let a = scale_pt(axis).normalized();
                let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                Some(Self::Sphere {
                    center: scale_pt(center),
                    axis: a,
                    ref_dir: r,
                    radius: radius * ax,
                })
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                if !is_uniform {
                    return None;
                }
                let a = scale_pt(axis).normalized();
                let r = ortho_ref_dir(a, Some(scale_pt(ref_dir)));
                Some(Self::Torus {
                    center: scale_pt(center),
                    axis: a,
                    ref_dir: r,
                    major_radius: major_radius * ax,
                    minor_radius: minor_radius * ax,
                })
            }
        }
    }

    /// Offset the surface along its canonical outward normal by `d` (negative offsets inward).
    ///
    /// Returns `None` if offsetting collapses a curved surface to a non-positive radius.
    #[must_use]
    pub fn offset(&self, d: f64) -> Option<Self> {
        if !d.is_finite() {
            return None;
        }
        match *self {
            Self::Plane {
                origin,
                normal,
                ref_dir,
            } => Some(Self::Plane {
                origin: origin + normal * d,
                normal,
                ref_dir,
            }),
            Self::Cylinder {
                origin,
                axis,
                ref_dir,
                radius,
            } => {
                let r = radius + d;
                (r > 1e-9).then_some(Self::Cylinder {
                    origin,
                    axis,
                    ref_dir,
                    radius: r,
                })
            }
            Self::Cone {
                origin,
                axis,
                ref_dir,
                base_radius,
                semi_angle,
            } => {
                let (sa, ca) = semi_angle.sin_cos();
                let r0 = base_radius + d / ca;
                if r0 >= 0.0 {
                    Some(Self::Cone {
                        origin,
                        axis,
                        ref_dir,
                        base_radius: r0,
                        semi_angle,
                    })
                } else {
                    // Shift origin along +axis to the new apex where radius = 0.
                    let shift_z = -r0 / (sa / ca);
                    Some(Self::Cone {
                        origin: origin + axis * shift_z,
                        axis,
                        ref_dir,
                        base_radius: 0.0,
                        semi_angle,
                    })
                }
            }
            Self::Sphere {
                center,
                axis,
                ref_dir,
                radius,
            } => {
                let r = radius + d;
                (r > 1e-9).then_some(Self::Sphere {
                    center,
                    axis,
                    ref_dir,
                    radius: r,
                })
            }
            Self::Torus {
                center,
                axis,
                ref_dir,
                major_radius,
                minor_radius,
            } => {
                let r = minor_radius + d;
                (r > 1e-9 && major_radius > r + 1e-9).then_some(Self::Torus {
                    center,
                    axis,
                    ref_dir,
                    major_radius,
                    minor_radius: r,
                })
            }
        }
    }

    /// Apply a similarity transform around `pivot`: `p' = pivot + R * ((p - pivot) * sc) + shift`.
    pub(crate) fn hash_content(&self, key: &mut crate::op_cache::OpKeyBuilder) {
        let (kind, vecs, a, b) = match *self {
            Self::Plane { origin, normal, ref_dir } => (0, [origin, normal, ref_dir], 0.0, 0.0),
            Self::Cylinder { origin, axis, ref_dir, radius } => (1, [origin, axis, ref_dir], radius, 0.0),
            Self::Cone { origin, axis, ref_dir, base_radius, semi_angle } => {
                (2, [origin, axis, ref_dir], base_radius, semi_angle)
            }
            Self::Sphere { center, axis, ref_dir, radius } => (3, [center, axis, ref_dir], radius, 0.0),
            Self::Torus { center, axis, ref_dir, major_radius, minor_radius } => {
                (4, [center, axis, ref_dir], major_radius, minor_radius)
            }
        };
        key.word(kind);
        for v in vecs {
            for c in v.to_array() {
                key.word(c.to_bits());
            }
        }
        key.word(a.to_bits());
        key.word(b.to_bits());
    }

    #[must_use]
    pub fn similarity_transformed(
        &self,
        pivot: Vec3,
        sc: f64,
        rot: Option<&[[f64; 3]; 3]>,
        shift: Vec3,
    ) -> Option<Self> {
        let mut s = self.translated(-pivot).scaled(Vec3::new(sc, sc, sc))?;
        if let Some(m) = rot {
            s = s.rotated_mat3(m);
        }
        Some(s.translated(pivot + shift))
    }

    /// Check if two plane surfaces (with their respective `same_sense` flags) represent the exact
    /// same oriented geometric plane within `tol`.
    #[must_use]
    pub fn same_oriented_plane(
        &self,
        same_sense_a: bool,
        other: &Self,
        same_sense_b: bool,
        dist_tol: f64,
    ) -> bool {
        let (
            Self::Plane {
                origin: oa,
                normal: na,
                ..
            },
            Self::Plane {
                origin: ob,
                normal: nb,
                ..
            },
        ) = (*self, *other)
        else {
            return false;
        };
        let eff_a = if same_sense_a { na } else { -na };
        let eff_b = if same_sense_b { nb } else { -nb };
        eff_a.dot(eff_b) > 1.0 - 1e-8 && (ob - oa).dot(eff_a).abs() <= dist_tol
    }

    /// Check if two non-plane surfaces represent the same geometric quadric with the same oriented
    /// normal direction within `dist_tol`.
    #[must_use]
    pub fn same_oriented_quadric(
        &self,
        same_sense_a: bool,
        other: &Self,
        same_sense_b: bool,
        dist_tol: f64,
    ) -> bool {
        if same_sense_a != same_sense_b {
            return false;
        }
        match (*self, *other) {
            (
                Self::Cylinder {
                    origin: oa,
                    axis: aa,
                    radius: ra,
                    ..
                },
                Self::Cylinder {
                    origin: ob,
                    axis: ab,
                    radius: rb,
                    ..
                },
            ) => {
                let d = ob - oa;
                let perp = d - aa * d.dot(aa);
                aa.dot(ab).abs() > 1.0 - 1e-8 && (ra - rb).abs() <= dist_tol && perp.len() <= dist_tol
            }
            (
                Self::Sphere {
                    center: ca,
                    radius: ra,
                    ..
                },
                Self::Sphere {
                    center: cb,
                    radius: rb,
                    ..
                },
            ) => (ca - cb).len() <= dist_tol && (ra - rb).abs() <= dist_tol,
            (
                Self::Torus {
                    center: ca,
                    axis: aa,
                    major_radius: ma,
                    minor_radius: na,
                    ..
                },
                Self::Torus {
                    center: cb,
                    axis: ab,
                    major_radius: mb,
                    minor_radius: nb,
                    ..
                },
            ) => {
                (ca - cb).len() <= dist_tol
                    && aa.dot(ab).abs() > 1.0 - 1e-8
                    && (ma - mb).abs() <= dist_tol
                    && (na - nb).abs() <= dist_tol
            }
            _ => false,
        }
    }
}

/// Solve a 3×3 linear system `A x = b` via partial-pivoting Gaussian elimination.
/// Returns `None` if the matrix is singular or ill-conditioned.
pub fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut max_abs = a[col][col].abs();
        for (offset, row_vals) in a[(col + 1)..3].iter().enumerate() {
            let v = row_vals[col].abs();
            if v > max_abs {
                max_abs = v;
                pivot = col + 1 + offset;
            }
        }
        if !max_abs.is_finite() || max_abs < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        let pivot_row = a[col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for (dst, &src) in a[row][(col + 1)..3].iter_mut().zip(&pivot_row[(col + 1)..3]) {
                *dst -= factor * src;
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for k in (row + 1)..3 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Snap a polyhedral corner vertex `seed` to the exact intersection of 3 analytic surfaces via
/// damped 3×3 Newton-Raphson (`f_0 = f_1 = f_2 = 0`).
///
/// Returns `Some(p)` only when residuals drop below `1e-10` and `||p - seed|| <= max_disp`.
#[must_use]
pub fn snap_3_surfaces(
    s0: &AnalyticSurface,
    s1: &AnalyticSurface,
    s2: &AnalyticSurface,
    seed: Vec3,
    max_disp: f64,
) -> Option<Vec3> {
    let mut p = seed;
    for _ in 0..10 {
        let f0 = s0.signed_distance(p);
        let f1 = s1.signed_distance(p);
        let f2 = s2.signed_distance(p);
        let err = f0.abs().max(f1.abs()).max(f2.abs());
        if err < 1e-12 {
            return ((p - seed).len() <= max_disp).then_some(p);
        }
        let g0 = s0.unit_normal(p);
        let g1 = s1.unit_normal(p);
        let g2 = s2.unit_normal(p);
        let det = g0.dot(g1.cross(g2)).abs();
        if det < 1e-6 {
            return None;
        }
        let j = [
            [g0.x, g0.y, g0.z],
            [g1.x, g1.y, g1.z],
            [g2.x, g2.y, g2.z],
        ];
        let step = solve_3x3(j, [-f0, -f1, -f2])?;
        let dp = Vec3::new(step[0], step[1], step[2]);
        let dp_len = dp.len();
        if !dp_len.is_finite() || dp_len > max_disp * 4.0 {
            return None;
        }
        p += dp;
        if (p - seed).len() > max_disp * 2.0 {
            return None;
        }
        if dp_len < 1e-13 {
            break;
        }
    }
    let final_err = s0
        .signed_distance(p)
        .abs()
        .max(s1.signed_distance(p).abs())
        .max(s2.signed_distance(p).abs());
    (final_err < 1e-10 && (p - seed).len() <= max_disp).then_some(p)
}

/// Project `seed` onto the intersection curve `{f_a(p) = 0, f_b(p) = 0}` via Levenberg-Marquardt
/// damped 2×3 Gauss-Newton (`dp = -J^T (J J^T + lambda I)^{-1} f`).
///
/// Damping prevents divergence near rank-deficient tangential saddle points (e.g. equal-radius
/// orthogonal cylinders where `||grad(f_a) × grad(f_b)|| -> 0`).
#[must_use]
pub fn project_2_surfaces(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    seed: Vec3,
    max_disp: f64,
) -> Vec3 {
    let mut p = seed;
    for _ in 0..12 {
        let fa = sa.signed_distance(p);
        let fb = sb.signed_distance(p);
        let err = fa.abs().max(fb.abs());
        if err < 1e-12 {
            break;
        }
        let ga = sa.unit_normal(p);
        let gb = sb.unit_normal(p);
        let a00 = ga.dot(ga);
        let a01 = ga.dot(gb);
        let a11 = gb.dot(gb);
        let cross_sq = ga.cross(gb).len_sq();
        // Smooth LM damping when gradients are nearly parallel (tangential saddle).
        let lambda = if cross_sq < 1e-6 { 1e-5 } else { 0.0 };
        let m00 = a00 + lambda;
        let m11 = a11 + lambda;
        let det = m00 * m11 - a01 * a01;
        if !det.is_finite() || det.abs() < 1e-18 {
            break;
        }
        let inv_det = 1.0 / det;
        let y0 = (m11 * (-fa) - a01 * (-fb)) * inv_det;
        let y1 = (-a01 * (-fa) + m00 * (-fb)) * inv_det;
        let mut dp = ga * y0 + gb * y1;
        let dp_len = dp.len();
        if !dp_len.is_finite() {
            break;
        }
        if dp_len > max_disp {
            dp = dp * (max_disp / dp_len);
        }
        let cand = p + dp;
        if (cand - seed).len() > max_disp * 1.5 {
            break;
        }
        let cand_err = sa.signed_distance(cand).abs().max(sb.signed_distance(cand).abs());
        if cand_err <= err + 1e-13 {
            p = cand;
            if dp_len < 1e-13 {
                break;
            }
        } else {
            // Backtrack half-step once
            let half = p + dp * 0.5;
            let half_err = sa.signed_distance(half).abs().max(sb.signed_distance(half).abs());
            if half_err < err {
                p = half;
            } else {
                break;
            }
        }
    }
    p
}

/// Compute the exact unit tangent vector of the intersection curve `{f_a = 0, f_b = 0}` at `p`,
/// oriented to agree with `chord_hint`. Falls back smoothly to `chord_hint` right at a tangential
/// saddle where `||grad(f_a) × grad(f_b)|| < 1e-4`.
#[must_use]
pub fn intersection_tangent(
    sa: &AnalyticSurface,
    sb: &AnalyticSurface,
    p: Vec3,
    chord_hint: Vec3,
) -> Vec3 {
    let hint = if chord_hint.len_sq() > 1e-24 {
        chord_hint.normalized()
    } else {
        Vec3::X
    };
    let ga = sa.unit_normal(p);
    let gb = sb.unit_normal(p);
    let t = ga.cross(gb);
    let tl = t.len();
    if tl > 1e-4 {
        let dir = t / tl;
        if dir.dot(hint) >= 0.0 { dir } else { -dir }
    } else {
        hint
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cylinder_and_plane_snap_3_surfaces_exact() {
        let cyl = AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, 5.0);
        let pl_z = AnalyticSurface::plane(Vec3::new(0.0, 0.0, 2.0), Vec3::Z);
        let pl_x = AnalyticSurface::plane(Vec3::new(3.0, 0.0, 0.0), Vec3::X);
        let seed = Vec3::new(3.05, 3.92, 2.02);
        let snapped = snap_3_surfaces(&cyl, &pl_z, &pl_x, seed, 0.5).expect("snap must converge");
        assert!((snapped.x - 3.0).abs() < 1e-11);
        assert!((snapped.y - 4.0).abs() < 1e-11);
        assert!((snapped.z - 2.0).abs() < 1e-11);
    }

    #[test]
    fn equal_radius_orthogonal_cylinders_project_smoothly_at_saddle() {
        let c1 = AnalyticSurface::cylinder(Vec3::ZERO, Vec3::Z, 10.0);
        let c2 = AnalyticSurface::cylinder(Vec3::ZERO, Vec3::X, 10.0);
        // Near the saddle point (0, 10, 0) where both normals equal +Y
        let p = project_2_surfaces(&c1, &c2, Vec3::new(0.01, 9.95, 0.01), 1.0);
        assert!(p.is_finite());
        assert!(c1.signed_distance(p).abs() < 1e-6);
        assert!(c2.signed_distance(p).abs() < 1e-6);
    }

    #[test]
    fn cone_signed_distance_and_normal_match_iso_step_convention() {
        // Frustum r_bot=4 at z=-5, r_top=2 at z=+5 -> radius increases toward -Z
        let axis = -Vec3::Z;
        let origin = Vec3::new(0.0, 0.0, 5.0); // small end r=2
        let semi_angle = (2.0_f64 / 10.0).atan();
        let cone = AnalyticSurface::cone(origin, axis, 2.0, semi_angle);
        assert!(cone.signed_distance(Vec3::new(2.0, 0.0, 5.0)).abs() < 1e-12);
        assert!(cone.signed_distance(Vec3::new(4.0, 0.0, -5.0)).abs() < 1e-12);
        assert!(cone.signed_distance(Vec3::new(3.0, 0.0, 0.0)).abs() < 1e-12);
        let n = cone.unit_normal(Vec3::new(3.0, 0.0, 0.0));
        // Outward normal leans upward (+Z) and outward (+X)
        assert!(n.x > 0.9 && n.z > 0.1, "unexpected cone normal: {n:?}");
    }
}
