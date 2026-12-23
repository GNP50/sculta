//! Pure-Rust MagicaVoxel (`.vox` v150) importer & voxelizer exporter.
//!
//! - Import reads RIFF `VOX ` (`SIZE`, `XYZI`, `RGBA`) chunks and emits a watertight exposed-face
//!   surface mesh (no internal walls) with per-face RGBA colors.
//! - Export voxelizes any `PolyMesh` via Z-ray parity scanline fill into a bounded grid
//!   (max axis up to 128, default 32) with quantized `RGBA` palette colors.

use crate::sorting::SharedSort as _;
use super::{
    ensure_outward_winding_if_closed, exact_position_key, representative_color, MAX_IMPORT_BYTES,
    MAX_IMPORT_FACES,
};
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use smallvec::SmallVec;
use std::collections::{HashMap, HashSet};

fn default_vox_palette() -> [[u8; 4]; 256] {
    // Standard MagicaVoxel fallback palette (simplified RGB cube + grayscale ramp).
    let mut pal = [[200u8, 200, 200, 255]; 256];
    pal[0] = [0, 0, 0, 0];
    let mut idx = 1usize;
    for r in (0..=5).rev() {
        for g in (0..=5).rev() {
            for b in (0..=5).rev() {
                if idx < 217 {
                    pal[idx] = [(r * 51) as u8, (g * 51) as u8, (b * 51) as u8, 255];
                    idx += 1;
                }
            }
        }
    }
    for (i, slot) in pal.iter_mut().enumerate().skip(217) {
        let g = (((i - 217) * 255) / 38) as u8;
        *slot = [g, g, g, 255];
    }
    pal
}

/// Import a MagicaVoxel `.vox` binary file as named voxel-model parts.
pub fn read_vox_parts(bytes: &[u8]) -> Result<Vec<(String, PolyMesh)>, String> {
    if bytes.len() > MAX_IMPORT_BYTES {
        return Err(format!("VOX exceeds max size ({MAX_IMPORT_BYTES} bytes)"));
    }
    if bytes.len() < 20 || &bytes[0..4] != b"VOX " {
        return Err("invalid VOX header (expected 'VOX ')".into());
    }
    let mut models: Vec<Vec<(i32, i32, i32, u8)>> = Vec::new();
    let mut palette = default_vox_palette();

    fn parse_chunks(
        bytes: &[u8],
        start: usize,
        end: usize,
        models: &mut Vec<Vec<(i32, i32, i32, u8)>>,
        palette: &mut [[u8; 4]; 256],
        depth: usize,
    ) -> Result<(), String> {
        if depth > 16 {
            return Err("VOX chunk nesting too deep".into());
        }
        let mut cur = start;
        while cur + 12 <= end {
            let id = &bytes[cur..cur + 4];
            let content_sz = u32::from_le_bytes([
                bytes[cur + 4],
                bytes[cur + 5],
                bytes[cur + 6],
                bytes[cur + 7],
            ]) as usize;
            let children_sz = u32::from_le_bytes([
                bytes[cur + 8],
                bytes[cur + 9],
                bytes[cur + 10],
                bytes[cur + 11],
            ]) as usize;
            let content_start = cur + 12;
            let content_end = content_start
                .checked_add(content_sz)
                .filter(|&e| e <= end)
                .ok_or_else(|| "truncated VOX chunk content".to_string())?;
            let child_end = content_end
                .checked_add(children_sz)
                .filter(|&e| e <= end)
                .ok_or_else(|| "truncated VOX children chunk".to_string())?;

            if id == b"XYZI" {
                if content_sz < 4 {
                    return Err("truncated VOX XYZI chunk".into());
                }
                let n = u32::from_le_bytes([
                    bytes[content_start],
                    bytes[content_start + 1],
                    bytes[content_start + 2],
                    bytes[content_start + 3],
                ]) as usize;
                if n > MAX_IMPORT_FACES / 2 || content_start + 4 + n * 4 > content_end {
                    return Err("VOX XYZI voxel count out of bounds".into());
                }
                let mut vox = Vec::with_capacity(n);
                for i in 0..n {
                    let o = content_start + 4 + i * 4;
                    vox.push((
                        i32::from(bytes[o]),
                        i32::from(bytes[o + 1]),
                        i32::from(bytes[o + 2]),
                        bytes[o + 3],
                    ));
                }
                models.push(vox);
            } else if id == b"RGBA" && content_sz >= 1024 {
                for i in 0..255 {
                    let o = content_start + i * 4;
                    palette[i + 1] = [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]];
                }
            }

            if children_sz > 0 {
                parse_chunks(bytes, content_end, child_end, models, palette, depth + 1)?;
            }
            cur = child_end;
        }
        Ok(())
    }

    parse_chunks(bytes, 8, bytes.len(), &mut models, &mut palette, 0)?;

    let mut parts = Vec::new();
    let mut total_faces = 0usize;

    for (mi, vox_list) in models.into_iter().enumerate() {
        if vox_list.is_empty() {
            continue;
        }
        let occupied: HashSet<(i32, i32, i32)> =
            vox_list.iter().map(|&(x, y, z, _)| (x, y, z)).collect();
        let mut mesh = PolyMesh::new();
        let mut weld: HashMap<(u64, u64, u64), usize> = HashMap::new();

        // 6 face directions: (dx, dy, dz) + 4 CCW outward corners on unit cube [0,1]^3.
        const FACES: [([i32; 3], [[f64; 3]; 4]); 6] = [
            (
                [1, 0, 0],
                [
                    [1.0, 0.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [1.0, 1.0, 1.0],
                    [1.0, 0.0, 1.0],
                ],
            ),
            (
                [-1, 0, 0],
                [
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
            ),
            (
                [0, 1, 0],
                [
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 1.0, 1.0],
                    [1.0, 1.0, 1.0],
                ],
            ),
            (
                [0, -1, 0],
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                ],
            ),
            (
                [0, 0, 1],
                [
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
            ),
            (
                [0, 0, -1],
                [
                    [0.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
            ),
        ];

        let imported_tag = [crate::mesh::Tag::from("imported")];
        for (x, y, z, ci) in vox_list {
            let rgba_u8 = palette[usize::from(ci)];
            let col = [
                f32::from(rgba_u8[0]) / 255.0,
                f32::from(rgba_u8[1]) / 255.0,
                f32::from(rgba_u8[2]) / 255.0,
                f32::from(rgba_u8[3]) / 255.0,
            ];
            for (dir, corners) in FACES {
                if occupied.contains(&(x + dir[0], y + dir[1], z + dir[2])) {
                    continue;
                }
                if total_faces >= MAX_IMPORT_FACES {
                    return Err(format!("VOX exceeds max face budget ({MAX_IMPORT_FACES})"));
                }
                let mut ring: SmallVec<[usize; 4]> = SmallVec::new();
                for c in corners {
                    let p = Vec3::new(
                        f64::from(x) + c[0],
                        f64::from(y) + c[1],
                        f64::from(z) + c[2],
                    );
                    let vi = *weld
                        .entry(exact_position_key(p))
                        .or_insert_with(|| mesh.add_vert(p));
                    ring.push(vi);
                }
                let fi = mesh.add_face_with_tags(ring, 0, None, &imported_tag);
                mesh.faces[fi].colors = vec![col; 4];
                total_faces += 1;
            }
        }
        if !mesh.faces.is_empty() {
            ensure_outward_winding_if_closed(&mut mesh);
            parts.push((format!("vox_{}", mi + 1), mesh));
        }
    }

    if parts.is_empty() {
        return Err("VOX file contained no voxels".into());
    }
    Ok(parts)
}

/// Import a MagicaVoxel `.vox` binary file merged into a single `PolyMesh`.
pub fn read_vox_bytes(bytes: &[u8]) -> Result<PolyMesh, String> {
    let parts = read_vox_parts(bytes)?;
    let mut iter = parts.into_iter();
    let (_, mut merged) = iter
        .next()
        .ok_or_else(|| "VOX file contained no voxels".to_string())?;
    for (_, part) in iter {
        merged.append_mesh(&part);
    }
    Ok(merged)
}

fn ray_tri_z_hit(px: f64, py: f64, a: Vec3, b: Vec3, c: Vec3) -> Option<f64> {
    let ax = a.x - px;
    let ay = a.y - py;
    let bx = b.x - px;
    let by = b.y - py;
    let cx = c.x - px;
    let cy = c.y - py;
    let u = bx * cy - by * cx;
    let v = cx * ay - cy * ax;
    let w = ax * by - ay * bx;
    let denom = u + v + w;
    if denom.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / denom;
    let bu = u * inv;
    let bv = v * inv;
    let bw = w * inv;
    if bu >= -1e-9 && bv >= -1e-9 && bw >= -1e-9 {
        Some(bu * a.z + bv * b.z + bw * c.z)
    } else {
        None
    }
}

fn face_rgba_u8(mesh: &PolyMesh, fi: usize, fallback: [u8; 4]) -> [u8; 4] {
    let f = &mesh.faces[fi];
    let col = if !f.colors.is_empty() {
        let mut s = [0.0f32; 4];
        for c in &f.colors {
            for k in 0..4 {
                s[k] += c[k];
            }
        }
        let inv = 1.0 / (f.colors.len() as f32);
        [s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv]
    } else if let Some(mat) = mesh.materials.get(usize::from(f.mat_id)) {
        mat.color
    } else {
        return fallback;
    };
    [
        (col[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn alloc_palette_idx(
    rgba: [u8; 4],
    pal: &mut [[u8; 4]; 256],
    used: &mut usize,
    map: &mut HashMap<[u8; 4], u8>,
) -> u8 {
    if let Some(&idx) = map.get(&rgba) {
        return idx;
    }
    if *used < 255 {
        *used += 1;
        let idx = *used as u8;
        pal[*used] = rgba;
        map.insert(rgba, idx);
        return idx;
    }
    // Find nearest existing palette slot when >255 unique colors exist.
    let mut best_idx = 1u8;
    let mut best_d = u32::MAX;
    for (i, &p) in pal.iter().enumerate().skip(1) {
        let d = (i32::from(p[0]) - i32::from(rgba[0])).unsigned_abs().pow(2)
            + (i32::from(p[1]) - i32::from(rgba[1])).unsigned_abs().pow(2)
            + (i32::from(p[2]) - i32::from(rgba[2])).unsigned_abs().pow(2);
        if d < best_d {
            best_d = d;
            best_idx = i as u8;
        }
    }
    best_idx
}

/// Voxelize a `PolyMesh` into a MagicaVoxel `.vox` v150 binary file (max axis clamped to `4..=128`),
/// preserving per-face and per-material colors in the 255-slot `RGBA` palette.
pub fn write_vox_bytes(mesh: &PolyMesh, max_axis: usize) -> Result<Vec<u8>, String> {
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return Err("cannot export empty mesh to VOX".into());
    }
    let bb = mesh.aabb();
    if !bb.is_valid() {
        return Err("cannot voxelize mesh with invalid bounds".into());
    }
    let size = bb.size();
    let longest = size.x.max(size.y).max(size.z);
    if longest <= 1e-12 || !longest.is_finite() {
        return Err("cannot voxelize degenerate zero-size mesh".into());
    }
    let res = max_axis.clamp(4, 128);
    let step = longest / (res as f64);
    let nx = ((size.x / step).ceil() as usize).clamp(1, res);
    let ny = ((size.y / step).ceil() as usize).clamp(1, res);
    let nz = ((size.z / step).ceil() as usize).clamp(1, res);

    let col_f = representative_color(mesh);
    let fallback_rgba = [
        (col_f[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col_f[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col_f[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        (col_f[3].clamp(0.0, 1.0) * 255.0).round() as u8,
    ];
    let mut pal = default_vox_palette();
    let mut pal_used = 0usize;
    let mut pal_map: HashMap<[u8; 4], u8> = HashMap::new();

    // Collect triangles tagged with their quantized palette index.
    let mut tris: Vec<(Vec3, Vec3, Vec3, u8)> = Vec::new();
    for fi in 0..mesh.faces.len() {
        let rgba = face_rgba_u8(mesh, fi, fallback_rgba);
        let ci = alloc_palette_idx(rgba, &mut pal, &mut pal_used, &mut pal_map);
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            tris.push((mesh.verts[ia], mesh.verts[ib], mesh.verts[ic], ci));
        }
    }

    let mut voxels: Vec<(u8, u8, u8, u8)> = Vec::new();
    let mut hits: Vec<(f64, u8)> = Vec::new();
    for ix in 0..nx {
        let px = bb.min.x + (ix as f64 + 0.5) * step + 1.37e-7 * step;
        for iy in 0..ny {
            let py = bb.min.y + (iy as f64 + 0.5) * step + 2.11e-7 * step;
            hits.clear();
            for &(a, b, c, ci) in &tris {
                let min_x = a.x.min(b.x).min(c.x);
                let max_x = a.x.max(b.x).max(c.x);
                if px < min_x || px > max_x {
                    continue;
                }
                let min_y = a.y.min(b.y).min(c.y);
                let max_y = a.y.max(b.y).max(c.y);
                if py < min_y || py > max_y {
                    continue;
                }
                if let Some(zh) = ray_tri_z_hit(px, py, a, b, c) {
                    hits.push((zh, ci));
                }
            }
            hits.sort_shared_by(|a, b| a.0.total_cmp(&b.0));
            for iz in 0..nz {
                let pz = bb.min.z + (iz as f64 + 0.5) * step;
                let below = hits.partition_point(|&(z, _)| z < pz);
                if below % 2 == 1 {
                    // Use the color of the nearest enclosing surface hit.
                    let ci = if below < hits.len() {
                        let d_lo = (pz - hits[below - 1].0).abs();
                        let d_hi = (hits[below].0 - pz).abs();
                        if d_hi < d_lo {
                            hits[below].1
                        } else {
                            hits[below - 1].1
                        }
                    } else {
                        hits[below - 1].1
                    };
                    voxels.push((ix as u8, iy as u8, iz as u8, ci));
                }
            }
        }
    }

    // Fallback for open/sheet meshes where parity scanline found no interior: mark surface cells.
    if voxels.is_empty() {
        let mut seen = HashSet::new();
        for &(a, b, c, ci) in &tris {
            for p in [a, b, c, (a + b + c) * (1.0 / 3.0)] {
                let ix =
                    (((p.x - bb.min.x) / step).floor() as isize).clamp(0, nx as isize - 1) as u8;
                let iy =
                    (((p.y - bb.min.y) / step).floor() as isize).clamp(0, ny as isize - 1) as u8;
                let iz =
                    (((p.z - bb.min.z) / step).floor() as isize).clamp(0, nz as isize - 1) as u8;
                if seen.insert((ix, iy, iz)) {
                    voxels.push((ix, iy, iz, ci));
                }
            }
        }
    }

    // Build SIZE + XYZI + RGBA child chunks inside MAIN.
    let mut children = Vec::with_capacity(64 + voxels.len() * 4 + 1040);
    // SIZE chunk
    children.extend_from_slice(b"SIZE");
    children.extend_from_slice(&12u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    children.extend_from_slice(&(nx as u32).to_le_bytes());
    children.extend_from_slice(&(ny as u32).to_le_bytes());
    children.extend_from_slice(&(nz as u32).to_le_bytes());

    // XYZI chunk
    let xyzi_len = (4 + voxels.len() * 4) as u32;
    children.extend_from_slice(b"XYZI");
    children.extend_from_slice(&xyzi_len.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    children.extend_from_slice(&(voxels.len() as u32).to_le_bytes());
    for (x, y, z, ci) in voxels {
        children.extend_from_slice(&[x, y, z, ci]);
    }

    // RGBA chunk (256 entries, slot 0 is palette index 1)
    children.extend_from_slice(b"RGBA");
    children.extend_from_slice(&1024u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    for entry in &pal[1..256] {
        children.extend_from_slice(entry);
    }
    children.extend_from_slice(&[0, 0, 0, 0]);

    let mut out = Vec::with_capacity(20 + children.len());
    out.extend_from_slice(b"VOX ");
    out.extend_from_slice(&150u32.to_le_bytes());
    out.extend_from_slice(b"MAIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(children.len() as u32).to_le_bytes());
    out.extend_from_slice(&children);
    Ok(out)
}
