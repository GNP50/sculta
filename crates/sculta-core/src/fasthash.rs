//! Deterministic multiply-rotate hasher for kernel-internal maps keyed by small integers
//! (vertex indices, edge keys, grid cells), where the default SipHash dominates lookup time.
//!
//! Not resistant to crafted collisions: keep it to keys derived from mesh topology or
//! quantized positions, never strings taken from scripts or files.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<IntHasher>>;
pub(crate) type FastSet<K> = HashSet<K, BuildHasherDefault<IntHasher>>;

pub(crate) fn map_with_capacity<K, V>(n: usize) -> FastMap<K, V> {
    FastMap::with_capacity_and_hasher(n, BuildHasherDefault::default())
}

pub(crate) fn set_with_capacity<K>(n: usize) -> FastSet<K> {
    FastSet::with_capacity_and_hasher(n, BuildHasherDefault::default())
}

#[derive(Default, Clone, Copy)]
pub(crate) struct IntHasher(u64);

impl Hasher for IntHasher {
    #[inline]
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(26) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    #[inline]
    fn write_i64(&mut self, x: i64) {
        self.write_u64(x as u64);
    }

    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }

    #[inline]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }

    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    /// hashbrown takes the bucket from the low bits and the tag from the high ones; fold the
    /// well-mixed high half down so both are good.
    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    #[test]
    fn grid_and_edge_keys_spread_over_buckets_and_tags() {
        let bh = BuildHasherDefault::<IntHasher>::default();
        let n = 64i64;
        let mut low = FastSet::default();
        let mut full = FastSet::default();
        for x in 0..n {
            for y in 0..n {
                for z in -8..8 {
                    let h = bh.hash_one((x, y, z));
                    full.insert(h);
                    low.insert(h & 0xFFFF);
                }
            }
        }
        // 65536 keys: no full collisions, and about 1 - 1/e of the 65536 low-bit buckets used.
        assert_eq!(full.len(), 65_536);
        assert!(low.len() > 36_000, "low bits cluster: {}", low.len());
    }
}
