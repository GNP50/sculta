//! One shared stable sort for every element type.
//!
//! The standard library compiles a separate 5 to 18 KB sort for each `sort_by` closure. Here the
//! element type only pays for a short insertion sort and a permutation; the large algorithm runs
//! once, on indices. Results are exactly those of [`slice::sort_by`].
//!
//! Meant for lists that are short or sorted once per operation. Per-edge and per-vertex tables
//! keep the inlined `sort_unstable*` of the standard library.

use std::cmp::Ordering;

/// Up to this length elements are sorted in place without allocating.
const INSERTION_MAX: usize = 16;

pub(crate) trait SharedSort<T> {
    /// Same result as [`slice::sort_by`].
    fn sort_shared_by(&mut self, cmp: impl FnMut(&T, &T) -> Ordering);

    /// Same result as [`slice::sort_by_key`].
    fn sort_shared_by_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        self.sort_shared_by(|a, b| key(a).cmp(&key(b)));
    }
}

impl<T> SharedSort<T> for [T] {
    #[inline]
    fn sort_shared_by(&mut self, mut cmp: impl FnMut(&T, &T) -> Ordering) {
        sort_dyn(self, &mut cmp);
    }
}

fn sort_dyn<T>(v: &mut [T], cmp: &mut dyn FnMut(&T, &T) -> Ordering) {
    if v.len() <= INSERTION_MAX {
        for i in 1..v.len() {
            let mut j = i;
            while j > 0 && cmp(&v[j], &v[j - 1]) == Ordering::Less {
                v.swap(j, j - 1);
                j -= 1;
            }
        }
        return;
    }
    let mut order = sorted_order(v.len(), &mut |a, b| cmp(&v[a], &v[b]));
    // Element `order[i]` belongs at `i`: follow each cycle once.
    for start in 0..order.len() {
        let mut at = start;
        loop {
            let from = std::mem::replace(&mut order[at], at);
            if from == start || from == at {
                break;
            }
            v.swap(at, from);
            at = from;
        }
    }
}

#[inline(never)]
fn sorted_order(n: usize, cmp: &mut dyn FnMut(usize, usize) -> Ordering) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cmp(a, b));
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_standard_stable_sort() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for n in (0..70).chain([500, 5000]) {
            for distinct in [1, 3, 17, 1 << 40] {
                // The payload tells equal keys apart, so an unstable result would show.
                let mut a: Vec<(u64, usize)> = (0..n)
                    .map(|i| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        (s % distinct, i)
                    })
                    .collect();
                let mut b = a.clone();
                a.sort_shared_by(|x, y| y.0.cmp(&x.0));
                b.sort_by_key(|x| std::cmp::Reverse(x.0));
                assert_eq!(a, b);
                a.sort_shared_by_key(|x| x.0);
                b.sort_by_key(|x| x.0);
                assert_eq!(a, b);
            }
        }
    }
}
