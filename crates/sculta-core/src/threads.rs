//! Threads shared by everything that runs in parallel.
//!
//! Work nests: statements of a script run side by side, and so do the triangles of one boolean.
//! All of them borrow helpers from one count, so that together they keep to one thread per core.
//! Results never depend on how many helpers there are.

use std::ops::Range;

#[cfg(not(target_arch = "wasm32"))]
pub use native::{limit, Helpers};

/// Split `0..len` into ranges, run `work` on each and return the results in order. `micros` is
/// about how long the whole takes on one thread. On WebAssembly there is one range.
#[cfg(target_arch = "wasm32")]
pub(crate) fn map_ranges<T>(len: usize, _micros: usize, work: impl Fn(Range<usize>) -> T) -> Vec<T> {
    vec![work(0..len)]
}

/// Starting a thread takes up to 100 microseconds.
#[cfg(not(target_arch = "wasm32"))]
const MICROS_PER_THREAD: usize = 300;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn map_ranges<T: Send>(
    len: usize,
    micros: usize,
    work: impl Fn(Range<usize>) -> T + Sync,
) -> Vec<T> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let helpers = Helpers::borrow((micros / MICROS_PER_THREAD).min(len).saturating_sub(1));
    if helpers.count() == 0 {
        return vec![work(0..len)];
    }
    // More ranges than threads, because some take much longer than others.
    let ranges = (8 * (helpers.count() + 1)).min(len);
    let next = AtomicUsize::new(0);
    let run = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= ranges {
                return done;
            }
            done.push((i, work(len * i / ranges..len * (i + 1) / ranges)));
        }
    };
    let mut done = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..helpers.count())
            .map_while(|_| std::thread::Builder::new().spawn_scoped(scope, run).ok())
            .collect();
        let mut done = run();
        for handle in handles {
            done.extend(handle.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
        }
        done
    });
    done.sort_unstable_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    /// Threads to use at most: `SCULTA_THREADS`, or one per core. `1` runs everything in order.
    pub fn limit() -> usize {
        static LIMIT: OnceLock<usize> = OnceLock::new();
        *LIMIT.get_or_init(|| {
            std::env::var("SCULTA_THREADS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .filter(|&n| n > 0)
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
        })
    }

    static BORROWED: AtomicUsize = AtomicUsize::new(0);

    /// Permission to run some extra threads, given back on drop.
    #[derive(Debug)]
    pub struct Helpers(usize);

    impl Helpers {
        /// As many of `wanted` as are free, possibly none.
        #[must_use]
        pub fn borrow(wanted: usize) -> Self {
            let most = limit() - 1;
            let mut got = 0;
            if wanted > 0 && most > 0 {
                let _ = BORROWED.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    got = wanted.min(most.saturating_sub(used));
                    (got > 0).then_some(used + got)
                });
            }
            Self(got)
        }

        #[must_use]
        pub fn count(&self) -> usize {
            self.0
        }

        /// Let others use one thread while the calling one waits in `wait`.
        pub fn lend<T>(wait: impl FnOnce() -> T) -> T {
            struct TakeBack;
            impl Drop for TakeBack {
                fn drop(&mut self) {
                    // This can pass the limit for a moment, until a borrower finishes.
                    BORROWED.fetch_add(1, Ordering::Relaxed);
                }
            }
            BORROWED.fetch_sub(1, Ordering::Relaxed);
            let _take_back = TakeBack;
            wait()
        }
    }

    impl Drop for Helpers {
        fn drop(&mut self) {
            BORROWED.fetch_sub(self.0, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::map_ranges;

    #[test]
    fn ranges_cover_everything_in_order() {
        for len in [0, 1, 7, 100, 10_001] {
            let parts = map_ranges(len, 10_000, |range| range.collect::<Vec<usize>>());
            assert_eq!(parts.concat(), (0..len).collect::<Vec<usize>>());
        }
    }
}
