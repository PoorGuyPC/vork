//! Host memory for what a document's counts ask for.
//!
//! An accessor may omit its bufferView, and any number of primitives, morph
//! targets, animation channels and placements may read one accessor, so the size
//! of a file bounds nothing. Every reader admits its next allocations here first;
//! what earlier ones kept is already missing from the measured memory.
use anyhow::{Result, ensure};
use std::fmt::Display;
use std::sync::atomic::{AtomicU64, Ordering};

/// Requests may add up to this much between two measurements.
const UNMEASURED: u64 = 64 << 20;

/// Bytes of several arrays of `(rows, bytes per row)`.
pub(crate) fn bytes(arrays: &[(usize, usize)]) -> u64 {
    arrays.iter().fold(0, |sum: u64, &(rows, size)| sum.saturating_add((rows as u64).saturating_mul(size as u64)))
}

/// Refuse arrays that do not fit the host memory now available.
pub(crate) fn admit(what: impl Display, arrays: &[(usize, usize)]) -> Result<()> {
    #[cfg(test)]
    if let Some(result) = test::take(&what, bytes(arrays)) {
        return result;
    }
    static PENDING: AtomicU64 = AtomicU64::new(0);
    admit_with(&PENDING, what, bytes(arrays), crate::subdivision::host_budget)
}

fn admit_with(pending: &AtomicU64, what: impl Display, bytes: u64, budget: impl FnOnce() -> u64) -> Result<()> {
    let earlier = pending.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |sum| Some(sum.saturating_add(bytes)));
    if earlier.unwrap_or_default().saturating_add(bytes) < UNMEASURED {
        return Ok(());
    }
    pending.store(0, Ordering::Relaxed);
    fits(what, bytes.max(UNMEASURED), budget())
}

fn fits(what: impl Display, needed: u64, available: u64) -> Result<()> {
    ensure!(
        needed <= available,
        "{what} needs {needed} bytes of host memory with {available} bytes available; \
         reduce its element counts or split the asset"
    );
    Ok(())
}

/// A budget of this thread that every request draws on, as if all were kept.
#[cfg(test)]
pub(crate) mod test {
    use super::*;
    use std::cell::Cell;

    thread_local!(static BUDGET: Cell<Option<u64>> = const { Cell::new(None) });

    /// Run `work` with `budget` bytes; also return what it left.
    pub(crate) fn with_budget<T>(budget: u64, work: impl FnOnce() -> T) -> (T, u64) {
        BUDGET.set(Some(budget));
        let result = work();
        (result, BUDGET.take().unwrap())
    }

    pub(super) fn take(what: &impl Display, bytes: u64) -> Option<Result<()>> {
        BUDGET.get().map(|available| {
            fits(what, bytes, available)?;
            BUDGET.set(Some(available - bytes));
            Ok(())
        })
    }

    #[test]
    fn small_requests_are_measured_together() {
        let pending = AtomicU64::new(0);
        let unmeasured = || -> u64 { panic!("measured too early") };
        admit_with(&pending, "a", UNMEASURED / 2, unmeasured).unwrap();
        admit_with(&pending, "b", UNMEASURED / 2 - 1, unmeasured).unwrap();
        // Together they reach the limit, so the memory they left is measured.
        assert!(admit_with(&pending, "c", 1, || UNMEASURED - 1).is_err());
        admit_with(&pending, "d", UNMEASURED - 1, unmeasured).unwrap();
        admit_with(&pending, "e", 1, || UNMEASURED).unwrap();
        // A large request is measured by itself, whatever came before.
        let error = admit_with(&pending, "f", u64::MAX, || 1 << 40).unwrap_err().to_string();
        assert!(error.starts_with(&format!("f needs {} bytes of host memory with {} bytes", u64::MAX, 1u64 << 40)), "{error}");
        assert_eq!(bytes(&[(usize::MAX, 80), (3, 4)]), u64::MAX);
    }
}
