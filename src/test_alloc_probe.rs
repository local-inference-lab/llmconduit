//! Crate-internal, test-only allocation probe shared across unit-test modules.
//! There can be exactly one `#[global_allocator]` per crate, so this is the single
//! home for the allocator-observing probe; modules that need to bound a hot path's
//! heap use (for example the `sse_guard` reject path) arm it rather than defining
//! their own allocator.
//!
//! [`peak_alloc_during`] / [`peak_alloc_during_async`] report the largest single
//! allocation `>= THRESHOLD` made on the current thread while armed. This catches
//! code that materializes a whole body/chunk in one allocation
//! (`Bytes::copy_from_slice`, `serde_json::from_slice::<Value>` over a 10 MiB
//! body, `buf = carry ++ chunk`).
//!
//! Both arm via an RAII [`ArmGuard`] so a panic inside the measured closure cannot
//! leave the probe armed for later tests on the same thread.
//!
//! Inert by construction outside the probe: the global allocator does one
//! thread-local `Cell` read per `alloc` and returns immediately unless this thread
//! is armed, so the rest of the suite pays almost nothing, and release builds
//! exclude the whole `#[cfg(test)]` module. Arming is thread-local, so tests
//! running in parallel are never observed; only allocations on the arming thread
//! between arm/disarm count.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// Whether this thread is currently inside an armed region.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    /// Only allocations `>= THRESHOLD` bytes count toward [`PEAK`] — filters out
    /// incidental small allocations so the probe fires only on a body/chunk-sized
    /// copy.
    static THRESHOLD: Cell<usize> = const { Cell::new(usize::MAX) };
    /// High-water mark of the largest single recorded allocation, in bytes.
    static PEAK: Cell<usize> = const { Cell::new(0) };
    /// Re-entrancy guard so an allocation made *inside* the hook (the hook makes
    /// none) cannot recurse into recording.
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

/// A passthrough `System` allocator that, only while the current thread is armed,
/// records the largest single allocation `>= threshold`.
struct ProbeAlloc;

// SAFETY: every method forwards verbatim to `System`; the recording side does not
// allocate and is re-entrancy-guarded, so it cannot perturb allocation.
unsafe impl GlobalAlloc for ProbeAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let np = unsafe { System.realloc(ptr, layout, new_size) };
        if !np.is_null() {
            // Treat `new_size` as a single allocation for the largest-single peak.
            record_alloc(new_size);
        }
        np
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Record an allocation of `size` against this thread iff armed: when
/// `size >= threshold`, bump the largest-single peak. During teardown a
/// thread-local may be destroyed, so `try_with` degrades to a no-op.
fn record_alloc(size: usize) {
    if !ARMED.try_with(|c| c.get()).unwrap_or(false) {
        return;
    }
    let reentrant = IN_HOOK.with(|c| {
        let was = c.get();
        c.set(true);
        was
    });
    if !reentrant {
        let threshold = THRESHOLD.with(|c| c.get());
        if size >= threshold {
            PEAK.with(|c| c.set(c.get().max(size)));
        }
        IN_HOOK.with(|c| c.set(false));
    }
}

#[global_allocator]
static GLOBAL: ProbeAlloc = ProbeAlloc;

/// RAII arm guard: arms the current thread on construction and disarms on drop, so
/// a panic inside the measured closure cannot leave the probe armed for later tests
/// on the same thread. Resets the peak on arm.
struct ArmGuard;

impl ArmGuard {
    fn arm(threshold: usize) -> Self {
        PEAK.with(|c| c.set(0));
        THRESHOLD.with(|c| c.set(threshold));
        ARMED.with(|c| c.set(true));
        ArmGuard
    }
}

impl Drop for ArmGuard {
    fn drop(&mut self) {
        ARMED.with(|c| c.set(false));
    }
}

/// Run `body` with the probe armed; return the largest single allocation
/// `>= threshold` (0 if none). Allocations before the call are not counted. The
/// RAII guard disarms even if `body` panics.
pub(crate) fn peak_alloc_during<R>(threshold: usize, body: impl FnOnce() -> R) -> (R, usize) {
    let _guard = ArmGuard::arm(threshold);
    let out = body();
    let peak = PEAK.with(|c| c.get());
    (out, peak)
}

/// `async` sibling of [`peak_alloc_during`]: arm across an `.await`-driven section.
/// Sound only on a current-thread runtime (the `#[tokio::test]` default), where
/// polling happens inline on the arming thread.
pub(crate) async fn peak_alloc_during_async<F, R>(threshold: usize, fut: F) -> (R, usize)
where
    F: std::future::Future<Output = R>,
{
    let _guard = ArmGuard::arm(threshold);
    let out = fut.await;
    let peak = PEAK.with(|c| c.get());
    (out, peak)
}
