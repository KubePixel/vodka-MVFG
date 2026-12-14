//! Which of a frame's render phases a recording thread of the title takes
//! next: some of the threads take a long one ahead of the title's order.
//!
//! The title queues every phase of a frame at once, in the frame's order
//! (`larp_game::hooks::PhaseQueue`), and the long phases stand late in it:
//! lighting is the 75th of 80 and one thread records it for 12 ms. So a
//! frame's recording ended with one thread at work and the rest idle; in
//! the world lighting stood 6 ms in the queue of a 22.6 ms frame (2026-12,
//! eight threads; with this, 44.7 fps became 47.3 there).
//!
//! Not every thread may go ahead: a task taken out of the order has no
//! page reservation, and when every thread took the longest that waited,
//! all of them stood waiting for pages that the tasks left in the queue
//! held (the title's watchdog ended that run). So at most three threads in
//! eight are ahead at a time (one in the build's five, where it changed no
//! frame rate), and the others take the oldest, as the title does: each of their tasks has a reservation as it has with that many
//! threads and no change, and their finishing is what brings the pages to
//! the tasks ahead. Nothing else changes: the title waits for the tasks and
//! sends their lists in the order it made them.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::time::Instant;

use larp_game::hooks::PhaseQueue;

/// The ring's entries.
const RING: usize = 128;
/// A phase whose task took this many microseconds is long: worth taking
/// ahead of the order.
const LONG: u32 = 3_000;

static QUEUE: OnceLock<(usize, PhaseQueue)> = OnceLock::new();
/// By a phase's number (its low byte), in microseconds: how long its
/// longest task took lately, and in the frame being recorded. Written under
/// the queue's lock, as is `AHEAD`.
static TOOK: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
static TAKES: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];
/// The threads whose task was taken ahead of the order.
static AHEAD: AtomicU32 = AtomicU32::new(0);
/// Whether a task was taken since the times were last carried over.
static TAKEN: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// The task this thread took last: its phase, when, and whether ahead
    /// of the order.
    static MINE: Cell<Option<(u8, Instant, bool)>> = const { Cell::new(None) };
}

/// How many of `workers` threads may be ahead of the order at a time.
fn may_be_ahead(workers: u32) -> u32 {
    workers * 3 / 8
}

/// Which of the waiting tasks (their phases' times, the oldest first) is
/// taken by a thread that may go ahead: the longest of the long ones (the
/// oldest of equals); with none, the oldest.
fn pick(waiting: impl Iterator<Item = u32>) -> usize {
    let mut longest = (0, LONG - 1);
    for (k, took) in waiting.enumerate() {
        if took > longest.1 {
            longest = (k, took);
        }
    }
    longest.0
}

/// Makes entry `k` after `head` the one at `head`, the entries before it
/// each one place later.
fn bring(ring: &mut [usize], head: usize, k: usize) {
    let len = ring.len();
    let at = |j: usize| (head + j) % len;
    let task = ring[at(k)];
    for j in (0..k).rev() {
        ring[at(j + 1)] = ring[at(j)];
    }
    ring[at(0)] = task;
}

/// A frame's times become the times the next frames are ordered by; a phase
/// that ran no task keeps three quarters of its time.
fn carry_over() {
    for (took, takes) in TOOK.iter().zip(&TAKES) {
        let kept = took.load(Relaxed) / 4 * 3;
        took.store(takes.swap(0, Relaxed).max(kept), Relaxed);
    }
}

/// In place of the worker's call that takes the queue's lock: the call,
/// then, for a thread that may go ahead, the task to take is made the
/// oldest.
extern "system" fn take(lock: usize) {
    let Some(&(base, q)) = QUEUE.get() else { return };
    // SAFETY: the function the call named, with its argument.
    let original: extern "system" fn(usize) = unsafe { std::mem::transmute(base + q.lock) };
    original(lock);
    if let Some((id, since, ahead)) = MINE.take() {
        TAKES[id as usize].fetch_max(since.elapsed().as_micros().min(u32::MAX as u128) as u32, Relaxed);
        if ahead {
            AHEAD.fetch_sub(1, Relaxed);
        }
    }
    // SAFETY: the title's queue, whose lock this thread holds: counts and
    // a ring of pointers to tasks, each null or a live task's.
    unsafe {
        let waiting = ((base + q.waiting) as *const u32).read() as usize;
        let head = (((base + q.taken) as *const u32).read() as usize + 1) % RING;
        let ring = std::slice::from_raw_parts_mut((base + q.ring) as *mut usize, RING);
        let tasks = (0..waiting.min(RING)).take_while(|k| ring[(head + k) % RING] != 0).count();
        if tasks == 0 {
            // A null, at which this worker leaves: the frame's tasks are taken.
            if TAKEN.swap(false, Relaxed) {
                carry_over();
            }
            return;
        }
        let id = |task: usize| ((task + q.id) as *const u32).read_unaligned() as u8;
        let k = match AHEAD.load(Relaxed) < may_be_ahead(crate::subrender::threads() as u32) {
            true => pick((0..tasks).map(|k| TOOK[id(ring[(head + k) % RING]) as usize].load(Relaxed))),
            false => 0,
        };
        if k > 0 {
            bring(ring, head, k);
            AHEAD.fetch_add(1, Relaxed);
        }
        MINE.set(Some((id(ring[head]), Instant::now(), k > 0)));
        TAKEN.store(true, Relaxed);
    }
}

/// Makes some of the title's recording threads in the image at `base` take
/// a long phase ahead of the order, if it is a build we have the queue
/// for. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let Some(q) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases).and_then(|p| p.queue) else {
        tracing::debug!("hook: none for this build (the order of the render phases); the title takes the oldest");
        return;
    };
    let _ = QUEUE.set((base, q));
    // SAFETY: a direct call of this exact image (its hash), compared by the
    // patch; the hook has the called function's signature; no title code
    // runs yet.
    match unsafe { larp_loader::call_site(base + q.take.rva, &q.take.bytes, take as *const () as usize) } {
        Ok(()) => {
            let threads = crate::subrender::threads() as u32;
            tracing::info!("render phases: {} of the {threads} recording threads take the longest phase that waits, the others the oldest", may_be_ahead(threads));
        }
        Err(e) => tracing::warn!("hook: the workers' take at title+{:#x} not changed: {e}; the title takes the oldest", q.take.rva),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_of_the_long_goes_ahead_and_with_none_the_oldest() {
        // Nothing timed yet (a first frame), or nothing long: the title's order.
        assert_eq!(pick([0, 0, 0].into_iter()), 0);
        assert_eq!(pick([900, LONG - 1, 40].into_iter()), 0);
        // The longest, the oldest of equals.
        assert_eq!(pick([400, 12_000, LONG, 12_000].into_iter()), 1);
        assert_eq!(pick([400, 900, LONG].into_iter()), 2);
    }

    #[test]
    fn most_threads_keep_the_titles_order() {
        // (Each thread in the order has a reservation only while the threads ahead are fewer than the rest.)
        assert_eq!((may_be_ahead(8), may_be_ahead(5), may_be_ahead(2)), (3, 1, 0));
        assert!((1..=16).all(|workers| may_be_ahead(workers) * 2 < workers));
    }

    #[test]
    fn a_task_brought_to_the_head_leaves_the_others_in_their_order() {
        // Across the ring's end: the head is the last entry.
        let mut ring = [20, 30, 40, 0, 0, 10];
        bring(&mut ring, 5, 2);
        assert_eq!(ring, [10, 20, 40, 0, 0, 30]);
        bring(&mut ring, 5, 0);
        assert_eq!(ring, [10, 20, 40, 0, 0, 30]);
    }

    #[test]
    fn a_frames_times_order_the_next_and_fade_when_a_phase_stops() {
        // (The statics are this test's alone: numbers 250 and up.)
        TAKES[250].store(8_000, Relaxed);
        carry_over();
        assert_eq!((TOOK[250].load(Relaxed), TAKES[250].load(Relaxed)), (8_000, 0));
        carry_over();
        assert_eq!(TOOK[250].load(Relaxed), 6_000);
        TAKES[250].store(9_000, Relaxed);
        carry_over();
        assert_eq!(TOOK[250].load(Relaxed), 9_000);
    }
}
