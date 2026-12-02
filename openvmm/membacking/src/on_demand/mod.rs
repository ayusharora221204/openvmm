// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! On-demand population of guest RAM from a file.
//!
//! An [`OnDemandPopulator`] lets a VM run before its RAM backing has been
//! filled from a population source (for example, a snapshot's memory file).
//! The first access to a page that has not been filled waits while the page
//! is read from the source and installed, and a background thread fills the
//! remaining pages in order. Once every page is filled, the source is closed
//! and the backing behaves like any other.
//!
//! This module tracks the state of each page of the backing and reads the
//! source. The platform module detects accesses to pages that have not been
//! filled and installs pages:
//!
//! * On Linux, every mapping of the backing is registered with a
//!   `userfaultfd`, so accesses to missing pages fault into this module.
//! * On Windows, mappings of the backing are only established over ranges
//!   that have been filled (see `VaMapper`), and the hypervisor registers
//!   guest RAM only once it is mapped, so accesses to unfilled ranges fault
//!   into the mapping layer, which fills them first.
//!
//! Accesses that bypass this process's mappings (another process, or a device
//! that uses the backing's handle) are not supported during population.
//!
//! If a page cannot be read from the source, population fails, and the error
//! is reported so that the VM can be stopped. Unfilled pages are never
//! observed.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(windows)]
mod windows;

#[cfg(target_os = "linux")]
pub(crate) use linux::*;
#[cfg(windows)]
pub(crate) use windows::*;

use inspect::Inspect;
use inspect_counters::SharedCounter;
use sparse_mmap::SparseMapping;
use std::fs::File;
use std::io;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

/// Page states.
const MISSING: u8 = 0;
const LOADING: u8 = 1;
const FILLED: u8 = 2;
/// The page could not be read from the source.
const FAILED: u8 = 3;

/// The largest run of pages the background thread fills at once.
const BACKGROUND_FILL_SIZE: usize = 2 * 1024 * 1024;

/// How many times a read from the source is attempted before population fails.
const READ_ATTEMPTS: u32 = 3;
const READ_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(100);

/// Fails if `mappable` is still being populated, for users of the backing
/// that bypass this process's mappings.
pub(crate) fn check_not_populating(mappable: &crate::mapping_manager::Mappable) -> io::Result<()> {
    if is_populating(mappable)? {
        return Err(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "guest RAM is still being populated on demand",
        ));
    }
    Ok(())
}

/// The state of each page of a backing.
struct Pages {
    page_size: usize,
    states: Box<[AtomicU8]>,
    /// The number of pages not yet filled.
    remaining: AtomicUsize,
}

impl Pages {
    /// Returns the pages of a backing of `len` bytes, all missing.
    fn new(len: u64) -> io::Result<Self> {
        let page_size = SparseMapping::page_size();
        let len = usize::try_from(len).map_err(|_| io::ErrorKind::InvalidInput)?;
        if len == 0 || !len.is_multiple_of(page_size) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "backing size must be a nonzero multiple of the page size",
            ));
        }
        let count = len / page_size;
        Ok(Self {
            page_size,
            states: (0..count).map(|_| AtomicU8::new(MISSING)).collect(),
            remaining: AtomicUsize::new(count),
        })
    }

    fn len(&self) -> usize {
        self.states.len()
    }

    fn state(&self, page: usize) -> u8 {
        self.states[page].load(Ordering::Acquire)
    }

    /// Claims a missing page for filling.
    fn claim(&self, page: usize) -> bool {
        self.states[page]
            .compare_exchange(MISSING, LOADING, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    }

    /// Claims the run of missing pages starting at `first`, up to `end`, and
    /// returns its length.
    fn claim_run(&self, first: usize, end: usize) -> usize {
        let mut page = first;
        while page < end && self.claim(page) {
            page += 1;
        }
        page - first
    }

    /// Marks `count` claimed pages starting at `first` as filled. Returns
    /// whether every page of the backing is now filled.
    fn mark_filled(&self, first: usize, count: usize) -> bool {
        for state in &self.states[first..first + count] {
            state.store(FILLED, Ordering::Release);
        }
        self.remaining.fetch_sub(count, Ordering::AcqRel) == count
    }

    /// Marks `count` claimed pages starting at `first` as failed.
    fn mark_failed(&self, first: usize, count: usize) {
        for state in &self.states[first..first + count] {
            state.store(FAILED, Ordering::Release);
        }
    }

    /// Fills the missing pages in order, in runs of up to
    /// [`BACKGROUND_FILL_SIZE`], by calling `fill` with each claimed run,
    /// until every page has been claimed or `stopped` returns true.
    fn fill_in_background(&self, stopped: impl Fn() -> bool, mut fill: impl FnMut(usize, usize)) {
        let max_pages = (BACKGROUND_FILL_SIZE / self.page_size).max(1);
        let mut page = 0;
        while page < self.len() {
            if stopped() {
                return;
            }
            let count = self.claim_run(page, (page + max_pages).min(self.len()));
            if count == 0 {
                page += 1;
                continue;
            }
            fill(page, count);
            page += count;
        }
    }
}

/// Reads `buf.len()` bytes at `offset` from `source`, retrying failed reads.
fn read_source(source: &File, buf: &mut [u8], offset: usize) -> io::Result<()> {
    let mut attempt = 1;
    while let Err(err) = read_exact_at(source, buf, offset as u64) {
        if attempt == READ_ATTEMPTS {
            return Err(err);
        }
        tracelimit::warn_ratelimited!(
            error = &err as &dyn std::error::Error,
            offset,
            attempt,
            "failed to read guest RAM source, retrying"
        );
        attempt += 1;
        std::thread::sleep(READ_RETRY_DELAY);
    }
    Ok(())
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    cfg_select! {
        unix => std::os::unix::fs::FileExt::read_exact_at(file, buf, offset),
        windows => {{
            let mut done = 0;
            while done < buf.len() {
                let n = std::os::windows::fs::FileExt::seek_read(
                    file,
                    &mut buf[done..],
                    offset + done as u64,
                )?;
                if n == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                done += n;
            }
            Ok(())
        }}
    }
}

/// Records and reports the failure of a population.
struct Failure {
    failed: AtomicBool,
    send: mesh::Sender<io::Error>,
}

impl Failure {
    fn new(send: mesh::Sender<io::Error>) -> Self {
        Self {
            failed: AtomicBool::new(false),
            send,
        }
    }

    fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Fails population, reporting the first error.
    fn fail(&self, err: io::Error) {
        if !self.failed.swap(true, Ordering::AcqRel) {
            tracing::error!(
                error = &err as &dyn std::error::Error,
                "failed to populate guest RAM on demand"
            );
            self.send.send(err);
        }
    }
}

#[derive(Default, Inspect)]
struct Stats {
    /// Accesses to pages that were not filled.
    faults: SharedCounter,
    /// Pages filled in response to accesses.
    fault_fills: SharedCounter,
    /// Pages filled by the background thread.
    background_fills: SharedCounter,
}

/// Responds to an inspect request for a population.
fn inspect_population<'a>(
    req: inspect::Request<'a>,
    state: &str,
    pages: &Pages,
    stats: &Stats,
) -> inspect::Response<'a> {
    let mut resp = req.respond();
    resp.field("state", state)
        .field("page_count", pages.len())
        .field("remaining_pages", pages.remaining.load(Ordering::Relaxed))
        .merge(stats);
    resp
}

fn log_complete(pages: &Pages, stats: &Stats) {
    tracing::info!(
        pages = pages.len(),
        fault_fills = stats.fault_fills.get(),
        background_fills = stats.background_fills.get(),
        "guest RAM population complete"
    );
}
