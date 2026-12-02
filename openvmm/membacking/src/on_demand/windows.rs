// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! On-demand population on Windows.
//!
//! Windows has no equivalent of `userfaultfd`, so instead of intercepting
//! accesses to missing pages, the mapping layer only maps a range of the
//! backing once it has been filled: `VaMapper` leaves unfilled ranges as
//! reserved placeholders and calls [`Population::ensure_populated`] from its
//! fault paths before mapping them, and the hypervisor registers guest RAM
//! only once it is mapped. Pages are filled through a private view of the
//! whole backing that nothing else accesses, so a filled page has never been
//! observed or written.
//!
//! Since unfilled pages are never mapped, a failure does not need to poison
//! them: accesses to them fail once population has failed or been aborted.

// UNSAFETY: Calling a Win32 function to identify the backing's section.
#![expect(unsafe_code)]

use super::FILLED;
use super::Failure;
use super::LOADING;
use super::MISSING;
use super::Pages;
use super::Stats;
use crate::mapping_manager::Mappable;
use inspect::Inspect;
use parking_lot::Condvar;
use parking_lot::Mutex;
use sparse_mmap::SparseMapping;
use std::fs::File;
use std::io;
use std::os::windows::io::AsHandle;
use std::os::windows::io::AsRawHandle;
use std::os::windows::io::OwnedHandle;
use std::sync::Arc;
use std::sync::Weak;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use windows_sys::Win32::Foundation::CompareObjectHandles;

/// The populators in this process, used to find the populator for a backing
/// when the backing is mapped.
static POPULATORS: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// Returns whether `mappable` is still being populated.
pub(crate) fn is_populating(mappable: &Mappable) -> io::Result<bool> {
    Ok(find(mappable).is_some_and(|shared| shared.active.lock().is_some()))
}

/// Returns the population of `mappable`, if it is still being populated.
pub(crate) fn find_population(mappable: &Mappable) -> Option<Population> {
    find(mappable)
        .filter(|shared| shared.active.lock().is_some())
        .map(Population)
}

fn find(mappable: &Mappable) -> Option<Arc<Shared>> {
    let populators = POPULATORS.lock();
    populators
        .iter()
        .filter_map(Weak::upgrade)
        .find(|shared| shared.is_backing(mappable))
}

/// A backing that is being populated on demand.
#[derive(Clone)]
pub(crate) struct Population(Arc<Shared>);

impl std::fmt::Debug for Population {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Population").finish_non_exhaustive()
    }
}

impl Population {
    /// Fills the `len` bytes at `offset` in the backing, if they are not
    /// filled yet, waiting for any that are being filled by another thread.
    ///
    /// Fails if population has failed or been aborted before the range is
    /// filled.
    pub fn ensure_populated(&self, offset: u64, len: u64) -> io::Result<()> {
        self.0.ensure_populated(offset, len)
    }

    /// Fails population, for a failure to make populated pages accessible.
    pub fn fail(&self, err: io::Error) {
        self.0.failure.fail(err);
    }
}

/// Populates a RAM backing from a file on demand.
pub(crate) struct OnDemandPopulator {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for OnDemandPopulator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnDemandPopulator").finish_non_exhaustive()
    }
}

impl Inspect for OnDemandPopulator {
    fn inspect(&self, req: inspect::Request<'_>) {
        let shared = &*self.shared;
        let state = if shared.aborted.load(Ordering::Relaxed) {
            "aborted"
        } else if shared.failure.is_failed() {
            "failed"
        } else if shared.active.lock().is_some() {
            "populating"
        } else {
            "complete"
        };
        super::inspect_population(req, state, &shared.pages, &shared.stats);
    }
}

struct Shared {
    /// A handle to the backing's section, used to identify it.
    section: OwnedHandle,
    pages: Pages,
    /// `None` once population has completed or stopped.
    active: Mutex<Option<Arc<Active>>>,
    /// Notified, with `changed_lock` held, when pages finish loading or
    /// population is aborted.
    changed: Condvar,
    changed_lock: Mutex<()>,
    stopping: AtomicBool,
    failure: Failure,
    /// Set (with `changed_lock` held) once population is aborted.
    aborted: AtomicBool,
    stats: Stats,
}

struct Active {
    source: File,
    /// A mapping of the whole backing, used to fill pages.
    view: SparseMapping,
}

impl OnDemandPopulator {
    /// Starts populating `len` bytes of `mappable` from `source`. If
    /// population fails, the error is sent on `failure_send`.
    ///
    /// No mapping of `mappable` may exist yet.
    pub fn new(
        mappable: &Mappable,
        source: File,
        len: u64,
        failure_send: mesh::Sender<io::Error>,
    ) -> io::Result<Self> {
        let pages = Pages::new(len)?;
        let len = pages.len() * pages.page_size;
        let view = SparseMapping::new(len)?;
        view.map_file(0, len, mappable, 0, true)?;

        let shared = Arc::new(Shared {
            section: mappable.as_handle().try_clone_to_owned()?,
            pages,
            active: Mutex::new(Some(Arc::new(Active { source, view }))),
            changed: Condvar::new(),
            changed_lock: Mutex::new(()),
            stopping: AtomicBool::new(false),
            failure: Failure::new(failure_send),
            aborted: AtomicBool::new(false),
            stats: Stats::default(),
        });

        {
            let mut populators = POPULATORS.lock();
            populators.retain(|p| p.strong_count() > 0);
            populators.push(Arc::downgrade(&shared));
        }

        let thread = std::thread::Builder::new()
            .name("guest-ram-fill".into())
            .spawn({
                let shared = shared.clone();
                move || shared.run_fill()
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// Returns whether population has not completed.
    pub fn is_pending(&self) -> bool {
        self.shared.active.lock().is_some()
    }

    /// Fails accesses to pages that have not been populated, including
    /// accesses that are waiting for them.
    pub fn abort(&self) {
        let _guard = self.shared.changed_lock.lock();
        self.shared.aborted.store(true, Ordering::Release);
        self.shared.changed.notify_all();
    }
}

impl Drop for OnDemandPopulator {
    fn drop(&mut self) {
        self.abort();
        self.shared.stopping.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        self.shared.finish();
    }
}

impl Shared {
    fn is_backing(&self, mappable: &Mappable) -> bool {
        // SAFETY: both handles are valid for the duration of the call.
        unsafe {
            CompareObjectHandles(
                self.section.as_raw_handle(),
                mappable.as_handle().as_raw_handle(),
            ) != 0
        }
    }

    /// Fills missing pages in order until all are filled.
    fn run_fill(&self) {
        self.pages.fill_in_background(
            || {
                self.stopping.load(Ordering::Relaxed)
                    || self.failure.is_failed()
                    || self.aborted.load(Ordering::Relaxed)
            },
            |first, count| {
                if self.fill(first, count).is_ok() {
                    self.stats.background_fills.add(count as u64);
                }
            },
        );
    }

    fn ensure_populated(&self, offset: u64, len: u64) -> io::Result<()> {
        let page_size = self.pages.page_size as u64;
        let first = usize::try_from(offset / page_size).map_err(|_| io::ErrorKind::InvalidInput)?;
        let end = usize::try_from((offset + len).div_ceil(page_size))
            .map_err(|_| io::ErrorKind::InvalidInput)?;
        if end > self.pages.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let mut counted = false;
        loop {
            let mut loading = false;
            let mut page = first;
            while page < end {
                match self.pages.state(page) {
                    FILLED => page += 1,
                    LOADING => {
                        loading = true;
                        page += 1;
                    }
                    MISSING => {
                        self.check_active()?;
                        if !counted {
                            self.stats.faults.increment();
                            counted = true;
                        }
                        let count = self.pages.claim_run(page, end);
                        if count > 0 {
                            self.fill(page, count)?;
                            self.stats.fault_fills.add(count as u64);
                            page += count;
                        }
                    }
                    _ => return Err(self.inactive_error()),
                }
            }
            if !loading {
                return Ok(());
            }
            // Wait for the pages being filled by other threads.
            let mut guard = self.changed_lock.lock();
            loop {
                self.check_active()?;
                if !(first..end).any(|page| self.pages.state(page) == LOADING) {
                    break;
                }
                self.changed.wait(&mut guard);
            }
        }
    }

    /// Fails if population has failed or been aborted.
    fn check_active(&self) -> io::Result<()> {
        if self.failure.is_failed() || self.aborted.load(Ordering::Acquire) {
            return Err(self.inactive_error());
        }
        Ok(())
    }

    fn inactive_error(&self) -> io::Error {
        io::Error::other("on-demand guest RAM population failed")
    }

    /// Fills `count` pages starting at `first`, which must have been claimed,
    /// and wakes accesses waiting for them.
    fn fill(&self, first: usize, count: usize) -> io::Result<()> {
        let result = self.read_and_install(first, count);
        let complete = match &result {
            Ok(()) => self.pages.mark_filled(first, count),
            Err(_) => {
                self.pages.mark_failed(first, count);
                false
            }
        };
        {
            let _guard = self.changed_lock.lock();
            self.changed.notify_all();
        }
        match result {
            Ok(()) => {
                if complete {
                    super::log_complete(&self.pages, &self.stats);
                    self.finish();
                }
                Ok(())
            }
            Err(err) => {
                self.failure.fail(err);
                Err(self.inactive_error())
            }
        }
    }

    fn read_and_install(&self, first: usize, count: usize) -> io::Result<()> {
        let active = self
            .active
            .lock()
            .clone()
            .ok_or_else(|| self.inactive_error())?;
        let offset = first * self.pages.page_size;
        let mut buf = vec![0; count * self.pages.page_size];
        super::read_source(&active.source, &mut buf, offset)?;
        active.view.write_at(offset, &buf).map_err(io::Error::other)
    }

    /// Ends population, closing the source once no thread is using it.
    fn finish(&self) {
        let active = self.active.lock().take();
        POPULATORS
            .lock()
            .retain(|p| p.strong_count() > 0 && !std::ptr::eq(p.as_ptr(), self));
        drop(active);
    }
}
