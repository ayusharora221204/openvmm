// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! On-demand population using `userfaultfd`.
//!
//! Every mapping of the backing in this process is registered with a
//! `userfaultfd`, so the first access to a missing page faults into the
//! population thread. Pages are installed through a private view of the whole
//! backing, so each page is read once no matter how many mappings share it.
//! Installing a page only ever fills a missing page, so a page that has
//! already been written is never overwritten. Once every page is filled, the
//! `userfaultfd` is closed, unregistering every mapping.
//!
//! Each mapping of the backing must be registered with [`register_mapping`]
//! before it is accessed: an access through an unregistered mapping would
//! allocate a zero page that the source data can no longer replace.
//!
//! If population fails, accesses to unpopulated pages wait until
//! [`OnDemandPopulator::abort`] poisons them, so that the VM can be stopped
//! first. Accesses to poisoned pages fail rather than observe incorrect
//! contents.

// UNSAFETY: Registering guest RAM mappings with userfaultfd, which allows
// installing data into their missing pages.
#![expect(unsafe_code)]

use super::FILLED;
use super::Failure;
use super::LOADING;
use super::MISSING;
use super::Pages;
use super::Stats;
use crate::mapping_manager::Mappable;
use inspect::Inspect;
use inspect_counters::SharedCounter;
use parking_lot::Mutex;
use sparse_mmap::SparseMapping;
use sparse_mmap::userfaultfd::FaultScope;
use sparse_mmap::userfaultfd::Features;
use sparse_mmap::userfaultfd::Resolved;
use sparse_mmap::userfaultfd::StopEvent;
use sparse_mmap::userfaultfd::Userfaultfd;
use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;
use std::sync::Weak;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;

/// The populators in this process, used to find the populator for a backing
/// when the backing is mapped.
static POPULATORS: Mutex<Vec<Weak<Shared>>> = Mutex::new(Vec::new());

/// Checks whether on-demand population is supported for faults in `scope`.
pub(crate) fn check_support(scope: FaultScope) -> io::Result<()> {
    open_userfaultfd(scope).map(drop)
}

fn open_userfaultfd(scope: FaultScope) -> io::Result<Userfaultfd> {
    Userfaultfd::new(scope, Features::MISSING_SHMEM | Features::POISON).map_err(|err| {
        let context = match err.kind() {
            io::ErrorKind::PermissionDenied => {
                "userfaultfd is not permitted; grant read/write access to /dev/userfaultfd or set vm.unprivileged_userfaultfd=1"
            }
            io::ErrorKind::Unsupported => {
                "userfaultfd does not support shared memory and poisoning (Linux 6.6 or later is required)"
            }
            _ => "failed to open userfaultfd",
        };
        io::Error::new(err.kind(), format!("{context}: {err}"))
    })
}

/// Registers a new mapping of `mappable` for on-demand population, if the
/// backing is being populated. `address` maps `len` bytes of the backing,
/// starting at `file_offset`.
///
/// # Safety
/// The mapping must only be accessed through raw pointers (as guest memory
/// is), and must not have been accessed yet.
pub(crate) unsafe fn register_mapping(
    mappable: &Mappable,
    address: usize,
    len: usize,
    file_offset: u64,
) -> io::Result<()> {
    let Some(shared) = find(mappable)? else {
        return Ok(());
    };
    let Some(active) = shared.active.lock().clone() else {
        return Ok(());
    };
    {
        let mut registrations = shared.registrations.lock();
        if shared.aborted.load(Ordering::Acquire) {
            return Err(io::Error::other("on-demand guest RAM population failed"));
        }
        // Any overlapping registration is for a mapping that has since been
        // replaced. Mappings are only ever replaced whole, so the rest of an
        // overlapping registration can't still be mapped.
        registrations.retain(|r| {
            let overlaps = r.address < address + len && address < r.address + r.len;
            assert!(
                !overlaps || (address <= r.address && r.address + r.len <= address + len),
                "guest RAM mapping partially replaces a registered mapping"
            );
            !overlaps
        });
        registrations.push(Registration {
            address,
            len,
            file_offset,
        });
    }
    // SAFETY: guaranteed by the caller.
    unsafe { active.uffd.register(address, len) }
}

/// Returns whether `mappable` is still being populated.
pub(crate) fn is_populating(mappable: &Mappable) -> io::Result<bool> {
    Ok(find(mappable)?.is_some_and(|shared| shared.active.lock().is_some()))
}

fn find(mappable: &Mappable) -> io::Result<Option<Arc<Shared>>> {
    let populators = POPULATORS.lock();
    if populators.is_empty() {
        return Ok(None);
    }
    let file_id = FileId::of(mappable)?;
    Ok(populators
        .iter()
        .filter_map(Weak::upgrade)
        .find(|shared| shared.file_id == file_id))
}

/// Identifies a backing independently of the descriptor used to open it.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct FileId {
    dev: u64,
    ino: u64,
}

impl FileId {
    fn of(fd: impl AsFd) -> io::Result<Self> {
        let metadata = File::from(fd.as_fd().try_clone_to_owned()?).metadata()?;
        Ok(Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        })
    }
}

/// Populates a RAM backing from a file on demand.
pub(crate) struct OnDemandPopulator {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for OnDemandPopulator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnDemandPopulator")
            .field("file_id", &self.shared.file_id)
            .finish_non_exhaustive()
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
        super::inspect_population(req, state, &shared.pages, &shared.stats)
            .merge(&shared.uffd_stats);
    }
}

struct Shared {
    file_id: FileId,
    pages: Pages,
    /// `None` once population has completed or stopped.
    active: Mutex<Option<Arc<Active>>>,
    /// The registered mappings of the backing.
    registrations: Mutex<Vec<Registration>>,
    /// Faults waiting for pages that are being filled, or for population to be
    /// aborted after it failed.
    pending: Mutex<Vec<PendingFault>>,
    stop: StopEvent,
    stopping: AtomicBool,
    complete: AtomicBool,
    failure: Failure,
    /// Set (with `pending` locked) once unpopulated pages are poisoned.
    aborted: AtomicBool,
    stats: Stats,
    uffd_stats: UffdStats,
}

struct Active {
    uffd: Userfaultfd,
    source: File,
    /// A mapping of the whole backing, used to install pages.
    view: SparseMapping,
}

#[derive(Debug, Copy, Clone)]
struct Registration {
    address: usize,
    len: usize,
    file_offset: u64,
}

struct PendingFault {
    address: usize,
    /// `None` if the address is not mapped from the backing.
    page: Option<usize>,
}

#[derive(Default, Inspect)]
struct UffdStats {
    /// Discarded pages filled with zeroes.
    zero_fills: SharedCounter,
    /// Pages poisoned.
    poisoned: SharedCounter,
}

impl OnDemandPopulator {
    /// Starts populating `len` bytes of `mappable` from `source`, handling
    /// faults in `scope`. If population fails, the error is sent on
    /// `failure_send`.
    ///
    /// No mapping of `mappable` may exist yet.
    pub fn new(
        mappable: &Mappable,
        source: File,
        len: u64,
        scope: FaultScope,
        failure_send: mesh::Sender<io::Error>,
    ) -> io::Result<Self> {
        let pages = Pages::new(len)?;
        let len = pages.len() * pages.page_size;

        let uffd = open_userfaultfd(scope)?;
        let view = SparseMapping::new(len)?;
        view.map_file(0, len, mappable, 0, true)?;
        // SAFETY: the view is private to this module and is only used as the
        // destination of userfaultfd operations.
        unsafe { uffd.register(view.as_ptr() as usize, len)? };

        let shared = Arc::new(Shared {
            file_id: FileId::of(mappable)?,
            pages,
            active: Mutex::new(Some(Arc::new(Active { uffd, source, view }))),
            registrations: Mutex::new(Vec::new()),
            pending: Mutex::new(Vec::new()),
            stop: StopEvent::new()?,
            stopping: AtomicBool::new(false),
            complete: AtomicBool::new(false),
            failure: Failure::new(failure_send),
            aborted: AtomicBool::new(false),
            stats: Stats::default(),
            uffd_stats: UffdStats::default(),
        });

        {
            let mut populators = POPULATORS.lock();
            populators.retain(|p| p.strong_count() > 0);
            populators.push(Arc::downgrade(&shared));
        }

        // On failure, dropping `this` stops any thread already started.
        let mut this = Self {
            shared,
            threads: Vec::new(),
        };
        let threads: [(&str, fn(&Shared, &Active)); 2] = [
            ("guest-ram-faults", Shared::run_faults),
            ("guest-ram-fill", Shared::run_fill),
        ];
        for (name, run) in threads {
            let shared = this.shared.clone();
            let active = shared.active.lock().clone().expect("population is active");
            let thread = std::thread::Builder::new()
                .name(name.into())
                .spawn(move || run(&shared, &active))?;
            this.threads.push(thread);
        }
        Ok(this)
    }

    /// Returns whether population has not completed.
    pub fn is_pending(&self) -> bool {
        self.shared.active.lock().is_some()
    }

    /// Poisons every page that has not been populated, so that accesses to
    /// them fail instead of waiting. Accesses that are already waiting fail
    /// too.
    ///
    /// When guest RAM is accessed by a hypervisor, its VPs must be stopped
    /// first: KVM aborts the process when a running VP accesses a poisoned
    /// page.
    pub fn abort(&self) {
        let shared = &*self.shared;
        let Some(active) = shared.active.lock().clone() else {
            return;
        };
        let (pending, registrations) = {
            // Set `aborted` with both locked: `register_mapping` checks it
            // with `registrations` locked, and `park` with `pending` locked.
            let registrations = shared.registrations.lock();
            let mut pending = shared.pending.lock();
            shared.aborted.store(true, Ordering::Release);
            (std::mem::take(&mut *pending), registrations.clone())
        };
        for fault in pending {
            shared.poison(&active, fault.address, shared.pages.page_size);
            shared.wake(&active, fault.address);
        }
        for r in registrations {
            shared.poison_unpopulated(&active, r);
        }
    }
}

impl Drop for OnDemandPopulator {
    fn drop(&mut self) {
        // Closing the userfaultfd would let accesses to unpopulated pages see
        // zeroes.
        if self.is_pending() {
            self.abort();
        }
        self.shared.stopping.store(true, Ordering::Relaxed);
        self.shared.stop.signal();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        self.shared.finish();
    }
}

impl Shared {
    /// Handles faults until population completes or is stopped.
    fn run_faults(&self, active: &Active) {
        let mut buf = vec![0; self.pages.page_size];
        loop {
            match active.uffd.wait(&self.stop) {
                Ok(true) => {}
                Ok(false) => break,
                Err(err) => return self.failure.fail(err),
            }
            loop {
                match active.uffd.read_fault() {
                    Ok(Some(address)) => self.handle_fault(active, &mut buf, address),
                    Ok(None) => break,
                    Err(err) => return self.failure.fail(err),
                }
            }
        }
        if self.complete.load(Ordering::Acquire) && !self.stopping.load(Ordering::Relaxed) {
            super::log_complete(&self.pages, &self.stats);
            // Closing the userfaultfd (once the background thread also exits)
            // unregisters every mapping.
            self.finish();
        }
    }

    /// Fills missing pages in order until all are filled.
    fn run_fill(&self, active: &Active) {
        let mut buf = vec![0; super::BACKGROUND_FILL_SIZE.max(self.pages.page_size)];
        self.pages.fill_in_background(
            || {
                self.stopping.load(Ordering::Relaxed)
                    || self.failure.is_failed()
                    || self.aborted.load(Ordering::Relaxed)
            },
            |first, count| {
                self.fill(active, &mut buf, first, count);
                self.stats.background_fills.add(count as u64);
            },
        );
    }

    fn handle_fault(&self, active: &Active, buf: &mut [u8], address: usize) {
        self.stats.faults.increment();
        let address = address & !(self.pages.page_size - 1);
        let Some(page) = self.page_for(address) else {
            // This should not happen, since every registered mapping is
            // recorded. Fail the access rather than guess its contents.
            self.failure.fail(io::Error::other(format!(
                "guest RAM fault at unknown address {address:#x}"
            )));
            return self.park(active, address, None);
        };
        loop {
            if self.failure.is_failed() {
                return self.park(active, address, Some(page));
            }
            match self.pages.state(page) {
                MISSING => {
                    if !self.pages.claim(page) {
                        continue;
                    }
                    self.fill(active, buf, page, 1);
                    self.stats.fault_fills.increment();
                    if self.pages.state(page) != FILLED {
                        continue;
                    }
                }
                LOADING => {
                    let mut pending = self.pending.lock();
                    // Recheck under the lock, since `fill` updates the state
                    // before waking pending faults.
                    if self.pages.state(page) != LOADING {
                        continue;
                    }
                    pending.push(PendingFault {
                        address,
                        page: Some(page),
                    });
                    return;
                }
                FILLED => {
                    // Either the fault raced with filling the page, or the
                    // page has since been discarded. Discarded RAM reads as
                    // zero.
                    match active
                        .uffd
                        .zeropage(self.view_address(active, page), self.pages.page_size)
                    {
                        Ok(Resolved::All) => self.uffd_stats.zero_fills.increment(),
                        Ok(Resolved::AlreadyPresent { .. }) => {}
                        Err(err) => {
                            self.failure.fail(err);
                            continue;
                        }
                    }
                }
                _ => return self.park(active, address, Some(page)),
            }
            break;
        }
        self.wake(active, address);
    }

    /// Leaves a fault waiting until population is aborted, or fails it if it
    /// already has been.
    fn park(&self, active: &Active, address: usize, page: Option<usize>) {
        let mut pending = self.pending.lock();
        if self.aborted.load(Ordering::Acquire) {
            drop(pending);
            self.poison(active, address, self.pages.page_size);
            self.wake(active, address);
        } else {
            pending.push(PendingFault { address, page });
        }
    }

    /// Fills `count` pages starting at `first`, which must have been claimed,
    /// and wakes faults waiting for them. If the pages can't be read, faults
    /// waiting for them keep waiting.
    fn fill(&self, active: &Active, buf: &mut [u8], first: usize, count: usize) {
        let offset = first * self.pages.page_size;
        let buf = &mut buf[..count * self.pages.page_size];
        if let Err(err) = self.read_and_install(active, buf, offset) {
            self.pages.mark_failed(first, count);
            self.failure.fail(err);
            return;
        }
        if self.pages.mark_filled(first, count) {
            self.complete.store(true, Ordering::Release);
            self.stop.signal();
        }
        self.pending.lock().retain(|fault| {
            if fault
                .page
                .is_some_and(|page| (first..first + count).contains(&page))
            {
                self.wake(active, fault.address);
                false
            } else {
                true
            }
        });
    }

    /// Reads `buf.len()` bytes at `offset` from the source and installs them
    /// into the backing.
    fn read_and_install(&self, active: &Active, buf: &mut [u8], offset: usize) -> io::Result<()> {
        super::read_source(&active.source, buf, offset)?;
        let address = active.view.as_ptr() as usize + offset;
        let mut done = 0;
        while done < buf.len() {
            match active.uffd.copy(address + done, &buf[done..])? {
                Resolved::All => break,
                Resolved::AlreadyPresent { installed } => {
                    // The page was written through a mapping that bypassed
                    // population. Keep it, since it is newer than the source.
                    tracelimit::warn_ratelimited!(
                        offset = offset + done + installed,
                        "guest RAM page populated outside of on-demand population"
                    );
                    done += installed + self.pages.page_size;
                }
            }
        }
        Ok(())
    }

    /// Returns the backing page mapped at `address`.
    fn page_for(&self, address: usize) -> Option<usize> {
        let registrations = self.registrations.lock();
        let r = registrations
            .iter()
            .find(|r| address.wrapping_sub(r.address) < r.len)?;
        let offset = usize::try_from(r.file_offset).ok()? + (address - r.address);
        let page = offset / self.pages.page_size;
        (page < self.pages.len()).then_some(page)
    }

    fn view_address(&self, active: &Active, page: usize) -> usize {
        active.view.as_ptr() as usize + page * self.pages.page_size
    }

    /// Poisons the missing pages in `len` bytes at `address`.
    fn poison(&self, active: &Active, address: usize, len: usize) {
        let page_size = self.pages.page_size;
        let mut done = 0;
        while done < len {
            match active.uffd.poison(address + done, len - done) {
                Ok(Resolved::All) => {
                    self.uffd_stats
                        .poisoned
                        .add(((len - done) / page_size) as u64);
                    break;
                }
                Ok(Resolved::AlreadyPresent { installed }) => {
                    self.uffd_stats.poisoned.add((installed / page_size) as u64);
                    done += installed + page_size;
                }
                Err(err) => {
                    // The mapping may have been unmapped since it was registered.
                    if err.kind() != io::ErrorKind::NotFound {
                        tracelimit::error_ratelimited!(
                            error = &err as &dyn std::error::Error,
                            address = address + done,
                            "failed to poison guest RAM"
                        );
                    }
                    break;
                }
            }
        }
    }

    /// Poisons the pages mapped by `r` that have not been populated.
    fn poison_unpopulated(&self, active: &Active, r: Registration) {
        let page_size = self.pages.page_size;
        let Ok(first) = usize::try_from(r.file_offset) else {
            return;
        };
        let first = first / page_size;
        let end = (first + r.len / page_size).min(self.pages.len());
        let mut page = first;
        while page < end {
            if self.pages.state(page) == FILLED {
                page += 1;
                continue;
            }
            let start = page;
            while page < end && self.pages.state(page) != FILLED {
                page += 1;
            }
            self.poison(
                active,
                r.address + (start - first) * page_size,
                (page - start) * page_size,
            );
        }
    }

    fn wake(&self, active: &Active, address: usize) {
        if let Err(err) = active.uffd.wake(address, self.pages.page_size) {
            tracelimit::error_ratelimited!(
                error = &err as &dyn std::error::Error,
                address,
                "failed to wake guest RAM fault"
            );
        }
    }

    /// Ends population. The userfaultfd is closed, unregistering every
    /// mapping, once no thread is using it.
    fn finish(&self) {
        let active = self.active.lock().take();
        POPULATORS
            .lock()
            .retain(|p| p.strong_count() > 0 && !std::ptr::eq(p.as_ptr(), self));
        drop(active);
    }
}
