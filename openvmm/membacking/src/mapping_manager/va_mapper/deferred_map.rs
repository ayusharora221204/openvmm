// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Deferred mapping of file-backed RAM that is being populated on demand
//! (Windows).
//!
//! Windows has no equivalent of `userfaultfd`, so a view of a backing that is
//! still being populated must not be mapped over pages that have not been
//! filled. Instead, the range stays a reserved placeholder, and the first
//! access to each window of it, from the host (via the VA mapper's
//! `page_fault`) or the guest (via `resolve`, before the partition registers
//! the window), fills the window from the population source and maps it.
//!
//! Windows are [`WINDOW_SIZE`]-aligned in guest physical address space and
//! clamped to the mapping. A per-window bitmap is the lock-free fast path for
//! windows that are already mapped, and [`DeferredMap::map_lock`] makes a
//! single thread map each window.

use super::super::mappable::Mappable;
use crate::on_demand::Population;
use memory_range::MemoryRange;
use parking_lot::Mutex;
use sparse_mmap::SparseMapping;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use thiserror::Error;
use windows_sys::Win32::System::Memory::PAGE_READONLY;
use windows_sys::Win32::System::Memory::PAGE_READWRITE;
use windows_sys::Win32::System::Memory::SECTION_MAP_READ;
use windows_sys::Win32::System::Memory::SECTION_MAP_WRITE;

/// The granularity at which a deferred mapping is populated and mapped.
const WINDOW_SIZE: u64 = 2 * 1024 * 1024;

/// Failure to populate or map a window.
#[derive(Debug, Error)]
#[error("failed to populate and map {0}")]
pub(super) struct MapError(MemoryRange, #[source] std::io::Error);

/// A file-backed mapping whose windows are mapped only once populated.
#[derive(Debug)]
pub(super) struct DeferredMap {
    population: Population,
    mappable: Mappable,
    /// The file offset of the start of the mapping.
    file_offset: u64,
    writable: bool,
    numa_node: Option<u32>,
    /// One bit per window, set once the window is mapped.
    mapped: Box<[AtomicU64]>,
    /// Serializes mapping windows.
    map_lock: Mutex<()>,
}

impl DeferredMap {
    /// Returns a deferred mapping for `range` of `mappable`, at
    /// `file_offset`, if `mappable` is being populated on demand.
    pub(super) fn new(
        range: MemoryRange,
        mappable: &Mappable,
        file_offset: u64,
        writable: bool,
        numa_node: Option<u32>,
    ) -> Option<Self> {
        let population = crate::on_demand::find_population(mappable)?;
        let windows = window_index(range.end() - 1) - window_index(range.start()) + 1;
        Some(Self {
            population,
            mappable: mappable.clone(),
            file_offset,
            writable,
            numa_node,
            mapped: (0..windows.div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            map_lock: Mutex::new(()),
        })
    }

    /// Populates and maps the windows of the mapping `start..=end` that
    /// overlap `range`, if they aren't mapped yet.
    pub(super) fn map_range(
        &self,
        mapping: &SparseMapping,
        range: MemoryRange,
        start: u64,
        end: u64,
    ) -> Result<(), MapError> {
        let first = window_index(range.start().max(start));
        let last = window_index((range.end() - 1).min(end));
        for window in first..=last {
            let index = (window - window_index(start)) as usize;
            if self.is_mapped(index) {
                continue;
            }
            let _guard = self.map_lock.lock();
            if self.is_mapped(index) {
                continue;
            }
            let window_range = MemoryRange::new(
                (window * WINDOW_SIZE).max(start)..((window + 1) * WINDOW_SIZE).min(end + 1),
            );
            self.map_window(mapping, window_range, start)
                .map_err(|err| MapError(window_range, err))?;
            self.mapped[index / 64].fetch_or(1 << (index % 64), Ordering::Release);
        }
        Ok(())
    }

    fn is_mapped(&self, index: usize) -> bool {
        self.mapped[index / 64].load(Ordering::Acquire) & (1 << (index % 64)) != 0
    }

    fn map_window(
        &self,
        mapping: &SparseMapping,
        window: MemoryRange,
        start: u64,
    ) -> std::io::Result<()> {
        let file_offset = self.file_offset + (window.start() - start);
        self.population
            .ensure_populated(file_offset, window.len())?;
        let (protect, access) = if self.writable {
            (PAGE_READWRITE, SECTION_MAP_READ | SECTION_MAP_WRITE)
        } else {
            (PAGE_READONLY, SECTION_MAP_READ)
        };
        mapping
            .map_view_of_file_access(
                window.start() as usize,
                window.len() as usize,
                &self.mappable,
                file_offset,
                protect,
                access,
                self.numa_node,
            )
            .inspect_err(|err| {
                // Accesses to the window would otherwise fault forever.
                self.population
                    .fail(std::io::Error::new(err.kind(), err.to_string()));
            })
    }
}

fn window_index(address: u64) -> u64 {
    address / WINDOW_SIZE
}
