// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Stub for the [`deferred_map`](super::deferred_map) module on targets other
//! than Windows, where on-demand population doesn't defer mapping (on Linux,
//! it intercepts accesses to unpopulated pages with `userfaultfd` instead).
//! [`DeferredMap`] is uninhabited, so the VA mapper's fault paths need no
//! platform gates.

use super::super::mappable::Mappable;
use memory_range::MemoryRange;
use sparse_mmap::SparseMapping;

/// Uninhabited stand-in for the Windows `DeferredMap`.
#[derive(Debug)]
pub(super) enum DeferredMap {}

impl DeferredMap {
    /// Mapping is never deferred on this target.
    pub(super) fn new(
        _range: MemoryRange,
        _mappable: &Mappable,
        _file_offset: u64,
        _writable: bool,
        _numa_node: Option<u32>,
    ) -> Option<Self> {
        None
    }

    /// Unreachable: `DeferredMap` is never constructed on this target.
    pub(super) fn map_range(
        &self,
        _mapping: &SparseMapping,
        _range: MemoryRange,
        _start: u64,
        _end: u64,
    ) -> Result<(), MapError> {
        match *self {}
    }
}

/// Uninhabited error mirror for [`DeferredMap::map_range`].
#[derive(Debug)]
pub(super) enum MapError {}

impl std::fmt::Display for MapError {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {}
    }
}

impl std::error::Error for MapError {}
