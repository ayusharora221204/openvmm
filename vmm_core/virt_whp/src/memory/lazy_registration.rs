// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! On-access GPA registration for guest RAM.
//!
//! With registration on access, [`WhpMemoryMapper`] registers nothing with
//! WHP when RAM is mapped. When the guest first accesses a chunk, the
//! partition's fault resolver prepares the chunk's backing, and the chunk is
//! then registered.

use super::EmulatedOverlayState;
use super::Mapping;
use super::SimpleMemoryMap;
use super::WhpMemoryMapper;
#[cfg(guest_arch = "x86_64")]
use crate::VtlPartition;
use memory_range::MemoryRange;
use parking_lot::Mutex;
use virt::RamRegistration;

impl WhpMemoryMapper {
    /// Creates a mapper that registers RAM with WHP as selected by
    /// `registration`.
    pub(crate) fn with_registration(with_overlays: bool, registration: RamRegistration) -> Self {
        match registration {
            RamRegistration::Eager => Self::new(with_overlays),
            RamRegistration::OnAccess => Self {
                overlays: Some(Mutex::new(EmulatedOverlayState {
                    register_on_access: true,
                    ..Default::default()
                })),
                overlays_supported: with_overlays,
            },
        }
    }
}

#[cfg(guest_arch = "x86_64")]
impl VtlPartition {
    /// Returns the deferred registration chunk containing `gpa`, if any.
    pub(crate) fn deferred_chunk(&self, gpa: u64) -> Option<MemoryRange> {
        self.mapper.deferred_chunk(gpa)
    }

    /// Registers the deferred chunk containing `gpa` with WHP, if it isn't
    /// registered yet. Returns whether `gpa` is in deferred RAM.
    pub(crate) fn map_deferred_on_fault(&self, gpa: u64) -> anyhow::Result<bool> {
        self.mapper.map_deferred_on_fault(&self.whp, gpa)
    }
}

impl EmulatedOverlayState {
    // Register RAM in large-page-sized chunks.
    const REGISTRATION_CHUNK_BYTES: u64 = 2 * 1024 * 1024;

    /// Registers a new `mapping` with WHP, unless RAM is registered on access.
    pub(super) fn map_initial_range(
        &mut self,
        p: &dyn SimpleMemoryMap,
        mapping: &Mapping,
    ) -> anyhow::Result<()> {
        if self.register_on_access {
            return Ok(());
        }
        self.map_underlay_range(p, mapping, mapping.range)
    }

    /// Unregisters the registered ranges within the unmapped `range`.
    pub(super) fn unmap_registered_ranges(&mut self, p: &dyn SimpleMemoryMap, range: MemoryRange) {
        let registered_ranges = std::mem::take(&mut self.registered_ranges);
        for registered in registered_ranges {
            if range.contains(&registered) {
                self.unmap_underlay_range(p, registered);
            } else {
                assert!(!range.overlaps(&registered));
                self.registered_ranges.push(registered);
            }
        }
    }

    /// Returns whether the mapping page under `gpa` is registered with WHP.
    pub(super) fn underlay_registered(&self, gpa: u64) -> bool {
        !self.register_on_access || self.registered_range_contains(gpa)
    }

    fn registered_range_contains(&self, gpa: u64) -> bool {
        let index = self
            .registered_ranges
            .partition_point(|registered| registered.end() <= gpa);
        self.registered_ranges
            .get(index)
            .is_some_and(|registered| registered.contains_addr(gpa))
    }

    /// Returns the deferred registration chunk containing `gpa`, if `gpa` is
    /// in a mapping registered on access, whether or not the chunk has been
    /// registered yet.
    pub(super) fn deferred_chunk(&self, gpa: u64) -> Option<MemoryRange> {
        if !self.register_on_access {
            return None;
        }
        let mapping = self
            .mappings
            .iter()
            .find(|mapping| mapping.range.contains_addr(gpa))?;
        let chunk_start = mapping.range.start()
            + (gpa - mapping.range.start()) / Self::REGISTRATION_CHUNK_BYTES
                * Self::REGISTRATION_CHUNK_BYTES;
        let chunk_end = chunk_start
            .saturating_add(Self::REGISTRATION_CHUNK_BYTES)
            .min(mapping.range.end());
        Some(MemoryRange::new(chunk_start..chunk_end))
    }

    pub(super) fn map_deferred_on_fault(
        &mut self,
        p: &dyn SimpleMemoryMap,
        gpa: u64,
    ) -> anyhow::Result<bool> {
        let Some(range) = self.deferred_chunk(gpa) else {
            return Ok(false);
        };
        if self.registered_range_contains(gpa) {
            return Ok(true);
        }
        let mapping = self
            .mappings
            .iter()
            .find(|mapping| mapping.range.contains(&range))
            .expect("deferred chunk is within its mapping");
        self.map_underlay_range(p, mapping, range)?;
        self.record_registered_range(range);
        Ok(true)
    }

    fn record_registered_range(&mut self, range: MemoryRange) {
        assert!(!range.is_empty());
        let index = self
            .registered_ranges
            .partition_point(|registered| registered.start() < range.start());
        if let Some(previous) = index
            .checked_sub(1)
            .and_then(|previous| self.registered_ranges.get(previous))
        {
            assert!(previous.end() <= range.start());
        }
        if let Some(next) = self.registered_ranges.get(index) {
            assert!(range.end() <= next.start());
        }
        self.registered_ranges.insert(index, range);
    }
}

#[cfg(guest_arch = "x86_64")]
impl crate::WhpProcessor<'_> {
    /// Registers the deferred RAM chunk under an unmapped-GPA access, after
    /// the partition's fault resolver, if any, has prepared its backing.
    /// Returns whether the access must be retried rather than emulated.
    pub(crate) fn map_deferred_ram(
        &self,
        access: &whp::abi::WHV_MEMORY_ACCESS_CONTEXT,
        backing_type: &super::x86::GpaBackingType,
    ) -> bool {
        if !access.AccessInfo.GpaUnmapped()
            || !matches!(backing_type, super::x86::GpaBackingType::Ram { .. })
        {
            return false;
        }
        let vtlp = self.current_vtlp();
        let Some(chunk) = vtlp.deferred_chunk(access.Gpa) else {
            return false;
        };
        if let Some(resolver) = self.vp.partition.fault_resolver.as_ref() {
            let write = access.AccessInfo.AccessType() == whp::abi::WHvMemoryAccessWrite;
            if let Err(err) = resolver.resolve(chunk, write) {
                // The chunk is RAM whose backing isn't available, so it must
                // not be emulated as MMIO. Retry the access: the VMM stops the
                // VM when the backing fails.
                tracelimit::error_ratelimited!(
                    gpa = access.Gpa,
                    %chunk,
                    error = ?err,
                    "failed to prepare deferred guest RAM"
                );
                return true;
            }
        }
        match vtlp.map_deferred_on_fault(access.Gpa) {
            Ok(registered) => registered,
            Err(err) => {
                tracelimit::warn_ratelimited!(
                    gpa = access.Gpa,
                    error = ?err,
                    "failed to register deferred gpa range"
                );
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::memory::*;
    use sparse_mmap::alloc::Allocation;
    use test_with_tracing::test;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    struct MapCall {
        range: MemoryRange,
        data: usize,
    }

    #[derive(Debug, Default)]
    struct TestPartition {
        maps: Mutex<Vec<MapCall>>,
        unmaps: Mutex<Vec<MemoryRange>>,
    }

    impl SimpleMemoryMap for TestPartition {
        unsafe fn map_range(
            &self,
            _process: Option<BorrowedHandle<'_>>,
            data: *mut u8,
            size: usize,
            addr: u64,
            _writable: bool,
            _exec: bool,
        ) -> anyhow::Result<()> {
            self.maps.lock().push(MapCall {
                range: MemoryRange::new(addr..addr + size as u64),
                data: data.addr(),
            });
            Ok(())
        }

        fn unmap_range(&self, addr: u64, size: u64) -> anyhow::Result<()> {
            self.unmaps.lock().push(MemoryRange::new(addr..addr + size));
            Ok(())
        }
    }

    #[test]
    fn on_access_registration_maps_only_faulted_chunks() {
        const MIB: u64 = 1024 * 1024;
        let partition = TestPartition::default();
        let mapper = WhpMemoryMapper::with_registration(false, virt::RamRegistration::OnAccess);
        let data = std::ptr::without_provenance_mut::<u8>(0x10000);

        // SAFETY: TestPartition only records the pointer and never dereferences it.
        unsafe {
            mapper
                .map_range(&partition, None, data, (5 * MIB) as usize, 0, true, true)
                .unwrap();
        }
        assert!(partition.maps.lock().is_empty());

        // The last chunk is truncated to the end of the mapping.
        assert_eq!(
            mapper.deferred_chunk(4 * MIB + 4096),
            Some(MemoryRange::new(4 * MIB..5 * MIB))
        );
        assert!(mapper.map_deferred_on_fault(&partition, 4 * MIB).unwrap());
        assert!(
            mapper
                .map_deferred_on_fault(&partition, 4 * MIB + 4096)
                .unwrap()
        );
        assert_eq!(
            *partition.maps.lock(),
            [MapCall {
                range: MemoryRange::new(4 * MIB..5 * MIB),
                data: data.wrapping_add((4 * MIB) as usize).addr(),
            }]
        );
        assert_eq!(mapper.deferred_chunk(5 * MIB), None);

        mapper.unmap_range(&partition, 0, 5 * MIB).unwrap();
        assert_eq!(
            *partition.unmaps.lock(),
            [MemoryRange::new(4 * MIB..5 * MIB)]
        );
    }

    #[test]
    fn on_access_registration_restores_only_registered_overlay_underlays() {
        const MIB: u64 = 1024 * 1024;
        let partition = TestPartition::default();
        let mapper = WhpMemoryMapper::with_registration(true, virt::RamRegistration::OnAccess);
        let data = std::ptr::without_provenance_mut::<u8>(0x10000);

        // SAFETY: TestPartition only records the pointer and never dereferences it.
        unsafe {
            mapper
                .map_range(&partition, None, data, (128 * MIB) as usize, 0, true, true)
                .unwrap();
        }

        let registered_gpa = MIB;
        assert!(
            mapper
                .map_deferred_on_fault(&partition, registered_gpa)
                .unwrap()
        );
        let registered_overlay = Arc::new(SharedMem::new(
            Allocation::new(HV_PAGE_SIZE as usize).unwrap(),
        ));
        assert!(mapper.add_overlay_page(
            &partition,
            registered_gpa,
            registered_overlay,
            false,
            false,
        ));
        mapper.remove_overlay_page(&partition, registered_gpa);
        assert_eq!(
            partition.maps.lock().last().copied(),
            Some(MapCall {
                range: MemoryRange::new(registered_gpa..registered_gpa + HV_PAGE_SIZE),
                data: data.wrapping_add(registered_gpa as usize).addr(),
            })
        );

        let deferred_gpa = 100 * MIB;
        let deferred_overlay = Arc::new(SharedMem::new(
            Allocation::new(HV_PAGE_SIZE as usize).unwrap(),
        ));
        assert!(mapper.add_overlay_page(&partition, deferred_gpa, deferred_overlay, false, false));
        mapper.remove_overlay_page(&partition, deferred_gpa);
        assert_eq!(
            partition.unmaps.lock().last().copied(),
            Some(MemoryRange::new(deferred_gpa..deferred_gpa + HV_PAGE_SIZE))
        );
    }
}
