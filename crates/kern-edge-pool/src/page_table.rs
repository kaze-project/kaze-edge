//! Pure-CPU physical KV page allocator (with Copy-on-Write reference counting and
//! tail-shrink compaction planning) and 1-based `PerSeq` recurrent slot table.
//!
//! Guarantees:
//! - Deterministic lowest-ID-first allocation via `BTreeSet<u32>`.
//! - All-or-nothing atomic multi-page allocation (`alloc_pages`) and sharing (`share_pages`).
//! - Safe CoW forking (`cow_writable_page`) so diverging sequences never mutate shared
//!   prefix pages.
//! - Slot `0` in [`SlotTable`] is ALWAYS reserved null; allocated slots strictly span
//!   `1..=max_slots`.

use crate::PoolError;
use std::collections::{BTreeMap, BTreeSet};

/// Snapshot of a session's physical GPU residency bindings (`PerSeq` slot + KV page table).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionPhysicalBinding {
    /// 1-based physical `PerSeq` recurrent slot (`1..=max_slots`; `None` when unassigned).
    pub slot_id: Option<u32>,
    /// Ordered list of physical KV page IDs backing logical pages `0..page_table.len()`.
    pub page_table: Vec<u32>,
}

/// Deterministic refcounted physical KV page pool supporting Copy-on-Write (CoW) prefix
/// sharing across `B > 1` concurrent sequences and tail-shrink compaction planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhysicalPageAllocator {
    refcounts: Vec<u32>,
    free: BTreeSet<u32>,
    page_tokens: u64,
    bytes_per_page: u64,
}

impl PhysicalPageAllocator {
    /// Creates a new physical KV page allocator managing `0..total_pages` with all pages free.
    pub fn new(total_pages: usize) -> Self {
        Self::with_geometry(total_pages, 0, 0)
    }

    /// Creates a new physical KV page allocator with explicit page geometry
    /// (`page_tokens`, `bytes_per_page`) used for byte-accurate capacity diagnostics.
    pub fn with_geometry(total_pages: usize, page_tokens: u64, bytes_per_page: u64) -> Self {
        let capped = total_pages.min(u32::MAX as usize);
        let free: BTreeSet<u32> = (0..capped as u32).collect();
        Self { refcounts: vec![0u32; capped], free, page_tokens, bytes_per_page }
    }

    #[inline]
    fn pages_to_bytes(&self, pages: usize) -> u64 {
        let unit = if self.bytes_per_page > 0 { self.bytes_per_page } else { 1 };
        (pages as u64).saturating_mul(unit)
    }

    /// Configured tokens per physical KV page (`0` if unspecified).
    #[inline]
    pub fn page_tokens(&self) -> u64 {
        self.page_tokens
    }

    /// Configured physical bytes per KV page (`0` if unspecified).
    #[inline]
    pub fn bytes_per_page(&self) -> u64 {
        self.bytes_per_page
    }

    /// Total physical page capacity currently mapped (`0..total_pages`).
    #[inline]
    pub fn total_pages(&self) -> usize {
        self.refcounts.len()
    }

    /// Number of currently unallocated physical pages (`refcount == 0`).
    #[inline]
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// Number of currently allocated physical pages (`refcount > 0`).
    #[inline]
    pub fn allocated_pages(&self) -> usize {
        self.refcounts.len().saturating_sub(self.free.len())
    }

    /// Returns the live reference count of `page_id` (`0` if free or out of range).
    #[inline]
    pub fn refcount(&self, page_id: u32) -> u32 {
        self.refcounts.get(page_id as usize).copied().unwrap_or(0)
    }

    /// Allocates the lowest free physical page ID with `refcount = 1`.
    pub fn alloc_page(&mut self) -> Option<u32> {
        let id = self.free.pop_first()?;
        self.refcounts[id as usize] = 1;
        Some(id)
    }

    /// Atomically allocates `count` lowest free physical pages (each with `refcount = 1`).
    ///
    /// Returns [`PoolError::OutOfCapacity`] with zero partial allocations if fewer than
    /// `count` free pages remain.
    pub fn alloc_pages(&mut self, count: usize) -> Result<Vec<u32>, PoolError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > self.free.len() {
            return Err(PoolError::OutOfCapacity {
                requested_bytes: self.pages_to_bytes(count),
                available_bytes: self.pages_to_bytes(self.free.len()),
            });
        }
        let mut pages = Vec::with_capacity(count);
        for _ in 0..count {
            let id = self.free.pop_first().expect("checked free.len() >= count");
            self.refcounts[id as usize] = 1;
            pages.push(id);
        }
        Ok(pages)
    }

    /// Increments the CoW reference count on an already-allocated physical page.
    ///
    /// Fails closed with [`PoolError::InvalidConfig`] if `page_id` is out of range, free
    /// (`refcount == 0`), or would overflow `u32::MAX`.
    pub fn share_page(&mut self, page_id: u32) -> Result<(), PoolError> {
        let Some(rc) = self.refcounts.get_mut(page_id as usize) else {
            return Err(PoolError::InvalidConfig(format!(
                "cannot share out-of-range physical page {page_id} (total_pages={})",
                self.refcounts.len()
            )));
        };
        if *rc == 0 {
            return Err(PoolError::InvalidConfig(format!("cannot share free physical page {page_id}")));
        }
        *rc = rc
            .checked_add(1)
            .ok_or_else(|| PoolError::InvalidConfig(format!("physical page {page_id} reference count overflow")))?;
        Ok(())
    }

    /// Atomically increments CoW reference counts for every page in `pages`.
    ///
    /// Validates every entry (including duplicate page IDs within `pages`) before mutating
    /// any reference count so errors leave the allocator completely unchanged.
    pub fn share_pages(&mut self, pages: &[u32]) -> Result<(), PoolError> {
        if pages.is_empty() {
            return Ok(());
        }
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for &page_id in pages {
            let Some(&rc) = self.refcounts.get(page_id as usize) else {
                return Err(PoolError::InvalidConfig(format!(
                    "cannot share out-of-range physical page {page_id} (total_pages={})",
                    self.refcounts.len()
                )));
            };
            if rc == 0 {
                return Err(PoolError::InvalidConfig(format!("cannot share free physical page {page_id}")));
            }
            let entry = counts.entry(page_id).or_insert(0);
            *entry = entry
                .checked_add(1)
                .ok_or_else(|| PoolError::InvalidConfig(format!("physical page {page_id} reference count overflow")))?;
            if rc.checked_add(*entry).is_none() {
                return Err(PoolError::InvalidConfig(format!("physical page {page_id} reference count overflow")));
            }
        }
        for (page_id, add) in counts {
            self.refcounts[page_id as usize] += add;
        }
        Ok(())
    }

    /// Obtains a uniquely writable physical page for `page_id` using Copy-on-Write:
    /// - If `refcount(page_id) == 1`: returns `Ok((page_id, false))` in place (zero copy).
    /// - If `refcount(page_id) > 1`: allocates a fresh unique physical page (`refcount = 1`),
    ///   decrements `page_id`'s refcount by 1, and returns `Ok((new_page_id, true))` so the
    ///   caller copies 1 page (`page_id -> new_page_id`).
    /// - If no free page is available when `refcount > 1`, returns [`PoolError::OutOfCapacity`]
    ///   without mutating `page_id`'s refcount.
    pub fn cow_writable_page(&mut self, page_id: u32) -> Result<(u32, bool), PoolError> {
        let Some(&rc) = self.refcounts.get(page_id as usize) else {
            return Err(PoolError::InvalidConfig(format!(
                "cannot CoW out-of-range physical page {page_id} (total_pages={})",
                self.refcounts.len()
            )));
        };
        if rc == 0 {
            return Err(PoolError::InvalidConfig(format!("cannot CoW free physical page {page_id}")));
        }
        if rc == 1 {
            return Ok((page_id, false));
        }
        let Some(new_id) = self.alloc_page() else {
            return Err(PoolError::OutOfCapacity { requested_bytes: self.pages_to_bytes(1), available_bytes: 0 });
        };
        self.refcounts[page_id as usize] -= 1;
        Ok((new_id, true))
    }

    /// Decrements `page_id`'s reference count and returns it to the deterministic free set
    /// when its count reaches `0`. Out-of-range or already-free page IDs are ignored safely.
    pub fn release_page(&mut self, page_id: u32) {
        if let Some(rc) = self.refcounts.get_mut(page_id as usize) {
            if *rc > 0 {
                *rc -= 1;
                if *rc == 0 {
                    self.free.insert(page_id);
                }
            }
        }
    }

    /// Decrements reference counts for every page in `pages`.
    pub fn release_pages(&mut self, pages: &[u32]) {
        for &page_id in pages {
            self.release_page(page_id);
        }
    }

    /// Grows the physical page pool capacity to `new_total_pages`, inserting newly mapped
    /// tail page IDs into the deterministic free set. No-op when `new_total_pages <= total_pages`.
    pub fn grow_capacity(&mut self, new_total_pages: usize) {
        let capped = new_total_pages.min(u32::MAX as usize);
        if capped <= self.refcounts.len() {
            return;
        }
        let old_len = self.refcounts.len();
        self.refcounts.resize(capped, 0);
        for id in old_len..capped {
            self.free.insert(id as u32);
        }
    }

    /// Shrinks the physical page pool capacity to `new_total_pages` if every tail page
    /// `>= new_total_pages` has `refcount == 0`.
    ///
    /// Fails closed with [`PoolError::OutOfCapacity`] without mutating state if any page in
    /// `new_total_pages..total_pages` is still allocated. Use
    /// [`Self::plan_compaction_for_shrink`] to plan page copies before shrinking.
    pub fn shrink_capacity(&mut self, new_total_pages: usize) -> Result<(), PoolError> {
        if new_total_pages >= self.refcounts.len() {
            return Ok(());
        }
        let has_live_tail = self.refcounts[new_total_pages..].iter().any(|&rc| rc > 0);
        if has_live_tail {
            let needed = self.highest_allocated_page().map_or(0, |p| p as usize + 1);
            return Err(PoolError::OutOfCapacity {
                requested_bytes: self.pages_to_bytes(needed),
                available_bytes: self.pages_to_bytes(new_total_pages),
            });
        }
        self.refcounts.truncate(new_total_pages);
        let _ = self.free.split_off(&(new_total_pages as u32));
        Ok(())
    }

    /// Returns the highest currently allocated physical page ID (`refcount > 0`), or `None`
    /// if all pages are free.
    pub fn highest_allocated_page(&self) -> Option<u32> {
        self.refcounts.iter().rposition(|&rc| rc > 0).map(|idx| idx as u32)
    }

    /// Plans deterministic `(old_high_page, new_low_free_page)` page copies required to vacate
    /// every allocated page `>= target_pages` into free pages `< target_pages` so
    /// [`Self::shrink_capacity`] can succeed.
    ///
    /// Returns:
    /// - `Some(vec![])` if no pages `>= target_pages` are allocated.
    /// - `Some(moves)` in ascending `old_high_page` / lowest `new_low_free_page` order when
    ///   enough low free pages exist.
    /// - `None` if `allocated_pages() > target_pages` (cannot fit even after compaction).
    pub fn plan_compaction_for_shrink(&self, target_pages: usize) -> Option<Vec<(u32, u32)>> {
        if target_pages >= self.refcounts.len() {
            return Some(Vec::new());
        }
        let high_pages: Vec<u32> =
            (target_pages..self.refcounts.len()).filter(|&id| self.refcounts[id] > 0).map(|id| id as u32).collect();
        if high_pages.is_empty() {
            return Some(Vec::new());
        }
        let target_u32 = target_pages.min(u32::MAX as usize) as u32;
        let low_free: Vec<u32> = self.free.range(..target_u32).copied().take(high_pages.len()).collect();
        if low_free.len() < high_pages.len() {
            return None;
        }
        Some(high_pages.into_iter().zip(low_free).collect())
    }

    /// Atomically applies a compaction plan of `(old_page, new_free_page)` transfers after
    /// the caller has copied each physical page on device.
    ///
    /// Transfers exact refcounts from `old_page` to `new_free_page` and returns `old_page`
    /// to the free set. Validates all pairs before mutating any state.
    pub fn apply_compaction(&mut self, moves: &[(u32, u32)]) -> Result<(), PoolError> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut seen_old = BTreeSet::new();
        let mut seen_new = BTreeSet::new();
        for &(old_id, new_id) in moves {
            if old_id == new_id {
                return Err(PoolError::InvalidConfig(format!(
                    "compaction move has identical source and destination page {old_id}"
                )));
            }
            if !seen_old.insert(old_id) {
                return Err(PoolError::InvalidConfig(format!("duplicate compaction source page {old_id}")));
            }
            if !seen_new.insert(new_id) {
                return Err(PoolError::InvalidConfig(format!("duplicate compaction destination page {new_id}")));
            }
            let Some(&old_rc) = self.refcounts.get(old_id as usize) else {
                return Err(PoolError::InvalidConfig(format!(
                    "compaction source page {old_id} out of range (total_pages={})",
                    self.refcounts.len()
                )));
            };
            if old_rc == 0 {
                return Err(PoolError::InvalidConfig(format!("compaction source page {old_id} is not allocated")));
            }
            let Some(&new_rc) = self.refcounts.get(new_id as usize) else {
                return Err(PoolError::InvalidConfig(format!(
                    "compaction destination page {new_id} out of range (total_pages={})",
                    self.refcounts.len()
                )));
            };
            if new_rc != 0 {
                return Err(PoolError::InvalidConfig(format!(
                    "compaction destination page {new_id} is already allocated (refcount={new_rc})"
                )));
            }
        }
        for &(old_id, new_id) in moves {
            let rc = self.refcounts[old_id as usize];
            self.refcounts[old_id as usize] = 0;
            self.refcounts[new_id as usize] = rc;
            self.free.remove(&new_id);
            self.free.insert(old_id);
        }
        Ok(())
    }
}

/// Deterministic 1-based physical slot allocator for `PerSeq` recurrent states (`1..=max_slots`).
///
/// Slot `0` is ALWAYS reserved as the null sink slot and is never allocated to any session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotTable {
    max_slots: usize,
    free_slots: BTreeSet<u32>,
    session_slots: BTreeMap<String, u32>,
}

impl SlotTable {
    /// Creates a new [`SlotTable`] managing slots `1..=max_slots` (slot `0` is excluded).
    pub fn new(max_slots: usize) -> Self {
        let capped = max_slots.min((u32::MAX - 1) as usize);
        let free_slots: BTreeSet<u32> = (1..=(capped as u32)).collect();
        Self { max_slots: capped, free_slots, session_slots: BTreeMap::new() }
    }

    /// Maximum number of concurrent non-null physical slots (`1..=max_slots`).
    #[inline]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Allocates the lowest available 1-based slot (`1..=max_slots`) for `session_id`.
    ///
    /// If `session_id` already owns a slot, returns its existing slot idempotently.
    /// Returns [`PoolError::OutOfCapacity`] when all `max_slots` are occupied.
    pub fn allocate_slot(&mut self, session_id: &str) -> Result<u32, PoolError> {
        if let Some(&existing) = self.session_slots.get(session_id) {
            return Ok(existing);
        }
        let Some(slot) = self.free_slots.pop_first() else {
            return Err(PoolError::OutOfCapacity { requested_bytes: 1, available_bytes: 0 });
        };
        debug_assert!(slot >= 1, "slot 0 is always reserved null");
        self.session_slots.insert(session_id.to_string(), slot);
        Ok(slot)
    }

    /// Returns the 1-based physical slot currently assigned to `session_id`, if any.
    #[inline]
    pub fn slot_of(&self, session_id: &str) -> Option<u32> {
        self.session_slots.get(session_id).copied()
    }

    /// Releases `session_id`'s assigned physical slot back to the deterministic free set.
    /// Returns the released 1-based slot ID, or `None` if `session_id` held no slot.
    pub fn release_slot(&mut self, session_id: &str) -> Option<u32> {
        let slot = self.session_slots.remove(session_id)?;
        self.free_slots.insert(slot);
        Some(slot)
    }

    /// Transfers ownership of `from_session`'s assigned 1-based physical slot directly to
    /// `to_session` in-place without freeing or changing the slot ID.
    ///
    /// Returns the transferred 1-based slot ID, or `None` if `from_session` did not own a slot
    /// or `to_session` already owns a slot.
    pub fn transfer_slot(&mut self, from_session: &str, to_session: &str) -> Option<u32> {
        if from_session == to_session || self.session_slots.contains_key(to_session) {
            return None;
        }
        let slot = self.session_slots.remove(from_session)?;
        self.session_slots.insert(to_session.to_string(), slot);
        Some(slot)
    }

    /// Number of physical slots currently assigned to active/resident sessions.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.session_slots.len()
    }

    /// Returns `true` when at least one slot in `1..=max_slots` is currently free.
    #[inline]
    pub fn has_free_slot(&self) -> bool {
        !self.free_slots.is_empty()
    }

    /// Number of currently free slots in `1..=max_slots`.
    #[inline]
    pub fn free_count(&self) -> usize {
        self.free_slots.len()
    }

    /// Returns the highest 1-based slot ID currently assigned, or `None` when no slots are active.
    pub fn highest_active_slot(&self) -> Option<u32> {
        self.session_slots.values().copied().max()
    }

    /// Deterministic read-only map of `session_id -> 1-based slot_id`.
    #[inline]
    pub fn active_slots(&self) -> &BTreeMap<String, u32> {
        &self.session_slots
    }

    /// Plans deterministic `(session_id, old_high_slot, new_low_free_slot)` moves required to
    /// compact all active slots `> target_slots` into free slots `1..=target_slots`.
    ///
    /// Returns `Some(vec![])` if no active slot exceeds `target_slots`, or `None` if
    /// `active_count() > target_slots`.
    pub fn plan_compaction_for_shrink(&self, target_slots: usize) -> Option<Vec<(String, u32, u32)>> {
        if target_slots >= self.max_slots {
            return Some(Vec::new());
        }
        let target_u32 = target_slots.min((u32::MAX - 1) as usize) as u32;
        let mut high_sessions: Vec<(u32, String)> = self
            .session_slots
            .iter()
            .filter(|&(_, &slot)| slot > target_u32)
            .map(|(sid, &slot)| (slot, sid.clone()))
            .collect();
        if high_sessions.is_empty() {
            return Some(Vec::new());
        }
        high_sessions.sort();
        let low_free: Vec<u32> = self.free_slots.range(1..=target_u32).copied().take(high_sessions.len()).collect();
        if low_free.len() < high_sessions.len() {
            return None;
        }
        Some(
            high_sessions
                .into_iter()
                .zip(low_free)
                .map(|((old_slot, sid), new_slot)| (sid, old_slot, new_slot))
                .collect(),
        )
    }

    /// Atomically applies a slot compaction plan of `(session_id, old_slot, new_free_slot)` moves.
    pub fn apply_compaction(&mut self, moves: &[(String, u32, u32)]) -> Result<(), PoolError> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut seen_sids = BTreeSet::new();
        let mut seen_new = BTreeSet::new();
        for (sid, old_slot, new_slot) in moves {
            if *new_slot == 0 || *new_slot as usize > self.max_slots {
                return Err(PoolError::InvalidConfig(format!(
                    "slot compaction destination {new_slot} out of range 1..={}",
                    self.max_slots
                )));
            }
            if !seen_sids.insert(sid.as_str()) {
                return Err(PoolError::InvalidConfig(format!("duplicate slot compaction session `{sid}`")));
            }
            if !seen_new.insert(*new_slot) {
                return Err(PoolError::InvalidConfig(format!("duplicate slot compaction destination {new_slot}")));
            }
            if self.session_slots.get(sid).copied() != Some(*old_slot) {
                return Err(PoolError::InvalidConfig(format!(
                    "session `{sid}` is not assigned to expected slot {old_slot}"
                )));
            }
            if !self.free_slots.contains(new_slot) {
                return Err(PoolError::InvalidConfig(format!("destination slot {new_slot} is not free")));
            }
        }
        for (sid, old_slot, new_slot) in moves {
            self.session_slots.insert(sid.clone(), *new_slot);
            self.free_slots.remove(new_slot);
            self.free_slots.insert(*old_slot);
        }
        Ok(())
    }
}
