use crate::io::{AlignedBuf, ALIGN};
use anyhow::Result;
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

/// Compact per-layer residency bitset (`layers[layer][expert / 64]`) enabling
/// O(1) membership queries and fast bit-scan router nudging without touching
/// `HashMap` on the hot path.
#[derive(Debug, Default, Clone)]
pub struct LayerBitset {
    layers: Vec<Vec<u64>>,
}

impl LayerBitset {
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    #[inline]
    pub fn set(&mut self, key: ExpertKey) {
        let l = key.layer as usize;
        let word = (key.expert as usize) >> 6;
        let bit = (key.expert as usize) & 63;
        if self.layers.len() <= l {
            self.layers.resize_with(l + 1, Vec::new);
        }
        let row = &mut self.layers[l];
        if row.len() <= word {
            row.resize(word + 1, 0);
        }
        row[word] |= 1u64 << bit;
    }

    #[inline]
    pub fn clear(&mut self, key: ExpertKey) {
        let l = key.layer as usize;
        let word = (key.expert as usize) >> 6;
        let bit = (key.expert as usize) & 63;
        if let Some(row) = self.layers.get_mut(l) {
            if let Some(w) = row.get_mut(word) {
                *w &= !(1u64 << bit);
            }
        }
    }

    #[inline]
    pub fn contains(&self, key: ExpertKey) -> bool {
        let l = key.layer as usize;
        let word = (key.expert as usize) >> 6;
        let bit = (key.expert as usize) & 63;
        self.layers
            .get(l)
            .and_then(|row| row.get(word))
            .is_some_and(|&w| (w & (1u64 << bit)) != 0)
    }

    #[inline]
    pub fn layer_words(&self, layer: u32) -> &[u64] {
        self.layers.get(layer as usize).map_or(&[], Vec::as_slice)
    }
}

struct CacheEntry {
    data: Vec<u8>,
    size: usize,
    last_used: u64,
}

pub struct ExpertCache {
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<ExpertKey, CacheEntry>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl ExpertCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.entries.contains_key(key)
    }

    pub fn get(&mut self, key: &ExpertKey) -> Option<&[u8]> {
        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        match self.entries.get_mut(key) {
            Some(entry) => {
                entry.last_used = tick;
                self.hits += 1;
                Some(entry.data.as_slice())
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    pub fn insert(&mut self, key: ExpertKey, data: Vec<u8>) {
        let new_size = data.len();
        if new_size > self.max_bytes {
            // Cannot fit even in an empty cache; keep the budget intact.
            return;
        }

        if let Some(existing) = self.entries.remove(&key) {
            self.used_bytes -= existing.size;
        }

        let _ = self.evict_for(new_size);

        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        self.entries.insert(
            key,
            CacheEntry {
                data,
                size: new_size,
                last_used: tick,
            },
        );
        self.used_bytes += new_size;
    }

    fn evict_for(&mut self, incoming: usize) -> Vec<ExpertKey> {
        let mut evicted = Vec::new();
        while self.used_bytes + incoming > self.max_bytes {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(k, e)| (e.last_used, k.layer, k.expert))
                .map(|(k, _)| *k);
            match victim {
                Some(victim_key) => {
                    if let Some(removed) = self.entries.remove(&victim_key) {
                        self.used_bytes -= removed.size;
                        self.evictions += 1;
                        evicted.push(victim_key);
                    }
                }
                None => break,
            }
        }
        evicted
    }

    /// Record a cache access without materializing the expert payload.
    ///
    /// Returns `true` on a hit (updating LRU recency), `false` on a miss
    /// (inserting a metadata-only entry charged `byte_size` against the
    /// cache budget). Intended for hot router callbacks where allocating
    /// expert-sized buffers is undesirable.
    #[allow(dead_code)]
    pub fn touch(&mut self, key: ExpertKey, byte_size: usize) -> bool {
        self.touch_with_evicted(key, byte_size).0
    }

    /// Like [`ExpertCache::touch`], but also returns the exact keys evicted
    /// while trimming the LRU, in least-recently-used order.
    ///
    /// Callers can use the returned keys to immediately drop the cold expert
    /// pages from the host mapping with `madvise(MADV_DONTNEED)`.
    pub fn touch_with_evicted(
        &mut self,
        key: ExpertKey,
        byte_size: usize,
    ) -> (bool, Vec<ExpertKey>) {
        if let Some(entry) = self.entries.get_mut(&key) {
            let tick = self.tick.wrapping_add(1);
            self.tick = tick;
            entry.last_used = tick;
            self.hits += 1;
            return (true, Vec::new());
        }

        self.misses += 1;
        if byte_size > self.max_bytes {
            return (false, Vec::new());
        }

        let evicted = self.evict_for(byte_size);

        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        self.entries.insert(
            key,
            CacheEntry {
                data: Vec::new(),
                size: byte_size,
                last_used: tick,
            },
        );
        self.used_bytes += byte_size;
        (false, evicted)
    }
}

/// One cached expert payload in an [`AlignedExpertCache`].
pub struct AlignedCacheEntry {
    pub buf: AlignedBuf,
    pub payload_len: usize,
    pub last_used: u64,
    /// Frequency counter (capped in eviction scoring) so 1-hit scans cannot
    /// evict repeatedly-used "sticky" experts.
    pub hits: u16,
}

/// Zero-copy, allocation-free expert cache backed by page-aligned buffers.
///
/// Unlike [`ExpertCache`], which stores `Vec<u8>` and forces every miss to be
/// copied out of an I/O staging buffer, this cache owns [`AlignedBuf`] slots
/// directly. `O_DIRECT` reads land in the slot via [`AlignedBuf::as_mut_ptr`],
/// and evicted LRU victims are moved into `free_pool` instead of being freed so
/// subsequent misses reuse the same allocations without touching the allocator.
/// Upper bound on retained free buffers: beyond this count, excess aligned
/// buffers are dropped so their pages return to the OS instead of pinning RAM.
pub const MAX_FREE_POOL: usize = 32;

pub struct AlignedExpertCache {
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<ExpertKey, AlignedCacheEntry>,
    resident: LayerBitset,
    free_pool: Vec<AlignedBuf>,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Checkouts served from `free_pool` (allocations avoided).
    pub recycled: u64,
    /// Fresh `posix_memalign` allocations performed by `checkout_slot`.
    pub allocations: u64,
}

impl AlignedExpertCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            resident: LayerBitset::new(),
            free_pool: Vec::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
            recycled: 0,
            allocations: 0,
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn free_pool_len(&self) -> usize {
        self.free_pool.len()
    }

    #[inline]
    pub fn contains(&self, key: &ExpertKey) -> bool {
        let hit = self.resident.contains(*key);
        debug_assert_eq!(hit, self.entries.contains_key(key));
        hit
    }

    #[inline]
    pub fn resident_layer_words(&self, layer: u32) -> &[u64] {
        self.resident.layer_words(layer)
    }

    #[allow(dead_code)]
    pub fn entry_hits(&self, key: &ExpertKey) -> u16 {
        self.entries.get(key).map_or(0, |e| e.hits)
    }

    /// Remove an entry from the host RAM cache and recycle its `AlignedBuf`
    /// slot (used when promoting an expert to Tier-1 VRAM for an exclusive
    /// 2-tier cache with zero duplicate storage).
    pub fn remove_and_recycle(&mut self, key: &ExpertKey) -> bool {
        if let Some(removed) = self.entries.remove(key) {
            self.resident.clear(*key);
            self.used_bytes -= removed.payload_len;
            self.push_free(removed.buf);
            true
        } else {
            false
        }
    }

    /// Access an expert payload, counting a hit/miss and refreshing LRU
    /// recency + frequency. Returns the logical `payload_len` bytes (not the page padding).
    pub fn get_slice(&mut self, key: &ExpertKey) -> Option<&[u8]> {
        if !self.entries.contains_key(key) {
            self.misses += 1;
            return None;
        }
        self.hits += 1;
        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        let entry = self.entries.get_mut(key)?;
        entry.last_used = tick;
        entry.hits = entry.hits.saturating_add(1);
        let len = entry.payload_len.min(entry.buf.len());
        Some(&entry.buf.as_slice()[..len])
    }

    /// Like [`AlignedExpertCache::get_slice`], but only refreshes LRU recency
    /// without touching the hit/miss counters.
    pub fn peek_slice(&mut self, key: &ExpertKey) -> Option<&[u8]> {
        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        match self.entries.get_mut(key) {
            Some(entry) => {
                entry.last_used = tick;
                let len = entry.payload_len.min(entry.buf.len());
                Some(&entry.buf.as_slice()[..len])
            }
            None => None,
        }
    }

    /// Hand out a page-aligned buffer with at least `min_capacity` bytes.
    ///
    /// A matching buffer from `free_pool` is recycled first (zero-copy: the
    /// same allocation is handed back to the I/O path); only when the pool has
    /// no sufficiently large slot is a fresh allocation made.
    pub fn checkout_slot(&mut self, min_capacity: usize) -> Result<AlignedBuf> {
        if let Some(idx) = self
            .free_pool
            .iter()
            .position(|buf| buf.capacity() >= min_capacity)
        {
            let buf = self.free_pool.swap_remove(idx);
            self.recycled += 1;
            return Ok(buf);
        }
        self.allocations += 1;
        let capacity = min_capacity.div_ceil(ALIGN) * ALIGN;
        AlignedBuf::new(capacity)
    }

    /// Return a buffer to the recycle pool (used for buffers that were never
    /// inserted, e.g. over-budget fallbacks).
    pub fn recycle(&mut self, buf: AlignedBuf) {
        self.push_free(buf);
    }

    /// Retain a buffer in the recycle pool up to [`MAX_FREE_POOL`]; excess
    /// buffers are dropped here so `posix_memalign` pages return to the OS.
    fn push_free(&mut self, buf: AlignedBuf) {
        if self.free_pool.len() < MAX_FREE_POOL {
            self.free_pool.push(buf);
        }
    }

    /// Insert an owned, already-populated aligned buffer without copying.
    ///
    /// Returns `None` when the entry was cached. If the payload cannot fit the
    /// budget, the buffer is handed back (`Some(buf)`) so the caller can still
    /// use it locally instead of losing the data.
    #[allow(dead_code)]
    pub fn insert_aligned(
        &mut self,
        key: ExpertKey,
        buf: AlignedBuf,
        payload_len: usize,
    ) -> Option<AlignedBuf> {
        self.insert_aligned_protecting(key, buf, payload_len, &[])
    }

    /// Like [`AlignedExpertCache::insert_aligned`], but never evicts entries
    /// whose keys appear in `protected`. Used by the pipelined engine so the
    /// active layer's experts cannot be evicted while its compute threads are
    /// reading them.
    pub fn insert_aligned_protecting(
        &mut self,
        key: ExpertKey,
        buf: AlignedBuf,
        payload_len: usize,
        protected: &[ExpertKey],
    ) -> Option<AlignedBuf> {
        let charged = payload_len.min(buf.capacity());
        if charged > self.max_bytes {
            return Some(buf);
        }

        if let Some(existing) = self.entries.remove(&key) {
            self.resident.clear(key);
            self.used_bytes -= existing.payload_len;
            self.push_free(existing.buf);
        }

        while self.used_bytes + charged > self.max_bytes {
            // Scan-resistant 2-tier frequency-aware LRU: prefer evicting
            // low-hit (0-hit / 1-hit) entries before sticky hot experts, while
            // capping the tier at 3 so stale experts can still age out.
            let victim = self
                .entries
                .iter()
                .filter(|(candidate, _)| !protected.contains(candidate))
                .min_by_key(|(k, entry)| (entry.hits.min(3), entry.last_used, k.layer, k.expert))
                .map(|(candidate, _)| *candidate);
            match victim {
                Some(victim_key) => {
                    if let Some(evicted) = self.entries.remove(&victim_key) {
                        self.resident.clear(victim_key);
                        self.used_bytes -= evicted.payload_len;
                        self.evictions += 1;
                        self.push_free(evicted.buf);
                    }
                }
                None => return Some(buf),
            }
        }

        let tick = self.tick.wrapping_add(1);
        self.tick = tick;
        self.entries.insert(
            key,
            AlignedCacheEntry {
                buf,
                payload_len: charged,
                last_used: tick,
                hits: 0,
            },
        );
        self.resident.set(key);
        self.used_bytes += charged;
        None
    }
}

pub fn nudge_router_logits(
    layer: u32,
    logits: &mut [f32],
    cache: &ExpertCache,
    beta: f32,
) -> usize {
    let mut nudged = 0usize;
    for (expert, logit) in logits.iter_mut().enumerate() {
        let key = ExpertKey {
            layer,
            expert: expert as u32,
        };
        if cache.contains(&key) {
            *logit += beta;
            nudged += 1;
        }
    }
    nudged
}

/// Single-pass zero-allocation top-k selector matching descending-value,
/// ascending-index tie-breaking.
pub fn select_top_k_into(logits: &[f32], k: usize, out: &mut Vec<usize>) {
    out.clear();
    let k = k.min(logits.len());
    if k == 0 {
        return;
    }
    if k <= 32 {
        let mut top = [(f32::NEG_INFINITY, 0usize); 32];
        let mut len = 0usize;
        for (idx, &val) in logits.iter().enumerate() {
            if len == k && !(val > top[k - 1].0) {
                continue;
            }
            let mut pos = len;
            while pos > 0 && val > top[pos - 1].0 {
                if pos < k {
                    top[pos] = top[pos - 1];
                }
                pos -= 1;
            }
            if pos < k {
                top[pos] = (val, idx);
                if len < k {
                    len += 1;
                }
            }
        }
        out.extend(top[..len].iter().map(|&(_, idx)| idx));
        return;
    }
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    indices.truncate(k);
    out.extend_from_slice(&indices);
}

pub fn select_top_k(logits: &[f32], k: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(k.min(logits.len()));
    select_top_k_into(logits, k, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_eviction_under_max_bytes() {
        let mut cache = ExpertCache::new(100);
        let k1 = ExpertKey { layer: 0, expert: 1 };
        let k2 = ExpertKey { layer: 0, expert: 2 };
        let k3 = ExpertKey { layer: 0, expert: 3 };

        cache.insert(k1, vec![0u8; 40]);
        cache.insert(k2, vec![0u8; 40]);
        assert_eq!(cache.used_bytes(), 80);
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k2));

        // Touch k1 so k2 becomes the least-recently used entry.
        assert!(cache.get(&k1).is_some());
        assert_eq!(cache.hits, 1);

        cache.insert(k3, vec![0u8; 40]);
        assert_eq!(cache.used_bytes(), 80);
        assert_eq!(cache.evictions, 1);
        assert!(cache.contains(&k1));
        assert!(!cache.contains(&k2));
        assert!(cache.contains(&k3));

        // Too-large blob is rejected without evicting existing entries.
        cache.insert(ExpertKey { layer: 1, expert: 0 }, vec![0u8; 101]);
        assert_eq!(cache.used_bytes(), 80);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn touch_with_evicted_returns_keys_in_lru_order() {
        let mut cache = ExpertCache::new(120);
        let k1 = ExpertKey { layer: 2, expert: 1 };
        let k2 = ExpertKey { layer: 2, expert: 2 };
        let k3 = ExpertKey { layer: 2, expert: 3 };
        let k4 = ExpertKey { layer: 2, expert: 4 };

        cache.insert(k1, vec![0u8; 30]);
        cache.insert(k2, vec![0u8; 30]);
        cache.insert(k3, vec![0u8; 30]);
        assert_eq!(cache.used_bytes(), 90);

        // Recency order after these touches: k3 (oldest), k1, k2 (newest).
        assert!(cache.touch(k1, 30));
        assert!(cache.touch(k2, 30));

        // A single victim is enough to make room for 40 more bytes.
        let (hit, evicted) = cache.touch_with_evicted(k4, 40);
        assert!(!hit);
        assert_eq!(evicted, vec![k3]);
        assert_eq!(cache.evictions, 1);

        // Now force a multi-victim trim: k1 then k2 must be evicted in that
        // exact least-recently-used order.
        let k5 = ExpertKey { layer: 2, expert: 5 };
        let (hit, evicted) = cache.touch_with_evicted(k5, 80);
        assert!(!hit);
        assert_eq!(evicted, vec![k1, k2]);
        assert_eq!(cache.evictions, 3);
        assert_eq!(cache.used_bytes(), 120);
        assert!(cache.contains(&k4));
        assert!(cache.contains(&k5));
    }

    #[test]
    fn nudge_flips_near_tie_and_preserves_high_margin() {
        let mut cache = ExpertCache::new(100);
        cache.insert(ExpertKey { layer: 3, expert: 1 }, vec![0u8; 10]);
        cache.insert(ExpertKey { layer: 3, expert: 4 }, vec![0u8; 10]);

        let mut logits = [0.50f32, 0.48, 0.95, 0.10, 0.05];
        let before = select_top_k(&logits, 2);
        assert_eq!(before, vec![2, 0]);

        let nudged = nudge_router_logits(3, &mut logits, &cache, 0.15);
        assert_eq!(nudged, 2);
        assert!((logits[1] - 0.63).abs() < 1e-6);
        assert!((logits[4] - 0.20).abs() < 1e-6);

        let after = select_top_k(&logits, 2);
        // Cached expert 1 overtakes uncached expert 0, while high-margin
        // uncached expert 2 stays on top.
        assert_eq!(after, vec![2, 1]);

        // No cached experts on another layer -> no nudges.
        let mut other = [0.5f32, 0.4, 0.3];
        let count = nudge_router_logits(7, &mut other, &cache, 0.15);
        assert_eq!(count, 0);
        assert_eq!(other, [0.5, 0.4, 0.3]);
    }

    #[test]
    fn aligned_cache_evicts_lru_and_recycles_buffers() -> Result<()> {
        let mut cache = AlignedExpertCache::new(2 * ALIGN);
        let k1 = ExpertKey { layer: 0, expert: 1 };
        let k2 = ExpertKey { layer: 0, expert: 2 };
        let k3 = ExpertKey { layer: 0, expert: 3 };

        // Two fresh allocations fill the cache; payloads keep their markers.
        let mut b1 = cache.checkout_slot(ALIGN)?;
        b1.as_mut_slice()[0] = 0x11;
        let ptr1 = b1.as_ptr() as usize;
        assert!(cache.insert_aligned(k1, b1, ALIGN).is_none());

        let mut b2 = cache.checkout_slot(ALIGN)?;
        b2.as_mut_slice()[0] = 0x22;
        let ptr2 = b2.as_ptr() as usize;
        assert!(cache.insert_aligned(k2, b2, ALIGN).is_none());
        assert_eq!(cache.allocations, 2);
        assert_eq!(cache.recycled, 0);
        assert_eq!(cache.used_bytes(), 2 * ALIGN);
        assert_eq!(cache.get_slice(&k1).unwrap()[0], 0x11);
        assert_eq!(cache.get_slice(&k2).unwrap()[0], 0x22);
        assert_eq!(cache.hits, 2);

        // Touch k1 so k2 becomes the LRU victim.
        assert!(cache.get_slice(&k1).is_some());
        assert_eq!(cache.hits, 3);

        let mut b3 = cache.checkout_slot(ALIGN)?;
        b3.as_mut_slice()[0] = 0x33;
        assert_ne!(b3.as_ptr() as usize, ptr1);
        assert_ne!(b3.as_ptr() as usize, ptr2);
        assert!(cache.insert_aligned(k3, b3, ALIGN).is_none());

        // k2 was evicted and its buffer moved into the recycle pool.
        assert_eq!(cache.evictions, 1);
        assert_eq!(cache.used_bytes(), 2 * ALIGN);
        assert!(cache.contains(&k1));
        assert!(!cache.contains(&k2));
        assert!(cache.contains(&k3));
        assert_eq!(cache.free_pool_len(), 1);

        // Next checkout reuses k2's exact allocation (no malloc, no copy).
        let b4 = cache.checkout_slot(ALIGN)?;
        assert_eq!(cache.recycled, 1);
        assert_eq!(cache.allocations, 3);
        assert_eq!(b4.as_ptr() as usize, ptr2);
        assert_eq!(b4.as_slice()[0], 0x22, "recycled slot keeps its storage");

        // Protected keys cannot be evicted; the incoming buffer is handed back
        // instead of exceeding the budget.
        let mut b5 = cache.checkout_slot(ALIGN)?;
        b5.as_mut_slice()[0] = 0x55;
        let protected = [k1, k3];
        let back = cache.insert_aligned_protecting(
            ExpertKey { layer: 0, expert: 5 },
            b5,
            ALIGN,
            &protected,
        );
        assert!(back.is_some());
        assert_eq!(cache.used_bytes(), 2 * ALIGN);
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k3));

        // An oversized payload is rejected without touching the cache.
        let big = AlignedBuf::new(4 * ALIGN)?;
        let back = cache.insert_aligned(ExpertKey { layer: 1, expert: 0 }, big, 4 * ALIGN);
        assert!(back.is_some());
        assert_eq!(cache.used_bytes(), 2 * ALIGN);
        Ok(())
    }

    #[test]
    fn protected_inserts_are_handed_back_without_dropping_experts() -> Result<()> {
        let mut cache = AlignedExpertCache::new(2 * ALIGN);
        let active = [
            ExpertKey { layer: 0, expert: 1 },
            ExpertKey { layer: 0, expert: 2 },
        ];
        for (i, key) in active.iter().enumerate() {
            let mut buf = cache.checkout_slot(ALIGN)?;
            buf.as_mut_slice()[0] = 0xA0 + i as u8;
            assert!(cache
                .insert_aligned_protecting(*key, buf, ALIGN, &active)
                .is_none());
        }

        // The cache is full of protected experts: the incoming payload must be
        // returned to the caller, not silently discarded.
        let mut incoming = cache.checkout_slot(ALIGN)?;
        incoming.as_mut_slice()[0] = 0xB0;
        let extra = ExpertKey { layer: 0, expert: 3 };
        let handed_back = cache
            .insert_aligned_protecting(extra, incoming, ALIGN, &active)
            .expect("cache-full protected insert must hand the buffer back");
        assert_eq!(handed_back.as_slice()[0], 0xB0);
        assert_eq!(cache.used_bytes(), 2 * ALIGN);
        assert_eq!(cache.len(), 2);
        for key in &active {
            assert!(cache.contains(key), "protected expert {key:?} was evicted");
        }
        Ok(())
    }

    #[test]
    fn free_pool_is_capped() -> Result<()> {
        let mut cache = AlignedExpertCache::new(0);
        for _ in 0..(MAX_FREE_POOL + 5) {
            cache.recycle(AlignedBuf::new(ALIGN)?);
        }
        assert_eq!(cache.free_pool_len(), MAX_FREE_POOL);
        Ok(())
    }

    #[test]
    fn select_top_k_sorts_descending() {
        let logits = [0.1f32, 0.9, 0.5, 0.9, 0.3];
        assert_eq!(select_top_k(&logits, 3), vec![1, 3, 2]);
        assert_eq!(select_top_k(&logits, 0), Vec::<usize>::new());
        assert_eq!(select_top_k(&logits, 99).len(), 5);
    }

    #[test]
    fn select_top_k_into_matches_full_sort_with_ties_and_negatives() {
        let mut logits = vec![0.0f32; 256];
        for (i, v) in logits.iter_mut().enumerate() {
            // Repeating buckets to stress tie-breaking + negative values.
            *v = ((i * 37) % 19) as f32 - 5.0;
        }
        let mut expected: Vec<usize> = (0..logits.len()).collect();
        expected.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut out = Vec::new();
        for &k in &[0usize, 1, 2, 4, 8, 16, 32, 40] {
            select_top_k_into(&logits, k, &mut out);
            assert_eq!(out, expected[..k], "mismatch for k={k}");
        }
    }

    #[test]
    fn layer_bitset_tracks_aligned_cache_insert_evict_remove() {
        let mut cache = AlignedExpertCache::new(8192);
        let k0 = ExpertKey { layer: 2, expert: 0 };
        let k1 = ExpertKey { layer: 2, expert: 65 };
        let k2 = ExpertKey { layer: 2, expert: 255 };
        let b0 = cache.checkout_slot(4096).unwrap();
        let b1 = cache.checkout_slot(4096).unwrap();
        let b2 = cache.checkout_slot(4096).unwrap();
        assert!(cache.insert_aligned_protecting(k0, b0, 4096, &[]).is_none());
        assert!(cache.insert_aligned_protecting(k1, b1, 4096, &[]).is_none());
        assert!(cache.contains(&k0));
        assert!(cache.contains(&k1));
        assert!(!cache.contains(&k2));
        // Inserting k2 evicts k0 (oldest with hits=0).
        assert!(cache.insert_aligned_protecting(k2, b2, 4096, &[]).is_none());
        assert!(!cache.contains(&k0));
        assert!(cache.contains(&k1));
        assert!(cache.contains(&k2));
        assert!(cache.remove_and_recycle(&k1));
        assert!(!cache.contains(&k1));
        // Only bit 255 should remain set in layer 2.
        let words = cache.resident_layer_words(2);
        assert_eq!(words[0], 0);
        assert_eq!(words[1], 0);
        assert_eq!(words[2], 0);
        assert_eq!(words[3], 1u64 << 63);
    }
}
