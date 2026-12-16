use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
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
                .min_by_key(|(_, e)| e.last_used)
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

pub fn select_top_k(logits: &[f32], k: usize) -> Vec<usize> {
    let k = k.min(logits.len());
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    indices.truncate(k);
    indices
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
    fn select_top_k_sorts_descending() {
        let logits = [0.1f32, 0.9, 0.5, 0.9, 0.3];
        assert_eq!(select_top_k(&logits, 3), vec![1, 3, 2]);
        assert_eq!(select_top_k(&logits, 0), Vec::<usize>::new());
        assert_eq!(select_top_k(&logits, 99).len(), 5);
    }
}
