//! Compressed Radix Prefix Tree with multimodal [`PrefixKey`] seam, explicit recurrent
//! anchor checkpoints (`</think>`, `</tool_call>`, `</tool_output>`), and Union-Find
//! connected-component eviction.
//!
//! Key invariants:
//! - Text tokens (`MSB = 0`) and content-addressed multimodal patch keys (`MSB = 1`) live in
//!   disjoint keyspaces so identical placeholder token IDs across distinct media payloads never
//!   falsely share KV pages.
//! - Exact KV page-byte telescoping across arbitrary Radix edge splits (`pages(depth) - pages(parent_depth)`).
//! - Anchor checkpoints survive Radix edge splits intact without losing position.
//! - Union-Find connected-component eviction computes exact `reclaimable_bytes > 0` per
//!   maximal unpinned subtree and strictly excludes 0-byte pinned subtrees.

use std::collections::{BTreeMap, BTreeSet};

/// High bit distinguishing multimodal patch keys (`1`) from vocabulary text tokens (`0`).
const MEDIA_KEY_BIT: u64 = 1u64 << 63;

/// Opaque 64-bit prefix key indexing [`RadixPrefixTree`] edges and KV pages.
///
/// - `MSB = 0`: vocabulary text token ID via [`PrefixKey::text`].
/// - `MSB = 1`: deterministic 64-bit SplitMix64 fingerprint of `(mm_hash, patch_idx)` via
///   [`PrefixKey::media_patch`], preventing false KV-cache hits across different media inputs
///   that share placeholder token IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixKey(pub u64);

impl PrefixKey {
    /// Encodes a text token ID with MSB = `0`.
    #[inline]
    pub const fn text(token_id: u32) -> Self {
        Self(token_id as u64)
    }

    /// Encodes a multimodal placeholder patch `(mm_hash, patch_idx)` using deterministic
    /// 64-bit SplitMix64 mixing with bit 63 forced to `1`.
    #[inline]
    pub const fn media_patch(mm_hash: u64, patch_idx: u32) -> Self {
        let mut z = mm_hash
            .wrapping_add((patch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        z = z.wrapping_add((patch_idx as u64) ^ 0xD1B5_4A32_D192_ED03);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self(z | MEDIA_KEY_BIT)
    }

    /// Returns `true` when this key represents a multimodal patch (`MSB = 1`).
    #[inline]
    pub const fn is_media(self) -> bool {
        (self.0 & MEDIA_KEY_BIT) != 0
    }

    /// Returns `Some(token_id)` when this key represents a text token (`MSB = 0` and fits in `u32`).
    #[inline]
    pub const fn as_text_token(self) -> Option<u32> {
        if !self.is_media() && self.0 <= u32::MAX as u64 {
            Some(self.0 as u32)
        } else {
            None
        }
    }
}

impl From<u32> for PrefixKey {
    #[inline]
    fn from(token_id: u32) -> Self {
        Self::text(token_id)
    }
}

/// Unique identifier for a node in [`RadixPrefixTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u64);

/// Physical residency tier of a Radix tree node's KV pages / anchor checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageTier {
    /// Resident in GPU `vram_vmm` (`kv_vram` / `gdn_rec`).
    Vram = 0,
    /// Resident in host `host_pinned` DRAM (`ram_pool`).
    Dram = 1,
    /// Persisted cold on `nvme_direct` SSD.
    Nvme = 2,
}

/// Explicit recurrent / auxiliary-state checkpoint anchored at a semantic boundary token
/// (e.g. `</think>`, `</tool_call>`, `</tool_output>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorCheckpoint {
    /// Monotonic checkpoint identifier allocated by the runtime/caller.
    pub checkpoint_id: u64,
    /// Token ID at the boundary.
    pub token_id: u32,
    /// Human-readable boundary label (e.g. `"</tool_output>"`).
    pub label: String,
    /// Global 1-based token count covered by this checkpoint (prefix length inclusive of anchor token).
    pub token_position: usize,
    /// Recurrent / auxiliary-state snapshot size in bytes.
    pub gdn_bytes: u64,
    /// Current residency tier of this checkpoint snapshot.
    pub tier: StorageTier,
}

#[derive(Debug, Clone)]
struct StoredAnchor {
    /// 0-based index within the owning node's `keys` slice.
    offset_in_node: usize,
    checkpoint: AnchorCheckpoint,
}

#[derive(Debug, Clone)]
struct RadixNode {
    id: NodeId,
    parent: Option<NodeId>,
    keys: Vec<PrefixKey>,
    depth_tokens: usize,
    kv_bytes: u64,
    tier: StorageTier,
    pin_count: usize,
    last_access_ms: u64,
    anchors: Vec<StoredAnchor>,
    children: BTreeMap<PrefixKey, NodeId>,
}

/// Read-only result returned by [`RadixPrefixTree::longest_prefix_keys`] and
/// [`RadixPrefixTree::longest_prefix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixLookup {
    /// Number of leading keys/tokens matching an existing cached prefix.
    pub matched_tokens: usize,
    /// Number of full/partial KV pages covered by `matched_tokens`.
    pub matched_pages: usize,
    /// Deepest node whose edge covers `matched_tokens` (`root()` when `matched_tokens == 0`).
    pub matched_node: NodeId,
    /// Deepest recurrent / auxiliary-state anchor checkpoint within the matched prefix, if any.
    pub latest_shared_anchor: Option<AnchorCheckpoint>,
}

/// Result returned by [`RadixPrefixTree::insert_keys`] and [`RadixPrefixTree::insert_or_match`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Number of leading tokens that matched an existing cached prefix.
    pub matched_tokens: usize,
    /// Number of full/partial KV pages covered by `matched_tokens`.
    pub matched_pages: usize,
    /// Deepest existing node covering the matched prefix (may be a newly split node).
    pub matched_node: NodeId,
    /// Leaf node representing the full inserted token sequence.
    pub leaf_node: NodeId,
    /// Total KV bytes reused along the matched prefix (across all tiers).
    pub reused_kv_bytes: u64,
    /// Breakdown of reused KV bytes currently in VRAM / DRAM / NVMe.
    pub reused_vram_kv_bytes: u64,
    pub reused_dram_kv_bytes: u64,
    pub reused_nvme_kv_bytes: u64,
    /// Newly allocated KV bytes for the unmatched suffix (placed in `insert_tier`).
    pub newly_allocated_kv_bytes: u64,
    /// Deepest recurrent / auxiliary-state anchor checkpoint found along the **matched** prefix, if any.
    pub latest_shared_anchor: Option<AnchorCheckpoint>,
    /// Semantic anchor token boundaries `(token_position, token_id, label)` detected in the
    /// newly inserted suffix so the caller can snapshot GDN state at those positions.
    pub detected_new_anchors: Vec<(usize, u32, String)>,
}

/// One maximal connected evictable component discovered by Union-Find.
///
/// Guaranteed to have `reclaimable_bytes > 0` and contain zero pinned nodes or ancestors of
/// pinned nodes. `node_ids` are ordered bottom-up (deepest leaves first) for safe eviction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictableComponent {
    /// Deterministic representative node ID for this connected component.
    pub root_node: NodeId,
    /// All unprotected nodes belonging to this connected component (bottom-up order).
    pub node_ids: Vec<NodeId>,
    /// Exact bytes reclaimable in `target_tier` (`kv_bytes + anchor gdn_bytes`, strictly `> 0`).
    pub reclaimable_bytes: u64,
    /// Breakdown: KV bytes in `target_tier`.
    pub reclaimable_kv_bytes: u64,
    /// Breakdown: GDN anchor bytes in `target_tier`.
    pub reclaimable_anchor_bytes: u64,
    /// Storage tier targeted by this eviction query.
    pub target_tier: StorageTier,
    /// Most recent access timestamp among nodes in this component (older components evict first).
    pub max_last_access_ms: u64,
    /// Maximum token depth reached by this component.
    pub max_depth_tokens: usize,
}

/// Summary statistics from a Union-Find connected-component eviction scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EvictionScanStats {
    pub protected_nodes: usize,
    pub zero_byte_unprotected_components_skipped: usize,
    pub evictable_components_found: usize,
    pub total_reclaimable_bytes: u64,
}

/// Standard Disjoint Set Union (Union-Find) with path compression and union by rank.
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect(), rank: vec![0; n] }
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[x] != root {
            let next = self.parent[x];
            self.parent[x] = root;
            x = next;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
    }
}

/// Compressed token-prefix Radix tree with recurrent / auxiliary-state anchor checkpoints
/// and Union-Find connected-component eviction.
#[derive(Debug, Clone)]
pub struct RadixPrefixTree {
    page_tokens: usize,
    bytes_per_page: u64,
    anchor_token_ids: BTreeMap<u32, String>,
    next_id: u64,
    nodes: BTreeMap<NodeId, RadixNode>,
}

impl RadixPrefixTree {
    /// Creates an empty Radix prefix tree.
    ///
    /// - `page_tokens`: tokens per KV page (e.g. `16`, clamped to `>= 1`).
    /// - `bytes_per_page`: physical bytes per KV page across all attention layers.
    /// - `anchor_token_ids`: map from vocabulary token ID to semantic anchor label
    ///   (e.g. `</think>`, `</tool_call>`, `</tool_output>`).
    pub fn new(page_tokens: usize, bytes_per_page: u64, anchor_token_ids: BTreeMap<u32, String>) -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            NodeId(0),
            RadixNode {
                id: NodeId(0),
                parent: None,
                keys: Vec::new(),
                depth_tokens: 0,
                kv_bytes: 0,
                tier: StorageTier::Vram,
                pin_count: 0,
                last_access_ms: 0,
                anchors: Vec::new(),
                children: BTreeMap::new(),
            },
        );
        Self { page_tokens: page_tokens.max(1), bytes_per_page, anchor_token_ids, next_id: 1, nodes }
    }

    pub fn root(&self) -> NodeId {
        NodeId(0)
    }

    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    pub fn bytes_per_page(&self) -> u64 {
        self.bytes_per_page
    }

    pub fn anchor_token_ids(&self) -> &BTreeMap<u32, String> {
        &self.anchor_token_ids
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn contains_node(&self, id: NodeId) -> bool {
        self.nodes.contains_key(&id)
    }

    pub fn node_depth_tokens(&self, id: NodeId) -> Option<usize> {
        self.nodes.get(&id).map(|n| n.depth_tokens)
    }

    pub fn node_tier(&self, id: NodeId) -> Option<StorageTier> {
        self.nodes.get(&id).map(|n| n.tier)
    }

    #[inline]
    fn pages_for(&self, token_count: usize) -> u64 {
        token_count.div_ceil(self.page_tokens) as u64
    }

    #[inline]
    fn edge_kv_bytes(&self, parent_depth: usize, node_depth: usize) -> u64 {
        self.pages_for(node_depth).saturating_sub(self.pages_for(parent_depth)).saturating_mul(self.bytes_per_page)
    }

    fn alloc_id(&mut self) -> NodeId {
        let id = NodeId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Read-only longest-prefix lookup over opaque [`PrefixKey`] sequences without mutating
    /// or splitting the tree.
    pub fn longest_prefix_keys(&self, keys: &[PrefixKey]) -> PrefixLookup {
        let mut cur = self.root();
        let mut pos = 0usize;
        let mut latest_shared_anchor: Option<AnchorCheckpoint> = None;

        while pos < keys.len() {
            let next_key = keys[pos];
            let Some(&child_id) = self.nodes[&cur].children.get(&next_key) else {
                break;
            };
            let child = &self.nodes[&child_id];
            let max_cmp = child.keys.len().min(keys.len() - pos);
            let mut common = 0usize;
            while common < max_cmp && child.keys[common] == keys[pos + common] {
                common += 1;
            }

            for a in &child.anchors {
                if a.offset_in_node < common {
                    latest_shared_anchor = Some(a.checkpoint.clone());
                }
            }
            cur = child_id;
            pos += common;
            if common < child.keys.len() {
                break;
            }
        }

        PrefixLookup {
            matched_tokens: pos,
            matched_pages: self.pages_for(pos) as usize,
            matched_node: cur,
            latest_shared_anchor,
        }
    }

    /// Read-only longest-prefix lookup over text token IDs (wrapper converting each token via
    /// [`PrefixKey::text`]).
    pub fn longest_prefix(&self, tokens: &[u32]) -> PrefixLookup {
        let keys: Vec<PrefixKey> = tokens.iter().copied().map(PrefixKey::text).collect();
        self.longest_prefix_keys(&keys)
    }

    /// Inserts `keys` into the compressed Radix tree, reusing any cached prefix and
    /// splitting an existing edge cleanly upon divergence.
    pub fn insert_keys(&mut self, keys: &[PrefixKey], now_ms: u64, insert_tier: StorageTier) -> PrefixMatch {
        let mut cur = self.root();
        let mut pos = 0usize;
        let mut reused_vram = 0u64;
        let mut reused_dram = 0u64;
        let mut reused_nvme = 0u64;
        let mut latest_shared_anchor: Option<AnchorCheckpoint> = None;

        if let Some(root) = self.nodes.get_mut(&cur) {
            root.last_access_ms = now_ms;
        }

        while pos < keys.len() {
            let next_key = keys[pos];
            let child_opt = self.nodes[&cur].children.get(&next_key).copied();
            let Some(child_id) = child_opt else {
                break;
            };

            let child_keys_len = self.nodes[&child_id].keys.len();
            let common = {
                let edge = &self.nodes[&child_id].keys;
                let max_cmp = edge.len().min(keys.len() - pos);
                let mut k = 0usize;
                while k < max_cmp && edge[k] == keys[pos + k] {
                    k += 1;
                }
                k
            };

            if common == child_keys_len {
                // Full edge match -> descend!
                let child = self.nodes.get_mut(&child_id).expect("child exists");
                child.last_access_ms = now_ms;
                match child.tier {
                    StorageTier::Vram => reused_vram += child.kv_bytes,
                    StorageTier::Dram => reused_dram += child.kv_bytes,
                    StorageTier::Nvme => reused_nvme += child.kv_bytes,
                }
                for a in &child.anchors {
                    latest_shared_anchor = Some(a.checkpoint.clone());
                }
                cur = child_id;
                pos += common;
            } else {
                // Partial edge match -> split `child_id` at `common`!
                let mid_id = self.split_edge(child_id, common, now_ms);
                let mid = self.nodes.get(&mid_id).expect("mid exists");
                match mid.tier {
                    StorageTier::Vram => reused_vram += mid.kv_bytes,
                    StorageTier::Dram => reused_dram += mid.kv_bytes,
                    StorageTier::Nvme => reused_nvme += mid.kv_bytes,
                }
                for a in &mid.anchors {
                    latest_shared_anchor = Some(a.checkpoint.clone());
                }
                cur = mid_id;
                pos += common;
                break;
            }
        }

        let matched_tokens = pos;
        let matched_node = cur;
        let mut newly_allocated_kv_bytes = 0u64;
        let mut detected_new_anchors = Vec::new();

        if pos < keys.len() {
            let suffix = keys[pos..].to_vec();
            for (rel_idx, &key) in suffix.iter().enumerate() {
                if let Some(tid) = key.as_text_token() {
                    if let Some(label) = self.anchor_token_ids.get(&tid) {
                        detected_new_anchors.push((pos + rel_idx + 1, tid, label.clone()));
                    }
                }
            }
            let parent_depth = self.nodes[&cur].depth_tokens;
            let new_depth = parent_depth + suffix.len();
            let kv_bytes = self.edge_kv_bytes(parent_depth, new_depth);
            let first_key = suffix[0];
            let new_id = self.alloc_id();
            self.nodes.insert(
                new_id,
                RadixNode {
                    id: new_id,
                    parent: Some(cur),
                    keys: suffix,
                    depth_tokens: new_depth,
                    kv_bytes,
                    tier: insert_tier,
                    pin_count: 0,
                    last_access_ms: now_ms,
                    anchors: Vec::new(),
                    children: BTreeMap::new(),
                },
            );
            self.nodes.get_mut(&cur).expect("parent exists").children.insert(first_key, new_id);
            newly_allocated_kv_bytes = kv_bytes;
            cur = new_id;
        }

        let reused_kv_bytes = reused_vram + reused_dram + reused_nvme;
        PrefixMatch {
            matched_tokens,
            matched_pages: self.pages_for(matched_tokens) as usize,
            matched_node,
            leaf_node: cur,
            reused_kv_bytes,
            reused_vram_kv_bytes: reused_vram,
            reused_dram_kv_bytes: reused_dram,
            reused_nvme_kv_bytes: reused_nvme,
            newly_allocated_kv_bytes,
            latest_shared_anchor,
            detected_new_anchors,
        }
    }

    /// Inserts text `tokens` into the compressed Radix tree, reusing any cached prefix and
    /// splitting an existing edge cleanly upon divergence (wrapper converting each token via
    /// [`PrefixKey::text`]).
    pub fn insert_or_match(&mut self, tokens: &[u32], now_ms: u64, insert_tier: StorageTier) -> PrefixMatch {
        let keys: Vec<PrefixKey> = tokens.iter().copied().map(PrefixKey::text).collect();
        self.insert_keys(&keys, now_ms, insert_tier)
    }

    /// Splits `child_id` into `[0..split_at]` (`mid_id`) and `[split_at..]` (`child_id`),
    /// preserving exact KV page-byte telescoping and migrating anchors cleanly!
    fn split_edge(&mut self, child_id: NodeId, split_at: usize, now_ms: u64) -> NodeId {
        let mid_id = self.alloc_id();
        let (parent_id, parent_depth, upper_keys, lower_len, lower_first, tier, child_last_access, anchors) = {
            let child = self.nodes.get_mut(&child_id).expect("child exists");
            let parent_id = child.parent.expect("non-root child has parent");
            let lower = child.keys.split_off(split_at);
            let upper = std::mem::replace(&mut child.keys, lower);
            let anchors = std::mem::take(&mut child.anchors);
            (
                parent_id,
                child.depth_tokens - child.keys.len() - upper.len(),
                upper,
                child.keys.len(),
                child.keys[0],
                child.tier,
                child.last_access_ms,
                anchors,
            )
        };

        let mid_depth = parent_depth + split_at;
        let child_depth = mid_depth + lower_len;
        let mid_kv = self.edge_kv_bytes(parent_depth, mid_depth);
        let child_kv = self.edge_kv_bytes(mid_depth, child_depth);

        let mut mid_anchors = Vec::new();
        let mut child_anchors = Vec::new();
        for mut a in anchors {
            if a.offset_in_node < split_at {
                mid_anchors.push(a);
            } else {
                a.offset_in_node -= split_at;
                child_anchors.push(a);
            }
        }

        let upper_first = upper_keys[0];

        let mut mid_children = BTreeMap::new();
        mid_children.insert(lower_first, child_id);

        self.nodes.insert(
            mid_id,
            RadixNode {
                id: mid_id,
                parent: Some(parent_id),
                keys: upper_keys,
                depth_tokens: mid_depth,
                kv_bytes: mid_kv,
                tier,
                pin_count: 0,
                last_access_ms: child_last_access.max(now_ms),
                anchors: mid_anchors,
                children: mid_children,
            },
        );

        {
            let child = self.nodes.get_mut(&child_id).expect("child exists");
            child.parent = Some(mid_id);
            child.kv_bytes = child_kv;
            child.anchors = child_anchors;
        }
        {
            let parent = self.nodes.get_mut(&parent_id).expect("parent exists");
            parent.children.insert(upper_first, mid_id);
        }

        mid_id
    }

    /// Attaches a recurrent / auxiliary-state checkpoint at the tail (or a specific token position along
    /// the path) of `leaf_node`. Returns `true` if successfully recorded.
    pub fn record_anchor_on_branch(&mut self, leaf_node: NodeId, checkpoint: AnchorCheckpoint) -> bool {
        let target_pos = checkpoint.token_position;
        if target_pos == 0 {
            return false;
        }
        // Walk up from `leaf_node` to find the node spanning `target_pos` (1-based inclusive).
        let mut cur = Some(leaf_node);
        while let Some(id) = cur {
            let Some(node) = self.nodes.get(&id) else {
                return false;
            };
            let start_pos = node.depth_tokens.saturating_sub(node.keys.len());
            if target_pos > start_pos && target_pos <= node.depth_tokens {
                let offset_in_node = target_pos - start_pos - 1;
                let node_mut = self.nodes.get_mut(&id).expect("node exists");
                // Replace existing anchor at same offset if re-snapshotted, else append sorted.
                node_mut.anchors.retain(|a| a.offset_in_node != offset_in_node);
                node_mut.anchors.push(StoredAnchor { offset_in_node, checkpoint });
                node_mut.anchors.sort_by_key(|a| a.offset_in_node);
                return true;
            }
            cur = node.parent;
        }
        false
    }

    /// Increments the pin count on `node_id` (protecting `node_id` and all its ancestors
    /// from eviction while pinned).
    pub fn pin_node(&mut self, node_id: NodeId) -> bool {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.pin_count = node.pin_count.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Decrements the pin count on `node_id`.
    pub fn unpin_node(&mut self, node_id: NodeId) -> bool {
        if let Some(node) = self.nodes.get_mut(&node_id) {
            node.pin_count = node.pin_count.saturating_sub(1);
            true
        } else {
            false
        }
    }

    /// Refreshes `last_access_ms` along the entire root-to-`leaf_node` path.
    pub fn touch_branch(&mut self, leaf_node: NodeId, now_ms: u64) {
        let mut cur = Some(leaf_node);
        while let Some(id) = cur {
            if let Some(node) = self.nodes.get_mut(&id) {
                node.last_access_ms = node.last_access_ms.max(now_ms);
                cur = node.parent;
            } else {
                break;
            }
        }
    }

    /// Computes the exact shared prefix length (in tokens) between two session leaf nodes
    /// for subagent co-batching affinity.
    pub fn shared_prefix_tokens(&self, leaf_a: NodeId, leaf_b: NodeId) -> usize {
        let mut ancestors_a = BTreeSet::new();
        let mut cur = Some(leaf_a);
        while let Some(id) = cur {
            ancestors_a.insert(id);
            cur = self.nodes.get(&id).and_then(|n| n.parent);
        }
        let mut cur_b = Some(leaf_b);
        while let Some(id) = cur_b {
            if ancestors_a.contains(&id) {
                return self.nodes.get(&id).map_or(0, |n| n.depth_tokens);
            }
            cur_b = self.nodes.get(&id).and_then(|n| n.parent);
        }
        0
    }

    /// Returns the total KV + GDN anchor bytes currently resident in `tier` across the entire tree.
    pub fn total_bytes_in_tier(&self, tier: StorageTier) -> (u64, u64) {
        let mut kv = 0u64;
        let mut gdn = 0u64;
        for node in self.nodes.values() {
            if node.id == self.root() {
                continue;
            }
            if node.tier == tier {
                kv += node.kv_bytes;
            }
            for a in &node.anchors {
                if a.checkpoint.tier == tier {
                    gdn += a.checkpoint.gdn_bytes;
                }
            }
        }
        (kv, gdn)
    }

    /// Computes the set of all protected nodes (`root` + every pinned node + all ancestors of
    /// pinned nodes). Protected nodes have 0 reclaimable bytes and cannot be evicted.
    fn compute_protected_closure(&self) -> BTreeSet<NodeId> {
        self.compute_protected_closure_with(&BTreeSet::new())
    }

    /// Computes the protected closure (`root` + pinned nodes + `extra_protected_leaves` + all of
    /// their ancestors up to `root`). Protected nodes have 0 reclaimable bytes and cannot be
    /// evicted or deleted.
    fn compute_protected_closure_with(&self, extra_protected_leaves: &BTreeSet<NodeId>) -> BTreeSet<NodeId> {
        let mut protected = BTreeSet::new();
        protected.insert(self.root());
        for node in self.nodes.values() {
            if node.pin_count > 0 {
                let mut cur = Some(node.id);
                while let Some(id) = cur {
                    if !protected.insert(id) {
                        break; // Ancestors already marked
                    }
                    cur = self.nodes.get(&id).and_then(|n| n.parent);
                }
            }
        }
        for &leaf in extra_protected_leaves {
            let mut cur = Some(leaf);
            while let Some(id) = cur {
                if !protected.insert(id) {
                    break;
                }
                cur = self.nodes.get(&id).and_then(|n| n.parent);
            }
        }
        protected
    }

    /// Demotes exclusively-owned unpinned nodes along `leaf_node`'s branch from `from_tier`
    /// to a colder `to_tier` (e.g. `Vram` -> `Dram` on `FinishReason::Stop`).
    ///
    /// Stops walking upward as soon as it reaches a protected (pinned/shared-by-active) node
    /// or a node that still has another child in a hotter-or-equal tier (`<= from_tier`).
    /// Returns `(kv_bytes_demoted, anchor_bytes_demoted)`.
    pub fn demote_exclusive_branch(
        &mut self,
        leaf_node: NodeId,
        from_tier: StorageTier,
        to_tier: StorageTier,
    ) -> (u64, u64) {
        if to_tier <= from_tier {
            return (0, 0);
        }
        let protected = self.compute_protected_closure();
        let mut kv_moved = 0u64;
        let mut anchor_moved = 0u64;
        let mut cur = Some(leaf_node);

        while let Some(id) = cur {
            if protected.contains(&id) {
                break;
            }
            let Some(node) = self.nodes.get(&id) else {
                break;
            };
            // Do not demote a shared internal node if another child still resides in `<= from_tier`.
            let has_hotter_sibling =
                node.children.values().any(|cid| self.nodes.get(cid).is_some_and(|c| c.tier <= from_tier));
            if has_hotter_sibling {
                break;
            }
            let parent = node.parent;
            let node_mut = self.nodes.get_mut(&id).expect("node exists");
            if node_mut.tier == from_tier {
                node_mut.tier = to_tier;
                kv_moved += node_mut.kv_bytes;
            }
            for a in &mut node_mut.anchors {
                if a.checkpoint.tier == from_tier {
                    a.checkpoint.tier = to_tier;
                    anchor_moved += a.checkpoint.gdn_bytes;
                }
            }
            cur = parent;
        }
        (kv_moved, anchor_moved)
    }

    /// Promotes every node (and its anchors) along the root-to-`leaf_node` path that is
    /// currently colder than `to_tier` up to `to_tier`. Returns `(kv_bytes_promoted, anchor_bytes_promoted)`.
    pub fn promote_branch(&mut self, leaf_node: NodeId, to_tier: StorageTier, now_ms: u64) -> (u64, u64) {
        let mut kv_moved = 0u64;
        let mut anchor_moved = 0u64;
        let mut cur = Some(leaf_node);
        while let Some(id) = cur {
            if id == self.root() {
                break;
            }
            let Some(node_mut) = self.nodes.get_mut(&id) else {
                break;
            };
            node_mut.last_access_ms = node_mut.last_access_ms.max(now_ms);
            if node_mut.tier > to_tier {
                node_mut.tier = to_tier;
                kv_moved += node_mut.kv_bytes;
            }
            for a in &mut node_mut.anchors {
                if a.checkpoint.tier > to_tier {
                    a.checkpoint.tier = to_tier;
                    anchor_moved += a.checkpoint.gdn_bytes;
                }
            }
            cur = node_mut.parent;
        }
        (kv_moved, anchor_moved)
    }

    /// **Union-Find Connected-Component Eviction Scan**.
    ///
    /// 1. Marks the root and all pinned-node ancestor paths as protected (0 reclaimable bytes).
    /// 2. Runs Disjoint Set Union across all unprotected nodes linked by parent-child edges to
    ///    partition the evictable forest into maximal connected components.
    /// 3. Computes exact `reclaimable_bytes` in `target_tier` per component and **strictly
    ///    filters out** any 0-byte component so eviction never wastes cycles on pinned or
    ///    already-demoted subtrees.
    /// 4. Orders evictable components deterministically: coldest (`max_last_access_ms ASC`),
    ///    then largest (`reclaimable_bytes DESC`), then `root_node ASC`.
    pub fn find_evictable_components(&self, target_tier: StorageTier) -> (Vec<EvictableComponent>, EvictionScanStats) {
        self.find_evictable_components_excluding(target_tier, &BTreeSet::new())
    }

    /// Like [`Self::find_evictable_components`], additionally protecting every leaf in
    /// `extra_protected_leaves` and its entire ancestor chain up to `root`.
    pub fn find_evictable_components_excluding(
        &self,
        target_tier: StorageTier,
        extra_protected_leaves: &BTreeSet<NodeId>,
    ) -> (Vec<EvictableComponent>, EvictionScanStats) {
        let protected = self.compute_protected_closure_with(extra_protected_leaves);
        let unprotected: Vec<NodeId> = self.nodes.keys().copied().filter(|id| !protected.contains(id)).collect();

        if unprotected.is_empty() {
            return (
                Vec::new(),
                EvictionScanStats {
                    protected_nodes: protected.len(),
                    zero_byte_unprotected_components_skipped: 0,
                    evictable_components_found: 0,
                    total_reclaimable_bytes: 0,
                },
            );
        }

        let id_to_idx: BTreeMap<NodeId, usize> = unprotected.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let mut dsu = DisjointSet::new(unprotected.len());

        // Union every unprotected node with its parent ONLY when both are unprotected AND
        // reside in the same storage tier, so evicting an unpinned `Vram` ancestor never
        // pulls descendant `Dram`/`Nvme` subtrees into the same deletion component.
        for (idx, &id) in unprotected.iter().enumerate() {
            let node = &self.nodes[&id];
            if let Some(parent_id) = node.parent {
                if let Some(&p_idx) = id_to_idx.get(&parent_id) {
                    if self.nodes[&parent_id].tier == node.tier {
                        dsu.union(idx, p_idx);
                    }
                }
            }
        }

        let mut groups: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        for (idx, &id) in unprotected.iter().enumerate() {
            let rep = dsu.find(idx);
            groups.entry(rep).or_default().push(id);
        }

        let mut components = Vec::new();
        let mut skipped_zero = 0usize;
        let mut total_reclaimable = 0u64;

        for mut members in groups.into_values() {
            let mut kv_bytes = 0u64;
            let mut anchor_bytes = 0u64;
            let mut max_access = 0u64;
            let mut max_depth = 0usize;
            let mut shallowest_node = members[0];
            let mut shallowest_depth = usize::MAX;

            for &nid in &members {
                let n = &self.nodes[&nid];
                if n.tier == target_tier {
                    kv_bytes += n.kv_bytes;
                }
                for a in &n.anchors {
                    if a.checkpoint.tier == target_tier {
                        anchor_bytes += a.checkpoint.gdn_bytes;
                    }
                }
                max_access = max_access.max(n.last_access_ms);
                max_depth = max_depth.max(n.depth_tokens);
                if n.depth_tokens < shallowest_depth || (n.depth_tokens == shallowest_depth && nid < shallowest_node) {
                    shallowest_depth = n.depth_tokens;
                    shallowest_node = nid;
                }
            }

            let reclaimable = kv_bytes + anchor_bytes;
            if reclaimable == 0 {
                skipped_zero += 1;
                continue;
            }

            // Order bottom-up (leaves first) so callers/evictors safely tear down children before parents.
            members.sort_by(|a, b| {
                let da = self.nodes[a].depth_tokens;
                let db = self.nodes[b].depth_tokens;
                db.cmp(&da).then_with(|| b.cmp(a))
            });

            total_reclaimable += reclaimable;
            components.push(EvictableComponent {
                root_node: shallowest_node,
                node_ids: members,
                reclaimable_bytes: reclaimable,
                reclaimable_kv_bytes: kv_bytes,
                reclaimable_anchor_bytes: anchor_bytes,
                target_tier,
                max_last_access_ms: max_access,
                max_depth_tokens: max_depth,
            });
        }

        components.sort_by(|a, b| {
            a.max_last_access_ms
                .cmp(&b.max_last_access_ms)
                .then_with(|| b.reclaimable_bytes.cmp(&a.reclaimable_bytes))
                .then_with(|| a.root_node.cmp(&b.root_node))
        });

        let stats = EvictionScanStats {
            protected_nodes: protected.len(),
            zero_byte_unprotected_components_skipped: skipped_zero,
            evictable_components_found: components.len(),
            total_reclaimable_bytes: total_reclaimable,
        };
        (components, stats)
    }

    /// Evicts every node in `component` from `component.target_tier` (rechecking protection
    /// invariants fail-closed), returning exact bytes reclaimed from `component.target_tier`.
    ///
    /// Cross-tier safety:
    /// - For `StorageTier::Vram`, if a node in `component` still has surviving colder descendants
    ///   (e.g. a `DramCold` or `NvmeSpilled` child beneath an unpinned `Vram` ancestor), the node
    ///   is demoted to `StorageTier::Dram` instead of being deleted so colder descendant subtrees
    ///   and their sessions remain intact.
    /// - For `StorageTier::Dram` and `StorageTier::Nvme`, nodes with surviving children are NEVER
    ///   silently flipped to a colder tier without an actual spill action — only leaf nodes
    ///   belonging solely to `target_tier` are deleted and counted as reclaimed.
    pub fn evict_component(&mut self, component: &EvictableComponent) -> u64 {
        self.evict_component_excluding(component, &BTreeSet::new())
    }

    /// Like [`Self::evict_component`], additionally protecting every leaf in
    /// `extra_protected_leaves` and its ancestor chain fail-closed.
    pub fn evict_component_excluding(
        &mut self,
        component: &EvictableComponent,
        extra_protected_leaves: &BTreeSet<NodeId>,
    ) -> u64 {
        let protected = self.compute_protected_closure_with(extra_protected_leaves);
        let next_colder = match component.target_tier {
            StorageTier::Vram => Some(StorageTier::Dram),
            StorageTier::Dram | StorageTier::Nvme => None,
        };
        let mut reclaimed = 0u64;
        for &nid in &component.node_ids {
            if protected.contains(&nid) {
                continue;
            }
            let Some(can_delete) = self.nodes.get(&nid).map(|n| {
                let has_other_tier_anchors = n.anchors.iter().any(|a| a.checkpoint.tier != component.target_tier);
                n.children.is_empty() && n.tier == component.target_tier && !has_other_tier_anchors
            }) else {
                continue;
            };
            if can_delete {
                let Some(node) = self.nodes.remove(&nid) else {
                    continue;
                };
                if let Some(pid) = node.parent {
                    if let Some(parent) = self.nodes.get_mut(&pid) {
                        if let Some(&first_key) = node.keys.first() {
                            if parent.children.get(&first_key) == Some(&nid) {
                                parent.children.remove(&first_key);
                            }
                        }
                    }
                }
                if node.tier == component.target_tier {
                    reclaimed += node.kv_bytes;
                }
                for a in &node.anchors {
                    if a.checkpoint.tier == component.target_tier {
                        reclaimed += a.checkpoint.gdn_bytes;
                    }
                }
            } else if let Some(demote_to) = next_colder {
                if let Some(node_mut) = self.nodes.get_mut(&nid) {
                    if node_mut.tier == component.target_tier {
                        node_mut.tier = demote_to;
                        reclaimed += node_mut.kv_bytes;
                    }
                    for a in &mut node_mut.anchors {
                        if a.checkpoint.tier == component.target_tier {
                            a.checkpoint.tier = demote_to;
                            reclaimed += a.checkpoint.gdn_bytes;
                        }
                    }
                }
            }
        }
        reclaimed
    }

    /// Prunes orphaned Radix nodes (nodes with `pin_count == 0` that are neither in `live_leaves`
    /// nor ancestors of any live leaf or pinned node) at or colder than `target_tier`, bottom-up.
    ///
    /// Returns `(removed_node_ids, reclaimed_target_tier_bytes)`. Never removes any node needed
    /// by a live session in `live_leaves`, pinned node, or hotter-tier anchor.
    pub fn prune_orphaned_nodes(
        &mut self,
        target_tier: StorageTier,
        live_leaves: &BTreeSet<NodeId>,
    ) -> (Vec<NodeId>, u64) {
        let mut protected = self.compute_protected_closure();
        for &leaf in live_leaves {
            let mut cur = Some(leaf);
            while let Some(id) = cur {
                if !protected.insert(id) {
                    break;
                }
                cur = self.nodes.get(&id).and_then(|n| n.parent);
            }
        }

        let mut candidates: Vec<(usize, NodeId)> =
            self.nodes.values().filter(|n| !protected.contains(&n.id)).map(|n| (n.depth_tokens, n.id)).collect();
        // Bottom-up order (deepest leaves first, deterministic tie-break on NodeId).
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        let mut removed_ids = Vec::new();
        let mut reclaimed = 0u64;

        for (_, nid) in candidates {
            let can_prune = self.nodes.get(&nid).is_some_and(|n| {
                n.pin_count == 0
                    && n.children.is_empty()
                    && n.tier >= target_tier
                    && !n.anchors.iter().any(|a| a.checkpoint.tier < target_tier)
            });
            if !can_prune {
                continue;
            }
            let Some(node) = self.nodes.remove(&nid) else {
                continue;
            };
            if let Some(pid) = node.parent {
                if let Some(parent) = self.nodes.get_mut(&pid) {
                    if let Some(&first_key) = node.keys.first() {
                        if parent.children.get(&first_key) == Some(&nid) {
                            parent.children.remove(&first_key);
                        }
                    }
                }
            }
            if node.tier == target_tier {
                reclaimed += node.kv_bytes;
            }
            for a in &node.anchors {
                if a.checkpoint.tier == target_tier {
                    reclaimed += a.checkpoint.gdn_bytes;
                }
            }
            removed_ids.push(nid);
        }

        (removed_ids, reclaimed)
    }

    /// Surgically evicts ONLY unpinned nodes exclusively owned by `leaf_node` (walking upward
    /// while a node has no remaining children and is not referenced by `other_live_leaves`).
    /// Preserves any shared prefix still needed by sibling cold sessions!
    pub fn evict_exclusive_branch(
        &mut self,
        leaf_node: NodeId,
        target_tier: StorageTier,
        other_live_leaves: &BTreeSet<NodeId>,
    ) -> (Vec<NodeId>, u64) {
        let mut removed_ids = Vec::new();
        let mut reclaimed = 0u64;
        let mut cur = Some(leaf_node);

        while let Some(nid) = cur {
            if nid == self.root() || other_live_leaves.contains(&nid) {
                break;
            }
            let can_remove = self.nodes.get(&nid).is_some_and(|n| n.pin_count == 0 && n.children.is_empty());
            if !can_remove {
                break;
            }
            let node = self.nodes.remove(&nid).expect("node exists");
            let parent_id = node.parent;
            if let Some(pid) = parent_id {
                if let Some(parent) = self.nodes.get_mut(&pid) {
                    if let Some(&first_key) = node.keys.first() {
                        if parent.children.get(&first_key) == Some(&nid) {
                            parent.children.remove(&first_key);
                        }
                    }
                }
            }
            if node.tier == target_tier {
                reclaimed += node.kv_bytes;
            }
            for a in &node.anchors {
                if a.checkpoint.tier == target_tier {
                    reclaimed += a.checkpoint.gdn_bytes;
                }
            }
            removed_ids.push(nid);
            cur = parent_id;
        }
        (removed_ids, reclaimed)
    }
}
