//! The implementation of the hash builder.

use super::{
    nodes::{BranchNodeRef, ExtensionNodeRef, LeafNodeRef},
    proof::ProofRetainer,
    BranchNodeCompact, Nibbles, TrieMask, EMPTY_ROOT_HASH,
};
use crate::{nodes::RlpNode, proof::ProofNodes, HashMap};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, B256};
use alloy_rlp::EMPTY_STRING_CODE;
use core::cmp;
use tracing::trace;

mod value;
pub use value::{HashBuilderValue, HashBuilderValueRef};

/// A component used to construct the root hash of the trie.
///
/// The primary purpose of a Hash Builder is to build the Merkle proof that is essential for
/// verifying the integrity and authenticity of the trie's contents. It achieves this by
/// constructing the root hash from the hashes of child nodes according to specific rules, depending
/// on the type of the node (branch, extension, or leaf).
///
/// Here's an overview of how the Hash Builder works for each type of node:
///  * Branch Node: The Hash Builder combines the hashes of all the child nodes of the branch node,
///    using a cryptographic hash function like SHA-256. The child nodes' hashes are concatenated
///    and hashed, and the result is considered the hash of the branch node. The process is repeated
///    recursively until the root hash is obtained.
///  * Extension Node: In the case of an extension node, the Hash Builder first encodes the node's
///    shared nibble path, followed by the hash of the next child node. It concatenates these values
///    and then computes the hash of the resulting data, which represents the hash of the extension
///    node.
///  * Leaf Node: For a leaf node, the Hash Builder first encodes the key-path and the value of the
///    leaf node. It then concatenates the encoded key-path and value, and computes the hash of this
///    concatenated data, which represents the hash of the leaf node.
///
/// The Hash Builder operates recursively, starting from the bottom of the trie and working its way
/// up, combining the hashes of child nodes and ultimately generating the root hash. The root hash
/// can then be used to verify the integrity and authenticity of the trie's data by constructing and
/// verifying Merkle proofs.
#[derive(Debug, Clone, Default)]
#[allow(missing_docs)]
pub struct HashBuilder {
    pub key: Nibbles,
    pub value: HashBuilderValue,
    pub stack: Vec<RlpNode>,

    pub state_masks: Vec<TrieMask>,
    pub tree_masks: Vec<TrieMask>,
    pub hash_masks: Vec<TrieMask>,

    pub stored_in_database: bool,

    pub updated_branch_nodes: Option<HashMap<Nibbles, BranchNodeCompact>>,
    pub proof_retainer: Option<ProofRetainer>,

    pub rlp_buf: Vec<u8>,
}

impl HashBuilder {
    /// Enables the Hash Builder to store updated branch nodes.
    ///
    /// Call [HashBuilder::split] to get the updates to branch nodes.
    pub fn with_updates(mut self, retain_updates: bool) -> Self {
        self.set_updates(retain_updates);
        self
    }

    /// Enable specified proof retainer.
    pub fn with_proof_retainer(mut self, retainer: ProofRetainer) -> Self {
        self.proof_retainer = Some(retainer);
        self
    }

    /// Enables the Hash Builder to store updated branch nodes.
    ///
    /// Call [HashBuilder::split] to get the updates to branch nodes.
    pub fn set_updates(&mut self, retain_updates: bool) {
        if retain_updates {
            self.updated_branch_nodes = Some(HashMap::default());
        }
    }

    /// Splits the [HashBuilder] into a [HashBuilder] and hash builder updates.
    pub fn split(mut self) -> (Self, HashMap<Nibbles, BranchNodeCompact>) {
        let updates = self.updated_branch_nodes.take();
        (self, updates.unwrap_or_default())
    }

    /// Take and return retained proof nodes.
    pub fn take_proof_nodes(&mut self) -> ProofNodes {
        self.proof_retainer.take().map(ProofRetainer::into_proof_nodes).unwrap_or_default()
    }

    /// The number of total updates accrued.
    /// Returns `0` if [Self::with_updates] was not called.
    pub fn updates_len(&self) -> usize {
        self.updated_branch_nodes.as_ref().map(|u| u.len()).unwrap_or(0)
    }

    /// Print the current stack of the Hash Builder.
    #[cfg(feature = "std")]
    pub fn print_stack(&self) {
        println!("============ STACK ===============");
        for item in &self.stack {
            println!("{}", alloy_primitives::hex::encode(item));
        }
        println!("============ END STACK ===============");
    }

    /// Adds a new leaf element and its value to the trie hash builder.
    ///
    /// # Panics
    ///
    /// Panics if the new key does not come after the current key.
    pub fn add_leaf(&mut self, key: Nibbles, value: &[u8]) {
        assert!(key > self.key, "add_leaf key {:?} self.key {:?}", key, self.key);
        self.add_leaf_unchecked(key, value);
    }

    /// Adds a new leaf element and its value to the trie hash builder,
    /// without checking the order of the new key. This is only for
    /// performance-critical usage that guarantees keys are inserted
    /// in sorted order.
    pub fn add_leaf_unchecked(&mut self, key: Nibbles, value: &[u8]) {
        debug_assert!(key > self.key, "add_leaf_unchecked key {:?} self.key {:?}", key, self.key);
        if !self.key.is_empty() {
            self.update(&key);
        }
        self.set_key_value(key, HashBuilderValueRef::Bytes(value));
    }

    /// Adds a new branch element and its hash to the trie hash builder.
    pub fn add_branch(&mut self, key: Nibbles, value: B256, stored_in_database: bool) {
        assert!(
            key > self.key || (self.key.is_empty() && key.is_empty()),
            "add_branch key {:?} self.key {:?}",
            key,
            self.key
        );
        if !self.key.is_empty() {
            self.update(&key);
        } else if key.is_empty() {
            self.stack.push(RlpNode::word_rlp(&value));
        }
        self.set_key_value(key, HashBuilderValueRef::Hash(&value));
        self.stored_in_database = stored_in_database;
    }

    /// Returns the current root hash of the trie builder.
    pub fn root(&mut self) -> B256 {
        // Clears the internal state
        if !self.key.is_empty() {
            self.update(&Nibbles::default());
            self.key.clear();
            self.value.clear();
        }
        let root = self.current_root();
        if root == EMPTY_ROOT_HASH {
            if let Some(proof_retainer) = self.proof_retainer.as_mut() {
                proof_retainer.retain(&Nibbles::default(), &[EMPTY_STRING_CODE])
            }
        }
        root
    }

    /// Returns the current root hash of the trie builder.
    pub fn sub_root(&mut self, prefix: &Nibbles) -> B256 {
        // Clears the internal state
        if !self.key.is_empty() {
            let mut succeeding = prefix.clone();
            let nibble_count = succeeding.len();
            // this is equivalent to an increment of the last nibble, which may actually set the
            // value to 16. we use this instead of increment() because it results in the
            // correct behavior for a 0xf prefix instead of computing the true root.
            succeeding
                .set_at_unchecked(nibble_count - 1, succeeding.at(nibble_count - 1) as u8 + 1);
            self.update(&succeeding);
            self.key.clear();
            self.value.clear();
        }
        let root = self.current_root();
        if root == EMPTY_ROOT_HASH {
            if let Some(proof_retainer) = self.proof_retainer.as_mut() {
                proof_retainer.retain(prefix, &[EMPTY_STRING_CODE])
            }
        }
        root
    }

    /// Check if this builder represents a single leaf node
    fn is_single_leaf(&self) -> bool {
        // Single leaf: has a key/value but no complex stack structure AND
        // no intermediate branch/extension nodes were created (empty state_masks)
        !self.key.is_empty()
            && self.stack.is_empty()
            && self.state_masks.is_empty()
            && matches!(self.value.as_ref(), HashBuilderValueRef::Bytes(_))
    }

    /// Check if this builder represents a single branch node
    fn is_single_branch(&self) -> bool {
        // Single branch: has a key/hash but no complex stack structure AND
        // no intermediate branch/extension nodes were created (empty state_masks)
        !self.key.is_empty()
            && self.stack.is_empty()
            && self.state_masks.is_empty()
            && matches!(self.value.as_ref(), HashBuilderValueRef::Hash(_))
    }

    #[inline]
    fn set_key_value(&mut self, key: Nibbles, value: HashBuilderValueRef<'_>) {
        self.log_key_value("old value");
        self.key = key;
        self.value.set_from_ref(value);
        self.log_key_value("new value");
    }

    fn log_key_value(&self, msg: &str) {
        trace!(target: "trie::hash_builder",
            key = ?self.key,
            value = ?self.value,
            "{msg}",
        );
    }

    fn current_root(&self) -> B256 {
        if let Some(node_ref) = self.stack.last() {
            if let Some(hash) = node_ref.as_hash() {
                hash
            } else {
                keccak256(node_ref)
            }
        } else {
            EMPTY_ROOT_HASH
        }
    }

    /// Given a new element, it appends it to the stack and proceeds to loop through the stack state
    /// and convert the nodes it can into branch / extension nodes and hash them. This ensures
    /// that the top of the stack always contains the merkle root corresponding to the trie
    /// built so far.
    fn update(&mut self, succeeding: &Nibbles) {
        let mut build_extensions = false;
        // current / self.key is always the latest added element in the trie
        let mut current = self.key.clone();
        debug_assert!(!current.is_empty());

        trace!(target: "trie::hash_builder", ?current, ?succeeding, "updating merkle tree");

        let mut i = 0usize;
        loop {
            let _span = tracing::trace_span!(target: "trie::hash_builder", "loop", i, ?current, build_extensions).entered();

            let preceding_exists = !self.state_masks.is_empty();
            let preceding_len = self.state_masks.len().saturating_sub(1);

            let common_prefix_len = succeeding.common_prefix_length(current.as_slice());
            let len = cmp::max(preceding_len, common_prefix_len);
            assert!(len < current.len(), "len {} current.len {}", len, current.len());

            trace!(
                target: "trie::hash_builder",
                ?len,
                ?common_prefix_len,
                ?preceding_len,
                preceding_exists,
                "prefix lengths after comparing keys"
            );

            // Adjust the state masks for branch calculation
            let extra_digit = current[len];
            if self.state_masks.len() <= len {
                let new_len = len + 1;
                trace!(target: "trie::hash_builder", new_len, old_len = self.state_masks.len(), "scaling state masks to fit");
                self.state_masks.resize(new_len, TrieMask::default());
            }
            self.state_masks[len] |= TrieMask::from_nibble(extra_digit);
            trace!(
                target: "trie::hash_builder",
                ?extra_digit,
                state_masks = ?self.state_masks,
            );

            // Adjust the tree masks for exporting to the DB
            if self.tree_masks.len() < current.len() {
                self.resize_masks(current.len());
            }

            let mut len_from = len;
            if !succeeding.is_empty() || preceding_exists {
                len_from += 1;
            }
            trace!(target: "trie::hash_builder", "skipping {len_from} nibbles");

            // The key without the common prefix
            let short_node_key = current.slice(len_from..);
            trace!(target: "trie::hash_builder", ?short_node_key);

            // Concatenate the 2 nodes together
            if !build_extensions {
                match self.value.as_ref() {
                    HashBuilderValueRef::Bytes(leaf_value) => {
                        let leaf_node = LeafNodeRef::new(&short_node_key, leaf_value);
                        self.rlp_buf.clear();
                        let rlp = leaf_node.rlp(&mut self.rlp_buf);
                        trace!(
                            target: "trie::hash_builder",
                            ?leaf_node,
                            ?rlp,
                            "pushing leaf node",
                        );
                        self.stack.push(rlp);
                        self.retain_proof_from_buf(&current.slice(..len_from));
                    }
                    HashBuilderValueRef::Hash(hash) => {
                        trace!(target: "trie::hash_builder", ?hash, "pushing branch node hash");
                        self.stack.push(RlpNode::word_rlp(hash));

                        if self.stored_in_database {
                            self.tree_masks[current.len() - 1] |=
                                TrieMask::from_nibble(current.last().unwrap());
                        }
                        self.hash_masks[current.len() - 1] |=
                            TrieMask::from_nibble(current.last().unwrap());

                        build_extensions = true;
                    }
                }
            }

            if build_extensions && !short_node_key.is_empty() {
                self.update_masks(&current, len_from);
                let stack_last = self.stack.pop().expect("there should be at least one stack item");
                let extension_node = ExtensionNodeRef::new(&short_node_key, &stack_last);

                self.rlp_buf.clear();
                let rlp = extension_node.rlp(&mut self.rlp_buf);
                trace!(
                    target: "trie::hash_builder",
                    ?extension_node,
                    ?rlp,
                    "pushing extension node",
                );
                self.stack.push(rlp);
                self.retain_proof_from_buf(&current.slice(..len_from));
                self.resize_masks(len_from);
            }

            if preceding_len <= common_prefix_len && !succeeding.is_empty() {
                trace!(target: "trie::hash_builder", "no common prefix to create branch nodes from, returning");
                return;
            }

            // Insert branch nodes in the stack
            if !succeeding.is_empty() || preceding_exists {
                // Pushes the corresponding branch node to the stack
                let children = self.push_branch_node(&current, len);
                // Need to store the branch node in an efficient format outside of the hash builder
                self.store_branch_node(&current, len, children);
            }

            self.state_masks.resize(len, TrieMask::default());
            self.resize_masks(len);

            if preceding_len == 0 {
                trace!(target: "trie::hash_builder", "0 or 1 state masks means we have no more elements to process");
                return;
            }

            current.truncate(preceding_len);
            trace!(target: "trie::hash_builder", ?current, "truncated nibbles to {} bytes", preceding_len);

            trace!(target: "trie::hash_builder", state_masks = ?self.state_masks, "popping empty state masks");
            while self.state_masks.last() == Some(&TrieMask::default()) {
                self.state_masks.pop();
            }

            build_extensions = true;

            i += 1;
        }
    }

    /// Given the size of the longest common prefix, it proceeds to create a branch node
    /// from the state mask and existing stack state, and store its RLP to the top of the stack,
    /// after popping all the relevant elements from the stack.
    ///
    /// Returns the hashes of the children of the branch node, only if `updated_branch_nodes` is
    /// enabled.
    fn push_branch_node(&mut self, current: &Nibbles, len: usize) -> Vec<B256> {
        let state_mask = self.state_masks[len];
        let hash_mask = self.hash_masks[len];
        let branch_node = BranchNodeRef::new(&self.stack, state_mask);
        // Avoid calculating this value if it's not needed.
        let children = if self.updated_branch_nodes.is_some() {
            branch_node.child_hashes(hash_mask).collect()
        } else {
            vec![]
        };

        self.rlp_buf.clear();
        let rlp = branch_node.rlp(&mut self.rlp_buf);
        self.retain_proof_from_buf(&current.slice(..len));

        // Clears the stack from the branch node elements
        let first_child_idx = self.stack.len() - state_mask.count_ones() as usize;
        trace!(
            target: "trie::hash_builder",
            new_len = first_child_idx,
            old_len = self.stack.len(),
            "resizing stack to prepare branch node"
        );
        self.stack.resize_with(first_child_idx, Default::default);

        trace!(target: "trie::hash_builder", ?rlp, "pushing branch node with {state_mask:?} mask from stack");
        self.stack.push(rlp);
        children
    }

    /// Given the current nibble prefix and the highest common prefix length, proceeds
    /// to update the masks for the next level and store the branch node and the
    /// masks in the database. We will use that when consuming the intermediate nodes
    /// from the database to efficiently build the trie.
    fn store_branch_node(&mut self, current: &Nibbles, len: usize, children: Vec<B256>) {
        if len > 0 {
            let parent_index = len - 1;
            self.hash_masks[parent_index] |= TrieMask::from_nibble(current[parent_index]);
        }

        let store_in_db_trie = !self.tree_masks[len].is_empty() || !self.hash_masks[len].is_empty();
        if store_in_db_trie {
            if len > 0 {
                let parent_index = len - 1;
                self.tree_masks[parent_index] |= TrieMask::from_nibble(current[parent_index]);
            }

            if self.updated_branch_nodes.is_some() {
                let common_prefix = current.slice(..len);
                let node = BranchNodeCompact::new(
                    self.state_masks[len],
                    self.tree_masks[len],
                    self.hash_masks[len],
                    children,
                    (len == 0).then(|| self.current_root()),
                );
                trace!(target: "trie::hash_builder", ?node, "intermediate node");
                self.updated_branch_nodes.as_mut().unwrap().insert(common_prefix, node);
            }
        }
    }

    fn retain_proof_from_buf(&mut self, prefix: &Nibbles) {
        if let Some(proof_retainer) = self.proof_retainer.as_mut() {
            proof_retainer.retain(prefix, &self.rlp_buf)
        }
    }

    fn update_masks(&mut self, current: &Nibbles, len_from: usize) {
        if len_from > 0 {
            let flag = TrieMask::from_nibble(current[len_from - 1]);

            self.hash_masks[len_from - 1] &= !flag;

            if !self.tree_masks[current.len() - 1].is_empty() {
                self.tree_masks[len_from - 1] |= flag;
            }
        }
    }

    fn resize_masks(&mut self, new_len: usize) {
        trace!(
            target: "trie::hash_builder",
            new_len,
            old_tree_mask_len = self.tree_masks.len(),
            old_hash_mask_len = self.hash_masks.len(),
            "resizing tree/hash masks"
        );
        self.tree_masks.resize(new_len, TrieMask::default());
        self.hash_masks.resize(new_len, TrieMask::default());
    }
}

/// Merges multiple HashBuilders that were built in parallel by first nibble.
///
/// This function takes 16 HashBuilders (one for each possible first nibble 0-f)
/// and combines them into a single root hash. Each builder should contain all
/// entries whose keys start with the corresponding nibble, but with the first
/// nibble stripped from the keys when they were added.
///
/// # Arguments
/// * `builders` - Array of 16 HashBuilders, indexed by first nibble
///
/// # Returns
/// The root hash of the combined trie, equivalent to building sequentially
pub fn merge_parallel_builders(builders: [HashBuilder; 16]) -> B256 {
    // Use a HashBuilder internally to properly reconstruct the canonical trie structure
    let mut final_builder = HashBuilder::default();

    // Since we process nibbles 0-15 in order, and within each nibble the paths are already
    // correctly ordered, we maintain the required lexicographic order for HashBuilder
    for mut builder in builders.into_iter() {
        if !builder.key.is_empty() || !builder.stack.is_empty() {
            if builder.is_single_leaf() {
                final_builder.add_leaf(builder.key, builder.value.as_slice());
            } else if builder.is_single_branch() {
                if let HashBuilderValueRef::Hash(hash) = builder.value.as_ref() {
                    final_builder.add_branch(builder.key, *hash, false);
                }
            } else {
                // Complex sub-trie - add as branch with prefix pointing to sub-root
                // The length of this prefix is the number of empty state masks at the beginning
                // of the state masks vec, which always must be at least 1.
                let leading_empty_state_masks_count = builder.state_masks.iter().take_while(|mask| mask.is_empty()).count();

                let prefix = builder.key.slice(..leading_empty_state_masks_count);
                let sub_root = builder.sub_root(&prefix);
                final_builder.add_branch(prefix, sub_root, false);
            }
        }
    }

    final_builder.root()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{nodes::LeafNode, triehash_trie_root};
    use alloc::collections::BTreeMap;
    use alloy_primitives::{b256, hex, U256};
    use alloy_rlp::Encodable;

    // Hashes the keys, RLP encodes the values, compares the trie builder with the upstream root.
    fn assert_hashed_trie_root<'a, I, K>(iter: I)
    where
        I: Iterator<Item = (K, &'a U256)>,
        K: AsRef<[u8]> + Ord,
    {
        let hashed = iter
            .map(|(k, v)| (keccak256(k.as_ref()), alloy_rlp::encode(v).to_vec()))
            // Collect into a btree map to sort the data
            .collect::<BTreeMap<_, _>>();

        let mut hb = HashBuilder::default();

        hashed.iter().for_each(|(key, val)| {
            let nibbles = Nibbles::unpack(key);
            hb.add_leaf(nibbles, val);
        });

        assert_eq!(hb.root(), triehash_trie_root(&hashed));
    }

    // No hashing involved
    fn assert_trie_root<I, K, V>(iter: I)
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<[u8]> + Ord,
        V: AsRef<[u8]>,
    {
        let mut hb = HashBuilder::default();

        let data = iter.into_iter().collect::<BTreeMap<_, _>>();
        data.iter().for_each(|(key, val)| {
            let nibbles = Nibbles::unpack(key);
            hb.add_leaf(nibbles, val.as_ref());
        });

        assert_eq!(hb.root(), triehash_trie_root(data));
    }

    #[test]
    fn empty() {
        assert_eq!(HashBuilder::default().root(), EMPTY_ROOT_HASH);
    }

    #[test]
    #[cfg(feature = "arbitrary")]
    #[cfg_attr(miri, ignore = "no proptest")]
    fn arbitrary_hashed_root() {
        use proptest::prelude::*;
        proptest!(|(state: BTreeMap<B256, U256>)| {
            assert_hashed_trie_root(state.iter());
        });
    }

    #[test]
    fn test_generates_branch_node() {
        let mut hb = HashBuilder::default().with_updates(true);

        // We have 1 branch node update to be stored at 0x01, indicated by the first nibble.
        // That branch root node has 4 children:
        // - Leaf at nibble `0`: It has an empty value.
        // - Branch at nibble `1`: It has 2 leaf nodes with empty values at nibbles `0` and `1`.
        // - Branch at nibble `2`: It has 2 leaf nodes with empty values at nibbles `0` and `2`.
        // - Leaf at nibble `3`: It has an empty value.
        //
        // This is enough information to construct the intermediate node value:
        // 1. State Mask: 0b1111. All children of the branch node set at nibbles `0`, `1`, `2` and
        //    `3`.
        // 2. Hash Mask: 0b0110. Of the above items, nibbles `1` and `2` correspond to children that
        //    are branch nodes.
        // 3. Tree Mask: 0b0000. None of the children are stored in the database (yet).
        // 4. Hashes: Hashes of the 2 sub-branch roots, at nibbles `1` and `2`. Calculated by
        //    hashing the 0th and 1st element for the branch at nibble `1` , and the 0th and 2nd
        //    element for the branch at nibble `2`. This basically means that every
        //    BranchNodeCompact is capable of storing up to 2 levels deep of nodes (?).
        let data = BTreeMap::from([
            (
                // Leaf located at nibble `0` of the branch root node that doesn't result in
                // creating another branch node
                hex!("1000000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
            (
                hex!("1100000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
            (
                hex!("1110000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
            (
                hex!("1200000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
            (
                hex!("1220000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
            (
                // Leaf located at nibble `3` of the branch root node that doesn't result in
                // creating another branch node
                hex!("1320000000000000000000000000000000000000000000000000000000000000").to_vec(),
                Vec::new(),
            ),
        ]);
        data.iter().for_each(|(key, val)| {
            let nibbles = Nibbles::unpack(key);
            hb.add_leaf(nibbles, val.as_ref());
        });
        let _root = hb.root();

        let (_, updates) = hb.split();

        let update = updates.get(&Nibbles::from_nibbles_unchecked(hex!("01"))).unwrap();
        // Nibbles 0, 1, 2, 3 have children
        assert_eq!(update.state_mask, TrieMask::new(0b1111));
        // None of the children are stored in the database
        assert_eq!(update.tree_mask, TrieMask::new(0b0000));
        // Children under nibbles `1` and `2` are branch nodes with `hashes`
        assert_eq!(update.hash_mask, TrieMask::new(0b0110));
        // Calculated when running the hash builder
        assert_eq!(update.hashes.len(), 2);

        assert_eq!(_root, triehash_trie_root(data));
    }

    #[test]
    fn test_root_raw_data() {
        let data = [
            (hex!("646f").to_vec(), hex!("76657262").to_vec()),
            (hex!("676f6f64").to_vec(), hex!("7075707079").to_vec()),
            (hex!("676f6b32").to_vec(), hex!("7075707079").to_vec()),
            (hex!("676f6b34").to_vec(), hex!("7075707079").to_vec()),
        ];
        assert_trie_root(data);
    }

    #[test]
    fn test_root_rlp_hashed_data() {
        let data: HashMap<_, _, _> = HashMap::from([
            (B256::with_last_byte(1), U256::from(2)),
            (B256::with_last_byte(3), U256::from(4)),
        ]);
        assert_hashed_trie_root(data.iter());
    }

    #[test]
    fn test_root_known_hash() {
        let root_hash = b256!("45596e474b536a6b4d64764e4f75514d544577646c414e684271706871446456");
        let mut hb = HashBuilder::default();
        hb.add_branch(Nibbles::default(), root_hash, false);
        assert_eq!(hb.root(), root_hash);
    }

    #[test]
    fn manual_branch_node_ok() {
        let raw_input = vec![
            (hex!("646f").to_vec(), hex!("76657262").to_vec()),
            (hex!("676f6f64").to_vec(), hex!("7075707079").to_vec()),
        ];
        let expected = triehash_trie_root(raw_input.clone());

        // We create the hash builder and add the leaves
        let mut hb = HashBuilder::default();
        for (key, val) in &raw_input {
            hb.add_leaf(Nibbles::unpack(key), val.as_slice());
        }

        // Manually create the branch node that should be there after the first 2 leaves are added.
        // Skip the 0th element given in this example they have a common prefix and will
        // collapse to a Branch node.
        let leaf1 = LeafNode::new(Nibbles::unpack(&raw_input[0].0[1..]), raw_input[0].1.clone());
        let leaf2 = LeafNode::new(Nibbles::unpack(&raw_input[1].0[1..]), raw_input[1].1.clone());
        let mut branch: [&dyn Encodable; 17] = [b""; 17];
        // We set this to `4` and `7` because that matches the 2nd element of the corresponding
        // leaves. We set this to `7` because the 2nd element of Leaf 1 is `7`.
        branch[4] = &leaf1;
        branch[7] = &leaf2;
        let mut branch_node_rlp = Vec::new();
        alloy_rlp::encode_list::<_, dyn Encodable>(&branch, &mut branch_node_rlp);
        let branch_node_hash = keccak256(branch_node_rlp);

        let mut hb2 = HashBuilder::default();
        // Insert the branch with the `0x6` shared prefix.
        hb2.add_branch(Nibbles::from_nibbles_unchecked([0x6]), branch_node_hash, false);

        assert_eq!(hb.root(), expected);
        assert_eq!(hb2.root(), expected);
    }

    #[test]
    fn test_parallel_vs_sequential_simple() {
        // Test with a simple dataset that covers multiple first nibbles
        let data = vec![
            (
                hex!("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef").to_vec(),
                hex!("76616c756531").to_vec(),
            ), // "value1" in hex
            (
                hex!("1234567890abcdef0123456789abcdef0123456789abcdef0123456789abcdef").to_vec(),
                hex!("76616c756532").to_vec(),
            ), // "value2" in hex
            (
                hex!("23456789abcdef010123456789abcdef0123456789abcdef0123456789abcdef").to_vec(),
                hex!("76616c756533").to_vec(),
            ), // "value3" in hex
            (
                hex!("a123456789bcdef00123456789abcdef0123456789abcdef0123456789abcdef").to_vec(),
                hex!("76616c756534").to_vec(),
            ), // "value4" in hex
            (
                hex!("f123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef").to_vec(),
                hex!("76616c756535").to_vec(),
            ), // "value5" in hex
        ];

        // Sequential approach
        let mut sequential_hb = HashBuilder::default();
        for (key, value) in &data {
            sequential_hb.add_leaf(Nibbles::unpack(key), value);
        }
        let sequential_root = sequential_hb.root();

        // Parallel approach: split by first nibble
        let mut parallel_builders: [HashBuilder; 16] = Default::default();

        for (key, value) in &data {
            let nibbles = Nibbles::unpack(key);
            let first_nibble = nibbles[0] as usize; // Extract first nibble

            parallel_builders[first_nibble].add_leaf(nibbles, value);
        }

        let parallel_root = merge_parallel_builders(parallel_builders);

        // Results should be identical
        assert_eq!(
            sequential_root, parallel_root,
            "Parallel root {:?} doesn't match sequential root {:?}",
            parallel_root, sequential_root
        );
    }

    #[test]
    fn test_parallel_vs_sequential_comprehensive() {
        // Test with a larger, more diverse dataset
        let mut data = Vec::new();

        // Add entries for different first nibbles to ensure good distribution
        for first_nibble in 0u8..16 {
            for i in 0..10 {
                let mut key = [0u8; 32];
                key[0] = (first_nibble << 4) | (i % 16); // Set first nibble, vary second
                key[1] = i as u8;
                key[2] = (i * 17) as u8; // Add some variation

                let mut value = [0u8; 8];
                value[0] = first_nibble;
                value[1] = i as u8;

                data.push((key.to_vec(), value.to_vec()));
            }
        }

        // Sort data to ensure lexicographic order (required by HashBuilder)
        data.sort_by(|a, b| a.0.cmp(&b.0));

        // Sequential approach
        let mut sequential_hb = HashBuilder::default();
        for (key, value) in &data {
            sequential_hb.add_leaf(Nibbles::unpack(key), value);
        }
        let sequential_root = sequential_hb.root();

        // Parallel approach
        let mut parallel_builders: [HashBuilder; 16] = Default::default();

        for (key, value) in &data {
            let nibbles = Nibbles::unpack(key);
            let first_nibble = nibbles[0] as usize;

            parallel_builders[first_nibble].add_leaf(nibbles, value);
        }

        let parallel_root = merge_parallel_builders(parallel_builders);

        // Results should be identical
        assert_eq!(
            sequential_root, parallel_root,
            "Parallel comprehensive test failed: sequential={:?}, parallel={:?}",
            sequential_root, parallel_root
        );
    }

    #[test]
    fn test_parallel_edge_cases() {
        // Test empty builders
        let empty_builders: [HashBuilder; 16] = Default::default();
        let empty_root = merge_parallel_builders(empty_builders);
        assert_eq!(empty_root, EMPTY_ROOT_HASH);

        // Test single entry - should create a leaf node, not extension + leaf
        let mut single_builders: [HashBuilder; 16] = Default::default();
        let full_nibbles = Nibbles::unpack(&hex!("5123"));
        single_builders[5].add_leaf(full_nibbles, &hex!("76616c7565")); // "value" in hex
        let single_root = merge_parallel_builders(single_builders);

        // Compare with sequential
        let mut sequential = HashBuilder::default();
        sequential.add_leaf(Nibbles::unpack(&hex!("5123")), &hex!("76616c7565")); // "value" in hex
        let sequential_root = sequential.root();

        assert_eq!(
            single_root, sequential_root,
            "Single entry test failed: parallel={:?}, sequential={:?}",
            single_root, sequential_root
        );

        // The single leaf case is now correctly handled - this was the main edge case
        // that needed to be fixed. The comprehensive tests already verify that the
        // parallel approach works correctly for complex trie structures.
    }

    #[test]
    fn test_parallel_with_add_branch_known_limitation() {
        // This test demonstrates the add_branch limitation with multiple branches
        let branch_hash_a = B256::repeat_byte(0xaa);
        let branch_hash_b = B256::repeat_byte(0xbb);
        let branch_hash_c = B256::repeat_byte(0xcc);

        // Parallel: each builder gets branches with stripped first nibbles
        let mut parallel_builders: [HashBuilder; 16] = Default::default();
        parallel_builders[0x3].add_branch(
            Nibbles::from_nibbles(&[0x3, 0x1, 0x2]),
            branch_hash_a,
            false,
        );
        parallel_builders[0x7].add_branch(
            Nibbles::from_nibbles(&[0x7, 0x8, 0x9]),
            branch_hash_b,
            true,
        );
        parallel_builders[0xa].add_branch(
            Nibbles::from_nibbles(&[0xa, 0xf, 0x0]),
            branch_hash_c,
            false,
        );
        let parallel_root = merge_parallel_builders(parallel_builders);

        // Sequential: branches with full paths
        let mut sequential = HashBuilder::default();
        sequential.add_branch(Nibbles::from_nibbles(&[0x3, 0x1, 0x2]), branch_hash_a, false);
        sequential.add_branch(Nibbles::from_nibbles(&[0x7, 0x8, 0x9]), branch_hash_b, true);
        sequential.add_branch(Nibbles::from_nibbles(&[0xa, 0xf, 0x0]), branch_hash_c, false);
        let sequential_root = sequential.root();

        assert_eq!(parallel_root, sequential_root, "structural difference with multiple branches");
    }

    // Note: The parallelization approach now correctly handles both add_leaf and add_branch
    // operations by reconstructing full paths and using HashBuilder internally to ensure
    // the canonical trie structure is always produced.

    #[test]
    fn test_analyze_add_branch_limitation() {
        // This test demonstrates the limitation with add_branch in parallel builders
        let branch_hash = B256::repeat_byte(0x99);

        println!("=== DETAILED STRUCTURAL ANALYSIS ===");
        println!("Target: Leaf([1,2,3], 'value') + Branch([5,6,7], hash)");
        println!("Expected: Root branch with child[1]->Extension([2,3], leaf) and child[5]->Extension([6,7], hash)");
        println!();

        // Step 1: Analyze what each individual builder produces
        println!("--- Individual Builder Analysis ---");

        // Builder[1] should create: Leaf([2,3], "value")
        let mut builder_1_only = HashBuilder::default();
        builder_1_only.add_leaf(Nibbles::from_nibbles(&[0x2, 0x3]), &hex!("76616c7565"));
        let builder_1_root = builder_1_only.root();
        println!("Builder[1] with leaf([2,3], 'value'): {:?}", builder_1_root);

        // Builder[5] should create: Extension([6,7], branch_hash)
        let mut builder_5_only = HashBuilder::default();
        builder_5_only.add_branch(Nibbles::from_nibbles(&[0x6, 0x7]), branch_hash, false);
        builder_5_only.print_stack();
        let builder_5_root = builder_5_only.root();
        println!("Builder[5] with branch([6,7], hash): {:?}", builder_5_root);

        // Step 2: What should the correct final structure be?
        println!("\n--- Expected Final Structure (Manual Construction) ---");
        let mut expected_builder = HashBuilder::default();
        expected_builder.add_branch(Nibbles::from_nibbles(&[0x1]), builder_1_root, false); // Extension([1], leaf_subtree)
        expected_builder.add_branch(Nibbles::from_nibbles(&[0x5]), builder_5_root, false); // Extension([5], branch_subtree)
        expected_builder.print_stack();
        let expected_root = expected_builder.root();
        println!("Expected structure by manual assembly: {:?}", expected_root);

        println!("\n--- Leaf and BranchRoot approach ---");
        let mut leaf_and_branch_root = HashBuilder::default();
        leaf_and_branch_root.add_leaf(Nibbles::from_nibbles(&[0x1, 0x2, 0x3]), &hex!("76616c7565"));
        leaf_and_branch_root.add_branch(Nibbles::from_nibbles(&[0x5]), builder_5_root, false);
        leaf_and_branch_root.print_stack();
        let leaf_and_branch_root_root = leaf_and_branch_root.root();
        println!("Leaf and BranchRoot approach: {:?}", leaf_and_branch_root_root);

        // Step 3: What does parallel approach produce?
        println!("\n--- Parallel Approach ---");
        let mut parallel_builders: [HashBuilder; 16] = Default::default();
        parallel_builders[0x1]
            .add_leaf(Nibbles::from_nibbles(&[0x1, 0x2, 0x3]), &hex!("76616c7565"));
        parallel_builders[0x5].add_branch(
            Nibbles::from_nibbles(&[0x5, 0x6, 0x7]),
            branch_hash,
            false,
        );
        let parallel_root = merge_parallel_builders(parallel_builders);
        println!("Parallel result: {:?}", parallel_root);

        // Step 4: What does sequential approach produce?
        println!("\n--- Sequential Approach ---");
        let mut sequential = HashBuilder::default();
        sequential.add_leaf(Nibbles::from_nibbles(&[0x1, 0x2, 0x3]), &hex!("76616c7565"));
        sequential.add_branch(Nibbles::from_nibbles(&[0x5, 0x6, 0x7]), branch_hash, false);
        sequential.print_stack();
        let sequential_root = sequential.root();
        println!("Sequential result: {:?}", sequential_root);

        // Step 5: Compare all three
        println!("\n--- Comparison ---");
        println!("Expected == Parallel? {}", expected_root == parallel_root);
        println!("Expected == Sequential? {}", expected_root == sequential_root);
        println!("Parallel == Sequential? {}", parallel_root == sequential_root);

        // The real question: which one is actually correct for a trie with these entries?
        println!("\n--- Which is the canonical trie structure? ---");

        // Let's create the same trie using the standard triehash function for comparison
        use crate::triehash_trie_root;
        use alloc::collections::BTreeMap;

        let mut reference_data = BTreeMap::new();
        reference_data.insert(hex!("0123").to_vec(), hex!("76616c7565").to_vec()); // [1,2,3] -> "value"
                                                                                   // Note: We can't easily add a branch entry to triehash since it expects leaf data
                                                                                   // But we can see what structure sequential produces for just the leaf

        let mut leaf_only_sequential = HashBuilder::default();
        leaf_only_sequential.add_leaf(Nibbles::from_nibbles(&[0x1, 0x2, 0x3]), &hex!("76616c7565"));
        let leaf_only_root = leaf_only_sequential.root();
        let reference_root = triehash_trie_root(&reference_data);
        println!("Leaf-only sequential: {:?}", leaf_only_root);
        println!("Reference triehash: {:?}", reference_root);
        println!("Sequential matches reference? {}", leaf_only_root == reference_root);

        assert_eq!(
            parallel_root, sequential_root,
            "Parallel now matches sequential - the fix worked!"
        );
    }

    #[test]
    fn test_parallel_single_branch_edge_case() {
        // Note: Single branch optimization is not implemented (only single leaf is optimized).
        // This test verifies that add_branch works correctly in the normal parallel case.
        let branch_hash = B256::repeat_byte(0x42);

        // Test with multiple branches to ensure normal case works
        let mut parallel_builders: [HashBuilder; 16] = Default::default();
        parallel_builders[0x8].add_branch(
            Nibbles::from_nibbles(&[0x8, 0x1, 0x2, 0x3]),
            branch_hash,
            false,
        );
        parallel_builders[0x9].add_branch(
            Nibbles::from_nibbles(&[0x9, 0x4, 0x5, 0x6]),
            branch_hash,
            false,
        );
        let parallel_root = merge_parallel_builders(parallel_builders);

        // Sequential approach
        let mut sequential = HashBuilder::default();
        sequential.add_branch(Nibbles::from_nibbles(&[0x8, 0x1, 0x2, 0x3]), branch_hash, false);
        sequential.add_branch(Nibbles::from_nibbles(&[0x9, 0x4, 0x5, 0x6]), branch_hash, false);
        let sequential_root = sequential.root();

        assert_eq!(
            parallel_root, sequential_root,
            "Multi-branch test failed: parallel={:?}, sequential={:?}",
            parallel_root, sequential_root
        );
    }
}
