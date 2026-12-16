//! Probabilistic occupancy octree with log-odds nodes and its `.bt` binary file format.

use crate::Error;

/// Depth of the tree: leaves are at this depth.
pub const TREE_DEPTH: u8 = 16;
const TREE_MAX_VAL: u16 = 32768;
const NO_NODE: u32 = u32::MAX;
const BINARY_FILE_HEADER: &str = "# Octomap OcTree binary file";

/// Index of a node in an [`OcTree`].
pub type NodeId = u32;

/// Discrete address of a cell at the leaf level, one value per axis.
pub type OcTreeKey = [u16; 3];

/// Log-odds of the probability `p`.
#[must_use]
pub fn logodds(p: f64) -> f32 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log-odds are stored in single precision"
    )]
    let l = (p / (1.0 - p)).ln() as f32;
    l
}

/// Probability of the log-odds `l`.
#[must_use]
pub fn probability(l: f64) -> f64 {
    1.0 - 1.0 / (1.0 + l.exp())
}

#[derive(Clone, Debug)]
struct Node {
    log_odds: f32,
    children: [NodeId; 8],
}

impl Node {
    const fn new(log_odds: f32) -> Self {
        Self {
            log_odds,
            children: [NO_NODE; 8],
        }
    }
}

/// Node visited by [`OcTree::nodes`].
#[derive(Clone, Copy, Debug)]
pub struct NodeRef {
    /// The node.
    pub id: NodeId,
    /// Key of the node centre.
    pub key: OcTreeKey,
    /// Depth of the node, 0 at the root.
    pub depth: u8,
}

/// Occupancy octree: each node holds the log-odds of its cell being occupied; an inner
/// node holds the maximum of its children. Nodes live in an arena; pruned nodes are reused
/// by later insertions, so repeated updates do not grow it.
#[derive(Clone, Debug)]
pub struct OcTree {
    resolution: f64,
    resolution_factor: f64,
    size_lookup: [f64; TREE_DEPTH as usize + 1],
    nodes: Vec<Node>,
    free: Vec<NodeId>,
    root: NodeId,
    tree_size: usize,
    occ_prob_thres_log: f32,
    prob_hit_log: f32,
    prob_miss_log: f32,
    clamping_thres_min: f32,
    clamping_thres_max: f32,
}

impl OcTree {
    /// Empty tree with leaf size `resolution`.
    #[must_use]
    pub fn new(resolution: f64) -> Self {
        let mut tree = Self {
            resolution: 0.0,
            resolution_factor: 0.0,
            size_lookup: [0.0; TREE_DEPTH as usize + 1],
            nodes: Vec::new(),
            free: Vec::new(),
            root: NO_NODE,
            tree_size: 0,
            occ_prob_thres_log: logodds(0.5),
            prob_hit_log: logodds(0.7),
            prob_miss_log: logodds(0.4),
            clamping_thres_min: logodds(0.1192),
            clamping_thres_max: logodds(0.971),
        };
        tree.set_resolution(resolution);
        tree
    }

    fn set_resolution(&mut self, resolution: f64) {
        self.resolution = resolution;
        self.resolution_factor = 1.0 / resolution;
        for (i, size) in self.size_lookup.iter_mut().enumerate() {
            *size = resolution * f64::from(1_u32 << (TREE_DEPTH as usize - i));
        }
    }

    /// Leaf size.
    #[must_use]
    pub const fn resolution(&self) -> f64 {
        self.resolution
    }

    /// Edge length of a node at `depth`.
    #[must_use]
    pub fn node_size(&self, depth: u8) -> f64 {
        self.size_lookup[usize::from(depth)]
    }

    /// Number of nodes.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.tree_size
    }

    /// Root node, `None` for an empty tree.
    #[must_use]
    pub const fn root(&self) -> Option<NodeId> {
        if self.root == NO_NODE {
            None
        } else {
            Some(self.root)
        }
    }

    /// Log-odds of `node`.
    #[must_use]
    pub fn log_odds(&self, node: NodeId) -> f32 {
        self.nodes[node as usize].log_odds
    }

    /// Occupancy probability of `node`.
    #[must_use]
    pub fn occupancy(&self, node: NodeId) -> f64 {
        probability(f64::from(self.log_odds(node)))
    }

    /// Child `i` of `node`, if it exists.
    #[must_use]
    pub fn child(&self, node: NodeId, i: usize) -> Option<NodeId> {
        let c = self.nodes[node as usize].children[i];
        (c != NO_NODE).then_some(c)
    }

    /// Whether `node` has at least one child.
    #[must_use]
    pub fn has_children(&self, node: NodeId) -> bool {
        self.nodes[node as usize]
            .children
            .iter()
            .any(|&c| c != NO_NODE)
    }

    /// Occupancy probability from which a node counts as occupied.
    #[must_use]
    pub fn occupancy_thres(&self) -> f64 {
        probability(f64::from(self.occ_prob_thres_log))
    }

    /// Whether `node` counts as occupied.
    #[must_use]
    pub fn is_node_occupied(&self, node: NodeId) -> bool {
        self.log_odds(node) >= self.occ_prob_thres_log
    }

    /// Key of the leaf containing `coordinate`, `None` outside the tree.
    #[must_use]
    pub fn coord_to_key_checked(&self, coordinate: f64) -> Option<u16> {
        let scaled = (self.resolution_factor * coordinate).floor() + f64::from(TREE_MAX_VAL);
        if (0.0..2.0 * f64::from(TREE_MAX_VAL)).contains(&scaled) {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "an integer in [0, 65536)"
            )]
            let key = scaled as u16;
            Some(key)
        } else {
            None
        }
    }

    /// Centre coordinate of the node with key `key` at `depth`.
    #[must_use]
    pub fn key_to_coord(&self, key: u16, depth: u8) -> f64 {
        let offset = f64::from(key) - f64::from(TREE_MAX_VAL);
        match depth {
            0 => 0.0,
            TREE_DEPTH => (offset + 0.5) * self.resolution,
            _ => {
                ((offset / f64::from(1_u32 << (TREE_DEPTH - depth))).floor() + 0.5)
                    * self.node_size(depth)
            }
        }
    }

    /// Centre of the node with key `key` at `depth`, in single precision.
    #[must_use]
    pub fn coordinate(&self, key: OcTreeKey, depth: u8) -> [f32; 3] {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "node centres are single precision points"
        )]
        key.map(|k| self.key_to_coord(k, depth) as f32)
    }

    /// Visits all nodes down to `max_depth` in depth-first order, children in index
    /// order.
    #[must_use]
    pub fn nodes(&self, max_depth: u8) -> Vec<NodeRef> {
        let mut out = Vec::new();
        let Some(root) = self.root() else {
            return out;
        };
        let mut stack = vec![NodeRef {
            id: root,
            key: [TREE_MAX_VAL; 3],
            depth: 0,
        }];
        while let Some(top) = stack.pop() {
            out.push(top);
            if top.depth == max_depth {
                continue;
            }
            let depth = top.depth + 1;
            let offset = TREE_MAX_VAL.checked_shr(u32::from(depth)).unwrap_or(0);
            for i in (0..8).rev() {
                if let Some(id) = self.child(top.id, i) {
                    stack.push(NodeRef {
                        id,
                        key: compute_child_key(i, offset, top.key),
                        depth,
                    });
                }
            }
        }
        out
    }

    fn push_node(&mut self, log_odds: f32) -> NodeId {
        self.tree_size += 1;
        if let Some(id) = self.free.pop() {
            self.nodes[id as usize] = Node::new(log_odds);
            return id;
        }
        self.nodes.push(Node::new(log_odds));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "the arena stays far below 2^32 nodes"
        )]
        let id = (self.nodes.len() - 1) as NodeId;
        id
    }

    fn create_node_child(&mut self, node: NodeId, i: usize, log_odds: f32) -> NodeId {
        let child = self.push_node(log_odds);
        self.nodes[node as usize].children[i] = child;
        child
    }

    fn expand_node(&mut self, node: NodeId) {
        let value = self.log_odds(node);
        for i in 0..8 {
            self.create_node_child(node, i, value);
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "only children of exactly equal value collapse"
    )]
    fn prune_node(&mut self, node: NodeId) -> bool {
        let children = self.nodes[node as usize].children;
        if children[0] == NO_NODE || self.has_children(children[0]) {
            return false;
        }
        let value = self.log_odds(children[0]);
        if children[1..]
            .iter()
            .any(|&c| c == NO_NODE || self.has_children(c) || self.log_odds(c) != value)
        {
            return false;
        }
        let n = &mut self.nodes[node as usize];
        n.log_odds = value;
        n.children = [NO_NODE; 8];
        self.free.extend(children);
        self.tree_size -= 8;
        true
    }

    fn max_child_log_odds(&self, node: NodeId) -> f32 {
        self.nodes[node as usize]
            .children
            .iter()
            .filter(|&&c| c != NO_NODE)
            .fold(-f32::MAX, |max, &c| max.max(self.log_odds(c)))
    }

    /// Adds a hit (`occupied`) or a miss to the leaf at `(x, y, z)`; `None` outside the
    /// tree. With `lazy_eval` the inner nodes are left stale until
    /// [`OcTree::update_inner_occupancy`].
    pub fn update_node(
        &mut self,
        x: f64,
        y: f64,
        z: f64,
        occupied: bool,
        lazy_eval: bool,
    ) -> Option<NodeId> {
        let key = [
            self.coord_to_key_checked(x)?,
            self.coord_to_key_checked(y)?,
            self.coord_to_key_checked(z)?,
        ];
        let update = if occupied {
            self.prob_hit_log
        } else {
            self.prob_miss_log
        };
        if let Some(leaf) = self.search(key) {
            let l = self.log_odds(leaf);
            if (update >= 0.0 && l >= self.clamping_thres_max)
                || (update <= 0.0 && l <= self.clamping_thres_min)
            {
                return Some(leaf);
            }
        }
        let created_root = self.root == NO_NODE;
        if created_root {
            self.root = self.push_node(0.0);
        }
        Some(self.update_node_recurs(self.root, created_root, key, 0, update, lazy_eval))
    }

    fn search(&self, key: OcTreeKey) -> Option<NodeId> {
        let mut node = self.root()?;
        for i in (0..TREE_DEPTH).rev() {
            match self.child(node, compute_child_idx(key, i)) {
                Some(c) => node = c,
                None => return (!self.has_children(node)).then_some(node),
            }
        }
        Some(node)
    }

    fn update_node_recurs(
        &mut self,
        node: NodeId,
        node_just_created: bool,
        key: OcTreeKey,
        depth: u8,
        update: f32,
        lazy_eval: bool,
    ) -> NodeId {
        if depth == TREE_DEPTH {
            let n = &mut self.nodes[node as usize];
            n.log_odds += update;
            n.log_odds = n
                .log_odds
                .max(self.clamping_thres_min)
                .min(self.clamping_thres_max);
            return node;
        }
        let pos = compute_child_idx(key, TREE_DEPTH - 1 - depth);
        let mut created = false;
        if self.child(node, pos).is_none() {
            if !self.has_children(node) && !node_just_created {
                self.expand_node(node);
            } else {
                self.create_node_child(node, pos, 0.0);
                created = true;
            }
        }
        let child = self.nodes[node as usize].children[pos];
        let leaf = self.update_node_recurs(child, created, key, depth + 1, update, lazy_eval);
        if lazy_eval {
            return leaf;
        }
        if self.prune_node(node) {
            node
        } else {
            self.nodes[node as usize].log_odds = self.max_child_log_odds(node);
            leaf
        }
    }

    /// Sets each inner node to the maximum log-odds of its children.
    pub fn update_inner_occupancy(&mut self) {
        if let Some(root) = self.root() {
            self.update_inner_occupancy_recurs(root);
        }
    }

    fn update_inner_occupancy_recurs(&mut self, node: NodeId) {
        if !self.has_children(node) {
            return;
        }
        for c in self.nodes[node as usize].children {
            if c != NO_NODE {
                self.update_inner_occupancy_recurs(c);
            }
        }
        self.nodes[node as usize].log_odds = self.max_child_log_odds(node);
    }

    /// Merges each group of eight equal leaves into their parent, bottom up.
    pub fn prune(&mut self) {
        let Some(root) = self.root() else {
            return;
        };
        for depth in (1..TREE_DEPTH).rev() {
            if self.prune_recurs(root, 0, depth) == 0 {
                break;
            }
        }
    }

    fn prune_recurs(&mut self, node: NodeId, depth: u8, max_depth: u8) -> usize {
        if depth < max_depth {
            self.nodes[node as usize]
                .children
                .into_iter()
                .filter(|&c| c != NO_NODE)
                .map(|c| self.prune_recurs(c, depth + 1, max_depth))
                .sum()
        } else {
            usize::from(self.prune_node(node))
        }
    }

    /// Clamps every node to the extreme log-odds on its side of the occupancy threshold.
    pub fn to_max_likelihood(&mut self) {
        let Some(root) = self.root() else {
            return;
        };
        for depth in (1..=TREE_DEPTH).rev() {
            self.max_likelihood_recurs(root, 0, depth);
        }
        self.node_to_max_likelihood(root);
    }

    fn max_likelihood_recurs(&mut self, node: NodeId, depth: u8, max_depth: u8) {
        if depth < max_depth {
            for c in self.nodes[node as usize].children {
                if c != NO_NODE {
                    self.max_likelihood_recurs(c, depth + 1, max_depth);
                }
            }
        } else {
            self.node_to_max_likelihood(node);
        }
    }

    fn node_to_max_likelihood(&mut self, node: NodeId) {
        self.nodes[node as usize].log_odds = if self.is_node_occupied(node) {
            self.clamping_thres_max
        } else {
            self.clamping_thres_min
        };
    }

    /// Reads a tree from the contents of a `.bt` file.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if the header or the data are malformed.
    pub fn read_binary(bytes: &[u8]) -> Result<Self, Error> {
        let first_line_end = bytes
            .iter()
            .position(|&b| b == b'\n')
            .map_or(bytes.len(), |i| i + 1);
        let (size, res, data) = if bytes.starts_with(BINARY_FILE_HEADER.as_bytes()) {
            read_header(&bytes[first_line_end..])?
        } else {
            read_legacy_header(bytes)?
        };
        let mut tree = Self::new(res);
        let mut reader = data;
        if size > 0 {
            tree.root = tree.push_node(0.0);
            tree.read_binary_node(&mut reader, tree.root, 0)?;
        }
        if tree.size() != size {
            return Err(Error::InvalidArgument("Tree size mismatch"));
        }
        Ok(tree)
    }

    fn read_binary_node(&mut self, s: &mut &[u8], node: NodeId, depth: u8) -> Result<(), Error> {
        let [lo, hi, ..] = **s else {
            return Err(Error::InvalidArgument("Octree binary data is truncated"));
        };
        *s = &s[2..];
        if depth == TREE_DEPTH {
            return Err(Error::InvalidArgument(
                "Octree binary data is deeper than the tree",
            ));
        }
        self.nodes[node as usize].log_odds = self.clamping_thres_max;
        let bits = u16::from(lo) | (u16::from(hi) << 8);
        for i in 0..8 {
            let value = match (bits >> (2 * i)) & 3 {
                1 => self.clamping_thres_min,
                2 => self.clamping_thres_max,
                3 => -200.0,
                _ => continue,
            };
            self.create_node_child(node, i, value);
        }
        for c in self.nodes[node as usize].children {
            if c != NO_NODE && (self.log_odds(c) + 200.0).abs() < 1e-3 {
                self.read_binary_node(s, c, depth + 1)?;
                self.nodes[c as usize].log_odds = self.max_child_log_odds(c);
            }
        }
        Ok(())
    }

    /// Converts the tree to maximum likelihood, prunes it, and returns it in the `.bt`
    /// file format.
    pub fn write_binary(&mut self) -> Vec<u8> {
        self.to_max_likelihood();
        self.prune();
        self.write_binary_const()
    }

    /// The tree as it is in the `.bt` file format; inner nodes and leaves below the
    /// occupancy threshold are written as free.
    #[must_use]
    pub fn write_binary_const(&self) -> Vec<u8> {
        let mut out = format!(
            "{BINARY_FILE_HEADER}\n# (feel free to add / change comments, but leave the first \
             line as it is!)\n#\nid OcTree\nsize {}\nres {}\ndata\n",
            self.size(),
            format_g6(self.resolution)
        )
        .into_bytes();
        if let Some(root) = self.root() {
            self.write_binary_node(&mut out, root);
        }
        out
    }

    fn write_binary_node(&self, out: &mut Vec<u8>, node: NodeId) {
        let mut bits = 0_u16;
        for i in 0..8 {
            if let Some(c) = self.child(node, i) {
                let code = if self.has_children(c) {
                    3
                } else if self.is_node_occupied(c) {
                    2
                } else {
                    1
                };
                bits |= code << (2 * i);
            }
        }
        out.extend_from_slice(&bits.to_le_bytes());
        for i in 0..8 {
            if let Some(c) = self.child(node, i)
                && self.has_children(c)
            {
                self.write_binary_node(out, c);
            }
        }
    }
}

/// Key of child `pos` of the node with key `parent` whose children are `offset` keys
/// from its centre.
#[must_use]
pub const fn compute_child_key(pos: usize, offset: u16, parent: OcTreeKey) -> OcTreeKey {
    let down = offset + if offset == 0 { 1 } else { 0 };
    let mut key = parent;
    let mut axis = 0;
    while axis < 3 {
        key[axis] = if pos & (1 << axis) == 0 {
            parent[axis].wrapping_sub(down)
        } else {
            parent[axis].wrapping_add(offset)
        };
        axis += 1;
    }
    key
}

/// Index of the child containing `key` below the node at tree level `level`, counted
/// from the leaves.
#[must_use]
pub const fn compute_child_idx(key: OcTreeKey, level: u8) -> usize {
    let mut pos = 0;
    let mut axis = 0;
    while axis < 3 {
        if key[axis] & (1 << level) != 0 {
            pos += 1 << axis;
        }
        axis += 1;
    }
    pos
}

fn read_header(s: &[u8]) -> Result<(usize, f64, &[u8]), Error> {
    const BAD: Error = Error::InvalidArgument("Error reading OcTree header");
    let mut pos = 0;
    let skip_line = |pos: &mut usize| {
        while *pos < s.len() {
            *pos += 1;
            if s[*pos - 1] == b'\n' {
                break;
            }
        }
    };
    let token = |pos: &mut usize| -> Option<&str> {
        while *pos < s.len() && s[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        let start = *pos;
        while *pos < s.len() && !s[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        (start < *pos)
            .then(|| std::str::from_utf8(&s[start..*pos]).ok())
            .flatten()
    };
    let (mut id, mut size, mut res) = (String::new(), 0_usize, 0.0_f64);
    loop {
        let t = token(&mut pos).ok_or(BAD)?;
        match t {
            "data" => {
                skip_line(&mut pos);
                break;
            }
            "id" => token(&mut pos).ok_or(BAD)?.clone_into(&mut id),
            "res" => res = token(&mut pos).and_then(|v| v.parse().ok()).ok_or(BAD)?,
            "size" => size = token(&mut pos).and_then(|v| v.parse().ok()).ok_or(BAD)?,
            _ => skip_line(&mut pos),
        }
    }
    if id.is_empty() {
        return Err(Error::InvalidArgument(
            "Error reading OcTree header, ID not set",
        ));
    }
    if res.is_nan() || res <= 0.0 {
        return Err(Error::InvalidArgument(
            "Error reading OcTree header, res <= 0.0",
        ));
    }
    Ok((size, res, &s[pos..]))
}

fn read_legacy_header(s: &[u8]) -> Result<(usize, f64, &[u8]), Error> {
    let bad = Error::InvalidArgument(
        "First line of OcTree file header does not start with \"# Octomap OcTree binary file\"",
    );
    if s.len() < 16 || i32::from_le_bytes([s[0], s[1], s[2], s[3]]) != 3 {
        return Err(bad);
    }
    let res = f64::from_le_bytes(s[4..12].try_into().map_err(|_| bad.clone())?);
    if res.is_nan() || res <= 0.0 {
        return Err(Error::InvalidArgument("Invalid tree resolution"));
    }
    let size = u32::from_le_bytes(s[12..16].try_into().map_err(|_| bad)?);
    Ok((size as usize, res, &s[16..]))
}

/// `v` as printed by the default C++ stream format: `%g` with 6 significant digits.
fn format_g6(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let sci = format!("{v:.5e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if (-4..6).contains(&exp) {
        #[expect(
            clippy::cast_sign_loss,
            reason = "the exponent is in [-4, 6), so the precision is in [0, 9]"
        )]
        let precision = (5 - exp) as usize;
        trim(&format!("{v:.precision$}"))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Written once by the octomap library from the updates in `fixture_updates`; do not edit.
    const FIXTURE: &[u8] = include_bytes!("../tests/data/octree.bt");

    // The points are dyadic rationals, so the same updates rebuild the fixture byte for byte.
    fn fixture_updates(tree: &mut OcTree) {
        for i in 0..200_i32 {
            let x = f64::from((i * 37) % 64) / 64.0 - 0.5;
            let y = f64::from((i * 11) % 32) / 32.0 - 0.5;
            let z = f64::from((i * 5) % 16) / 16.0 - 0.5;
            tree.update_node(x, y, z, i % 4 != 0, i % 3 != 0);
        }
        tree.update_inner_occupancy();
    }

    #[test]
    fn binary_round_trip_is_byte_identical() {
        let mut tree = OcTree::read_binary(FIXTURE).unwrap();
        assert_eq!(tree.size(), 312);
        assert_eq!(tree.write_binary_const(), FIXTURE);
        assert_eq!(tree.write_binary(), FIXTURE);
    }

    #[test]
    fn updates_write_the_reference_file() {
        let mut tree = OcTree::new(0.05);
        fixture_updates(&mut tree);
        assert_eq!(tree.write_binary(), FIXTURE);
    }

    #[test]
    fn eager_updates_match_lazy_updates_after_inner_occupancy() {
        let mut eager = OcTree::new(0.1);
        let mut lazy = OcTree::new(0.1);
        for i in 0..50_i32 {
            let p = f64::from(i) * 0.037 - 0.9;
            eager.update_node(p, -p, 0.5 * p, true, false);
            lazy.update_node(p, -p, 0.5 * p, true, true);
        }
        lazy.update_inner_occupancy();
        let values = |t: &OcTree| -> Vec<f32> {
            t.nodes(TREE_DEPTH)
                .iter()
                .map(|n| t.log_odds(n.id))
                .collect()
        };
        assert_eq!(values(&eager), values(&lazy));
        assert_eq!(eager.write_binary(), lazy.write_binary());
    }

    #[test]
    fn repeated_hits_clamp_and_prune() {
        let mut tree = OcTree::new(1.0);
        for _ in 0..10 {
            for k in 0..8 {
                let c = |bit: i32| if k & bit == 0 { 0.5 } else { 1.5 };
                tree.update_node(c(1), c(2), c(4), true, false);
            }
        }
        let leaves: Vec<_> = tree
            .nodes(TREE_DEPTH)
            .into_iter()
            .filter(|n| !tree.has_children(n.id))
            .collect();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].depth, TREE_DEPTH - 1);
        assert_eq!(tree.log_odds(leaves[0].id), logodds(0.971));
        assert_eq!(tree.size(), 16);
        assert_eq!(tree.coordinate(leaves[0].key, leaves[0].depth), [1.0; 3]);
    }

    #[test]
    fn prune_and_expand_cycles_reuse_nodes() {
        let mut tree = OcTree::new(0.1);
        let corners = |k: i32| [1, 2, 4].map(|bit| if k & bit == 0 { 0.05 } else { 0.15 });
        for _ in 0..10 {
            for k in 0..8 {
                let [x, y, z] = corners(k);
                tree.update_node(x, y, z, true, false);
            }
        }
        let arena = tree.nodes.len();
        for _ in 0..100 {
            tree.update_node(0.05, 0.05, 0.05, false, false);
            assert_eq!(tree.size(), TREE_DEPTH as usize + 8);
            tree.update_node(0.05, 0.05, 0.05, true, false);
            assert_eq!(tree.size(), TREE_DEPTH as usize);
        }
        assert_eq!(tree.nodes.len(), arena);
    }

    #[test]
    fn keys_and_coordinates() {
        let tree = OcTree::new(0.1);
        assert_eq!(tree.coord_to_key_checked(0.0), Some(32768));
        assert_eq!(tree.coord_to_key_checked(-0.05), Some(32767));
        assert_eq!(tree.coord_to_key_checked(-3276.8), Some(0));
        assert_eq!(tree.coord_to_key_checked(3276.8), None);
        assert_eq!(tree.coord_to_key_checked(f64::NAN), None);
        assert!((tree.key_to_coord(32767, TREE_DEPTH) + 0.05).abs() < 1e-12);
        assert!((tree.key_to_coord(32767, 15) + 0.1).abs() < 1e-12);
        assert_eq!(tree.key_to_coord(1, 0), 0.0);
        assert_eq!(compute_child_key(0, 0, [5; 3]), [4; 3]);
        assert_eq!(compute_child_key(7, 2, [5; 3]), [7; 3]);
        assert_eq!(compute_child_idx([1, 0, 1], 0), 5);
    }

    #[test]
    fn rejects_malformed_files() {
        assert!(OcTree::read_binary(b"").is_err());
        let truncated = &FIXTURE[..FIXTURE.len() - 3];
        assert!(OcTree::read_binary(truncated).is_err());
        let no_res = b"# Octomap OcTree binary file\nid OcTree\nsize 0\ndata\n";
        assert!(OcTree::read_binary(no_res).is_err());
        let empty = b"# Octomap OcTree binary file\n# c\nid 1\nfoo bar\nsize 0\nres 0.2\ndata\n";
        let tree = OcTree::read_binary(empty).unwrap();
        assert_eq!((tree.size(), tree.resolution()), (0, 0.2));
        let mut legacy = 3_i32.to_le_bytes().to_vec();
        legacy.extend(0.5_f64.to_le_bytes());
        legacy.extend(0_u32.to_le_bytes());
        assert_eq!(OcTree::read_binary(&legacy).unwrap().resolution(), 0.5);
    }

    #[test]
    fn formats_like_the_default_stream() {
        let cases = [
            (0.05, "0.05"),
            (0.1, "0.1"),
            (1.0, "1"),
            (123_456.0, "123456"),
            (1_234_567.0, "1.23457e+06"),
            (1e-5, "1e-05"),
            (0.000_123_456_7, "0.000123457"),
            (0.333_333_333, "0.333333"),
        ];
        for (v, s) in cases {
            assert_eq!(format_g6(v), s);
        }
    }
}
