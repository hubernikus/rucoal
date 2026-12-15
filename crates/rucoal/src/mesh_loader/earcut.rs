//! Ear-clipping triangulation of a simple polygon.
//!
//! Port of Mapbox's `earcut.hpp` as bundled with assimp, for a single ring without holes.
//! The nodes of the circular lists live in one vector and link to each other by index.
//!
//! Copyright (c) 2015, Mapbox; ISC License, see `THIRD_PARTY_NOTICES` at the repository root.

/// A polygon vertex in the circular list and, with hashing, in the z-order list.
#[derive(Clone, Copy)]
struct Node {
    /// Index of the vertex in the input ring.
    i: usize,
    x: f64,
    y: f64,
    prev: usize,
    next: usize,
    /// Z-order curve value.
    z: i32,
    prev_z: Option<usize>,
    next_z: Option<usize>,
    steiner: bool,
}

/// Triangulation state: the node arena, the output, and the z-order hashing parameters.
struct Earcut {
    nodes: Vec<Node>,
    indices: Vec<usize>,
    hashing: bool,
    min_x: f64,
    min_y: f64,
    inv_size: f64,
}

/// Triangle vertex indices (three per triangle) covering the polygon `points`.
///
/// Rings of more than 80 points use a z-order curve to find ears faster.
pub(super) fn earcut(points: &[[f64; 2]]) -> Vec<usize> {
    let mut e = Earcut {
        nodes: Vec::with_capacity(points.len() * 3 / 2),
        indices: Vec::with_capacity(points.len() * 2),
        hashing: false,
        min_x: 0.0,
        min_y: 0.0,
        inv_size: 0.0,
    };
    let Some(outer) = e.linked_list(points) else {
        return e.indices;
    };
    if e.nodes[outer].prev == e.nodes[outer].next {
        return e.indices;
    }
    e.hashing = points.len() > 80;
    if e.hashing {
        let (mut min_x, mut min_y) = (e.nodes[outer].x, e.nodes[outer].y);
        let (mut max_x, mut max_y) = (min_x, min_y);
        let mut p = e.nodes[outer].next;
        while p != outer {
            let n = e.nodes[p];
            min_x = min_x.min(n.x);
            min_y = min_y.min(n.y);
            max_x = max_x.max(n.x);
            max_y = max_y.max(n.y);
            p = n.next;
        }
        let size = (max_x - min_x).max(max_y - min_y);
        e.min_x = min_x;
        e.min_y = min_y;
        e.inv_size = if size == 0.0 { 0.0 } else { 32767.0 / size };
    }
    e.earcut_linked(Some(outer), 0);
    e.indices
}

impl Earcut {
    /// Links the ring into a circular list in clockwise order and returns its last node.
    fn linked_list(&mut self, points: &[[f64; 2]]) -> Option<usize> {
        let mut sum = 0.0;
        let mut j = points.len().saturating_sub(1);
        for (i, p1) in points.iter().enumerate() {
            let p2 = points[j];
            sum += (p2[0] - p1[0]) * (p1[1] + p2[1]);
            j = i;
        }
        let mut last = None;
        if sum > 0.0 {
            for (i, p) in points.iter().enumerate() {
                last = Some(self.insert_node(i, *p, last));
            }
        } else {
            for (i, p) in points.iter().enumerate().rev() {
                last = Some(self.insert_node(i, *p, last));
            }
        }
        if let Some(l) = last {
            let next = self.nodes[l].next;
            if self.equals(l, next) {
                self.remove_node(l);
                last = Some(next);
            }
        }
        last
    }

    /// Removes collinear and duplicate points between `start` and `end`.
    fn filter_points(&mut self, start: usize, end: Option<usize>) -> usize {
        let mut end = end.unwrap_or(start);
        let mut p = start;
        loop {
            let mut again = false;
            let n = self.nodes[p];
            if !n.steiner && (self.equals(p, n.next) || self.area(n.prev, p, n.next) == 0.0) {
                self.remove_node(p);
                p = n.prev;
                end = p;
                if p == self.nodes[p].next {
                    break;
                }
                again = true;
            } else {
                p = n.next;
            }
            if !again && p == end {
                break;
            }
        }
        end
    }

    /// Main ear slicing loop; `pass` counts the fallbacks tried after running out of ears.
    fn earcut_linked(&mut self, ear: Option<usize>, pass: u8) {
        let Some(mut ear) = ear else {
            return;
        };
        if pass == 0 && self.hashing {
            self.index_curve(ear);
        }
        let mut stop = ear;
        while self.nodes[ear].prev != self.nodes[ear].next {
            let prev = self.nodes[ear].prev;
            let next = self.nodes[ear].next;
            let is_ear = if self.hashing {
                self.is_ear_hashed(ear)
            } else {
                self.is_ear(ear)
            };
            if is_ear {
                self.indices
                    .extend([self.nodes[prev].i, self.nodes[ear].i, self.nodes[next].i]);
                self.remove_node(ear);
                // Skipping the next vertex leads to fewer sliver triangles.
                ear = self.nodes[next].next;
                stop = ear;
                continue;
            }
            ear = next;
            if ear == stop {
                match pass {
                    0 => {
                        let start = self.filter_points(ear, None);
                        self.earcut_linked(Some(start), 1);
                    }
                    1 => {
                        let start = self.filter_points(ear, None);
                        let start = self.cure_local_intersections(start);
                        self.earcut_linked(Some(start), 2);
                    }
                    _ => self.split_earcut(ear),
                }
                break;
            }
        }
    }

    /// True if `ear` and its neighbours form a convex corner with no other point inside.
    fn is_ear(&self, ear: usize) -> bool {
        let (a, c) = (self.nodes[ear].prev, self.nodes[ear].next);
        if self.area(a, ear, c) >= 0.0 {
            return false;
        }
        let (na, nb, nc) = (self.nodes[a], self.nodes[ear], self.nodes[c]);
        let mut p = self.nodes[c].next;
        while p != a {
            let np = self.nodes[p];
            if point_in_triangle([na.x, na.y, nb.x, nb.y, nc.x, nc.y], np.x, np.y)
                && self.area(np.prev, p, np.next) >= 0.0
            {
                return false;
            }
            p = np.next;
        }
        true
    }

    /// `is_ear` that only checks the points whose z-order lies in the ear's bounding box.
    fn is_ear_hashed(&self, ear: usize) -> bool {
        let (a, c) = (self.nodes[ear].prev, self.nodes[ear].next);
        if self.area(a, ear, c) >= 0.0 {
            return false;
        }
        let (na, nb, nc) = (self.nodes[a], self.nodes[ear], self.nodes[c]);
        let tri = [na.x, na.y, nb.x, nb.y, nc.x, nc.y];
        let min_z = self.z_order(na.x.min(nb.x.min(nc.x)), na.y.min(nb.y.min(nc.y)));
        let max_z = self.z_order(na.x.max(nb.x.max(nc.x)), na.y.max(nb.y.max(nc.y)));
        let blocks = |p: usize| {
            let np = self.nodes[p];
            p != a
                && p != c
                && point_in_triangle(tri, np.x, np.y)
                && self.area(np.prev, p, np.next) >= 0.0
        };
        let mut p = self.nodes[ear].next_z;
        while let Some(q) = p.filter(|&q| self.nodes[q].z <= max_z) {
            if blocks(q) {
                return false;
            }
            p = self.nodes[q].next_z;
        }
        let mut p = self.nodes[ear].prev_z;
        while let Some(q) = p.filter(|&q| self.nodes[q].z >= min_z) {
            if blocks(q) {
                return false;
            }
            p = self.nodes[q].prev_z;
        }
        true
    }

    /// Cuts off small self-intersections as triangles.
    fn cure_local_intersections(&mut self, mut start: usize) -> usize {
        let mut p = start;
        loop {
            let a = self.nodes[p].prev;
            let p_next = self.nodes[p].next;
            let b = self.nodes[p_next].next;
            if !self.equals(a, b)
                && self.intersects(a, p, p_next, b)
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                self.indices
                    .extend([self.nodes[a].i, self.nodes[p].i, self.nodes[b].i]);
                self.remove_node(p);
                self.remove_node(p_next);
                p = b;
                start = b;
            }
            p = self.nodes[p].next;
            if p == start {
                break;
            }
        }
        self.filter_points(p, None)
    }

    /// Splits the polygon along a valid diagonal and triangulates both halves.
    fn split_earcut(&mut self, start: usize) {
        let mut a = start;
        loop {
            let mut b = self.nodes[self.nodes[a].next].next;
            while b != self.nodes[a].prev {
                if self.nodes[a].i != self.nodes[b].i && self.is_valid_diagonal(a, b) {
                    let c = self.split_polygon(a, b);
                    let a = self.filter_points(a, Some(self.nodes[a].next));
                    let c = self.filter_points(c, Some(self.nodes[c].next));
                    self.earcut_linked(Some(a), 0);
                    self.earcut_linked(Some(c), 0);
                    return;
                }
                b = self.nodes[b].next;
            }
            a = self.nodes[a].next;
            if a == start {
                break;
            }
        }
    }

    /// Links the nodes in z-order.
    fn index_curve(&mut self, start: usize) {
        let mut p = start;
        loop {
            if self.nodes[p].z == 0 {
                self.nodes[p].z = self.z_order(self.nodes[p].x, self.nodes[p].y);
            }
            self.nodes[p].prev_z = Some(self.nodes[p].prev);
            self.nodes[p].next_z = Some(self.nodes[p].next);
            p = self.nodes[p].next;
            if p == start {
                break;
            }
        }
        if let Some(q) = self.nodes[p].prev_z {
            self.nodes[q].next_z = None;
        }
        self.nodes[p].prev_z = None;
        self.sort_linked(p);
    }

    /// Sorts the z-order list by z with Simon Tatham's linked-list merge sort.
    fn sort_linked(&mut self, list: usize) {
        let mut list = Some(list);
        let mut in_size = 1;
        loop {
            let mut p = list;
            list = None;
            let mut tail: Option<usize> = None;
            let mut num_merges = 0;
            while let Some(p_start) = p {
                num_merges += 1;
                let mut q = Some(p_start);
                let mut p_size = 0;
                for _ in 0..in_size {
                    p_size += 1;
                    q = q.and_then(|n| self.nodes[n].next_z);
                    if q.is_none() {
                        break;
                    }
                }
                let mut q_size = in_size;
                while p_size > 0 || (q_size > 0 && q.is_some()) {
                    let e;
                    match (p, q) {
                        (Some(pn), Some(qn))
                            if p_size > 0 && q_size > 0 && self.nodes[pn].z > self.nodes[qn].z =>
                        {
                            e = qn;
                            q = self.nodes[qn].next_z;
                            q_size -= 1;
                        }
                        (Some(pn), _) if p_size > 0 => {
                            e = pn;
                            p = self.nodes[pn].next_z;
                            p_size -= 1;
                        }
                        (_, Some(qn)) => {
                            e = qn;
                            q = self.nodes[qn].next_z;
                            q_size -= 1;
                        }
                        _ => break,
                    }
                    match tail {
                        Some(t) => self.nodes[t].next_z = Some(e),
                        None => list = Some(e),
                    }
                    self.nodes[e].prev_z = tail;
                    tail = Some(e);
                }
                p = q;
            }
            if let Some(t) = tail {
                self.nodes[t].next_z = None;
            }
            if num_merges <= 1 {
                return;
            }
            in_size *= 2;
        }
    }

    /// Z-order of a point within the bounding box, from 15-bit integer coordinates.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "coordinates scaled into 0..=32767 like the reference"
    )]
    fn z_order(&self, x: f64, y: f64) -> i32 {
        let spread = |v: f64| {
            let mut v = v as i32;
            v = (v | (v << 8)) & 0x00FF_00FF;
            v = (v | (v << 4)) & 0x0F0F_0F0F;
            v = (v | (v << 2)) & 0x3333_3333;
            (v | (v << 1)) & 0x5555_5555
        };
        spread((x - self.min_x) * self.inv_size) | (spread((y - self.min_y) * self.inv_size) << 1)
    }

    /// True if the diagonal `a`-`b` lies inside the polygon and crosses no edge.
    fn is_valid_diagonal(&self, a: usize, b: usize) -> bool {
        let (na, nb) = (self.nodes[a], self.nodes[b]);
        self.nodes[na.next].i != nb.i
            && self.nodes[na.prev].i != nb.i
            && !self.intersects_polygon(a, b)
            && ((self.locally_inside(a, b)
                && self.locally_inside(b, a)
                && self.middle_inside(a, b)
                && (self.area(na.prev, a, nb.prev) != 0.0 || self.area(a, nb.prev, b) != 0.0))
                || (self.equals(a, b)
                    && self.area(na.prev, a, na.next) > 0.0
                    && self.area(nb.prev, b, nb.next) > 0.0))
    }

    /// Twice the signed area of the triangle `p`, `q`, `r`.
    fn area(&self, p: usize, q: usize, r: usize) -> f64 {
        let (p, q, r) = (self.nodes[p], self.nodes[q], self.nodes[r]);
        (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y)
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact duplicate point test of the algorithm"
    )]
    fn equals(&self, p1: usize, p2: usize) -> bool {
        self.nodes[p1].x == self.nodes[p2].x && self.nodes[p1].y == self.nodes[p2].y
    }

    /// True if the segments `p1`-`q1` and `p2`-`q2` intersect or touch.
    fn intersects(&self, p1: usize, q1: usize, p2: usize, q2: usize) -> bool {
        let o1 = sign(self.area(p1, q1, p2));
        let o2 = sign(self.area(p1, q1, q2));
        let o3 = sign(self.area(p2, q2, p1));
        let o4 = sign(self.area(p2, q2, q1));
        (o1 != o2 && o3 != o4)
            || (o1 == 0 && self.on_segment(p1, p2, q1))
            || (o2 == 0 && self.on_segment(p1, q2, q1))
            || (o3 == 0 && self.on_segment(p2, p1, q2))
            || (o4 == 0 && self.on_segment(p2, q1, q2))
    }

    /// For collinear `p`, `q`, `r`: true if `q` lies on the segment `p`-`r`.
    fn on_segment(&self, p: usize, q: usize, r: usize) -> bool {
        let (p, q, r) = (self.nodes[p], self.nodes[q], self.nodes[r]);
        q.x <= p.x.max(r.x) && q.x >= p.x.min(r.x) && q.y <= p.y.max(r.y) && q.y >= p.y.min(r.y)
    }

    /// True if the diagonal `a`-`b` crosses an edge of the polygon.
    fn intersects_polygon(&self, a: usize, b: usize) -> bool {
        let (ai, bi) = (self.nodes[a].i, self.nodes[b].i);
        let mut p = a;
        loop {
            let n = self.nodes[p];
            let next_i = self.nodes[n.next].i;
            if n.i != ai
                && next_i != ai
                && n.i != bi
                && next_i != bi
                && self.intersects(p, n.next, a, b)
            {
                return true;
            }
            p = n.next;
            if p == a {
                return false;
            }
        }
    }

    /// True if the diagonal `a`-`b` starts into the polygon at `a`.
    fn locally_inside(&self, a: usize, b: usize) -> bool {
        let n = self.nodes[a];
        if self.area(n.prev, a, n.next) < 0.0 {
            self.area(a, b, n.next) >= 0.0 && self.area(a, n.prev, b) >= 0.0
        } else {
            self.area(a, b, n.prev) < 0.0 || self.area(a, n.next, b) < 0.0
        }
    }

    /// True if the midpoint of the diagonal `a`-`b` lies inside the polygon.
    #[expect(clippy::float_cmp, reason = "horizontal edge test of the algorithm")]
    fn middle_inside(&self, a: usize, b: usize) -> bool {
        let px = f64::midpoint(self.nodes[a].x, self.nodes[b].x);
        let py = f64::midpoint(self.nodes[a].y, self.nodes[b].y);
        let mut inside = false;
        let mut cur = a;
        loop {
            let n = self.nodes[cur];
            let m = self.nodes[n.next];
            if ((n.y > py) != (m.y > py))
                && m.y != n.y
                && (px < (m.x - n.x) * (py - n.y) / (m.y - n.y) + n.x)
            {
                inside = !inside;
            }
            cur = n.next;
            if cur == a {
                return inside;
            }
        }
    }

    /// Splits the polygon in two along `a`-`b`, duplicating both; returns the copy of `b`.
    fn split_polygon(&mut self, a: usize, b: usize) -> usize {
        let a2 = self.push_node(self.nodes[a].i, self.nodes[a].x, self.nodes[a].y);
        let b2 = self.push_node(self.nodes[b].i, self.nodes[b].x, self.nodes[b].y);
        let an = self.nodes[a].next;
        let bp = self.nodes[b].prev;
        self.nodes[a].next = b;
        self.nodes[b].prev = a;
        self.nodes[a2].next = an;
        self.nodes[an].prev = a2;
        self.nodes[b2].next = a2;
        self.nodes[a2].prev = b2;
        self.nodes[bp].next = b2;
        self.nodes[b2].prev = bp;
        b2
    }

    /// Appends an unlinked node.
    fn push_node(&mut self, i: usize, x: f64, y: f64) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            i,
            x,
            y,
            prev: id,
            next: id,
            z: 0,
            prev_z: None,
            next_z: None,
            steiner: false,
        });
        id
    }

    /// Inserts a node for point `i` after `last`.
    fn insert_node(&mut self, i: usize, p: [f64; 2], last: Option<usize>) -> usize {
        let id = self.push_node(i, p[0], p[1]);
        if let Some(last) = last {
            let last_next = self.nodes[last].next;
            self.nodes[id].next = last_next;
            self.nodes[id].prev = last;
            self.nodes[last_next].prev = id;
            self.nodes[last].next = id;
        }
        id
    }

    /// Unlinks `p` from both lists; its own links stay as they were.
    fn remove_node(&mut self, p: usize) {
        let n = self.nodes[p];
        self.nodes[n.next].prev = n.prev;
        self.nodes[n.prev].next = n.next;
        if let Some(q) = n.prev_z {
            self.nodes[q].next_z = n.next_z;
        }
        if let Some(q) = n.next_z {
            self.nodes[q].prev_z = n.prev_z;
        }
    }
}

/// True if `(px, py)` lies in the triangle `[ax, ay, bx, by, cx, cy]` or on its boundary.
fn point_in_triangle(t: [f64; 6], px: f64, py: f64) -> bool {
    let [ax, ay, bx, by, cx, cy] = t;
    (cx - px) * (ay - py) >= (ax - px) * (cy - py)
        && (ax - px) * (by - py) >= (bx - px) * (ay - py)
        && (bx - px) * (cy - py) >= (cx - px) * (by - py)
}

fn sign(v: f64) -> i8 {
    i8::from(v > 0.0) - i8::from(v < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area_sum(points: &[[f64; 2]], tris: &[usize]) -> f64 {
        tris.chunks(3)
            .map(|t| {
                let (a, b, c) = (points[t[0]], points[t[1]], points[t[2]]);
                ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.0
            })
            .sum()
    }

    #[test]
    fn triangulates_a_convex_pentagon() {
        let p = [[0.0, 0.0], [1.0, 0.0], [1.3, 1.0], [0.5, 1.6], [-0.3, 1.0]];
        // The reference triangulation of this pentagon.
        assert_eq!(earcut(&p), vec![3, 4, 0, 0, 1, 2, 2, 3, 0]);
    }

    #[test]
    fn covers_a_concave_polygon() {
        let p = [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [2.0, 1.0], [0.0, 4.0]];
        let tris = earcut(&p);
        assert_eq!(tris.len(), 9);
        assert!((area_sum(&p, &tris) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn hashes_large_rings() {
        let p: Vec<[f64; 2]> = (0..100)
            .map(|k| {
                let a = f64::from(k) * std::f64::consts::TAU / 100.0;
                let r = if k % 2 == 0 { 1.0 } else { 0.6 };
                [r * a.cos(), r * a.sin()]
            })
            .collect();
        let tris = earcut(&p);
        assert_eq!(tris.len(), 98 * 3);
    }

    #[test]
    fn degenerate_rings_give_nothing() {
        assert_eq!(earcut(&[]), []);
        assert_eq!(
            earcut(&[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]),
            []
        );
    }
}
