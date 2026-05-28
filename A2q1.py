"""
FIT3155 Assignment 2 - Question 1
Constructing the Longest Common Prefix (LCP) array using a suffix tree.

Name: Farrell Jeremy Hendrawan
Student ID: 33497591
"""

import sys


# ===========================================================================
# Node of the suffix tree
# ===========================================================================
class Node:
    """
    A single node in the suffix tree.

    Attributes:
        id          : creation-order index (root is 1, others 2,3,... in the
                      order they are created -- required by the run log).
        children    : dict mapping the FIRST character of an out-edge to the
                      child Node reached by that edge.
        start       : start index (1-based, inclusive) of the edge label that
                      leads INTO this node from its parent.
        end         : end index of that edge label.  For a leaf this is the
                      shared global-end list [val] so that all leaf edges grow
                      implicitly in O(1) (Ukkonen's rapid leaf extension).  For
                      an internal node it is a fixed integer.
        suffix_link : pointer to another Node (the root by default).
        parent      : the parent Node (used when splitting edges / LCP walk).
    """
    __slots__ = ("id", "children", "start", "end", "suffix_link", "parent")

    def __init__(self, node_id, start, end, parent=None):
        self.id = node_id
        self.children = {}
        self.start = start
        self.end = end
        self.suffix_link = None
        self.parent = parent

    def edge_end(self):
        """Concrete integer value of this edge's end index (resolves global end)."""
        if isinstance(self.end, list):
            return self.end[0]
        return self.end

    def edge_length(self):
        """Number of characters on the edge leading into this node."""
        return self.edge_end() - self.start + 1

    def is_leaf(self):
        return len(self.children) == 0


# ===========================================================================
# Suffix tree (Ukkonen construction) + LCP extraction
# ===========================================================================
class SuffixTree:
    def __init__(self, raw_string):
        # 1-based string: index 0 placeholder, real chars at 1..N, '$' last.
        self.s = ['\0'] + list(raw_string) + ['$']
        self.N = len(self.s) - 1               # length of S[1..N] incl. '$'

        # Node bookkeeping
        self.node_count = 0
        self.root = None
        self.root = self._new_node(start=0, end=0)
        self.root.suffix_link = self.root      # root's suffix link is itself

        # Shared global end pointer for all leaves (rapid leaf extension).
        self.global_end = [0]

        # Run log state.
        self.runlog_lines = []
        self._pending_link_node = None         # internal node awaiting its link

        # Result of LCP extraction.
        self.suffix_order = []

        self._build()

    # ----- node creation ----------------------------------------------------
    def _new_node(self, start, end, parent=None):
        self.node_count += 1
        node = Node(self.node_count, start, end, parent)
        node.suffix_link = self.root           # default link is root (None for root itself)
        return node

    # ----- run log helper ---------------------------------------------------
    def log(self, text, indent=0):
        """Append a run-log line; one indent level == four spaces."""
        self.runlog_lines.append(("    " * indent) + text)

    # =======================================================================
    # Ukkonen construction
    # =======================================================================
    def _build(self):
        self.log("Root Node 1")

        # next_extn is the carryover extension index j_i: after a Rule 3
        # showstopper ends a phase, the next phase resumes from that same
        # extension.  Extensions before it are handled implicitly (Rule 1).
        next_extn = 1

        for i in range(1, self.N + 1):
            # Rule 1 (rapid leaf extension): advancing the shared global end
            # extends every existing leaf edge by one character implicitly.
            self.global_end[0] = i

            self.log("")
            self.log(f"Phase {i} starts from Extn {next_extn}")

            # No internal node is pending a suffix link at the start of a phase.
            self._pending_link_node = None

            j = next_extn
            stopped = False
            while j <= i:
                rule3 = self._extend(i, j)
                if rule3:
                    # Showstopper: this extension (and the rest) are implicit
                    # next phase; resume here.
                    next_extn = j
                    stopped = True
                    break
                j += 1
            if not stopped:
                next_extn = i + 1

    def _extend(self, i, j):
        """
        Explicit extension j of phase i: make sure suffix S[j..i] is present.
        S[j..i-1] is already in the tree; we are adding S[i].

        Returns True iff Rule 3 (showstopper) fired, ending the phase.
        """
        # Locate where S[j..i-1] ends in the tree using skip/count.
        node, k = self._walk_from_root(j, i - 1)
        added_char = self.s[i]

        if k == 0:
            # The walk ends exactly on 'node' -- nothing dangles on an edge,
            # so the reported remainder is EMPTY.
            active_node = node
            remainder_str = "EMPTY"

            if added_char in node.children:
                # Rule 3: the next character already exists below the active
                # node, so the suffix is already present -- showstopper.
                link = self._resolve_pending_link(active_node)
                self._emit(j, "Rule 3", None, active_node, remainder_str,
                           created=[], link=link)
                return True
            else:
                # Rule 2 (alternate): attach a new leaf directly to 'node'.
                leaf = self._new_node(start=i, end=self.global_end, parent=node)
                node.children[added_char] = leaf
                link = self._resolve_pending_link(active_node)
                self._emit(j, "Rule 2", "alternate", active_node, remainder_str,
                           created=[(leaf, "Leaf")], link=link)
                return False
        else:
            # The walk ends k characters into the edge leading into 'node'.
            # The active node is the node we descended FROM (node.parent), and
            # the dangling remainder is the last k chars of S[j..i-1].
            active_node = node.parent
            dangle_start = (i - 1) - k + 1
            dangle_end = i - 1
            remainder_str = f"S[{dangle_start}...{dangle_end}]"
            next_edge_char = self.s[node.start + k]

            if added_char == next_edge_char:
                # Rule 3: the next character matches the edge -- showstopper.
                link = self._resolve_pending_link(active_node)
                self._emit(j, "Rule 3", None, active_node, remainder_str,
                           created=[], link=link)
                return True
            else:
                # Rule 2 (regular): split the edge, creating an internal node
                # and a new leaf for S[i].
                internal = self._split_edge(node, k)
                leaf = self._new_node(start=i, end=self.global_end, parent=internal)
                internal.children[added_char] = leaf
                # Resolve any internal node pending a link FROM the previous
                # extension (it links to this new internal node), then mark this
                # new internal node as pending for the next extension.
                link = self._resolve_pending_link(internal)
                self._pending_link_node = internal
                self._emit(j, "Rule 2", "regular", active_node, remainder_str,
                           created=[(internal, "Internal"), (leaf, "Leaf")],
                           link=link)
                return False

    # ----- traversal (skip/count) ------------------------------------------
    def _walk_from_root(self, start, end):
        """
        Walk from the root matching S[start..end] using the skip/count trick.

        Returns (node, k):
          * (node, 0)  if the match ends exactly on 'node';
          * (child, k) if it ends k characters (1 <= k < edgelen) into the edge
                       leading into 'child'.
        If the range is empty (end < start) returns (root, 0).

        The substring S[start..end] is guaranteed to already exist in the tree
        (it is a prefix of a previously inserted suffix), so every required
        child edge is present and we may skip along whole edges in O(1) using
        their lengths rather than re-reading each character.
        """
        node = self.root
        if end < start:
            return node, 0
        idx = start
        while idx <= end:
            child = node.children[self.s[idx]]
            elen = child.edge_length()
            remaining = end - idx + 1
            if remaining >= elen:
                idx += elen
                node = child
            else:
                return child, remaining
        return node, 0

    def _split_edge(self, child, k):
        """
        Split the edge leading into 'child' after k characters, inserting a new
        internal node and returning it.

        Before: parent --S[child.start .. child.edge_end()]--> child
        After : parent --S[child.start .. child.start+k-1]--> internal
                internal --S[child.start+k .. child.edge_end()]--> child
        """
        parent = child.parent
        split_point = child.start + k - 1
        internal = self._new_node(start=child.start, end=split_point, parent=parent)
        # Re-link parent -> internal (same first character as before).
        parent.children[self.s[child.start]] = internal
        # child now hangs beneath internal; shorten child's edge.
        child.start = child.start + k
        child.parent = internal
        internal.children[self.s[child.start]] = child
        return internal

    def _resolve_pending_link(self, target):
        """
        If an internal node created in the previous extension is awaiting a
        suffix link, point it at 'target' and return (src_id, target_id) for
        logging.  Otherwise return None.
        """
        if self._pending_link_node is not None:
            src = self._pending_link_node
            src.suffix_link = target
            self._pending_link_node = None
            return (src.id, target.id)
        return None

    def _emit(self, j, rule, qualifier, active_node, remainder_str, created, link):
        """Write the run-log block for one explicit extension."""
        if qualifier:
            self.log(f"Extn {j} applies {rule} ({qualifier})", indent=1)
        else:
            self.log(f"Extn {j} applies {rule}", indent=1)
        sl = active_node.suffix_link.id if active_node.suffix_link else active_node.id
        self.log(f"Active Node = Node {active_node.id} (suffix link to "
                 f"Node {sl}); Remainder = {remainder_str}", indent=2)
        for node, kind in created:
            self.log(f"Node {node.id} created: {kind} node!", indent=2)
        if link is not None:
            self.log(f"Linking Node {link[0]} to Node {link[1]}", indent=2)

    # =======================================================================
    # LCP extraction (lexicographic DFS of the suffix tree)
    # =======================================================================
    def compute_lcp(self):
        """
        Derive the LCP array directly from the suffix tree.

        Visiting each node's children in ascending order of their first
        edge-character produces the leaves in lexicographic order of the
        suffixes -- i.e. the suffix-array order.  For two suffixes adjacent in
        this order, the length of their longest common prefix equals the
        string-depth of their lowest common ancestor.  During the DFS this LCA
        string-depth is exactly the minimum node string-depth on the path
        between the two consecutive leaves, which we maintain incrementally as
        'running_min'.

        Returns lcp[0..N] where lcp[1..N] are the values to output and
        lcp[1] = 0 by convention.
        """
        N = self.N
        suffix_order = []
        lcp_vals = []

        # Explicit-stack DFS (avoids recursion limits on long inputs).
        # Each frame: [node, string_depth, sorted_child_keys, next_index].
        root = self.root
        stack = [[root, 0, sorted(root.children.keys()), 0]]

        last_leaf_seen = False
        running_min = 0      # min branch-node string-depth since the last leaf

        while stack:
            frame = stack[-1]
            node, sdepth, keys, idx = frame
            if idx < len(keys):
                frame[3] += 1
                child = node.children[keys[idx]]
                child_depth = sdepth + child.edge_length()
                if child.is_leaf():
                    # Suffix represented by this leaf starts at N - depth + 1
                    # (its root-to-leaf path spells S[start..N]).
                    suffix_start = N - child_depth + 1
                    if not last_leaf_seen:
                        lcp_vals.append(0)          # first suffix: convention 0
                    else:
                        lcp_vals.append(running_min)
                    suffix_order.append(suffix_start)
                    last_leaf_seen = True
                    # Reset the branch-point minimum to this leaf's parent depth.
                    running_min = sdepth
                else:
                    # Descend; an internal node becomes a branch-point candidate.
                    if last_leaf_seen:
                        running_min = min(running_min, child_depth)
                    stack.append([child, child_depth,
                                  sorted(child.children.keys()), 0])
            else:
                stack.pop()
                # On returning to the parent, the parent's (shallower) depth is
                # a branch-point candidate for the next leaf.
                if stack and last_leaf_seen:
                    running_min = min(running_min, stack[-1][1])

        lcp = [0] * (N + 1)
        for k in range(1, N + 1):
            lcp[k] = lcp_vals[k - 1]
        self.suffix_order = suffix_order
        return lcp


# ===========================================================================
# File I/O / entry point
# ===========================================================================
def main():
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: python a2q1.py <input filename>\n")
        sys.exit(1)

    input_filename = sys.argv[1]

    # Read S[1..n] from the first line of the input file (sentinel not included
    # in the file; we append it ourselves).
    with open(input_filename, "r") as f:
        raw = f.readline().rstrip("\n")

    # Build the suffix tree of S$ via Ukkonen's algorithm (also fills the run
    # log), then derive the LCP array from the tree.
    tree = SuffixTree(raw)
    lcp = tree.compute_lcp()

    # Write the LCP array, one value per line (LCP[1..N]).
    with open("output_a2q1.txt", "w") as f:
        for k in range(1, tree.N + 1):
            f.write(f"{lcp[k]}\n")

    # Write the run log.
    with open("runlog_a2q1.txt", "w") as f:
        f.write("\n".join(tree.runlog_lines) + "\n")


if __name__ == "__main__":
    main()