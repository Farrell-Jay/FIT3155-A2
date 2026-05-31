"""
FIT3155 Assignment 2 - Question 1
Constructing the Longest Common Prefix (LCP) array using a suffix tree.

Name: Farrell Jeremy Hendrawan
Student ID: 33497591
"""

import sys


# Node of the suffix tree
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
        end         : end index of that edge label. For an internal node
                            this is a fixed int. For a leaf this is the shared
                            global_end list -- effectively a static variable
                            every leaf reads from, so bumping it once extends
                            every leaf's edge at the same time (Rule 1, Trick 4).
        suffix_link : pointer to another Node (the root by default).  For
                      internal nodes this is used to skip from a position
                      matching "x . alpha" to one matching "alpha" in O(1)
                      between consecutive extensions (trick 1).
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


# Suffix tree + LCP
class SuffixTree:
    """
    Builds the suffix tree of (raw_string + '$') in O(N) amortised time using
    the four tricks:
      Trick 1 -- suffix links between internal nodes, followed between
                 successive extensions of a phase to skip from the position
                 matching c.alpha to the position matching alpha in O(1).
      Trick 2 -- skip/count traversal: when walking a substring already known
                 to be in the tree, jump whole edges in O(1) using their
                 lengths instead of comparing characters one by one.
      Trick 3 -- showstopper: once Rule 3 fires in extension j of phase i, all
                 remaining extensions of that phase are also implicit; the
                 phase stops and the next phase resumes from j.
      Trick 4 -- rapid leaf extension: every leaf's edge end is the shared
                 global_end list, so incrementing global_end[0] once extends
                 every existing leaf simultaneously in O(1).
    """

    def __init__(self, raw_string):
        # 1-based string: index 0 placeholder, real chars at 1..N, '$' last.
        # This matches the assignment's S[1..n]$ indexing exactly so the run
        # log's "Remainder = S[a...b]" ranges line up with the spec.
        self.s = ['\0'] + list(raw_string) + ['$']
        self.N = len(self.s) - 1               # length of S[1..N] incl. '$'

        # Node bookkeeping.
        self.node_count = 0
        self.root = None
        self.root = self.new_node(start=0, end=0)
        self.root.suffix_link = self.root      # root's suffix link is itself.

        # Shared global end pointer for all leaves (Trick 4).
        # Stored in a list (not a plain int) effectively a static variable. 
        # self.global_end[0] is the current last index in S that every leaf's edge reaches; 
        # bumping it once per phase extends every leaf simultaneously.
        self.global_end = [0]

        # ----- Active point state (maintained across extensions/phases) -----
        # A single position in the tree -- where the next character would be
        # matched or added.
        #   * active_node   : the deepest internal node at or above us
        #   * active_edge   : index into self.s of the first char of the edge
        #                     below active_node we're walking; only meaningful
        #                     when active_length > 0
        #   * active_length : count of chars matched along that edge so far
        # active_length == 0 means we sit exactly on active_node.
        self.active_node = self.root
        self.active_edge = 0
        self.active_length = 0

        # Number of explicit extensions still owed at the start of a phase.
        self.remainder_count = 0

        # Run log state.
        self.runlog_lines = []
        # When Rule 2 (regular) creates an internal node, its suffix link
        # target isn't known yet — it's resolved on the NEXT extension.
        # This holds the waiting node until then.
        self.pending_link_node = None

        # Result of LCP extraction.
        self.suffix_order = []

        self.build()

    # node creation
    def new_node(self, start, end, parent=None):
        self.node_count += 1
        node = Node(self.node_count, start, end, parent)
        node.suffix_link = self.root           # default; will be re-pointed later
        return node

    # run log helper
    def log(self, text, indent=0):
        """Append a run-log line; one indent level == four spaces."""
        self.runlog_lines.append(("    " * indent) + text)

    # Ukkonen construction
    def build(self):
        """
        Outer driver: one phase per character of S.  Each phase i extends
        suffixes [next_extn .. i] explicitly; earlier extensions are leaves
        already handled implicitly by the global end pointer (Trick 4).

        next_extn is the carryover: after Rule 3 fires in extension j, that
        same j stays as the starting point of the next phase.
        """
        self.log("Root Node 1")

        next_extn = 1

        for i in range(1, self.N + 1):
            # Trick 4 (rapid leaf extension): bumping global_end extends
            # every existing leaf's edge by one char.  Never logged.
            self.global_end[0] = i

            self.log("")
            self.log(f"Phase {i} starts from Extn {next_extn}")

            self.remainder_count = i - next_extn + 1

            j = next_extn
            stopped = False
            while self.remainder_count > 0:
                rule3 = self.extend(i, j)
                if rule3:
                    # Trick 3 (showstopper): remaining extensions in this
                    # phase would also be Rule 3 -- skip them.
                    next_extn = j
                    stopped = True
                    break
                self.remainder_count -= 1
                j += 1
            if not stopped:
                next_extn = i + 1

    def extend(self, i, j):
        """
        Perform extension j of phase i: ensure suffix S[j..i] is present.
        Returns True iff Rule 3 fired and the phase should stop.

        Assumes the active point already represents the implicit match
        S[j..i-1] -- we just inspect what's past it and apply Rule 2 or 3.
        """
        added_char = self.s[i]

        # Apply Trick 2 (skip/count).
        self.skip_count()

        if self.active_length == 0:
            # Sitting exactly on active_node; remainder is EMPTY.
            active_node_for_log = self.active_node
            remainder_str = "EMPTY"

            if added_char in self.active_node.children:
                # Rule 3 (showstopper): there's already a child edge starting with S[i].
                # End the phase and move the active point into that edge.
                link = self.resolve_pending_link(active_node_for_log)
                self.emit(j, "Rule 3", None, active_node_for_log,
                           remainder_str, created=[], link=link)
                self.active_edge = i
                self.active_length = 1
                return True

            # Rule 2 (alternate): hang a new leaf directly off active_node.
            leaf = self.new_node(start=i, end=self.global_end,
                                  parent=self.active_node)
            self.active_node.children[added_char] = leaf
            link = self.resolve_pending_link(active_node_for_log)
            self.emit(j, "Rule 2", "alternate", active_node_for_log,
                       remainder_str, created=[(leaf, "Leaf")], link=link)
            self.shift_to_next_suffix()
            return False

        # active_length > 0: inside an edge below active_node.
        # Remainder = the last active_length chars of S[j..i-1].
        active_node_for_log = self.active_node
        child = self.active_node.children[self.s[self.active_edge]]
        next_edge_char = self.s[child.start + self.active_length]
        dangle_start = i - self.active_length
        dangle_end = i - 1
        remainder_str = f"S[{dangle_start}...{dangle_end}]"

        if added_char == next_edge_char:
            # Rule 3 (showstopper): edge continues with S[i]. Extend match.
            link = self.resolve_pending_link(active_node_for_log)
            self.emit(j, "Rule 3", None, active_node_for_log,
                       remainder_str, created=[], link=link)
            self.active_length += 1
            self.skip_count()
            return True

        # Rule 2 (regular): split the edge, then hang a new leaf off the
        # new internal node.
        internal = self.split_edge(child, self.active_length)
        leaf = self.new_node(start=i, end=self.global_end, parent=internal)
        internal.children[added_char] = leaf
        # An internal node from the previous extension may be waiting for its
        # suffix-link target -- it links to this new internal node.  Then
        # mark THIS one as pending for the next extension.
        link = self.resolve_pending_link(internal)
        self.pending_link_node = internal
        self.emit(j, "Rule 2", "regular", active_node_for_log,
                   remainder_str,
                   created=[(internal, "Internal"), (leaf, "Leaf")],
                   link=link)
        self.shift_to_next_suffix()
        return False

    # active point maintenance
    def shift_to_next_suffix(self):
        """
        Shift the active point one suffix shorter on the left so it's ready
        for the next extension.  Two cases:
          * not at root -> follow active_node's suffix link (chops one char
            off the node-encoded part of the match in O(1)).
          * at root     -> shrink the dangling match directly: active_length
            -= 1, active_edge += 1.
        Then canonicalise to fix any overshoot.
        """
        if self.active_node is self.root:
            if self.active_length > 0:
                self.active_length -= 1
                self.active_edge += 1
        else:
            self.active_node = self.active_node.suffix_link
        self.skip_count()

    def skip_count(self):
        """
        Skip/count walk (Trick 2).  While active_length spans an entire edge
        below us, descend into the child and subtract the consumed edge
        length.  Since the substring we're skipping is already in the tree,
        we can jump whole edges in O(1) using their stored lengths instead
        of comparing characters.

        Post-condition: either active_length == 0, or active_length is
        strictly less than the edge length below active_node.
        """
        while self.active_length > 0:
            child = self.active_node.children.get(self.s[self.active_edge])
            if child is None:
                return
            elen = child.edge_length()
            if self.active_length >= elen:
                self.active_edge += elen
                self.active_length -= elen
                self.active_node = child
            else:
                return

    # edge split + link resolution
    def split_edge(self, child, k):
        """
        Used for Rule 2 (regular) to split an existing edge and insert a new
        internal node at the split point.  Returns the new internal node so
        the caller can hang a leaf off it.
        """
        parent = child.parent
        split_point = child.start + k - 1
        internal = self.new_node(start=child.start, end=split_point,
                                  parent=parent)
        parent.children[self.s[child.start]] = internal
        child.start = child.start + k
        child.parent = internal
        internal.children[self.s[child.start]] = child
        return internal

    def resolve_pending_link(self, target):
        """
        Finishes the suffix link that the previous extension started.
        'src' is a node created in a previous extension that's been 
        waiting for its suffix link target or the pending link node. 
        'target' is the current node we point that link at.
        Returns (src_id, target_id) for the runlog.
        """
        if self.pending_link_node is not None:
            src = self.pending_link_node
            src.suffix_link = target
            self.pending_link_node = None
            return (src.id, target.id)
        return None

    def emit(self, j, rule, qualifier, active_node, remainder_str, created, link):
        """Writes the run-log block for one extension."""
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

    # LCP extraction (lexicographic DFS of the suffix tree)
    def compute_lcp(self):
        """
        Builds the LCP array using a DFS that visits each node's children
        in alphabetical order (so leaves come out in suffix-array order).

        For each adjacent pair of leaves A and B, to walk from A to B in
        the tree you go up from A, hit a node that's also an
        ancestor of B, then go down to B. That node is the
        shallowest node on the path between them, and its depth is exactly
        LCP(A, B) (the longest prefix A and B share).

        'running_min' tracks the shallowest depth seen since the last leaf
        was emitted, so when we emit the next leaf we know its LCP value.

        A leaf at depth d represents the suffix starting at S[N - d + 1].
        """
        N = self.N
        suffix_order = []
        lcp_vals = []

        # Iterative DFS with explicit stack (avoids Python recursion limit).
        # Each frame: [node, string_depth, sorted child-keys, next-index].
        root = self.root
        stack = [[root, 0, sorted(root.children.keys()), 0]]

        last_leaf_seen = False
        running_min = 0      # min branch-node depth since the last leaf

        while stack:
            frame = stack[-1]
            node, sdepth, keys, idx = frame
            if idx < len(keys):
                frame[3] += 1
                child = node.children[keys[idx]]
                child_depth = sdepth + child.edge_length()
                if child.is_leaf():
                    suffix_start = N - child_depth + 1
                    if not last_leaf_seen:
                        lcp_vals.append(0)        # LCP[1] = 0 by convention
                    else:
                        lcp_vals.append(running_min)
                    suffix_order.append(suffix_start)
                    last_leaf_seen = True
                    # Reset for the next pair: this leaf's parent (at depth=sdepth)
                    # is the deepest ancestor it could share with the next leaf.
                    running_min = sdepth
                else:
                    if last_leaf_seen:
                        running_min = min(running_min, child_depth)
                    stack.append([child, child_depth,
                                  sorted(child.children.keys()), 0])
            else:
                # Pop back to parent (shallower = candidate branch point).
                stack.pop()
                if stack and last_leaf_seen:
                    running_min = min(running_min, stack[-1][1])

        lcp = [0] * (N + 1)
        for k in range(1, N + 1):
            lcp[k] = lcp_vals[k - 1]
        self.suffix_order = suffix_order
        return lcp


# File I/O
def main():
    if len(sys.argv) != 2:
        sys.stderr.write("Usage: python a2q1.py <input filename>\n")
        sys.exit(1)

    input_filename = sys.argv[1]

    # Read S[1..n] from the first line of the input file.  The sentinel '$'
    # is not in the file -- the program appends it as required by the spec.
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