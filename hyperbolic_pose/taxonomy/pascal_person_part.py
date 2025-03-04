from typing import Dict, List


class Tree:
    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.children: Dict[str, List[str]] = {}

    def add_edge(self, p: str, c: str):
        self.parent[c] = p
        self.children.setdefault(p, []).append(c)
        self.children.setdefault(c, [])

    def nodes(self) -> List[str]:
        # include roots (nodes that never appear as a child)
        all_nodes = set(self.children.keys()) | set(self.parent.keys())
        all_nodes |= set(self.parent.values())
        return sorted(all_nodes)

    def depth(self, x: str) -> int:
        d = 0
        while x in self.parent:
            x = self.parent[x]
            d += 1
        return d

    def lca(self, a: str, b: str) -> str:
        anc = set()
        x = a
        # walk to root, including root
        while x in self.parent:
            anc.add(x)
            x = self.parent[x]
        anc.add(x)  # root

        y = b
        while y not in anc:
            y = self.parent[y]
        return y

    def dist(self, a: str, b: str) -> int:
        l = self.lca(a, b)
        return self.depth(a) + self.depth(b) - 2 * self.depth(l)

    def max_depth(self) -> int:
        return max((self.depth(n) for n in self.nodes()), default=0)

    def diameter(self) -> int:
        """Tree diameter in edges (computed on the induced undirected graph)."""
        nodes = self.nodes()
        if not nodes:
            return 0

        # Build undirected adjacency.
        adj: Dict[str, List[str]] = {n: [] for n in nodes}
        for c, p in self.parent.items():
            if p in adj and c in adj:
                adj[p].append(c)
                adj[c].append(p)

        def bfs(start: str):
            from collections import deque
            dist = {start: 0}
            q = deque([start])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            far = max(dist.items(), key=lambda kv: kv[1])[0]
            return far, dist[far]

        a, _ = bfs(nodes[0])
        b, d = bfs(a)
        return int(d)


def build_tree() -> Tree:
    """
    Hierarchy for PASCAL-Person-Part semantic classes.

    Matches the 8-way mapping used in scripts/build_pascal_person_part.py:
      0: background
      1: head        (hair/head/ears/face features)
      2: torso+neck  (torso, neck)
      3: upperarm    (luarm, ruarm)
      4: lowerarm    (llarm, rlarm, lhand, rhand)
      5: upperleg    (luleg, ruleg)
      6: lowerleg    (llleg, rlleg)
      7: foot        (lfoot, rfoot)
    """
    t = Tree()
    root = "body"

    # high-level body groups
    t.add_edge(root, "head")
    t.add_edge(root, "torso")
    t.add_edge(root, "arm")
    t.add_edge(root, "leg")
    t.add_edge(root, "bg")  # background attached directly to root

    # arms: upperarm -> lowerarm
    t.add_edge("arm", "upperarm")
    t.add_edge("upperarm", "lowerarm")

    # legs: upperleg -> lowerleg -> foot
    t.add_edge("leg", "upperleg")
    t.add_edge("upperleg", "lowerleg")
    t.add_edge("lowerleg", "foot")

    return t


def label_to_leaf() -> Dict[int, str]:
    """
    PPP 8 labels (0-based):
      0  background
      1  head
      2  torso+neck
      3  upperarm
      4  lowerarm+hand
      5  upperleg
      6  lowerleg
      7  foot
    """
    return {
        0: "bg",
        1: "head",
        2: "torso",
        3: "upperarm",
        4: "lowerarm",
        5: "upperleg",
        6: "lowerleg",
        7: "foot",
    }


def taxonomy_info(num_classes: int = 8) -> Dict[str, object]:
    """Return taxonomy artifacts needed by hierarchy/consistency losses and reporting."""
    t = build_tree()
    D = compute_tree_distance_matrix(num_classes)
    return {
        "num_labels": num_classes,
        "max_depth": t.max_depth(),
        "tree_diameter": t.diameter(),
        "parent": dict(t.parent),
        "children": {k: list(v) for k, v in t.children.items()},
        "label_to_leaf": label_to_leaf(),
        "tree_dist": D,
    }


def compute_tree_distance_matrix(num_classes: int = 8) -> List[List[int]]:
    """Compute tree distance matrix for PASCAL-Person-Part."""
    t = build_tree()
    m = label_to_leaf()
    D = [[0] * num_classes for _ in range(num_classes)]
    for i in range(num_classes):
        for j in range(num_classes):
            D[i][j] = t.dist(m[i], m[j])
    return D


# Backwards-compatible name, similar to older version.
def tree_distance_matrix(num_classes: int = 8) -> List[List[int]]:
    return compute_tree_distance_matrix(num_classes)
