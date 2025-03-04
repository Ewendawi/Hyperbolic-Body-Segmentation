from collections import defaultdict, deque
from typing import Dict, List, Tuple

# 你项目里“层级”的核心：先给一个树结构
# 约定：label id 0..C-1 对应 leaf classes；父节点是“虚拟节点”，不占 label id
# 这里用 name 来建树，然后你在 mapping 里指定每个 label 属于哪个 leaf name。

class Tree:
    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.children: Dict[str, List[str]] = defaultdict(list)

    def add_edge(self, p: str, c: str):
        self.parent[c] = p
        self.children[p].append(c)

    def lca(self, a: str, b: str) -> str:
        anc = set()
        x = a
        while x in self.parent:
            anc.add(x)
            x = self.parent[x]
        anc.add(x)  # root
        y = b
        while y not in anc:
            y = self.parent[y]
        return y

    def depth(self, x: str) -> int:
        d = 0
        while x in self.parent:
            x = self.parent[x]
            d += 1
        return d

    def dist(self, a: str, b: str) -> int:
        l = self.lca(a, b)
        return self.depth(a) + self.depth(b) - 2 * self.depth(l)

    def nodes(self) -> List[str]:
        all_nodes = set(self.children.keys()) | set(self.parent.keys())
        all_nodes |= set(self.parent.values())
        return sorted(all_nodes)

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

""" Build human part hierarchy tree 
body
├─ head
│  ├─ face
│  ├─ hair
│  ├─ hat
│  └─ sunglasses
│
├─ torso
│  └─ torso-skin
│
├─ arm
│  ├─ left-arm
│  └─ right-arm
│
├─ leg
│  ├─ left-leg
│  └─ right-leg
│
├─ clothing
│  ├─ upper-clothes
│  ├─ coat
│  ├─ dress
│  ├─ skirt
│  ├─ pants
│  ├─ socks
│  └─ scarf
│
└─ accessory
   ├─ glove
   ├─ left-shoe
   └─ right-shoe

"""

def build_human_part_tree():
    t = Tree()
    root = "body"

    # high-level anatomy
    t.add_edge(root, "background")  # semantic label 0
    t.add_edge(root, "head")
    t.add_edge(root, "torso")
    t.add_edge(root, "arm")
    t.add_edge(root, "leg")
    t.add_edge(root, "clothing")
    t.add_edge(root, "accessory")

    # head
    for n in ["face", "hair", "hat", "sunglasses"]:
        t.add_edge("head", n)

    # torso
    t.add_edge("torso", "torso-skin")

    # arms
    t.add_edge("arm", "left-arm")
    t.add_edge("arm", "right-arm")

    # legs
    t.add_edge("leg", "left-leg")
    t.add_edge("leg", "right-leg")

    # clothing
    for n in ["upper-clothes", "coat", "dress", "skirt", "pants", "socks", "scarf"]:
        t.add_edge("clothing", n)

    # accessories
    for n in ["glove", "left-shoe", "right-shoe"]:
        t.add_edge("accessory", n)

    return t

def make_label_to_leaf():
    """
    CIHP semantic part labels.

    Original 1-based IDs from CIHP README (Category_ids):
      1  Hat
      2  Hair
      3  Glove
      4  Sunglasses
      5  UpperClothes
      6  Dress
      7  Coat
      8  Socks
      9  Pants
      10 Torso-skin
      11 Scarf
      12 Skirt
      13 Face
      14 Left-arm
      15 Right-arm
      16 Left-leg
      17 Right-leg
      18 Left-shoe
      19 Right-shoe

    In the actual segmentation masks we use:
      0 = background
      1..19 = labels listed above.
    """
    return {
        0:  "background",
        1:  "hat",
        2:  "hair",
        3:  "glove",
        4:  "sunglasses",
        5:  "upper-clothes",
        6:  "dress",
        7:  "coat",
        8:  "socks",
        9:  "pants",
        10: "torso-skin",
        11: "scarf",
        12: "skirt",
        13: "face",
        14: "left-arm",
        15: "right-arm",
        16: "left-leg",
        17: "right-leg",
        18: "left-shoe",
        19: "right-shoe",
    }

def compute_tree_distance_matrix(num_classes: int) -> List[List[int]]:
    t = build_human_part_tree()
    label2leaf = make_label_to_leaf()
    leaves = [label2leaf[i] for i in range(num_classes)]

    D = [[0]*num_classes for _ in range(num_classes)]
    for i in range(num_classes):
        for j in range(num_classes):
            D[i][j] = t.dist(leaves[i], leaves[j])
    return D

def taxonomy_info(num_classes: int = 20) -> Dict[str, object]:
    """Return taxonomy artifacts needed by hierarchy/consistency losses and reporting."""
    t = build_human_part_tree()
    D = compute_tree_distance_matrix(num_classes)
    label2leaf = make_label_to_leaf()
    return {
        "num_labels": num_classes,
        "max_depth": t.max_depth(),
        "tree_diameter": t.diameter(),
        "parent": dict(t.parent),
        "children": {k: list(v) for k, v in t.children.items()},
        "label_to_leaf": label2leaf,
        "tree_dist": D,
    }
