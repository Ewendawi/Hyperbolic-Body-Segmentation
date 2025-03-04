# Hyperbolic Body Segmentation

Human part segmentation experiments with hyperbolic embeddings, hierarchy-aware
losses, and taxonomy-based metrics. The codebase provides HRNet-W18 baselines,
Poincare-ball projection heads, and evaluation scripts for mIoU/TDE/HCS plus
occlusion robustness.

## Features
- HRNet-W18 backbone with multi-scale fusion head
- Hyperbolic projection head mapping to Poincaré ball
- Hyperbolic prototype-distance and gyroplane classifiers
- Hierarchy loss (regression/ranking) and consistency loss
- Radial penalty regularizers for hyperbolic stability
- CIHP dataset support with occlusion augmentation
- Metrics: mIoU, Tree Distance Error (TDE), Hierarchy Consistency Score (HCS)

## Project structure

```
configs/                     # YAML configs for CIHP / PASCAL-Person-Part runs
data/                        # dataset lists and optional prepared assets
hyperbolic_pose/
  datasets/                  # list-based dataset + transforms
  losses/                    # hierarchy / consistency / radial penalty losses
    consistency_loss.py      # hierarchy consistency regularization
    hierarchy_loss.py        # tree-distance regression/ranking loss
    part_sampling.py         # per-part pixel/prototype sampling helpers
    radial_penalty_loss.py   # hyperbolic radius penalty terms
  metrics/                   # mIoU, TDE, HCS
    hierarchy.py             # TDE + HCS
    segmentation.py          # confusion matrix + mIoU
  models/                    # HRNet-W18 + hyperbolic heads/classifiers
    hyperbolic_head.py       # Poincare ops + projection + classifiers
    hrnet_w18_seg.py         # HRNet-W18 baselines + hyperbolic variant
  taxonomy/                  # part hierarchies + tree distance matrices
  utils/                     # io, seed, debug helpers
  train.py                   # training loop + logging
  eval.py                    # offline eval + occlusion sweep
scripts/                     # dataset prep + visualization
runs/                        # checkpoints + eval_report.json outputs
```

## Results

### Setup

- Dataset: 20,000 samples from CIHP (20-class human part segmentation)
- Backbone: HRNet-W18 (unfrozen last 2 stages)
- Input size: 384×384
- Training: 20 epochs, batch size 32, AdamW optimizer, lr=0.001, backbone_lr=0.0001
- Evaluation: standard val split (4,000 images)

### Main results

| Model     | mIoU   | TDE    | HCS    |
| --------- | ------ | ------ | ------ |
| Baseline  | 0.3982 | 0.4440 | 0.8604 |
| Distance  | 0.3619 | 0.4402 | 0.8857 |
| Gyroplane | 0.3859 | 0.4365 | 0.8676 |

| Model (+ Hierarchy Loss) | mIoU   | TDE    | HCS    |
| ------------------------ | ------ | ------ | ------ |
| Baseline                 | 0.3953 | 0.4257 | 0.8618 |
| Distance                 | 0.3629 | 0.4393 | 0.8817 |
| Gyroplane                | 0.3874 | 0.4293 | 0.8585 |

### Analysis

- **Baseline gets the best mIoU**: mIoU rewards exact per-class pixel accuracy, and the Euclidean `1×1` classifier is a strong, well-conditioned head for dense prediction. The hyperbolic variants introduce extra non-linear geometry (projection + curvature/scale + distance/gyroplane logits), which can trade off fine-grained boundary fitting for smoother, hierarchy-aware errors; that tends to hurt mIoU even when hierarchical metrics improve.
- **Gyroplane > prototype-distance for mIoU**: the gyroplane classifier behaves like a hyperbolic analogue of a linear separator and can represent more flexible decision boundaries than nearest-prototype distances (which are isotropic and can underfit when many visually similar parts need sharp separation). This is consistent with gyroplane closing much of the mIoU gap to the baseline while keeping slightly better hierarchy metrics.
- **Hyperbolic impact on TDE/HCS**: compared to the baseline, hyperbolic heads generally increase HCS (errors stay “closer” in the taxonomy) and can slightly reduce TDE. In other words, when they are wrong, they tend to confuse semantically nearby parts (e.g., left/right limbs, clothing types) rather than jumping across high-level branches.
- **Hierarchy loss impact**: adding hierarchy loss mostly improves TDE (and sometimes HCS) by explicitly penalizing far-away confusions. The effect on mIoU is small because mIoU does not distinguish between “near” and “far” mistakes, and the extra regularization can slightly smooth predictions.


### Occlusion robustness (mIoU under occlusion)

| Occ. prob. | 0.0    | 0.1    | 0.2    | 0.3    |
| ---------- | ------ | ------ | ------ | ------ |
| Baseline   | 0.3923 | 0.3195 | 0.2813 | 0.2545 |
| Distance   | 0.3619 | 0.3005 | 0.2644 | 0.2383 |
| Gyroplane  | 0.3859 | 0.3207 | 0.2835 | 0.2559 |

| Occ. prob.  | 0.0    | 0.1    | 0.2    | 0.3    |
| ----------- | ------ | ------ | ------ | ------ |
| Baseline   (+hier Loss) | 0.3953 | 0.3227 | 0.2833 | 0.2556 |
| Distance   (+hier Loss) | 0.3629 | 0.3027 | 0.2648 | 0.2411 |
| Gyroplane  (+hier Loss) | 0.3874 | 0.3225 | 0.2868 | 0.2575 |

<img src="results/occlusion_robustness_miou.png" alt="Occlusion robustness (mIoU) - without hierarchy loss" width="45%"> 
<img src="results/occlusion_robustness_miou_h.png" alt="Occlusion robustness (mIoU) - with hierarchy loss" width="45%"> 

### Analysis

- **Overall trend**: all models degrade as occlusion increases with similar rates, but the ranking mostly stays stable (Baseline ≳ Gyroplane > Distance). This suggests that the primary driver under occlusion is the backbone’s ability to recover missing local evidence rather than the choice of hyperbolic vs Euclidean classifier.
- **Why hierarchy loss helps a bit**: hierarchy loss provides an additional structured signal when local pixels are ambiguous or missing, nudging the model toward taxonomy-consistent predictions. This shows up as small but consistent mIoU gains under occlusion across models.

### Visualizations

**Baseline (no occlusion)**

<img src="results/baseline_ci_hp_20250515_194353_2k_w12/seg_vis_val_occ0p0_model.png" alt="" width="55%"> 

**Gyroplane (no occlusion)**

<img src="results/baseline_ci_hp_20250521_194141_gyroplane/seg_vis_val_occ0p0_model.png" alt="" width="55%"> 

**Baseline (30% occlusion)**

<img src="results/baseline_ci_hp_20250515_194353_2k_w12/seg_vis_val_occ0p3_model.png" alt="" width="75%">

**Gyroplane (30% occlusion)**

<img src="results/baseline_ci_hp_20250521_194141_gyroplane/seg_vis_val_occ0p3_model.png" alt="" width="75%">


## Implementation details

### Dataset
- **CIHP (Crowd Instance-level Human Parsing)** is a human parsing benchmark for pixel-wise semantic segmentation of
  fine-grained human parts and clothing. This repo uses the common **20-class** setup (including background).

- **Transforms**
  - Default transform is `ResizeToSquare(image_size)` to produce `image_size×image_size` tensors.
  - Optional robustness augmentation: `RandomOcclusion` (cutout-style) from `hyperbolic_pose/datasets/transforms.py`.
    It randomly covers one or more rectangular regions in the input image to simulate occlusions.
    Key parameters:
    - `p`: target occluded area ratio relative to the image area (e.g., `0.2` means occlude ~20% pixels in total).
    - `num_holes`: how many rectangles to place (the target area is spread across holes).

- **Taxonomy**
  - CIHP hierarchy + label mapping live in `hyperbolic_pose/taxonomy/human_parts.py`, which provides:
    - `make_label_to_leaf()` mapping from label id → leaf name
    - `compute_tree_distance_matrix(num_classes)` for TDE/HCS and hierarchy losses

**human part hierarchy tree (CIHP)**
```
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
```

### Backbone
- Backbone uses **HRNet-W18** from `timm` in `features_only=True` mode (see `hyperbolic_pose/models/hrnet_w18_seg.py`).
  It returns multi-resolution feature maps (4 stages by default via `out_indices=(0,1,2,3)`).

- **Multi-scale fusion head**
  - Take the 4 stage features and bilinearly upsample all of them to the highest resolution (stage 0).
  - Concatenate along channels to form a single fused tensor.
  - Apply a lightweight fusion block: `3×3 conv → BN → ReLU → (optional Dropout2d)` to produce the shared feature map
    `Y ∈ R^{B×C_head×H×W}` (default `C_head=256`).

- **Fine-tuning control**
  - `freeze_backbone: true` freezes all HRNet parameters and runs backbone forward under `no_grad()` for speed.
  - `backbone_train_keys: [...]` enables partial fine-tuning: only backbone parameters whose names contain any key
    are trainable (e.g., `stage3`, `stage4`), while the rest are frozen.

### Baseline Classifier
- Baseline segmentation head is a **per-pixel linear classifier** on the fused feature map.
  It is implemented as a `1×1` conv `classifier: R^{C_head} → R^{K}` applied at every spatial location:
  `logits_low = Conv1x1(Y)`, producing `logits_low ∈ R^{B×K×H×W}`.

- Logits are then upsampled back to the input image resolution with bilinear interpolation:
  `logits = upsample(logits_low, size=input_hw)`.

### Hyperbolic Embedding Head
- `HyperbolicProjectionHead` maps the fused Euclidean feature map into the **Poincaré ball model**
  (negative curvature `-c`, with `c > 0`) and produces a per-pixel hyperbolic embedding.

- **Inputs / outputs**
  - Input: fused feature map `F ∈ R^{B×C×H×W}` from the HRNet head.
  - Output: hyperbolic embedding map `h ∈ R^{B×d×H×W}` with each point constrained to lie strictly
    inside the ball of radius `R = 1 / sqrt(c)`.

- **Computation (as implemented in `hyperbolic_pose/models/hyperbolic_head.py`)**
  - Linear projection with a 1×1 conv: `z = W(F)` giving `z ∈ R^{B×d×H×W}`.
  - Apply a positive scale `s` to control magnitude (prevents early exp-map saturation): `z ← s·z`.
    `s` can be fixed (`scale_init`) or learnable (`trainable_scale` via softplus).
  - Map from tangent space at the origin to the ball using the origin exponential map:
    `h = expmap0_poincare(z; c)`.
    Curvature `c` can be fixed (`curvature`) or learnable (`trainable_curvature` via softplus).
  - Clip points to stay strictly inside the ball (`clip_r`) to avoid numerical issues near the boundary
    (where distances/logs can blow up).

- **What it’s used for**
  - Feeds downstream hyperbolic classifiers (prototype-distance or gyroplane).
  - Provides the embedding space for hierarchy/consistency losses (prototype or pixel sampling).
  - Optionally reports debug stats (e.g., `||h||` distribution, inside-ball ratio, distance quantiles).

### Hyperbolic Prototype Classifier
- `HyperbolicPrototypeClassifier` implements a **prototype-distance classifier in the Poincaré ball**.
  It turns per-pixel hyperbolic embeddings into class logits by measuring the hyperbolic distance
  to one learned prototype per class.

- **Inputs / outputs**
  - Input embedding map: `h ∈ R^{B×d×H×W}` (already on the Poincaré ball).
  - Learnable parameters: prototypes in tangent space at the origin,
    `v_k ∈ R^d` for each class `k` (stored as `prototype_tangent ∈ R^{K×d}`).
  - Output logits: `logits ∈ R^{B×H×W×K}` (implemented as `(B,H,W,K)` then used as segmentation logits).

- **Prototype parameterization (why tangent space)**
  - Prototypes are optimized in **Euclidean tangent space** to keep unconstrained parameters.
  - During forward, each prototype is mapped onto the ball by the origin exponential map:
    `p_k = expmap0_poincare(v_k)`, then clipped to stay strictly inside the radius.
  - This ensures every `p_k` is a valid point in the Poincaré model (no manual norm constraints).

- **Logits from hyperbolic distance**
  - For each pixel embedding `h_ij` and each class prototype `p_k`, compute Poincaré distance
    `d_H(h_ij, p_k)` (see `poincare_distance` in `hyperbolic_pose/models/hyperbolic_head.py`).
  - Convert distances to logits via negative distance with temperature:
    `logit_k(h_ij) = - d_H(h_ij, p_k) / T`, where `T > 0` is `temperature`.
    Smaller `T` makes predictions sharper; larger `T` softens logits.
  - Training uses the usual cross-entropy on these logits; gradients flow through both
    the embedding head and the prototype parameters.

### Hyperbolic Hyperplane Classifier
- `HyperbolicGyroplaneClassifier` implements a **gyroplane (hyperbolic hyperplane) classifier in the Poincaré ball**.
  Compared to prototype-distance logits, it learns a *separating surface* per class and outputs logits
  based on a signed decision function (not a distance-to-prototype).

- **Inputs / outputs**
  - Input embedding map: `h ∈ R^{B×d×H×W}` (on the Poincaré ball).
  - Learnable parameters per class `k`:
    - anchor point parameter `u_k ∈ R^d` (stored as `p_tangent[k]`) mapped to ball point
      `p_k = expmap0_poincare(u_k)`
    - normal vector `a_k ∈ R^d` (stored as `a[k]`, unconstrained in Euclidean space)
    - optional bias `b_k`
  - Output logits: `logits_k(h_ij)` for every pixel and class.

- **Gyroplane decision function (how logits are computed)**
  - Compute a Möbius “translation” of a point by the class anchor:
    `u = (-p_k) ⊕ h_ij`, where `⊕` is Möbius addition (see `mobius_add_poincare`).
  - Map back to the tangent space at the origin using the log map:
    `v = logmap0_poincare(u)`.
  - Score with an inner product in the tangent space and apply temperature:
    `logit_k(h_ij) = <a_k, v> / T + b_k`, with `T > 0`.
  - Intuition: `p_k` sets *where* the hyperplane is anchored in the ball; `a_k` sets the *orientation*.

- **Practical notes**
  - This classifier can be more expressive than a single prototype per class because it models a decision
    boundary rather than “closest prototype wins”.
  - It can be more sensitive to numerical issues near the boundary; keep `clip_r` enabled, and consider
    the optional radial penalties in `hyperbolic_pose/train.py` to avoid boundary hugging.
  - Class chunking (`gyroplane_num_chunk`) reduces peak memory by computing logits over subsets of
    classes (useful when `K` is large).

- **Compared to Hyperbolic Prototype Classifier**
  - **Logit type**: prototype uses `-d_H(h, p_k)/T` (distance-based); gyroplane uses `<a_k, log0((-p_k)⊕h)>/T + b_k`
    (signed decision function).
  - **Geometry**: prototype induces Voronoi-like regions around prototypes; gyroplane induces half-spaces separated
    by hyperbolic hyperplanes (can separate classes without requiring “center” prototypes).
  - **Parameters**: prototype learns one point per class (`p_k`); gyroplane learns an anchor + normal (+ bias) per class.
  - **Compute**: both scale roughly with `O(K·d)` per pixel; gyroplane adds Möbius-add + logmap ops (slightly heavier).
  - **When to prefer**: prototype is simpler/robust as a baseline; gyroplane is a good ablation when you want more
    flexible hyperbolic decision boundaries.

### Loss functions
- **Segmentation cross-entropy (CE)**
  - Objective: standard pixel-wise semantic segmentation.
  - Inputs: logits `logits ∈ R^{B×K×H×W}` and GT labels `y ∈ {0..K-1}^{B×H×W}`.
  - Loss: `L_ce = CE(logits, y)` (with optional `ignore_index` in configs where relevant).

- **Hierarchy loss (`HierarchyLoss`, optional)**
  - Goal: enforce that embedding distances respect the taxonomy tree distances.
  - Operates on sampled embeddings `x ∈ R^{B×N×d}` and their label ids `ℓ ∈ {0..K-1}^{B×N}`.
    Samples are built from GT masks using:
    - `sampling: prototype`: per-class prototype per image (mean of `samples_per_part` GT pixels)
    - `sampling: pixel`: raw sampled pixels per class
  - Geometry (`hierarchy_loss.geometry`):
    - `poincare`: use Poincaré distance on ball embeddings
    - `euclidean`: use Euclidean distance (useful for ablations or non-hyperbolic features)
  - Modes (`hierarchy_loss.mode`):
    - `regression`: sample pairs `(i,j)` and regress distances to tree distances:
      `L_hier = Huber(d(x_i,x_j), α·D_tree(ℓ_i,ℓ_j))`, with a small `same_class_target` for `(ℓ_i=ℓ_j)` pairs
      to prevent trivial collapse.
      `α` can be fixed (`alpha_init > 0`) or estimated/EMA-updated from batch stats (`alpha_init <= 0`).
    - `ranking`: sample triplets `(a,p,n)` satisfying `D_tree(ℓ_a,ℓ_p) < D_tree(ℓ_a,ℓ_n)` and apply a margin:
      `L_hier = max(0, d(x_a,x_p) - d(x_a,x_n) + margin)`.
  - Complexity: avoids `O(N^2)` by sampling `pairs_per_batch` / `triplets_per_batch`.

- **Consistency loss (`ConsistencyLoss`, optional)**
  - Goal: encourage hierarchical *subtree* coherence beyond pairwise distance matching.
  - Uses taxonomy internal-node groups (e.g., all leaves under `arm`) and only activates for groups with
    enough present prototypes in the batch (`min_children`).
  - Modes (`consistency_loss.mode`):
    - `tangent_mean` (recommended): for each group `G`, compute a barycenter by averaging in tangent space:
      `μ = Exp0(mean(Log0(h_k)))`, then pull members toward `μ` (reduces intra-group spread).
    - `edge`: build label pairs with `tree_dist <= edge_hops`, sample up to `edge_pairs_per_image`, and apply either:
      - `hinge`: `max(0, d(h_i,h_j) - τ)` (push close until threshold)
      - `pull`: `d(h_i,h_j)` (always pull close)

- **Radial penalties (optional, hyperbolic stability regularizers)**
  - Motivation: points too close to the boundary (`||h|| → R`) can make hyperbolic distances/gradients explode.
  - **Prototype radial penalty** (`RadialPenaltyLoss`): applies to class prototypes (tangent params) used by the
    distance-based classifier. It maps prototypes to the ball and penalizes large radius fraction `r/R`:
    - `mode: hinge`: `mean(max(0, r/R - r0))`
    - `mode: barrier`: `mean(-log(1 - (r/R)^2))`
  - **Pixel radial penalty** (`RadialPenaltyOnBallLoss`): applies to sampled per-pixel embeddings already on the ball,
    using the same `hinge` / `barrier` forms.
  - In `hyperbolic_pose/train.py`, both penalty weights are treated as **ratios vs CE** and are auto-scaled each step
    so their magnitude is roughly `ratio * L_ce` (see `hyperbolic.*_radial_penalty_weight` in configs).

### Metrics
- **mIoU (mean Intersection-over-Union)**
  - What: standard segmentation quality metric averaged over classes.
  - How (see `hyperbolic_pose/metrics/segmentation.py`):
    - build confusion matrix `cm[c_gt, c_pred]` over all pixels
    - per-class `IoU_k = TP_k / (TP_k + FP_k + FN_k)` (classes with zero denom contribute 0)
    - `mIoU = mean_k IoU_k`

- **TDE (Tree Distance Error)**
  - What: hierarchy-aware error measuring “how far” a wrong prediction is on the taxonomy tree.
  - Inputs: predicted labels `ŷ` and GT labels `y`, plus a precomputed tree-distance matrix
    `D_tree ∈ N^{K×K}` where `D_tree[i,j]` is the shortest-path distance between class `i` and `j` in the taxonomy.
  - How (see `hyperbolic_pose/metrics/hierarchy.py:tde`):
    - per-pixel error `e = D_tree[y, ŷ]`
    - `TDE = mean(e)` over all pixels
  - Interpretation: lower is better; confusing siblings is penalized less than confusing distant parts.

- **HCS (Hierarchy Consistency Score)**
  - What: probability-ranking consistency with the taxonomy—checks whether the model assigns higher probability
    to semantically closer classes (under the tree distance) than to farther ones.
  - Inputs: logits `logits ∈ R^{B×K×H×W}`, GT labels `y`, and `D_tree`.
  - How (see `hyperbolic_pose/metrics/hierarchy.py:hcs_from_logits`):
    - convert logits to probabilities `p = softmax(logits)`
    - for each pixel, build a candidate class set: `topk` most probable classes + `sample_k` random classes
    - for all candidate pairs `(a,b)` where `D_tree(gt,a) < D_tree(gt,b)`, count it as “consistent” if `p(a) > p(b)`
    - HCS is the mean consistency ratio over pixels
  - Interpretation: higher is better (max 1.0); random guessing yields ~0.5.
  - Notes: this is a sampled proxy (candidates are limited) to keep it cheap; larger `topk/sample_k` makes it more
    faithful but slower.

## Quick start

### 1) Install deps
```bash
pip install -r requirements.txt
```

### 2) Prepare datasets
CIHP (expects official folder layout under `data/cihp/CIHP` and generates `data/cihp/{train,val}.txt`):
```bash
python scripts/prepare_cihp.py \
  --cihp_root data/cihp/CIHP \
  --out_dir data/cihp \
  --abs_path
```

### 3) Train
```bash
python -m hyperbolic_pose.train --config configs/baseline_ci_hp.yaml
```

Outputs are written to `train.save_dir` (e.g. `runs/baseline_ci_hp/`): `best.pt`, `last.pt`, and `eval_report.json`.

### 4) Evaluate and Visualize
```bash
python scripts/vis_seg_results.py
```
`scripts/vis_seg_results.py` currently uses a small config block in `__main__` (paths / occlusion p-list / output dirs).
Edit that block to point to your run(s) before running.
```
