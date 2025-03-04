import torch

@torch.no_grad()
def tde(pred: torch.Tensor, target: torch.Tensor, dist_mat: torch.Tensor) -> float:
    # pred/target: (N,H,W)
    # dist_mat: (C,C) int
    d = dist_mat[target.view(-1), pred.view(-1)].float()
    return float(d.mean().item())



import torch

@torch.no_grad()
def hcs_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    dist_mat: torch.Tensor,
    topk: int = 8,
    sample_k: int = 8,
) -> float:
    """
    对每个像素：取 topk 个候选类别 + 随机 sample_k 个类别，
    统计 pairwise：若 tree_dist(gt,a) < tree_dist(gt,b) 则要求 p(a) > p(b)
    返回平均一致性比例。
    logits: (N,C,H,W)
    target: (N,H,W)
    dist_mat: (C,C)
    """
    N, C, H, W = logits.shape
    probs = torch.softmax(logits, dim=1)  # (N,C,H,W)
    probs = probs.permute(0,2,3,1).reshape(-1, C)  # (NHW,C)
    gt = target.reshape(-1)  # (NHW,)

    # topk candidates
    topv, topi = torch.topk(probs, k=min(topk, C), dim=1)  # (P, K)

    P = probs.shape[0]
    device = probs.device

    # random candidates
    if sample_k > 0:
        rand = torch.randint(low=0, high=C, size=(P, sample_k), device=device)
        cand = torch.cat([topi, rand], dim=1)
    else:
        cand = topi

    # unique-ish: 去重太贵，先不去，影响很小
    # compute pairwise consistency on candidates
    # dist(gt, cand): (P, M)
    M = cand.shape[1]
    gt_expand = gt.unsqueeze(1).expand(P, M)
    d = dist_mat[gt_expand, cand].float()  # (P,M)
    p = probs.gather(1, cand)  # (P,M)

    # pairwise comparisons
    # count pairs where d_i < d_j and p_i > p_j
    # O(M^2) but M ~ 16; still ok for sampling
    di = d.unsqueeze(2)  # (P,M,1)
    dj = d.unsqueeze(1)  # (P,1,M)
    pi = p.unsqueeze(2)
    pj = p.unsqueeze(1)

    mask = di < dj
    good = (pi > pj) & mask
    total = mask.sum().clamp_min(1)
    score = good.sum().float() / total.float()
    return float(score.mean().item())