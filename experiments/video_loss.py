"""Losses used in the global-batch and shortlist video experiments."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.distributed.nn.functional import all_gather


def global_candidates(vectors, ids):
    if not dist.is_initialized():
        return vectors, ids
    world = dist.get_world_size()
    size = torch.tensor(len(ids), device=ids.device)
    sizes = [torch.empty_like(size) for _ in range(world)]
    dist.all_gather(sizes, size)
    sizes = [int(s) for s in sizes]
    pad = max(sizes) - len(ids)
    full = all_gather(F.pad(vectors, (0, 0, 0, pad)).contiguous())
    padded_ids = F.pad(ids, (0, pad), value=-1)
    keys = [torch.empty_like(padded_ids) for _ in sizes]
    dist.all_gather(keys, padded_ids)
    return (torch.cat([v[:n] for v, n in zip(full, sizes)]), torch.cat([v[:n] for v, n in zip(keys, sizes)]))


def global_mean(values):
    count = torch.tensor(values.numel(), device=values.device)
    world = 1
    if dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(count)
    if not count:
        raise ValueError('Empty global batch')
    return values.sum() * world / count


def inbatch_loss(q, d, local_ids, expected_ids, objective, teacher_scores=None):
    docs, ids = global_candidates(F.normalize(d.float()), local_ids)
    if not torch.equal(ids, expected_ids):
        raise ValueError('Candidate order differs from the teacher batch')
    real, visible = local_ids >= 0, ids >= 0
    logits = F.normalize(q.float())[real] @ docs[visible].T / .05
    logp = logits.log_softmax(1)
    if objective != 'kl':
        gold = local_ids[real, None] == ids[None, visible]
        nce = -logp.masked_fill(~gold, -torch.inf).logsumexp(1)
    if objective != 'infonce':
        logt = (teacher_scores[real][:, visible].float() / .05).log_softmax(1)
        kl = (logt.exp() * (logt - logp)).sum(1)
    if objective == 'infonce':
        return global_mean(nce)
    if objective == 'kl':
        return global_mean(kl)
    return global_mean((nce + kl) * .5)


def replay_loss(q, d, doc_ids, rows, batch_gold, with_kl):
    q = F.normalize(q.float(), dim=-1)
    d = F.normalize(d.float(), dim=-1)
    docs, ids = global_candidates(d, doc_ids)
    # The contrastive denominator contains the distinct gold videos of the global block.
    allowed = torch.isin(ids, batch_gold)
    docs, ids = docs[allowed], ids[allowed]
    _, inverse, counts = ids.unique(return_inverse=True, return_counts=True)
    scores = q @ docs.T / .02 - counts[inverse].float().log()
    nce, kd = [], []
    for i, row in enumerate(rows):
        gold = torch.isin(ids, row['gold_ids'])
        nce.append(scores[i].logsumexp(0) - scores[i, gold].logsumexp(0))
        if with_kl:
            teacher = row['teacher_logits']
            positive = row['pool_gold']
            if teacher[positive].max() > teacher[~positive].max():
                logp = (q[i] @ d[row['pool_indices']].T / .05).log_softmax(0)
                logt = teacher.log_softmax(0)
                kd.append((logt.exp() * (logt - logp)).sum())
    total = torch.stack(nce)
    if with_kl and kd:
        # Normalize teacher supervision by all query exposures, including the gated-out rows.
        total = total + .2 * torch.stack(kd).sum() / len(rows)
    return global_mean(total)
