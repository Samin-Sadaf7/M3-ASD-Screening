import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, temperature=2.0):
    t = temperature
    return F.kl_div(F.log_softmax(student_logits / t, dim=1),
                    F.softmax(teacher_logits / t, dim=1),
                    reduction="batchmean") * (t * t)

def supervised_contrastive_proxy_loss(features, labels, temperature=.1):
    """Simple supervised contrastive term; returns zero for degenerate batches."""
    z = F.normalize(features, dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    same = labels[:, None].eq(labels[None, :]) & ~eye
    sim = sim.masked_fill(eye, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    counts = same.sum(1)
    valid = counts > 0
    if not valid.any(): return features.new_tensor(0.)
    return -(log_prob.masked_fill(~same, 0).sum(1)[valid] / counts[valid]).mean()
