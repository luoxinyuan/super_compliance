"""Optional synchronous data parallelism for SuperMimic's captured optimizers."""
import torch
import torch.distributed as dist

def active():
    return dist.is_initialized() and dist.get_world_size() > 1

@torch.no_grad()
def average_gradients(optimizers):
    # The learners have fixed parameter use across ranks. Reduce before clipping.
    grads = [p.grad for opt in optimizers for group in opt.param_groups
             for p in group["params"] if p.grad is not None]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    flat.mul_(1 / dist.get_world_size())
    torch._foreach_copy_(grads, [part.view_as(g) for part, g in
                                 zip(flat.split([g.numel() for g in grads]), grads)])

def global_batch(x):
    out = x.new_empty((dist.get_world_size() * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out
