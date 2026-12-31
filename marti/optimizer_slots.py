"""Per-worker optimizer slots for serial LoRA policies sharing a ZeRO engine."""
from copy import deepcopy
import torch


def snapshot(value):
    if torch.is_tensor(value):
        return value.detach().to("cpu", copy=True), value.device
    return deepcopy(value), None


def restore(saved):
    value, device = saved
    return value.to(device, copy=True) if device is not None else deepcopy(value)


class PolicySlots:
    """Keep the optimizer's live parameter objects and swap their values in place.

    ZeRO-3 empties param_groups between subgroups. Its FP32 partition list, not
    the optimizer's serialized parameter IDs, defines the rank-local ordering.
    """
    def __init__(self, engine, scheduler):
        self.engine = engine
        self.scheduler = scheduler
        zero = engine.optimizer
        self.optimizer = zero.optimizer
        self.master = getattr(zero, 'fp32_partitioned_groups_flat', None)
        if self.master is None:
            self.master = zero.single_partition_of_fp32_groups
        if not self.master or any(p is None or p.dtype != torch.float32 for p in self.master):
            raise RuntimeError("unsupported master partitions")
        if getattr(zero, 'backup_optimizer', None) is not None:
            raise RuntimeError("partial optimizer offload unsupported")
        self.initial = self.clock()
        self.slots = {}
        self.active = None

    def clock(self):
        return (deepcopy(self.scheduler.state_dict()),
                [g['lr'] for g in self.optimizer.param_groups])

    def boundary(self):
        if self.engine.micro_steps % self.engine.gradient_accumulation_steps():
            raise RuntimeError("cannot switch during accumulation")

    @torch.no_grad()
    def begin(self, aid):
        self.boundary()
        if self.active is not None or aid is None:
            raise RuntimeError("unfinished optimizer update")
        state, clock = self.slots.get(aid, (None,self.initial))
        self.optimizer.state.clear()
        if state is None:
            self.engine.optimizer.refresh_fp32_params()
        else:
            for p,(weights,moments) in zip(self.master,state):
                p.copy_(weights)
                self.optimizer.state[p] = {k:restore(v) for k,v in moments.items()}
        self.scheduler.load_state_dict(deepcopy(clock[0]))
        for group,lr in zip(self.optimizer.param_groups,clock[1]):
            group['lr']=lr
        self.active=aid

    def finish(self, aid):
        self.boundary()
        if aid != self.active or aid is None:
            raise RuntimeError("wrong active policy")
        saved=[]
        for p in self.master:
            moments=self.optimizer.state.get(p,{})
            if not {'exp_avg','exp_avg_sq','step'} <= moments.keys():
                raise RuntimeError("missing Adam update")
            saved.append((p.detach().to('cpu',copy=True),{k:snapshot(v) for k,v in moments.items()}))
        self.slots[aid]=(saved,self.clock())
        self.active=None

    def reset(self, aid):
        """Offspring inherit the schedule position but no parent moments."""
        self.boundary()
        if self.active is not None:
            raise RuntimeError("cannot reset an active slot")
        _,clock=self.slots.get(aid,(None,self.initial))
        self.slots[aid]=(None,clock)


def sft_shard(size, rank, workers):
    """Every rank performs equal forwards. Padding examples contribute zero."""
    if size < 1 or workers < 1 or not 0 <= rank < workers:
        raise ValueError("invalid SFT shard")
    for start in range(0, size, workers):
        i = start + rank
        yield (i if i < size else 0, workers / size if i < size else 0.)


@torch.no_grad()
def merged_weight(base, layer):
    """Create a transient vLLM weight without changing the frozen BF16 base."""
    if layer.merged or layer.disable_adapters or len(layer.active_adapters)!=1:
        raise RuntimeError("expected one unmerged adapter")
    delta = layer.get_delta_weight(layer.active_adapters[0])
    if delta.shape != base.shape:
        raise ValueError("LoRA delta shape mismatch")
    return (base.detach().float() + delta.float()).to(base.dtype)
