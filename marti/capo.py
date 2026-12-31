"""One controller call per rollout step. Rank-local question ids restart at zero."""
import torch


def assign(ranks, repeats, agents):
    groups = {}
    batches = []
    if not ranks or repeats < 1 or agents < 1:
        raise ValueError("empty rollout")
    for rank, shard in enumerate(ranks):
        if len(shard) != agents:
            raise ValueError("missing agent")
        for agent, samples in enumerate(shard):
            if not samples:
                raise ValueError("empty shard")
            for sample in samples:
                labels, ids = sample.labels, sample.task_ids
                if labels is None or ids is None or labels.ndim != 1 or len(ids) != labels.numel() or not ids:
                    raise ValueError("unaligned labels or ids")
                batch = len(batches)
                batches.append(sample)
                for i, key in enumerate(ids):
                    groups.setdefault((rank, int(key)), [[] for _ in shard])[agent].append((batch, i))
    order = [cell for group in groups.values() for cell in group]
    if any(len(cell) != repeats for cell in order):
        raise ValueError("incomplete or duplicated response group")
    slots = [pos for cell in order for pos in cell]
    r = torch.tensor([batches[b].labels[i].item() for b, i in slots], dtype=torch.float64)
    if not torch.isfinite(r).all():
        raise ValueError("nonfinite reward")
    r = r.reshape(-1, agents, repeats)
    local = r.mean(-1, keepdim=True)
    centered = (r - local) + (local - local.mean(1, keepdim=True))
    adv = centered / (centered.std(unbiased=False) + 1e-8)
    out = [torch.empty_like(s.labels, dtype=torch.float32) for s in batches]
    for (b, i), value in zip(slots, adv.flatten().tolist()):
        out[b][i] = value
    for sample, values in zip(batches, out):
        sample.CAPO_advantage = values


def population_layout(configs):
    """Use explicit population labels when two populations share weights."""
    groups = {}
    for agent_id, cfg in configs:
        key = getattr(cfg, "population", None) or cfg.pretrain
        group = groups.setdefault(key, [])
        if group and group[0][1].pretrain != cfg.pretrain:
            raise ValueError("incompatible weights within population")
        group.append((agent_id, cfg))
    return {f"pop_{i}": group for i, group in enumerate(groups.values())}


def shard_batches(batches, world_size):
    if not batches or len(batches) % world_size:
        raise ValueError("need equally sized rollout shards")
    width = len(batches) // world_size
    shards = [batches[i:i+width] for i in range(0, len(batches), width)]
    if len({sum(len(b.labels) for b in shard) for shard in shards}) != 1:
        raise ValueError("unequal sample counts across workers")
    return shards


def trajectories(batch, step, rank=0):
    """Split packed samples before ranking. Keep only valid response tokens as targets."""
    if batch.packed_seq_lens is not None:
        seqs = batch.sequences.flatten().split(batch.packed_seq_lens)
        masks = [torch.ones_like(s) for s in seqs]
        actions = [torch.arange(len(s)) >= len(s)-n for s,n in zip(seqs,batch.num_actions)]
    else:
        seqs, masks = batch.sequences, batch.attention_mask
        actions = [torch.nn.functional.pad(a.bool(), (len(s)-len(a),0)) for s,a in zip(seqs,batch.action_mask)]
    if not len(seqs)==len(masks)==len(actions)==len(batch.labels)==len(batch.task_ids):
        raise ValueError("incomplete trajectory metadata")
    for seq, mask, act, score, tid in zip(seqs,masks,actions,batch.labels,batch.task_ids):
        if not act.any() or act[0]:
            raise ValueError("missing prompt or response")
        yield dict(sequences=seq.cpu(), attention_mask=mask.cpu(), action_mask=act.cpu(),
                   reward=float(score), question=(step,rank,int(tid)))


def best_by_question(records, threshold):
    best = {}
    for row in records:
        key = row["question"]
        if row["reward"] >= threshold and (key not in best or row["reward"] > best[key]["reward"]):
            best[key] = row
    return list(best.values())


def padded_rollouts(prompts, outputs, pad):
    if len(prompts)!=len(outputs) or not prompts or not all(prompts) or not all(outputs):
        raise ValueError("missing tokens")
    p=max(map(len,prompts))
    n=max(map(len,outputs))
    tokens=torch.full((len(prompts),p+n),pad,dtype=torch.long)
    mask=torch.zeros_like(tokens)
    for i,(context,answer) in enumerate(zip(prompts,outputs)):
        start,end=p-len(context),p+len(answer)
        tokens[i,start:end]=torch.tensor(list(context)+list(answer))
        mask[i,start:end]=1
    return tokens,mask,mask[:,p:].bool()
