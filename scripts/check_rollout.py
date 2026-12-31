"""CPU contract test for the parallel rollout, scoring, replay and loss path.

Ray transport and vLLM generation use fixtures. No benchmark results are produced.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from marti.capo import assign
from marti.models.loss import completion_mask,PolicyLoss


class Args(dict):
    __getattr__ = dict.__getitem__


def run():
    with patch.dict(sys.modules,{"ray":NS(get=lambda x:x),"vllm":NS(SamplingParams=NS)}):
        from marti.worlds.multi_agent_world import MultiAgentWorld
        from marti.trainers.experience_maker import Experience
        from marti.trainers.replay_buffer import split_experience_batch,remove_padding_in_sequences,make_experience_batch

        args=Args(agent_workflow="parallel",workflow_version="old",reward_alloc={},prompt_max_len=128,
                  generate_max_len=32,packing_samples=False,n_samples_per_prompt=6,
                  micro_rollout_batch_size=2,truncate_prompt=False,workflow_args={"template_id":-1})
        def template(messages, **kwargs):
            assert [x["role"] for x in messages]==["system","user"]
            assert kwargs["enable_thinking"] is False
            return messages[-1]["content"]
        def generate(prompts,sampling_params):
            assert len(prompts)==12
            assert [x.seed for x in sampling_params]==list(range(100,112))
            return [NS(prompt_token_ids=[1,2] if i%2 else [1],outputs=[
                NS(text=r"\boxed{"+("2" if i%2 else "3")+"}",
                   token_ids=[4,5,6] if i%2 else [7],finish_reason="length" if i==2 else "stop")])
                    for i in range(12)]
        agent=dict(tokenizer=NS(pad_token_id=0,apply_chat_template=template),
                   llms=[NS(generate=NS(remote=generate))],generate_kwargs={},is_reasoning_model=False)
        world=MultiAgentWorld(NS(args=args),[agent])
        prompts=dict(prompt=["one","two"],label=["2","2"],task=["math","science"],rollout_seed=100)
        batches,=world.generate_samples(prompts,world_size=1)["sample"]
        assert len(batches)==6
        assert assign([[batches]],6,1).tolist()==[[3],[3]]
        items=[]
        for b in batches:
            v=b.CAPO_advantage[:,None].expand_as(b.action_mask)
            exp=Experience(sequences=b.sequences,attention_mask=b.attention_mask,action_mask=b.action_mask,
                           action_log_probs=torch.zeros_like(v),base_action_log_probs=torch.zeros_like(v),
                           values=None,returns=v,advantages=v,info={"truncated":b.truncated})
            items.extend(remove_padding_in_sequences(split_experience_batch(exp)))
        replay=make_experience_batch([items[i] for i in [2,1,0]])
        valid=completion_mask(replay.action_mask,replay.info["truncated"])
        assert valid.tolist()==[[False,False,False],[True,True,True],[False,False,True]]
        assert replay.sequences.tolist()==[[0,0,0,1,7],[1,2,4,5,6],[0,0,0,1,7]]
        new=torch.zeros_like(replay.advantages,requires_grad=True)
        loss=PolicyLoss(sum_actions=True)(new,replay.action_log_probs,replay.advantages,valid)
        loss.backward()
        torch.testing.assert_close(new.grad,-valid.float()*replay.advantages/3)
        def eval_generate(inputs,sampling_params):
            assert len(inputs)==2
            assert [x.seed for x in sampling_params]==[900,901]
            return [NS(prompt_token_ids=[1],outputs=[NS(text=r"\boxed{2}",
                    token_ids=[2],finish_reason="stop")]) for _ in inputs]
        eval_agent=dict(agent,rollout_seed=900,llms=[NS(generate=NS(remote=eval_generate))])
        validation=MultiAgentWorld(NS(args=args),[eval_agent])
        report=validation.evaluate_samples(dict(prompts,indice=[7,12]))
        assert [r["indice"] for r in report["metadata"]]==["7","12"]
        assert report["accuracy"]==1
        print("rollout/replay checks passed")


if __name__=="__main__":
    run()
