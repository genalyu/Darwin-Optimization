import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from marti.capo import assign, population_layout, shard_batches, trajectories, best_by_question
from marti.scoring import numeric_reward, six_scores
from marti.models.model_utils import compute_reward
from marti.verifiers.verify_coding import sandbox


class Checks(unittest.TestCase):
    def test_pooled(self):
        torch.manual_seed(42)
        r=torch.randint(2,(32,6,6)).float()
        ranks=[]
        for shard in r.chunk(4):
            ranks.append([[NS(labels=b,task_ids=[i]*len(b)) for i,row in enumerate(shard[:,a])
                           for b in row.split(2)] for a in range(6)])
        assign(ranks,6,6)
        actual=torch.cat([torch.stack([torch.cat([b.CAPO_advantage for b in agent]).view(-1,6)
                                       for agent in rank],1) for rank in ranks])
        x=r-r.mean((1,2),keepdim=True)
        torch.testing.assert_close(actual,x/(x.square().mean().sqrt()+1e-8))
        self.assertEqual(actual.numel(),1152)

    def test_specialist(self):
        a,b=[NS(labels=torch.full((6,),x),task_ids=[0]*6) for x in [0.,1.]]
        assign([[[a],[b]]],6,2)
        torch.testing.assert_close(a.CAPO_advantage,-torch.ones(6))
        torch.testing.assert_close(b.CAPO_advantage,torch.ones(6))
        assign([[[a]]],6,1)
        self.assertFalse(a.CAPO_advantage.any())

    def test_missing(self):
        with self.assertRaises(ValueError):
            assign([[[NS(labels=torch.ones(5),task_ids=[0]*5)]]],6,1)

    def test_shards(self):
        batches=[NS(labels=torch.ones(2),idx=i) for i in range(96)]
        shards=shard_batches(batches,4)
        self.assertEqual(sorted(b.idx for s in shards for b in s),list(range(96)))
        with self.assertRaises(ValueError):
            shard_batches(batches[:-1],4)

    def test_population(self):
        configs=[(i,NS(pretrain='same',population='p'+str(i//3))) for i in range(6)]
        self.assertEqual([len(g) for g in population_layout(configs).values()],[3,3])

    def test_packed(self):
        batch=NS(packed_seq_lens=[4,5],num_actions=[2,1],sequences=torch.arange(9)[None,:],
                 labels=[0.,1.],task_ids=[0,0])
        rows=list(trajectories(batch,2))
        self.assertEqual(rows[1]['action_mask'].tolist(),[False]*4+[True])
        self.assertEqual(best_by_question(rows,1)[0]['sequences'].tolist(),list(range(4,9)))

    def test_kl(self):
        r=compute_reward(torch.tensor([1.,-1.]),.1,torch.ones(2,3),
                         action_mask=torch.tensor([[1,1,0],[1,1,1]]))
        torch.testing.assert_close(r,torch.tensor([[-.1,.9,-.1],[-.1,-.1,-1.1]]))
        packed=compute_reward(torch.tensor([1.,-1.]),.1,[torch.ones(2),torch.ones(3)],num_actions=[2,3])
        torch.testing.assert_close(packed[0],r[0,:2])

    def test_science(self):
        self.assertEqual(numeric_reward(r'\boxed{0}',0),1)
        self.assertEqual(numeric_reward(r'\boxed{1.2e3}',1200),1)
        self.assertEqual(numeric_reward(r'\boxed{nan}',0),0)
        self.assertEqual(numeric_reward(r'\boxed{0}</think> no answer',0),0)

    def test_metrics(self):
        self.assertEqual(six_scores([[1]+[0]*5,[0]*6]),dict(any6=.5,mean1=1/12))
        with self.assertRaises(ValueError):
            six_scores([[1]*5])

    def test_no_sandbox(self):
        sandbox.cache_clear()
        with patch('shutil.which',return_value=None),self.assertRaises(RuntimeError):
            sandbox()

    def test_no_retokenization(self):
        from marti.capo import padded_rollouts
        ids, attention, action = padded_rollouts([[4],[3,4]],[[8,9],[7]],0)
        self.assertEqual(ids.tolist(),[[0,4,8,9],[3,4,7,0]])
        self.assertEqual(action.tolist(),[[True,True],[True,False]])
        self.assertEqual(attention.tolist(),[[0,1,1,1],[1,1,1,0]])

    def test_complementary(self):
        from marti.capo import modulate
        r = torch.zeros(2,6,6,requires_grad=True)
        with torch.no_grad():
            r[:,0,0] = 1
            r[1,5,:] = 1
        for mode in ('A','B'):
            y = modulate(r,mode)
            self.assertFalse(y.requires_grad)
            self.assertFalse(y[:,1:].any())
            scale = 1 if mode=='A' else 5**.5/6 + 1e-8
            self.assertAlmostEqual(float(y[0,0,0]),2.5/scale)
            self.assertAlmostEqual(float(y[1,0,0]),5/6/scale)
            self.assertAlmostEqual(float(y[0,0,1]),-.5/scale)

    def test_cross_rank_variants(self):
        from marti.capo import modulate
        r=torch.randint(2,(32,6,6))
        for mode in ('A','B'):
            ranks=[[[NS(labels=col.flatten(),task_ids=torch.arange(8).repeat_interleave(6).tolist())]
                    for col in part.unbind(1)] for part in r.chunk(4)]
            counts=assign(ranks,6,6,mode)
            torch.testing.assert_close(counts,r.sum(-1))
            actual=torch.cat([torch.stack([a[0].CAPO_advantage.view(8,6) for a in rank],1) for rank in ranks])
            y=modulate(r,mode)
            torch.testing.assert_close(actual,(y/(y.std(unbiased=False)+1e-8)).float())

    def test_selection_and_merge(self):
        import runpy
        from pathlib import Path
        from marti.capo import survivors
        merger=runpy.run_path(str(Path(__file__).resolve().parents[1]/'marti/evolution/model_merge.py'))['ModelMerger'](NS(model_merge_method='slerp'))
        pops={k:[(i,NS(adapter_state={'w':torch.tensor([float(i)])})) for i in group]
              for k,group in enumerate(([0,1,2],[3,4,5]))}
        step={i:torch.zeros(32,dtype=torch.long) for i in range(6)}
        step[0][:12]=6
        step[1][:11]=6
        step[2][12:16]=6
        result=survivors([step]*3,pops)
        self.assertEqual([i for i,_,_ in result[0]],[0,2])
        self.assertEqual([i for i,_,_ in result[1]],[3,4])
        self.assertEqual(merger._compute_weights(result[0]),[.75,.25])
        self.assertEqual(merger._compute_weights(result[1]),[.5,.5])
        self.assertAlmostEqual(merger.merge_per_population(result)[0]['w'].item(),.5)

    def test_math_provenance(self):
        from scripts.source_rows import math_match
        r = dict(prompt="p",answer="2")
        ref = dict(level="Level 4",solution=r"\boxed{2}")
        index={"p":[("algebra",7,ref)]}
        self.assertTrue(math_match(index,r))
        self.assertEqual(r['source_id'],'algebra/train/7')
        ref['solution'] += r"\boxed{3}"
        self.assertFalse(math_match(index,r))
        ref.update(level="Level 3",solution=r"\boxed{2}")
        self.assertFalse(math_match(index,r))

    def test_eval_isolated(self):
        from maslab.utils.coding import verify_answer
        from marti.verifiers import verify_coding
        self.assertIs(verify_answer,verify_coding.verify_answer)
        with patch.object(verify_coding,'sandbox',side_effect=RuntimeError),self.assertRaises(RuntimeError):
            verify_answer('```python\npass\n```','assert True')

    def test_split_similarity(self):
        from scripts.audit_split import screen
        items=[dict(id='1',prompt='A long enough example question 25?\n\nFunction signature: def fn(x):')]
        held={'test':dict(body='A long enough example question 26?')}
        self.assertEqual(screen(items, held)[0][:2],('1','test'))
        self.assertEqual(screen(items,{'other':dict(body='unrelated')}),[])

    def test_science_reference(self):
        from scripts.training_sources import verified_science
        r=dict(prompt='Problem\n\nThe unit of the answer should be "cm".',answer='0.025')
        ref=dict(category='Physics',answer='2.5e-2 cm')
        self.assertTrue(verified_science(r,ref))
        self.assertFalse(verified_science(r,dict(ref,answer='2.5e-2 m')))
        self.assertFalse(verified_science(r,dict(ref,answer='-2.5e-2 cm')))

    def test_code_reference(self):
        from scripts.training_sources import verified_code
        tests='def test_f():\n    assert f(1)==1'
        ref=dict(gpt_difficulty='hard',test_info=[dict(function_declaration='def f(x):')],
                 test='from solution import f\n'+tests)
        r=dict(answer=tests+'\ntest_f()')
        self.assertTrue(verified_code(r,ref))
        self.assertFalse(verified_code(r,dict(ref,gpt_difficulty='easy')))
        self.assertFalse(verified_code(dict(answer=tests+'\nother()'),ref))

    def test_shared_adam_matches_independent(self):
        from marti.optimizer_slots import PolicySlots
        def build():
            p=torch.nn.Parameter(torch.tensor([1.,-2.]))
            opt=torch.optim.AdamW([p],lr=.013,weight_decay=.03)
            sched=torch.optim.lr_scheduler.ExponentialLR(opt,.91)
            return p,opt,sched

        for stage in (1,3):
            p,opt,sched=build()
            baseline={k:build() for k in 'abc'}
            loaded=p.detach().clone()
            zero=NS(optimizer=opt,refresh_fp32_params=lambda:p.copy_(loaded))
            setattr(zero,'fp32_partitioned_groups_flat' if stage==3 else 'single_partition_of_fp32_groups',[p])
            engine=NS(optimizer=zero,micro_steps=0,gradient_accumulation_steps=lambda:2)
            slots=PolicySlots(engine,sched)
            for i,k in enumerate('abccabacb'):
                ref,ropt,rsched=baseline[k]
                loaded.copy_(ref.detach().bfloat16().float())
                p.data.fill_(999.)
                slots.begin(k)
                torch.testing.assert_close(p,ref,rtol=0,atol=0)
                for weight,optimizer,scheduler in [(p,opt,sched),(ref,ropt,rsched)]:
                    optimizer.zero_grad()
                    weight.grad=torch.tensor([float(i+1),float(ord(k)-98)])
                    optimizer.step()
                    scheduler.step()
                slots.finish(k)
                torch.testing.assert_close(p,ref,rtol=0,atol=0)
                self.assertEqual(sched.get_last_lr(),rsched.get_last_lr())
                for key in ('step','exp_avg','exp_avg_sq'):
                    torch.testing.assert_close(opt.state[p][key],ropt.state[ref][key],rtol=0,atol=0)
            slots.reset('a')
            loaded.fill_(7)
            slots.begin('a')
            self.assertEqual(len(opt.state),0)
            self.assertEqual(p.tolist(),[7.,7.])
            self.assertEqual(sched.get_last_lr(),baseline['a'][2].get_last_lr())
            engine.micro_steps=1
            with self.assertRaises(RuntimeError):
                slots.finish('a')

    def test_supervision_sharding(self):
        from marti.optimizer_slots import sft_shard
        for n in (1,3,10,31,32):
            for world in (1,2,4):
                ranks=[list(sft_shard(n,r,world)) for r in range(world)]
                self.assertEqual(len(set(map(len,ranks))),1)
                self.assertEqual(sorted(i for rank in ranks for i,w in rank if w),list(range(n)))
                self.assertAlmostEqual(sum(w for rank in ranks for i,w in rank)/world,1.)

    def test_nonmutating_broadcast(self):
        from marti.optimizer_slots import merged_weight
        base=torch.randn(8,8,dtype=torch.bfloat16)
        original=base.clone()
        layer=NS(merged=False,disable_adapters=False,active_adapters=['default'],
                 get_delta_weight=lambda k:torch.full_like(base,.03))
        for _ in range(100):
            value=merged_weight(base,layer)
            self.assertFalse(torch.equal(value,base))
        self.assertTrue(torch.equal(base,original))

class FisherChecks(unittest.TestCase):
    def test_boundary_and_ema(self):
        from marti.sensitivity import Sensitivity
        a, b = Sensitivity(.95), Sensitivity(.95)
        p = torch.nn.Parameter(torch.ones(2))
        engine = NS(global_rank=0, module=NS(named_parameters=lambda: [('lora_A.default.weight', p)]),
                    is_gradient_accumulation_boundary=lambda: False)
        a.capture(engine, lambda _: self.fail())
        with self.assertRaises(RuntimeError):
            a.snapshot()
        engine.is_gradient_accumulation_boundary = lambda: True
        a.capture(engine, lambda _: torch.tensor([2., -4.]))
        snap = a.snapshot()
        a.capture(engine, lambda _: torch.tensor([0., 2.]))
        torch.testing.assert_close(snap['lora_A.weight'], torch.tensor([.2,.8]))
        torch.testing.assert_close(a.snapshot()['lora_A.weight'], torch.tensor([.19,.96]))
        with self.assertRaises(RuntimeError):
            b.capture(engine, lambda _: None)
        self.assertEqual(b.steps, 0)

    def test_mutation(self):
        import runpy
        cls = runpy.run_path('marti/evolution/perturbation.py')['GaussianPerturber']
        m = cls(NS(perturbation_noise_scaling='approx_fisher'))
        weights = {'a': torch.tensor([-2.,2.])}
        v = {'a': torch.tensor([1.,4.])}
        scales = m._compute_noise_scales(weights, ['a'], v)
        torch.testing.assert_close(scales['a'], torch.tensor([8/3,4/3]))
        children = m.reproduce(weights,v)
        self.assertTrue(torch.equal(children[0]['a'], weights['a']))
        with self.assertRaises(RuntimeError):
            m.reproduce(weights,{})
        with self.assertRaises(ValueError):
            m.reproduce(weights,{'a':torch.tensor([float('nan'),1.])})
        m.layer_selection = 'top_k_layers'
        m.top_k = 1
        keys = ['m.layers.0.q.weight','m.layers.1.q.weight']
        self.assertEqual(m._select_layers(dict.fromkeys(keys, weights['a']),
                         dict(zip(keys,[v['a'],v['a']/2]))), keys[1:])

class CheckpointChecks(unittest.TestCase):
    def test_roundtrip(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from safetensors.torch import save_file
        from marti.adapter_checkpoint import verify_adapter
        with TemporaryDirectory() as folder:
            expected = {'lora_A.weight': torch.ones(2, 3, dtype=torch.bfloat16)}
            path = Path(folder)/'adapter_model.safetensors'
            save_file(expected, str(path))
            verify_adapter(folder, expected)
            for bad in [torch.empty(0), torch.zeros_like(expected['lora_A.weight']),
                        expected['lora_A.weight'].float()]:
                save_file({'lora_A.weight': bad}, str(path))
                with self.assertRaises(RuntimeError):
                    verify_adapter(folder, expected)

class BenchmarkChecks(unittest.TestCase):
    def test_scoring(self):
        from scripts.benchmark import score
        self.assertEqual(score("GPQA",r"\boxed{B}</think>\boxed{D}","D")[0],1)
        self.assertEqual(score("MMLU",r"\boxed{B} \boxed{X}","B")[0],0)
        self.assertEqual(score("SciBench",r"\boxed{NaN}","2")[0],0)
        with patch("marti.verifiers.verify_coding.verify_answer",
                   return_value={"correct":True,"status":"passed"}) as checker:
            score("MBPP","answer",["import math","assert f(1)","assert f(2)"])
            checker.assert_called_with("answer","import math\nassert f(1)\nassert f(2)",timeout=3.)
            score("HumanEval","answer",{"test":"def check(f): assert f(0)","entry_point":"solve"})
            checker.assert_called_with("answer","def check(f): assert f(0)\ncheck(solve)",timeout=3.)

    def test_replay(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.benchmark import digest, identity, replay
        rows = [dict(source_id=i,query=str(i),gt="A") for i in range(2)]
        for n in (1,3,6):
            meta = dict(seed=42,policies=n)
            with TemporaryDirectory() as directory:
                root = Path(directory)
                for slot in range(6):
                    path = root/f"GPQA.{slot}.jsonl"
                    lines = []
                    for i,r in enumerate(rows):
                        item = identity("GPQA",r,i,slot,n,42)
                        self.assertEqual(item["policy"],slot*n//6)
                        item.update(answer=r"\boxed{A}" if i==slot else "",finish="stop",
                                    run_id=digest(json.dumps(meta,sort_keys=True)))
                        lines.append(json.dumps(item))
                    path.write_text("\n".join(lines))
                def read():
                    return list(replay(root,{"GPQA":rows},meta))[0][-1]
                self.assertEqual(read(),dict(n=2,any6=1.,mean1=1/6,deploy1=.5))
                for bad in (lines[::-1],lines[:1],[lines[0],lines[0]], [lines[0],json.dumps(dict(json.loads(lines[1]),run_id="other"))]):
                    path.write_text("\n".join(bad))
                    with self.assertRaises(ValueError):
                        read()

class SyncChecks(unittest.TestCase):
    def test_text_only(self):
        from marti.models.vllm.wrapper import load_actor_weight
        received = []
        text = NS(config=NS(model_type="qwen3_5_text"),
                  load_weights=lambda weights: received.extend(weights) or {"fused"})
        model = NS(language_model=text,load_weights=lambda weights:self.fail())
        key = "model.layers.0.linear_attn.in_proj_z.weight"
        weight = torch.ones(1)
        load_actor_weight(model,key,weight)
        self.assertEqual(received, [(key,weight)])
        text.load_weights = lambda weights: set()
        with self.assertRaises(RuntimeError):
            load_actor_weight(model,key,weight)

class AblationChecks(unittest.TestCase):
    def test_axes(self):
        from marti.capo import coefficients
        r = torch.tensor([[[0.,0.],[0.,1.]],[[1.,0.],[1.,1.]],[[0.,1.],[1.,0.]]]).double()
        local = r-r.mean(-1,keepdim=True)
        pooled = r-r.mean((1,2),keepdim=True)
        def normalized(x):
            return x/(x.square().mean().sqrt()+1e-8)
        for key in ('original','direct'):
            torch.testing.assert_close(coefficients(r,key), normalized(pooled))
        torch.testing.assert_close(coefficients(r,'without_l1'), pooled)
        torch.testing.assert_close(coefficients(r,'without_l3'), normalized(pooled-local))
        torch.testing.assert_close(coefficients(r,'local_b'), normalized(local))
        with self.assertRaises(ValueError):
            coefficients(r,'lite')
        torch.testing.assert_close(coefficients(r[:,:,:1],'lite'),coefficients(r[:,:,:1],'original'))
        r[2,1]=0
        local = r-r.mean(-1,keepdim=True)
        a = torch.stack([normalized(x) for x in local.unbind(1)],1)
        torch.testing.assert_close(coefficients(r,'local_a'),a)
        g = torch.stack([normalized(x) for x in local.flatten(0,1)]).reshape_as(r)
        torch.testing.assert_close(coefficients(r,'grpo'),g)
        torch.testing.assert_close(coefficients(r,'serial'), normalized(torch.stack([normalized(x) for x in g])))
        between = (r.mean(-1,keepdim=True)-r.mean((1,2),keepdim=True))
        torch.testing.assert_close(coefficients(r,'separate'), normalized(g+torch.stack([normalized(x) for x in between])))
        for key in ('original','local_a','local_b','without_l1','without_l3','grpo','serial','separate'):
            self.assertFalse(coefficients(torch.ones_like(r),key).any())

    def test_random_selection(self):
        from marti.capo import random_survivors
        groups = {k:[(i,None) for i in range(k,k+3)] for k in (0,3)}
        fitness = {i:i/6 for i in range(6)}
        x = random_survivors(groups,fitness,42,8)
        self.assertEqual(x,random_survivors(groups,fitness,42,8))
        for k,selected in x.items():
            self.assertEqual(len(set(i for i,_,_ in selected)),2)
            for i,_,score in selected:
                self.assertIn((i,None),groups[k])
                self.assertEqual(score,fitness[i])

    def test_update_plan(self):
        from marti.capo import update_plan
        for width in (1,2,4):
            for samples,batch,updates in [(6,64,12),(1,32,4)]:
                args=NS(actor_num_nodes=1,actor_num_gpus_per_node=width,
                        micro_train_batch_size=batch//(4*width),rollout_batch_size=32,
                        n_samples_per_prompt=samples,train_batch_size=batch,
                        max_epochs=4,schedule_rollouts=200)
                self.assertEqual(update_plan(args),(updates,200*updates))
                args.micro_train_batch_size+=1
                with self.assertRaises(ValueError):
                    update_plan(args)

    def test_stream_evidence(self):
        from marti.capo import stream_seed,rollout_record
        import runpy
        seed=stream_seed(42,8,"mutation","pop_0")
        self.assertNotEqual(seed,stream_seed(42,8,"mutation","pop_1"))
        m=runpy.run_path("marti/evolution/perturbation.py")["GaussianPerturber"](NS())
        def trial():
            return m.reproduce({"q":torch.arange(64.)},generator=torch.Generator().manual_seed(seed))[1]["q"]
        first=trial()
        torch.randn(128)
        self.assertTrue(torch.equal(first,trial()))
        batch=NS(action_mask=torch.ones(4,2),labels=torch.tensor([1.,0.,1.,1.]),task_ids=[0,0,1,1])
        record=rollout_record(["foo","bar"],[[batch]],["a"],42,1,2)
        self.assertEqual(record["agents"]["a"]["successes"],[1,2])
        self.assertEqual(record["agents"]["a"]["generated_tokens"],8)
        self.assertNotIn("foo",str(record))
        with self.assertRaises(ValueError):
            rollout_record(["foo","bar"],[[batch]],["a"],42,1,3)

class AuditSelection(unittest.TestCase):
    def test_independent_coverage_difference(self):
        from marti.capo import survivors
        from scripts.check_pair import IDS,compare,reconstruct
        populations = {f"pop_{i}":[(aid,None) for aid in IDS[i*3:i*3+3]] for i in range(2)}
        gen = torch.Generator().manual_seed(43)
        for r in [torch.zeros(96,6,dtype=torch.long),torch.full((96,6),6),
                  *(torch.randint(7,(96,6),generator=gen) for _ in range(12))]:
            history=[dict(zip(IDS,step.T)) for step in r.split(32)]
            selected=survivors(history,populations)
            actual={}
            for name,group in selected.items():
                scores=[s for _,_,s in group]
                actual[name]=dict(selected=[aid for aid,_,_ in group],scores=scores,
                                  weights=[s/sum(scores) if sum(scores) else .5 for s in scores])
            want=reconstruct(r.tolist())
            compare(want,actual)
            actual["pop_0"]["weights"][0]+=.01
            with self.assertRaises(ValueError):
                compare(want,actual)

class RewardRegression(unittest.TestCase):
    @unittest.skipUnless(__import__('importlib.util').util.find_spec("math_verify"),"requires math_verify")
    def test_raw_latex_through_reward_allocator(self):
        from marti.verifiers.auto_reward_alloc import MultiAgentRewardAllocation
        alloc=MultiAgentRewardAllocation()
        gold=[r"\frac{-1 + \sqrt{5}}{2}",r"2\sqrt{19}","(100,101)",r"14\pi"]
        histories=[[[dict(assistant=r"\boxed{"+g+"}",turn_id=0)],
                    [dict(assistant=r"\boxed{"+g+r"}</think>\boxed{0}",turn_id=0)]] for g in gold]
        rewards,outcomes=alloc.run(histories,gold,["math"]*len(gold))
        self.assertEqual(rewards.tolist(),[[[1.],[0.]]]*len(gold))
        self.assertEqual(outcomes,[.5]*len(gold))
        flat=[[turns[0] for turns in agents] for agents in histories]
        self.assertEqual(alloc.run(flat,gold,["math"]*len(gold))[1],outcomes)

    def test_checker_completion(self):
        from marti.verifiers import verify_coding
        with patch.object(verify_coding,"sandbox",return_value=["isolated"]), patch.object(verify_coding.subprocess,"run") as run:
            for exitcode in (0,17,23):
                run.return_value=NS(returncode=exitcode)
                self.assertEqual(verify_coding.verify_code("pass","assert True")["correct"],exitcode==23)
            run.return_value=NS(returncode=1)
            with self.assertRaises(RuntimeError):
                verify_coding.verify_code("pass","assert True")

class SeedOrderChecks(unittest.TestCase):
    def test_no_epoch_seed_collision(self):
        from marti.helpers.distributed.distributed_sampler import ResumableRandomSampler
        seen=set()
        for seed in (42,43,44):
            s=ResumableRandomSampler(range(2000),32,seed=seed)
            for epoch in range(4):
                s.set_epoch(epoch)
                order=tuple(s)
                self.assertEqual(len(order),1984)
                self.assertEqual(len(s),len(order))
                self.assertNotIn(order,seen)
                seen.add(order)
                s.set_epoch(epoch,consumed_samples=64)
                self.assertEqual(tuple(s),order[64:])
                self.assertEqual(len(s),1920)

class ActorObjectiveChecks(unittest.TestCase):
    def test_mask_and_sequence_sum(self):
        from marti.models.loss import completion_mask,PolicyLoss
        valid=torch.tensor([[0,0,1],[1,1,1],[0,1,1]],dtype=torch.bool)
        mask=completion_mask(valid,torch.tensor([False,False,True]))
        lp=torch.zeros(3,3,requires_grad=True)
        old=torch.zeros_like(lp).masked_fill(~mask,-1000.)
        loss=PolicyLoss(sum_actions=True)(lp,old,torch.ones_like(lp),mask)
        torch.testing.assert_close(loss,torch.tensor(-4/3))
        loss.backward()
        torch.testing.assert_close(lp.grad,-mask.float()/3)
        with self.assertRaises(ValueError):
            completion_mask(valid,None)

    def test_nonterminal_elite_exclusion(self):
        sample=NS(packed_seq_lens=None,sequences=torch.tensor([[1,2],[1,3]]),
                  attention_mask=torch.ones(2,2),action_mask=torch.ones(2,1),
                  truncated=torch.tensor([True,False]),labels=torch.ones(2),task_ids=[0,0])
        rows=list(trajectories(sample,1))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['sequences'].tolist(),[1,3])

    def test_whiten_matches_expanded_tokens(self):
        from marti.capo import coefficients
        r=torch.tensor([[[0,1],[1,1]],[[0,0],[0,1]]]).double()
        counts=torch.tensor([[[1,2],[2,3]],[[0,4],[3,1]]])
        for variant in ('reinforce','reinforce_baseline'):
            result=coefficients(r,variant,counts)
            x=r if variant=='reinforce' else r-r.mean(-1,keepdim=True)
            for agent in range(2):
                lengths=counts[:,agent].flatten()
                expanded=x[:,agent].flatten().repeat_interleave(lengths)
                expected=(expanded-expanded.mean())/expanded.std(unbiased=False)
                actual=result[:,agent].flatten().repeat_interleave(lengths)
                torch.testing.assert_close(actual,expected)
            self.assertEqual(result[1,0,0],0.)
        with self.assertRaises(ValueError):
            coefficients(r,'reinforce',counts*0)

    def test_chunked_action_logprobs(self):
        from marti.models.model_utils import action_log_probs
        x=torch.randn(2,7,23,requires_grad=True)
        y=torch.randint(23,(2,7))
        got=action_log_probs(x,y,chunk=3)
        expected=x.log_softmax(-1).gather(-1,y[...,None]).squeeze(-1)
        torch.testing.assert_close(got,expected)
        w=torch.randn_like(got)
        torch.testing.assert_close(torch.autograd.grad(got,x,w)[0],torch.autograd.grad(expected,x,w)[0])
        with torch.no_grad():
            torch.testing.assert_close(action_log_probs(x,y,chunk=1),expected)

class MergeChecks(unittest.TestCase):
    def test_ties_common_origin(self):
        import runpy
        cls=runpy.run_path("marti/evolution/model_merge.py")["ModelMerger"]
        merger=cls(NS(model_merge_method="ties",ties_density=.5))
        agents=[NS(population_id="p",adapter_state={"w":torch.full((4,),10.)}) for _ in range(2)]
        merger.capture_initial(agents)
        agents[0].adapter_state["w"].add_(torch.tensor([5.,1.,2.,4.]))
        agents[1].adapter_state["w"].add_(torch.tensor([-3.,2.,8.,1.]))
        selected=[("a",agents[0],1.),("b",agents[1],1.)]
        for order in (selected,selected[::-1]):
            actual=merger.merge_per_population({"p":order})["p"]["w"]
            torch.testing.assert_close(actual,torch.tensor([15.,10.,18.,14.]))
        with self.assertRaises(RuntimeError):
            merger.capture_initial(agents)
        with self.assertRaises(ValueError):
            cls(NS(model_merge_method="ties")).capture_initial(agents)

class ScalingChecks(unittest.TestCase):
    def test_scaling(self):
        from types import SimpleNamespace
        from marti.scaling import LAYOUTS, configure_layout, evaluation_slots
        for p,n in LAYOUTS:
            cfg = SimpleNamespace(population_count=p, agents_per_population=n,
                capo_variant="original", evolution_mode="full", evolution_enabled=True,
                default_agent=SimpleNamespace(pretrain="model"))
            self.assertEqual(evaluation_slots(p,n),(0,1,2,n,n+1,n+2))
            if (p,n)==(2,3):
                continue
            configure_layout(cfg)
            self.assertEqual(len(cfg.agents),p*n)
            self.assertEqual(cfg.gaussian_noise_levels,([0,.01,.02]*2)[:n])
            for i,agent in enumerate(cfg.agents):
                self.assertEqual(agent[f"agent-{i}"]["population"], f"group{i//n}")
            cfg.capo_variant="B"
            with self.assertRaises(ValueError):
                configure_layout(cfg)

class PairedChecks(unittest.TestCase):
    def test_fixed_seed_paired_deltas(self):
        from scripts.paired_results import paired, summary
        import numpy as np
        values = np.zeros((2,3,7,2))
        values[1,0] = [1,.5]
        metrics = summary(*paired(values,np.random.default_rng(42),129))
        self.assertEqual(metrics["any6"]["delta_by_seed"],[1,0,0])
        np.testing.assert_allclose(metrics["mean1"]["question_ci95"],[1/6,1/6])

class VersionedInputChecks(unittest.TestCase):
    def test_retry_after(self):
        from scripts.pinned_source import rate_delay
        from unittest.mock import patch
        self.assertEqual(rate_delay("170",0),170)
        self.assertEqual(rate_delay(None,2),240)
        self.assertEqual(rate_delay("garbage",0),60)
        with patch("scripts.pinned_source.time.time",return_value=0):
            self.assertEqual(rate_delay("Thu, 01 Jan 1970 00:03:00 GMT",0),180)

    def test_weight_digests(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.qwen_files import verify, MODELS
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"tiny"
            path.write_bytes(b"abc")
            for spec in (dict(size=3,sha256=hashlib.sha256(b"abc").hexdigest()),
                         dict(size=3,git_blob=hashlib.sha1(b"blob 3\0abc").hexdigest())):
                path.write_bytes(b"abc")
                verify(path,spec)
                path.write_bytes(b"xyz")
                with self.assertRaises(ValueError):
                    verify(path,spec)
        for size,count in (("4",2),("9",4)):
            shards=[v for k,v in MODELS[size]["files"].items() if k.endswith(".safetensors")]
            self.assertEqual(len(shards),count)
            self.assertTrue(all(len(row["sha256"])==64 for row in shards))

class ScienceReviewChecks(unittest.TestCase):
    def test_reviewed_selection_and_partition(self):
        from scripts.replay_split import INDEX,originals
        import json
        frozen=json.loads(INDEX.read_bytes())
        pool=originals(frozen["manifest"])
        recalculated={
            "07199":42*145/52, "07287":22*1.008/6.02214076e23,
            "20501":.5*1.2*(6**2-3**2),
            "22672":6.67e-11*6e24*800*(1/6.4e6-1/7.4e6),
            "17469":100/4, "39056":4.54/4.468,
            "45674":25/65, "48787":1040/100-9.81,
        }
        parts={s:{key for key,_ in frozen[s]} for s in ("train","test")}
        self.assertFalse(parts["train"] & parts["test"])
        for key,value in recalculated.items():
            row="science-webinstruct-"+key
            self.assertIn(row,parts['train']|parts['test'])
            self.assertAlmostEqual(float(pool[row]['answer']),value,delta=.05*abs(value))
        for key in ("34059","29043","03783","37660","42165","22591","30839","44147"):
            self.assertNotIn("science-webinstruct-"+key,parts["train"]|parts["test"])

class RunRecordChecks(unittest.TestCase):
    def test_reject_incomplete_or_mismatched(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.run_record import audit
        args=dict(rollout_limit='2',population_count='2',agents_per_population='3',
                  n_samples_per_prompt='6',capo_variant='A',evolution_enabled='True',
                  evolution_interval='8',evolution_mode='full')
        args['default_agent.seed']='42'
        with TemporaryDirectory() as temp:
            root=Path(temp)
            records=root/'rollouts'
            records.mkdir()
            (root/'timings').mkdir()
            agents={f'agent-{i}':dict(successes=[2]*32,generated_tokens=192) for i in range(6)}
            for name in agents:
                folder=root/'ckpt'/'step-final'/name
                folder.mkdir(parents=True)
                (folder/'adapter_model.safetensors').write_bytes(b'fixture')
            for step in (1,2):
                with self.assertRaises(ValueError):
                    audit(root,args)
                r=dict(step=step,seed=42,variant='A',evolution='full',repeats=6,agents=agents,prompts=['p']*32)
                (records/f'{step:04}.json').write_text(json.dumps(r))
                timing=dict(step=step,seconds=5,phases=dict(generation_and_scoring=2,preparation=.1,update=2))
                path=root/'timings'/f'{step:04}.json'
                path.write_text(json.dumps(timing))
            result=audit(root,args)
            self.assertEqual(result['phase_seconds']['total'],10)
            self.assertEqual(result['phase_seconds']['update'],4)
            for invalid in (float('nan'), 3, -1):
                path.write_text(json.dumps(dict(timing,seconds=invalid)))
                with self.assertRaises(ValueError):
                    audit(root,args)
            path.write_text(json.dumps(timing))
            self.assertEqual(result['rollout_tokens'],2304)
            self.assertEqual(result['rollout_responses'],2304)
            with self.assertRaises(ValueError):
                audit(root,dict(args,capo_variant='B'))
            with self.assertRaises(ValueError):
                audit(root,dict(args,evolution_interval='2'))

class ReleaseEvidenceChecks(unittest.TestCase):
    def test_status_edit_rejected(self):
        import json,tempfile
        from pathlib import Path
        from scripts.check_split import check
        from scripts.replay_split import INDEX,encode
        with tempfile.TemporaryDirectory() as tmp:
            manifest=json.loads(INDEX.read_bytes())["manifest"]
            manifest.update(status="verified",unresolved=[])
            (Path(tmp)/"manifest.json").write_bytes(encode(manifest))
            with self.assertRaisesRegex(ValueError,"unexpected manifest"):
                check(tmp)

    def test_reference_identity_required(self):
        import json,tempfile
        from pathlib import Path
        from scripts.check_split import LOCK,validate_references
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"eval").mkdir()
            (root/"blended").mkdir()
            items=[]
            for task,count in [("MBPP",500),("HumanEval",164),("KodCode",750)]:
                rows=[dict(source_id=k,task="coding") for k in range(count)]
                if task=="KodCode":
                    (root/"blended"/"train.json").write_text(json.dumps(rows[:600]))
                    (root/"blended"/"test.json").write_text(json.dumps(rows[600:]))
                else:
                    (root/"eval"/(task+".json")).write_text(json.dumps(rows))
                items.extend(dict(task=task,source_id=i,status="passed") for i in range(count))
            path=root/"references-linux.json"
            def write(results,manifest=LOCK):
                path.write_text(json.dumps(dict(results=results,backend="linux",manifest=manifest)))
            write(items)
            self.assertEqual(len(validate_references(root)),64)
            for bad in [items[:-1],items[:-1]+[items[0]],items[:-1]+[dict(items[-1],status="failed")]]:
                write(bad)
                with self.assertRaises(ValueError):
                    validate_references(root)
            write(items,"prior")
            with self.assertRaises(ValueError):
                validate_references(root)

class SinglePopulationChecks(unittest.TestCase):
    def test_six_draws_and_no_singleton_evolution(self):
        from types import SimpleNamespace
        from marti.scaling import configure_layout,validation_draws,evaluation_slots
        from marti.capo import stream_seed
        self.assertEqual(validation_draws(1,1),(0,)*6)
        self.assertEqual(validation_draws(1,3),(0,0,1,1,2,2))
        self.assertEqual(validation_draws(2,6),(0,1,2,6,7,8))
        self.assertEqual(evaluation_slots(1,3),(0,1,2))
        self.assertEqual(len({stream_seed(42,0,"dev/default",i)+j for i in range(6) for j in range(500)}),3000)
        cfg=SimpleNamespace(population_count=1,agents_per_population=1,
            capo_variant="grpo",evolution_mode="none",evolution_enabled=False,
            default_agent=SimpleNamespace(pretrain="model"))
        configure_layout(cfg)
        self.assertEqual(len(cfg.agents),1)
        cfg.evolution_enabled=True
        cfg.evolution_mode="full"
        with self.assertRaises(ValueError):
            configure_layout(cfg)
        cfg.agents_per_population=3
        configure_layout(cfg)
        self.assertEqual(len(cfg.agents),3)
        cfg.capo_variant="B"
        with self.assertRaises(ValueError):
            configure_layout(cfg)
