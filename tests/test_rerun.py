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
