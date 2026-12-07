"""CPU checks for the exact original recurrence and differentiable finite unroll."""
import unittest
import torch
import torch.nn.functional as F
from campaign import DAME

class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(901);torch.set_num_threads(2)
        self.x=torch.rand(4,10,310)
        self.model=DAME('dame',cuda=False).eval()
    def test_literal_original_formula(self):
        o=self.model(self.x);wm,w1,w2,s=o['weights'];z=o['z'][0]
        expected=F.linear(o['R']+s*F.linear(F.gelu(F.linear(z,w1,self.model.g1.bias)),w2,self.model.g2.bias),wm,self.model.mu.bias)
        self.assertTrue(torch.allclose(expected,o['z'][1],atol=1e-6,rtol=1e-5))
        self.assertEqual(len(o['z']),5)
        self.assertLess(float(o['gamma'].detach()),1)
    def test_full_unroll_feedback_gradient(self):
        o=self.model(self.x);o['z'][-1].square().mean().backward()
        self.assertGreater(float(self.model.g2.weight.grad.norm()),0)
        self.assertTrue(torch.isfinite(self.model.g1.weight.grad).all())
    def test_zero_feedback_ablation(self):
        other=DAME('zero_feedback',cuda=False).eval();other.load_state_dict(self.model.state_dict())
        o=other(self.x)
        self.assertTrue(all(torch.equal(o['z'][1],v) for v in o['z'][2:]))
    def test_broyden_first_step(self):
        other=DAME('broyden',cuda=False).eval();other.load_state_dict(self.model.state_dict())
        self.assertTrue(torch.allclose(self.model(self.x)['z'][1],other(self.x)['z'][1],atol=1e-6,rtol=1e-5))

if __name__=='__main__':unittest.main()
