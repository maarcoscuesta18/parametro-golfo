"""Pruebas locales de Cauce-MoE + 100% NorMuon V5."""
import copy
import math
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from modeling_cauce_moe import CauceMoEConfig, CauceMoELM
from optim import NorMuonV5MoE
from train import T, budget, param_counts, plan


class CauceMoETests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.cfg = CauceMoEConfig(
            vocab_size=32, hidden_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            shared_size=64, num_experts=4, top_k=2, expert_size=48,
            pointer_heads=2, pointer_dim=8, pairs=128,
        )
        self.model = CauceMoELM(self.cfg)
        self.ids = torch.tensor([[1, 4, 7, 4, 7, 8, 1, 1], [1, 8, 8, 8, 1, 7, 7, 9]])

    def test_causal(self):
        self.model.eval()
        logits = self.model(self.ids).logits
        for n in (1, 3, 6):
            torch.testing.assert_close(logits[:, :n], self.model(self.ids[:, :n]).logits)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
        _, copy_dist, _ = self.model.distributions(self.ids)
        self.assertEqual(copy_dist[1, 4:, :4].count_nonzero().item(), 0)
        self.assertEqual(copy_dist.triu(1).count_nonzero().item(), 0)

    def test_objective_and_normuon_v5_step(self):
        loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        torch.testing.assert_close(loss, self.model(self.ids, labels=self.ids).loss)
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))
        opt = NorMuonV5MoE(self.model, batch=25)
        opt.step(0, 20000)
        load_stats = self.model.update_router_bias(1e-3)
        self.assertIsNotNone(load_stats)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_100pct_block_and_expert_coverage(self):
        opt = NorMuonV5MoE(self.model, batch=25)
        muon_ids = {id(p) for ps in opt.groups.values() for p in ps}
        for layer in self.model.layers:
            for p in (layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight,
                      layer.proj.weight, layer.moe.shared_up.weight, layer.moe.shared_down.weight,
                      layer.moe.w_up, layer.moe.w_down):
                self.assertIn(id(p), muon_ids)

    def test_export_and_ema(self):
        state = self.model.state_dict()
        ema = {k: torch.zeros_like(v) for k, v in state.items()}
        torch._foreach_lerp_(list(ema.values()), list(state.values()), 0.5)
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d, state_dict=ema)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            for k, v in net.state_dict().items():
                torch.testing.assert_close(v, 0.5 * state[k])
            self.assertTrue(net(self.ids).logits.isfinite().all())

    def test_budget_default_full_model(self):
        batch, steps, cuts = plan(25)
        with torch.device("meta"):
            net = CauceMoELM(CauceMoEConfig())
            opt = NorMuonV5MoE(net, batch)
            cost = budget(net, opt, batch)
            total, active = param_counts(net)
        self.assertEqual(total, cost["parametros"])
        self.assertEqual(active, cost["activos"])
        self.assertGreater(total, 2.5 * active)
        self.assertLessEqual(cost["flops_6nd_activos"], 3 * 10**17)
        self.assertLessEqual(cost["flops"], 3 * 10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual([i * batch * T for i in cuts], [p * 5_000_000 for p in (10, 25, 50, 75, 100)])

    def test_resume_determinism(self):
        net_a = copy.deepcopy(self.model)
        net_b = copy.deepcopy(self.model)
        opt_a = NorMuonV5MoE(net_a, batch=25, seed=101)
        opt_b = NorMuonV5MoE(net_b, batch=25, seed=101)

        for step in range(4):
            net_a.zero_grad(set_to_none=True)
            net_a.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_a.step(step, 20000)
            net_a.update_router_bias(1e-3)

        for step in range(2):
            net_b.zero_grad(set_to_none=True)
            net_b.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_b.step(step, 20000)
            net_b.update_router_bias(1e-3)

        saved_model = copy.deepcopy(net_b.state_dict())
        saved_opt = copy.deepcopy(opt_b.state_dict())

        net_c = copy.deepcopy(self.model)
        net_c.load_state_dict(saved_model)
        opt_c = NorMuonV5MoE(net_c, batch=25, seed=101)
        opt_c.load_state_dict(saved_opt)

        for step in range(2, 4):
            net_c.zero_grad(set_to_none=True)
            net_c.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_c.step(step, 20000)
            net_c.update_router_bias(1e-3)

        for k in net_a.state_dict():
            torch.testing.assert_close(net_a.state_dict()[k], net_c.state_dict()[k])

    def test_zero_grad_expert_safety(self):
        opt = NorMuonV5MoE(self.model, batch=25)
        for p in self.model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step(0, 20000)
        self.assertTrue(all(p.isfinite().all() for p in self.model.parameters()))
        self.assertTrue(math.isfinite(self.model(self.ids).logits.sum().item()))


if __name__ == "__main__":
    unittest.main()
