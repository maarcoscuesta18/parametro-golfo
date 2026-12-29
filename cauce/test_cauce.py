"""Pruebas locales. No descargan ni entrenan con el examen."""
import copy
import math
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from train import T, CauceConfig, CauceLM, Optim, budget, configuration, plan


class CauceTests(unittest.TestCase):
    libre = False
    lexico = False
    muon2f = False

    def setUp(self):
        torch.manual_seed(101)
        self.model = CauceLM(CauceConfig(vocab_size=32, hidden_size=64, head_dim=16, num_hidden_layers=2,
                                         intermediate_size=128, pointer=16, tie_word_embeddings=not self.libre,
                                         xsa=self.libre, gated=self.libre, pairs=128 if self.lexico else 0))
        self.ids = torch.tensor([[1, 4, 7, 4, 7, 8, 1, 1], [1, 8, 8, 8, 1, 7, 7, 9]])

    def test_causal(self):
        logits = self.model(self.ids).logits
        for n in (1, 3, 6):
            torch.testing.assert_close(logits[:, :n], self.model(self.ids[:, :n]).logits)
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
        _, copy_dist, _ = self.model.distributions(self.ids)
        self.assertEqual(copy_dist[1, 4:, :4].count_nonzero().item(), 0)
        self.assertEqual(copy_dist.triu(1).count_nonzero().item(), 0)

    def test_objective(self):
        loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        torch.testing.assert_close(loss, self.model(self.ids, labels=self.ids).loss)
        loss.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in self.model.parameters()))
        Optim(self.model, muon2f=self.muon2f).step(0, 5000)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_export(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            self.assertEqual(net.tokens.weight is net.head.weight, not self.libre)
            torch.testing.assert_close(net(self.ids).logits, self.model(self.ids).logits)

    def test_budget(self):
        batch, steps, cuts = plan(self.libre, self.lexico)
        with torch.device("meta"):
            net = CauceLM(configuration(self.libre, self.lexico))
            cost = budget(net, Optim(net, batch, muon2f=self.muon2f))
        self.assertLessEqual(cost["flops_6nd"], 3 * 10**17)
        self.assertLessEqual(cost["flops"], 3 * 10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual([i * batch * T for i in cuts], [p * 5_000_000 for p in (10, 25, 50, 75, 100)])


class LibreTests(CauceTests):
    libre = True


class LexicoTests(LibreTests):
    lexico = True

    def test_ema(self):
        state = self.model.state_dict()
        ema = {k: torch.zeros_like(v) for k, v in state.items()}
        torch._foreach_lerp_(list(ema.values()), list(state.values()), .5)
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d, state_dict=ema)
            net = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            for name, value in net.state_dict().items():
                torch.testing.assert_close(value, .5 * state[name])


class LexicoMuon2FTests(LexicoTests):
    muon2f = True

    def test_saves_flops_over_vanilla(self):
        batch, _, _ = plan(True, True)
        with torch.device("meta"):
            net = CauceLM(configuration(True, True))
            vanilla = budget(net, Optim(net, batch, muon2f=False))
            v6 = budget(net, Optim(net, batch, muon2f=True))
        self.assertLess(v6["flops"], vanilla["flops"])
        self.assertAlmostEqual(v6["flops"] / 1e15, 295.282, delta=0.05)

    def test_resume_determinism(self):
        net_a = copy.deepcopy(self.model)
        net_b = copy.deepcopy(self.model)
        opt_a = Optim(net_a, batch=25, muon2f=True, seed=101)
        opt_b = Optim(net_b, batch=25, muon2f=True, seed=101)

        for step in range(4):
            net_a.zero_grad(set_to_none=True)
            net_a.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_a.step(step, 20000)

        for step in range(2):
            net_b.zero_grad(set_to_none=True)
            net_b.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_b.step(step, 20000)

        saved_model = copy.deepcopy(net_b.state_dict())
        saved_opt = copy.deepcopy(opt_b.state_dict())

        net_c = copy.deepcopy(self.model)
        net_c.load_state_dict(saved_model)
        opt_c = Optim(net_c, batch=25, muon2f=True, seed=101)
        opt_c.load_state_dict(saved_opt)
        for step in range(2, 4):
            net_c.zero_grad(set_to_none=True)
            net_c.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            opt_c.step(step, 20000)

        for k in net_a.state_dict():
            torch.testing.assert_close(net_a.state_dict()[k], net_c.state_dict()[k])

    def test_zero_grad_and_beta2_scaling(self):
        opt = Optim(self.model, batch=25, muon2f=True)
        self.assertAlmostEqual(opt.beta2, 0.95 ** (25 / 64), places=6)
        self.assertEqual(opt.lr_matriz, 0.0018)
        for p in self.model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step(0, 20000)
        self.assertTrue(all(p.isfinite().all() for p in self.model.parameters()))
        self.assertTrue(math.isfinite(self.model(self.ids).logits.sum().item()))


if __name__ == "__main__":
    unittest.main()
