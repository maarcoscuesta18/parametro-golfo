"""Ablaciones, causalidad, exportación y calibración de V5.3 en CPU."""

import contextlib
import math
import tempfile
import unittest
from unittest.mock import patch

import torch
from modeling_qwen_moe import PrefixMemory, rotate_streams
from optim import NorMuonV5MoE
from test_v51 import small_v51
from train import TOKENIZER, backward_step, boundary_rules, ema_weight, main, pilot_controls
from transformers import AutoModelForCausalLM


def small_v53(**kwargs):
    config = dict(v52=True, v53=True, dual_residual=True, boundary_prior=True, prefix_bits=19,
                  calibrated_prefix=True, fast_ema=True, lex_dropout=0)
    return small_v51(**(config | kwargs))


class TestV53(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_budget_controls(self):
        with contextlib.redirect_stdout(None):
            base = main(["--v52", "--plan"])
            full = main(["--v53", "--plan", "--micro", "12"])
            dual = main(["--v53", "--plan", "--dual-residual"])
            pilot = main(["--v53", "--pilot-v51", "--plan"])
            legacy = main(["--v53", "--plan", "--legacy-prefix", "--no-boundary-prior",
                           "--no-fast-ema"])
            none = main(["--v53", "--plan", "--no-prefix-memory"])
            with self.assertRaises(ValueError):
                main(["--v52", "--plan", "--legacy-prefix"])
            with self.assertRaises(ValueError):
                main(["--v53", "--plan", "--no-prefix-memory", "--legacy-prefix"])
        self.assertTrue(dual["doble_residuo"])
        self.assertFalse(full["doble_residuo"])
        self.assertLess(dual["flops"], 3e17)
        self.assertNotEqual(dual["salida"], full["salida"])
        self.assertEqual(full["tokens"], base["tokens"])
        self.assertEqual(full["checkpoints"], base["checkpoints"])
        self.assertEqual(full["bytes_memoria_prefijos"], 384 * 2**20)
        self.assertEqual(full["bytes_tabla_bpe"], 32 * 2**20)
        self.assertLess(full["flops"], 3e17)
        self.assertEqual(full["flops"], sum(full["desglose"].values()))
        self.assertEqual(base["flops"], legacy["flops"])
        self.assertNotEqual(base["salida"], legacy["salida"])
        self.assertEqual(pilot["arquitectura"], "qwen-mini-moe-v53_pilot")
        self.assertEqual(pilot["tokens"], 60_000_000)
        self.assertNotIn("calibracion_prefijos", none["desglose"])

    def test_rotation_and_neutral_start(self):
        x, y = torch.randn(2, 4, 8), torch.randn(2, 4, 8)
        a, b = rotate_streams(x, y, torch.randn(8))
        torch.testing.assert_close(a.square() + b.square(), x.square() + y.square())
        control = small_v53(dual_residual=False).eval()
        net = small_v53().eval()
        result = net.load_state_dict(control.state_dict(), strict=False)
        self.assertEqual(result.missing_keys, ["stream_angles"])
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        torch.testing.assert_close(net(ids).logits, control(ids).logits)

    def test_ema_weights(self):
        self.assertEqual(ema_weight(1, 1, 0.002, True), 1)
        self.assertEqual(ema_weight(20, 1, 0.002, False), 0.05)
        for step in (125, 5000, 9000):
            expected = 1 - math.prod(1 - max(10 / (t + 9), 0.002) for t in range(step - 3, step + 1))
            self.assertAlmostEqual(ema_weight(step, 4, 0.002, True), expected)
        self.assertAlmostEqual(ema_weight(12500, 1, 0.015, True), 0.015)

    def test_candidates_and_streaks(self):
        mem = PrefixMemory(19, 8, 1, True)
        row = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9]])
        mem.observe(row, 0)
        ids = row[:, :-1]
        self.assertFalse(mem.lookup(ids, torch.tensor([0]))[-1].any())
        candidate, votes, seen, hit = mem.lookup(ids, torch.tensor([1]))
        self.assertEqual(hit[0, 3, :, 0].tolist(), [True, True, False])
        self.assertTrue(candidate[0, -1].eq(9).all())
        self.assertTrue(hit[0, -1].all())
        scores = torch.zeros(1, ids.size(1), 32)
        zeros = torch.zeros_like(votes)
        features = mem.evidence(scores, ids, candidate, votes, seen, hit, zeros, zeros)
        self.assertEqual(features[0, -1, 0, 0, 8].item(), 1)
        self.assertEqual(features[0, -1, 0, 0, 7].item(), 1)
        self.assertEqual(features[0, 2, 0, 0, 8].item(), 0)
        # Tras un empate se recupera el último candidato con cero votos.
        mem.observe(torch.tensor([[3, 4, 11]]), 0)
        pred, votes, _, hit = mem.lookup(ids, torch.tensor([1]))
        self.assertEqual(pred[0, 2, 0, 0].item(), 11)
        self.assertTrue(hit[0, 2, 0, 0])
        self.assertEqual(votes[0, 2, 0, 0].item(), 0)

    def test_calibration_shift_and_missing_bank(self):
        mem = PrefixMemory(19, 8, 1, True)
        mem.observe(torch.tensor([[2, 3, 4, 5, 6]]), 0)
        ids = torch.tensor([[2, 3, 4, 5]])
        logits = torch.randn(1, 4, 12)
        hidden = torch.randn(1, 4, 8)
        single = mem(logits.clone(), hidden, ids, torch.tensor([1]))
        both = mem(logits.clone(), hidden, ids, None)
        torch.testing.assert_close(single, both)
        torch.testing.assert_close(mem(logits + 3, hidden, ids, None), both + 3)
        self.assertLessEqual((both - logits).abs().sum(-1).max().item(), 8.00001)
        self.assertGreater((both - logits).abs().max().item(), 0)

    def test_official_byte_rules(self):
        import json
        vocab = json.loads(TOKENIZER.read_bytes())["model"]["vocab"]
        rules = boundary_rules(TOKENIZER)
        self.assertEqual(tuple(rules.shape), (16384, 2048))
        self.assertFalse(rules[:2].any())
        self.assertFalse((rules[:, 0] & 3).any())

        def banned(left, right):
            a, b = vocab[left], vocab[right]
            return bool((rules[a, b // 8] >> (b % 8)) & 1)

        self.assertTrue(banned("Ġd", "e"))
        self.assertTrue(banned("a", "©"))
        self.assertFalse(banned("Ã", "©"))
        self.assertTrue(banned("Ã", "a"))
        self.assertFalse(banned("e", "n"))  # Excepción conservadora para contracciones.

    def test_pilot_restores_state(self):
        net = small_v53().eval()
        original = net.config.to_dict()

        def read_flags(model, *args):
            return model.config.boundary_prior, model.config.prefix_bits

        with patch("train.pilot_validation", side_effect=read_flags):
            result = pilot_controls(net, None, None, "cpu", 1)
        self.assertEqual(result["sin_boundary_prior"], (False, 19))
        self.assertEqual(result["sin_prefix_bits"], (True, 0))
        self.assertEqual(net.config.to_dict(), original)
        with patch("train.pilot_validation", side_effect=ValueError("test")):
            with self.assertRaises(ValueError):
                pilot_controls(net, None, None, "cpu", 1)
        self.assertEqual(net.config.to_dict(), original)

    def test_gradient_and_export(self):
        net = small_v53()
        rows = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]] * 2)
        net.prefix.observe(rows, 0)
        opt = NorMuonV5MoE(net, batch=2, ns_experts=5, ns_trunk=5)
        loss = backward_step(net, rows, 1, 0, 1, torch.device("cpu"), True, 0.002, z_coef=0.0001)
        self.assertTrue(loss.isfinite().all())
        for p in (net.stream_angles, net.prefix.score[-1].weight):
            self.assertGreater(p.grad.abs().sum().item(), 0)
        opt.step(0, 100)
        net.update_router_bias()
        ids = rows[:1].repeat(1, 2)
        net.eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as d:
            raw = net(ids).logits
            net.forbidden[3, 0] = 1 << 4
            output = net(ids).logits
            self.assertLess(output[0, 2, 4].item(), raw[0, 2, 4].item() - 5)
            torch.testing.assert_close(output.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
            torch.testing.assert_close(output[:, :8], output[:, 8:])
            torch.testing.assert_close(output[:, :6], net(ids[:, :6]).logits)
            torch.testing.assert_close(net(ids[:, :1]).logits, output[:, :1])
            torch.testing.assert_close(net.objective(ids[:, :-1], ids[:, 1:]),
                                       -output[:, :-1].gather(-1, ids[:, 1:, None]).mean())
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored(ids).logits, output)
