"""Controles de V5.2 en CPU. No se lee el examen ni el corpus."""

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from modeling_qwen_moe import PrefixMemory
from optim import NorMuonV5MoE
from test_v51 import small_v51
from train import backward_step, export_weights, main, update_prefix
from transformers import AutoModelForCausalLM


def small_v52():
    return small_v51(v52=True, prefix_bits=19, blend_075=0.2, lex_dropout=0)


class TestV52(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_plan_and_controls(self):
        with contextlib.redirect_stdout(None):
            control = main(["--v51", "--plan"])
            full = main(["--v52", "--plan", "--micro", "12"])
            plain = main(["--v52", "--plan", "--no-prefix-memory", "--no-blend"])
            pilot = main(["--v52", "--plan", "--pilot-v51"])
            with self.assertRaises(ValueError):
                main(["--v51", "--plan", "--no-blend"])
            with self.assertRaises(ValueError):
                main(["--v52", "--plan", "--expert-size", "208"])
        self.assertEqual(control["flops"], 294199138640400000)
        self.assertEqual(full["tokens"], 750000000)
        self.assertEqual(full["checkpoints"], control["checkpoints"])
        self.assertEqual((full["ns_trunk"], full["ns_experts"]), (5, 5))
        self.assertEqual((full["num_experts"], full["top_k"], full["expert_size"]), (128, 5, 192))
        self.assertLess(full["flops"], 3e17)
        self.assertEqual(full["flops"], sum(full["desglose"].values()))
        self.assertEqual(full["bytes_memoria_prefijos"], 256 * 2**20)
        self.assertNotIn("memoria_prefijos", plain["desglose"])
        self.assertNotEqual(full["salida"], plain["salida"])
        self.assertEqual(pilot["mezcla_ck075"], 0)
        self.assertEqual(pilot["etapa"], "piloto")

    def test_cross_fit_votes_and_atomic_batch(self):
        mem = PrefixMemory(19, 8, 1)
        with torch.no_grad():
            mem.score[0].weight.fill_(0.1)
            mem.score[-1].weight.fill_(0.1)
            mem.context.weight.zero_()
        ids = torch.tensor([[2, 3, 4, 5]])

        def query(parity):
            bank = None if parity is None else torch.tensor([parity])
            return mem(torch.zeros(1, 4, 32), torch.zeros(1, 4, 8), ids, bank)

        self.assertFalse(query(1).any())
        mem.observe(torch.tensor([[2, 3, 4, 5, 6], [1, 1, 1, 1, 1], [2, 3, 4, 5, 7]]), 0)
        # Una fila repetida nunca consulta su propia partición.
        self.assertFalse(query(0).any())
        self.assertEqual(query(1)[0, -1].argmax().item(), 7)
        self.assertGreater(query(1)[0, -1, 7].item(), 0)
        torch.testing.assert_close(query(None), query(1) / 2)
        mem.observe(torch.tensor([[2, 3, 4, 5, 6]]), 0)
        self.assertFalse(query(1)[0, -1].any())
        mem.eval()
        with self.assertRaises(RuntimeError):
            mem.observe(ids, 0)

    def test_eos_and_tag_collision(self):
        mem = PrefixMemory(19, 8, 1)
        ids = torch.tensor([[16383, 16383, 16383, 16383, 1, 2, 3, 4, 5]])
        idx, tag, valid = mem.addresses(ids)
        self.assertEqual(valid[0, 4:].tolist(), [[False, False], [False, False], [True, False],
                                                [True, False], [True, True]])
        with torch.no_grad():
            mem.score[-1].weight.fill_(0.1)
            mem.slots[idx[0, 3, 1]] = ((tag[0, 3, 1] ^ 1) << 26) | (1 << 20) | (1 << 14) | 7
        logits = mem(torch.zeros(1, 9, 32), torch.zeros(1, 9, 8), ids, None)
        self.assertFalse(logits.any())

    def test_shard_boundary(self):
        net = small_v52()
        rows = torch.tensor([[2, 3, 4, 5, 6, 0, 4], [6, 7, 8, 9, 10, 0, 4]])
        with patch("train.T", 4), patch("train.SHARD_ROWS", 4):
            update_prefix(net, rows, 3, "cpu")
            self.assertEqual(net.prefix.slots.count_nonzero().item(), 4)
            before = net.prefix.slots.clone()
            update_prefix(net, rows, 4, "cpu")
            torch.testing.assert_close(net.prefix.slots, before)

    def test_training_causality_and_hf_reload(self):
        net = small_v52()
        rows = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]] * 2)
        net.prefix.observe(rows, 0)
        opt = NorMuonV5MoE(net, batch=2, ns_experts=5, ns_trunk=5)
        loss = backward_step(net, rows, 1, 0, 1, torch.device("cpu"), True, 0.002, z_coef=0.0001)
        self.assertTrue(loss.isfinite().all())
        self.assertGreater(net.prefix.score[-1].weight.grad.abs().sum().item(), 0)
        opt.step(0, 100)
        net.update_router_bias()
        net.eval()
        ids = rows[:1].repeat(1, 2)
        with torch.no_grad(), tempfile.TemporaryDirectory() as d:
            output = net(ids).logits
            self.assertTrue(output.isfinite().all())
            torch.testing.assert_close(output[:, :8], output[:, 8:])
            torch.testing.assert_close(output[:, :6], net(ids[:, :6]).logits)
            torch.testing.assert_close(net.objective(ids[:, :-1], ids[:, 1:]),
                                       -output[:, :-1].gather(-1, ids[:, 1:, None]).mean())
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored(ids).logits, output)

    def test_interpolation_only_trainable_and_idempotent(self):
        net = small_v52()
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            out = Path(d)
            net.head.weight.zero_()
            net.save_pretrained(out / "ck_075")
            net.head.weight.fill_(1)
            net.layers[0].moe.router_bias.fill_(7)
            net.prefix.observe(torch.tensor([[2, 3, 4]]), 0)
            ema = net.state_dict()
            self.assertIs(export_weights(out, "ck_050", net, ema), ema)
            for _ in range(2):
                result = export_weights(out, "ck_100", net, ema)
                torch.testing.assert_close(result["head.weight"], torch.full_like(net.head.weight, 0.8))
                self.assertTrue(ema["head.weight"].eq(1).all())
                self.assertTrue(result["layers.0.moe.router_bias"].eq(7).all())
                self.assertTrue(result["prefix.slots"].any())
