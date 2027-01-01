"""V5.4: plan completo, memoria exacta, exportación y tiempo de sesión."""

import contextlib
import tempfile
import unittest

import torch
from modeling_qwen_moe import PrefixMemory
from optim import NorMuonV5MoE
from test_v53 import small_v53
from train import TrainingClock, backward_step, main
from transformers import AutoModelForCausalLM


class TestV54(unittest.TestCase):
    def test_plan_and_resume_identity(self):
        with contextlib.redirect_stdout(None):
            full = main(["--v54", "--plan"])
            timed = main(["--v54", "--plan", "--train-seconds", "900"])
            old = main(["--v53", "--plan"])
            with self.assertRaises(ValueError):
                main(["--v54", "--train-seconds", "0", "--plan"])
        self.assertEqual(full, timed)
        self.assertNotEqual(full["salida"], old["salida"])
        self.assertEqual(full["arquitectura"], "qwen-mini-moe-v54")
        self.assertEqual((full["num_experts"], full["expert_size"], full["top_k"]), (144, 176, 5))
        self.assertTrue(full["doble_residuo"])
        self.assertEqual(full["longitudes_prefijo"], [2, 3, 4, 6, 8])
        self.assertEqual(full["bytes_memoria_prefijos"], 896 * 2**20)
        self.assertEqual(full["filas_repetidas"], 250000)
        self.assertEqual(full["lote"], 50)
        self.assertEqual(full["tokens"], 750000000)
        self.assertEqual(list(full["checkpoints"].values()), [1500, 3750, 7500, 11250, 15000])
        self.assertEqual(full["flops"], sum(full["desglose"].values()))
        self.assertLess(full["flops"], 3e17)

    def test_budget_excludes_warmup_and_drive(self):
        for seconds, pause in ((20000, True), (24000, False)):
            clock = TrainingClock(seconds, 1500)
            self.assertFalse(clock.pause(1550, 15000, 500, False))
            with contextlib.redirect_stdout(None):
                self.assertEqual(clock.pause(1700, 15000, 740, False), pause)
        clock = TrainingClock(500, 1400)
        self.assertFalse(clock.pause(1450, 15000, 100, False))
        self.assertFalse(clock.pause(1500, 15000, 110, True))
        self.assertFalse(clock.pause(1600, 15000, 490, False))
        self.assertTrue(clock.pause(1625, 15000, 501, False))
        self.assertFalse(clock.pause(15000, 15000, 501, True))

    def test_exact_banks_and_document_boundaries(self):
        mem = PrefixMemory(19, 8, 1, True, True)
        row = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 16383, 11]])
        mem.observe(row, 1)
        ids = row[:, :-1]
        self.assertFalse(mem.lookup(ids, torch.tensor([1]))[-1].any())
        candidates, _, _, hit = mem.lookup(ids, torch.tensor([0]))
        for i, size in enumerate(mem.lengths):
            self.assertFalse(hit[0, :size-1, i].any())
            self.assertTrue(hit[0, size-1:, i].all())
        self.assertTrue((candidates[0, -1] == 11).all())
        self.assertTrue(mem.lookup(ids)[-1][0, -1, :, 1].all())
        self.assertFalse(mem.lookup(ids[:, :1])[-1].any())
        changed = ids.clone()
        changed[0, 0] = 1
        self.assertEqual(mem.lookup(changed)[-1][0, -1, :, 1].tolist(), [True]*4 + [False])
        changed[0, 2] = 1
        self.assertFalse(mem.lookup(changed)[-1][0, -1, 3:].any())
        # Una colisión completa de la clave de 56 bits no debe reutilizar votos.
        index = mem.addresses(ids)[0][0, -1, -1] + mem.stride
        mem.slots[index + mem.extra_offset] ^= 1
        self.assertFalse(mem.lookup(ids)[-1][0, -1, -1].any())
        mem.observe(row, 1)
        self.assertEqual(mem.lookup(ids)[2][0, -1, -1, 1].item(), 1)

    def test_step_and_checkpoint(self):
        torch.manual_seed(101)
        net = small_v53(v54=True)
        batch = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] * 2)
        net.prefix.observe(batch, 0)
        opt = NorMuonV5MoE(net, batch=2, ns_experts=5, ns_trunk=5)
        loss = backward_step(net, batch, 1, 0, 1, torch.device("cpu"), True, 0.002, z_coef=0.0001)
        self.assertTrue(loss.isfinite().all())
        self.assertGreater(net.prefix.score[-1].weight.grad.abs().sum().item(), 0)
        opt.step(0, 100)
        net.eval()
        with torch.no_grad(), tempfile.TemporaryDirectory() as path:
            ids = batch[:1]
            output = net(ids).logits
            torch.testing.assert_close(output[:, :8], net(ids[:, :8]).logits)
            torch.testing.assert_close(output.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
            net.save_pretrained(path)
            loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
            torch.testing.assert_close(loaded(ids).logits, output)
