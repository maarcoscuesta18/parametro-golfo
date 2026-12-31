"""Comprobaciones de V5 sin datos de examen ni descargas."""

import contextlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from modeling_qwen_moe import (
    QwenMiniConfig,
    QwenMiniLM,
    adaptive_copy,
    compiled_attention,
    document_blocks,
    lexical_v3,
)
from optim import AdEMAMix, NorMuonV5MoE, router_rate, wsd
from train import V5, backward_step, main, prepare_output, save_resume, v5_schedule
from transformers import AutoModelForCausalLM


def small(**overrides):
    return QwenMiniLM(
        QwenMiniConfig(
            **(
                V5
                | {
                    "vocab_size": 32,
                    "hidden_size": 64,
                    "head_dim": 8,
                    "num_hidden_layers": 4,
                    "num_experts": 6,
                    "expert_size": 16,
                    "shared_size": 32,
                    "ple_dim": 8,
                    "memory_dim": 4,
                    "buckets": 256,
                    "pointer_dim": 8,
                    **overrides,
                }
            )
        )
    )


class TestV5(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.ids = torch.tensor([[1, 4, 7, 4, 7, 5, 1, 4, 7, 4, 7], [1, 8, 8, 8, 1, 1, 1, 7, 7, 9, 6]])

    def test_plan_and_resume_recipe(self):
        with contextlib.redirect_stdout(None):
            cfg = main(["--v5", "--plan"])
            with self.assertRaisesRegex(ValueError, "presupuesto"):
                main(["--v5", "--top-k", "5", "--plan"])
        self.assertEqual((cfg["lote"], cfg["micro"], cfg["pasos"]), (60, 20, 12500))
        self.assertEqual(list(cfg["checkpoints"].values()), [1250, 3125, 6250, 9375, 12500])
        self.assertEqual((cfg["filas_distintas"], cfg["filas_repetidas"]), (500000, 250000))
        self.assertEqual(cfg["activos"], cfg["parametros"] - 18 * 45 * 3 * 224 * 512 - cfg["parametros_tablas"] + 1472)
        self.assertEqual(cfg["flops"], sum(cfg["desglose"].values()))
        self.assertEqual(cfg["desglose"]["atencion"], 6 * 1001 * 384 * 18 * cfg["tokens"])
        self.assertEqual(cfg["desglose"]["flex_recomputacion"], 3 * 1001 * 384 * 18 * cfg["tokens"])
        self.assertEqual(cfg["desglose"]["reserva_teselas"], 9 * (1024 * 1152 - 1000 * 1001) * 384 * 18 * 750000)
        self.assertLess(cfg["flops"], 3e17)
        self.assertLess(cfg["flops_6nd_con_tokens"], 3e17)
        self.assertGreater(cfg["flops_6nd_con_tablas_completas"], 3e17)
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        with tempfile.TemporaryDirectory() as d:
            prepare_output(Path(d), cfg, 0)
            prepare_output(Path(d), cfg, 1)

    def test_causality_eos_and_export(self):
        net = small().eval()
        with torch.no_grad():
            net.suffix_bias.normal_()
            net.distance_bias.normal_()
            net.confidence[-1].weight.normal_(std=0.1)
            for layer in net.layers:
                layer.canon_taps.normal_(std=0.05)
            expected = net(self.ids).logits
            torch.testing.assert_close(expected.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
            for n in (1, 4, 7, 10):
                torch.testing.assert_close(expected[:, :n], net(self.ids[:, :n]).logits)
            torch.testing.assert_close(expected[:, 6:], net(self.ids[:, 6:]).logits)
            torch.testing.assert_close(
                net.objective(self.ids[:, :-1], self.ids[:, 1:]), net(self.ids, labels=self.ids).loss
            )
            with tempfile.TemporaryDirectory() as d:
                net.save_pretrained(d)
                restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
                torch.testing.assert_close(restored(self.ids).logits, expected)

    def test_recency_and_ending_pair(self):
        net = small().eval()
        ids = torch.tensor([[1, 3, 5, 3, 8, 3, 1, 3]])
        keys = lexical_v3(ids, 1, 256, net.forms, extended=True, ending_pair=True)
        self.assertNotEqual(keys[0, 3, 5], keys[0, 5, 5])
        torch.testing.assert_close(keys[0, 1], keys[0, 7])
        doc = ids.eq(1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        pointer = allowed.float() / allowed.sum(-1, keepdim=True)
        logits = torch.zeros(1, ids.size(1), 7)
        logits[..., 1] = 100
        recency = torch.arange(1, 9).float()[None, :] / 10
        copy, _ = adaptive_copy(ids, allowed, pointer, logits, 1, net.confidence, 32, ids, recency)
        torch.testing.assert_close(copy[0, 5, [2, 4]], torch.tensor([0.375, 0.625]))
        torch.testing.assert_close(copy[0, -1], pointer[0, -1])
        torch.testing.assert_close(copy.sum(-1), torch.ones_like(ids, dtype=torch.float))

    def test_anchors_and_skips(self):
        net = small().eval()
        values, sources, inputs, outputs = [], [], [], []

        def capture(layer, args, result):
            sources.append(args[7])
            inputs.append(args[0])
            outputs.append(result[0])
            values.append(result[1])

        for layer in net.layers:
            layer.register_forward_hook(capture)
        with torch.no_grad():
            net.lexmid.weight.zero_()
            for skip in net.skips:
                skip.fill_(1)
            net(self.ids)
        self.assertIs(sources[1], values[0])
        self.assertIs(sources[3], values[2])
        torch.testing.assert_close(inputs[2], outputs[1] + inputs[1])
        torch.testing.assert_close(inputs[3], outputs[2] + inputs[0])

    def test_routing_and_schedule(self):
        net = small()
        moe = net.layers[0].moe
        moe._load_counts.fill_(10)
        moe._weighted_counts.copy_(torch.tensor([30, 0, 0, 10, 10, 10]))
        net.update_router_bias(0.005)
        expected = torch.tensor([1.24, 0.88, 0.88, 1, 1, 1])
        torch.testing.assert_close(net.router_load[0], expected)
        torch.testing.assert_close(moe.router_bias, 0.005 * (1 - expected))
        self.assertFalse(moe._weighted_counts.any())
        self.assertEqual(router_rate(11251, 12500, 0.005, False, 0.4), 0)
        self.assertAlmostEqual(wsd(12499, 12500, 0.01, 0.4, 0.005), 0.005)
        for i, lex, residual in [(0, 0.1, 0.02), (8333, 0.1, 0.02), (8334, 0.14, 0.03), (11250, 0.05, 0)]:
            z = v5_schedule(net, i, 12500, 60, 0.4)
            self.assertEqual(
                (net.lex_dropout, moe.routed_dropout, net.layers[0].resid_dropout), (lex, residual, residual)
            )
            self.assertAlmostEqual(z, 1e-4 * min(1, (12499 - i) / 5000))
        self.assertEqual(v5_schedule(net, 12499, 12500, 60, 0.4), 0)

    def test_optimizers(self):
        net = small()
        opt = NorMuonV5MoE(net, batch=60)
        muon = [id(p) for ps in opt.groups.values() for p in ps]
        adam = [id(p) for g in opt.adam.param_groups for p in g["params"]]
        mix = [id(p) for g in opt.mix.param_groups for p in g["params"]]
        self.assertCountEqual(muon + adam + mix, [id(p) for p in net.parameters()])
        for p in (
            net.lexproj.weight,
            net.mid_gate.weight,
            net.lexmid.weight,
            net.layers[0].ple_gate.weight,
            net.layers[0].ple_proj.weight,
            net.pointer.weight,
            net.layers[0].moe.shared_gu,
        ):
            self.assertIn(id(p), muon)
        self.assertIn(("pointer", (32, 64), 3), opt.groups)
        for p in (net.lexical.weight, net.ple.weight, net.tokens.weight, net.layers[0].moe.router.weight):
            self.assertIn(id(p), adam)
        for p in (net.head.weight, net.distance_bias, net.gate.weight, net.layers[0].soft_xsa):
            self.assertIn(id(p), mix)

    def test_mix_and_cautious_decay(self):
        p = torch.nn.Parameter(torch.ones(2))
        mix = AdEMAMix([{"params": [p], "peak": 0.01, "weight_decay": 0.02}], 0.96)
        p.grad = torch.tensor([0.1, -0.2])
        mix.step(0, 1.0)
        torch.testing.assert_close(p, torch.tensor([0.9898, 1.0098]))
        net = small()
        opt = NorMuonV5MoE(net, wd_muon=0.03)
        for p in net.parameters():
            p.grad = torch.zeros_like(p)
        w = net.layers[0].moe.shared_down
        with torch.no_grad():
            w.fill_(1)
            w.grad[0, 0, 0], w.grad[0, 1, 1] = 1, -1
        opt.step(50, 100)
        self.assertAlmostEqual(float(w[0, 0, 0].detach() + w[0, 1, 1].detach()), 2 - 0.03 * 0.01, places=6)
        self.assertEqual(w[0, 2, 2].item(), 1)

    def test_bf16_and_exact_resume(self):
        net = small()
        opt = NorMuonV5MoE(net, batch=60)
        batch = torch.cat([self.ids, torch.tensor([[4], [14]])], -1)

        def step(model, optimizer, i):
            torch.manual_seed(101 + i)
            model.zero_grad(set_to_none=True)
            z = v5_schedule(model, i, 12500, 60, 0.4)
            losses = backward_step(model, batch, 1, 0, 1, torch.device("cpu"), True, 0.005, with_lang=True, z_coef=z)
            self.assertTrue(losses.isfinite().all() and losses[2] > 0)
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
            optimizer.step(i, 12500)
            model.update_router_bias(0.005)

        step(net, opt, 0)
        with tempfile.TemporaryDirectory() as d:
            save_resume(Path(d), {"model": net.state_dict(), "opt": opt.state_dict()})
            saved = torch.load(Path(d) / "resume.pt", weights_only=True)
        other = small()
        other.load_state_dict(saved["model"])
        other_opt = NorMuonV5MoE(other, batch=60)
        other_opt.load_state_dict(saved["opt"])
        step(net, opt, 1)
        step(other, other_opt, 1)
        torch.testing.assert_close(net.state_dict(), other.state_dict(), rtol=0, atol=0)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        "Se necesita CUDA con BF16 nativo",
    )
    def test_cuda_flex_gqa(self):
        q, k, v = [
            torch.randn(2, h, 1000, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for h in (6, 2, 2)
        ]
        for split in (199, 857):
            doc = torch.zeros(2, 1000, device="cuda", dtype=torch.long)
            doc[0, split:] = 1
            out = compiled_attention()(q, k, v, block_mask=document_blocks(doc), enable_gqa=True)
            with torch.no_grad():
                mask = (doc[:, :, None] == doc[:, None, :]).tril()[:, None]
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=mask, enable_gqa=True)
                torch.testing.assert_close(out.float(), ref, atol=0.02, rtol=0.03)
            grads = torch.autograd.grad(out.float().square().mean(), (q, k, v))
            self.assertTrue(all(g.isfinite().all() for g in grads))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
