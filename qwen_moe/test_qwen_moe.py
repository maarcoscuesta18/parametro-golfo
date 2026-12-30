"""Pruebas locales de Qwen Mini MoE + NorMuon V5."""

import contextlib
import copy
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import sparse_pilot
import torch
import torch.distributed as dist
import torch.nn.functional as F
from modeling_qwen_moe import (
    QwenMiniConfig,
    QwenMiniLM,
    adaptive_copy,
    canon,
    dispatch_experts,
    dispatch_packed,
    grouped_experts,
    lexical_ids,
    lexical_v3,
    router_error,
    suffix_copy,
)
from optim import NorMuonV5MoE, distributed_ns, orthogonalize, router_rate, wsd
from pilot import ARMS
from sparse_pilot import choose_recipe, require_a100
from torch.nn.parallel import DistributedDataParallel
from train import (
    SPARSE_TRIALS,
    TOKENIZER,
    TUNED,
    V2_TRIALS,
    T,
    backward_step,
    budget,
    digest,
    main,
    microbatch,
    param_counts,
    plan,
    prepare_output,
    save_resume,
    sync_router,
    token_forms,
    training_batches,
    trim_log,
)
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast


def ddp_worker(rank, store, cfg, batch):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store)
    try:
        torch.manual_seed(101)
        net = QwenMiniLM(cfg)
        ddp = DistributedDataParallel(net, broadcast_buffers=False)
        ref = copy.deepcopy(net)
        device = torch.device("cpu")
        loss = backward_step(ddp, batch, 1, rank, 2, device, False, cfg.aux_loss_coef)
        dist.all_reduce(loss)
        expected = backward_step(ref, batch, 1, 0, 1, device, False, cfg.aux_loss_coef)
        torch.testing.assert_close(loss, expected)
        for p, q in zip(net.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
        stats = sync_router(net, 2, 0.001, True)
        assert stats == sync_router(ref, 1, 0.001, True)
        for left, right in zip(net.layers, ref.layers):
            torch.testing.assert_close(left.moe.router_bias, right.moe.router_bias)
            assert not left.moe._load_counts.any()
        # Compara NS repartido y local sobre exactamente los mismos gradientes.
        for p, q in zip(net.parameters(), ref.parameters()):
            q.grad = p.grad.clone()
        NorMuonV5MoE(net, world=2).step(0, 12500)
        NorMuonV5MoE(ref).step(0, 12500)
        for p, q in zip(net.parameters(), ref.parameters()):
            torch.testing.assert_close(p, q)
    finally:
        dist.destroy_process_group()


class QwenMiniTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.cfg = QwenMiniConfig(
            vocab_size=32,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            top_k=2,
            expert_size=48,
            pointer_heads=2,
            pointer_dim=8,
            buckets=128,
            memory_dim=8,
            ple_dim=8,
        )
        self.model = QwenMiniLM(self.cfg)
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
        load_stats = self.model.update_router_bias(1e-3, log=True)
        self.assertIsNotNone(load_stats)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_100pct_block_and_expert_coverage(self):
        opt = NorMuonV5MoE(self.model, batch=25)
        muon_ids = {id(p) for ps in opt.groups.values() for p in ps}
        for layer in self.model.layers:
            self.assertNotIn(id(layer.moe.router.weight), muon_ids)
            for p in (
                layer.q_proj.weight,
                layer.k_proj.weight,
                layer.v_proj.weight,
                layer.proj.weight,
                layer.moe.w_gate,
                layer.moe.w_up,
                layer.moe.w_down,
            ):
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
        batch, steps, cuts = plan()
        self.assertEqual((batch, steps), (40, 12500))
        self.assertEqual(cuts, {1250: 10, 3125: 25, 6250: 50, 9375: 75, 12500: 100})
        with torch.device("meta"):
            net = QwenMiniLM(QwenMiniConfig())
            opt = NorMuonV5MoE(net, batch)
            cost = budget(net, opt, batch)
            total, active = param_counts(net)
            for world in (1, 2, 4, 5, 8):
                distributed = budget(net, NorMuonV5MoE(net, world=world))
                self.assertLessEqual(distributed["flops"], 300 * 10**15)
            with self.assertRaises(ValueError):
                budget(net, NorMuonV5MoE(net, 25), 25)
            with self.assertRaises(ValueError):
                budget(net, NorMuonV5MoE(net, 5), 5)
        self.assertEqual(total, cost["parametros"])
        self.assertEqual(active, cost["activos"])
        self.assertEqual((total, active), (342991620, 95265540))
        self.assertLessEqual(cost["flops_6nd_activos"], 3 * 10**17)
        self.assertLessEqual(cost["flops"], 3 * 10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual(sum(cost["desglose"].values()), cost["flops"])
        self.assertEqual(cost["desglose"]["flash_recomputacion"], 4_612_608_000_000_000)
        self.assertEqual(microbatch(40, 4, None), 10)
        self.assertEqual(microbatch(40, 1, None), 20)
        self.assertEqual([i * batch * T for i in cuts], [p * 5_000_000 for p in (10, 25, 50, 75, 100)])

    def test_sparse_budget_and_control(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            base = main(["--plan"])
            sparse = main(["--plan", "--sparse"])
            control = main(["--plan", "--sparse", "--adam-only"])
            with self.assertRaisesRegex(ValueError, "presupuesto"):
                main(["--plan", "--sparse", "--top-k", "4"])
            with self.assertRaisesRegex(ValueError, "hasta"):
                main(["--plan", "--sparse", "--hasta", "42001"])
        self.assertNotEqual(base["salida"], sparse["salida"])
        self.assertNotEqual(sparse["salida"], control["salida"])
        self.assertEqual(len(base["sha256_parquet"]), 1)
        self.assertEqual(base["filas"], 500_000)
        for cfg in (sparse, control):
            self.assertEqual((cfg["parametros"], cfg["activos"]), (139_627_908, 29_035_908))
            self.assertEqual((cfg["num_experts"], cfg["top_k"]), (32, 2))
            self.assertEqual((cfg["filas"], cfg["contexto"], cfg["tokens"]), (1_680_000, 1000, 1_680_000_000))
            self.assertEqual(len(cfg["sha256_parquet"]), 1)
            self.assertEqual(cfg["parquet"], "data/train-00000-of-00004.parquet")
            self.assertEqual((cfg["filas_distintas"], cfg["filas_repetidas"]), (500_000, 1_180_000))
            self.assertEqual(
                [c["filas_repetidas"] for c in cfg["filas_por_corte"].values()],
                [0, 0, 340_000, 760_000, 1_180_000],
            )
            self.assertEqual(cfg["pasos"], 42_000)
            self.assertEqual(cfg["checkpoints"], {f"ck_{p:03}": 420 * p for p in (10, 25, 50, 75, 100)})
            self.assertEqual(cfg["flops"], sum(cfg["desglose"].values()))
            self.assertLessEqual(max(cfg["flops"], cfg["flops_6nd_activos"]), 3 * 10**17)
        self.assertGreater(sparse["flops"], control["flops"])

    def test_v2_budget_and_recipes(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            args = ["--plan", "--v2"]
            base = main(args)
            self.assertEqual((base["parametros"], base["activos"]), (201_868_292, 53_232_644))
            self.assertEqual((base["num_experts"], base["top_k"], base["expert_size"]), (16, 2, 576))
            self.assertEqual((base["capas"], base["ancho"], base["cabezas"], base["kv_cabezas"]), (12, 512, 8, 4))
            self.assertEqual((base["tokens"], base["pasos"], base["contexto"]), (864_000_000, 21600, 1000))
            self.assertEqual(base["checkpoints"], {f"ck_{p:03}": 216 * p for p in (10, 25, 50, 75, 100)})
            self.assertEqual(
                [x["filas_repetidas"] for x in base["filas_por_corte"].values()], [0, 0, 0, 148_000, 364_000]
            )
            self.assertEqual(base["flops"], 290_894_369_231_030_400)
            self.assertEqual(base["flops_6nd_activos"], 275_958_026_496_000_000)
            self.assertEqual(base, main(args + ["--recipe", "balanced_decay"]))
            self.assertNotEqual(
                base["salida"], main(["--plan", "--sparse", "--recipe", "balanced_decay"])["salida"]
            )
            for name, settings in V2_TRIALS.items():
                with self.subTest(name=name):
                    cfg = main(args + ["--recipe", name, "--micro", "40"])
                    for key, value in settings.items():
                        field = {"aux": "aux_loss_coef", "gamma": "router_gamma", "taper": "router_taper"}.get(
                            key, key
                        )
                        self.assertEqual(cfg["wsd"][field] if field in cfg["wsd"] else cfg[field], value)
                    self.assertLessEqual(max(cfg["flops"], cfg["flops_6nd_activos"]), 3 * 10**17)
                    self.assertEqual(cfg["flops"], sum(cfg["desglose"].values()))
            control = main(args + ["--adam-only"])
            self.assertEqual(control["checkpoints"], base["checkpoints"])
            self.assertEqual(control["desglose"]["normuon_ns"], 0)
            self.assertLess(main(args + ["--recipe", "ns2"])["flops"], base["flops"])
            with self.assertRaisesRegex(ValueError, "presupuesto"):
                main(args + ["--top-k", "3"])
            with self.assertRaisesRegex(ValueError, "hasta"):
                main(args + ["--hasta", "21601"])

    def model_v3(self):
        cfg = copy.deepcopy(self.cfg)
        cfg.v3 = cfg.packed_experts = True
        cfg.lex_dropout = 0.1
        return QwenMiniLM(cfg)

    def model_v31(self):
        cfg = self.model_v3().config
        cfg.v31 = True
        cfg.lex_dropout = 0
        return QwenMiniLM(cfg)

    def test_v4_budget_and_control(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            cfg = main(["--v4", "--plan"])
            control = main(["--v4", "--router-sign", "--plan"])
            self.assertEqual((cfg["capas"], cfg["num_experts"], cfg["top_k"]), (16, 32, 3))
            self.assertEqual((cfg["filas_distintas"], cfg["filas_repetidas"]), (500_000, 180_000))
            self.assertEqual(cfg["tokens"], 680_000_000)
            self.assertEqual(cfg["bancos_lexicos"], 8)
            self.assertTrue(cfg["mezcla_conjunta"])
            self.assertEqual(list(cfg["checkpoints"].values()), [1700, 4250, 8500, 12750, 17000])
            self.assertLess(max(cfg["flops"], cfg["flops_6nd_activos"]), 3e17)
            self.assertEqual(cfg["flops"], control["flops"])
            self.assertNotEqual(cfg["salida"], control["salida"])
            self.assertEqual((cfg["control_router"], control["control_router"]), ("integral", "signo"))
            with self.assertRaises(ValueError):
                main(["--v31", "--router-sign", "--plan"])
            with patch("train.V4_ROWS", 750_400), self.assertRaisesRegex(ValueError, "750"):
                main(["--v4", "--plan"])

    def test_v41_router_and_resume(self):
        cfg = self.model_v31().config
        cfg.v4 = cfg.v41 = cfg.integral_router = True
        cfg.top_k = 3
        net = QwenMiniLM(cfg)
        moe = net.layers[0].moe
        opt = NorMuonV5MoE(net)
        with torch.no_grad():
            idx, weights, logits = moe.route(torch.randn(12, cfg.hidden_size))
            sigmoid = logits.gather(-1, idx).sigmoid()
            torch.testing.assert_close(weights, sigmoid / sigmoid.sum(-1, keepdim=True))
        ids = self.ids
        net.objective(ids[:, :-1], ids[:, 1:]).backward()
        self.assertEqual(moe.router_center.count_nonzero(), 0)
        expected = moe._input_sum.clone() * (0.02 / (ids[:, :-1].numel()))
        opt.step(0, 1000)
        sync_router(net, 1, 0.005, True)
        torch.testing.assert_close(moe.router_center, expected)
        self.assertEqual(moe._input_sum.count_nonzero(), 0)
        self.assertFalse(torch.equal(net.expert_load_ema, torch.ones_like(net.expert_load_ema)))
        for g in opt.adam.param_groups:
            self.assertAlmostEqual(g["lr"], g["peak"] * wsd(0, 1000, *opt.schedules[g["schedule"]]))
        resumed = QwenMiniLM(cfg)
        other = NorMuonV5MoE(resumed)
        resumed.load_state_dict(net.state_dict())
        other.load_state_dict(copy.deepcopy(opt.state_dict()))
        for model, optimizer in ((net, opt), (resumed, other)):
            model.zero_grad()
            model.objective(ids[:, :-1], ids[:, 1:]).backward()
            optimizer.step(1, 1000)
            sync_router(model, 1, 0.005, False)
        torch.testing.assert_close(net.state_dict(), resumed.state_dict())
        net.eval()
        torch.testing.assert_close(net(ids).logits[:1, :5], net(ids[:1, :5]).logits)

    def test_v41_expert_cap_and_ns(self):
        for shape in ((3, 8, 16), (4, 16, 8), (2, 8, 8)):
            x = torch.randn(shape)
            torch.testing.assert_close(orthogonalize(x, 5, reuse=True), orthogonalize(x, 5))
        cfg = self.model_v31().config
        cfg.v4 = cfg.v41 = cfg.integral_router = True
        net = QwenMiniLM(cfg)
        net.expert_load_ema[:, 0] = 0.001
        opt = NorMuonV5MoE(net, wd_muon=0, lr_experts=1.0)
        for p in net.parameters():
            p.grad = torch.randn_like(p)
        p = net.layers[0].moe.w_gate_up
        p.grad[0].zero_()
        before = p.detach().clone()
        opt.step(50, 100)
        ratios = (p - before).norm(dim=(-1, -2)) / before.norm(dim=(-1, -2))
        self.assertEqual(ratios[0], 0)
        torch.testing.assert_close(ratios[1:], torch.full_like(ratios[1:], 0.04))

    def test_v4_memory_and_mixture(self):
        cfg = self.model_v31().config
        cfg.v4 = cfg.integral_router = True
        net = QwenMiniLM(cfg)
        net.forms[12, 0] = 2
        ids = torch.tensor([[2, 3, 9, 12, 3, 9, 1, 12, 3]])
        keys = lexical_v3(ids, 1, cfg.buckets, net.forms, extended=True)
        self.assertEqual(keys.shape[-1], 8)
        torch.testing.assert_close(keys[:, 6:], lexical_v3(ids[:, 6:], 1, cfg.buckets, net.forms, extended=True))
        with torch.no_grad():
            net.suffix_gate.weight.zero_()
            net.confidence[-1].weight.normal_(std=0.1)
        net.eval()
        logits = net(ids).logits
        torch.testing.assert_close(logits.logsumexp(-1), torch.zeros_like(ids, dtype=torch.float))
        torch.testing.assert_close(net(ids[:, :5]).logits, logits[:, :5])
        torch.testing.assert_close(net.objective(ids[:, :-1], ids[:, 1:]), net(ids, labels=ids).loss)
        _, mass, _ = net.distributions(ids)
        self.assertGreater(mass[0, 4, 2].item(), 0.3)
        self.assertFalse(mass[0, 8, :6].any())
        net.train()
        net.objective(ids[:, :-1], ids[:, 1:]).backward()
        for p in (net.bank_gate.weight, net.confidence[0].weight, net.suffix_gate.weight):
            self.assertTrue(p.grad.isfinite().all() and p.grad.abs().sum() > 0)
        with tempfile.TemporaryDirectory() as d:
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored(ids).logits, logits)

    def test_integral_router(self):
        raw = torch.tensor([[10, 10, 10, 10], [40, 0, 0, 0]])
        weighted = torch.tensor([[4., 8., 12., 16.], [40., 0., 0., 0.]])
        error = router_error(raw, weighted)
        torch.testing.assert_close(error[0], torch.tensor([0.3, 0.1, -0.1, -0.3]))
        torch.testing.assert_close(error.mean(1), torch.zeros(2))
        torch.testing.assert_close(error, router_error(raw * 2, weighted * 7))
        net = self.model_v31()
        net.config.integral_router = True
        moe = net.layers[0].moe
        moe._load_counts.copy_(raw[0])
        moe._weighted_counts.copy_(weighted[0])
        stats = net.update_router_bias(0.005, log=True)
        torch.testing.assert_close(moe.router_bias, error[0] * 0.005)
        self.assertAlmostEqual(stats["max_media_ponderada_por_capa"][0], 1.6)
        self.assertEqual(moe._weighted_counts.sum(), 0)
        net.update_router_bias(0)
        net.eval()
        logits = net(self.ids).logits
        torch.testing.assert_close(logits[:1, :5], net(self.ids[:1, :5]).logits)
        torch.testing.assert_close(moe.router_bias, error[0] * 0.005)

    def test_v31_budget(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            plain = main(["--v31", "--plan"])
            ple = main(["--v31", "--plan", "--muon-ple"])
            self.assertGreater(ple["flops"], plain["flops"])
            self.assertLess(max(ple["flops"], ple["flops_6nd_activos"]), 3e17)
            self.assertEqual(ple["sufijos"], [1, 2, 3, 4, 6])
            self.assertNotEqual(ple["salida"], plain["salida"])
            with self.assertRaises(ValueError):
                main(["--v31", "--plan", "--muon-ple", "--adam-only"])

    def test_v31_copy(self):
        net = self.model_v31()
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 7, 1, 7]])
        doc = ids.eq(1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        pointer = allowed.float() / allowed.sum(-1, keepdim=True)
        logits = torch.zeros(1, ids.size(1), 6)
        logits[..., -1] = 100
        copied, _ = adaptive_copy(ids, allowed, pointer, logits, 1, net.confidence, 32)
        torch.testing.assert_close(copied[0, 12, 6], torch.tensor(1.0))
        torch.testing.assert_close(copied[0, -1], pointer[0, -1])
        net.eval()
        torch.nn.init.normal_(net.confidence.weight, std=0.1)
        out = net(ids).logits
        for n in (1, 6, 9, 13):
            torch.testing.assert_close(out[:, :n], net(ids[:, :n]).logits)
        torch.testing.assert_close(out.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
        with tempfile.TemporaryDirectory() as d:
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored(ids).logits, out)

    def test_v31_global_weights(self):
        net = self.model_v31()
        batch = torch.cat([self.ids, torch.tensor([[4], [14]])], dim=1)
        with torch.no_grad():
            loss = torch.stack([net.objective(row[:, :-1], row[:, 1:]) for row in self.ids.split(1)])
            w = batch[:, -1].float().sqrt()
            expected = (loss * w).sum() / w.sum()
        for micro in (1, 2):
            net.zero_grad()
            actual = backward_step(net, batch, micro, 0, 1, torch.device("cpu"), False, 0, with_lang=True)
            torch.testing.assert_close(actual[0], expected)
            self.assertTrue(net.value_mix.grad.abs().sum() > 0)
            self.assertTrue(net.confidence.weight.grad.abs().sum() > 0)

    def test_v31_ple_resume(self):
        net = self.model_v31()
        opt = NorMuonV5MoE(net, muon_ple=True, max_ratio=0.1)
        self.assertFalse(any(net.ple.weight is p for g in opt.adam.param_groups for p in g["params"]))
        net.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
        before = net.ple.weight.detach().clone()
        opt.step(0, 100)
        self.assertFalse(torch.equal(net.ple.weight[4], before[4]))
        ref = copy.deepcopy(net)
        resumed = NorMuonV5MoE(ref, muon_ple=True, max_ratio=0.1)
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
        before = net.ple.weight.detach().clone()
        for model, optimizer in ((net, opt), (ref, resumed)):
            model.zero_grad()
            model.objective(self.ids[1:, :-1], self.ids[1:, 1:]).backward()
            optimizer.step(1, 100)
            self.assertTrue(torch.equal(before[4], model.ple.weight[4]))
        for a, b in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(a, b)

    def test_v3_plan(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            args = ["--v3", "--plan"]
            plan40 = main(args + ["--micro", "40"])
            plan20 = main(args + ["--micro", "20"])
            self.assertEqual(plan40["flops"], plan20["flops"])
            self.assertEqual(plan40["desglose"], plan20["desglose"])
            self.assertEqual(plan40["parametros"], 182_194_436)
            self.assertEqual(plan40["activos"], 66_588_932)
            self.assertEqual(plan40["parametros"] - plan40["activos"], 14 * 14 * 3 * 384 * 512)
            self.assertEqual(plan40["flops"], sum(plan40["desglose"].values()))
            self.assertEqual(plan40["flops_6nd_activos"], 6 * 66_588_932 * 720_000_000)
            self.assertLessEqual(max(plan40["flops"], plan40["flops_6nd_activos"]), 3 * 10**17)
            self.assertEqual(plan40["checkpoints"], {f"ck_{p:03}": 180 * p for p in (10, 25, 50, 75, 100)})
            self.assertEqual(
                [x["filas_repetidas"] for x in plan40["filas_por_corte"].values()], [0, 0, 0, 40_000, 220_000]
            )
            self.assertEqual(plan40["pesos_router"], {"es": 4, "ca": 14, "gl": 14, "eu": 14})
            self.assertEqual(plan40["aux_loss_coef"], 0.005)
            self.assertEqual(plan40["expertos_compartidos"], 1)
            with self.assertRaisesRegex(ValueError, "presupuesto"):
                main(args + ["--top-k", "3"])
            with self.assertRaisesRegex(ValueError, "hasta"):
                main(args + ["--hasta", "18001"])

    def test_v3_suffix_reference(self):
        ids = torch.tensor([[1, 5, 6, 8, 5, 6, 8, 5, 6, 1, 5, 6, 8, 5, 6]])
        t = ids.size(1)
        doc = ids.eq(1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        ptr = torch.eye(t).unsqueeze(0)
        logits = torch.zeros(1, t, 4, requires_grad=True)
        copy = suffix_copy(ids, allowed, ptr, logits, 1)
        ref = ptr.clone()
        seq = ids[0].tolist()
        for i in range(t):
            start = max(j for j in range(i + 1) if seq[j] == 1) + 1
            branches = 1
            for n in (1, 2, 3):
                hits = [j for j in range(start + n, i + 1) if seq[j - n : j] == seq[i + 1 - n : i + 1]]
                if hits:
                    ref[0, i, hits] += 1 / len(hits)
                    branches += 1
            ref[0, i] /= branches
        torch.testing.assert_close(copy, ref)
        copy.square().sum().backward()
        self.assertTrue(logits.grad.isfinite().all() and logits.grad.any())

    def test_v3_lexical_and_canon_boundaries(self):
        tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>")
        forms = token_forms(tok)
        self.assertEqual(forms.shape, (16384, 2))
        self.assertEqual(forms[1].tolist(), [1, 1])
        self.assertLess(len(forms[:, 1].unique()), len(forms[:, 0].unique()))
        ids = torch.tensor([[2, 3, 5, 1, 7, 9, 10], [4, 6, 9, 1, 7, 9, 10]])
        keys = lexical_v3(ids, 1, 65536, forms)
        torch.testing.assert_close(keys[0, 3:], keys[1, 3:])
        torch.testing.assert_close(keys // 65536, torch.arange(6).expand_as(keys))
        x = ids.float().unsqueeze(-1)
        y = canon(x, torch.ones(2, 1), ids.ne(1).unsqueeze(-1))
        torch.testing.assert_close(y[0, 3:, 0], torch.tensor([1.0, 8.0, 17.0, 26.0]))
        torch.testing.assert_close(y[0, 3:], y[1, 3:])

    def test_v3_training_export_and_causality(self):
        net = self.model_v3()
        net.forms[8] = torch.tensor([7, 6])
        opt = NorMuonV5MoE(net)
        inputs = torch.cat([self.ids, torch.tensor([[4], [14]])], dim=1)
        loss = backward_step(net, inputs, 2, 0, 1, torch.device("cpu"), False, 0.005, with_lang=True)
        self.assertTrue(loss.isfinite().all())
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
        for layer in net.layers:
            self.assertTrue(layer.moe.w_down.grad[-1].any())
            self.assertTrue(layer.moe.w_gate_up.grad[-2:].any())
            self.assertTrue(layer.canon_taps.grad.any())
            self.assertEqual(layer.moe._weighted_counts.sum().item(), (4 + 14) * 7 * 2)
        opt.step(0, 18000)
        net.update_router_bias(0.005)
        net.eval()
        logits = net(self.ids).logits
        torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(self.ids, dtype=torch.float))
        torch.testing.assert_close(
            net.objective(self.ids[:, :-1], self.ids[:, 1:]), net(self.ids, labels=self.ids).loss
        )
        for n in (1, 2, 5, 7):
            torch.testing.assert_close(logits[:1, :n], net(self.ids[:1, :n]).logits)
        with tempfile.TemporaryDirectory() as d:
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored.forms, net.forms)
            torch.testing.assert_close(restored(self.ids).logits, logits)

    def test_v3_router_weights_and_raw_counts(self):
        net = self.model_v3()
        moe = net.layers[0].moe
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[:, 0] = torch.tensor([2.0, 1.0, -1.0, -2.0])
        z = torch.ones(2, 4, 64)
        z[1].neg_()
        moe(z, [], torch.tensor([4.0, 14.0]))
        stats = net.update_router_bias(0.005, log=True)
        self.assertEqual(stats["asignaciones_por_capa"][0], [4, 4, 4, 4])
        torch.testing.assert_close(moe.router_bias, torch.tensor([0.005, 0.005, -0.005, -0.005]))
        self.assertFalse(moe._weighted_counts.any())

    def test_pilot_hardware(self):
        with patch("torch.cuda.is_available", return_value=False), self.assertRaises(RuntimeError):
            require_a100()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_name", return_value="GTX 1060") as name,
            patch("torch.cuda.is_bf16_supported", return_value=False) as bf16,
        ):
            with self.assertRaises(RuntimeError):
                require_a100()
            name.return_value = "NVIDIA A100-SXM4-40GB"
            with self.assertRaises(RuntimeError):
                require_a100()
            bf16.return_value = True
            require_a100()
            bf16.assert_called_with(including_emulation=False)

    def test_selection_uses_new_blocks_and_both_confirmations(self):
        calls = []
        delta = [-0.1, -0.02, -0.03]

        def run(name, seed, block):
            calls.append((name, seed, block))
            loss = 5 + (delta[block] if name == "higher" else 0)
            if name == "lower":
                return {"probe_nll": 4.0, "min_experts": 15, "median_peak": 15.0}
            return {"probe_nll": loss, "min_experts": 16, "median_peak": 2.0}

        result = choose_recipe(run, 101)
        self.assertEqual(result["recipe"], "higher")
        self.assertEqual(len(calls), len(V2_TRIALS) + 4)
        self.assertEqual(
            calls[-4:],
            [("balanced_decay", 202, 1), ("higher", 202, 1), ("balanced_decay", 303, 2), ("higher", 303, 2)],
        )
        delta[2] = 0.001
        self.assertEqual(choose_recipe(run, 101)["recipe"], "balanced_decay")

    def test_pilot_cache_and_split(self):
        def fake_trial(train, fresh, name, seed, micro):
            self.assertEqual(list(train), list(range(8640)))
            start = 8640 + 400 * ((seed - 101) // 101)
            self.assertEqual(list(fresh), list(range(start, start + 400)))
            return {
                "arm": name,
                "seed": seed,
                "min_experts": 16,
                "median_peak": 2,
                "probe_nll": 5 if name == "higher" else 6,
            }

        with (
            tempfile.TemporaryDirectory() as d,
            patch("sys.argv", ["sparse_pilot.py", "--salida", d]),
            patch("sparse_pilot.require_a100"),
            patch("torch.cuda.get_device_name", return_value="mock"),
            patch("sparse_pilot.rows", side_effect=range) as data,
            patch("sparse_pilot.trial", side_effect=fake_trial) as trial,
            patch("builtins.print"),
        ):
            sparse_pilot.main()
            self.assertEqual(trial.call_count, len(V2_TRIALS) + 4)
            self.assertEqual(json.loads((Path(d) / "selection.json").read_text())["recipe"], "higher")
            sparse_pilot.main()
            data.assert_called_once_with(9840)
            self.assertEqual(trial.call_count, len(V2_TRIALS) + 4)
            with patch("sys.argv", ["sparse_pilot.py", "--salida", d, "--reuse-only"]):
                sparse_pilot.main()
                (Path(d) / "higher-s303.json").unlink()
                with self.assertRaisesRegex(ValueError, "Falta"):
                    sparse_pilot.main()
                self.assertEqual(trial.call_count, len(V2_TRIALS) + 4)
            sparse_pilot.main()
            self.assertEqual(trial.call_count, len(V2_TRIALS) + 5)
            with (
                patch("sys.argv", ["sparse_pilot.py", "--salida", d, "--micro", "10"]),
                self.assertRaisesRegex(ValueError, "incompatibles"),
            ):
                sparse_pilot.main()

    def test_all_sparse_plans(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            for name, changes in SPARSE_TRIALS.items():
                with self.subTest(name=name):
                    cfg = main(["--plan", "--sparse", "--recipe", name])
                    for key, value in (TUNED | changes).items():
                        field = {"aux": "aux_loss_coef", "gamma": "router_gamma", "taper": "router_taper"}.get(
                            key, key
                        )
                        self.assertEqual(cfg["wsd"][field] if field in cfg["wsd"] else cfg[field], value)
                    self.assertLessEqual(max(cfg["flops"], cfg["flops_6nd_activos"]), 3 * 10**17)

    def test_sparse_recipe(self):
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            earlier = main(["--plan", "--sparse", "--recipe", "inherited"])
            current = main(["--plan", "--sparse", "--recipe", "fast_router"])
            manual = main(
                [
                    "--plan",
                    "--sparse",
                    "--recipe",
                    "fast_router",
                    "--lr-router",
                    ".002",
                    "--lr-experts",
                    ".009",
                    "--lr-muon",
                    ".014",
                    "--wd-muon",
                    ".005",
                    "--router-gamma",
                    ".001",
                    "--aux-loss",
                    ".006",
                ]
            )
        self.assertNotEqual(earlier["salida"], current["salida"])
        self.assertEqual(earlier["lr_experts"], 0.0125)
        self.assertEqual(earlier["router_gamma"], 0.003)
        self.assertEqual(earlier["aux_loss_coef"], 0.003)
        self.assertEqual(earlier["lr_router"], 0.001)
        for key in ("filas_por_corte", "checkpoints", "parametros", "activos", "tokens", "flops"):
            self.assertEqual(current[key], earlier[key])
        settings = TUNED | SPARSE_TRIALS["fast_router"]
        self.assertEqual(current["lr_experts"], settings["lr_experts"])
        self.assertEqual(current["router_gamma"], settings["gamma"])
        self.assertEqual(current["aux_loss_coef"], settings["aux"])
        self.assertEqual(current["lr_router"], settings.get("lr_router", 0.001))
        self.assertEqual((manual["lr_router"], manual["lr_experts"]), (0.002, 0.009))
        self.assertEqual((manual["lr_muon"], manual["wd_muon"]), (0.014, 0.005))
        self.assertEqual((manual["router_gamma"], manual["aux_loss_coef"]), (0.001, 0.006))

    def test_ordered_repeats_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train-00000-of-00004.parquet"
            table = pa.table({"tokens": [[n] * (T + 1) for n in range(5)], "lang": ["es", "ca", "gl", "eu", "es"]})
            pq.write_table(table, path, row_group_size=2)
            with (
                patch("train.SHARD_ROWS", 5),
                patch("train.SPARSE_ROWS", 18),
                patch("train.SHARD_SHA256", digest(path)),
                patch("train.hf_hub_download", return_value=path) as download,
            ):
                batches = list(training_batches(0, 6, 3))
                download.assert_called_once()
                self.assertEqual(download.call_args.args[1], f"data/{path.name}")
                self.assertEqual([len(x) for x in batches], [3] * 6)
                self.assertEqual(torch.cat(batches)[:, 0].tolist(), list(range(5)) * 3 + [0, 1, 2])
                weighted = torch.cat(list(training_batches(1, 6, 3, with_lang=True)))
                torch.testing.assert_close(weighted[:, :-1], torch.cat(batches[1:]))
                self.assertEqual(weighted[:, -1].tolist(), [14, 4, 4, 14, 14] * 3)
                for step in range(1, 6):
                    resumed = list(training_batches(step, 6, 3))
                    torch.testing.assert_close(torch.cat(resumed), torch.cat(batches[step:]))
                with self.assertRaisesRegex(ValueError, "Prefijo"):
                    list(training_batches(0, 7, 3))
                with patch("train.SHARD_SHA256", "incorrecto"), self.assertRaisesRegex(ValueError, "Parquet"):
                    list(training_batches(4, 6, 3))

    def test_bad_arguments(self):
        cases = {
            "lote": [0, -25, 3, 32],
            "micro": [-1, 0, 3],
            "hasta": [0, 12501],
            "ns-trunk": [0],
            "ns-experts": [-1],
            "strength": [-1, 1.1],
            "adapt": [2],
            "beta2": [-0.01, 1],
            "max-ratio": [1.01],
            "lr-muon": [0, "nan"],
            "lr-router": [0, "inf"],
            "lr-experts": [0, "nan"],
            "lr-ple": [-1, "inf"],
            "lr-lexical": [-1, "nan"],
            "warmup": [0, 1, "nan"],
            "cooldown": [0, 1, "inf"],
            "wd-muon": [-1],
            "router-gamma": ["inf"],
            "resume-every": [0],
            "aux-loss": [-0.1, "nan", "inf"],
            "num-experts": [0],
            "top-k": [0, 17],
            "expert-size": [-1],
            "kv-heads": [0, 5],
            "pointer-dim": [0],
            "pointer-heads": [-1],
        }
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("train.budget", side_effect=AssertionError):
            for option, values in cases.items():
                for value in values:
                    with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                        main(["--plan", "--" + option, str(value)])
        with patch.dict(os.environ, WORLD_SIZE="4"):
            for args in (["--lote", "25"], ["--micro", "20"]):
                with self.assertRaises(ValueError):
                    main(["--plan", *args])

    def test_interruption(self):
        with tempfile.TemporaryDirectory() as d:
            out, cfg = Path(d), {"lote": 40}
            log = out / "log.jsonl"
            for step in (0, 500, 1500):
                if step:
                    save_resume(out, {"step": step}, out / "stage")
                    self.assertEqual(torch.load(out / "resume.pt", weights_only=True)["step"], step)
                keep = json.dumps({"paso": step}) + "\n" if step else ""
                log.write_text(keep + json.dumps({"paso": step + 25}) + '\n{"pas')
                (out / "ck_025.tmp").mkdir()
                (out / "prueba_100.tmp").mkdir()
                (out / "resume.tmp").write_bytes(b"partial")
                prepare_output(out, cfg, step)
                self.assertFalse(list(out.glob("*.tmp")))
                self.assertEqual(log.read_text(), keep)
                log.write_text(keep + '{"paso":')
                trim_log(log, step)
                self.assertEqual(log.read_text(), keep)

    def test_router_amp(self):
        moe = self.model.layers[0].moe
        z = torch.randn(128, self.cfg.hidden_size)
        expected = moe.route(z)
        with torch.autocast("cpu", torch.bfloat16):
            idx, weights, logits = moe.route(z)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(logits.dtype, torch.float32)
        torch.testing.assert_close((idx, weights, logits), expected, atol=0, rtol=0)

    def test_expert_dispatch_gradients(self):
        counts = torch.tensor([1, 0, 79, 159])
        x, up, gate, down = [
            torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            for shape in ((239, 8), (4, 6, 8), (4, 6, 8), (4, 8, 6))
        ]
        owners = torch.arange(4).repeat_interleave(counts)
        h = torch.bmm(up[owners], x.unsqueeze(-1))
        expected = torch.bmm(down[owners], F.silu(torch.bmm(gate[owners], x.unsqueeze(-1))) * h).squeeze(-1)
        result = dispatch_experts(x, counts, up, gate, down)
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
        dy = torch.randn_like(result)
        actual = torch.autograd.grad(result, (x, up, gate, down), dy)
        reference = torch.autograd.grad(expected, (x, up, gate, down), dy)
        torch.testing.assert_close(actual, reference, rtol=1e-11, atol=1e-11)

    def test_packed_dispatch_and_normuon(self):
        counts = torch.tensor([1, 0, 79, 159])
        x, up, gate, down = [
            torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            for shape in ((239, 8), (4, 6, 8), (4, 6, 8), (4, 8, 6))
        ]
        gu = torch.stack((gate, up), dim=1).flatten(0, 1)
        result = dispatch_packed(x, counts, gu, down)
        def reference_mm(rows, weights, offs):
            sizes = offs.diff(prepend=offs.new_zeros(1)).tolist()
            return torch.cat([part @ w for part, w in zip(rows.split(sizes), weights, strict=True)])

        grouped = grouped_experts(x, counts, gu.view(4, 12, 8), down, reference_mm)
        torch.testing.assert_close(grouped, result)
        expected = dispatch_experts(x, counts, up, gate, down)
        torch.testing.assert_close(result, expected)
        dy = torch.randn_like(result)
        args = (x, up, gate, down)
        torch.testing.assert_close(
            torch.autograd.grad(grouped, args, dy, retain_graph=True),
            torch.autograd.grad(result, args, dy, retain_graph=True),
        )
        torch.testing.assert_close(torch.autograd.grad(result, args, dy), torch.autograd.grad(expected, args, dy))

        cfg = copy.deepcopy(self.cfg)
        cfg.packed_experts = True
        packed = QwenMiniLM(cfg)
        state = self.model.state_dict()
        for i in range(len(packed.layers)):
            prefix = f"layers.{i}.moe."
            state[prefix + "w_gate_up"] = torch.stack(
                [state.pop(prefix + "w_gate"), state.pop(prefix + "w_up")], 1
            ).flatten(0, 1)
        packed.load_state_dict(state)
        opts = [NorMuonV5MoE(net) for net in (self.model, packed)]
        self.assertEqual(opts[0].costs(), opts[1].costs())
        for net, opt in zip((self.model, packed), opts):
            net(self.ids, labels=self.ids).loss.backward()
            opt.step(0, 21600)
        for a, b in zip(self.model.layers, packed.layers):
            torch.testing.assert_close(b.moe.w_gate_up[0::2], a.moe.w_gate)
            torch.testing.assert_close(b.moe.w_gate_up[1::2], a.moe.w_up)
        torch.testing.assert_close(packed(self.ids).logits, self.model(self.ids).logits)
        with tempfile.TemporaryDirectory() as d:
            packed.save_pretrained(d)
            restored = QwenMiniLM.from_pretrained(d)
            torch.testing.assert_close(restored(self.ids).logits, packed(self.ids).logits)

    def test_aux_gradient_and_router_counts(self):
        moe = self.model.layers[0].moe
        z = torch.ones(1, 8, self.cfg.hidden_size)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[:, 0] = torch.tensor([2.0, 1.0, 0.0, -1.0])
        losses = []
        moe(z, losses)
        (grad,) = torch.autograd.grad(losses[0], moe.router.weight)
        self.assertTrue((grad[:2] > 0).all())
        self.assertTrue((grad[2:] < 0).all())
        stats = self.model.update_router_bias(log=True)
        self.assertEqual(stats["asignaciones_por_capa"][0], [8, 8, 0, 0])
        self.assertEqual(stats["activos_por_capa"][0], 2)
        self.assertEqual(stats["carga_max"], 2.0)
        torch.testing.assert_close(moe.router_bias, torch.tensor([-0.01, -0.01, 0.01, 0.01]))
        self.assertFalse(moe._load_counts.any())

    def test_aux_objective_does_not_change_nll(self):
        for coef in (0.0, 0.01):
            with self.subTest(coef=coef):
                net = copy.deepcopy(self.model)
                expected, aux = net(self.ids[:, :-1], targets=self.ids[:, 1:], return_aux=True)
                (expected + coef * aux).backward()
                self.model.zero_grad(set_to_none=True)
                losses = backward_step(self.model, self.ids, 2, 0, 1, torch.device("cpu"), False, coef)
                torch.testing.assert_close(losses[0], expected)
                torch.testing.assert_close(losses[1], aux if coef else torch.zeros(()))
                for p, q in zip(self.model.parameters(), net.parameters()):
                    torch.testing.assert_close(p.grad, q.grad)
        self.model.eval()
        nll, aux = self.model(self.ids[:, :-1], targets=self.ids[:, 1:], return_aux=True)
        self.assertEqual(aux.item(), 0.0)
        torch.testing.assert_close(nll, expected)

    def test_router_stays_balanced(self):
        net = copy.deepcopy(self.model)
        opt = NorMuonV5MoE(net, batch=40, seed=101)
        ids = torch.randint(0, self.cfg.vocab_size, (8, 33))
        stats = None
        for step in range(25):
            net.zero_grad(set_to_none=True)
            nll, aux = net(ids[:, :-1], targets=ids[:, 1:], return_aux=True)
            (nll + 0.01 * aux).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(step, 12500)
            stats = net.update_router_bias(0.01, log=True)
        self.assertGreater(stats["carga_min"], 0.4)
        self.assertLess(stats["carga_max"], 2.0)

    def test_lexical_memory(self):
        a = lexical_ids(self.ids, 1, 128)
        self.assertEqual(a.shape, (2, 8, 4))
        for i in range(4):
            self.assertTrue((a[..., i] // 128 == i).all())
        torch.testing.assert_close(a[1, 4:], lexical_ids(self.ids[1:, 4:], 1, 128)[0])
        self.model.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
        grads = self.model.ple.weight.grad.view(32, 4, 8).abs().sum((0, 2))
        self.assertTrue((grads > 0).all())
        self.assertTrue((self.model.lexical.weight.grad.view(4, -1).abs().sum(1) > 0).all())

    def test_fixed_window(self):
        with self.assertRaises(ValueError):
            QwenMiniConfig(max_position_embeddings=1001)
        with self.assertRaises(ValueError):
            self.model(torch.ones((1, 1001), dtype=torch.long))

    def test_wsd_and_adam_control(self):
        for i, expected in [(0, 0.004), (249, 1.0), (9999, 1.0), (10624, 0.515), (12499, 0.03)]:
            self.assertAlmostEqual(wsd(i, 12500), expected)
        for adam_only in (True, False):
            net = copy.deepcopy(self.model)
            opt = NorMuonV5MoE(net, adam_only=adam_only)
            self.assertEqual(opt.flops() == 0, adam_only)
            assigned = [p for group in opt.adam.param_groups for p in group["params"]]
            assigned.extend(p for ps in opt.groups.values() for p in ps)
            self.assertCountEqual(map(id, assigned), map(id, net.parameters()))
            net.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            old = net.layers[0].moe.w_gate.clone()
            opt.step(0, 12500)
            self.assertFalse(torch.equal(net.layers[0].moe.w_gate, old))
            for group in opt.adam.param_groups:
                self.assertAlmostEqual(group["lr"], group["peak"] * 0.004)

    def test_schedule_and_router_endpoints(self):
        for i, expected in [(0, 0.008), (124, 1), (8749, 1), (12499, 0.03)]:
            self.assertAlmostEqual(wsd(i, 12500, 0.01, 0.30), expected)
        for step, expected in [(8750, 0.001), (10625, 0.0005), (12500, 0.0)]:
            self.assertAlmostEqual(router_rate(step, 12500, 0.001, True, 0.30), expected)
        self.assertEqual(router_rate(11250, 12500, 0.001, False, 0.20), 0.001)
        self.assertEqual(router_rate(11251, 12500, 0.001, False, 0.20), 0.0)

    def test_expert_scale_is_independent(self):
        # Con el mismo gradiente se escalan el paso y su decaimiento, sin tocar el tronco.
        original, slower = copy.deepcopy(self.model), copy.deepcopy(self.model)
        for a, b in zip(original.parameters(), slower.parameters(), strict=True):
            a.grad = b.grad = torch.randn_like(a)
        for net, lr in [(original, 0.01), (slower, 0.005)]:
            opt = NorMuonV5MoE(net, lr_experts=lr)
            self.assertAlmostEqual(opt.step(249, 12500), 0.01)
        for (name, p), a, b in zip(
            self.model.named_parameters(), original.parameters(), slower.parameters(), strict=True
        ):
            expected = (a + p) / 2 if ".moe.w_" in name else a
            torch.testing.assert_close(b, expected, rtol=1e-5, atol=1e-7)

    def test_memory_lr_and_cli(self):
        opt = NorMuonV5MoE(self.model, lr_ple=0.0042, lr_lexical=0.010, lr_router=0.0005)
        rates = {id(p): g["peak"] for g in opt.adam.param_groups for p in g["params"]}
        self.assertEqual(rates[id(self.model.ple.weight)], 0.0042)
        self.assertEqual(rates[id(self.model.lexical.weight)], 0.010)
        self.assertEqual(rates[id(self.model.tokens.weight)], 0.007)
        for block in self.model.layers:
            self.assertEqual(rates[id(block.moe.router.weight)], 0.0005)
        with patch.dict(os.environ, WORLD_SIZE="1"), patch("builtins.print"):
            base = main(["--plan", "--recipe", "original"])
            tuned = main(["--plan"])
            custom = main(["--plan", "--lr-experts", ".009", "--aux-loss", ".006", "--no-router-taper"])
        self.assertEqual(base["lr_experts"], base["lr_muon"])
        self.assertFalse(base["router_taper"])
        self.assertEqual(base["wsd"]["cooldown"], 0.2)
        self.assertEqual(tuned["flops"], base["flops"])
        self.assertEqual(TUNED, ARMS["hybrid"])
        self.assertTrue(tuned["router_taper"])
        self.assertEqual(tuned["router_gamma"], 0.003)
        self.assertEqual(tuned["lr_experts"], 0.0125)
        self.assertEqual(tuned["wsd"]["warmup"], 0.01)
        self.assertEqual(tuned["wsd"]["cooldown"], 0.2)
        self.assertEqual(tuned["aux_loss_coef"], 0.003)
        self.assertNotEqual(tuned["salida"], base["salida"])
        self.assertEqual(custom["lr_experts"], 0.009)
        self.assertEqual(custom["aux_loss_coef"], 0.006)
        self.assertFalse(custom["router_taper"])

    def test_ddp_accumulation(self):
        batch = torch.cat([self.ids, self.ids.flip(1)])
        device = torch.device("cpu")
        ref_loss = backward_step(self.model, batch, 1, 0, 1, device, False, self.cfg.aux_loss_coef)
        replicas, losses = [], []
        for rank in range(2):
            net = copy.deepcopy(self.model)
            net.zero_grad()
            net.update_router_bias(0.0)
            net.no_sync = Mock(side_effect=contextlib.nullcontext)
            losses.append(backward_step(net, batch, 1, rank, 2, device, False, self.cfg.aux_loss_coef))
            net.no_sync.assert_called_once()
            replicas.append(net)
        torch.testing.assert_close(sum(losses), ref_loss)
        for p, q, ref in zip(*[net.parameters() for net in replicas], self.model.parameters()):
            torch.testing.assert_close((p.grad + q.grad) / 2, ref.grad, atol=1e-6, rtol=1e-4)
        remote = iter(layer.moe._load_counts for layer in replicas[1].layers)
        with patch.object(dist, "all_reduce", side_effect=lambda counts: counts.add_(next(remote))) as reduce:
            stats = sync_router(replicas[0], 2, 0.001, True)
            self.assertEqual(reduce.call_count, self.cfg.num_hidden_layers)
        self.assertEqual(stats, sync_router(self.model, 1, 0.001, True))
        for left, right in zip(replicas[0].layers, self.model.layers):
            torch.testing.assert_close(left.moe.router_bias, right.moe.router_bias)
            self.assertFalse(left.moe._load_counts.any())

    def test_distributed_ns_uneven(self):
        x = torch.randn(5, 6, 8)
        ref = orthogonalize(x, 3)
        parts = []
        with patch.object(dist, "all_gather_into_tensor", side_effect=lambda _, part: parts.append(part)):
            for rank in range(3):
                with patch.object(dist, "get_rank", return_value=rank):
                    distributed_ns(x, 3, False, 3)
        torch.testing.assert_close(torch.cat(parts)[: len(x)], ref)

    @unittest.skipUnless(os.name != "nt" and dist.is_gloo_available(), "Prueba multiproceso con Gloo en Linux")
    def test_ddp(self):
        batch = torch.cat([self.ids, self.ids.flip(1)])
        with tempfile.TemporaryDirectory() as d:
            store = (Path(d) / "store").as_uri()
            torch.multiprocessing.spawn(ddp_worker, (store, self.cfg, batch), nprocs=2)

    def test_active_inactive_active(self):
        opt = NorMuonV5MoE(self.model, max_ratio=0.02, refine=True)
        p = self.model.layers[0].moe.w_up
        group = next(i for i, ps in enumerate(opt.groups.values()) if ps[0] is p)
        buf, var = opt.buffers[group][0], opt.variances[group][0]
        for param in self.model.parameters():
            param.grad = torch.randn_like(param)
        opt.step(0, 12500)
        before, momentum, variance = p.clone(), buf.clone(), var.clone()
        self.assertTrue(momentum.any() and variance.any())
        p.grad[0].zero_()
        opt.step(1, 12500)
        self.assertTrue(torch.equal(before[0], p[0]))
        self.assertFalse(torch.equal(before[1], p[1]))
        self.assertTrue(torch.equal(variance, var))
        torch.testing.assert_close(buf, momentum * 0.851)
        p.grad[0].normal_()
        opt.step(2, 12500)
        self.assertFalse(torch.equal(before[0], p[0]))
        self.assertFalse(torch.equal(variance, var))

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

    def test_bf16_autocast_backward(self):
        opt = NorMuonV5MoE(self.model, batch=40)
        self.model.zero_grad(set_to_none=True)
        losses = backward_step(self.model, self.ids, 1, 0, 1, torch.device("cpu"), True, 0.01)
        self.assertTrue(losses.isfinite().all())
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))
        opt.step(0, 12500)
        self.assertTrue(all(p.isfinite().all() for p in self.model.parameters()))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False),
        "Se necesita CUDA con BF16 nativo",
    )
    def test_cuda_bf16_experts(self):
        # Formas de Colab, con una partición vacía y tamaños no alineados.
        counts = torch.tensor([0, 1, 7499] + [2500] * 13, device="cuda")
        x = torch.randn(40000, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gu = torch.empty(32, 576, 512, device="cuda").normal_(std=0.02).requires_grad_()
        down = torch.empty(16, 512, 576, device="cuda").normal_(std=0.02).requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = dispatch_packed(x, counts, gu, down, grouped=True)
            with torch.no_grad():
                reference = dispatch_experts(x, counts, gu[1::2], gu[0::2], down)
        self.assertEqual(y.dtype, torch.bfloat16)
        torch.testing.assert_close(y, reference, rtol=0.02, atol=0.002)
        y.float().square().mean().backward()
        for p in (x, gu, down):
            self.assertTrue(p.grad.isfinite().all())
        for p in (gu[0::2], gu[1::2], down):
            self.assertFalse(p.grad[0].any())
            self.assertTrue(p.grad[1:].any())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
