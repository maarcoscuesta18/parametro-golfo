"""Pruebas locales de Cauce-MoE + NorMuon V5."""
import copy
import contextlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM

from modeling_cauce_moe import CauceMoEConfig, CauceMoELM, tiled_experts
from optim import NorMuonV5MoE, distributed_ns, orthogonalize
from train import (T, backward_step, budget, main, microbatch, param_counts, plan,
                   prepare_output, save_resume, sync_router, trim_log)


def ddp_worker(rank, store, cfg, batch):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store)
    try:
        torch.manual_seed(101)
        net = CauceMoELM(cfg)
        ddp = DistributedDataParallel(net, broadcast_buffers=False)
        ref = copy.deepcopy(net)
        device = torch.device("cpu")
        loss = backward_step(ddp, batch, 1, rank, 2, device, False)
        dist.all_reduce(loss)
        expected = backward_step(ref, batch, 1, 0, 1, device, False)
        torch.testing.assert_close(loss, expected)
        for p, q in zip(net.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)
        stats = sync_router(net, 2, .001, True)
        assert stats == sync_router(ref, 1, .001, True)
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
        load_stats = self.model.update_router_bias(1e-3, log=True)
        self.assertIsNotNone(load_stats)
        self.assertTrue(self.model(self.ids).logits.isfinite().all())

    def test_100pct_block_and_expert_coverage(self):
        opt = NorMuonV5MoE(self.model, batch=25)
        muon_ids = {id(p) for ps in opt.groups.values() for p in ps}
        for layer in self.model.layers:
            self.assertNotIn(id(layer.moe.router.weight), muon_ids)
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
        batch, steps, cuts = plan()
        self.assertEqual((batch, steps), (40, 12500))
        self.assertEqual(cuts, {1250: 10, 3125: 25, 6250: 50, 9375: 75, 12500: 100})
        with torch.device("meta"):
            net = CauceMoELM(CauceMoEConfig())
            opt = NorMuonV5MoE(net, batch)
            cost = budget(net, opt, batch)
            total, active = param_counts(net)
            for world in (1, 2, 4, 5, 8):
                distributed = budget(net, NorMuonV5MoE(net, world=world))
                self.assertLessEqual(distributed["flops"], 285 * 10**15)
            budget(net, NorMuonV5MoE(net, 25), 25)
            with self.assertRaises(ValueError):
                budget(net, NorMuonV5MoE(net, 5), 5)
        self.assertEqual(total, cost["parametros"])
        self.assertEqual(active, cost["activos"])
        self.assertGreater(total, 2.5 * active)
        self.assertLessEqual(cost["flops_6nd_activos"], 3 * 10**17)
        self.assertLessEqual(cost["flops"], 3 * 10**17)
        self.assertEqual(cost["tokens"], 500_000_000)
        self.assertEqual(sum(cost["desglose"].values()), cost["flops"])
        self.assertEqual(cost["desglose"]["flash_recomputacion"], 4_612_608_000_000_000)
        self.assertEqual(microbatch(40, 4, None), 10)
        self.assertEqual(microbatch(40, 1, None), 20)
        self.assertEqual([i * batch * T for i in cuts], [p * 5_000_000 for p in (10, 25, 50, 75, 100)])

    def test_bad_arguments(self):
        cases = {"lote": [0, -25, 3, 32], "micro": [-1, 0, 3], "hasta": [0, 12501],
                 "ns-trunk": [0], "ns-experts": [-1], "strength": [-1, 1.1], "adapt": [2],
                 "beta2": [-.01, 1], "max-ratio": [1.01], "lr-muon": [0, "nan"],
                 "wd-muon": [-1], "router-gamma": ["inf"], "resume-every": [0],
                 "num-experts": [0], "top-k": [0, 17], "expert-size": [-1], "shared-size": [0],
                 "kv-heads": [0, 5], "pointer-dim": [0], "pointer-heads": [-1]}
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
            idx, weights = moe.route(z)
        self.assertEqual(weights.dtype, torch.float32)
        torch.testing.assert_close((idx, weights), expected, atol=0, rtol=0)

    def test_tiled_expert_gradients(self):
        counts = torch.tensor([1, 0, 79, 159])
        experts = torch.arange(4).repeat_interleave(counts)
        x, up, down = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
                       for shape in ((239, 8), (4, 6, 8), (4, 8, 6))]
        expected = torch.cat([F.linear(F.relu(F.linear(r, u)).square(), d)
                              for r, u, d in zip(x.split(counts.tolist()), up.unbind(), down.unbind())])
        result = tiled_experts(x, experts, counts, up, down)
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
        dy = torch.randn_like(result)
        actual = torch.autograd.grad(result, (x, up, down), dy)
        reference = torch.autograd.grad(expected, (x, up, down), dy)
        torch.testing.assert_close(actual, reference, rtol=1e-11, atol=1e-11)

    def test_unet_endpoints(self):
        for layers in (1, 2, 3, 4, 5, 6):
            cfg = copy.deepcopy(self.cfg)
            cfg.num_hidden_layers = layers
            net = CauceMoELM(cfg)
            skips = [i for i, block in enumerate(net.layers) if block.unet is not None]
            self.assertEqual(skips, list(range((layers + 1) // 2, layers - 1)))
            net.objective(self.ids[:, :-1], self.ids[:, 1:]).backward()
            self.assertTrue(all(p.grad is not None for p in net.parameters()))

    def test_ddp_accumulation(self):
        batch = torch.cat([self.ids, self.ids.flip(1)])
        device = torch.device("cpu")
        ref_loss = backward_step(self.model, batch, 1, 0, 1, device, False)
        replicas, losses = [], []
        for rank in range(2):
            net = copy.deepcopy(self.model)
            net.zero_grad()
            net.update_router_bias(0.)
            net.no_sync = Mock(side_effect=contextlib.nullcontext)
            losses.append(backward_step(net, batch, 1, rank, 2, device, False))
            net.no_sync.assert_called_once()
            replicas.append(net)
        torch.testing.assert_close(sum(losses), ref_loss)
        for p, q, ref in zip(*[net.parameters() for net in replicas], self.model.parameters()):
            torch.testing.assert_close((p.grad + q.grad) / 2, ref.grad, atol=1e-6, rtol=1e-4)
        remote = iter(layer.moe._load_counts for layer in replicas[1].layers)
        with patch.object(dist, "all_reduce", side_effect=lambda counts: counts.add_(next(remote))) as reduce:
            stats = sync_router(replicas[0], 2, .001, True)
            self.assertEqual(reduce.call_count, self.cfg.num_hidden_layers)
        self.assertEqual(stats, sync_router(self.model, 1, .001, True))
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
        torch.testing.assert_close(torch.cat(parts)[:len(x)], ref)

    @unittest.skipUnless(os.name != "nt" and dist.is_gloo_available(), "Prueba multiproceso con Gloo en Linux")
    def test_ddp(self):
        batch = torch.cat([self.ids, self.ids.flip(1)])
        with tempfile.TemporaryDirectory() as d:
            store = (Path(d) / "store").as_uri()
            torch.multiprocessing.spawn(ddp_worker, (store, self.cfg, batch), nprocs=2)

    def test_active_inactive_active(self):
        opt = NorMuonV5MoE(self.model, max_ratio=.02, refine=True)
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
        torch.testing.assert_close(buf, momentum * .851)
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
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = self.model.objective(self.ids[:, :-1], self.ids[:, 1:])
        loss.backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))
        opt.step(0, 12500)
        self.assertTrue(all(p.isfinite().all() for p in self.model.parameters()))


if __name__ == "__main__":
    unittest.main()
