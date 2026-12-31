"""Pruebas de índices por pares, SWA híbrida, ROSA, VE, ReLU², Polar Express y proyecciones de V5.1."""

import contextlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from forecast import project, validated_score
from modeling_qwen_moe import CE_CHUNK, chunked_ce, lexical_v3, paired_keys, suffix_and_rosa
from optim import NorMuonV5MoE, orthogonalize
from test_v5 import small
from train import LANG_BASE, LANG_TARGET, V51, backward_step, main, pilot_validation, raw_metrics, v51_lang_weights
from transformers import AutoModelForCausalLM


def small_v51(**overrides):
    base = {
        "v51": True,
        "depth_readout": True,
        "swa_window": 4,
        "relu2_experts": True,
        "rosa": True,
        "value_embeds": True,
        "x0_residual": True,
        "num_attention_heads": 8,
        "num_experts": 6,
        "top_k": 4,
        "expert_size": 16,
        "shared_size": 16,
    }
    return small(**(base | overrides))


class TestV51(unittest.TestCase):
    def test_pilot_is_separate_and_scores_by_byte(self):
        with contextlib.redirect_stdout(None):
            cfg = main(["--v51", "--pilot-v51", "--plan"])
            with self.assertRaises(ValueError):
                main(["--v51", "--pilot-v51", "--hasta", "50", "--plan"])
        self.assertEqual(cfg["tokens"], 60_000_000)
        self.assertEqual(cfg["pasos"], 1000)
        self.assertEqual(cfg["checkpoints"], {})
        self.assertEqual(cfg["etapa"], "piloto")
        net = small_v51()
        ids = torch.randint(2, 32, (4, 17))
        meta = torch.tensor([[0, 4], [1, 14], [2, 14], [3, 14]])
        samples = torch.cat((ids, meta), dim=1)

        class Tokenizer:
            def batch_decode(self, batch, skip_special_tokens):
                return ["á" * len(row) for row in batch]

        with patch("train.T", 16):
            report = pilot_validation(net, Tokenizer(), samples, "cpu", 3)
        self.assertFalse(net.training)
        per_lang = list(report["bpb_aprox_idioma"].values())
        self.assertAlmostEqual(report["nll"], sum(per_lang) / 4 * (2 * math.log(2)), places=5)
        self.assertAlmostEqual(report["bpb_aprox"], 0.2 * (sum(per_lang) + per_lang[0]), places=5)

    def test_schedule_and_expert_variants(self):
        with contextlib.redirect_stdout(None):
            default = main(["--v51", "--plan"])
            other = main(
                [
                    "--v51",
                    "--plan",
                    "--num-experts",
                    "64",
                    "--lr-experts",
                    "0.012",
                    "--lote",
                    "75",
                    "--micro",
                    "15",
                    "--lr-decay",
                    "linear",
                    "--cooldown",
                    "0.4",
                    "--wd-lexical",
                    "0.03",
                ]
            )
            with self.assertRaises(ValueError):
                main(["--v51", "--plan", "--wd-lexical", "-0.1"])
        self.assertEqual(default["wsd"]["cooldown"], 0.30)
        self.assertEqual(default["wsd"]["caida"], "1-sqrt")
        self.assertEqual(default["wd_lexical"], 0.02)
        self.assertEqual(default["resume_every"], 0)
        self.assertEqual(default["cooldown_aux"], 0.30)
        self.assertEqual(other["cooldown_aux"], 0.40)
        self.assertEqual(other["wd_lexical"], 0.03)
        self.assertEqual(other["wsd"]["caida"], "linear")
        self.assertEqual(other["lr_experts"], 0.012)
        self.assertEqual(other["num_experts"], 64)
        self.assertEqual(other["pasos"], 10000)
        self.assertEqual(other["tokens"], default["tokens"])
        self.assertNotEqual(other["salida"], default["salida"])

    def test_touch_only_lexical_decay_and_optimizer_groups(self):
        net = small_v51()
        self.assertTrue(net.lexical.weight.eq(0).all())
        self.assertTrue(net.rosa_embed.weight.eq(0).all())
        self.assertTrue(net.value_embeds.weight.eq(0).all())
        opt = NorMuonV5MoE(net, batch=60, wd_lexical=0.05, lr_decay="linear", cooldown=0.4, ns_trunk=4)
        self.assertAlmostEqual(opt.lr_scale(79, 100), 0.5025)
        self.assertAlmostEqual(opt.lr_scale(99, 100), 0.005)
        self.assertTrue(opt.polar)

        # Verificar que shared_up/shared_down están en 'shared' (no 'expert') y canon_taps en 0.002 (no 0.008).
        shared_ids = {id(p) for (k, _, _), ps in opt.groups.items() if k == "shared" for p in ps}
        expert_ids = {id(p) for (k, _, _), ps in opt.groups.items() if k == "expert" for p in ps}
        self.assertIn(id(net.layers[0].moe.shared_up), shared_ids)
        self.assertIn(id(net.layers[0].moe.shared_down), shared_ids)
        self.assertNotIn(id(net.layers[0].moe.shared_up), expert_ids)
        canon_group = next(
            g for g in opt.mix.param_groups if any(p is net.layers[0].canon_taps for p in g["params"])
        )
        self.assertEqual(canon_group["peak"], 0.002)
        head_group = next(g for g in opt.mix.param_groups if any(p is net.head.weight for p in g["params"]))
        self.assertEqual(head_group["peak"], 0.0025)

        # Verificar decaimiento léxico solo en filas tocadas (grad != 0); las no tocadas no cambian.
        lex_group = next(g for g in opt.adam.param_groups if any(p is net.lexical.weight for p in g["params"]))
        self.assertEqual(lex_group["weight_decay"], 0.0)
        with torch.no_grad():
            net.lexical.weight.fill_(1.0)
        for p in net.parameters():
            p.grad = torch.zeros_like(p)
        net.lexical.weight.grad[3, 0] = 1e-6
        before = net.lexical.weight.detach().clone()
        opt.step(50, 100)
        # Fila 0 no tocada: idéntica al valor previo.
        torch.testing.assert_close(net.lexical.weight[0], before[0], rtol=0, atol=0)
        # Fila 3 tocada: decaimiento aplicado.
        self.assertLess(net.lexical.weight[3, 1].item(), before[3, 1].item())

    def test_polar_express_orthogonality(self):
        torch.manual_seed(101)
        x = torch.randn(2, 64, 128)
        fixed = orthogonalize(x, 5, polar=False)
        polar4 = orthogonalize(x, 4, polar=True)
        polar3 = orthogonalize(x, 3, polar=True)
        sv_fixed = torch.linalg.svdvals(fixed)
        sv_p4 = torch.linalg.svdvals(polar4)
        sv_p3 = torch.linalg.svdvals(polar3)
        self.assertLess(sv_p4.std().item(), sv_fixed.std().item())
        self.assertLess(sv_p3.std().item(), sv_fixed.std().item())

    def test_raw_metrics_and_lang_ramp_at_pass_boundary(self):
        torch.manual_seed(101)
        net = small_v51()
        net.lex_dropout = 0.0
        ids = torch.randint(2, 32, (4, 17))
        meta = torch.tensor([[0, 4], [2, 14], [1, 14], [3, 14]])
        batch = torch.cat((ids, meta), dim=1)
        args = (0, 1, torch.device("cpu"), False, 0.002)
        reference = backward_step(
            net,
            torch.cat((ids, meta[:, 1:]), dim=1),
            2,
            *args,
            with_lang=True,
            z_coef=1e-4,
        )
        grad = net.lexical.weight.grad.clone()
        net.zero_grad(set_to_none=True)
        totals = torch.zeros(8, 2)
        with patch("train.T", 16):
            actual = backward_step(
                net,
                batch,
                2,
                *args,
                with_lang=True,
                z_coef=1e-4,
                raw_totals=totals,
                start_row=499999,
                lang_weights=LANG_BASE,
            )
            metrics = raw_metrics(totals)
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(net.lexical.weight.grad, grad)
        self.assertEqual(set(metrics["nll_por_idioma"]["primera"]), {"es"})
        self.assertEqual(set(metrics["nll_por_idioma"]["repeticion"]), {"gl", "ca", "eu"})
        with torch.no_grad():
            nll = net(ids[:, :-1], targets=ids[:, 1:])
        self.assertAlmostEqual(metrics["nll_sin_pesos"], nll.item(), places=5)
        # Verificar rampa de pesos por idioma: plana hasta 50 % y completa desde 90 %.
        self.assertEqual(v51_lang_weights(0, 100, ramp=True), LANG_BASE)
        self.assertEqual(v51_lang_weights(49, 100, ramp=True), LANG_BASE)
        self.assertEqual(v51_lang_weights(89, 100, ramp=True), LANG_TARGET)
        self.assertEqual(v51_lang_weights(99, 100, ramp=False), LANG_BASE)

    def test_budget(self):
        with contextlib.redirect_stdout(None):
            cfg = main(["--v51", "--plan"])
            control = main(["--v51", "--plan", "--no-depth-readout"])
            with self.assertRaisesRegex(ValueError, "presupuesto"):
                main(["--v51", "--plan", "--top-k", "6"])
        self.assertEqual(cfg["arquitectura"], "qwen-mini-moe-v51")
        self.assertEqual(cfg["combinaciones_expertos"], math.comb(80, 5))
        self.assertEqual(cfg["swa_window"], 256)
        self.assertTrue(cfg["relu2_experts"] and cfg["rosa"] and cfg["value_embeds"] and cfg["x0_residual"])
        self.assertEqual(cfg["capas_lexicas"], [0, 4, 9, 14])
        self.assertEqual(cfg["ns_trunk"], 4)
        self.assertEqual(cfg["resume_every"], 0)
        self.assertEqual(
            cfg["parametros"] - cfg["activos"],
            75 * 2 * 18 * 512 * 208 + cfg["parametros_tablas"] - cfg["tablas_por_token"],
        )
        self.assertEqual(cfg["desglose"]["indices_dobles"], 1024 * cfg["tokens"])
        self.assertLess(cfg["flops"], 3e17)
        self.assertEqual(cfg["filas_repetidas"], 250000)
        self.assertEqual(cfg["checkpoints"]["ck_075"], 9375)
        self.assertEqual(cfg["lectura_profundidad"], [3, 9, 15])
        self.assertEqual(control["lectura_profundidad"], [])
        self.assertEqual(cfg["parametros"] - control["parametros"], 6 * 512)
        self.assertNotEqual(control["salida"], cfg["salida"])

    def test_chunked_ce_and_z_gradients(self):
        torch.manual_seed(101)
        y = torch.randint(0, 37, (2, CE_CHUNK + 4))[:, 1:]
        for dtype in (torch.float32, torch.bfloat16):
            scores = torch.randn(*y.shape, 37, dtype=dtype, requires_grad=True)
            ce, z = chunked_ce(scores, y)
            ref_z = scores.float().logsumexp(-1)
            ref_ce = ref_z - scores.float().gather(-1, y[..., None]).squeeze(-1)
            weights = torch.randn_like(ce)
            loss = (weights * ce + z.square() * 1e-4).mean()
            reference = (weights * ref_ce + ref_z.square() * 1e-4).mean()
            torch.testing.assert_close(ce, ref_ce)
            torch.testing.assert_close(z, ref_z)
            actual_grad = torch.autograd.grad(loss, scores)[0].float()
            ref_grad = torch.autograd.grad(reference, scores)[0].float()
            torch.testing.assert_close(
                actual_grad,
                ref_grad,
                atol=1e-8,
                rtol=0.01 if dtype == torch.bfloat16 else 1e-5,
            )

    def test_global_aux_and_lang_ramp_independent_of_microbatch(self):
        torch.manual_seed(101)
        net = small_v51()
        net.lex_dropout = 0.0
        ids = torch.randint(2, 32, (60, 17))
        ids[:42, :8], ids[42:, :8] = 2, 18
        lang_ids = torch.tensor([0] * 42 + [1] * 6 + [2] * 6 + [3] * 6)
        r_weights = torch.tensor([4] * 42 + [14] * 18)
        batch = torch.cat([ids, lang_ids[:, None], r_weights[:, None]], 1)
        for layer in net.layers:
            layer.moe._weighted_counts.copy_(torch.arange(1, 7))
        net.update_router_bias(0)
        self.assertFalse(net.last_router_load.eq(1).all())
        self.assertFalse(net.layers[0].moe.router_bias.any())
        with patch("train.T", 16):
            for micro in (60, 15, 12, 10):
                net.zero_grad(set_to_none=True)
                terms = backward_step(
                    net,
                    batch,
                    micro,
                    0,
                    1,
                    torch.device("cpu"),
                    False,
                    0.002,
                    with_lang=True,
                    z_coef=0.0001,
                    lang_weights=LANG_TARGET,
                )
                grad = net.layers[0].moe.router.weight.grad
                if micro == 60:
                    expected, ref_grad = terms, grad.clone()
                    self.assertGreater(ref_grad.norm().item(), 0)
                else:
                    torch.testing.assert_close(terms, expected)
                    self.assertLess(float((grad - ref_grad).norm() / ref_grad.norm()), 1e-4)

    def test_rosa_causality_and_longest_match(self):
        # Documento 1: [1, 5, 6, 7, 5, 6, 8, 5, 6] -> en pos 8 (sufijo [5, 6]) coincide con pos 5 (sucesor 8, más reciente).
        # Documento 2 tras EOS (pos 9): [1, 5, 6] -> NO debe heredar coincidencias del documento 1.
        ids = torch.tensor([[1, 5, 6, 7, 5, 6, 8, 5, 6, 1, 5, 6]])
        doc = ids.eq(1).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        masks, (r_tok, r_len, _, r_hit) = suffix_and_rosa(ids, allowed, 1, ids, rosa=True)
        self.assertEqual(len(masks), 6)
        self.assertTrue(r_hit[0, 8].item())
        self.assertEqual(r_len[0, 8].item(), 2)
        self.assertEqual(r_tok[0, 8].item(), 8)
        # En el documento 2 (posiciones 9, 10, 11) no hay coincidencia previa dentro del documento.
        self.assertFalse(r_hit[0, 9:].any().item())

    def test_router_norm_and_swa_locality(self):
        torch.manual_seed(101)
        net = small_v51().eval()
        z = torch.randn(8, 64)
        idx1, w1, l1 = net.layers[0].moe.route(z)
        idx2, w2, l2 = net.layers[0].moe.route(z * 5.0)
        torch.testing.assert_close(l1, l2, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(w1, w2, rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(idx1, idx2))
        # Verificar que el enmascaramiento SWA-4 en capas locales difiere de atención completa en secuencias > 4.
        net_full = small_v51(swa_window=0).eval()
        net_full.load_state_dict(net.state_dict())
        ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 9, 10, 11]])
        with torch.no_grad():
            a, b = net(ids).logits, net_full(ids).logits
        # En las primeras 4 posiciones la ventana de 4 coincide exactamente con atención completa.
        torch.testing.assert_close(a[:, :4], b[:, :4], rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(a[:, 5:], b[:, 5:]))

    def test_depth_readout_starts_neutral_and_separates_heads(self):
        torch.manual_seed(101)
        net = small_v51(depth_readout=True).eval()
        control = small_v51(depth_readout=False).eval()
        extra = control.load_state_dict(net.state_dict(), strict=False)
        self.assertEqual(extra.unexpected_keys, ["depth_gate"])
        ids = torch.tensor([[1, 3, 9, 3, 15, 10, 4]])
        with torch.no_grad():
            baseline = control.distributions(ids)
            torch.testing.assert_close(net.distributions(ids), baseline, rtol=0, atol=0)
            net.depth_gate[:3].normal_()
            vocab_only = net.distributions(ids)
            self.assertFalse(torch.equal(vocab_only[0], baseline[0]))
            torch.testing.assert_close(vocab_only[1:], baseline[1:])
            net.depth_gate[3:].normal_()
            both = net.distributions(ids)
            self.assertFalse(torch.equal(both[1], baseline[1]))
            torch.testing.assert_close(both[0], vocab_only[0])

    def test_paired_keys(self):
        size = V51["buckets"]
        codes = torch.arange(1 << 18) * 509
        keys = paired_keys(codes[:, None], size)
        self.assertEqual(torch.unique(keys[:, 0] * size + keys[:, 1]).numel(), len(codes))
        ids = torch.tensor([[1, 10, 11, 12, 1, 10, 11, 12]])
        forms = torch.arange(32)[:, None].repeat(1, 4)
        k = lexical_v3(ids, 1, size, forms, paired=True)
        self.assertEqual(k.shape, (1, 8, 16))
        self.assertTrue(((k // size) == torch.arange(16)).all())
        torch.testing.assert_close(k[:, :4], k[:, 4:])

    def test_forward_gradients_causality_and_export(self):
        torch.manual_seed(101)
        net = small_v51()
        self.assertEqual(net.lexical.weight.shape, (16 * 256, 2))
        ids = torch.tensor([[1, 9, 7, 9, 7, 5, 1, 9, 7, 9, 7, 5]])
        opt = NorMuonV5MoE(net, batch=60, ns_trunk=4)
        group = next(g for g in opt.mix.param_groups if any(p is net.depth_gate for p in g["params"]))
        self.assertEqual(group["peak"], 0.002)
        # Paso 0: incluso con tablas inicializadas a 0, el gradiente fluye a lexical, ROSA y VE.
        nll, aux, z = net(ids[:, :-1], targets=ids[:, 1:], return_aux=True, return_z=True)
        (nll + 0.002 * aux + 1e-4 * z).backward()
        self.assertTrue(net.lexical.weight.grad.view(16, -1).abs().sum(1).gt(0).all())
        self.assertGreater(net.rosa_embed.weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.value_embeds.weight.grad.abs().sum().item(), 0)
        opt.step(0, 12500)
        net.update_router_bias(0.005)
        net.eval()
        scores = net(ids).logits
        # Dos documentos idénticos deben dar exactamente las mismas probabilidades y ser estrictamente causales.
        torch.testing.assert_close(scores[:, :6], scores[:, 6:])
        torch.testing.assert_close(scores[:, :4], net(ids[:, :4]).logits)
        with tempfile.TemporaryDirectory() as d:
            net.save_pretrained(d)
            restored = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True)
            torch.testing.assert_close(restored(ids).logits, scores)

    def test_forecast(self):
        refs = [{"ck_050": 0.90}, {"ck_050": 0.95}]
        self.assertFalse(project(1.0, "ck_050", refs)["both_below_target"])
        self.assertTrue(project(0.94, "ck_050", refs)["both_below_target"])
        self.assertFalse(project(1.0, "ck_050", [{"ck_050": 0.9}] * 2)["both_below_target"])
        with self.assertRaises(ValueError):
            project(float("nan"), "ck_050", refs)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "results_sample.json").write_text(json.dumps({"config": {"limit": 1}}))
            with self.assertRaisesRegex(ValueError, "parcial"):
                validated_score(path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
