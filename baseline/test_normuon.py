"""Pruebas sin corpus, GPU ni descargas. Ejecutar python -m pytest baseline."""
import copy
import math

import pyarrow as pa
import pytest
import torch
import train_normuon as train
from model import GPT
from normuon import (
    build_optimizers,
    grouped_qkv,
    momentum_direction,
    orthogonalize,
    scale_update,
)


def test_default_recipe():
    args = train.parse_args([])
    plan = train.training_plan(args)
    assert args.salida == train.ROOT / "resultados/baseline/minigolfo/normuon-v4-s101"
    assert plan["optimizador"] == "normuon-v4"
    assert plan["schedule"] == "wsd" and plan["cooldown"] == 0.4
    assert plan["momento_inicial"] == 0.9 and plan["optim"]["lr"] == 0.0012
    assert plan["optim"]["matrix"] == {"lr": 0.0012, "momentum": 0.95, "beta2": 0.95,
                                       "ns_steps": 5, "qk_group": 6, "seed": 101,
                                       "adapt": 0.05, "strength": 0.5, "max_ratio": 0.02,
                                       "grad_stats": 1, "refine": 1}


def test_schedule_and_resume():
    args = train.parse_args(["--grupo-qk", "2",
                             "--lr-matriz", "0.0018", "--pasos", "1000"])
    plan = train.training_plan(args)
    net = GPT(32, layers=1, width=8, heads=4, mlp=32, context=8)
    opts = build_optimizers(net, **plan["optim"])
    for step, factor, momentum in [(0, 0.05, 0.9), (19, 1, 0.95), (599, 1, 0.95),
                                   (600, 1 - 0.9 / 400, 0.95), (799, 0.55, 0.95), (999, 0.1, 0.95)]:
        train.schedule_step(opts, plan, step)
        for g in opts["matrix"].param_groups:
            assert g["momentum"] == pytest.approx(momentum)
            assert g["lr"] == pytest.approx(0.0018 * factor)
        for g in opts["adamw"].param_groups:
            adam_factor = factor if step < 500 else 0.1 + 0.9 * (999 - step) / 500
            assert g["lr"] == pytest.approx(0.0012 * adam_factor)
    train.schedule_step(opts, plan, 8)
    update(net, opts)
    state = copy.deepcopy({"plan": plan, "model": net.state_dict(),
                           "optimizers": {k: o.state_dict() for k, o in opts.items()}})
    other = copy.deepcopy(net)
    resumed = build_optimizers(other, **plan["optim"])
    with pytest.raises(ValueError):
        train.restore(state, {**plan, "cooldown": 0.2}, other, resumed)
    train.restore(state, plan, other, resumed)
    for model, optimizers in [(net, opts), (other, resumed)]:
        train.schedule_step(optimizers, plan, 9)
        assert optimizers["matrix"].param_groups[1]["momentum"] == pytest.approx(0.9 + 0.05 * 9 / 19)
        update(model, optimizers, seed=9)
    for a, b in zip(net.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_overrides():
    args = train.parse_args(["--grupo-qk", "1", "--ns-steps", "4", "--beta2-matriz", "0.99",
                             "--weight-decay", "0.05", "--batch", "32"])
    plan = train.training_plan(args)
    assert plan["pasos"] == 15625 and plan["tokens"] == 500_000_000
    opts = build_optimizers(tiny(), **plan["optim"])
    for group in opts["matrix"].param_groups:
        assert group["beta2"] == 0.99 and group["ns_steps"] == 4
        assert group["weight_decay"] == opts["adamw"].param_groups[0]["weight_decay"] == 0.05
    assert opts["adamw"].param_groups[1]["weight_decay"] == 0


@pytest.mark.parametrize("flags", [
    ["--batch", "0"], ["--microbatch", "-1"], ["--cooldown", "0.99"], ["--grupo-qk", "5"],
    ["--weight-decay", "nan"], ["--momento-inicial", "-1"], ["--beta2-matriz", "1"],
    ["--adapt", "-1"], ["--strength", "nan"], ["--max-ratio", "1.1"],
    ["--refine", "2"], ["--grad-stats", "-1"], ["--cooldown-adamw", "0"],
    ["--scaling", "rows"], ["--ns-steps", "0"], ["--momento-matriz", "1"], ["--lr-matriz", "inf"],
])
def test_invalid_options(flags):
    with pytest.raises(SystemExit):
        train.parse_args(flags)


@pytest.mark.parametrize("model,stage,params,steps", [
    ("baseline", "minigolfo", 97_638_912, 7812),
    ("baseline", "golfo", 97_638_912, 31250),
    ("1b", "minigolfo", 990_365_696, 788),
    ("1b", "golfo", 990_365_696, 3155),
])
def test_budget(model, stage, params, steps):
    args = train.parse_args(["--modelo", model, "--etapa", stage])
    plan = train.training_plan(args)
    assert (plan["parametros"], plan["pasos"]) == (params, steps)
    assert plan["flops_6nd"] == 6 * params * plan["tokens"] <= train.STAGES[stage]["flops"]
    assert plan["tokens"] == steps * 64_000 <= train.STAGES[stage]["tokens"]
    assert list(plan["checkpoints"].values()) == [round(steps * f) for f in (0.10, 0.25, 0.50, 0.75, 1.0)]
    args.pasos = steps + 1
    with pytest.raises(ValueError):
        train.training_plan(args)


def test_ordered_prefix(monkeypatch):
    calls = []

    def download(dataset, path, **kwargs):
        assert dataset == train.DATASET and kwargs["revision"] == train.REVISION
        calls.append(path)
        return len(calls)

    def read_table(index, columns):
        return pa.table({"tokens": [[n] * 1001 for n in (2 * index - 1, 2 * index)]})

    monkeypatch.setattr(train, "hf_hub_download", download)
    monkeypatch.setattr(train.pq, "read_table", read_table)
    rows = train.load_rows(3)
    assert rows.shape == (3, 1001)
    assert rows[:, 0].tolist() == [1, 2, 3]
    assert calls == [f"data/train-{i:05d}-of-00004.parquet" for i in range(2)]


def tiny():
    return GPT(32, layers=1, width=8, heads=2, mlp=32, context=8)


def update(net, opts, seed=7):
    torch.manual_seed(seed)
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    for opt in opts.values():
        opt.step()


def test_partition_and_resume(tmp_path):
    plan = train.training_plan(train.parse_args(["--grupo-qk", "2"]))
    net = GPT(32, layers=1, width=8, heads=4, mlp=32, context=8)
    opts = build_optimizers(net, **plan["optim"])
    assigned = [p for opt in opts.values() for g in opt.param_groups for p in g["params"]]
    assert len(assigned) == len(set(assigned)) == len(list(net.parameters()))
    assert set(assigned) == set(net.parameters())
    decay, rest = opts["adamw"].param_groups
    assert decay["weight_decay"] == 0.1 and rest["weight_decay"] == 0
    assert set(rest["params"]) == {p for p in net.parameters() if p.ndim == 1}
    assert set(decay["params"]) == {net.emb.weight}
    matrices = {p for g in opts["matrix"].param_groups for p in g["params"]}
    assert matrices == {p for p in net.blocks.parameters() if p.ndim == 2}
    update(net, opts)
    block = net.blocks[0]
    for layer, shape in [(block.qkv, (24, 1)), (block.proj, (8, 1)),
                         (block.up, (1, 8)), (block.down, (8, 1))]:
        assert opts["matrix"].state[layer.weight]["variance"].shape == shape
    state = {"plan": plan, "model": net.state_dict(), "optimizers": {k: v.state_dict() for k, v in opts.items()}}
    torch.save(state, tmp_path / "resume.pt")
    other = copy.deepcopy(net)
    resumed = build_optimizers(other, **plan["optim"])
    saved = torch.load(tmp_path / "resume.pt", weights_only=True)
    with pytest.raises(ValueError):
        train.restore(saved, {**plan, "semilla": 0}, other, resumed)
    train.restore(saved, plan, other, resumed)
    assert resumed["matrix"].param_groups[1]["step"] == 1
    update(net, opts, seed=8)
    update(other, resumed, seed=8)
    for a, b in zip(net.parameters(), other.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_geometry_column_ema_and_norm():
    args = train.parse_args(["--grupo-qk", "2", "--momento-matriz", "0",
                             "--beta2-matriz", "0.8", "--max-ratio", "0", "--weight-decay", "0"])
    net = tiny().double()
    opt = build_optimizers(net, **train.training_plan(args)["optim"])["matrix"]
    p = net.blocks[0].up.weight
    variance = p.new_zeros(1, p.size(1))
    for grad in (torch.zeros_like(p), torch.randn_like(p), torch.randn_like(p)):
        before = p.detach().clone()
        p.grad = grad
        opt.step()
        u = orthogonalize(grad, 5)
        variance = 0.8 * variance + 0.2 * grad.square().mean(dim=0, keepdim=True)
        torch.testing.assert_close(opt.state[p]["variance"], variance)
        scaled = u / variance.maximum(variance.mean() * 1e-4).clamp_min(1e-30).pow(0.25)
        expected = scaled * u.norm() / scaled.norm().clamp_min(1e-10)
        actual = (before - p) / (args.lr * 0.2 * math.sqrt(p.size(0)))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.norm(), u.norm())


def test_wide_matrix_update():
    plan = train.training_plan(train.parse_args(["--grupo-qk", "2", "--lr-matriz", "0.001", "--max-ratio", "0"]))
    net = tiny()
    opts = build_optimizers(net, **plan["optim"])
    p = net.blocks[0].down.weight
    before = p.detach().clone()
    update(net, opts)
    direction = orthogonalize(p.grad * (0.05 + 0.95 * 0.05), 5)
    variance = opts["matrix"].state[p]["variance"]
    torch.testing.assert_close(variance, 0.05 * p.grad.square().mean(1, keepdim=True))
    unit = direction / variance.pow(0.25)
    direction = unit * (direction.norm() / unit.norm())
    expected = before * (1 - 0.001 * 0.1) - 0.001 * 0.2 * math.sqrt(32) * direction
    torch.testing.assert_close(p, expected, atol=1e-7, rtol=1e-5)


def test_momentum_reacts_per_projection():
    grad = torch.ones(3, 2, 2)
    buf = torch.stack([grad[0], -grad[1], torch.zeros_like(grad[2])])
    mu = torch.tensor([0.95, 0.90, 0.95])[:, None, None]
    expected = mu * buf + (1 - mu) * grad
    direction, effective = momentum_direction(grad, buf, 0.95, 0.05)
    torch.testing.assert_close(effective, mu)
    torch.testing.assert_close(buf, expected)
    torch.testing.assert_close(direction, (1 - mu) * grad + mu * expected)


def test_ratio_cap_per_projection_and_zero_initialization():
    group = {"beta2": 0.95, "grad_stats": 1, "strength": 0.5, "max_ratio": 0.02}
    weight = torch.tensor([1., 100., 0.])[:, None, None].expand(3, 2, 2)
    u = torch.ones_like(weight)
    scale_update(u, u.clone(), torch.zeros(3, 2, 1), weight, group, 0.1)
    torch.testing.assert_close(u[:, 0, 0], torch.tensor([0.2, 1., 1.]))


@pytest.mark.parametrize("strength", [0., 0.5, 1.])
def test_update_statistics_and_inactive_channels(strength):
    group = {"beta2": 0., "grad_stats": 0, "strength": strength, "max_ratio": 0.}
    u = torch.tensor([[0., 0.], [1., 0.], [0., 4.]])
    var = torch.zeros(3, 1)
    scale_update(u, torch.ones_like(u), var, torch.ones_like(u), group, 1.)
    torch.testing.assert_close(var.flatten(), torch.tensor([0., 0.5, 8.]))
    assert u[0].count_nonzero() == 0
    assert u.norm().item() == pytest.approx(math.sqrt(17))
    assert (u[2, 1] / u[1, 0]).item() == pytest.approx(4 ** (1 - strength))


def test_refinement_reduces_orthogonality_error():
    eye = torch.eye(8)
    grad = torch.diag(torch.linspace(0.5, 1.5, 8))
    raw = orthogonalize(grad, 5, refine=False)
    refined = orthogonalize(grad, 5)
    assert (refined.T @ refined - eye).norm() < (raw.T @ raw - eye).norm()


@pytest.mark.parametrize("shape", [(12, 4), (4, 12)])
def test_newton_schulz(shape):
    grad = torch.randn(shape, dtype=torch.float64)
    x = grad / grad.norm()
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x - 4.775 * gram @ x + 2.0315 * gram @ gram @ x
    torch.testing.assert_close(orthogonalize(grad, 5, refine=False), x)


def test_hf_export(tmp_path):
    model = {"layers": 1, "width": 16, "heads": 2, "mlp": 64}
    net = GPT(train.VOCAB, **model).eval()
    train.save_hf(net, tmp_path, model)
    exported = train.GPTNeoXForCausalLM.from_pretrained(tmp_path).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(exported(tokens).logits, net(tokens), atol=1e-6, rtol=1e-5)
    assert (tmp_path / "tokenizer.json").exists()


@pytest.mark.parametrize("size", [1, 6, 12])
def test_grouped_qkv(size):
    grad = torch.randn(72, 24, dtype=torch.float64)
    order = torch.randperm(12)
    expected = torch.empty_like(grad)
    for src, dst in zip(grad.chunk(3)[:2], expected.chunk(3)[:2]):
        for group in order.split(size):
            rows = (2 * group[:, None] + torch.arange(2)).flatten()
            dst[rows] = orthogonalize(src[rows], 5)
    expected[48:] = orthogonalize(grad[48:], 5)
    torch.testing.assert_close(grouped_qkv(grad, order, size, 5), expected)


def test_separate_projections_match_independent_normuon():
    plan = train.training_plan(train.parse_args(["--grupo-qk", "2", "--max-ratio", "0"]))
    net = tiny()
    opts = build_optimizers(net, **plan["optim"])
    p = net.blocks[0].qkv.weight
    before = p.detach().clone()
    update(net, opts)
    for g, var, old, new in zip(p.grad.chunk(3), opts["matrix"].state[p]["variance"].chunk(3),
                                before.chunk(3), p.chunk(3)):
        u = orthogonalize(g * 0.0975, 5)
        torch.testing.assert_close(var, 0.05 * g.square().mean(1, keepdim=True))
        scaled = u / var.pow(0.25)
        u = scaled * u.norm() / scaled.norm()
        torch.testing.assert_close(new, old * (1 - 1.2e-4) - 1.2e-3 * 0.2 * math.sqrt(8) * u)
