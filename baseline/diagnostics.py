"""Observación pasiva de los pasos de NorMuon. Solo la usa el rango cero."""
import json
import math

import torch


def _parts(tensor, qkv):
    return tensor.chunk(3) if qkv else (tensor,)


def _norm_cv(matrix, dim):
    norms = torch.linalg.vector_norm(matrix, dim=dim)
    return norms.std(correction=0) / norms.mean().clamp_min(1e-20)


class Diagnostics:
    def __init__(self, net, out, every):
        self.every = every
        self.path = out / "diagnostics.jsonl"
        self.names = {p: name for name, p in net.named_parameters() if p.ndim == 2}
        self.rows = {}

    def sample(self, step, total):
        return self if step == 1 or step % self.every == 0 or step == total else None

    @staticmethod
    def before(update, qkv):
        return [(_norm_cv(u, 1), _norm_cv(u, 0), u.norm()) for u in _parts(update, qkv)]

    def record(self, p, update, before, lr, gain, decay, momentum):
        """Gradiente tras clipping. La actualización relativa incluye el decaimiento."""
        qkv = len(before) == 3
        name = self.names[p]
        names = [name.replace(".qkv.", f".{k}.") for k in "qkv"] if qkv else [name]
        if not torch.is_tensor(momentum):
            momentum = p.new_full((len(names),), momentum)
        for key, w, g, u, cv, mu in zip(names, _parts(p, qkv), _parts(p.grad, qkv),
                                        _parts(update, qkv), before, momentum.flatten(), strict=True):
            grad_norm, weight_norm = g.norm(), w.norm()
            delta = torch.add(u * gain, w, alpha=lr * decay)
            cosine = (g * u).sum() / (grad_norm * u.norm()).clamp_min(1e-20)
            self.rows[key] = torch.stack((grad_norm, delta.norm() / weight_norm.clamp_min(1e-20),
                                          cosine, cv[0], _norm_cv(u, 1), cv[1], _norm_cv(u, 0),
                                          mu, gain * cv[2] / weight_norm.clamp_min(1e-20)))

    def flush(self, step, tokens, global_norm, opts):
        # Una transferencia por muestra, sin sincronizar por matriz.
        keys = ("grad_norm", "update_ratio", "cosine", "row_cv_before", "row_cv_after",
                "col_cv_before", "col_cv_after", "momentum", "ratio_pre_cap")
        values = torch.cat([global_norm.reshape(1), *self.rows.values()]).tolist()
        if not all(map(math.isfinite, values)):
            raise RuntimeError(f"Diagnóstico no finito en el paso {step}")
        metrics = iter(values[1:])
        matrices = {name: dict(zip(keys, metrics)) for name in self.rows}
        state_bytes = {k: sum(t.numel() * t.element_size() for s in opt.state.values()
                              for t in s.values() if torch.is_tensor(t)) for k, opt in opts.items()}
        line = {"paso": step, "tokens": tokens, "grad_norm_pre_clip": values[0],
                "state_bytes": state_bytes, "matrices": matrices}
        with self.path.open("a", encoding="utf-8") as f:
            print(json.dumps(line, allow_nan=False), file=f)
        self.rows.clear()


def trim_log(path, step):
    """Descarta solo la cola posterior al último checkpoint al reanudar."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                return
            if not line.endswith(b"\n") or json.loads(line)["paso"] > step:
                f.truncate(pos)
                return
