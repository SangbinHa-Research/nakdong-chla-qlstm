"""Four-wire QLSTM for a single Seongseo forecast window.

The noise and measurement experiments share the trained parameters, simulator
and random stream convention. Importing this module writes no results.
"""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_SEED = 20250201
BITS = (np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1
Z_SIGNS = 1 - 2 * BITS
RING = [(0, 1), (1, 2), (2, 3), (3, 0)]
PERMS = [np.arange(16) ^ (BITS[:, c] << (3-t)) for c, t in RING]
PAULI = [('IZZZ', 'XXII', 'XYZZ'), ('ZZII', 'IXXI', 'ZYXI'),
         ('ZZZI', 'IIXX', 'ZZYX'), ('ZZZZ', 'XXIX', '-YYZY')]
BRANCHES = ['forget', 'input', 'candidate', 'output']


def prepare_run(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing model.json")
    parser.add_argument("--out", type=Path, required=True, help="New directory for this experiment")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    data = args.data.expanduser().resolve(strict=True)
    out = args.out.expanduser().resolve()
    if args.seed < 0:
        parser.error("The seed must be nonnegative")
    if out.is_relative_to(ROOT.parent) or out.is_relative_to(data):
        parser.error("Choose a new directory outside both code and data")
    m = json.loads((data / "model.json").read_text(encoding="utf-8-sig"))
    if m["horizon_hours"] != [1, 6, 12, 24] or np.shape(m["window"]) != (24, 6):
        raise ValueError("Expected four horizons and one 24-by-6 input window")
    if m["station"] != "Seongseo" or m["origin"] != "2025-02-01 17:00":
        raise ValueError("Unexpected station or forecast origin")
    out.mkdir(parents=True, exist_ok=False)
    print(f"{m['station']} {m['origin']} {m['local_time']}   seed={args.seed}   {out}")
    return m, args.seed, out


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def sample(raw, kind, h, model, baseline, s, p, n, seed):
    """One stream per condition. Preserve the original batch size and draw order."""
    rng = np.random.default_rng([seed, h, s, int(round(p*1e6))])
    predictions = model.run(p, s, n, rng, convention='pauli')
    changes = predictions-baseline
    for i, y in enumerate(predictions):
        raw.append(dict(experiment=kind, horizon_h=h, shots=s, p2=p, repeat=i+1,
                        forecast=y, noiseless=baseline, shift=changes[i]))
    return changes


def unpack(m, horizon):
    src = m['weights'][str(horizon)]
    raw = base64.b64decode(src['f32le_base64'], validate=True)
    if len(raw) != 177 * 4 or hashlib.sha256(raw).hexdigest() != src['sha256']:
        raise ValueError('Weight size or SHA-256 mismatch')
    flat = np.frombuffer(raw, '<f4').astype(float)
    offset, params = 0, {}
    for spec in m['parameter_order']:
        name, dims = spec.split(':')
        shape = tuple(map(int, dims.split('x')))
        stop = offset + int(np.prod(shape))
        params[name] = flat[offset:stop].reshape(shape)
        offset = stop
    if offset != flat.size:
        raise ValueError('Incomplete parameter order')
    return params


def bloch(z):
    x = 1 / np.sqrt((1 + z*z) * (1 + z**4))
    return np.stack((x, z*z*x, -z / np.sqrt(1 + z*z)), axis=-1)


def pauli_xyz(r):
    # Table 8 lists Z, X, Y. Return Cartesian order.
    def product(s):
        value = -1. if s.startswith('-') else 1.
        for j, op in enumerate(s.lstrip('-')):
            if op != 'I':
                value = value * r[..., j, 'XYZ'.index(op)]
        return value
    return np.stack([np.stack([product(x), product(y), product(z)], -1)
                     for z, x, y in PAULI], -2)


def tensor(factors):
    """Batched Kronecker product of four matrices."""
    a = factors[..., 0, :, :]
    for j in range(1, 4):
        b = factors[..., j, :, :]
        a = np.einsum('...ij,...kl->...ikjl', a, b).reshape(
            *a.shape[:-2], a.shape[-2]*2, a.shape[-1]*b.shape[-1])
    return a


def encoded(z):
    t = np.arctan(z)/2 + np.pi/4
    phase = np.exp(0.5j*np.arctan(z*z))
    return np.stack((np.cos(t)/phase, np.sin(t)*phase), -1)


def pure_ring(z):
    state = tensor(encoded(z)[..., None])[..., 0]
    for perm in PERMS:
        state = state[..., perm]
    return state


def reduced(psi, subset):
    order = list(subset) + [j for j in range(4) if j not in subset]
    a = psi.reshape(2, 2, 2, 2).transpose(order).reshape(2**len(subset), -1)
    return a @ a.conj().T


def entropy(rho):
    probs = np.linalg.eigvalsh(rho)
    probs = probs[probs > 0]
    return -(probs * np.log2(probs)).sum()


def local_unitary(angles):
    alpha, beta, gamma = np.moveaxis(angles, -1, 0) / 2
    a = np.cos(beta) * np.exp(-1j*(alpha + gamma))
    b = np.sin(beta) * np.exp(1j*(alpha - gamma))
    return tensor(np.stack((a, -b, b.conj(), a.conj()), -1).reshape(*a.shape, 2, 2))


def replace_pair(rho, pair):
    """Trace out two wires and reinsert I/4 there, retaining spectator correlations."""
    order = list(pair) + [j for j in range(4) if j not in pair]
    axes = [0] + [j+1 for j in order] + [j+5 for j in order]
    r = rho.reshape(-1, *([2]*8)).transpose(axes).reshape(-1, 4, 4, 4, 4)
    rest = np.trace(r, axis1=1, axis2=3)
    mixed = np.einsum('ij,bkl->bikjl', np.eye(4)/4, rest)
    return mixed.reshape(-1, *([2]*8)).transpose(np.argsort(axes)).reshape(-1, 16, 16)


class Model:
    def __init__(self, m, horizon):
        self.p = p = unpack(m, horizon)
        self.x = (np.array(m['window']) - m['feature_mean']) / m['feature_sd']
        i = m['horizon_hours'].index(horizon)
        self.mu, self.sd = m['target_mean'][i], m['target_sd'][i]
        self.W = np.stack([p[k+'.weight'] for k in BRANCHES])
        self.bias = np.stack([p[k+'.bias'] for k in BRANCHES])
        self.angles = np.stack([p[k+'.angles'][0] for k in BRANCHES])
        self.U = local_unitary(self.angles)

    def probabilities(self, z, p2, convention='replace'):
        # Isotropic depolarization commutes with on-wire rotations. Fuse the
        # three channels per wire before the ring, and the three after it.
        u = encoded(z)
        if p2 == 0:
            return abs(np.einsum('kij,bj->bki', self.U, pure_ring(z)))**2
        if convention not in ('pauli', 'replace'):
            raise ValueError(convention)
        q1 = (p2 / 10) * (4/3 if convention == 'pauli' else 1)
        q2 = p2 * (16/15 if convention == 'pauli' else 1)
        keep = (1 - q1)**3
        local = u[..., :, None] * u[..., None, :].conj()
        rho = tensor(keep * local + (1-keep)*np.eye(2)/2)
        for pair, perm in zip(RING, PERMS):
            rho = rho[:, perm][:, :, perm]
            rho = (1-q2)*rho + q2*replace_pair(rho, pair)
        # Diagonal of U rho U^dagger, then final local channels on probabilities.
        tmp = np.einsum('kij,bjl->bkil', self.U, rho)
        probs = np.einsum('bkil,kil->bki', tmp, self.U.conj()).real
        for j in range(4):
            flipped = np.arange(16) ^ (1 << j)
            probs = (1+keep)/2*probs + (1-keep)/2*probs[..., flipped]
        return probs

    def run(self, p2=0., shots=None, reps=1, rng=None, trace=None, convention='replace'):
        """One batch of independent recurrent trajectories, with feedback at every step."""
        h = np.zeros((reps, 4))
        c = h.copy()
        for x in self.x:
            v = np.concatenate((np.broadcast_to(x, (reps, 6)), h), axis=1)
            z = v @ self.p['encoder.weight'].T + self.p['encoder.bias']
            probs = self.probabilities(z, p2, convention)
            if probs.min() < -1e-11 or np.max(abs(probs.sum(-1)-1)) > 1e-10:
                raise ArithmeticError('Invalid joint distribution')
            if shots is not None:
                probs = np.maximum(probs, 0)
                # Each count vector samples all four measured bits together.
                probs = rng.multinomial(shots, probs/probs.sum(-1, keepdims=True)) / shots
            q = probs @ Z_SIGNS
            a = np.einsum('kij,bkj->bki', self.W, q) + self.bias
            gates = 1/(1 + np.exp(-a))
            gates[:, 2] = np.tanh(a[:, 2])
            f, i, g, o = gates.transpose(1, 0, 2)
            c = f*c + i*g
            h = o*np.tanh(c)
            if trace is not None:
                trace.append((z[0], q[0], gates[0], c[0], h[0]))
        return self.mu + self.sd*(h @ self.p['readout.weight'][0] + self.p['readout.bias'][0])
