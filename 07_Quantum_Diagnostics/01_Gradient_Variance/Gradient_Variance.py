"""Depth-one QLSTM circuit diagnostics for three CNOT layouts.

This independent experiment samples inputs and angles from specified distributions.
Wire 0 is the most significant bit. Use --check-only or --out NEW_DIRECTORY.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
from numpy.random import Generator, PCG64, SeedSequence

SCRIPT = Path(__file__).resolve()

# The four-wire signed strings in Table 8, in X, Y, Z order.
# Compared with symbolic propagation before any variance calculations.
REFERENCE = (
    ("XXII", "XYZZ", "IZZZ"),
    ("IXXI", "ZYXI", "ZZII"),
    ("IIXX", "ZZYX", "ZZZI"),
    ("XXIX", "-YYZY", "ZZZZ"),
)


KST = timezone(timedelta(hours=9))
SEED, DRAWS, REPS, PROBES = 20261220, 1500, 2000, 32
N_LIST = tuple(range(4, 41, 2))
CHECK_N = (4, 5, 6, 8)
SIGMA, TOL = .78, 1e-10
KINDS = ("Ring", "Brickwork_open", "Brickwork_periodic")
SCOPES = ("last", "wire_mean")
METRICS = ("q", "d_alpha", "d_beta")
# Only used for comparisons and presentation, never as simulation inputs.
LOW, HIGH, LIMIT = .06, .10, .002


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def compressed_table(path, fields):
    with path.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f,
            compresslevel=1, mtime=0) as gz, io.TextIOWrapper(gz, encoding="ascii", newline="") as t:
        writer = csv.writer(t, lineterminator="\n")
        writer.writerow(fields)
        yield writer


def connections(kind, n):
    if kind == "Ring":
        return [(i, (i + 1) % n) for i in range(n)]
    edges = [(i, i + 1) for start in (0, 1) for i in range(start, n - 1, 2)]
    if kind == "Brickwork_periodic":
        require(n % 2 == 0, "Only even periodic brickwork is defined")
        edges.append((n - 1, 0))
    return edges


def conjugate(n, wire, op, edges):
    """Backward conjugation of Hermitian Pauli strings through ordered CNOTs."""
    x, z = [0] * n, [0] * n
    x[wire], z[wire] = int(op in "XY"), int(op in "YZ")
    negative = 0
    for c, t in reversed(edges):
        negative ^= x[c] & z[t] & (x[t] ^ z[c] ^ 1)
        x[t] ^= x[c]
        z[c] ^= z[t]
    return ("-" if negative else "") + "".join("IXZY"[a + 2*b] for a, b in zip(x, z))


def words(kind, n):
    edges = connections(kind, n)
    return [[conjugate(n, j, op, edges) for op in "XYZ"] for j in range(n)]


def weight(word):
    return sum(c in "XYZ" for c in word)


def inputs(n, probe=False):
    count = PROBES if probe else DRAWS
    rng = Generator(PCG64(SeedSequence([SEED, 2, int(probe), n])))
    shape = (count, n)
    z = rng.normal(0., SIGMA, size=shape)
    alpha = rng.uniform(-np.pi, np.pi, size=shape)
    beta = rng.uniform(0., np.pi, size=shape)
    gamma = rng.uniform(-np.pi, np.pi, size=shape) if probe else np.zeros(shape)
    return np.stack((z, alpha, beta, gamma), axis=-1)


def closed_form(x, strings):
    """Return signed X,Y,Z expectations before local rotations and four final values."""
    z, a, b, _ = np.moveaxis(x, -1, 0)
    rx = 1.0 / np.sqrt((1 + z*z) * (1 + z**4))
    bloch = {"X": rx, "Y": z*z*rx, "Z": -z/np.sqrt(1 + z*z)}
    xyz = np.ones(z.shape + (3,), dtype=np.float64)
    for j, triple in enumerate(strings):
        for k, expr in enumerate(triple):
            dst = xyz[:, j, k]
            if expr.startswith("-"):
                dst *= -1
            for i, op in enumerate(expr.lstrip("-")):
                if op != "I":
                    dst *= bloch[op][:, i]
    X, Y, Z = np.moveaxis(xyz, -1, 0)
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    mixed = -ca * X + sa * Y
    q = cb * Z + sb * mixed
    da = sb * (sa * X + ca * Y)
    db = -sb * Z + cb * mixed
    return xyz, np.stack([q, da, db, np.zeros_like(q)], axis=-1)


def statevector_path(x, kind):
    """Independent dense amplitudes. No Pauli propagation or analytic derivatives."""
    m, n = x.shape[:2]
    z, a, b, g = np.moveaxis(x, -1, 0)
    basis = np.arange(2**n)
    bits = (basis[:, None] >> np.arange(n-1, -1, -1)) & 1
    signs = (1.0 - 2.0*bits)
    pairs = [(np.flatnonzero(col == 0), np.flatnonzero(col == 1)) for col in bits.T]

    def rz(psi, j, angle):
        psi *= np.exp(-.5j * angle[:, None] * signs[None, :, j])

    def ry(psi, j, angle):
        u, v = pairs[j]
        lo, hi = psi[:, u], psi[:, v]
        c, s = np.cos(.5 * angle[:, None]), np.sin(.5 * angle[:, None])
        psi[:, u], psi[:, v] = c*lo-s*hi, s*lo+c*hi

    # Tensor product of H|0> on every wire.
    psi = np.full((m, len(basis)), 2.0**(-n/2), dtype=np.complex128)
    for j in range(n):
        ry(psi, j, np.arctan(z[:, j]))
        rz(psi, j, np.arctan(z[:, j]**2))

    def cx(c, t):
        left = basis[(bits[:, c] == 1) & (bits[:, t] == 0)]
        right = left + (1 << (n - 1 - t))
        psi[:, left], psi[:, right] = psi[:, right], psi[:, left]

    # Express both layouts independently of the symbolic edge-list builder.
    if kind == "Ring":
        for t in range(1, n):
            cx(t-1, t)
        cx(n-1, 0)
    else:
        for parity in (1, 0):
            for t in range(1, n):
                if t % 2 == parity:
                    cx(t-1, t)
        if kind == "Brickwork_periodic":
            cx(n-1, 0)

    def observe(active=-1, axis=-1, delta=0.):
        state = psi.copy()
        for j in range(n):
            for col, (func, theta) in enumerate(((rz, a), (ry, b), (rz, g))):
                v = theta[:, j]
                func(state, j, v + delta if j == active and col == axis else v)
        probs = np.abs(state)**2
        require(np.max(np.abs(probs.sum(axis=1)-1)) < TOL, "State norm mismatch")
        return probs @ signs

    result = np.zeros((m, n, 4))
    result[:, :, 0] = observe()
    off = 0.
    for j in range(n):
        for axis in range(3):
            diff = (observe(j, axis, np.pi/2) - observe(j, axis, -np.pi/2)) / 2
            result[:, j, axis+1] = diff[:, j]
            diff[:, j] = 0.
            off = max(off, float(np.abs(diff).max()))
    return result, off


def check_circuits():
    checks = []
    tab = words("Ring", 4)
    require(tab == [list(row) for row in REFERENCE], "Four-wire signed Pauli mismatch")
    for n in CHECK_N:
        x = inputs(n, True)
        for kind in KINDS:
            if n % 2 and kind == KINDS[2]:
                continue
            _, q1 = closed_form(x, words(kind, n))
            q2, off = statevector_path(x, kind)
            errs = np.abs(q1 - q2).max(axis=(0, 1)).tolist()
            worst = max(errs + [off])
            checks.append(dict(topology=kind, n=n, draws=PROBES, outputs=PROBES*n,
                               q_err=errs[0], alpha_err=errs[1], beta_err=errs[2],
                               gamma_err=errs[3], other_wire_err=off, max_error=worst,
                               status="PASS" if worst <= TOL else "FAIL"))

    require(all(c["status"] == "PASS" for c in checks), "Independent circuit comparison failed")
    return checks


def moments():
    """Integrate the three squared Bloch components, independent of sampled arrays."""
    from scipy.integrate import quad
    def fn(t, k):
        a = (SIGMA*t)**2
        den = (1 + a) * (1 + a*a)
        r2 = (1/den, a*a/den, a/(1+a))[k]
        return math.sqrt(2/math.pi) * math.exp(-t*t/2) * r2
    vals = {}
    for k, op in enumerate("XYZ"):
        val, err = quad(fn, 0., np.inf, args=(k,), epsabs=1e-13, epsrel=1e-13)
        require(err < 1e-11, "Quadrature error too large")
        vals[op] = float(val)
    c = 1 / (math.sqrt(2) * SIGMA)
    rz2 = 1 - math.sqrt(math.pi)*c*math.exp(c*c)*math.erfc(c)
    require(abs(vals["Z"]-rz2) < 1e-12 and abs(sum(vals.values()) - 1) < 1e-12,
            "Gaussian second moment check failed")
    return vals


def product2(word, moment):
    return math.prod(moment[op] for op in word if op in moment)


def population(strings, moment):
    # The corresponding means vanish by symmetry under the specified input law.
    xyz = np.array([[product2(w, moment) for w in row] for row in strings])
    mx, my, mz = xyz.T
    va = .25 * (mx + my)
    vq = .5*mz + va
    return xyz, np.stack([vq, va, vq], axis=1)

def paired_bootstrap(obs, n):
    """Reweight complete draws in lockstep, including all wires and geometries."""
    rng = Generator(PCG64(SeedSequence([SEED, 4, 2, 0, n])))
    centered = obs.reshape(DRAWS, -1)
    centered = centered - centered.mean(axis=0)
    second = centered**2
    result = np.empty((REPS, centered.shape[1]))
    for lo in range(0, REPS, 200):
        k = min(200, REPS-lo)
        ids = rng.integers(0, DRAWS, size=(k, DRAWS), dtype=np.int64)
        bins = (ids + DRAWS * np.arange(k)[:, None]).ravel()
        counts = np.bincount(bins, minlength=k*DRAWS).reshape(k, DRAWS).astype(float)
        pv = (counts @ second - (counts @ centered)**2 / DRAWS) / (DRAWS-1)
        if lo == 0:
            expected = np.var(centered[ids[0]], axis=0, ddof=1)
            require(np.allclose(pv[0], expected, rtol=1e-11, atol=1e-14),
                    "Frequency bootstrap and row bootstrap differ")
        result[lo:lo+k] = pv
    require(np.isfinite(result).all() and result.min() > 0., f"Invalid bootstrap variance, n={n}")
    return result.reshape(REPS, *obs.shape[1:])


def ci(x):
    return np.quantile(x, [.025, .975], axis=0, method="linear")


def in_band(v):
    return LOW <= v <= HIGH


def variance_row(kind, n, wire, metric, v, bounds, exact):
    val, lo, hi, theory = map(float, (v, *bounds, exact))
    return dict(topology=kind, n=n, wire=wire, metric=metric, variance=val, lower=lo, upper=hi,
                theory=theory, difference=val-theory, in_band=in_band(val),
                at_2dp=in_band(round(val, 2)), theory_in_band=in_band(theory),
                theory_in_CI=lo <= theory <= hi, CI_vs_band=(
                    "below" if hi < LOW else "above" if lo > HIGH else
                    "inside" if lo >= LOW and hi <= HIGH else "overlap"))


def fit_all(point, population_v, boot):
    """Two scopes x three layouts x three metrics. Fixed n, intercept, equal weights."""
    ns = np.array(N_LIST)
    dx = ns - ns.mean()
    multiplier = dx / (dx @ dx)

    def fit(var):
        require(np.isfinite(var).all() and (var > 0.).all(), "Nonpositive variance in log fit")
        return np.tensordot(multiplier, np.log(var), axes=(0, 0))

    slopes, truth = fit(point), fit(population_v)
    samples = fit(boot)
    qlo, qhi = ci(samples)
    alo, ahi = ci(np.abs(samples))
    rows = []
    for s, scope in enumerate(SCOPES):
        for g, k in enumerate(KINDS):
            for m, metric in enumerate(METRICS):
                ix = (s, g, m)
                v = point[(slice(None), *ix)]
                t = population_v[(slice(None), *ix)]
                b, low, high, tb = [float(a[ix]) for a in (slopes, qlo, qhi, truth)]
                tiny = "inside" if low > -LIMIT and high < LIMIT else (
                    "outside" if low >= LIMIT or high <= -LIMIT else "overlap")
                outside = ns[(v < LOW) | (v > HIGH)]
                out_rounded = [int(n) for n, u in zip(ns, v) if not in_band(round(float(u), 2))]
                fmt = lambda seq: ", ".join(str(a) for a in seq) if len(seq) else "none"
                rows.append(dict(topology=k, scope=scope, metric=metric, minimum=float(v.min()),
                    maximum=float(v.max()), in_band_count=len(ns)-len(outside),
                    slope=b, lower=low, upper=high, CI_vs_margin=tiny, theory_slope=tb,
                    abs_slope=abs(b), abs_lower=float(alo[ix]), abs_upper=float(ahi[ix]),
                    abs_lt_limit=abs(b) < LIMIT, signed_lt_limit=b < LIMIT,
                    abs_3dp_lt_limit=round(abs(b), 3) < LIMIT,
                    log10_slope=b/math.log(10), log10_lower=low/math.log(10),
                    log10_upper=high/math.log(10), intercept=float(np.log(v).mean()-b*ns.mean()),
                    slope_theory_in_CI=low <= tb <= high,
                    theory_min=float(t.min()), theory_max=float(t.max()),
                    theory_in_band_count=int(((t >= LOW) & (t <= HIGH)).sum()),
                    min_n=int(ns[v.argmin()]), max_n=int(ns[v.argmax()]),
                    outside_n=fmt(outside), outside_n_2dp=fmt(out_rounded),
                    outside_n_theory=fmt(ns[(t < LOW) | (t > HIGH)])))
                b2 = np.polyfit(ns.astype(float), np.log(v), 1)[0]
                require(abs(b-b2) < 1e-13, "Inconsistent fit")
    return rows, samples


def export_samples(w, x):
    r, n, _ = x.shape
    w.writerows((n, i+1, j, *row) for (i,j),row in zip(
        ((i,j) for i in range(r) for j in range(n)), x.reshape(-1, x.shape[2])))


def experiment(out, moment, progress):
    raw = out / "samples"
    raw.mkdir()
    all_stats, stats = [], []
    estimate, theory, draws = [], [], []
    with ExitStack() as stack:
        xout = stack.enter_context(compressed_table(raw/"inputs.csv.gz",
                                    ["n", "draw", "wire", "z", "alpha", "beta", "gamma"]))
        ys = [stack.enter_context(compressed_table(raw / f"{k}.csv.gz",
              ["n", "draw", "wire", "X", "Y", "Z", *METRICS, "d_gamma"])) for k in KINDS]
        for n in N_LIST:
            x = inputs(n)
            export_samples(xout, x)
            outputs, exact = [], []
            for g, kind in enumerate(KINDS):
                strings = words(kind, n)
                xyz, obs = closed_form(x, strings)
                _, pop = population(strings, moment)
                require(np.isfinite(obs).all() and np.abs(obs).max() <= 1+TOL, "Bound failed")
                require(np.count_nonzero(obs[..., 3]) == 0, "Inactive gamma is not zero")
                outputs.append(obs[:, :, :3])
                exact.append(pop)
                export_samples(ys[g], np.concatenate((xyz, obs), axis=2))
                if kind == "Ring":
                    require([weight(u) for u in strings[-1]] == [3, n, n], "Ring weights changed")
                else:
                    require(max(weight(u) for row in strings for u in row) <= 4, "Brickwork weight > 4")
            matrix = np.stack(outputs, axis=1)
            v = matrix.var(axis=0, ddof=1)
            th = np.stack(exact)
            b = paired_bootstrap(matrix, n)
            v_ci = ci(b)
            for g, k in enumerate(KINDS):
                for j in range(n):
                    for i, metric in enumerate(METRICS):
                        all_stats.append(variance_row(k, n, j, metric, v[g,j,i],
                                         v_ci[:,g,j,i], th[g,j,i]))

            def summarize(array):
                return np.stack([array[..., -1, :], array.mean(axis=-2)], axis=-3)

            # Input [layout, wire, variable] or [replicate, layout, wire, variable].
            est, theo, resampled = map(summarize, (v, th, b))
            estimate.append(est)
            theory.append(theo)
            draws.append(resampled)
            c = ci(resampled)
            for s, scope in enumerate(SCOPES):
                for g, kind in enumerate(KINDS):
                    for i, metric in enumerate(METRICS):
                        stats.append(variance_row(kind, n, scope, metric, est[s,g,i],
                                                 c[:,s,g,i], theo[s,g,i]))
            progress.append(n)
            print(f"n={n:2d} completed, 3 layouts x {DRAWS} draws, {REPS} paired resamples", flush=True)

    estimate, theory, draws = map(np.stack, (estimate, theory, draws))
    slopes, boot_slope = fit_all(estimate, theory, draws)
    with (raw / "bootstrap.npz").open("xb") as f:
        np.savez_compressed(f, n=np.array(N_LIST), scopes=SCOPES, layouts=KINDS, metrics=METRICS,
                            variance=draws, slope=boot_slope)
    for name, rows in (("Variances", stats), ("Slopes", slopes), ("Wire_variances", all_stats)):
        table(out / f"{name}.csv", rows)
    return stats, slopes, all_stats


def verify_saved(out, stats, all_stats, slopes):
    """Check exported sample alignment and recompute every variance after CSV roundtrip."""
    raw = out/"samples"
    sizes = [(n, DRAWS*n) for n in N_LIST]
    entries = sum(length for n, length in sizes)
    expected = {(r["topology"], r["n"], r["wire"], r["metric"]): r["variance"] for r in all_stats}
    maxdiff = 0.
    for group in ("inputs", *KINDS):
        with gzip.open(raw/f"{group}.csv.gz", "rt", encoding="ascii") as f:
            header = f.readline().rstrip().split(",")
            for n, length in sizes:
                rows = np.loadtxt(f, delimiter=",", max_rows=length, dtype=np.float64)
                require(rows.shape == (length, len(header)) and np.isfinite(rows).all(), "Sample rows")
                rows = rows.reshape(DRAWS, n, -1)
                require((rows[..., 0] == n).all() and (rows[..., 1] == np.arange(1,DRAWS+1)[:,None]).all()
                        and (rows[..., 2] == np.arange(n)).all(), "Sample alignment")
                if group == "inputs":
                    require(np.array_equal(rows[..., 3:], inputs(n)), "Input round trip")
                else:
                    require((rows[..., -1] == 0.).all(), "Nonzero final Rz derivative")
                    vals = rows[..., 6:9].var(axis=0, ddof=1)
                    ref = np.array([[expected[(group,n,j,metric)] for metric in METRICS] for j in range(n)])
                    maxdiff = max(maxdiff, float(np.abs(vals-ref).max()))
            require(not f.read(1), "Trailing sample records")
    require(maxdiff < 1e-12, "Saved variances do not agree with samples")
    with np.load(raw/"bootstrap.npz", allow_pickle=False) as b:
        require(b["variance"].shape==(len(N_LIST),REPS,2,3,3) and b["slope"].shape==(REPS,2,3,3),
                "Bootstrap storage dimensions")
        for key, rows in (("variance",stats), ("slope",slopes)):
            blocks = b[key] if key == "variance" else b[key][None]
            bounds = np.array([ci(m) for m in blocks]).reshape(len(blocks),2,-1).transpose(0,2,1).reshape(-1,2)
            target = np.array([(s["lower"], s["upper"]) for s in rows])
            require(np.allclose(bounds, target, rtol=0, atol=1e-13), "Interval round trip")
    return dict(rows_per_compressed_csv=entries, max_variance_discrepancy=maxdiff,
                bootstrap_intervals="PASS", all_inputs_recovered=True)


def run(out):
    import scipy

    out = out.expanduser().resolve()
    if out.is_relative_to(SCRIPT.parents[2]):
        raise ValueError("Choose a new output directory outside the code tree")
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(KST)
    tic = time.perf_counter()
    log = dict(experiment="gradient_variance", status="RUNNING", start_kst=started.isoformat(),
               python=sys.version, system=sys.platform, numpy=np.__version__, scipy=scipy.__version__,
               source_sha256=sha(SCRIPT), input_law="iid N(0,0.78^2), uniform alpha and beta, gamma=0",
               dtype=["float64","complex128"], seed=SEED, generator="NumPy PCG64 / SeedSequence",
               seed_keys={"draws":[SEED,2,0,"n"], "checks":[SEED,2,1,"n"],"bootstrap":[SEED,4,2,0,"n"]},
               n_list=N_LIST, layouts=KINDS, draws_per_n=DRAWS, probes_per_n=PROBES,
               n_for_checks=CHECK_N, tolerance=TOL, resamples=REPS, quantiles=[.025,.975],
               completed_n=[], failed_conditions=0, logged_issues=[])
    try:
        checks = check_circuits()
        log["statevector"] = dict(status="PASS", layout_size_cases=len(checks),
                                   max_error=max(c["max_error"] for c in checks))
        moment = moments()
        log["bloch_second_moments"] = moment
        stats, slopes, wires = experiment(out, moment, log["completed_n"])
        log.update(shared_draws=len(N_LIST)*DRAWS, layout_draws=len(N_LIST)*DRAWS*len(KINDS),
                   table_rows=dict(variances=len(stats), slopes=len(slopes), wires=len(wires)))
        log["roundtrip"] = verify_saved(out, stats, wires, slopes)
        require(log["source_sha256"] == sha(SCRIPT), "Source changed during the run")
        log.update(status="COMPLETED", source_recheck="PASS",
                   structural_checks={"Ring": "PASS", "Brickwork_max_weight_4": "PASS",
                                      "Table8_signed_strings": "PASS"},
                   scientific_scope="Independent circuit experiment under the recorded assumptions.")
    except BaseException as exc:
        log.update(status="FAILED", failed_conditions=1, error=type(exc).__name__)
        raise
    finally:
        log["end_kst"] = datetime.now(KST).isoformat()
        log["wall_seconds"] = time.perf_counter() - tic
        log["output_sha256"] = {p.relative_to(out).as_posix(): sha(p)
                                for p in sorted(out.rglob("*")) if p.is_file()}
        save_json(out / "run_manifest.json", log)
    print(log["status"], out, round(log["wall_seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check-only", action="store_true", help="Only check small circuits and moments")
    choice.add_argument("--out", type=Path, help="New directory for the three tables, samples and run log")
    args = parser.parse_args()
    if args.check_only:
        for result in check_circuits():
            print(result)
        print("Single-wire second moments", moments())
    else:
        run(args.out)
