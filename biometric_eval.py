#!/usr/bin/env python3
"""
Q-BioFuse biometric evaluation.

Fills the paper's Table III (verification performance) and the unlinkability /
revocability numbers in Section VI-C.

Pipeline, per random chimeric pairing:
  1. Pair N face identities with N fingerprint identities at random (chimeric users).
  2. Split users into a dev set (normalization stats + fusion-weight tuning)
     and a disjoint test set (all reported numbers).
  3. z-score + L2 normalize each modality with dev statistics; fuse by
     weighted concatenation x = [w*f ; (1-w)*p].
  4. Cancelable template: b = 1[R_s x - tau >= 0], with R_s expanded from a
     256-bit seed via SHAKE-256 -> Box-Muller -> orthonormalized rows.
  5. Verification: sample 0 of each user is the enrollment, the rest are probes.
     - unimodal / fused unprotected: cosine similarity
     - protected: Hamming similarity (1 - normalized Hamming distance)
       * normal scenario: impostor's probe uses the impostor's own seed
         (impostor on their own device claiming the victim's identity)
       * stolen-seed scenario: impostor's probe uses the victim's seed
         (victim's device or seed compromised) -- report this honestly
  6. Unlinkability: each user enrolled under two independent seeds (before/after
     revocation); D<->sys of Gomez-Barrero et al., TIFS 2018.

Input: two .npz files, each with
    emb    : float array (n_samples_total, dim)   -- precomputed embeddings
    labels : array (n_samples_total,)             -- identity label per row
Use --synthetic to smoke-test the pipeline without real data (numbers from
synthetic mode must NOT go in the paper).
"""
import argparse
import hashlib
import json
import sys

import numpy as np


# ----------------------------------------------------------------------------
# Data loading and chimeric pairing
# ----------------------------------------------------------------------------
def load_groups(path, n_samples):
    d = np.load(path, allow_pickle=False)
    emb, labels = d["emb"].astype(np.float64), d["labels"]
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(str(lab), []).append(i)
    out = {lab: emb[idx[:n_samples]] for lab, idx in sorted(groups.items())
           if len(idx) >= n_samples}
    if not out:
        sys.exit(f"{path}: no identity has >= {n_samples} samples")
    return out


def make_chimeric(face_g, fp_g, n_users, rng):
    fk, pk = sorted(face_g), sorted(fp_g)
    if n_users > min(len(fk), len(pk)):
        sys.exit(f"n_users={n_users} but only {len(fk)} face / {len(pk)} "
                 f"fingerprint identities have enough samples")
    fsel = rng.choice(len(fk), n_users, replace=False)
    psel = rng.choice(len(pk), n_users, replace=False)
    F = np.stack([face_g[fk[i]] for i in fsel])   # (U, S, d1)
    P = np.stack([fp_g[pk[i]] for i in psel])     # (U, S, d2)
    return F, P


def synthetic_groups(n_ids, n_samples, dim, noise, rng):
    """Identity centre + Gaussian noise. For pipeline testing only."""
    groups = {}
    for i in range(n_ids):
        c = rng.standard_normal(dim)
        groups[f"id{i:04d}"] = c + noise * rng.standard_normal((n_samples, dim))
    return groups


# ----------------------------------------------------------------------------
# Normalization and fusion
# ----------------------------------------------------------------------------
def l2(X):
    return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-12)


def zl2(X, mu, sd):
    return l2((X - mu) / (sd + 1e-8))


def fuse(Fn, Pn, w):
    return np.concatenate([w * Fn, (1.0 - w) * Pn], axis=-1)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def eer_and_frr_at_far(gen, imp, far_target=1e-3):
    """Higher score = more similar. Returns (EER, FRR at FAR<=far_target)."""
    gen, imp = np.sort(gen), np.sort(imp)
    thr = np.unique(np.concatenate([gen, imp]))
    far = 1.0 - np.searchsorted(imp, thr, side="left") / len(imp)
    frr = np.searchsorted(gen, thr, side="left") / len(gen)
    i = np.argmin(np.abs(far - frr))
    eer = (far[i] + frr[i]) / 2.0
    ok = far <= far_target
    frr_at = frr[ok].min() if ok.any() else 1.0
    return float(eer), float(frr_at)


def cosine_gen_imp(E, Pr):
    """E: (U,d) enrollments, Pr: (U,S-1,d) probes, both L2-normalized."""
    sims = np.einsum("ud,vjd->uvj", E, Pr)
    U = E.shape[0]
    gen = sims[np.arange(U), np.arange(U)].ravel()
    imp = sims[~np.eye(U, dtype=bool)].ravel()
    return gen, imp


def hamming_sim(A, B):
    """A: (..., m) bool, B: (..., m) bool -> 1 - normalized Hamming distance."""
    return 1.0 - np.mean(A != B, axis=-1)


def d_sys(mated, nonmated, bins=50, omega=1.0):
    """Global unlinkability D<->sys (Gomez-Barrero et al., IEEE TIFS 2018).
    0 = fully unlinkable, 1 = fully linkable."""
    lo = min(mated.min(), nonmated.min())
    hi = max(mated.max(), nonmated.max())
    edges = np.linspace(lo, hi + 1e-9, bins + 1)
    pm, _ = np.histogram(mated, edges)
    pn, _ = np.histogram(nonmated, edges)
    pm = pm / pm.sum()
    pn = pn / pn.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.where(pn > 0, pm / pn, np.inf)
    x = lr * omega
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(x > 1, 2 * x / (1 + x) - 1, 0.0)
    d = np.where(np.isinf(x), 1.0, d)
    return float(np.sum(pm * d))


# ----------------------------------------------------------------------------
# QRNG-seeded cancelable transform
# ----------------------------------------------------------------------------
class SeedSource:
    """Reads 32-byte seeds from a QRNG dump if given, else from a seeded PRNG
    (statistically equivalent for evaluation; the QRNG matters in deployment)."""

    def __init__(self, rng, qrng_file=None):
        self.rng = rng
        self.buf = open(qrng_file, "rb").read() if qrng_file else None
        self.pos = 0

    def seed(self):
        if self.buf is None:
            return self.rng.bytes(32)
        if self.pos + 32 > len(self.buf):
            sys.exit("QRNG file exhausted; supply more bytes")
        s = self.buf[self.pos:self.pos + 32]
        self.pos += 32
        return s


def projection_matrix(seed, m, d):
    """SHAKE-256(seed) -> uniforms -> Box-Muller Gaussians -> orthonormal rows."""
    n = m * d
    n_pairs = (n + 1) // 2
    raw = hashlib.shake_256(seed).digest(16 * n_pairs)
    u = np.frombuffer(raw, dtype="<u8").reshape(n_pairs, 2)
    u = ((u >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53  # (0,1)
    r = np.sqrt(-2.0 * np.log(u[:, 0]))
    z = np.concatenate([r * np.cos(2 * np.pi * u[:, 1]),
                        r * np.sin(2 * np.pi * u[:, 1])])[:n]
    G = z.reshape(d, m)
    Q, _ = np.linalg.qr(G)          # (d, m), orthonormal columns
    return Q.T                       # (m, d), orthonormal rows


def biohash(X, R, tau=0.0):
    return (X @ R.T - tau) >= 0.0    # (..., m) bool


# ----------------------------------------------------------------------------
# One chimeric pairing
# ----------------------------------------------------------------------------
def run_pairing(face_g, fp_g, args, rng):
    F, P = make_chimeric(face_g, fp_g, args.n_users, rng)
    U = F.shape[0]
    perm = rng.permutation(U)
    n_dev = max(2, int(round(args.dev_frac * U)))
    dev, test = perm[:n_dev], perm[n_dev:]

    # Normalization statistics from dev users only
    Fd, Pd = F[dev].reshape(-1, F.shape[-1]), P[dev].reshape(-1, P.shape[-1])
    fmu, fsd = Fd.mean(0), Fd.std(0)
    pmu, psd = Pd.mean(0), Pd.std(0)
    Fn, Pn = zl2(F, fmu, fsd), zl2(P, pmu, psd)

    # Tune fusion weight on dev users (unprotected fused, cosine)
    best_w, best_e = 0.5, np.inf
    for w in np.round(np.arange(0.0, 1.0001, args.w_step), 4):
        X = l2(fuse(Fn[dev], Pn[dev], w))
        e, _ = eer_and_frr_at_far(*cosine_gen_imp(X[:, 0], X[:, 1:]))
        if e < best_e - 1e-12 or (abs(e - best_e) <= 1e-12 and abs(w - .5) < abs(best_w - .5)):
            best_w, best_e = float(w), e
    w = best_w

    Ft, Pt = Fn[test], Pn[test]
    Xt = fuse(Ft, Pt, w)                        # (Ut, S, d)
    Ut, S, d = Xt.shape
    if args.m > d:
        sys.exit(f"m={args.m} exceeds fused dimension d={d}")
    res = {"w": w}

    # Unimodal and fused unprotected (cosine)
    for name, Z in [("face", Ft), ("fingerprint", Pt), ("fused", l2(Xt))]:
        res[name] = eer_and_frr_at_far(*cosine_gen_imp(Z[:, 0], Z[:, 1:]),
                                       args.far)

    # Protected templates
    seeds = SeedSource(rng, args.qrng_file)
    RA = [projection_matrix(seeds.seed(), args.m, d) for _ in range(Ut)]
    RB = [projection_matrix(seeds.seed(), args.m, d) for _ in range(Ut)]  # after revocation

    enrollA = np.stack([biohash(Xt[u, 0], RA[u]) for u in range(Ut)])        # (Ut, m)
    probes_own = np.stack([biohash(Xt[u, 1:], RA[u]) for u in range(Ut)])   # (Ut, S-1, m)

    gen = hamming_sim(enrollA[:, None, :], probes_own).ravel()
    mask = ~np.eye(Ut, dtype=bool)
    # normal scenario: probe of v under v's own seed vs enrollment of u
    imp_norm = hamming_sim(enrollA[:, None, None, :], probes_own[None, :, :, :])[mask].ravel()
    # stolen-seed scenario: probe of v under u's seed vs enrollment of u
    all_probes = Xt[:, 1:].reshape(-1, d)
    owner = np.repeat(np.arange(Ut), S - 1)
    imp_stolen = []
    for u in range(Ut):
        T = biohash(all_probes[owner != u], RA[u])
        imp_stolen.append(hamming_sim(enrollA[u][None, :], T))
    imp_stolen = np.concatenate(imp_stolen)

    res["protected"] = eer_and_frr_at_far(gen, imp_norm, args.far)
    res["protected_stolen"] = eer_and_frr_at_far(gen, imp_stolen, args.far)

    # Unlinkability + revocability: templates of all samples under seed A vs B
    TA = np.stack([biohash(Xt[u], RA[u]) for u in range(Ut)])   # (Ut, S, m)
    TB = np.stack([biohash(Xt[u], RB[u]) for u in range(Ut)])
    offdiag = ~np.eye(S, dtype=bool)
    mated = np.concatenate([hamming_sim(TA[u][:, None], TB[u][None, :])[offdiag]
                            for u in range(Ut)])
    nm = []
    for _ in range(args.nonmated_samples):
        u, v = rng.choice(Ut, 2, replace=False)
        i, j = rng.integers(S, size=2)
        nm.append(hamming_sim(TA[u, i], TB[v, j]))
    nonmated = np.array(nm)
    res["dsys_protected"] = d_sys(mated, nonmated, args.bins)
    # Revocability: can an old template be matched to the new one? EER near 0.5 = yes, revocable
    res["revocation_eer"] = eer_and_frr_at_far(mated, nonmated)[0]
    res["mated_old_new_mean"] = float(mated.mean())
    res["nonmated_mean"] = float(nonmated.mean())

    # Reference: linkability of unprotected fused templates
    Z = l2(Xt)
    m_un = np.concatenate([(Z[u] @ Z[u].T)[offdiag] for u in range(Ut)])
    nm_un = np.array([Z[u, i] @ Z[v, j] for (u, v), (i, j) in
                      zip((rng.choice(Ut, 2, replace=False) for _ in range(args.nonmated_samples)),
                          rng.integers(S, size=(args.nonmated_samples, 2)))])
    res["dsys_unprotected"] = d_sys(m_un, nm_un, args.bins)

    res["n_test_users"] = int(Ut)
    res["n_genuine"] = int(gen.size)
    res["n_impostor"] = int(imp_norm.size)
    return res


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--face", help="face embeddings .npz (emb, labels)")
    ap.add_argument("--fingerprint", help="fingerprint embeddings .npz (emb, labels)")
    ap.add_argument("--synthetic", action="store_true", help="pipeline smoke test only")
    ap.add_argument("--n-users", type=int, default=100)
    ap.add_argument("--samples", type=int, default=8, help="samples per identity")
    ap.add_argument("--dev-frac", type=float, default=0.25)
    ap.add_argument("--repeats", type=int, default=10, help="number of chimeric pairings")
    ap.add_argument("--m", type=int, default=256, help="template length in bits")
    ap.add_argument("--far", type=float, default=1e-3)
    ap.add_argument("--w-step", type=float, default=0.05)
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--nonmated-samples", type=int, default=20000)
    ap.add_argument("--qrng-file", help="raw QRNG bytes, consumed 32 bytes per seed")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="biometric_results.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.synthetic:
        print("*** SYNTHETIC DATA: for testing the pipeline only, do NOT report ***")
        face_g = synthetic_groups(150, args.samples, 512, 2.6, rng)
        fp_g = synthetic_groups(120, args.samples, 256, 2.2, rng)
    else:
        if not (args.face and args.fingerprint):
            sys.exit("need --face and --fingerprint (or --synthetic)")
        face_g = load_groups(args.face, args.samples)
        fp_g = load_groups(args.fingerprint, args.samples)

    runs = []
    for r in range(args.repeats):
        res = run_pairing(face_g, fp_g, args, rng)
        runs.append(res)
        print(f"pairing {r + 1}/{args.repeats}: w={res['w']:.2f}  "
              f"EER fused={100 * res['fused'][0]:.2f}%  "
              f"protected={100 * res['protected'][0]:.2f}%  "
              f"stolen={100 * res['protected_stolen'][0]:.2f}%  "
              f"Dsys={res['dsys_protected']:.3f}")

    def ms(key, idx=None, pct=True):
        v = np.array([x[key] if idx is None else x[key][idx] for x in runs])
        k = 100.0 if pct else 1.0
        return float(k * v.mean()), float(k * v.std())

    summary = {
        "synthetic": args.synthetic,
        "config": vars(args),
        "rows": {},
    }
    rows = [("Face only", "face"), ("Fingerprint only", "fingerprint"),
            ("Fused (unprotected)", "fused"), ("Fused + cancelable", "protected"),
            ("Fused + cancelable, stolen seed", "protected_stolen")]
    print("\n% ---- Table III rows (LaTeX) ----")
    for label, key in rows:
        e, fr = ms(key, 0), ms(key, 1)
        summary["rows"][key] = {"eer_pct": e, "frr_at_far_pct": fr}
        print(f"{label:<32s} & ${e[0]:.2f} \\pm {e[1]:.2f}$ & ${fr[0]:.2f} \\pm {fr[1]:.2f}$ \\\\")

    for key in ["dsys_protected", "dsys_unprotected", "revocation_eer", "w",
                "mated_old_new_mean", "nonmated_mean"]:
        summary[key] = ms(key, pct=False)
    print("\n% ---- Section VI-C values ----")
    print(f"D<->sys protected   : {summary['dsys_protected'][0]:.3f} +/- {summary['dsys_protected'][1]:.3f}")
    print(f"D<->sys unprotected : {summary['dsys_unprotected'][0]:.3f} +/- {summary['dsys_unprotected'][1]:.3f}")
    print(f"Revocation EER      : {100 * summary['revocation_eer'][0]:.1f}% (near 50% = old/new unlinkable)")
    print(f"Old-vs-new mated mean similarity {summary['mated_old_new_mean'][0]:.3f} "
          f"vs non-mated {summary['nonmated_mean'][0]:.3f}")
    print(f"Fusion weight w     : {summary['w'][0]:.2f} +/- {summary['w'][1]:.2f}")
    print(f"Test users per pairing: {runs[0]['n_test_users']}, "
          f"genuine: {runs[0]['n_genuine']}, impostor: {runs[0]['n_impostor']}")
    if runs[0]["n_impostor"] * args.far < 50:
        print("WARNING: few impostor comparisons at this FAR; FRR@FAR is noisy.")

    summary["runs"] = runs
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
