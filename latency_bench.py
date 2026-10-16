#!/usr/bin/env python3
"""
Q-BioFuse crypto micro-benchmark: per-operation timings and the
per-authentication cost of Table V / Section VI-D.

Measures median wall-clock time per operation (single thread) for
  - ML-KEM-512 / ML-KEM-768: encapsulation (device), decapsulation (edge)
  - X25519 ephemeral ECDH: key generation + shared secret (device), shared secret (edge)
  - HKDF-SHA256, AES-256-GCM encrypt/decrypt of a 32-byte template with AAD

Then combines them with an ASSUMED link profile into per-authentication
latency:  T = T_crypto(device) + T_crypto(edge) + RTT + S / B_up.
The link profiles are modelling assumptions, not measurements; edit LINKS.

Run this ON YOUR TARGET HARDWARE (laptop, Raspberry Pi, phone via Termux):
    pip install cryptography pqcrypto
    python latency_bench.py --out latency_results.json
Timings depend on the machine; results/latency_results.json was produced on
one core of a 2.0 GHz Intel Xeon cloud VM with Python 3.13.
"""
import argparse
import json
import os
import platform
import statistics
import time

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pqcrypto.kem import ml_kem_512, ml_kem_768

TEMPLATE_BYTES = 32          # m = 256 bits
NONCE, TAG = 12, 16
X25519_PK = 32

# name: (uplink bit/s, round-trip time s).  ASSUMED representative values.
LINKS = {
    "WiFi/5G": (20e6, 0.010),
    "NB-IoT-class": (30e3, 1.500),
}


def med_us(fn, n):
    fn()                                            # warm-up
    ts = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t0)
    return statistics.median(ts) / 1e3, statistics.quantiles(ts, n=20)[-1] / 1e3


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def bench(n):
    r = {}
    for name, kem in (("ML-KEM-512", ml_kem_512), ("ML-KEM-768", ml_kem_768)):
        pk, sk = kem.keygen()
        ct, ss = kem.encaps(pk)
        assert kem.decaps(sk, ct) == ss
        r[name] = {
            "keygen_us": med_us(lambda: kem.keygen(), n)[0],
            "encaps_us": med_us(lambda: kem.encaps(pk), n)[0],
            "decaps_us": med_us(lambda: kem.decaps(sk, ct), n)[0],
            "ct_bytes": len(ct), "pk_bytes": len(pk),
        }
    sk_e = X25519PrivateKey.generate()
    pk_e = sk_e.public_key()

    def x_device():
        e = X25519PrivateKey.generate()
        return e.exchange(pk_e), e.public_key()
    e_dev = X25519PrivateKey.generate()
    pk_dev = e_dev.public_key()
    r["X25519"] = {"device_us": med_us(x_device, n)[0],
                   "edge_us": med_us(lambda: sk_e.exchange(pk_dev), n)[0],
                   "ct_bytes": X25519_PK}
    key = os.urandom(32)
    aes = AESGCM(key)
    nonce = os.urandom(NONCE)   # reused only for timing; never reuse a GCM nonce in practice
    pt, aad = os.urandom(TEMPLATE_BYTES), os.urandom(44)
    ct = aes.encrypt(nonce, pt, aad)
    r["AES-GCM"] = {"enc_us": med_us(lambda: aes.encrypt(nonce, pt, aad), n)[0],
                    "dec_us": med_us(lambda: aes.decrypt(nonce, ct, aad), n)[0]}
    ikm = os.urandom(32)
    r["HKDF"] = {"us": med_us(lambda: HKDF(hashes.SHA256(), 32, None, b"ctx").derive(ikm), n)[0]}
    return r


def model(r):
    """Per-authentication crypto time (device + edge) and payload for each scheme."""
    aead = r["AES-GCM"]["enc_us"] + r["AES-GCM"]["dec_us"] + 2 * r["HKDF"]["us"]
    rows = {}
    for name in ("ML-KEM-512", "ML-KEM-768"):
        rows[name] = {"crypto_us": r[name]["encaps_us"] + r[name]["decaps_us"] + aead,
                      "bytes": r[name]["ct_bytes"] + TEMPLATE_BYTES + NONCE + TAG}
    rows["X25519"] = {"crypto_us": r["X25519"]["device_us"] + r["X25519"]["edge_us"] + aead,
                      "bytes": X25519_PK + TEMPLATE_BYTES + NONCE + TAG}
    for name, row in rows.items():
        for link, (bw, rtt) in LINKS.items():
            row[f"total_ms_{link}"] = 1e3 * (rtt + 8 * row["bytes"] / bw) + row["crypto_us"] / 1e3
            row[f"tx_ms_{link}"] = 1e3 * (rtt + 8 * row["bytes"] / bw)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="latency_results.json")
    a = ap.parse_args()
    r = bench(a.n)
    m = model(r)
    out = {"machine": {"cpu": cpu_name(), "python": platform.python_version(),
                       "os": platform.platform(), "n": a.n},
           "links_assumed": {k: {"uplink_bps": v[0], "rtt_s": v[1]} for k, v in LINKS.items()},
           "ops": r, "per_auth": m}
    print(f"CPU: {out['machine']['cpu']}")
    for k, v in r.items():
        print(k, {a_: round(b, 1) if isinstance(b, float) else b for a_, b in v.items()})
    print()
    for k, v in m.items():
        print(f"{k:11s} bytes={v['bytes']:5d} crypto={v['crypto_us']:7.1f} us  "
              + "  ".join(f"{l}: total {v[f'total_ms_{l}']:.2f} ms (tx {v[f'tx_ms_{l}']:.2f})" for l in LINKS))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
