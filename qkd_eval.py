#!/usr/bin/env python3
"""
Q-BioFuse QKD backbone evaluation.

Produces Table II (parameters), the QBER sentence in Section VI-C, and the
key-rate / lambda_max figures and sentence in Section VI-D.

Model (paper Eq. 7): asymptotic decoy-state BB84 key rate with the GLLP bound,
in the infinite-decoy limit (Y1 and e1 known exactly), following
Lo, Ma, Chen, PRL 94, 230504 (2005):

    eta   = eta_bob * 10^(-alpha L / 10)
    Q_mu  = Y0 + 1 - exp(-eta mu)
    E_mu  = [e0 Y0 + e_d (1 - exp(-eta mu))] / Q_mu
    Y1    = Y0 + eta ,  Q1 = Y1 mu exp(-mu) ,  e1 = (e0 Y0 + e_d eta) / Y1
    R     = q { Q1 [1 - H2(e1)] - f Q_mu H2(E_mu) }        (bits / pulse)
    R_key = R * f_rep                                    (bits / s)

mu is optimized at each distance. Finite-key effects are ignored and a
practical vacuum+weak-decoy protocol gives a somewhat lower rate.

Sustainable authentication rate (paper Eq. 8):
    lambda_max(L) = R_key(L) / (p_miss * kappa)
    AES mode : kappa = 256 / rekey_every   (one 256-bit QKD key per N syncs)
    OTP mode : kappa = 8 * payload_bytes + auth_key_bits
               (one-time pad plus Wegman-Carter authentication key per sync)
"""
import argparse
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Parameter set of the GYS experiment as used in Lo-Ma-Chen 2005 (Table I).
PRESETS = {
    "gys": dict(alpha=0.21, e_d=0.033, Y0=1.7e-6, eta_bob=0.045, f=1.22,
                q=0.5, f_rep=2e6),
}


def h2(x):
    x = np.clip(x, 1e-15, 1 - 1e-15)
    return -x * np.log2(x) - (1 - x) * np.log2(1 - x)


def rate_per_pulse(L, mu, p):
    e0 = 0.5
    eta = p["eta_bob"] * 10 ** (-p["alpha"] * L / 10)
    Qmu = p["Y0"] + 1 - np.exp(-eta * mu)
    Emu = (e0 * p["Y0"] + p["e_d"] * (1 - np.exp(-eta * mu))) / Qmu
    Y1 = p["Y0"] + eta
    Q1 = Y1 * mu * np.exp(-mu)
    e1 = (e0 * p["Y0"] + p["e_d"] * eta) / Y1
    R = p["q"] * (Q1 * (1 - h2(e1)) - p["f"] * Qmu * h2(Emu))
    return np.maximum(R, 0.0), Emu


def optimal(L, p, mus=np.linspace(0.01, 1.5, 300)):
    R, E = rate_per_pulse(L, mus, p)
    i = int(np.argmax(R))
    return float(R[i]), float(mus[i]), float(E[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="gys", choices=PRESETS)
    for k in ["alpha", "e_d", "Y0", "eta_bob", "f", "q", "f_rep"]:
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, dest=k,
                        help=f"override preset {k}")
    ap.add_argument("--l-max", type=float, default=150.0)
    ap.add_argument("--report-l", type=float, nargs="+", default=[10, 25, 50, 80, 100])
    ap.add_argument("--p-miss", type=float, nargs="+", default=[0.01, 0.1, 0.5])
    ap.add_argument("--rekey-every", type=int, default=1,
                    help="syncs per 256-bit QKD key in AES mode (1 = conservative)")
    ap.add_argument("--otp-payload-bytes", type=int, default=48,
                    help="template (32 B for m=256) + 16 B identifier")
    ap.add_argument("--auth-key-bits", type=int, default=128)
    ap.add_argument("--qber-threshold", type=float, default=0.11,
                    help="abort threshold (~11%% for one-way BB84 post-processing)")
    ap.add_argument("--attack-l", type=float, default=25.0,
                    help="distance for the intercept-resend QBER analysis")
    ap.add_argument("--out-prefix", default="qkd")
    args = ap.parse_args()

    p = dict(PRESETS[args.preset])
    for k in p:
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)

    kappa = {"AES": 256.0 / args.rekey_every,
             "OTP": 8.0 * args.otp_payload_bytes + args.auth_key_bits}

    Ls = np.linspace(0, args.l_max, 601)
    opt = np.array([optimal(L, p) for L in Ls])
    Rkey = opt[:, 0] * p["f_rep"]
    L_cut = float(Ls[Rkey > 0][-1]) if (Rkey > 0).any() else 0.0

    # ---- report table ----
    print("Parameters:", p)
    print(f"kappa: AES={kappa['AES']:.0f} bits/sync, OTP={kappa['OTP']:.0f} bits/sync")
    print(f"Max secure distance (R>0): {L_cut:.1f} km\n")
    report = {"params": p, "kappa": kappa, "max_distance_km": L_cut, "points": []}
    hdr = "L(km)  mu_opt  QBER(%)  R_key(bit/s)  " + "  ".join(
        f"lam_{m}(pmiss={pm})" for m in kappa for pm in args.p_miss)
    print(hdr)
    for L in args.report_l:
        R, mu, E = optimal(L, p)
        rk = R * p["f_rep"]
        lam = {f"{m}_pmiss{pm}": rk / (pm * kappa[m]) for m in kappa for pm in args.p_miss}
        report["points"].append(dict(L=L, mu_opt=mu, qber=E, R_key=rk, lambda_max=lam))
        print(f"{L:5.0f}  {mu:6.3f}  {100 * E:7.2f}  {rk:12.4g}  " +
              "  ".join(f"{v:18.4g}" for v in lam.values()))

    # ---- intercept-resend: QBER vs fraction of pulses attacked ----
    R0, mu0, E0 = optimal(args.attack_l, p)
    fr = np.linspace(0, 1, 101)
    qber_attack = (1 - fr) * E0 + fr * (0.25 + 0.5 * E0)  # IR adds 25% error on attacked sifted bits
    trip = fr[qber_attack > args.qber_threshold]
    report["intercept_resend"] = dict(
        L=args.attack_l, qber_no_attack=E0, qber_full_attack=float(qber_attack[-1]),
        min_fraction_detected=float(trip[0]) if trip.size else None)
    print(f"\nIntercept-resend at L={args.attack_l:.0f} km: QBER {100 * E0:.2f}% -> "
          f"{100 * qber_attack[-1]:.1f}% under full attack; "
          f"abort threshold {100 * args.qber_threshold:.0f}% crossed when "
          f">= {100 * trip[0]:.0f}% of pulses are attacked" if trip.size else "")

    # ---- figures ----
    plt.rcParams.update({"font.size": 8, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.semilogy(Ls[Rkey > 0], Rkey[Rkey > 0], "k-")
    ax.set_xlabel("Fiber length $L$ (km)")
    ax.set_ylabel("Secret key rate $R_{key}$ (bit/s)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out_prefix}_keyrate.pdf")

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    styles = {"AES": "-", "OTP": "--"}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for m in kappa:
        for c, pm in zip(colors, args.p_miss):
            lam = Rkey / (pm * kappa[m])
            ok = lam > 0
            ax.semilogy(Ls[ok], lam[ok], styles[m], color=c, label=f"{m}, $p_{{miss}}$={pm}")
    ax.set_xlabel("Fiber length $L$ (km)")
    ax.set_ylabel(r"$\lambda_{max}$ (auth/s)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(f"{args.out_prefix}_lambda_max.pdf")

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.plot(100 * fr, 100 * qber_attack, "k-")
    ax.axhline(100 * args.qber_threshold, color="r", ls=":", label="abort threshold")
    ax.set_xlabel("Pulses intercepted (%)")
    ax.set_ylabel("QBER (%)")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out_prefix}_qber_attack.pdf")

    with open(f"{args.out_prefix}_results.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {args.out_prefix}_keyrate.pdf, {args.out_prefix}_lambda_max.pdf, "
          f"{args.out_prefix}_qber_attack.pdf, {args.out_prefix}_results.json")


if __name__ == "__main__":
    main()
