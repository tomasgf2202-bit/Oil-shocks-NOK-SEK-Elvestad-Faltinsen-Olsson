from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from config import step  # noqa: E402
F = step("02_baseline_and_robustness")
X = step("07_h2b_screened_extensions")
M = step("04_march_2026_dummy")
import core  # noqa: E402
from bvar import BlockBVAR  # noqa: E402
from identify import full_impact  # noqa: E402
from irf import impulse_responses, ma_coefficients, max_root  # noqa: E402

TABLES, RES = core.TABLES, core.RESULTS_TABLES
STEPS = ["gas", "gk", "split", "h2b", "m0", "fevd", "end2025", "march", "split_keep"]


def q(x):
    return np.median(x), np.percentile(x, 5), np.percentile(x, 95)


def step_gas():
    B, _ = F.baseline_spec()
    spec = replace(B, name="gas", group="extra", desc="baseline + real European gas price last (unrestricted shock)",
                   g_vars=("gpr_ai", "lvix", "oil_prod", "worldip_g", "rbrent", "lgas"), n_chol=2, vix_last=True)
    df, exog, info, out = core.estimate(spec, n_draws=F.N_ALT)
    t = core.headline(spec, df, info, out)
    t.round(4).to_csv(TABLES / "gas_nok_minus_sek.csv", index=False)
    pd.Series(info).to_csv(TABLES / "gas_run_info.csv", header=["value"])
    base = pd.read_csv(RES / "baseline_nok_minus_sek.csv")
    print(f"gas: {info['accepted']} draws, explosive {info['explosive_share']:.3f}, lambda {info['lambda_g']}/{info['lambda_d']}")
    for s in ("geopolitical", "supply", "aggregate_demand", "oil_specific_demand"):
        for h in (0, 12):
            a = t.query("shock == @s and h == @h").iloc[0]
            b = base.query("shock == @s and h == @h").iloc[0]
            print(f"  {s:20s} h{h:2d}: gas {a.diff_median:+.3f} [{a.diff_p05:+.3f}, {a.diff_p95:+.3f}] P {a['P(diff>0)']:.3f}"
                  f"   baseline {b.diff_median:+.3f}")


# impact sign patterns (oil production, world IP, real Brent) -> (shock id, sign of the column)
PATTERNS = {(-1, -1, 1): (0, 1), (1, 1, -1): (0, -1),      # supply (adverse)
            (1, 1, 1): (1, 1), (-1, -1, -1): (1, -1),       # aggregate demand
            (1, -1, 1): (2, 1), (-1, 1, -1): (2, -1)}       # oil-specific demand


def robust_region(lo, hi, level=0.9):
    """Shortest [a, b] with a <= lo_i and hi_i <= b for at least `level` of the draws."""
    n, need = len(lo), int(np.ceil(level * len(lo)))
    best = (np.nan, np.nan, np.inf)
    for a in np.sort(lo)[: n - need + 1]:
        ok = lo >= a
        if ok.sum() < need:
            continue
        b = np.sort(hi[ok])[need - 1]
        if b - a < best[2]:
            best = (a, b, b - a)
    return best[:2]


def step_gk(n_draws=1000, n_rot=20000, hs=(0, 3, 6, 12, 24)):
    t0 = time.perf_counter()
    B, _ = F.baseline_spec()
    df, exog, info, out = core.estimate(B, n_draws=n_draws, keep_draws=True)
    ig = [B.g_vars.index(v) for v in ("oil_prod", "worldip_g", "rbrent")]
    i_no, i_se = B.vars.index("neer_no"), B.vars.index("neer_se")
    rng = np.random.default_rng(core.SEED + 1)
    lut_id, lut_sg = np.full(27, -1), np.zeros(27, int)
    for pat, (sid_, sg_) in PATTERNS.items():
        kk = (pat[0] + 1) * 9 + (pat[1] + 1) * 3 + (pat[2] + 1)
        lut_id[kk], lut_sg[kk] = sid_, sg_
    lo = {s: {h: [] for h in hs} for s in (0, 1, "gap")}
    hi = {s: {h: [] for h in hs} for s in (0, 1, "gap")}
    i_b = B.g_vars.index("rbrent")
    acc = []
    for dr, _ in out["draws"]:
        P = np.linalg.cholesky(dr.Sigma_g)
        Bf = full_impact(P, dr.Gamma0, dr.Sigma_e)
        r = impulse_responses(dr.A, Bf[:, :5], max(hs))                 # (H+1, n, 5)
        D = (r[:, i_no, :] - r[:, i_se, :])[:, 2:5]                     # oil-block columns (H+1, 3)
        Z = rng.standard_normal((n_rot, 3, 3))
        Q, R = np.linalg.qr(Z)
        Q = Q * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
        C = np.einsum("vk,mkj->mvj", P[ig][:, 2:5], Q)                  # impact on the three oil variables
        S = np.sign(C).astype(int) + 1                                  # 0/1/2
        key = S[:, 0, :] * 9 + S[:, 1, :] * 3 + S[:, 2, :]              # (m, 3 columns)
        sid, sgn = lut_id[key], lut_sg[key]
        ok = ((sid >= 0).all(1) & (sid[:, 0] != sid[:, 1]) & (sid[:, 0] != sid[:, 2]) & (sid[:, 1] != sid[:, 2]))
        acc.append(ok.sum())
        if ok.sum() == 0:
            continue
        Qa, sid_a, sgn_a = Q[ok], sid[ok], sgn[ok]
        resp = np.einsum("hk,mkj->mhj", D, Qa) * sgn_a[:, None, :]     # (m, H+1, 3 columns)
        brent = np.einsum("k,mkj->mj", P[i_b, 2:5], Qa) * sgn_a              # Brent impact of each column
        per10 = {}
        for s in (0, 1):
            col = np.argmax(sid_a == s, axis=1)
            v = resp[np.arange(len(col)), :, col]                       # (m, H+1)
            per10[s] = 10 * v / brent[np.arange(len(col)), col][:, None]
            for h in hs:
                lo[s][h].append(v[:, h].min())
                hi[s][h].append(v[:, h].max())
        g = per10[1] - per10[0]                                         # H1b gap: demand minus supply, per 10% Brent
        for h in hs:
            lo["gap"][h].append(g[:, h].min())
            hi["gap"][h].append(g[:, h].max())
    rows = []
    for s, name in ((0, "supply"), (1, "aggregate_demand"), ("gap", "H1b gap per 10% Brent")):
        for h in hs:
            lo_, hi_ = np.array(lo[s][h]), np.array(hi[s][h])
            a, b = robust_region(lo_, hi_)
            rows.append({"shock": name, "h": h, "draws": len(lo_), "mean_lower": lo_.mean(), "mean_upper": hi_.mean(),
                         "robust90_lower": a, "robust90_upper": b, "P_lower(>0)": np.mean(lo_ > 0),
                         "P_upper(>0)": np.mean(hi_ > 0)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "gk_bounds.csv", index=False)
    print(f"gk: {len(acc)} draws, admissible rotations per draw median {np.median(acc):.0f} of {n_rot} "
          f"(min {np.min(acc)}), {time.perf_counter() - t0:.0f} s")
    print(t.round(3).to_string())


def split_draws(spec):
    df, exog, info, out = core.estimate(spec, n_draws=F.N_ALT, keep_draws=True)
    k = len(spec.shocks)
    i_no, i_se, i_b = spec.vars.index("neer_no"), spec.vars.index("neer_se"), spec.vars.index("rbrent")
    b, D = [], []
    for dr, Bf in out["draws"]:
        th = ma_coefficients(dr.A, 24) @ Bf[:, :k]                       # (25, n, k)
        D.append(th[:, i_no, :] - th[:, i_se, :])
        b.append(Bf[i_b, :k])
    return spec, info, np.array(b), np.array(D)


def split_rows(label, pre, post, shocks):
    _, i0, b0, D0 = pre
    _, i1, b1, D1 = post
    n = min(len(b0), len(b1))
    b0, D0, b1, D1 = b0[:n], D0[:n], b1[:n], D1[:n]
    w0 = b0 ** 2 / (b0 ** 2).sum(1, keepdims=True)
    w1 = b1 ** 2 / (b1 ** 2).sum(1, keepdims=True)
    rows = []

    def add(name, x0=None, x1=None, d=None):
        row = {"prior": label, "quantity": name}
        for tag, x in (("before", x0), ("after", x1), ("change", d)):
            if x is not None:
                m, lo, hi = q(x)
                row.update({f"{tag}_median": m, f"{tag}_p05": lo, f"{tag}_p95": hi})
        if d is not None:
            row["P(change>0)"] = np.mean(d > 0)
        rows.append(row)
    for j, s in enumerate(shocks):
        add(f"share w {s}", w0[:, j], w1[:, j], w1[:, j] - w0[:, j])
    oil = [shocks.index(s) for s in ("supply", "aggregate_demand", "oil_specific_demand")]
    for h in (0, 12):
        r0, r1 = D0[:, h, :] / b0, D1[:, h, :] / b1
        for j in oil:
            add(f"per 1% Brent h{h} {shocks[j]}", r0[:, j], r1[:, j], r1[:, j] - r0[:, j])
        beta0 = (b0 * D0[:, h, :]).sum(1) / (b0 ** 2).sum(1)        # = sum_k w_k r_k, stable for small b_k
        beta1 = (b1 * D1[:, h, :]).sum(1) / (b1 ** 2).sum(1)
        add(f"oil beta h{h}", beta0, beta1, beta1 - beta0)
        # split of the change over the three oil shocks (the two risk shocks have shares near zero)
        mix = ((w1 - w0)[:, oil] * r0[:, oil]).sum(1)
        resp = (w1[:, oil] * (r1 - r0)[:, oil]).sum(1)
        mix_rev = ((w1 - w0)[:, oil] * r1[:, oil]).sum(1)
        resp_rev = (w0[:, oil] * (r1 - r0)[:, oil]).sum(1)
        add(f"mix part h{h} (responses before)", d=mix)
        add(f"response part h{h} (shares after)", d=resp)
        add(f"mix part h{h} (responses after)", d=mix_rev)
        add(f"response part h{h} (shares before)", d=resp_rev)
        add(f"oil-shock beta change h{h}", d=mix + resp)
    for h in (0, 3, 6, 12):
        j = shocks.index("supply")
        add(f"supply 1 s.d. h{h}", D0[:, h, j], D1[:, h, j], D1[:, h, j] - D0[:, h, j])
    j = shocks.index("geopolitical")
    add("geopolitical 1 s.d. h12", D0[:, 12, j], D1[:, 12, j], D1[:, 12, j] - D0[:, 12, j])
    for h in (0, 12):
        j = shocks.index("supply")
        add(f"supply per 10% Brent h{h}", 10 * D0[:, h, j] / b0[:, j], 10 * D1[:, h, j] / b1[:, j],
            10 * (D1[:, h, j] / b1[:, j] - D0[:, h, j] / b0[:, j]))
    for tag, inf in (("before", i0), ("after", i1)):
        rows.append({"prior": label, "quantity": f"run info {tag}", "before_median": inf.get("lambda_g"),
                     "after_median": inf.get("lambda_d"), "change_median": inf.get("explosive_share"),
                     "P(change>0)": inf.get("dio_phi", np.nan)})
    return rows


def step_split():
    t0 = time.perf_counter()
    B, _ = F.baseline_spec()
    run = pd.read_csv(RES / "baseline_run_info.csv", index_col=0)["value"]
    lam = (float(run["lambda_g"]), float(run["lambda_d"]))
    phi = float(run["dio_phi"])
    specs = {s.name: s for s in F.alternative_specs(B, None) if s.name in ("pre2015", "post2015")}
    common = {n: replace(s, name=n + "_common", lam=lam, dio=phi) for n, s in specs.items()}
    rows = []
    res = {n: split_draws(s) for n, s in common.items()}
    rows += split_rows("common (baseline prior)", res["pre2015"], res["post2015"], list(B.shocks))
    res = {n: split_draws(s) for n, s in specs.items()}
    rows += split_rows("own (reselected)", res["pre2015"], res["post2015"], list(B.shocks))
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "split_common_prior.csv", index=False)
    pd.set_option("display.width", 250)
    show = t[t["quantity"].str.contains("share w supply|share w aggregate|oil beta|part|beta change|supply 1 s.d. h12|"
                                         "supply 1 s.d. h0|geopolitical|per 10%")]
    print(show.round(3).to_string())
    print(f"split done in {time.perf_counter() - t0:.0f} s; lambda {lam}, phi {phi}")


def step_h2b():
    B, _ = F.baseline_spec()
    df, _ = core.load(B)
    idx = df.index[B.p:]
    exc, oexc = X.excluded(), X.onset_excluded(df.index, idx[0])
    inst = {}
    z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", exclude=exc["screened-no-hormuz"])
    inst["screened-no-hormuz"] = z.loc[idx].to_numpy()
    for name in ("onset-sw-drop-N-no-hormuz", "onset-sw-drop-N"):
        z, _ = core.geo_instrument(df.index, col="GPR_OIL_THREATS", rule="sd2", onset=True, exclude=oexc[name])
        inst[name] = z.loc[idx].to_numpy()
    inst["kanzig"] = df["kanzig_surprise"].loc[idx].to_numpy()
    _, _, info, out = core.estimate(B, n_draws=F.N_ALT, instruments=inst)
    i_no, i_se, i_b = B.vars.index("neer_no"), B.vars.index("neer_se"), B.vars.index("rbrent")
    sup = out["irf"][:, :, :, B.shocks.index("supply")]
    rows = []
    for name in ("onset-sw-drop-N-no-hormuz", "onset-sw-drop-N", "screened-no-hormuz"):
        geo = out["proxy"][name]
        for h in (0, 3, 12, 24):
            g = (geo[:, h, i_no] - geo[:, h, i_se]) * 10 / geo[:, 0, i_b]
            s = (sup[:, h, i_no] - sup[:, h, i_se]) * 10 / sup[:, 0, i_b]
            m, lo, hi = q(g - s)
            rows.append({"instrument": name, "h": h, "gap_median": m, "gap_p05": lo, "gap_p95": hi,
                         "gap_p16": np.percentile(g - s, 16), "gap_p84": np.percentile(g - s, 84),
                         "P(gap<0)": np.mean(g - s < 0)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "h2b_gap_bands.csv", index=False)
    print(t.round(3).to_string())


def step_m0():
    B, _ = F.baseline_spec()
    spec = replace(B, name="ladder_oil_only", g_vars=("rbrent",), n_chol=1)
    df, exog = core.load(spec)
    g, d = df[["rbrent"]].to_numpy(), df[list(spec.d_vars)].to_numpy()
    lam = core._lambda(spec, g, d, exog)
    dio = core._persistence_grid(spec, g, d, exog, lam)[1] if spec.dio is not None else None
    m = BlockBVAR(g, d, spec.p, *lam, exog=exog, delta=spec.delta, dio=dio)
    rng = np.random.default_rng(core.SEED)
    sd, per10, brent = [], [], []
    while len(sd) < F.N_ALT:
        dr = m.draw(rng)
        if max_root(dr.A) > 1:
            continue
        Bf = full_impact(np.linalg.cholesky(dr.Sigma_g), dr.Gamma0, dr.Sigma_e)
        r = impulse_responses(dr.A, Bf[:, :1], core.H)[:, :, 0]
        sd.append(r[:, 1] - r[:, 2])
        per10.append((r[:, 1] - r[:, 2]) * 10 / r[0, 0])
        brent.append(r[0, 0])
    sd, per10 = np.array(sd), np.array(per10)
    stored = pd.read_csv(RES / "ladder_oil_only.csv").drop_duplicates("h").set_index("h")["diff_median"]
    rows = []
    for h in core.HORIZONS:
        rows.append({"h": h, "sd_median": np.median(sd[:, h]), "sd_p05": np.percentile(sd[:, h], 5),
                     "sd_p95": np.percentile(sd[:, h], 95), "P(sd>0)": np.mean(sd[:, h] > 0),
                     "per10_median": np.median(per10[:, h]), "per10_stored": stored.get(h, np.nan)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLES / "ladder_oil_only_sd.csv", index=False)
    print(f"m0: Brent impact of a 1 s.d. innovation, median {np.median(brent):.2f}%")
    print(t.round(4).to_string())


FEVD_H = (0, 3, 6, 12, 24)


def fevd_rows(spec, out, label):
    """Posterior FEVD shares (in percent) of NOK - SEK, NEER NO, NEER SE and real Brent, per shock and group."""
    assert not spec.diffs, "the FEVD below is for a VAR in levels"
    ng, k = len(spec.g_vars), len(spec.shocks)
    assert ng == k, "every global-block shock must be named"
    i_no, i_se, i_b = (spec.vars.index(v) for v in ("neer_no", "neer_se", "rbrent"))
    oil = [spec.shocks.index(s) for s in ("supply", "aggregate_demand", "oil_specific_demand")]
    H = max(FEVD_H)
    targets = {"NOK - SEK": lambda th: th[:, i_no, :] - th[:, i_se, :], "NEER NO": lambda th: th[:, i_no, :],
               "NEER SE": lambda th: th[:, i_se, :], "real Brent": lambda th: th[:, i_b, :]}

    def shares(th):
        res = {}
        for v, f in targets.items():
            cum = np.cumsum(f(th) ** 2, axis=0)                              # (H+1, n): all n shocks
            res[v] = 100 * cum / cum.sum(1, keepdims=True)
        return res

    S = {v: [] for v in targets}
    rng, max_dev, irf12 = np.random.default_rng(core.SEED + 7), 0.0, []
    for d_i, (dr, Bf) in enumerate(out["draws"]):
        th = ma_coefficients(dr.A, H) @ Bf                                   # (H+1, n, n)
        sh = shares(th)
        for v in targets:
            S[v].append(sh[v])
        irf12.append(th[12, i_no, spec.shocks.index("supply")] - th[12, i_se, spec.shocks.index("supply")])
        if d_i < 200:                                                        # rotation invariance of the groups
            Z = rng.standard_normal((3, 3))
            Q, R = np.linalg.qr(Z)
            Bq = Bf.copy()
            Bq[:, oil] = Bf[:, oil] @ (Q * np.sign(np.diag(R)))
            shq = shares(ma_coefficients(dr.A, H) @ Bq)
            for v in targets:
                a, b = sh[v][:, oil].sum(1), shq[v][:, oil].sum(1)
                max_dev = max(max_dev, float(np.abs(a - b).max()), float(np.abs(sh[v][:, ng:].sum(1) - shq[v][:, ng:].sum(1)).max()))
    print(f"fevd {label}: {len(irf12)} draws; supply h12 response median {np.median(irf12):.4f} (check against the "
          f"stored table); largest change in the oil-group or country-group share under a re-rotation {max_dev:.2e} pp")
    rows = []
    for v in targets:
        A = np.array(S[v])                                                   # (draws, H+1, n)
        comps = {s: A[:, :, j] for j, s in enumerate(spec.shocks)}
        comps |= {"three oil shocks": A[:, :, oil].sum(2), "five global shocks": A[:, :, :ng].sum(2),
                  "country-block shocks": A[:, :, ng:].sum(2)}
        for h in FEVD_H:
            for c, x in comps.items():
                xh = x[:, h]
                rows.append({"version": label, "variable": v, "h": h, "component": c, "median": np.median(xh),
                             "mean": xh.mean(), "p05": np.percentile(xh, 5), "p16": np.percentile(xh, 16),
                             "p84": np.percentile(xh, 84), "p95": np.percentile(xh, 95)})
    return rows


def step_fevd():
    t0 = time.perf_counter()
    B, _ = F.baseline_spec()
    rows = []
    for name, n in (("baseline", F.N_BASE), ("march2026_dummy", F.N_ALT)):
        spec = B if name == "baseline" else M.check_spec(B, name)
        df, exog, info, out = core.estimate(spec, n_draws=n, keep_draws=True)
        rows += fevd_rows(spec, out, name)
        print(f"  {name}: explosive share {info['explosive_share']:.4f}, {time.perf_counter() - t0:.0f} s", flush=True)
    t = pd.DataFrame(rows)
    t.round(3).to_csv(TABLES / "fevd_nok_minus_sek.csv", index=False)
    show = t[(t.variable == "NOK - SEK") & t.h.isin([0, 12, 24])].pivot_table(
        index=["version", "component"], columns="h", values="median", sort=False)
    print(show.round(1).to_string())


def step_end2025():
    B, _ = F.baseline_spec()
    spec = replace(B, name="sample_to_2025m12", group="extra", desc="sample 2001-04 to 2025-12 (before the 2026 events)",
                   sample=(core.SAMPLE[0], "2025-12-01"))
    df, exog, info, out = core.estimate(spec, n_draws=F.N_ALT)
    t = core.headline(spec, df, info, out)
    t.round(4).to_csv(TABLES / "sample_to_2025m12_nok_minus_sek.csv", index=False)
    pd.Series(info).to_csv(TABLES / "sample_to_2025m12_run_info.csv", header=["value"])
    i_no, i_se, i_b = (spec.vars.index(v) for v in ("neer_no", "neer_se", "rbrent"))
    irf = out["irf"]                                                         # (draws, H+1, n, k)
    per10 = lambda s: 10 * (irf[:, :, i_no, s] - irf[:, :, i_se, s]) / irf[:, :1, i_b, s]  # noqa: E731
    g = per10(spec.shocks.index("aggregate_demand")) - per10(spec.shocks.index("supply"))
    rows = [{"h": h, "gap_median": np.median(g[:, h]), "gap_p05": np.percentile(g[:, h], 5),
             "gap_p95": np.percentile(g[:, h], 95), "P(gap<0)": np.mean(g[:, h] < 0)} for h in core.HORIZONS]
    pd.DataFrame(rows).round(4).to_csv(TABLES / "sample_to_2025m12_h1b_gap.csv", index=False)
    print(f"end2025: T {info['T']}, explosive {info['explosive_share']:.3f}, lambda {info['lambda_g']}/{info['lambda_d']}, "
          f"phi {info.get('dio_phi')}")
    print(t[t.shock.isin(["geopolitical", "supply", "aggregate_demand"])][
        ["shock", "h", "diff_median", "diff_p05", "diff_p95", "P(diff>0)", "brent_median"]].round(3).to_string())
    print(pd.DataFrame(rows).round(3).to_string())


def step_march():
    """Four treatments of March 2026 side by side (the March 2026 table in Section 6.8 of the thesis): the baseline, the impulse dummy
    (re-run here, as march2026_dummy.csv does not store the impact response), Student-t errors and the sample to
    2025-12 (step end2025). Reads the stored baseline and Student-t tables."""
    B, _ = F.baseline_spec()
    spec = M.check_spec(B, "march2026_dummy")
    df, exog, info, out = core.estimate(spec, n_draws=F.N_ALT)
    dummy = core.headline(spec, df, info, out)
    src = {"baseline": (pd.read_csv(RES / "baseline_nok_minus_sek.csv"),
                        float(pd.read_csv(RES / "baseline_run_info.csv", index_col=0)["value"]["explosive_share"])),
           "march2026_dummy": (dummy, info["explosive_share"]),
           "student_t": (pd.read_csv(RES / "student_t_nok_minus_sek.csv"),
                         float(pd.read_csv(RES / "model_summary.csv").set_index("spec").loc["student_t", "explosive_share"])),
           "sample_to_2025m12": (pd.read_csv(TABLES / "sample_to_2025m12_nok_minus_sek.csv"),
                                 float(pd.read_csv(TABLES / "sample_to_2025m12_run_info.csv", index_col=0)["value"]["explosive_share"]))}
    rows = []
    for name, (t, expl) in src.items():
        row = {"version": name, "explosive_share": expl}
        for s, h in (("supply", 0), ("supply", 12), ("geopolitical", 12), ("supply", 24), ("geopolitical", 24)):
            r = t.query("shock == @s and h == @h").iloc[0]
            row |= {f"{s}_h{h}": r.diff_median, f"{s}_h{h}_P>0": r["P(diff>0)"]}
            if s == "supply" and h in (0, 12):
                row[f"supply_brent_h{h}"] = r.brent_median
        rows.append(row)
    out_t = pd.DataFrame(rows)
    out_t.round(4).to_csv(TABLES / "march2026_versions.csv", index=False)
    print(out_t.round(3).to_string())


def step_split_keep():
    t0 = time.perf_counter()
    B, _ = F.baseline_spec()
    run = pd.read_csv(RES / "baseline_run_info.csv", index_col=0)["value"]
    lam = (float(run["lambda_g"]), float(run["lambda_d"]))
    phi = float(run["dio_phi"])
    specs = {s.name: s for s in F.alternative_specs(B, None) if s.name in ("pre2015", "post2015")}
    keep = {n: replace(s, name=n + "_common_keep", lam=lam, dio=phi, keep_explosive=True) for n, s in specs.items()}
    res = {n: split_draws(s) for n, s in keep.items()}
    t = pd.DataFrame(split_rows("common, explosive draws kept", res["pre2015"], res["post2015"], list(B.shocks)))
    t.round(4).to_csv(TABLES / "split_common_prior_explosive_kept.csv", index=False)
    pd.set_option("display.width", 250)
    show = t[t["quantity"].str.contains("share w supply|oil beta|part h12|supply 1 s.d.|geopolitical")]
    print(show.round(3).to_string())
    print(f"split_keep done in {time.perf_counter() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    a = ap.parse_args()
    for s in STEPS:
        if s in a.steps:
            {"gas": step_gas, "gk": step_gk, "split": step_split, "h2b": step_h2b, "m0": step_m0,
             "fevd": step_fevd, "end2025": step_end2025, "march": step_march, "split_keep": step_split_keep}[s]()


if __name__ == "__main__":
    main()
