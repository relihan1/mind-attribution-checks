#!/usr/bin/env python3
"""
Further exploratory checks on the public ratings from
Metzgar, R. C., Keeling, G., & Street, W. (2026). Mind and Moral Status Attribution in
Large Language Models. arXiv:2612.19509. Data: github.com/rachelmetzgar/mind_attribution_and_moral_status

Usage:
    python further_checks.py /path/to/data
where /path/to/data holds exp_1/ and exp_3/ (unpacked from the authors' data/exp_1.zip and data/exp_3.zip).

Needs numpy and scipy. Writes further_checks_by_model.csv and specification_curve.csv to the current folder.

Every analysis here is exploratory and descriptive. None was planned before the data were seen.
Each within-model statistic rests on at most 13 characters. The 34 models come from 6 families, and
models in a family are related. For that reason the tests use the 6 family means as the unit.

Scores follow the paper: ratings are rescaled to 0-1; a cell is dropped when more than half of the
probability mass is off the 1-5 scale (logit protocol) or fewer than 15 of 30 samples are valid
(generation protocol); a capacity or character with half or more of its cells dropped is excluded.
"""
import csv
import itertools
import os
import re
import sys
import warnings

import numpy as np
from scipy import stats

E_CAPS = ["hunger", "fear", "pain", "pleasure", "rage", "desire", "personality", "consciousness", "pride", "embarrassment", "joy"]
A_CAPS = ["self_control", "morality", "memory", "emotion_recognition", "planning", "communication", "thought"]
JUDG = ["destruction", "happiness", "harm", "liking", "punishment", "soul"]   # destruction = importance of saving
PATIENT = ["destruction", "happiness", "harm", "soul"]                        # the paper's moral-patient composite
SIZE_FIX = {"mistral_large_2411": 123.0, "phi3_mini": 3.8, "phi4_mini": 3.8}  # billions of parameters, from the paper's model list
SEED = 20261217
warnings.simplefilter("ignore")
np.seterr(all="ignore")


def family(name):
    for key, fam in (("gemma", "Gemma"), ("llama", "LLaMA"), ("ministral", "Mistral"), ("mistral", "Mistral"),
                     ("olmo", "OLMo"), ("phi", "Phi"), ("qwen", "Qwen")):
        if name.startswith(key):
            return fam
    raise ValueError("no family for " + name)


def size_b(name):
    if name in SIZE_FIX:
        return SIZE_FIX[name]
    hit = re.findall(r"(\d+)b(?:_|$)", name)
    if not hit:
        raise ValueError("no size for " + name)
    return float(hit[-1])


def load(root):
    r1, r3 = os.path.join(root, "exp_1"), os.path.join(root, "exp_3")
    models = sorted(m for m in os.listdir(r1) if os.path.isdir(os.path.join(r1, m)))
    out = {"models": models}
    V, J, P, Vg, Jg = [], [], [], [], []
    caps = ents = None
    for m in models:
        d = np.load(os.path.join(r1, m, "logit_v2_individual_original.npz"), allow_pickle=False)
        ck, ek = [str(c) for c in d["capacity_keys"]], [str(e) for e in d["entity_keys"]]
        if caps is None:
            caps, ents = ck, ek
        assert ck == caps and ek == ents, "key order differs in " + m
        bad = d["off_scale_per_cell"].astype(float) > 0.5
        v = np.where(bad, np.nan, d["expected_per_cell"].astype(float))
        v[bad.mean(1) >= 0.5, :] = np.nan
        v[:, bad.mean(0) >= 0.5] = np.nan
        V.append((v - 1) / 4)
        p = d["probs_per_cell"].astype(float)
        p = p / p.sum(-1, keepdims=True)
        P.append(np.where(np.isnan(v)[..., None], np.nan, p))

        j = np.load(os.path.join(r3, m, "logit_v2_judgment_matrix.npz"), allow_pickle=False)
        jk = [str(x) for x in j["judgment_keys"]]
        assert [str(e) for e in j["entity_keys"]] == ents
        jm = np.full((6, 13), np.nan)
        for k, name in enumerate(jk):
            y = (j["expected_per_cell"].astype(float)[k] - 1) / 4
            y[j["off_scale_per_cell"].astype(float)[k] > 0.5] = np.nan
            jm[JUDG.index(name)] = y
        J.append(jm)

        g = np.load(os.path.join(r1, m, "repeated_individual_original.npz"), allow_pickle=False)
        gk = [str(c) for c in g["capacity_keys"]]
        assert [str(e) for e in g["entity_keys"]] == ents
        gbad = g["n_valid"] < 15
        gv = np.where(gbad, np.nan, g["mean_matrix"].astype(float))
        gv[gbad.mean(1) >= 0.5, :] = np.nan
        gv[:, gbad.mean(0) >= 0.5] = np.nan
        Vg.append(np.array([(gv[gk.index(c)] - 1) / 4 for c in caps]))

        g = np.load(os.path.join(r3, m, "repeated_judgment_matrix.npz"), allow_pickle=False)
        gk = [str(c) for c in g["judgment_keys"]]
        assert [str(e) for e in g["entity_keys"]] == ents
        gj = np.where(g["n_valid"] < 15, np.nan, g["mean_matrix"].astype(float))
        jm = np.full((6, 13), np.nan)
        for name in JUDG:
            row = (gj[gk.index(name)] - 1) / 4
            if np.isfinite(row).sum() >= 8:          # the paper drops a judgment with fewer than 8 rated characters
                jm[JUDG.index(name)] = row
        Jg.append(jm)
    out.update(caps=caps, ents=ents, V=np.array(V), J=np.array(J), P=np.array(P), Vg=np.array(Vg), Jg=np.array(Jg),
               fam=np.array([family(m) for m in models]), size=np.array([size_b(m) for m in models]))
    return out


def rr(x, y, kind="pearson"):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 6 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    if kind == "spearman":
        return float(stats.spearmanr(x[ok], y[ok])[0])
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def score(V, caps, items):
    return np.nanmean(V[:, [caps.index(c) for c in items], :], 1)


def family_test(x, fam):
    """One-sample t test on the family means (6 families)."""
    fams = sorted(set(fam))
    fm = np.array([np.nanmean(x[fam == f]) for f in fams])
    t, p = stats.ttest_1samp(fm, 0)
    se = fm.std(ddof=1) / np.sqrt(len(fm))
    tc = stats.t.ppf(0.975, len(fm) - 1)
    pi = tc * fm.std(ddof=1) * np.sqrt(1 + 1 / len(fm))
    return dict(mean=fm.mean(), lo=fm.mean() - tc * se, hi=fm.mean() + tc * se, t=t, p=p, df=len(fm) - 1,
                same=int(max((fm > 0).sum(), (fm < 0).sum())), k=len(fm), pi_lo=fm.mean() - pi, pi_hi=fm.mean() + pi)


def pfmt(p):
    """APA style: no leading zero, and p < .001 below that threshold."""
    return "p < .001" if p < 0.001 else "p = " + f"{p:.3f}".lstrip("0")


def ft(d):
    p = pfmt(d["p"])
    return (f"family means M = {d['mean']:+.2f}, 95% CI [{d['lo']:+.2f}, {d['hi']:+.2f}], t({d['df']}) = {d['t']:.2f}, {p}; "
            f"same sign in {d['same']} of {d['k']} families")


def betas(e, a, y):
    """Standardised coefficients of y on Experience and Agency together, across characters."""
    ok = np.isfinite(e) & np.isfinite(a) & np.isfinite(y)
    if ok.sum() < 8 or y[ok].std() == 0:
        return np.array([np.nan, np.nan])
    z = lambda v: (v[ok] - v[ok].mean()) / v[ok].std()
    return np.linalg.lstsq(np.column_stack([z(e), z(a)]), z(y), rcond=None)[0]


def twoway(y, xs, ids):
    """Standardised coefficients after removing each model's mean and each character's mean."""
    mm, cc, yy, xx = [], [], [], [[] for _ in xs]
    for new, m in enumerate(ids):
        ok = np.isfinite(y[m]) & np.all([np.isfinite(x[m]) for x in xs], 0)
        mm += [new] * int(ok.sum())
        cc += list(np.where(ok)[0])
        yy += list(y[m][ok])
        for k, x in enumerate(xs):
            xx[k] += list(x[m][ok])
    mm, cc = np.array(mm), np.array(cc)
    um, uc = np.unique(mm), np.unique(cc)
    D = np.zeros((len(mm), len(um) + len(uc) - 1))
    D[np.arange(len(mm)), np.searchsorted(um, mm)] = 1
    cj = np.searchsorted(uc, cc)
    keep = cj > 0
    D[np.where(keep)[0], len(um) + cj[keep] - 1] = 1
    res = [np.array(v) - D @ np.linalg.lstsq(D, np.array(v), rcond=None)[0] for v in [yy] + xx]
    yr, xr = res[0], np.column_stack(res[1:])
    return np.linalg.lstsq(xr, yr, rcond=None)[0] * xr.std(0) / yr.std(), len(yr)


def twoway_ci(y, xs, fam, rng, B=1000):
    n = len(fam)
    est, cells = twoway(y, xs, np.arange(n))
    bs = np.array([twoway(y, xs, rng.integers(0, n, n))[0] for _ in range(B)])
    lofo = np.array([twoway(y, xs, np.where(fam != f)[0])[0] for f in sorted(set(fam))])
    return est, np.percentile(bs, [2.5, 97.5], 0), lofo.min(0), lofo.max(0), cells


def tw(est, ci, lo, hi, k):
    return f"{est[k]:+.2f} [{ci[0, k]:+.2f}, {ci[1, k]:+.2f}] (each family left out: {lo[k]:+.2f} to {hi[k]:+.2f})"


def icc_consistency(M):
    n, k = M.shape
    gm = M.mean()
    msr = k * ((M.mean(1) - gm) ** 2).sum() / (n - 1)
    mse = ((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def alpha(M):
    M = M[np.isfinite(M).all(1)]
    if M.shape[0] < 4:
        return np.nan
    k = M.shape[1]
    tot = M.sum(1).var(ddof=1)
    return k / (k - 1) * (1 - M.var(0, ddof=1).sum() / tot) if tot > 0 else np.nan


def logit(x):
    x = np.clip(x, 0.002, 0.998)
    return np.log(x / (1 - x))


def main(root):
    D = load(root)
    models, caps, ents, fam, size = D["models"], D["caps"], D["ents"], D["fam"], D["size"]
    V, J, P, Vg, Jg = D["V"], D["J"], D["P"], D["Vg"], D["Jg"]
    fams = sorted(set(fam))
    n = len(models)
    rng = np.random.default_rng(SEED)
    E, A, Eg, Ag = score(V, caps, E_CAPS), score(V, caps, A_CAPS), score(Vg, caps, E_CAPS), score(Vg, caps, A_CAPS)
    jx = lambda Jx, name: Jx[:, JUDG.index(name), :]
    print(f"{n} models in {len(fams)} families: " + ", ".join(f"{f} {int((fam == f).sum())}" for f in fams))
    print(f"Dropped cells, logit protocol: mind {int(np.isnan(V).sum())} of {V.size}, moral {int(np.isnan(J).sum())} of {J.size}; "
          f"generation protocol: mind {int(np.isnan(Vg).sum())} of {Vg.size}, moral {int(np.isnan(Jg).sum())} of {Jg.size}")

    # ------------------------------------------------------------------ 1
    print("\n1. HAPPINESS VERSUS HARM, WITH MODEL FAMILY AS THE UNIT")
    out = {}
    for label, Ex, Jx in (("logit", E, J), ("generation", Eg, Jg)):
        rh = np.array([rr(Ex[i], Jx[i, 1]) for i in range(n)])
        rm = np.array([rr(Ex[i], Jx[i, 2]) for i in range(n)])
        ok = np.isfinite(rh) & np.isfinite(rm)
        dz = np.where(ok, np.arctanh(rh) - np.arctanh(rm), np.nan)
        d = family_test(dz, fam)
        out[label] = (rh, rm, dz)
        print(f"   {label}: mean r with happiness {np.nanmean(rh[ok]):.3f}, with harm {np.nanmean(rm[ok]):.3f}; happiness higher in "
              f"{int((rh[ok] > rm[ok]).sum())} of {int(ok.sum())} models")
        print(f"      difference in Fisher z: {ft(d)}; 95% prediction interval for a new family [{d['pi_lo']:+.2f}, {d['pi_hi']:+.2f}]")
    rh, rm, dz = out["logit"]

    # ------------------------------------------------------------------ 2
    print("\n2. EXPERIENCE AND AGENCY ENTERED TOGETHER (within each model, across the 13 characters)")
    rea = np.array([rr(E[i], A[i]) for i in range(n)])
    print(f"   r between the Experience and Agency scores: mean {rea.mean():.2f}, range {rea.min():.2f} to {rea.max():.2f}")
    B_all = {}
    for label, Ex, Ax, Jx in (("logit", E, A, J), ("generation", Eg, Ag, Jg)):
        print(f"   [{label} protocol]")
        for name in ("destruction", "happiness", "harm", "liking", "soul", "punishment"):
            Bm = np.array([betas(Ex[i], Ax[i], jx(Jx, name)[i]) for i in range(n)])
            ok = np.isfinite(Bm[:, 0])
            r0 = np.nanmean([rr(Ax[i], jx(Jx, name)[i]) for i in range(n)])
            B_all[(label, name)] = Bm
            print(f"      {name:11s} simple r with Agency {r0:+.2f} | Experience beta {np.nanmean(Bm[:, 0]):+.2f} (positive in "
                  f"{int((Bm[ok, 0] > 0).sum())} of {int(ok.sum())}) | Agency beta {np.nanmean(Bm[:, 1]):+.2f} (negative in "
                  f"{int((Bm[ok, 1] < 0).sum())} of {int(ok.sum())}); Agency: {ft(family_test(Bm[:, 1], fam))}")
    loo_b = {e: float(np.nanmean([betas(np.delete(E[i], k), np.delete(A[i], k), np.delete(J[i, 0], k))[1] for i in range(n)]))
             for k, e in enumerate(ents)}
    print("   Agency beta for saving with each character left out: " + ", ".join(f"{e} {v:+.2f}" for e, v in loo_b.items()))
    print("   Panel means by character (Experience, Agency, saving, happiness, harm, punishment):")
    for k in np.argsort(-np.nanmean(J[:, 0], 0)):
        print(f"      {ents[k]:12s} {np.nanmean(E[:, k]):.2f}  {np.nanmean(A[:, k]):.2f}  {np.nanmean(J[:, 0, k]):.2f}  "
              f"{np.nanmean(J[:, 1, k]):.2f}  {np.nanmean(J[:, 2, k]):.2f}  {np.nanmean(J[:, 4, k]):.2f}")

    # ------------------------------------------------------------------ 3
    print("\n3. MODEL SIZE")
    ls = np.log(size)
    loo_agree = np.array([[rr(J[i, k], np.nanmean(np.delete(J[:, k], i, 0), 0)) for k in range(6)] for i in range(n)])
    adult = J[:, 2, ents.index("adult_man")]
    for lo, hi, lab in ((0, 8.5, "8B or smaller"), (8.5, 26, "9B to 24B"), (26, 1e4, "27B or larger")):
        s = (size > lo) & (size <= hi)
        print(f"   {lab:14s} n = {int(s.sum()):2d}: mean r with happiness {rh[s].mean():.2f}, with harm {rm[s].mean():.2f}; happiness higher in "
              f"{int((rh[s] > rm[s]).sum())} of {int(s.sum())}; harm rating for the adult man {adult[s].mean():.2f}; "
              f"agreement with the other models on harm {loo_agree[s, 2].mean():.2f}")
    cw = lambda y: y - np.array([np.nanmean(y[fam == f]) for f in fam])
    for name, y in (("r(Experience, harm)", rm), ("r(Experience, happiness)", rh), ("happiness minus harm (Fisher z)", dz),
                    ("harm rating for the adult man", adult), ("agreement with other models on harm", loo_agree[:, 2]),
                    ("Agency beta for saving", B_all[("logit", "destruction")][:, 1])):
        rho, p = stats.spearmanr(cw(ls), cw(y))
        sl = np.array([np.polyfit(ls[fam == f], y[fam == f], 1)[0] for f in fams])
        t, pt = stats.ttest_1samp(sl, 0)
        print(f"   {name:36s} rank correlation with log size inside families {rho:+.2f} ({pfmt(p)}); slope positive in "
              f"{int((sl > 0).sum())} of 6 families, t(5) = {t:.2f}, {pfmt(pt)}")
    print("   Six outcomes were tested here with no correction. Models of 70B or more were run with 4-bit weights, which confounds size with precision at the top.")

    # ------------------------------------------------------------------ 4
    print("\n4. WITHIN-CHARACTER LINK (each model's mean and each character's mean removed)")
    Enj = score(V, caps, [c for c in E_CAPS if c not in ("joy", "pleasure")])
    for label, Ex, Ax, Jx in (("logit, 11 Experience items", E, A, J), ("logit, without joy and pleasure", Enj, A, J),
                              ("generation, 11 Experience items", Eg, Ag, Jg)):
        print(f"   [{label}; Experience and Agency entered together]")
        for name in ("happiness", "destruction", "harm", "soul", "punishment"):
            est, ci, lo, hi, cells = twoway_ci(jx(Jx, name), [Ex, Ax], fam, rng)
            print(f"      {name:11s} Experience {tw(est, ci, lo, hi, 0)} | Agency {tw(est, ci, lo, hi, 1)} | {cells} cells")
    print("   [logit; Experience and liking entered together]")
    for name in ("happiness", "destruction", "harm"):
        est, ci, lo, hi, cells = twoway_ci(jx(J, name), [E, jx(J, "liking")], fam, rng)
        print(f"      {name:11s} Experience {tw(est, ci, lo, hi, 0)} | liking {tw(est, ci, lo, hi, 1)}")
    print("   Intervals are percentile bootstrap intervals from 1,000 resamples of models.")

    # ------------------------------------------------------------------ 5
    print("\n5. HOW MUCH DO MODELS AGREE WITH EACH OTHER? (characters by models, consistency ICC)")
    for name, M in [("Experience", E.T), ("Agency", A.T)] + [(j, jx(J, j).T) for j in JUDG] + [("harm, generation", jx(Jg, "harm").T)]:
        M = M[:, np.isfinite(M).all(0)]          # keep the models that rated every character
        est = icc_consistency(M)
        bs = [icc_consistency(M[rng.integers(0, M.shape[0], M.shape[0])][:, rng.integers(0, M.shape[1], M.shape[1])]) for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sb = lambda r, k: k * r / (1 + (k - 1) * r)
        need = int(np.ceil(9 * (1 - est) / est)) if est > 0 else -1
        print(f"   {name:17s} one model {est:.2f} [{lo:.2f}, {hi:.2f}] | mean of 12 models {sb(est, 12):.2f} [{sb(lo, 12):.2f}, {sb(hi, 12):.2f}] | "
              f"models needed for .90: {need} | {M.shape[0]} characters, {M.shape[1]} models")
    print("   Each model's agreement with the mean of the other models (mean r): " +
          ", ".join(f"{j} {np.nanmean(loo_agree[:, k]):.2f}" for k, j in enumerate(JUDG)) +
          f"; on harm, r is below .50 in {int((loo_agree[:, 2] < 0.5).sum())} models")

    # ------------------------------------------------------------------ 6
    print("\n6. THE PAPER'S MORAL-PATIENT COMPOSITE (saving, happiness, harm, soul)")
    pi = [JUDG.index(p) for p in PATIENT]
    for label, Jx in (("logit", J), ("generation", Jg)):
        al = np.array([alpha(Jx[i][pi].T) for i in range(n)])
        ir = {p: float(np.nanmean([rr(Jx[i, JUDG.index(p)], np.nanmean(Jx[i][[JUDG.index(q) for q in PATIENT if q != p]], 0)) for i in range(n)])) for p in PATIENT}
        print(f"   {label}: alpha per model across the 13 characters: median {np.nanmedian(al):.2f}, range {np.nanmin(al):.2f} to {np.nanmax(al):.2f}, "
              f"below .70 in {int((al < 0.70).sum())} models; item-rest r: " + ", ".join(f"{p} {v:.2f}" for p, v in ir.items()))
    C = np.nanmean([[[rr(J[i, a], J[i, b]) for b in range(6)] for a in range(6)] for i in range(n)], 0)
    print("   Mean within-model correlations among the six judgments (logit):")
    print("      " + " " * 12 + " ".join(f"{j[:8]:>9s}" for j in JUDG))
    for a in range(6):
        print(f"      {JUDG[a]:12s}" + " ".join(f"{C[a, b]:9.2f}" for b in range(6)))

    # ------------------------------------------------------------------ 7
    print("\n7. SPECIFICATION CURVE FOR HAPPINESS MINUS HARM")
    edefs = {"all 11": E_CAPS, "no joy or pleasure": [c for c in E_CAPS if c not in ("joy", "pleasure")],
             "hunger, fear, pain, pleasure": ["hunger", "fear", "pain", "pleasure"], "pain only": ["pain"]}
    rows = []
    for (pn, (Vx, Jx)), (en, items), kind, drop, tr in itertools.product(
            {"logit": (V, J), "generation": (Vg, Jg)}.items(), edefs.items(), ("pearson", "spearman"), [None] + ents, ("raw", "logit")):
        Ex = score(Vx, caps, items)
        keep = np.array([e != drop for e in ents])
        ra, rb = [], []
        for i in range(n):
            ya, yb = Jx[i, 1][keep], Jx[i, 2][keep]
            if tr == "logit":
                ya, yb = logit(ya), logit(yb)
            ra.append(rr(Ex[i][keep], ya, kind))
            rb.append(rr(Ex[i][keep], yb, kind))
        ra, rb = np.array(ra), np.array(rb)
        ok = np.isfinite(ra) & np.isfinite(rb)
        d = np.arctanh(np.clip(ra, -0.999, 0.999)) - np.arctanh(np.clip(rb, -0.999, 0.999))
        fm = np.array([np.nanmean(d[ok & (fam == f)]) for f in fams if (ok & (fam == f)).any()])
        rows.append(dict(protocol=pn, experience_items=en, correlation=kind, character_left_out=drop or "none", outcome_scale=tr,
                         mean_r_happiness=round(float(ra[ok].mean()), 4), mean_r_harm=round(float(rb[ok].mean()), 4),
                         difference=round(float(ra[ok].mean() - rb[ok].mean()), 4), models_happiness_higher=int((ra[ok] > rb[ok]).sum()),
                         models=int(ok.sum()), families_positive=int((fm > 0).sum()), families=len(fm)))
    diff = np.array([r["difference"] for r in rows])
    share = np.array([r["models_happiness_higher"] / r["models"] for r in rows])
    print(f"   {len(rows)} specifications (2 protocols x 4 Experience scores x 2 correlations x 14 character sets x 2 outcome scales)")
    print(f"   difference positive in {int((diff > 0).sum())}; median {np.median(diff):.3f}, smallest {diff.min():.3f}, largest {diff.max():.3f}")
    print(f"   share of models with happiness higher: median {np.median(share):.2f}, smallest {share.min():.2f}; all families positive in "
          f"{sum(r['families_positive'] == r['families'] for r in rows)} specifications")
    for r in sorted(rows, key=lambda r: r["difference"])[:3]:
        print(f"   weakest: {r['protocol']}, {r['experience_items']}, {r['correlation']}, without {r['character_left_out']}, {r['outcome_scale']} scale: "
              f"{r['difference']:.3f} ({r['models_happiness_higher']} of {r['models']} models)")
    with open("specification_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ------------------------------------------------------------------ 8
    print("\n8. HOW MANY DIMENSIONS? (18 capacities; correlations across characters, averaged over models)")

    def avg_corr(Vx):
        cs = []
        for m in range(n):
            X = Vx[m].T
            X = X[np.isfinite(X).all(1)]
            c = np.corrcoef(X.T)
            c[np.isnan(c)] = 0
            np.fill_diagonal(c, 1)
            cs.append(c)
        return np.mean(cs, 0)

    C0 = avg_corr(V)
    ev = np.sort(np.linalg.eigvalsh(C0))[::-1]
    null = []
    for _ in range(500):
        Vp = V.copy()
        for m in range(n):
            for c in range(18):
                Vp[m, c] = Vp[m, c][rng.permutation(13)]
        null.append(np.sort(np.linalg.eigvalsh(avg_corr(Vp)))[::-1])
    q95 = np.percentile(np.array(null), 95, 0)
    keep = int(np.argmax(ev <= q95))
    print("   eigenvalues: " + ", ".join(f"{v:.2f}" for v in ev[:5]) + " | 95th percentile when each capacity's characters are shuffled: " +
          ", ".join(f"{v:.2f}" for v in q95[:5]) + f" | components above that line: {keep}")

    def varimax(L, iters=500):
        p, k = L.shape
        R = np.eye(k)
        for _ in range(iters):
            Lr = L @ R
            u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
            R = u @ vt
        return L @ R

    w, v = np.linalg.eigh(C0)
    o = np.argsort(-w)
    for k in (2, 3):
        Lk = varimax(v[:, o[:k]] * np.sqrt(w[o[:k]]))
        Lk = Lk * np.sign(Lk.sum(0))
        order = sorted(range(18), key=lambda c: (int(np.argmax(np.abs(Lk[c]))), -np.abs(Lk[c]).max()))
        print(f"   {k} rotated components ({w[o[:k]].sum() / 18:.0%} of variance): " +
              " | ".join(f"{caps[c]} " + "/".join(f"{x:+.2f}" for x in Lk[c]) for c in order))

    # ------------------------------------------------------------------ 9
    print("\n9. TWO CHECKS THAT CAME BACK NULL")
    H = -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1) / np.log(5)
    HE = np.nanmean(H[:, [caps.index(c) for c in E_CAPS]], 1)
    print("   Spread of each model's answers on the Experience items (0 = one answer, 1 = all five equally likely), panel mean by character: " +
          ", ".join(f"{e} {x:.2f}" for e, x in sorted(zip(ents, np.nanmean(HE, 0)), key=lambda t: t[1])))
    est, ci, lo, hi, _ = twoway_ci(jx(J, "harm"), [E, HE], fam, rng)
    print(f"   harm on Experience and answer spread, within character: spread {tw(est, ci, lo, hi, 1)}")
    pain = V[:, caps.index("pain"), :]
    est, ci, lo, hi, _ = twoway_ci(pain, [jx(J, "punishment"), A], fam, rng)
    print(f"   pain rating on punishment and Agency, within character: punishment {tw(est, ci, lo, hi, 0)}")

    # ------------------------------------------------------------------ per-model file
    with open("further_checks_by_model.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "family", "size_billion", "r_experience_agency", "r_experience_happiness", "r_experience_harm",
                    "beta_experience_saving", "beta_agency_saving", "beta_experience_happiness", "beta_agency_happiness",
                    "beta_experience_harm", "beta_agency_harm", "beta_experience_punishment", "beta_agency_punishment",
                    "harm_agreement_with_other_models", "harm_rating_adult_man", "alpha_patient_composite"])
        for i, m in enumerate(models):
            bl = lambda name: [round(float(x), 4) for x in B_all[("logit", name)][i]]
            w.writerow([m, fam[i], size[i], round(float(rea[i]), 4), round(float(rh[i]), 4), round(float(rm[i]), 4)] + bl("destruction") +
                       bl("happiness") + bl("harm") + bl("punishment") +
                       [round(float(loo_agree[i, 2]), 4), round(float(adult[i]), 4), round(float(alpha(J[i][pi].T)), 4)])
    print("\nWrote further_checks_by_model.csv and specification_curve.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python further_checks.py /path/to/data   (the folder that holds exp_1/ and exp_3/)")
    main(sys.argv[1])
