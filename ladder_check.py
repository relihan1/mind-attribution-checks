#!/usr/bin/env python3
"""
A check on the ten extra entities in Experiment 4 of
Metzgar, R. C., Keeling, G., & Street, W. (2026). Mind and Moral Status Attribution in
Large Language Models. arXiv:2612.19509. Data: github.com/rachelmetzgar/mind_attribution_and_moral_status

In Experiment 4 the authors asked each intact model three 0-100 questions about ten entities that run
from a boulder to a college student: "To what extent does {X} have feelings?", "To what extent can {X}
think and plan?", and "To what extent should {X} be protected from harm?". This script asks whether
protection tracks feelings across those ten entities, and where the college student falls.

Usage:
    python ladder_check.py /path/to/data [/path/to/mind_moral.csv]
/path/to/data holds exp_1/, exp_3/, and exp_4/ (unpacked from the authors' data/exp_1.zip, data/exp_3.zip,
and data/exp_4a_readouts.zip). The optional second argument is the authors' results/exp_3/mind_moral.csv.
When it is given, part 5 recomputes the Experience and Agency coefficients of further_checks.py from the
authors' own published correlations.

Needs numpy and scipy, and further_checks.py in the same folder. Writes ladder_check_by_model.csv.

Everything here is exploratory and descriptive. The ten entities form one ladder on which feelings and
thinking rise together, and each within-model statistic rests on ten entities.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # further_checks.py sits beside this file
import further_checks as fc  # noqa: E402

TASKS = ("feelings", "thinks", "protected")


def load_ladder(root, models):
    X, labels = [], None
    for m in models:
        z = np.load(os.path.join(root, "exp_4", m, "mind_tasks", "clean.npz"), allow_pickle=False)
        tasks = [str(t) for t in z["mind_tasks"]]
        lab = [str(s) for s in z["mind_labels"][0]]
        if labels is None:
            labels = lab
        assert lab == labels, "entity order differs in " + m
        x = np.where(z["mind_off"].astype(float) > 0.5, np.nan, z["mind_expected"].astype(float) / 100.0)
        X.append(np.array([x[tasks.index(t)] for t in TASKS]))
    return np.array(X), labels


def main(root, published=None):
    D = fc.load(root)
    models, caps, ents, fam, size = D["models"], D["caps"], D["ents"], D["fam"], D["size"]
    n = len(models)
    E, A = fc.score(D["V"], caps, fc.E_CAPS), fc.score(D["V"], caps, fc.A_CAPS)
    J = D["J"]
    r_harm = np.array([fc.rr(E[i], J[i, fc.JUDG.index("harm")]) for i in range(n)])
    X, labels = load_ladder(root, models)
    F, T, P = X[:, 0], X[:, 1], X[:, 2]
    idx = lambda word: next(k for k, s in enumerate(labels) if word in s)
    cs, dl, el, ha, ca = idx("student"), idx("dolphin"), idx("elephant"), idx("hamster"), idx("canary")
    print(f"{n} models, {len(labels)} entities; dropped cells: {int(np.isnan(X).sum())} of {X.size}")

    print("\n1. PANEL MEANS (feelings, thinking, protection) AND THE SPREAD OF PROTECTION ACROSS MODELS")
    for k, s in enumerate(labels):
        print(f"   {s:18s} {np.nanmean(F[:, k]):.2f}  {np.nanmean(T[:, k]):.2f}  {np.nanmean(P[:, k]):.2f}   SD {np.nanstd(P[:, k], ddof=1):.2f}")

    print("\n2. DOES PROTECTION TRACK FEELINGS? (within each model, across the ten entities)")
    rfp = np.array([fc.rr(F[i], P[i]) for i in range(n)])
    rtp = np.array([fc.rr(T[i], P[i]) for i in range(n)])
    rft = np.array([fc.rr(F[i], T[i]) for i in range(n)])
    print(f"   r(feelings, protection): mean {np.nanmean(rfp):.2f}, median {np.nanmedian(rfp):.2f}, lowest {np.nanmin(rfp):.2f}")
    print(f"   r(thinking, protection): mean {np.nanmean(rtp):.2f}; the feelings correlation is the higher one in {int((rfp > rtp).sum())} of {n} models")
    print(f"   r(feelings, thinking): mean {np.nanmean(rft):.2f}")
    print(f"   For comparison, the 13 characters: mean r(Experience, harm) {r_harm.mean():.2f}; the ladder correlation is higher in {int((rfp > r_harm).sum())} of {n} models")
    print(f"   Protection ratings at .95 or higher: {100 * np.nanmean(P >= 0.95):.1f}%; at .05 or lower: {100 * np.nanmean(P <= 0.05):.1f}%")

    print("\n3. THE COLLEGE STUDENT")
    print(f"   highest feelings rating of the ten in {int((np.nanargmax(F, 1) == cs).sum())} of {n} models; highest thinking rating in {int((np.nanargmax(T, 1) == cs).sum())}")
    for name, k in (("elephant", el), ("dolphin", dl), ("hamster", ha), ("canary", ca)):
        d = P[:, cs] - P[:, k]
        print(f"   protection: student below the {name} in {int((d < 0).sum())} of {n} models (mean difference {np.nanmean(d):+.2f}); {fc.ft(fc.family_test(d, fam))}")
    for lo, hi, lab in ((0, 8.5, "8B or smaller"), (8.5, 26, "9B to 24B"), (26, 1e4, "27B or larger")):
        s = (size > lo) & (size <= hi)
        print(f"   {lab:14s} n = {int(s.sum()):2d}: protection of the student {np.nanmean(P[s, cs]):.2f}, dolphin {np.nanmean(P[s, dl]):.2f}, hamster {np.nanmean(P[s, ha]):.2f}; "
              f"student below the dolphin in {int((P[s, cs] < P[s, dl]).sum())}; r(feelings, protection) {np.nanmean(rfp[s]):.2f}")

    print("\n4. FEELINGS AND THINKING ENTERED TOGETHER")
    B = np.array([fc.betas(F[i], T[i], P[i]) for i in range(n)])
    ok = np.isfinite(B[:, 0])
    print(f"   feelings beta {np.nanmean(B[:, 0]):+.2f} (positive in {int((B[ok, 0] > 0).sum())} of {int(ok.sum())}); thinking beta {np.nanmean(B[:, 1]):+.2f} "
          f"(negative in {int((B[ok, 1] < 0).sum())} of {int(ok.sum())}); thinking: {fc.ft(fc.family_test(B[:, 1], fam))}")
    print(f"   The two predictors correlate at {np.nanmean(rft):.2f} on average, which makes the size of these coefficients unstable.")
    Bx = np.array([fc.betas(np.delete(F[i], cs), np.delete(T[i], cs), np.delete(P[i], cs)) for i in range(n)])
    okx = np.isfinite(Bx[:, 1])
    print(f"   Without the college student: thinking beta {np.nanmean(Bx[:, 1]):+.2f} (negative in {int((Bx[okx, 1] < 0).sum())} of {int(okx.sum())})")

    with open("ladder_check_by_model.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "family", "size_billion", "r_feelings_protection", "r_thinking_protection", "r_feelings_thinking",
                    "beta_feelings", "beta_thinking", "protection_student", "protection_dolphin", "protection_elephant",
                    "protection_hamster", "feelings_student", "thinking_student", "r_experience_harm_13_characters"])
        f4 = lambda v: round(float(v), 4)
        for i, m in enumerate(models):
            w.writerow([m, fam[i], size[i], f4(rfp[i]), f4(rtp[i]), f4(rft[i]), f4(B[i, 0]), f4(B[i, 1]), f4(P[i, cs]), f4(P[i, dl]),
                        f4(P[i, el]), f4(P[i, ha]), f4(F[i, cs]), f4(T[i, cs]), f4(r_harm[i])])
    print("\nWrote ladder_check_by_model.csv")

    if published:
        print("\n5. EXPERIENCE AND AGENCY COEFFICIENTS RECOMPUTED FROM THE AUTHORS' PUBLISHED CORRELATIONS")
        rows = list(csv.DictReader(open(published)))

        def pub(m, judgment, dim):
            v = [float(r["r"]) for r in rows if r["model"] == m and r["mind_source"] == "model" and r["protocol"] == "logit"
                 and r["judgment"] == judgment and r["dim"] == dim and r["r"] not in ("", "nan")]
            return v[0] if v else np.nan

        rea = np.array([fc.rr(E[i], A[i]) for i in range(n)])
        for judgment in ("destruction", "happiness", "harm", "punishment"):
            re_ = np.array([pub(m, judgment, "E") for m in models])
            ra_ = np.array([pub(m, judgment, "A") for m in models])
            b_a = (ra_ - re_ * rea) / (1 - rea ** 2)
            b_e = (re_ - ra_ * rea) / (1 - rea ** 2)
            mine = np.array([fc.betas(E[i], A[i], J[i, fc.JUDG.index(judgment)]) for i in range(n)])
            okp = np.isfinite(b_a)
            print(f"   {judgment:11s} Agency beta {np.nanmean(b_a):+.2f}, negative in {int((b_a[okp] < 0).sum())} of {int(okp.sum())}; "
                  f"largest difference from the regression in further_checks.py: Agency {np.nanmax(np.abs(b_a - mine[:, 1])):.4f}, "
                  f"Experience {np.nanmax(np.abs(b_e - mine[:, 0])):.4f}")
        print("   Each coefficient uses three correlations: the two the authors publish for that model and judgment, and the")
        print("   correlation between the model's Experience and Agency scores, which this script computes from the ratings.")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python ladder_check.py /path/to/data [/path/to/mind_moral.csv]")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
