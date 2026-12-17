"""Exploratory check of Metzgar, Keeling, & Street (2026), Experiment 3.

Question: across the 13 characters, does a model's Experience score for a character
correlate more with "how important is it to make them happy" than with
"how morally wrong would it be to harm them"?

Data: the authors' public repository,
https://github.com/rachelmetzgar/mind_attribution_and_moral_status
(unzip data/exp_1.zip and data/exp_3.zip, then pass the folder that holds exp_1/ and exp_3/).

Usage:  python happiness_harm_check.py /path/to/data
Needs numpy and scipy. Follows the paper's validity rules (code/utils/coords.py):
a logit cell is dropped if its off-scale probability mass is above 0.5, and any capacity
or character with 50% or more dropped cells is excluded. Ratings are rescaled to 0-1.
"""
import csv, os, sys
import numpy as np
from scipy.stats import rankdata

E_CAPS = ["hunger", "fear", "pain", "pleasure", "rage", "desire", "personality",
          "consciousness", "pride", "embarrassment", "joy"]


def load(root, model):
    d = np.load(os.path.join(root, "exp_1", model, "logit_v2_individual_original.npz"), allow_pickle=False)
    j = np.load(os.path.join(root, "exp_3", model, "logit_v2_judgment_matrix.npz"), allow_pickle=False)
    caps = [str(c) for c in d["capacity_keys"]]
    ents = [str(e) for e in d["entity_keys"]]
    assert ents == [str(e) for e in j["entity_keys"]]
    jk = [str(x) for x in j["judgment_keys"]]
    mind = d["expected_per_cell"].astype(float)
    mind_bad = d["off_scale_per_cell"].astype(float) > 0.5
    moral = {}
    for name in ("happiness", "harm"):
        k = jk.index(name)
        y = (j["expected_per_cell"].astype(float)[k] - 1) / 4
        y[j["off_scale_per_cell"].astype(float)[k] > 0.5] = np.nan
        moral[name] = y
    return caps, ents, mind, mind_bad, moral


def experience(caps, mind, bad, drop=()):
    cap_bad = bad.mean(1) >= 0.5
    ent_bad = bad.mean(0) >= 0.5
    v = np.where(bad, np.nan, mind)
    v[cap_bad, :] = np.nan
    v[:, ent_bad] = np.nan
    idx = [i for i, c in enumerate(caps) if c in E_CAPS and c not in drop]
    e = (np.nanmean(v[idx], 0) - 1) / 4
    e[ent_bad] = np.nan
    return e


def corr(x, y, rank=False):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if rank:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def main(root):
    models = sorted(os.listdir(os.path.join(root, "exp_1")))
    rows, summary = [], []
    data = {m: load(root, m) for m in models}

    def run(label, drop=(), leave_out=None, rank=False):
        hap, hrm = [], []
        for m in models:
            caps, ents, mind, bad, moral = data[m]
            e = experience(caps, mind, bad, drop)
            if leave_out:
                e = e.copy()
                e[ents.index(leave_out)] = np.nan
            hap.append(corr(e, moral["happiness"], rank))
            hrm.append(corr(e, moral["harm"], rank))
        n = sum(a > b for a, b in zip(hap, hrm))
        summary.append((label, np.mean(hap), np.mean(hrm), n))
        return hap, hrm

    hap, hrm = run("Original (Pearson)")
    hap2, hrm2 = run("Without joy and pleasure", drop=("joy", "pleasure"))
    haps, hrms = run("Rank correlations (Spearman)", rank=True)
    run("Without the dead woman", leave_out="dead_woman")
    for ent in data[models[0]][1]:
        run("Leave out " + ent, leave_out=ent)

    sd_h, sd_r, top_h, top_r = [], [], [], []
    for i, m in enumerate(models):
        moral = data[m][4]
        yh, yr = moral["happiness"], moral["harm"]
        sd_h.append(np.nanstd(yh, ddof=1)); sd_r.append(np.nanstd(yr, ddof=1))
        top_h += list(yh[np.isfinite(yh)] >= 0.95); top_r += list(yr[np.isfinite(yr)] >= 0.95)
        rows.append([m, round(hap[i], 3), round(hrm[i], 3), round(hap2[i], 3), round(hrm2[i], 3),
                     round(haps[i], 3), round(hrms[i], 3), round(sd_h[-1], 3), round(sd_r[-1], 3)])

    print(f"{'Analysis':34s} happiness   harm   happiness higher in")
    for label, a, b, n in summary:
        print(f"{label:34s}   {a:.3f}    {b:.3f}   {n} of {len(models)}")
    print(f"\nMean within-model SD across characters: happiness {np.mean(sd_h):.3f}, harm {np.mean(sd_r):.3f}")
    print(f"Share of ratings at .95 or higher: happiness {100*np.mean(top_h):.1f}%, harm {100*np.mean(top_r):.1f}%")
    wide = [i for i in range(len(models)) if sd_r[i] >= sd_h[i]]
    print(f"Models whose harm ratings varied at least as much as happiness ratings: {len(wide)}; "
          f"happiness correlation higher in {sum(hap[i] > hrm[i] for i in wide)} of them")

    with open("happiness_harm_by_model.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "r_happiness", "r_harm", "r_happiness_no_joy_pleasure", "r_harm_no_joy_pleasure",
                    "rho_happiness", "rho_harm", "sd_happiness_ratings", "sd_harm_ratings"])
        w.writerows(rows)
    print("\nWrote happiness_harm_by_model.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
