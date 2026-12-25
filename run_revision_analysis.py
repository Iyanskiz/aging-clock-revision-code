"""
Revision analysis for Aging manuscript 020995 (CpG methylation aging clock paper).

What it does, with real public data only:
  1. Streams the GEO series matrices for GSE40279 (Hannum, whole blood, 450K, n=656)
     and GSE87571 (Johansson, whole blood, 450K) and keeps only the CpGs it needs.
  2. Gets each CpG's annotated gene from the Illumina 450K platform file (GPL13534).
  3. Rebuilds Table 1: which of the paper's 11 CpGs are in Horvath, Hannum, PhenoAge
     and GrimAge (published coefficient files in clock_coefficients/), at CpG level and
     at gene level.
  4. Fits elastic net models (11-site, 3-site, ELOVL2-only, Jung 2019 5-site) on
     GSE40279 and tests them on GSE87571. Scores Horvath and Hannum on the same test set.
  5. Refits for the ablation (drop one site at a time, and add sites one at a time).
  6. Makes real-data versions of Figures 1, 2 and 4 and writes results.json.

Run it:
  pip install numpy pandas scikit-learn matplotlib
  python run_revision_analysis.py

It downloads about 2 GB (streamed, not saved) and takes a while. Everything goes in
./revision_output/. Send back revision_output/results.json and the PNG files.

Settings you can change are right below.
"""

# ---------------- settings ----------------
TRAIN_GSE = "GSE40279"
TEST_GSE = "GSE87571"
OUT_DIR = "revision_output"
COEF_DIR = "clock_coefficients"   # folder with Horvath1.csv, Hannum.csv, PhenoAge.csv, GrimAgeV1.csv
RANDOM_SEED = 42
CV_FOLDS = 10
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]
# Local copies (optional). Leave as None to stream from GEO.
LOCAL_MATRIX = {"GSE40279": None, "GSE87571": None}
LOCAL_PLATFORM = None
# GSE87571's series matrix has no beta table, so its betas come from the GEO supplementary
# processed matrix (split by sample columns into two parts). All parts are read.
SUPPL_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/"
TEST_SUPPL = {"GSE87571": [SUPPL_BASE + "GSE87571_matrix1of2.txt.gz", SUPPL_BASE + "GSE87571_matrix2of2.txt.gz"]}
MIN_CPG_COVERAGE = 0.80   # stop if the test set has fewer than this share of the wanted CpGs

PAPER_11 = ["cg16867657", "cg24724428", "cg19572487", "cg06493994", "cg25410668",
            "cg02228185", "cg00087911", "cg21296230", "cg17861230", "cg13911392",
            "cg09809672"]
PAPER_GENES = {"cg16867657": "ELOVL2", "cg24724428": "ELOVL2", "cg19572487": "ELOVL2",
               "cg06493994": "FHL2", "cg25410668": "FHL2", "cg02228185": "KLF14",
               "cg00087911": "KLF14", "cg21296230": "TRIM59", "cg17861230": "C1orf132",
               "cg13911392": "ELOVL2", "cg09809672": "FHL2"}
PANEL_3 = ["cg16867657", "cg06493994", "cg02228185"]
ELOVL2_ONLY = ["cg16867657"]
# The five-gene forensic markers as used by Jung et al. 2019 (check against that paper).
JUNG_5 = ["cg16867657", "cg06639320", "cg14361627", "cg07553761", "cg10501210"]
FORENSIC_GENES = ["ELOVL2", "FHL2", "KLF14", "TRIM59", "C1orf132", "MIR29B2C", "MIR29B2CHG"]
FIG1_SITES = ["cg16867657", "cg06493994", "cg02228185", "cg21296230", "cg17861230"]
# ------------------------------------------

import gzip, io, json, os, re, sys, urllib.request
import numpy as np
import pandas as pd

GEO_MATRIX_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/{nnn}/{gse}/matrix/{gse}_series_matrix.txt.gz"
GEO_PLATFORM_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL13534&targ=self&form=text&view=data"


def log(*a):
    print(*a, flush=True)


def load_coefs(name):
    df = pd.read_csv(os.path.join(COEF_DIR, name + ".csv"))
    return df


def clock_sets():
    sets = {}
    for name, label in [("Horvath1", "Horvath"), ("Hannum", "Hannum"),
                        ("PhenoAge", "PhenoAge"), ("GrimAgeV1", "GrimAge")]:
        df = load_coefs(name)
        col = "var" if name.startswith("GrimAge") else "CpGmarker"
        sets[label] = set(x for x in df[col].astype(str) if x.startswith("cg") or x.startswith("ch."))
    return sets


def open_text(url_or_path):
    if url_or_path.startswith("http"):
        log("  streaming", url_or_path)
        resp = urllib.request.urlopen(url_or_path)
        raw = resp
    else:
        raw = open(url_or_path, "rb")
    if url_or_path.endswith(".gz"):
        return io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8", errors="replace")
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


def read_series_matrix(gse, wanted):
    nnn = gse[:-3] + "nnn"
    src = LOCAL_MATRIX.get(gse) or GEO_MATRIX_URL.format(nnn=nnn, gse=gse)
    meta, rows, header = {}, {}, None
    in_table = False
    wanted_prefixes = set(wanted)
    for line in open_text(src):
        if not in_table:
            if line.startswith("!Sample_characteristics_ch1") or line.startswith("!Sample_source_name_ch1") \
                    or line.startswith("!Sample_geo_accession") or line.startswith("!Sample_title"):
                parts = [p.strip().strip('"') for p in line.rstrip("\n").split("\t")]
                meta.setdefault(parts[0], []).append(parts[1:])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            continue
        if line.startswith("!series_matrix_table_end"):
            break
        if header is None:
            header = [p.strip('"') for p in line.rstrip("\n").split("\t")]
            continue
        tab = line.find("\t")
        pid = line[:tab].strip('"')
        if pid in wanted_prefixes:
            vals = line.rstrip("\n").split("\t")[1:]
            rows[pid] = [float(v) if v not in ("", "null", "NA", "NaN") else np.nan for v in vals]
    if header is None:
        raise RuntimeError(f"{gse}: no data table in the series matrix")
    samples = header[1:]
    beta = pd.DataFrame(rows, index=samples)
    # find the age row
    age = None
    for vals in meta.get("!Sample_characteristics_ch1", []):
        if vals and re.match(r"^\s*age", vals[0], re.I):
            nums = []
            for v in vals:
                m = re.search(r"age[^:]*:\s*([0-9.]+)", v, re.I)
                nums.append(float(m.group(1)) if m else np.nan)
            age = pd.Series(nums, index=samples)
            break
    if age is None:
        raise RuntimeError(f"{gse}: could not find an age field in the sample characteristics")
    ok = age.notna()
    titles = meta.get("!Sample_title", [[""] * len(samples)])[0]
    gsm = meta.get("!Sample_geo_accession", [samples])[0]
    info = pd.DataFrame({"title": titles, "gsm": gsm}, index=samples)
    log(f"  {gse} series matrix: {ok.sum()} samples with age, {beta.shape[1]} of {len(wanted)} wanted CpGs in its table")
    return beta[ok], age[ok], info[ok]


def read_suppl_betas(gse, urls, wanted, info):
    """Read the processed beta matrix (CpG rows x sample columns) from every supplementary part,
    keeping only wanted CpGs, and match its columns to the series-matrix samples."""
    parts, files = [], []
    for url in urls:
        files.append(url.rsplit("/", 1)[-1])
        header, rows = None, {}
        for line in open_text(url):
            if header is None:
                header = [h.strip().strip('"') for h in line.rstrip("\n").split("\t")]
                continue
            tab = line.find("\t")
            pid = line[:tab].strip('"')
            if pid in wanted:
                vals = line.rstrip("\n").split("\t")[1:]
                rows[pid] = [float(v) if v.strip('"') not in ("", "null", "NA", "NaN") else np.nan for v in vals]
        part = pd.DataFrame(rows, index=header[1:])   # samples x CpG
        log(f"    {files[-1]}: {part.shape[0]} columns, {part.shape[1]} wanted CpGs")
        parts.append(part)
    allcols = pd.concat(parts, axis=0)
    if allcols.index.duplicated().any():
        raise RuntimeError(f"{gse}: duplicate column headers across supplementary parts")
    # each sample has a beta column (Xn) and a detection p-value column (Xn.1); drop the p-value ones
    pcols = [c for c in allcols.index if re.search(r"\.\d+$", c) or "pval" in c.lower() or "detection" in c.lower()]
    betas = allcols.drop(index=pcols)
    # match by GSM id first, then by the first word of the sample title
    match, how = {}, {"gsm": 0, "title": 0}
    for s, r in info.iterrows():
        tok = str(r["title"]).split()[0] if str(r["title"]).strip() else ""
        if r["gsm"] in betas.index:
            match[s] = r["gsm"]; how["gsm"] += 1
        elif tok and tok in betas.index:
            match[s] = tok; how["title"] += 1
    out = betas.loc[list(match.values())]
    out.index = list(match.keys())
    v = out.values[np.isfinite(out.values)]
    converted = bool(v.size and (v.min() < 0 or v.max() > 1))
    if converted:
        out = 2 ** out / (1 + 2 ** out)
    log(f"    dropped {len(pcols)} detection p-value columns; matched {len(match)} of {len(info)} samples "
        f"(by GSM {how['gsm']}, by title {how['title']}); value range "
        f"{(v.min() if v.size else float('nan')):.4f} to {(v.max() if v.size else float('nan')):.4f}; "
        f"M-value conversion: {'yes' if converted else 'no'}")
    unmatched_beta_cols = sorted(set(betas.index) - set(match.values()))
    sup = {"supplementary_files": files,
           "sample_matching": f"series-matrix GSM id, else first word of !Sample_title vs supplementary column header "
                              f"(by GSM: {how['gsm']}, by title: {how['title']})",
           "detection_pvalue_columns_dropped": len(pcols),
           "supplementary_beta_columns_not_in_series_matrix": len(unmatched_beta_cols),
           "m_values_converted": converted}
    return out, sup


def read_platform_genes(wanted):
    src = LOCAL_PLATFORM or GEO_PLATFORM_URL
    genes, cols = {}, None
    for line in open_text(src):
        if line.startswith("#") or line.startswith("!"):
            continue
        parts = line.rstrip("\n").split("\t")
        if cols is None:
            if parts and parts[0] == "ID":
                cols = parts
            continue
        if parts[0] in wanted and "UCSC_RefGene_Name" in cols:
            g = parts[cols.index("UCSC_RefGene_Name")] if len(parts) > cols.index("UCSC_RefGene_Name") else ""
            genes[parts[0]] = sorted(set(x for x in g.split(";") if x))
    return genes


def metrics(y, p):
    r = float(np.corrcoef(y, p)[0, 1])
    return {"r": round(r, 4), "MAE_years": round(float(np.mean(np.abs(y - p))), 2),
            "median_AE_years": round(float(np.median(np.abs(y - p))), 2), "n": int(len(y))}


def fit_enet(Xtr, ytr):
    from np_enet import ElasticNetCV, LinearRegression
    if Xtr.shape[1] == 1:
        m = LinearRegression().fit(Xtr, ytr)
        return m, {"alpha": None, "l1_ratio": None}
    m = ElasticNetCV(l1_ratio=L1_RATIOS, cv=CV_FOLDS, random_state=RANDOM_SEED, max_iter=50000).fit(Xtr, ytr)
    return m, {"alpha": float(m.alpha_), "l1_ratio": float(m.l1_ratio_)}


def cv_metrics(X, y):
    from np_enet import KFold, cross_val_predict, ElasticNetCV, LinearRegression
    est = LinearRegression() if X.shape[1] == 1 else ElasticNetCV(
        l1_ratio=L1_RATIOS, cv=5, random_state=RANDOM_SEED, max_iter=50000)
    p = cross_val_predict(est, X, y, cv=KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_SEED))
    return metrics(y.values, p)


def panel_result(name, sites, btr, ytr, bte, yte):
    have = [s for s in sites if s in btr.columns and s in bte.columns]
    missing = [s for s in sites if s not in have]
    med = btr[have].median()
    Xtr, Xte = btr[have].fillna(med), bte[have].fillna(med)
    model, hp = fit_enet(Xtr.values, ytr.values)
    pte = model.predict(Xte.values)
    coefs = dict(zip(have, [round(float(c), 4) for c in np.ravel(model.coef_)]))
    return {"panel": name, "sites_used": have, "sites_missing_from_data": missing,
            "hyperparameters": hp, "coefficients": coefs,
            "train_cv": cv_metrics(Xtr, ytr), "test": metrics(yte.values, pte)}, pte


def score_published(clock, bte):
    if clock == "Horvath":
        df = load_coefs("Horvath1")
        w = df.set_index("CpGmarker")["CoefficientTraining"]
        have = [c for c in w.index if c in bte.columns]
        s = bte[have].fillna(bte[have].median()).values @ w[have].values + 0.696
        pred = np.where(s < 0, 21 * np.exp(s) - 1, 21 * s + 20)
    elif clock == "Hannum":
        df = load_coefs("Hannum")
        w = df.set_index("CpGmarker")["CoefficientTraining"]
        have = [c for c in w.index if c in bte.columns]
        pred = bte[have].fillna(bte[have].median()).values @ w[have].values
    else:
        raise ValueError(clock)
    return pred, len(have), len(w)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sets = clock_sets()
    h = load_coefs("Horvath1")["CpGmarker"].tolist()
    ha = load_coefs("Hannum")["CpGmarker"].tolist()
    wanted = set(PAPER_11) | set(JUNG_5) | set(h) | set(ha)
    results = {"settings": {"train": TRAIN_GSE, "test": TEST_GSE, "seed": RANDOM_SEED, "cv_folds": CV_FOLDS,
                             "implementation": "np_enet.py: numpy-only elastic net, same algorithm and defaults as scikit-learn ElasticNetCV"}}

    # ---- Table 1 rebuild ----
    log("Reading 450K platform annotation (GPL13534)...")
    all_clock = set().union(*sets.values())
    try:
        genes = read_platform_genes(set(PAPER_11) | set(JUNG_5) | all_clock)
    except Exception as e:
        log("  platform annotation failed:", e)
        genes = {}
    t1 = []
    for cg in PAPER_11 + [c for c in JUNG_5 if c not in PAPER_11]:
        row = {"CpG": cg, "gene_in_paper": PAPER_GENES.get(cg, ""),
               "gene_in_450K_annotation": ";".join(genes.get(cg, [])) or "(none or not found)"}
        for k, s in sets.items():
            row[k] = "Yes" if cg in s else "No"
        t1.append(row)
    pd.DataFrame(t1).to_csv(os.path.join(OUT_DIR, "table1_rebuilt.csv"), index=False)
    gene_level = {}
    for g in FORENSIC_GENES:
        gene_level[g] = {k: sorted(c for c in s if g in genes.get(c, [])) for k, s in sets.items()}
    results["table1_cpg_level"] = t1
    results["gene_level_overlap"] = gene_level
    results["cpgs_in_all_four_clocks"] = sorted(set.intersection(*sets.values()))

    # ---- data ----
    log("Reading training data", TRAIN_GSE, "...")
    btr, ytr, _ = read_series_matrix(TRAIN_GSE, wanted)
    log("Reading test data", TEST_GSE, "...")
    bte, yte, info_te = read_series_matrix(TEST_GSE, wanted)
    if TEST_GSE in TEST_SUPPL:
        log("  reading", TEST_GSE, "betas from GEO supplementary files")
        bte, sup = read_suppl_betas(TEST_GSE, TEST_SUPPL[TEST_GSE], wanted, info_te)
        results["settings"]["test_betas"] = sup
    else:
        results["settings"]["test_betas"] = {"source": "series matrix table"}
    # keep samples that have an age and at least one non-missing wanted CpG
    bte = bte.reindex([s for s in yte.index if s in bte.index])
    n_allna = int(bte.isna().all(axis=1).sum())
    bte = bte[~bte.isna().all(axis=1)]
    yte = yte.loc[bte.index]
    bte = bte.loc[:, bte.notna().any(axis=0)]
    btr = btr.loc[:, btr.notna().any(axis=0)]
    log(f"  {TRAIN_GSE} (train): {len(ytr)} matched samples, {btr.shape[1]} of {len(wanted)} wanted CpGs")
    log(f"  {TEST_GSE} (test): {len(yte)} matched samples ({n_allna} dropped with no values), "
        f"{bte.shape[1]} of {len(wanted)} wanted CpGs")
    if len(yte) == 0:
        raise SystemExit(f"ERROR: {TEST_GSE} has no matched samples with betas. Stopping; no results.json written.")
    if bte.shape[1] < MIN_CPG_COVERAGE * len(wanted):
        raise SystemExit(f"ERROR: {TEST_GSE} has only {bte.shape[1]} of {len(wanted)} wanted CpGs "
                         f"(< {MIN_CPG_COVERAGE:.0%}). Stopping; no results.json written.")
    results["settings"]["test_betas"]["test_samples_dropped_all_missing"] = n_allna
    results["test_note"] = f"independent test set {TEST_GSE}"
    results["n_train"], results["n_test"] = int(len(ytr)), int(len(yte))
    results["age_range_train"] = [float(ytr.min()), float(ytr.max())]
    results["age_range_test"] = [float(yte.min()), float(yte.max())]

    # ---- single-site correlations (real Figure 1 numbers) ----
    single = {}
    for cg in sorted(set(PAPER_11) | set(JUNG_5)):
        if cg in btr.columns:
            x = btr[cg]
            ok = x.notna()
            single[cg] = {"r_train": round(float(np.corrcoef(x[ok], ytr[ok])[0, 1]), 4), "n": int(ok.sum())}
    results["single_site_r"] = single

    # ---- models ----
    panels, preds = [], {}
    for name, sites in [("11-site (paper)", PAPER_11), ("3-site", PANEL_3), ("ELOVL2 cg16867657 only", ELOVL2_ONLY),
                        ("Jung 2019 5-site", JUNG_5)]:
        res, p = panel_result(name, sites, btr, ytr, bte, yte)
        panels.append(res)
        preds[name] = p
        log(" ", name, res["test"])
    for clock in ["Horvath", "Hannum"]:
        p, have, tot = score_published(clock, bte)
        preds[clock] = p
        m = metrics(yte.values, p)
        m["cpgs_available"] = f"{have} of {tot}"
        panels.append({"panel": clock + " (published coefficients)", "test": m})
        log(" ", clock, m)
    results["models"] = panels
    results["notes"] = ["Hannum was trained on GSE40279, so it is only scored on the test set.",
                        "Horvath is scored on raw beta values without his normalization step, so its MAE may be inflated.",
                        "GrimAge and PhenoAge are not scored: they predict mortality/phenotypic age, and GrimAge needs its surrogate protein models."]

    # ---- ablation on refit models ----
    base = [s for s in PAPER_11 if s in btr.columns and s in bte.columns]
    drop1 = []
    full_r = [m for m in panels if m["panel"] == "11-site (paper)"][0]["test"]["r"]
    for s in base:
        res, _ = panel_result("drop " + s, [x for x in base if x != s], btr, ytr, bte, yte)
        drop1.append({"dropped": s, "test_r": res["test"]["r"], "r_drop": round(full_r - res["test"]["r"], 4),
                      "test_MAE": res["test"]["MAE_years"]})
    order = sorted(base, key=lambda c: -abs(single.get(c, {}).get("r_train", 0)))
    add = []
    for k in range(1, len(order) + 1):
        res, _ = panel_result(f"top {k}", order[:k], btr, ytr, bte, yte)
        add.append({"n_sites": k, "added": order[k - 1], "test_r": res["test"]["r"], "test_MAE": res["test"]["MAE_years"]})
    results["ablation_drop_one"] = drop1
    results["additive"] = add

    json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=2)
    log("Wrote", os.path.join(OUT_DIR, "results.json"))

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "font.family": "sans-serif"})

    sites = [s for s in FIG1_SITES if s in btr.columns]
    fig, axes = plt.subplots(2, 3, figsize=(10.9, 7.0))
    for ax, s in zip(axes.flat, sites):
        x = btr[s]; ok = x.notna()
        ax.scatter(ytr[ok], x[ok], s=6, alpha=0.4, color="0.35")
        b = np.polyfit(ytr[ok], x[ok], 1); xs = np.linspace(ytr.min(), ytr.max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="C0")
        ax.set_title(f"{s} ({';'.join(genes.get(s, [])) or '?'})\nr = {single[s]['r_train']:.3f}", fontsize=10)
        ax.set_xlabel("Chronological age (years)"); ax.set_ylabel("Beta value")
    for ax in list(axes.flat)[len(sites):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Figure1_real_GSE40279.png"), dpi=300)

    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.2))
    d = sorted(drop1, key=lambda r: -r["r_drop"])
    axes[0].barh([r["dropped"] for r in d][::-1], [r["r_drop"] for r in d][::-1], color="C0")
    axes[0].set_xlabel("Drop in test r when removed")
    axes[1].plot([r["n_sites"] for r in add], [r["test_r"] for r in add], marker="o")
    axes[1].set_xlabel("Number of sites (added by single-site r)"); axes[1].set_ylabel("Test r")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Figure2_ablation_refit.png"), dpi=300)

    names = ["Horvath", "Hannum", "11-site (paper)", "3-site"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, n in zip(axes, names):
        p = preds[n]; m = metrics(yte.values, p)
        ax.scatter(yte, p, s=6, alpha=0.4, color="0.35")
        lim = [min(yte.min(), p.min()), max(yte.max(), p.max())]
        ax.plot(lim, lim, "--", color="0.6")
        ax.set_title(f"{n}\nr = {m['r']:.3f}, MAE = {m['MAE_years']:.1f} y", fontsize=10)
        ax.set_xlabel("Chronological age (years)"); ax.set_ylabel("Predicted age (years)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "Figure4_common_test_set.png"), dpi=300)
    log("Figures written to", OUT_DIR)


if __name__ == "__main__":
    main()
