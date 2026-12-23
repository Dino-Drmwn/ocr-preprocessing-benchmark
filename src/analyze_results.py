"""Analyze the held-out test split with page-level paired statistics."""
from __future__ import annotations
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, spearmanr, wilcoxon
from src.common import load_config, resolve_project_path


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values: return []
    values = np.asarray(p_values, dtype=float)
    valid = np.isfinite(values)
    adjusted = np.full(len(values), np.nan)
    finite_values = values[valid]
    n = len(finite_values)
    order = np.argsort(finite_values); corrected = np.empty(n); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * float(finite_values[idx]))
        corrected[idx] = min(1.0, running)
    adjusted[valid] = corrected
    return adjusted.tolist()


def paired_summary(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    if len(diff) < 5: raise ValueError("At least five complete paired pages are required")
    if np.allclose(diff, 0):
        p_raw, rank_biserial = 1.0, 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_raw = float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)
        nonzero = diff != 0
        ranks = rankdata(np.abs(diff[nonzero]), method="average")
        positive = float(ranks[diff[nonzero] > 0].sum())
        negative = float(ranks[diff[nonzero] < 0].sum())
        rank_biserial = (positive - negative) / (positive + negative) if positive + negative else 0.0
    boot = np.median(rng.choice(diff, size=(n_boot, len(diff)), replace=True), axis=1)
    return {"n_units": int(len(diff)), "median_delta": float(np.median(diff)),
            "ci95_low": float(np.quantile(boot, .025)), "ci95_high": float(np.quantile(boot, .975)),
            "p_raw": p_raw, "rank_biserial_r": float(rank_biserial)}


def _long_results(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = resolve_project_path(config["evaluation"]["observations_path"])
    if not path.exists(): raise FileNotFoundError(f"No observations at {path}. Run the benchmark first.")
    all_rows = pd.read_csv(path, encoding="utf-8-sig")
    failures = all_rows.loc[all_rows["status"] != "ok"].copy()
    frame = all_rows.loc[(all_rows["status"] == "ok") & (all_rows["repeat"].notna())].copy()
    if frame.empty: raise ValueError("No successful OCR observations are available")
    for col in ("cer_pct", "wer_pct", "tprep_ms", "toct_ms", "ttotal_ms"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    keys = ["page_id", "split", "book_id", "condition", "degradation", "severity", "treatment", "engine"]
    collapsed = frame.groupby(keys, as_index=False).agg(
        cer_pct=("cer_pct", "mean"), wer_pct=("wer_pct", "mean"),
        tprep_ms=("tprep_ms", "median"), toct_ms=("toct_ms", "median"), ttotal_ms=("ttotal_ms", "median"),
        repeat_text_identical=("repeat_text_identical", "min"))
    return collapsed, failures


def analyze(config: dict) -> dict[str, pd.DataFrame]:
    frame, failures = _long_results(config)
    frame = frame[frame["split"] == "test"].copy()
    if frame.empty: raise ValueError("Analysis requires observations from the held-out test split")
    treatments = list(config["preprocessing"]["treatments"])
    expected_conditions = 10
    # Keep only complete books for inference: pages within one book are clustered,
    # so treating all 100 pages as independent would overstate the sample size.
    presence = frame.groupby(["engine", "page_id", "treatment"])["condition"].nunique()
    complete_pages = set()
    for engine in frame["engine"].unique():
        engine_pages = set(frame.loc[frame.engine == engine, "page_id"])
        for page_id in engine_pages:
            good = all(presence.get((engine, page_id, treatment), 0) == expected_conditions for treatment in treatments)
            if good: complete_pages.add((engine, page_id))
    expected_pages_per_book = int(config["dataset"]["test_pages_per_book"])
    complete_books = set()
    for engine in frame["engine"].unique():
        engine_rows = frame[frame.engine == engine]
        for book_id in engine_rows.book_id.unique():
            pages = set(engine_rows.loc[engine_rows.book_id == book_id, "page_id"])
            if len(pages) == expected_pages_per_book and all((engine, page) in complete_pages for page in pages):
                complete_books.add((engine, book_id))
    any_data_pages = frame.groupby("engine")["page_id"].nunique().to_dict()
    frame = frame[[ (e, b) in complete_books for e, b in zip(frame.engine, frame.book_id) ]].copy()
    if frame.empty: raise ValueError("No books have complete page × condition × treatment coverage")
    n_boot = int(config["evaluation"]["bootstrap_resamples"])
    rng = np.random.default_rng(int(config["seed"]["global"]))
    methods = treatments[1:]
    outputs: dict[str, pd.DataFrame] = {}
    outputs["completeness"] = pd.DataFrame([{"engine": e, "complete_books": sum(x[0] == e for x in complete_books),
                                              "complete_pages": frame.loc[frame.engine == e, "page_id"].nunique(),
                                              "test_pages_with_any_data": any_data_pages.get(e, 0),
                                              "expected_conditions_per_treatment": expected_conditions}
                                             for e in sorted(frame.engine.unique())])

    # RQ1: average conditions within page, then pages within book; the book is the unit.
    page_method = frame.groupby(["engine", "page_id", "treatment"], as_index=False).agg(
        cer_pct=("cer_pct", "mean"), wer_pct=("wer_pct", "mean"))
    book_method = page_method.merge(frame[["engine", "page_id", "book_id"]].drop_duplicates(),
                                    on=["engine", "page_id"], validate="many_to_one")
    book_method = book_method.groupby(["engine", "book_id", "treatment"], as_index=False).agg(
        cer_pct=("cer_pct", "mean"), wer_pct=("wer_pct", "mean"))
    rq1, rq1_omnibus = [], []
    for engine in sorted(book_method.engine.unique()):
        sub = book_method[book_method.engine == engine]
        p_cer = sub.pivot(index="book_id", columns="treatment", values="cer_pct")
        if set(treatments) - set(p_cer.columns): continue
        omnibus = friedmanchisquare(*[p_cer[t].to_numpy() for t in treatments])
        rq1_omnibus.append({"engine": engine, "outcome": "CER", "n_books": len(p_cer),
                            "friedman_statistic": float(omnibus.statistic), "p_raw": float(omnibus.pvalue),
                            "kendall_w": float(omnibus.statistic / (len(p_cer) * (len(treatments) - 1)))})
        for outcome in ("CER", "WER"):
            pivot = p_cer if outcome == "CER" else sub.pivot(index="book_id", columns="treatment", values="wer_pct")
            for method in methods:
                row = paired_summary(pivot["P0_baseline"].to_numpy(), pivot[method].to_numpy(), rng, n_boot)
                row.update({"engine": engine, "comparison": f"P0_baseline vs {method}", "outcome": outcome,
                            "delta_definition": "P0 minus treatment; positive favors treatment"})
                rq1.append(row)
    rq1 = pd.DataFrame(rq1)
    if not rq1.empty:
        for outcome in ("CER", "WER"):
            inds = rq1.index[rq1.outcome == outcome]
            rq1.loc[inds, "p_holm"] = holm_adjust(rq1.loc[inds, "p_raw"].tolist())
    omnibus_df = pd.DataFrame(rq1_omnibus)
    if not omnibus_df.empty: omnibus_df["p_holm"] = holm_adjust(omnibus_df["p_raw"].tolist())
    outputs["rq1"] = rq1; outputs["rq1_omnibus"] = omnibus_df

    # RQ2: Degradation Gap and absolute CER. Severity levels are averaged within degradation type.
    rq2, rq2_omnibus = [], []
    for engine in sorted(frame.engine.unique()):
        sub = frame[frame.engine == engine]
        clean = sub[sub.degradation == "clean"].set_index(["page_id", "treatment"])["cer_pct"]
        degraded = sub[sub.degradation != "clean"].copy()
        degraded["dg"] = [float(row.cer_pct - clean.loc[(row.page_id, row.treatment)]) for row in degraded.itertuples()]
        by_type = degraded.groupby(["engine", "book_id", "degradation", "treatment"], as_index=False)["dg"].mean()
        for kind in sorted(by_type.degradation.unique()):
            pivot = by_type[by_type.degradation == kind].pivot(index="book_id", columns="treatment", values="dg")
            omnibus = friedmanchisquare(*[pivot[t].to_numpy() for t in treatments])
            rq2_omnibus.append({"engine": engine, "degradation": kind, "n_books": len(pivot),
                                "friedman_statistic": float(omnibus.statistic), "p_raw": float(omnibus.pvalue),
                                "kendall_w": float(omnibus.statistic / (len(pivot) * (len(treatments) - 1)))})
            for method in methods:
                row = paired_summary(pivot["P0_baseline"].to_numpy(), pivot[method].to_numpy(), rng, n_boot)
                row.update({"engine": engine, "degradation": kind, "comparison": f"DG(P0) vs DG({method})",
                            "outcome": "DG", "delta_definition": "P0 DG minus treatment DG; positive means lower DG for treatment"})
                rq2.append(row)
    rq2 = pd.DataFrame(rq2)
    if not rq2.empty: rq2["p_holm"] = holm_adjust(rq2["p_raw"].tolist())
    omnibus_df = pd.DataFrame(rq2_omnibus)
    if not omnibus_df.empty: omnibus_df["p_holm"] = holm_adjust(omnibus_df["p_raw"].tolist())
    outputs["rq2"] = rq2; outputs["rq2_omnibus"] = omnibus_df

    # RQ3: average conditions within page and pages within book before inference.
    time_page = frame.groupby(["engine", "page_id", "treatment"], as_index=False).agg(
        cer_pct=("cer_pct", "mean"), tprep_ms=("tprep_ms", "mean"), toct_ms=("toct_ms", "mean"), ttotal_ms=("ttotal_ms", "mean"))
    time_book = time_page.merge(frame[["engine", "page_id", "book_id"]].drop_duplicates(),
                                on=["engine", "page_id"], validate="many_to_one")
    time_book = time_book.groupby(["engine", "book_id", "treatment"], as_index=False).agg(
        cer_pct=("cer_pct", "mean"), tprep_ms=("tprep_ms", "mean"), toct_ms=("toct_ms", "mean"), ttotal_ms=("ttotal_ms", "mean"))
    rq3_time, rq3_omnibus, rq3_corr = [], [], []
    for engine in sorted(time_book.engine.unique()):
        sub = time_book[time_book.engine == engine]
        t_pivot = sub.pivot(index="book_id", columns="treatment", values="ttotal_ms")
        omnibus = friedmanchisquare(*[t_pivot[t].to_numpy() for t in treatments])
        rq3_omnibus.append({"engine": engine, "outcome": "total time ms", "n_books": len(t_pivot),
                            "friedman_statistic": float(omnibus.statistic), "p_raw": float(omnibus.pvalue),
                            "kendall_w": float(omnibus.statistic / (len(t_pivot) * (len(treatments) - 1)))})
        cer_pivot = sub.pivot(index="book_id", columns="treatment", values="cer_pct")
        for method in methods:
            row = paired_summary(t_pivot["P0_baseline"].to_numpy(), t_pivot[method].to_numpy(), rng, n_boot)
            row.update({"engine": engine, "comparison": f"P0_baseline vs {method}", "outcome": "total time ms",
                        "delta_definition": "P0 minus treatment; positive means treatment is faster"})
            rq3_time.append(row)
            delta_cer = cer_pivot["P0_baseline"].to_numpy() - cer_pivot[method].to_numpy()
            delta_time = t_pivot[method].to_numpy() - t_pivot["P0_baseline"].to_numpy()
            if np.std(delta_cer) == 0 or np.std(delta_time) == 0:
                rho, p_corr = np.nan, np.nan
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    corr = spearmanr(delta_cer, delta_time)
                rho, p_corr = float(corr.statistic), float(corr.pvalue)
            boot_rho = []
            for _ in range(n_boot):
                ix = rng.integers(0, len(delta_cer), len(delta_cer))
                if np.std(delta_cer[ix]) == 0 or np.std(delta_time[ix]) == 0: continue
                boot_rho.append(float(spearmanr(delta_cer[ix], delta_time[ix]).statistic))
            rho_ci = np.quantile(boot_rho, [.025, .975]) if boot_rho else [np.nan, np.nan]
            rq3_corr.append({"engine": engine, "treatment": method, "n_books": len(delta_cer),
                             "rho": rho, "ci95_low": float(rho_ci[0]), "ci95_high": float(rho_ci[1]),
                             "p_raw": p_corr})
    rq3_time = pd.DataFrame(rq3_time)
    if not rq3_time.empty: rq3_time["p_holm"] = holm_adjust(rq3_time.p_raw.tolist())
    corr_df = pd.DataFrame(rq3_corr)
    if not corr_df.empty: corr_df["p_holm"] = holm_adjust(corr_df.p_raw.tolist())
    omnibus_df = pd.DataFrame(rq3_omnibus)
    if not omnibus_df.empty: omnibus_df["p_holm"] = holm_adjust(omnibus_df["p_raw"].tolist())
    outputs["rq3_time"] = rq3_time; outputs["rq3_omnibus"] = omnibus_df; outputs["rq3_spearman"] = corr_df

    # Descriptive Pareto frontier by engine and image condition, using medians across pages.
    summary = frame.groupby(["engine", "condition", "degradation", "severity", "treatment"], as_index=False).agg(
        median_cer_pct=("cer_pct", "median"), median_wer_pct=("wer_pct", "median"), median_tprep_ms=("tprep_ms", "median"),
        median_toct_ms=("toct_ms", "median"), median_ttotal_ms=("ttotal_ms", "median"), n_pages=("page_id", "nunique"))
    summary["pareto_optimal"] = False
    for _, group in summary.groupby(["engine", "condition"]):
        ids = group.index.tolist()
        for i in ids:
            dominated = any((summary.loc[j, "median_cer_pct"] <= summary.loc[i, "median_cer_pct"] and
                             summary.loc[j, "median_ttotal_ms"] <= summary.loc[i, "median_ttotal_ms"] and
                             (summary.loc[j, "median_cer_pct"] < summary.loc[i, "median_cer_pct"] or summary.loc[j, "median_ttotal_ms"] < summary.loc[i, "median_ttotal_ms"])) for j in ids if j != i)
            summary.loc[i, "pareto_optimal"] = not dominated
    outputs["descriptive"] = summary
    outputs["failures"] = failures
    return outputs


def write_outputs(results: dict[str, pd.DataFrame], config: dict) -> None:
    out = resolve_project_path(config["evaluation"]["analysis_dir"]); out.mkdir(parents=True, exist_ok=True)
    for name, data in results.items(): data.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    import matplotlib.pyplot as plt
    summary = results["descriptive"]
    engines = sorted(summary.engine.unique())
    treatments = list(config["preprocessing"]["treatments"])
    conditions = list(dict.fromkeys(summary.sort_values(["degradation", "severity"]).condition.tolist()))

    # Descriptive heatmap: median CER for each image condition and treatment.
    fig, axes = plt.subplots(1, len(engines), figsize=(max(8, 5 * len(engines)), 6), squeeze=False)
    image = None
    for ax, engine in zip(axes[0], engines):
        sub = summary[summary.engine == engine]
        matrix = sub.pivot(index="condition", columns="treatment", values="median_cer_pct").reindex(
            index=conditions, columns=treatments)
        image = ax.imshow(matrix.to_numpy(), aspect="auto", cmap="magma")
        ax.set_title(engine)
        ax.set_xticks(range(len(treatments)), [t.replace("_", "\n") for t in treatments], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(conditions)), conditions, fontsize=8)
        ax.set_xlabel("Preprocessing treatment")
    axes[0][0].set_ylabel("Image condition")
    if image is not None: fig.colorbar(image, ax=list(axes[0]), label="Median CER (%)", shrink=.8)
    fig.suptitle("Median CER by image condition and treatment (descriptive)")
    fig.subplots_adjust(left=.16, right=.88, bottom=.27, top=.84, wspace=.35)
    fig.savefig(out / "cer_condition_heatmap.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # Descriptive Pareto scatter across conditions; outlines mark per-condition frontier cells.
    fig, axes = plt.subplots(1, len(engines), figsize=(max(8, 5 * len(engines)), 5), squeeze=False)
    palette = plt.get_cmap("tab10")
    for ax, engine in zip(axes[0], engines):
        sub = summary[summary.engine == engine]
        for i, treatment in enumerate(treatments):
            points = sub[sub.treatment == treatment]
            frontier = points[points.pareto_optimal]
            ax.scatter(points.median_ttotal_ms, points.median_cer_pct, s=24, alpha=.55,
                       color=palette(i), label=treatment)
            if not frontier.empty:
                ax.scatter(frontier.median_ttotal_ms, frontier.median_cer_pct, s=55,
                           facecolors="none", edgecolors=[palette(i)], linewidths=1.3)
        ax.set_title(engine); ax.set_xlabel("Median total time (ms)"); ax.set_ylabel("Median CER (%)")
        ax.grid(alpha=.2)
    axes[0][-1].legend(fontsize=7, loc="best")
    fig.suptitle("CER–time trade-off across image conditions (descriptive)")
    fig.tight_layout(); fig.savefig(out / "pareto_cer_time.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    lines = ["# Ringkasan analisis benchmark OCR", "", "Hanya run test yang berhasil dan memiliki cakupan lengkap masuk ke inferensi. Tidak ada hasil pra-isi.", ""]
    for name in ("completeness", "rq1_omnibus", "rq1", "rq2_omnibus", "rq2", "rq3_omnibus", "rq3_time", "rq3_spearman"):
        data = results[name]; lines += [f"## {name}", "", f"Baris: {len(data)}", ""]
        if len(data): lines += [data.head(20).to_markdown(index=False), ""]
    lines += ["## Run gagal", "", f"Baris gagal tercatat: {len(results['failures'])}", "",
              "Grafik deskriptif disimpan sebagai `cer_condition_heatmap.png` dan `pareto_cer_time.png`.", ""]
    (out / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--config", default="config.yaml"); args = parser.parse_args()
    config = load_config(args.config); results = analyze(config); write_outputs(results, config)
    print(f"Analysis outputs written to {resolve_project_path(config['evaluation']['analysis_dir'])}")

if __name__ == "__main__": main()
