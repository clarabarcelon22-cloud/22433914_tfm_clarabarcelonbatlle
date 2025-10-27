#!/usr/bin/env python3

import os
import re
import glob
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu
from scipy.spatial.distance import pdist, squareform

# CONFIGURACIÓN -----------------------------------------------------------------------------------------
RESULTS_DIR   = "/media/clara/T7/tfm_crohn/kraken2_results"   
METADATA_PATH = "/media/clara/T7/tfm_crohn/metadata_crohn.xlsx"
OUT_DIR       = "/media/clara/T7/tfm_crohn/taxa_analysis"
ID_COL        = "SRR"          
GROUP_COL     = "Condicion"    
TAX_LEVEL     = "S"            # "S" especie, "G" género, "P" filo
TOP_STACKED   = 20             # N taxones para stacked barplots
Q_THRESH      = 0.05           
SEED          = 123

os.makedirs(OUT_DIR, exist_ok=True)

# FUNCIONES ADICIONALES -----------------------------------------------------------------------------------
def safe_filename(s: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_\-]+', "_", str(s)).strip("_")

def benjamini_hochberg(p):
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    min_coeff = 1.0
    for i in range(n-1, -1, -1):
        coeff = ranked[i] * n / (i+1)
        min_coeff = min(min_coeff, coeff)
        q[i] = min_coeff
    q = np.clip(q, 0, 1)
    out = np.empty_like(q)
    out[order] = q
    return out

def shannon_index(row_rel):
    p = row_rel.values
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return -(p * np.log(p)).sum()

def read_kraken_reports(results_dir, tax_level): #crear la matriz de abundancia relativa
    files = sorted(glob.glob(os.path.join(results_dir, "*.kraken2.report")))
    if not files:
        return None
    mats = []
    sample_names = []
    for path in files:
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                sp = line.strip("\n").split(None, 5)
                if len(sp) < 6:
                    continue
                pct, _, _, rank_code, _, name = sp
                if rank_code != tax_level:
                    continue
                name = name.strip().replace("\t", " ").strip()
                rows.append((name, float(pct)))
        sname = os.path.basename(path).split(".")[0]
        if rows:
            df = pd.DataFrame(rows, columns=["name", "pct"])
            rel = df.groupby("name", as_index=True)["pct"].sum() / 100.0
            rel.name = sname
            mats.append(rel)
        else:
            mats.append(pd.Series(dtype=float, name=sname))
        sample_names.append(sname)
    if not mats:
        return None
    mat = pd.concat(mats, axis=1).fillna(0.0)
    mat.columns = sample_names
    return mat

def pcoa(distance_matrix, n_components=2):
    """Clasical MDS (PCoA) sobre matriz de distancias."""
    D = np.asarray(distance_matrix, dtype=float)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n))/n
    B = -0.5 * J @ (D**2) @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    pos = np.maximum(eigvals[:n_components], 0)
    coords = eigvecs[:, :n_components] * np.sqrt(pos)
    return coords, eigvals

# MAIN FUNCTION -----------------------------------------------------------------------
def main():
    sns.set_style("whitegrid")
    np.random.seed(SEED)

    # 1) Cargar metadatos
    meta = pd.read_excel(METADATA_PATH)
    meta[ID_COL] = meta[ID_COL].astype(str).str.strip()
    meta[GROUP_COL] = meta[GROUP_COL].astype(str).str.strip()

    # 2) Leer la matriz de kraken
    mat = read_kraken_reports(RESULTS_DIR, TAX_LEVEL)
    if mat is None or mat.empty:
        raise SystemExit("No encontré .kraken2.report en el directorio indicado.")

    # 3) Alinear
    samples = [s for s in meta[ID_COL] if s in mat.columns]
    if not samples:
        raise SystemExit("No hay intersección entre metadatos y resultados Kraken2.")
    mat = mat[samples]
    meta = meta[meta[ID_COL].isin(samples)].reset_index(drop=True)

    # 4) Guardar matriz cruda
    mat.to_csv(os.path.join(OUT_DIR, f"taxa_matrix_kraken2_report_level{TAX_LEVEL}.csv"))

    # 5) Alfa-diversidad (Shannon) por muestra
    col_sums = mat.sum(axis=0).replace(0, 1.0)
    mat_rel = mat.divide(col_sums, axis=1)

    shannon = mat_rel.apply(shannon_index, axis=0)
    alpha_df = pd.DataFrame({ID_COL: mat_rel.columns, "Shannon": shannon.values})
    alpha_df = alpha_df.merge(meta[[ID_COL, GROUP_COL]], on=ID_COL, how="left")
    alpha_df.to_csv(os.path.join(OUT_DIR, "alpha_shannon.csv"), index=False)

    gvals = alpha_df[GROUP_COL].unique().tolist()
    
    # Plot Shannon
    plt.figure(figsize=(5.5, 5))
    sns.boxplot(data=alpha_df, x=GROUP_COL, y="Shannon", palette={"Crohn":"plum","Control":"c"})
    sns.stripplot(data=alpha_df, x=GROUP_COL, y="Shannon", color="black", size=3, jitter=True, alpha=0.6)
    plt.title("Alfa-diversidad (Shannon)\na nivel de especie", fontsize=16, pad=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"alpha_shannon_level{TAX_LEVEL}.png"), dpi=200)
    plt.close()

    # 6) Beta-diversidad (Bray–Curtis) + PCoA
    D = pdist(mat_rel.T.values, metric="braycurtis")
    Dsq = squareform(D)
    coords, eigvals = pcoa(Dsq, n_components=2)
    pcoa_df = pd.DataFrame(coords, columns=["PCo1","PCo2"])
    pcoa_df[ID_COL] = mat_rel.columns
    pcoa_df = pcoa_df.merge(meta[[ID_COL, GROUP_COL]], on=ID_COL, how="left")

    # Plot Bray-Curtis
    plt.figure(figsize=(6.2, 5.6))
    for g, sub in pcoa_df.groupby(GROUP_COL):
        plt.scatter(sub["PCo1"], sub["PCo2"], s=35, alpha=0.9,
                    label=g, c=("plum" if g=="Crohn" else "c"))
    plt.axhline(0, lw=0.5, c="#999999")
    plt.axvline(0, lw=0.5, c="#999999")
    plt.xlabel("PCo1", fontsize=10)
    plt.ylabel("PCo2", fontsize=10)
    plt.title("PCoA (Bray–Curtis) a nivel de especie", fontsize=16, pad=15, fontweight="bold")
    plt.legend(frameon=False, fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"pcoa_braycurtis_level{TAX_LEVEL}.png"), dpi=200)
    plt.close()

    # 7) Taxones diferenciales (Mann–Whitney + BH)
    results = []
    if len(gvals) == 2:
        for taxon in mat_rel.index:
            v1 = mat_rel.loc[taxon, alpha_df.loc[alpha_df[GROUP_COL]==gvals[0], ID_COL]].astype(float)
            v2 = mat_rel.loc[taxon, alpha_df.loc[alpha_df[GROUP_COL]==gvals[1], ID_COL]].astype(float)
            if (v1.sum()==0) and (v2.sum()==0):
                continue
            stat, pval = mannwhitneyu(v1, v2, alternative="two-sided")
            mean1 = v1.mean(); mean2 = v2.mean()
            log2fc = np.log2((mean1 + 1e-9) / (mean2 + 1e-9))
            results.append([taxon, mean1, mean2, log2fc, pval])

    if results:
        diff = pd.DataFrame(results, columns=["Taxon", f"Mean_{gvals[0]}", f"Mean_{gvals[1]}", "log2FC", "p_value"])
        diff["q_value"] = benjamini_hochberg(diff["p_value"].values)
        diff = diff.sort_values(["q_value","p_value", "log2FC"], ascending=[True, True, False])
        diff.to_csv(os.path.join(OUT_DIR, f"differential_taxa_level{TAX_LEVEL}.csv"), index=False)

        sig = diff[diff["q_value"] < Q_THRESH].copy()
        sig.to_csv(os.path.join(OUT_DIR, f"differential_taxa_significant_level{TAX_LEVEL}.csv"), index=False)

        # Datos para bloxpots
        mat_rel_long = mat_rel.copy()
        mat_rel_long["Taxon"] = mat_rel_long.index
        long = mat_rel_long.melt(id_vars="Taxon", var_name=ID_COL, value_name="rel_abund")
        long = long.merge(meta[[ID_COL, GROUP_COL]], on=ID_COL, how="left")

        topN = sig.head(10)["Taxon"].tolist() if not sig.empty else diff.head(10)["Taxon"].tolist()
        for tx in topN:
            sub = long[long["Taxon"] == tx]
            plt.figure(figsize=(5,5))
            sns.boxplot(data=sub, x=GROUP_COL, y="rel_abund",
                        hue=GROUP_COL, palette={"Crohn":"plum","Control":"c"},
                        legend=False, showfliers=False, width=0.5)
            sns.stripplot(data=sub, x=GROUP_COL, y="rel_abund",
                          color="black", size=3, jitter=True, alpha=0.6)
            plt.title(f"{tx}", fontsize=12, pad=15, fontweight="bold")
            plt.ylabel("Abundancia relativa", fontsize=10, labelpad=12)
            plt.xlabel("")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"box_{safe_filename(tx)}.png"), dpi=200)
            plt.close()

        # Boxplot manual para una especie concreta
        taxon_to_plot = "Alistipes shahii"  
        if taxon_to_plot in long["Taxon"].unique():
            sub = long[long["Taxon"] == taxon_to_plot].copy()
            sub["rel_pct"] = sub["rel_abund"] * 100
            plt.figure(figsize=(5,5))
            sns.boxplot(
                data=sub, x=GROUP_COL, y="rel_pct",
                hue=GROUP_COL, palette={"Crohn":"plum","Control":"c"},
                legend=False, showfliers=False, width=0.5
            )
            sns.stripplot(
                data=sub, x=GROUP_COL, y="rel_pct",
                color="black", size=3, jitter=True, alpha=0.6
            )
            plt.title(f"{taxon_to_plot}", fontsize=12, pad=15, fontweight="bold")
            plt.ylabel("Abundancia relativa (%)", fontsize=10, labelpad=12)
            plt.xlabel("")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"box_{safe_filename(taxon_to_plot)}.png"), dpi=200)
            plt.close()

    # 8) Stacked barplots (Top TAXA, agrupado por condición)
    mean_abund = mat_rel.mean(axis=1).sort_values(ascending=False)
    top_taxa = mean_abund.head(TOP_STACKED).index.tolist()
    other = mat_rel.index.difference(top_taxa)

    mat_stacked = mat_rel.copy()
    if len(other) > 0:
        mat_stacked.loc["Others"] = mat_stacked.loc[other].sum(axis=0)
        mat_stacked = mat_stacked.loc[top_taxa + ["Others"]]

    meta_idx = meta.set_index(ID_COL)
    groups = meta_idx[GROUP_COL].unique()

    mat_grouped = pd.DataFrame(
        {g: mat_stacked.loc[:, meta_idx[meta_idx[GROUP_COL] == g].index].mean(axis=1)
         for g in groups}
    )

    mat_grouped_pct = (mat_grouped * 100).copy()

    colors = sns.color_palette("tab20", n_colors=len(mat_grouped_pct))
    plt.figure(figsize=(6, 8))
    bottom = np.zeros(len(groups))
    for i, tx in enumerate(mat_grouped_pct.index):
        plt.bar(groups, mat_grouped_pct.loc[tx].values,
                bottom=bottom, label=tx, color=colors[i])
        bottom += mat_grouped_pct.loc[tx].values

    plt.ylabel("Abundancia relativa (%)", fontsize=14, labelpad=12)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(f"                      Composición taxonómica a nivel de especie (top {TOP_STACKED})",
              fontsize=16, pad=25, fontweight="bold")

    handles, labels = plt.gca().get_legend_handles_labels()
    legend = plt.legend(
        handles[::-1], labels[::-1],
        title="Taxa",
        bbox_to_anchor=(1.02, 1), loc="upper left",
        frameon=False, fontsize=12, title_fontsize=12
    )
    legend.get_title().set_fontweight("bold")

    plt.savefig(os.path.join(OUT_DIR, f"stacked_groups_top{TOP_STACKED}_level{TAX_LEVEL}.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Resultados guardados en: {OUT_DIR}")

if __name__ == "__main__":
    main()
