#!/usr/bin/env python3

import os
import re
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# CONFIGURACION --------------------------------------------------------------------------------------------------------------------------
matrix_path   = "/media/clara/T7/tfm_crohn/deeparg_results/ARG_abundance_matrix_logCPM.csv"   # genes x muestras (logCPM)
metadata_path = "/media/clara/T7/tfm_crohn/metadata_crohn.xlsx"                               # metadatos con SRR y Condicion
output_dir    = "/media/clara/T7/tfm_crohn/plots_conteos"                                     # carpeta de salida
os.makedirs(output_dir, exist_ok=True)

ID_COL    = "SRR"
GROUP_COL = "Condicion"
Q_THRESH           = 0.05
HEATMAP_MAX_GENES  = 50

# FUNCIONES ------------------------------------------------------------------------------------------------------------------------------

def safe_filename(name: str) -> str:
    """Reemplaza caracteres problemáticos en nombres de archivo."""
    return re.sub(r'[^a-zA-Z0-9_\-]', "_", str(name))

def main():
    # --- Cargar datos ----------------------------------------------------------------------------------------
    df   = pd.read_csv(matrix_path, index_col=0)   # genes x muestras (logCPM)
    meta = pd.read_excel(metadata_path)

    # Limpiar y alinear 
    df.columns = df.columns.astype(str).str.strip()
    meta[ID_COL] = meta[ID_COL].astype(str).str.strip()
    meta[GROUP_COL] = meta[GROUP_COL].astype(str).str.strip()

    # mantener solo muestras presentes en la matriz
    samples = [s for s in meta[ID_COL] if s in df.columns]
    if len(samples) == 0:
        raise ValueError("No hay solapamiento entre muestras del metadata y columnas de la matriz.")

    df = df[samples]
    meta = meta[meta[ID_COL].isin(samples)]

    # identificar grupos (esperados 2)
    groups = meta[GROUP_COL].unique().tolist()
    if len(groups) != 2:
        raise ValueError(f"Se esperaban exactamente 2 grupos en '{GROUP_COL}', encontrados: {groups}")

    # orden consistente de grupos
    g1, g2 = sorted(groups)

    # convertir a numérico por seguridad
    df = df.apply(pd.to_numeric, errors="coerce")

    # --- Mann–Whitney por gen ---------------------------------------------------------------------------------
    # listas de muestras por grupo
    s_g1 = meta.loc[meta[GROUP_COL] == g1, ID_COL].tolist()
    s_g2 = meta.loc[meta[GROUP_COL] == g2, ID_COL].tolist()

    rows = []
    for gene, row in df.iterrows():
        a = row[s_g1].values
        b = row[s_g2].values
        a = a[~np.isnan(a)]
        b = b[~np.isnan(b)]
        if len(a) > 0 and len(b) > 0:
            p = mannwhitneyu(a, b, alternative="two-sided", method="auto").pvalue
            med_g1 = float(np.median(a))
            med_g2 = float(np.median(b))
            diff_med = med_g1 - med_g2   # g1 - g2 (logCPM)
        else:
            p = np.nan
            med_g1 = med_g2 = diff_med = np.nan
        rows.append([gene, med_g1, med_g2, diff_med, p])

    res = pd.DataFrame(
        rows,
        columns=[
            "gene",
            f"median_{g1}",
            f"median_{g2}",
            f"diff_medians_logCPM_{g1}_minus_{g2}",
            "pvalue_MW",
        ],
    )

    # --- FDR (Benjamini–Hochberg) -----------------------------------------------------------------------------
    mask = res["pvalue_MW"].notna()
    qvals = np.full(len(res), np.nan)
    if mask.any():
        _, q, _, _ = multipletests(res.loc[mask, "pvalue_MW"], method="fdr_bh")
        qvals[mask.values] = q
    res["q_value"] = qvals
    res["signif_q"] = res["q_value"] <= Q_THRESH

    # ordenar y guardar resultados
    res = res.sort_values(["q_value", "pvalue_MW"], na_position="last")
    out_csv = os.path.join(
        output_dir,
        f"genes_diferenciales_MannWhitney_{safe_filename(g1)}_vs_{safe_filename(g2)}.csv"
    )
    res.to_csv(out_csv, index=False)
    print(f"Resultados guardados en: {out_csv}")

    # --- HEATMAP de genes significativos ----------------------------------------------------------------------
    sig_genes = res.loc[res["signif_q"], "gene"].tolist()
    if len(sig_genes) == 0:
        print(f"No hay genes con q < {Q_THRESH}. No se genera heatmap.")
        return

    # limitar número de genes en el heatmap
    if len(sig_genes) > HEATMAP_MAX_GENES:
        sig_genes = (
            res.loc[res["signif_q"]]
            .nsmallest(HEATMAP_MAX_GENES, "q_value")["gene"]
            .tolist()
        )

    # matriz para el heatmap, columnas ordenadas por grupo
    ordered_cols = s_g1 + s_g2
    mat = df.loc[df.index.intersection(sig_genes), ordered_cols].copy()

    # z-score por gen (si sd=0 -> 0)
    mat_z = mat.sub(mat.mean(axis=1), axis=0).div(
        mat.std(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)

    # colores por grupo (paleta estable de dos colores)
    group_order = [g1, g2]
    palette = dict(zip(group_order, sns.color_palette("Set2", n_colors=2)))
    col_groups = pd.Series(
        [g1] * len(s_g1) + [g2] * len(s_g2), index=ordered_cols, name="Grupo"
    )
    col_colors = col_groups.map(palette)

    # clustermap
    plt.figure(figsize=(max(10, len(ordered_cols)*0.5), max(6, len(sig_genes)*0.35)))
    cg = sns.clustermap(
        mat_z,
        cmap="magma",
        row_cluster=True,
        col_cluster=False,
        col_colors=col_colors,
        xticklabels=False,
        yticklabels=True,
        linewidths=0.0,
    )
    cg.ax_heatmap.set_xlabel("Muestras")
    cg.ax_heatmap.set_ylabel(f"Genes ARG significativos (q ≤ {Q_THRESH:.2f})")
    cg.fig.suptitle(
        f"Heatmap z-score genes significativos — {g1} vs {g2}",
        y=1.02, fontsize=16, fontweight="bold"
    )

    # leyenda de grupos
    for label, color in palette.items():
        cg.ax_col_dendrogram.bar(0, 0, color=color, label=label, linewidth=0)
    cg.ax_col_dendrogram.legend(loc="center", ncol=2)

    out_png = os.path.join(
        output_dir,
        f"heatmap_genes_significativos_MW_{safe_filename(g1)}_vs_{safe_filename(g2)}.png"
    )
    out_pdf = os.path.join(
        output_dir,
        f"heatmap_genes_significativos_MW_{safe_filename(g1)}_vs_{safe_filename(g2)}.pdf"
    )
    cg.savefig(out_png, dpi=300, bbox_inches="tight")
    cg.savefig(out_pdf, bbox_inches="tight")
    plt.close("all")

    print(f"Heatmap guardado en:\n- {out_png}\n- {out_pdf}")

if __name__ == "__main__":
    main()
