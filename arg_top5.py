#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# ========= CONFIG =========
matrix_path  = "/media/clara/T7/tfm_crohn/deeparg_results/ARG_abundance_matrix_logCPM.csv"
output_csv   = "/media/clara/T7/tfm_crohn/deeparg_results/genes_diferenciales_Crohn_vs_Control_SCORE.csv"
TOP_N        = 5
PRESENCE_THRESHOLD = 0.0  

CONTROL = ["SRR540419","SRR532494","SRR539740","SRR539988","SRR533950","SRR539725","SRR528151",
           "SRR1569267","SRR1571123","SRR1569004","SRR545410","SRR537726","SRR549749","SRR533943",
           "SRR533837","SRR549739","SRR538227","SRR538214","SRR528023","SRR549571","SRR533542",
           "SRR528114","SRR1031348","SRR528389","SRR1031582","SRR528256","SRR1031852","SRR549587",
           "SRR540381","SRR539748","SRR533952","SRR541095","SRR541114","SRR527903","SRR528458",
           "SRR540954","SRR532191","SRR549608","SRR1565870","SRR545431","SRR1565737","SRR1568978",
           "SRR1569227","SRR1571656","SRR1569272","SRR541104","SRR1564364","SRR1571662","SRR538157",
           "SRR1569917","SRR1031324","SRR1571614","SRR1571054","SRR532765","SRR1570016","SRR540942",
           "SRR533302","SRR534439","SRR537723","SRR541157","SRR534571","SRR541192","SRR549433",
           "SRR1031621","SRR541163","SRR532641","SRR545662","SRR532541","SRR540706","SRR539595"]

CROHN = ["SRR5950776","SRR5950548","SRR5950493","SRR5935927","SRR5936128","SRR5950760","SRR5946908",
         "SRR5946662","SRR5950556","SRR5950604","SRR5946615","SRR5946629","SRR5935894","SRR5946826",
         "SRR5936186","SRR5946935","SRR5950516","SRR5950734","SRR5947023","SRR5950595","SRR5950672",
         "SRR5946606","SRR5950564","SRR5946833","SRR5950688","SRR5946944","SRR5935903","SRR5946801",
         "SRR5946853","SRR5946883","SRR5950721","SRR5950691","SRR5950655","SRR5935913","SRR5935746",
         "SRR5935780","SRR5935790","SRR5935804","SRR5935811","SRR5935992","SRR5935967","SRR5935832",
         "SRR5950778","SRR5950698","SRR5950782","SRR5946607","SRR5936119","SRR5950763","SRR5936087",
         "SRR5935754","SRR5946942","SRR5946666","SRR5947050","SRR5947014","SRR5950722","SRR5936018",
         "SRR5936179","SRR5950653","SRR5936075","SRR5935763","SRR5950668","SRR5962903","SRR5935847",
         "SRR5946771","SRR5946948","SRR5950606","SRR5936225","SRR5950610","SRR5936079", "SRR5950625"]


# Pesos del score
W_FDR  = 0.10   # significancia: -log10(FDR)
W_EFF  = 0.60   # tamaño del efecto: diferencia de medianas
W_PREV = 0.30   # especificidad: diferencia de presencia

# ========= FUNCIONES =========
def minmax01(x):
    x = np.asarray(x, dtype=float)
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    return (x - xmin) / (xmax - xmin) if xmax != xmin else np.full_like(x, 0.5)

# ========= MAIN =========
def main():
    df = pd.read_csv(matrix_path, index_col=0)
    crohn = [c for c in CROHN if c in df.columns]
    ctrl  = [c for c in CONTROL if c in df.columns]

    rows = []
    for gene, row in df.iterrows():
        g1, g2 = row[crohn].values, row[ctrl].values
        stat, p = mannwhitneyu(g1, g2)
        mdiff = np.median(g1) - np.median(g2)  # me dice que genes son mas abundantes en crohn.
        dprev = np.mean(g1 > PRESENCE_THRESHOLD) - np.mean(g2 > PRESENCE_THRESHOLD)
        rows.append([gene, p, mdiff, dprev])

    res = pd.DataFrame(rows, columns=["gene","pval","median_diff_logCPM","delta_presence"])
    res["pval_FDR"] = multipletests(res["pval"], method="fdr_bh")[1]

    # Scores reescalados
    fdr_safe   = res["pval_FDR"].replace(0, np.nextafter(0, 1))
    score_fdr  = minmax01(-np.log10(fdr_safe))
    score_eff  = minmax01(res["median_diff_logCPM"])
    score_prev = minmax01(res["delta_presence"])

    res["score_FDR"]  = score_fdr
    res["score_eff"]  = score_eff
    res["score_prev"] = score_prev

    # Score compuesto
    res["composite_score"] = (W_FDR*score_fdr +
                              W_EFF*score_eff +
                              W_PREV*score_prev)

    # Ordenar y guardar
    res = res.sort_values("composite_score", ascending=False)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    res.to_csv(output_csv, index=False)

    print(f"Guardado: {output_csv}")
    print(f"\nTop {TOP_N} genes:\n")
    print(res.head(TOP_N).to_string(
        index=False,
        columns=["gene","composite_score","pval", "pval_FDR","median_diff_logCPM","delta_presence"],
        float_format=lambda x: f"{x:.4g}"
    ))

if __name__ == "__main__":
    main()
