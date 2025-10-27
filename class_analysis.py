#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

# ===== CONFIG =====
matrix_path   = "/media/clara/T7/tfm_crohn/deeparg_results/ARG_class_matrix_logCPM.csv"  # filas=clases, cols=muestras (log2(CPM+1))
metadata_path = "/media/clara/T7/tfm_crohn/metadata_crohn.xlsx"
ID_COL        = "SRR"        # columna con IDs de muestra
GROUP_COL     = "Condicion"  # "Crohn" / "Control"
TOP_SHOW      = 12           # cuántas clases mostrar en tablas rápidas
Q_THRESH      = 0.05         # umbral de significancia (FDR)
L2FC_THRESH   = 1.0          # umbral de magnitud |log2FC|

def main():
    # cargar matriz y metadatos
    df = pd.read_csv(matrix_path, index_col=0)
    meta = pd.read_excel(metadata_path)

    # asegurar tipos/coincidencias
    df.columns = df.columns.astype(str).str.strip()
    meta[ID_COL] = meta[ID_COL].astype(str).str.strip()
    meta[GROUP_COL] = meta[GROUP_COL].astype(str).str.strip()

    # alinear por intersección de muestras y en el orden del metadata
    samples = [s for s in meta[ID_COL] if s in df.columns]
    if not samples:
        raise SystemExit("No hay intersección entre metadata y matriz.")
    df = df[samples]
    meta = meta[meta[ID_COL].isin(samples)].reset_index(drop=True)

    # grupos
    groups = meta[GROUP_COL].unique().tolist()
    if len(groups) != 2:
        raise SystemExit(f"Se requieren 2 grupos; encontrados: {groups}")
    g1, g2 = groups  # p.ej. "Crohn", "Control"
    s1 = meta.loc[meta[GROUP_COL] == g1, ID_COL].tolist()
    s2 = meta.loc[meta[GROUP_COL] == g2, ID_COL].tolist()

    # --- 1) descriptivo simple ---
    mean_global = df.mean(axis=1).sort_values(ascending=False)
    print("\nTop clases más abundantes (global, media logCPM):")
    print(mean_global.head(TOP_SHOW).round(2).to_string())

    # --- 2) diferencial por clase (Welch t-test sobre logCPM) ---
    rows = []
    for clase, row in df.iterrows():
        v1 = row[s1].astype(float).values
        v2 = row[s2].astype(float).values
        # Welch t-test (no asume varianzas iguales)
        stat, p = ttest_ind(v1, v2, equal_var=False, nan_policy="omit")
        mean1, mean2 = np.mean(v1), np.mean(v2)
        # log2FC coherente con datos en log2: diferencia de medias en logCPM
        log2fc = mean1 - mean2  # >0 ⇒ más en g1; <0 ⇒ más en g2
        rows.append([clase, mean1, mean2, log2fc, p])

    res = pd.DataFrame(rows, columns=[
        "Clase", f"Media_{g1}", f"Media_{g2}", "log2FC", "p_value"
    ])
    res["q_value"] = multipletests(res["p_value"], method="fdr_bh")[1]
    # ordenar: más significativas y mayor |log2FC|
    res = res.sort_values(["q_value", "p_value", "log2FC"], ascending=[True, True, False])

    # guardar resultados completos
    out_csv = os.path.join(os.path.dirname(matrix_path), f"clases_diferenciales_{g1}_vs_{g2}.csv")
    res.to_csv(out_csv, index=False)
    print(f"\n✅ Resultados completos guardados en: {out_csv}")

    # --- 3) resumen relevante: q < Q_THRESH y |log2FC| > L2FC_THRESH ---
    sel = res[(res["q_value"] < Q_THRESH) & (res["log2FC"].abs() > L2FC_THRESH)]
    if sel.empty:
        print(f"\nNo hay clases con q<{Q_THRESH} e |log2FC|>{L2FC_THRESH}. "
              f"Mostrando las {TOP_SHOW} más significativas:")
        print(res.head(TOP_SHOW).round(3).to_string(index=False))
    else:
        # añadir columna de dirección para lectura rápida
        def dir_label(x): return f"↑ {g1}" if x > 0 else f"↑ {g2}"
        sel = sel.assign(Direccion=sel["log2FC"].apply(dir_label))
        print(f"\nClases relevantes (q<{Q_THRESH} y |log2FC|>{L2FC_THRESH}):")
        print(sel[["Clase", f"Media_{g1}", f"Media_{g2}", "log2FC", "q_value", "Direccion"]]
              .sort_values("q_value")
              .round({f"Media_{g1}":2, f"Media_{g2}":2, "log2FC":2, "q_value":4})
              .to_string(index=False))

    # --- riqueza por muestra (nº de clases presentes) ---
    richness = (df > 0).sum(axis=0)
    r1 = richness.loc[s1]; r2 = richness.loc[s2]
    print("\nRiqueza de clases (n presentes > 0):")
    print(f"  {g1}: mediana={r1.median():.0f}  IQR={r1.quantile(0.75)-r1.quantile(0.25):.0f}")
    print(f"  {g2}: mediana={r2.median():.0f}  IQR={r2.quantile(0.75)-r2.quantile(0.25):.0f}")

if __name__ == "__main__":
    main()
