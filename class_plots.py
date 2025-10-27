#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import re

# === RUTAS ===
MATRIX_PATH = "/media/clara/T7/tfm_crohn/deeparg_results/ARG_class_matrix_logCPM.csv"
RESULTS_PATH = "/media/clara/T7/tfm_crohn/deeparg_results/clases_diferenciales_Crohn_vs_Control.csv"
METADATA_PATH = "/media/clara/T7/tfm_crohn/metadata_crohn.xlsx"
OUTPUT_DIR = "/media/clara/T7/tfm_crohn/plots/03_barplots_boxplots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# === PARAMETROS ===
ID_COL = "SRR"
GROUP_COL = "Condicion"
Q_THRESH = 0.05

def safe_filename(name: str) -> str:
    """Reemplaza caracteres problemáticos en nombres de archivo."""
    return re.sub(r'[^a-zA-Z0-9_\-]', "_", str(name))

def main():
    # --- cargar datos ---
    df = pd.read_csv(MATRIX_PATH, index_col=0)          # clases x muestras
    res = pd.read_csv(RESULTS_PATH)                     # tabla de comparación (con q_value)
    meta = pd.read_excel(METADATA_PATH)

    # limpiar y alinear
    df.columns = df.columns.astype(str).str.strip()
    meta[ID_COL] = meta[ID_COL].astype(str).str.strip()
    meta[GROUP_COL] = meta[GROUP_COL].astype(str).str.strip()

    samples = [s for s in meta[ID_COL] if s in df.columns]
    df = df[samples]
    meta = meta[meta[ID_COL].isin(samples)]

    groups = meta[GROUP_COL].unique().tolist()
    g1, g2 = groups

    # ===============================
    # 1) BARPLOT DE ABUNDANCIA MEDIA
    # ===============================
    mean_by_group = {}
    for g in groups:
        s = meta.loc[meta[GROUP_COL] == g, ID_COL].tolist()
        mean_by_group[g] = df[s].mean(axis=1)

    df_bar = pd.DataFrame(mean_by_group)
    df_bar = df_bar.sort_values(by=g1, ascending=False)

    plt.figure(figsize=(10, 6))
    df_bar.plot(kind="bar", width=0.8, color=["teal", "violet"])
    plt.ylabel("Abundancia media (logCPM)", fontsize=10, labelpad=15)
    plt.title("Abundancia media por clase de antibiótico", fontsize=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "barplot_abundancia_media.png"), dpi=200)
    plt.close()

    # ===============================
    # 2) BOXPLOTS DE CLASES SIGNIFICATIVAS (uno por clase)
    # ===============================
    sig_classes = res.loc[res["q_value"] < Q_THRESH, "Clase"].tolist()
    if not sig_classes:
        print("⚠️ No hay clases significativas con q < ", Q_THRESH)
        return

    # preparar datos largos
    df_long = df.loc[sig_classes].T.reset_index().melt(
        id_vars="index", var_name="Clase", value_name="logCPM"
    )
    df_long = df_long.rename(columns={"index": ID_COL})
    df_long = df_long.merge(meta[[ID_COL, GROUP_COL]], on=ID_COL)

    palette = sns.color_palette("Paired")  # asigna colores por grupo

    for clase in sig_classes:
        subset = df_long[df_long["Clase"] == clase]

        plt.figure(figsize=(5, 5))
        sns.boxplot(data=subset, x=GROUP_COL, y="logCPM",
                hue=GROUP_COL, palette=palette, legend=False)
        sns.stripplot(data=subset, x=GROUP_COL, y="logCPM",
                  color="black", size=3, jitter=True, alpha=0.6)

        qval = res.loc[res["Clase"] == clase, "q_value"].values[0]
        plt.title(f"{clase}\n ", fontsize=12, fontweight="bold")
        plt.ylabel("Abundancia (logCPM)", fontsize=10, labelpad=10)
        plt.xlabel("", fontsize=10)
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)
        plt.tight_layout()

        fname = f"boxplot_{safe_filename(clase)}.png"
        plt.savefig(os.path.join(OUTPUT_DIR, fname), dpi=200)
        plt.close()

        # ===============================
        # 3)VIOLIN PLOT
        # ===============================
    sig_classes = res.loc[res["q_value"] < Q_THRESH, "Clase"].tolist()
    if not sig_classes:
        print("⚠️ No hay clases significativas con q <", Q_THRESH)
    else:
        # preparar datos largos
        df_long = df.loc[sig_classes].T.reset_index().melt(
            id_vars="index", var_name="Clase", value_name="logCPM"
        )
        df_long = df_long.rename(columns={"index": ID_COL})
        df_long = df_long.merge(meta[[ID_COL, GROUP_COL]], on=ID_COL)

        # paleta por grupo (dos colores consistentes)
        palette = sns.color_palette("Paired")  # asigna colores por grupo
        group_order = sorted(meta[GROUP_COL].unique().tolist())  # orden consistente

        for clase in sig_classes:
            subset = df_long[df_long["Clase"] == clase].copy()
            qval = res.loc[res["Clase"] == clase, "q_value"].values[0]

            # === A) VIOLIN + PUNTOS ===
            plt.figure(figsize=(6, 6))
            # violín sin box interno (inner=None), sin extrapolar (cut=0)
            sns.violinplot(
                data=subset, x=GROUP_COL, y="logCPM",
                order=group_order, palette=palette,
                inner=None, cut=0, linewidth=1.2
            )
            # puntos encima (jitter) — con 70 muestras funciona bien
            sns.stripplot(
                data=subset, x=GROUP_COL, y="logCPM",
                order=group_order, color="black",
                size=3, jitter=0.25, alpha=0.6
            )
            plt.title(f"{clase}", fontsize=20, fontweight="bold")
            plt.xlabel("")
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14) 
            plt.ylabel("Abundancia (logCPM)", fontsize=14 )
            plt.tight_layout()
            fname_violin = f"violin_{safe_filename(clase)}.png"
            plt.savefig(os.path.join(OUTPUT_DIR, fname_violin), dpi=250)
            plt.close()

if __name__ == "__main__":
    main()
