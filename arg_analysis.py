#!/usr/bin/env python3

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu

# CONFIGURACION --------------------------------------------------------------------------------------------------
matrix_path  = "/media/clara/T7/tfm_crohn/deeparg_results/ARG_abundance_matrix_logCPM.csv"  # MATRIZ DE CONTEOS
metadata_path = "/media/clara/T7/tfm_crohn/metadata_crohn.xlsx"
output_dir    = "/media/clara/T7/tfm_crohn/plots"
group_col     = "Condicion"  # 'Crohn' o 'Control'
os.makedirs(output_dir, exist_ok=True)

# Carga de datos
df = pd.read_csv(matrix_path, index_col=0)
feature_cols = df.index.tolist()

# Transponer para trabajar por muestra
df_T = df.T
df_T.index = df_T.index.astype(str).str.strip()

# Métricas por muestra
df_T["richness"] = (df_T[feature_cols] > 0).sum(axis=1)      # nº ARGs con conteo > 0
df_T["total_counts"] = df_T[feature_cols].sum(axis=1)        # suma total de conteos
df_T["sample_id"] = df_T.index

# Metadatos
metadata = pd.read_excel(metadata_path)
metadata = metadata.rename(columns={"SRR": "sample_id"})
metadata["sample_id"] = metadata["sample_id"].astype(str).str.strip()

# Unión
df_merged = pd.merge(df_T, metadata, on="sample_id")


# FUNCION PARA TEST, IQR Y PLOT ------------------------------------------------------------------------------------------------------
def test_and_plot(y_col, title, ylabel, filename):
    group1 = df_merged[df_merged[group_col] == "Crohn"][y_col]
    group2 = df_merged[df_merged[group_col] == "Control"][y_col]

    iqr1 = group1.quantile(0.75) - group1.quantile(0.25)
    iqr2 = group2.quantile(0.75) - group2.quantile(0.25)

    print(f"Crohn: n={len(group1)}, suma={group1.sum():.2f}, mediana={group1.median():.2f}, IQR={iqr1:.2f}")
    print(f"Control: n={len(group2)}, suma={group2.sum():.2f}, mediana={group2.median():.2f}, IQR={iqr2:.2f}")

    if len(group1) >= 3 and len(group2) >= 3 and group1.sum() > 0 and group2.sum() > 0:
        stat, p = mannwhitneyu(group1, group2, alternative='two-sided')
        print(f"Mann-Whitney U test: U = {stat:.2f}, p-value = {p:.4f}")

        plt.figure(figsize=(6.5, 4.6))
        sns.boxplot(data=df_merged, x=group_col, y=y_col, palette="Paired")
        sns.stripplot(data=df_merged, x=group_col, y=y_col, color="black", size=2, jitter=True)
        plt.title(title, fontsize=12, fontweight="bold")
        plt.ylabel(ylabel, labelpad=15)
        plt.xlabel("Grupo")
        plt.tight_layout()
        plot_path = os.path.join(output_dir, filename)
        plt.savefig(plot_path, dpi=200)
        plt.close()
        print(f"Gráfico guardado: {plot_path}")
    else:
        print("Uno o ambos grupos no tienen suficientes datos para el test.")

# Ejecutar
test_and_plot("richness",      "Riqueza de ARGs",   "Nº de ARGs", "richness_boxplot_conteos_CPM.png")
test_and_plot("total_counts",  "Abundancia total de ARGs (conteos)", "Suma de conteos por muestra", "total_counts_boxplot_CPM.png")

# Exportar resumen por muestra
cols_export = ["sample_id", "richness", "total_counts", group_col]
df_merged[cols_export].to_csv(os.path.join(output_dir, "resumen_metrica_por_muestra.csv"), index=False)
print(f"Resumen por muestra guardado en: {os.path.join(output_dir, 'resumen_metrica_por_muestra_CPM.csv')}")