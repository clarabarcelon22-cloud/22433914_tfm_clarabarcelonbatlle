#!/usr/bin/env python

import os
import pandas as pd
from glob import glob
import numpy as np

# CONFIGURACIÓN -------------------------------------------------------------------------------------------------------------------------------------
results_dir = "/media/clara/T7/tfm_crohn/deeparg_results"
output_csv_cpm = os.path.join(results_dir, "ARG_abundance_matrix_CPM.csv") # cambiar a ARG_class_matrix_CPM.csv para la matriz de clases
output_csv_logcpm = os.path.join(results_dir, "ARG_abundance_matrix_logCPM.csv") # cambiar a ARG_class_matrix_logCPM.csv para la matriz de clases

# Buscar archivos .mapping.ARG
arg_files = glob(os.path.join(results_dir, "*.mapping.ARG"))

# Contar genes por muestra - Para la matriz de clases, se tiene que poner 'predicted_ARG-class' donde ponga '#ARG'
arg_counts = {}

for file in arg_files:
    sample_name = os.path.basename(file).split(".")[0]
    df = pd.read_csv(file, sep="\t")

    if '#ARG' not in df.columns:
        print(f" ERROR {sample_name}: sin columna ''#ARG''")
        continue

    gene_counts = df['#ARG'].value_counts().to_dict()
    arg_counts[sample_name] = gene_counts

# Matriz cruda
matrix_df = pd.DataFrame.from_dict(arg_counts, orient='index').fillna(0).astype(int)
matrix_df = matrix_df.T  # genes en filas, muestras en columnas

# Matriz normalizada
total_counts_per_sample = matrix_df.sum(axis=0)
matrix_cpm = matrix_df.divide(total_counts_per_sample, axis=1) * 1e6

# Matriz normalizada a log2
matrix_logcpm = np.log2(matrix_cpm + 1)

# Guardar matrices
matrix_cpm.to_csv(output_csv_cpm)
matrix_logcpm.to_csv(output_csv_logcpm)

print(f"Matriz CPM guardada como: {output_csv_cpm}")
print(f"Matriz logCPM guardada como: {output_csv_logcpm}")
