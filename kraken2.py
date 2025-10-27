#!/usr/bin/env python3
import os
import subprocess
from glob import glob

# CONFIGURACIÓN
KRAKEN2_DB = "/media/clara/T7/tfm_crohn/kraken2_db/minikraken2"
INPUT_DIR   = "/media/clara/T7/tfm_crohn/clean/2"
OUTPUT_DIR  = "/media/clara/T7/tfm_crohn/kraken2_results/2"
THREADS     = "4"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Buscar FASTQ combined y procesar cada uno
fastq_files = glob(os.path.join(INPUT_DIR, "*_combined.fastq"))
if not fastq_files:
    print(f"No hay archivos *_combined.fastq en {INPUT_DIR}")
else:
    for fastq_path in fastq_files:
        sample = os.path.basename(fastq_path).replace("_combined.fastq", "")
        report_file = os.path.join(OUTPUT_DIR, f"{sample}.kraken2.report")
        out_file    = os.path.join(OUTPUT_DIR, f"{sample}.kraken2.out")

        if os.path.exists(report_file):
            print(f"{sample}, ya existe")
            continue

        cmd = [
            "kraken2",
            "--db", KRAKEN2_DB,
            "--threads", THREADS,
            "--report", report_file,
            "--output", out_file,
            fastq_path,
        ]

        print(f"Ejecutando Kraken2 para muestra: {sample}")
        subprocess.run(cmd, check=True)
        print(f"Done, resultados guardados en: {report_file}, {out_file}\n")
