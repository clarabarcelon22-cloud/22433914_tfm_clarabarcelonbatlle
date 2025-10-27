#!/bin/bash

# CONFIGURACIÓN --------------------------------------------
BASE_DIR="/media/clara/T7/tfm_crohn"
RAW_DIR="$BASE_DIR/raw"
CLEAN_DIR="$BASE_DIR/clean"
QC_REPORTS="$BASE_DIR/qc_reports"

mkdir -p "$RAW_DIR" "$CLEAN_DIR" "$QC_REPORTS"

# Lista de SRR 
SRR_LIST=(
SRR532641
SRR545662
SRR532541
SRR540706
SRR539595
)

# RUN SRR --------------------------------------------------
for SRR in "${SRR_LIST[@]}"; do
    echo "Procesando $SRR"

    # 1. Descargar datos (par-end)
    fasterq-dump "$SRR" --split-files -O "$RAW_DIR"

    # 2. Control de calidad con fastp
    fastp \
        -i "$RAW_DIR/${SRR}_1.fastq" \
        -I "$RAW_DIR/${SRR}_2.fastq" \
        -o "$CLEAN_DIR/${SRR}_1.clean.fastq" \
        -O "$CLEAN_DIR/${SRR}_2.clean.fastq" \
        -h "$QC_REPORTS/${SRR}_fastp.html" \
        -j "$QC_REPORTS/${SRR}_fastp.json" \
        --thread 4

    echo "$SRR procesado"
done

echo "Done. Datos en: $BASE_DIR"
