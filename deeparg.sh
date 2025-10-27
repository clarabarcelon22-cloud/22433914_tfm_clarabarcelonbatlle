#!/bin/bash

CLEAN_DIR="/media/clara/T7/tfm_crohn/clean"
OUT_DIR="/media/clara/T7/tfm_crohn/deeparg_results"
DB_DIR="/media/clara/T7/tfm_crohn/deeparg_db"

SRR_LIST=(
SRR532641
SRR545662
SRR532541
SRR540706
SRR539595
)

mkdir -p "$OUT_DIR"

for SRR in "${SRR_LIST[@]}"; do
    echo "▶ Procesando $SRR"

    COMBINED="$CLEAN_DIR/${SRR}_combined.fastq"

    # 1. Concatenar R1 y R2
    cat "$CLEAN_DIR/${SRR}_1.clean.fastq" "$CLEAN_DIR/${SRR}_2.clean.fastq" > "$COMBINED"

    # 2. Ejecutar DeepARG predict
    deeparg predict \
      --model SS \
      --type nucl \
      -i "$COMBINED" \
      -o "$OUT_DIR/$SRR" \
      -d "$DB_DIR" \
      --min-prob 0.8

    echo "✅ $SRR completado"
    echo "----------------------------"
done

echo "🚀 DeepARG finalizado. Resultados en: $OUT_DIR"
