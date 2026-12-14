#!/bin/bash
# Regenerates every product in results/ and the tables and figures of the paper in output/, in the order in
# which they depend on each other.
#     PY=python3 ./run_all.sh                            # everything used in the revised paper
#     SUBMITTED=1 ./run_all.sh                           # also the XMM-Newton atlas and the hierarchical model
#                                                        # of the transition luminosities (submitted version only)
#     SUBMITTED=1 XMM_PRODUCTS=/path/to/reduced/xmm ./run_all.sh   # also rebuilds the atlas from the reduced data
# Run `python code/baixar_dados.py` first to download the Fermi/GBM and MAXI data.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/code"
R="$ROOT/results"
PY="${PY:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 1. XMM-Newton timing atlas (submitted version only)
if [ -n "${SUBMITTED:-}" ]; then
    if [ -n "${XMM_PRODUCTS:-}" ]; then
        "$PY" frequencia_esperada.py                 # dados/nu_esperado.json (expected spin frequencies)
        "$PY" rodar_atlas.py "$XMM_PRODUCTS" "$R/atlas" --proc "${NPROC:-8}"
    fi
    "$PY" atlas_correcoes.py "$R"                    # detections, upper limits, pulsed fractions
    "$PY" atlas_tentativas_mc.py "$R"                # effective number of trials of the pulsation search
fi

# 2. Spin-up measurements, propeller fields and transition compilation
"$PY" torque.py "$R"
"$PY" sintese.py "$R"

# 3. Torque fits and calibration of the bolometric correction
"$PY" torque_ajuste.py "$R"
"$PY" torque_ajuste.py "$R" --indep
"$PY" torque_ajuste.py "$R" --I=1.43e45
"$PY" reversao.py "$R" --boot="${NBOOT_REV:-2000}"
"$PY" kbol_auditoria.py "$R"                         # K_bol calibration and adopted ranges
"$PY" torque_refino.py "$R"                          # fine grids, joint regions, external parameters, K_bol prior

# 4. Ratio D of the CRSF-based to the dipole field
"$PY" indice.py "$R"

# Hierarchical model of the transition luminosities (submitted version only)
if [ -n "${SUBMITTED:-}" ]; then
    "$PY" h1_hierarquico.py "$R"
    "$PY" h1_calibracao.py "$R" "${NBOOT_H1:-10000}"
    "$PY" h1_poder.py "$R" 4000
    "$PY" h1_lrt_perfil.py "$R" 4000
    "$PY" h1_robustez.py "$R"
fi

# 5. Tables and figures of the paper
mkdir -p "$ROOT/output/tables" "$ROOT/output/figures"
"$PY" tabelas_paper.py "$R" "$ROOT/output/tables"
"$PY" figuras_paper.py "$R" "$ROOT/output/figures"
"$PY" gera_novos_elementos.py "$R" "$ROOT/output"
echo "done: tables and figures in $ROOT/output"
