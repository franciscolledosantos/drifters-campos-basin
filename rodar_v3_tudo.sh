#!/bin/bash
# Rodada completa GLORYS12 + ERA5 (v3): principal (por derivador e por ano), baselines de resíduo e sensibilidade de hiperparâmetros.
# Retomável: cada etapa pula dobras já gravadas.
cd "$(dirname "$0")/scripts"
run() { local log=$1; shift; for i in 1 2 3; do env "$@" >> ../$log 2>&1; grep -q FIM ../$log && return; echo retomando >> ../$log; sleep 5; done; }
run deriva_v3_drifter.log FORC=glorys VENTO=era5 SUF=_v3 CV=drifter python3 deriva.py
run deriva_v3_year.log    FORC=glorys VENTO=era5 SUF=_v3 CV=year python3 deriva.py
run baselines_era5_drifter.log VENTO=era5 CV=drifter python3 baselines_residuo.py
run baselines_era5_year.log    VENTO=era5 CV=year python3 baselines_residuo.py
for G in decay ridge lgbh trans; do run sens_$G.log VENTO=era5 GRUPO=$G python3 sensibilidade_hiperparametros.py; done
echo TUDO_OK > ../v3_tudo_ok.txt
