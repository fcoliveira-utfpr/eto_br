"""Etapa 1: extrai do GEE as observações das estações (só preenchido = 0), um Parquet por ano.

    python scripts/03_extrair.py [ANO_INI ANO_FIM]     # retomável: anos prontos são pulados
    python scripts/03_extrair.py --conferir            # compara as contagens com as do GEE

Saída: dados/bruto/obs_AAAA.parquet (união das cinco variáveis) e dados/bruto/estacoes_AAAA.parquet.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from pathlib import Path

import ee
import pandas as pd

RAIZ = "projects/fcoliveira/assets/observados_inmet/"
VARS = ["Tmax", "Tmin", "Rs", "RH", "u2"]
PASTA = Path(__file__).resolve().parents[1] / "dados" / "bruto"


def tentar(f, vezes=6):
    for k in range(vezes):
        try:
            return f()
        except Exception as e:
            if k == vezes - 1:
                raise
            print(f"  nova tentativa: {str(e)[:120]}", flush=True)
            time.sleep(5 * 2 ** k)


def mes(var, inicio):
    fim = min(inicio + pd.offsets.MonthBegin(1), pd.Timestamp("2020-08-01"))
    fc = (ee.FeatureCollection(RAIZ + var).filterDate(str(inicio.date()), str(fim.date()))
          .filter(ee.Filter.eq("preenchido", 0))
          .select(["cod_estacao", "data", "valor", "lat", "lon", "alt", "uf"], None, False))
    d = tentar(lambda: ee.data.computeFeatures({"expression": fc, "fileFormat": "PANDAS_DATAFRAME"}))
    if d is None or d.empty:
        return pd.DataFrame(columns=["cod_estacao", "data", "valor", "lat", "lon", "alt", "uf"])
    return d.drop(columns="geo", errors="ignore")


def ano(a, pool):
    if (PASTA / f"obs_{a}.parquet").exists():
        return
    t = time.time()
    meses = [m for m in pd.date_range(f"{a}-01-01", f"{a}-12-01", freq="MS") if m < pd.Timestamp("2020-08-01")]
    pedidos = [(v, m) for v in VARS for m in meses]
    partes = list(pool.map(lambda p: mes(*p), pedidos))
    por_var, est = [], []
    for v in VARS:
        d = pd.concat([x for (w, _), x in zip(pedidos, partes) if w == v and len(x)] or [partes[0].iloc[:0]])
        rep = d.duplicated(["cod_estacao", "data"]).sum()
        if rep:
            print(f"  {a} {v}: {rep} duplicatas (mantida a primeira)")
        d = d.drop_duplicates(["cod_estacao", "data"])
        est.append(d[["cod_estacao", "lat", "lon", "alt", "uf"]])
        por_var.append(d[["cod_estacao", "data", "valor"]].rename(columns={"valor": v}).astype({v: "float32"}))
    obs = reduce(lambda x, y: x.merge(y, on=["cod_estacao", "data"], how="outer"), por_var)
    obs["data"] = pd.to_datetime(obs["data"])
    pd.concat(est).drop_duplicates("cod_estacao").to_parquet(PASTA / f"estacoes_{a}.parquet", index=False)
    tmp = PASTA / f"obs_{a}.tmp"
    obs.sort_values(["cod_estacao", "data"]).to_parquet(tmp, index=False)
    tmp.rename(PASTA / f"obs_{a}.parquet")
    print(f"{a}: {len(obs)} estações-dia, {len(obs.dropna())} completas, {time.time() - t:.0f} s", flush=True)


def conferir():
    def servidor(v):
        fc = ee.FeatureCollection(RAIZ + v).filter(ee.Filter.eq("preenchido", 0))
        return v, tentar(lambda: fc.aggregate_histogram("ano").getInfo())
    local = {a: pd.read_parquet(PASTA / f"obs_{a}.parquet", columns=VARS).count() for a in range(1961, 2021)}
    ruins = 0
    with ThreadPoolExecutor(5) as p:
        for v, h in p.map(servidor, VARS):
            gee = {int(float(k)): int(n) for k, n in h.items()}
            dif = {a: (int(local[a][v]), gee.get(a, 0)) for a in local if local[a][v] != gee.get(a, 0)}
            ruins += len(dif)
            print(v, "GEE", sum(gee.values()), "local", sum(int(local[a][v]) for a in local), "anos diferentes:", dif or "nenhum")
    raise SystemExit(1 if ruins else 0)


if __name__ == "__main__":
    ee.Initialize(project="mapbiomas-brazil")
    PASTA.mkdir(parents=True, exist_ok=True)
    if "--conferir" in sys.argv:
        conferir()
    ini, fim = map(int, sys.argv[1:3]) if len(sys.argv) > 2 else (1961, 2020)
    with ThreadPoolExecutor(12) as pool:
        for a in range(fim, ini - 1, -1):
            ano(a, pool)
