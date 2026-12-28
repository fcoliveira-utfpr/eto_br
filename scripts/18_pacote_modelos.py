"""Pacote dos modelos finais para o módulo da biblioteca (seção 10 do plano): dados/treino/modelos-v1/.

- <cenário>.json: modelo do XGBoost, treinado com todo o desenvolvimento;
- metadados.json: ordem, unidade e definição das entradas, limites do treino, coeficientes, erro esperado e sha256;
- exemplos.csv: entradas já calculadas e saída esperada, para testar a implementação.

    python scripts/18_pacote_modelos.py
"""
import hashlib
import importlib
import json
import shutil

import numpy as np
import pandas as pd
import xgboost as xgb

from comum import RAIZ, finais, ler

es, tf = importlib.import_module("07_estrutura"), importlib.import_module("16_teste_final")
PASTA = RAIZ / "treino" / "modelos-v1"
DEFINICOES = {
    "Tmax": "temperatura máxima do dia, °C", "Tmin": "temperatura mínima do dia, °C", "amplitude": "Tmax - Tmin, °C",
    "Ra": "radiação extraterrestre FAO-56, MJ m-2 d-1", "alt": "altitude, m", "RH": "umidade relativa média do dia, %",
    "Rs": "radiação solar global, MJ m-2 d-1", "u2": "velocidade do vento a 2 m, m s-1",
    "DPV": "es - ea, kPa: es média das pressões de saturação em Tmax e Tmin; ea = es RH/100", "Rs_Ra": "Rs / Ra",
    "Tmed_media": "média anual da temperatura média, normal 1991-2020, °C", "Tmed_ampl": "maior menos menor normal mensal de Tmed, °C",
    "pr_media": "média das normais mensais de chuva, mm", "pr_ampl": "amplitude das normais mensais de chuva, mm",
    "Rs_media": "média das normais mensais de Rs, MJ m-2 d-1", "Rs_ampl": "amplitude das normais mensais de Rs, MJ m-2 d-1",
    "RH_media": "média das normais mensais de RH, %", "RH_ampl": "amplitude das normais mensais de RH, %",
    "u2_media": "média das normais mensais de u2, m s-1", "u2_ampl": "amplitude das normais mensais de u2, m s-1",
    "u2_normal_mes": "normal de u2 no mês do registro, m s-1", "PM": "PM FAO-56 com u2 normal do mês, mm d-1"}
MEMORIA = {**{f"ant{k}": f"valor de {k} dia(s) antes" for k in (1, 2)},
           **{f"media{w}": f"média dos dias disponíveis entre o próprio dia e os {w} anteriores" for w in (3, 7, 30)}}


def definicao(nome):
    if nome in DEFINICOES:
        return DEFINICOES[nome]
    v, s = nome.rsplit("_", 1)
    return f"{ {'Tmed': '(Tmax + Tmin)/2'}.get(v, v)}: {MEMORIA[s]}; ausente (NaN) se não houver dado"


def main():
    PASTA.mkdir(exist_ok=True)
    d, e = ler("desenvolvimento")
    d = tf.preparar(d)
    krs, g = es.krs_por_clima(d, e), tf.grades([d])
    clima = e.clima.to_numpy()[d.est]
    q = d[(d.data.dt.year >= 2010)].groupby(clima[(d.data.dt.year >= 2010).to_numpy()]).sample(5, random_state=es.SEMENTE).reset_index(drop=True)
    geral, por_clima = pd.read_csv(RAIZ / "teste_final.csv"), pd.read_csv(RAIZ / "teste_final_clima.csv")
    aceite = pd.read_csv(RAIZ / "teste_final_aceite.csv").set_index("conjunto").aceito
    M, L = {}, []
    for conj in es.CONJUNTOS:
        arq = PASTA / f"{conj}.json"
        shutil.copyfile(tf.PASTA / f"{conj}_final.json", arq)
        pm = es.pm_com_normais(q, e, conj, krs)
        X, nomes = tf.matriz(q, e, conj, g, pm)
        b = xgb.Booster(model_file=arq)
        assert b.feature_names == nomes
        corrige = conj in tf.vc.CORRIGE_PM
        eto = b.predict(xgb.DMatrix(X, feature_names=nomes)) + (pm if corrige else 0)
        x = pd.DataFrame(X, columns=nomes)
        L.append(x.assign(ETo_modelo=eto, ETo_observada=q.ETo, clima=e.clima.to_numpy()[q.est], cenario=conj))
        t = geral[(geral.conjunto == conj) & (geral.modelo == "final")].set_index("teste")
        c = por_clima[(por_clima.conjunto == conj) & (por_clima.teste == "teste_final")].set_index("clima")
        M[conj] = dict(
            arquivo=arq.name, sha256=hashlib.sha256(arq.read_bytes()).hexdigest(),
            saida="ETo = PM + modelo" if corrige else "ETo = modelo", unidade="mm d-1", entradas={n: definicao(n) for n in nomes},
            hiperparametros=finais(conj), usar_na_biblioteca=bool(aceite.get(conj, False)),
            observacao="com as cinco variáveis, usar a PM FAO-56" if conj == "T+RH+u2+Rs" else "",
            erro={k: {m: round(float(t.loc[k, m]), 4) for m in ("RMSE", "RMSE_inf", "RMSE_sup", "MAE", "vies", "R2_meta")} for k in t.index},
            RMSE_por_clima={k: dict(RMSE=round(float(v.final), 3), estacoes=int(v.estacoes)) for k, v in c.iterrows()})
    limites = {v: {n: round(float(f), 2) for n, f in zip(("min", "p1", "p99", "max"), np.quantile(d[v], [0, .01, .99, 1]))} for v in ("Tmax", "Tmin", "RH", "Rs", "u2", "Ra")}
    limites["alt"] = dict(min=float(e.alt[d.est.unique()].min()), max=float(e.alt[d.est.unique()].max()))
    meta = dict(versao="modelos-v1", xgboost=xgb.__version__, treino=dict(registros=len(d), estacoes=int(d.est.nunique()), anos=[int(d.data.dt.year.min()), 2015]),
                alvo="ETo-PM FAO-56 com as cinco variáveis observadas; albedo 0,23; G = 0; Rso = (0,75 + 2e-5 z) Ra",
                normais="BR-DWGD 1991-2020 a 0,1 grau (dados/regioes.nc), célula válida mais próxima",
                krs_por_clima={k: round(float(v), 5) for k, v in krs.items()}, limites_do_treino=limites, cenarios=M)
    (PASTA / "metadados.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    x = pd.concat(L, ignore_index=True)
    x[["cenario", "clima", *[c for c in x if c not in ("cenario", "clima", "ETo_modelo", "ETo_observada")], "ETo_modelo", "ETo_observada"]].to_csv(
        PASTA / "exemplos.csv", index=False, float_format="%.9g")
    # confere: lê o pacote como um usuário faria e repete as saídas
    x, pior = pd.read_csv(PASTA / "exemplos.csv"), 0
    for conj, m in json.loads((PASTA / "metadados.json").read_text())["cenarios"].items():
        s, nomes = x[x.cenario == conj], list(m["entradas"])
        p = xgb.Booster(model_file=PASTA / m["arquivo"]).predict(xgb.DMatrix(s[nomes].to_numpy("float32"), feature_names=nomes))
        pior = max(pior, np.abs(p + (s.PM if "PM +" in m["saida"] else 0) - s.ETo_modelo).max())
    assert pior < 1e-4, pior
    print(f"pacote conferido; maior diferença {pior:.1e} mm/dia;", {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in sorted(PASTA.iterdir())})
    print(meta["krs_por_clima"], limites)


if __name__ == "__main__":
    main()
