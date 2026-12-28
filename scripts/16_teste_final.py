"""Etapa 5: teste final, aberto uma única vez (seções 8.1 e 8.4 do plano).

Treina com todo o desenvolvimento e avalia locais novos (até 2015), anos novos (2016 a 07/2020) e ambos. Compara o
modelo final, o XGBoost sem ajuste e a melhor referência (PM com as variáveis ausentes estimadas pelas normais).
As configurações vêm de dados/hiperparametros_finais.csv; se o arquivo mudar depois do primeiro ajuste, o script para.
Os dias anteriores usam as entradas (nunca a ETo) de toda a série da própria estação.

    python scripts/16_teste_final.py --ensaio   # só desenvolvimento: confere o código com a etapa 13
    python scripts/16_teste_final.py            # abre os testes; retomável
    python scripts/16_teste_final.py --resumo
"""
import hashlib
import importlib
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from comum import RAIZ, ler, metricas

es, mem, vc = (importlib.import_module(m) for m in ("07_estrutura", "09_memoria", "11_validacao_cruzada"))
PASTA, FINAIS = RAIZ / "treino" / "teste_final", RAIZ / "hiperparametros_finais.csv"
PADRAO, TESTES = (400, 6, .05, .85, .85), ["teste_espacial", "teste_temporal", "teste_final"]
LOTE = 250_000


def ajustar(D, p):
    par = dict(max_depth=p[1], learning_rate=p[2], subsample=p[3], colsample_bytree=p[4], min_child_weight=1, gamma=0, reg_alpha=0,
               reg_lambda=1, tree_method="hist", objective="reg:squarederror", seed=es.SEMENTE, verbosity=0, nthread=4)
    return xgb.train(par, D, p[0])


def matriz(q, e, conj, g, pm):
    """Entradas em float32, montadas em lotes para caber na memória."""
    X, nomes = None, None
    for i in range(0, len(q), LOTE):
        x = vc.montar(q.iloc[i:i + LOTE].reset_index(drop=True), e, conj, g)
        if conj in vc.CORRIGE_PM:
            x["PM"] = pm[i:i + LOTE]
        if X is None:
            nomes, X = list(x.columns), np.empty((len(q), x.shape[1]), "float32")
        assert list(x.columns) == nomes
        X[i:i + LOTE] = x.to_numpy("float32")
    return X, nomes


def preparar(d):
    d["amplitude"], d["Tmed"] = d.Tmax - d.Tmin, (d.Tmax + d.Tmin) / 2
    d["dia"] = (d.data - pd.Timestamp("1961-01-01")).dt.days
    return d


def grades(partes):
    """Matrizes estação x dia com todos os registros de cada estação, contadas desde 1961."""
    q = pd.concat([p[["data", "est", "Tmed", "amplitude", "RH", "u2"]] for p in partes], ignore_index=True)
    assert q.data.min() == pd.Timestamp("1961-01-01"), q.data.min()
    return mem.grades(q, ["Tmed", "amplitude", "RH", "u2"])[0]


def configuracoes():
    t = pd.read_csv(FINAIS)
    return {r.conjunto: {"final": (int(r.arvores), int(r.profundidade), r.taxa, r.linhas, r.colunas), "padrao": PADRAO} for r in t.itertuples()}


def rodar(tr, te, e, g, conf, pasta=None):
    """Ajusta e prevê cada cenário e configuração; com `pasta`, grava modelos e previsões e retoma."""
    krs, saida = es.krs_por_clima(tr if pasta else rodar.treino, e), {}
    for conj, cs in conf.items():
        pend = {n: p for n, p in cs.items() if pasta is None or not (pasta / f"{conj}_{n}.npy").exists()}
        if not pend:
            continue
        t0 = time.time()
        pa, pb = es.pm_com_normais(tr, e, conj, krs), es.pm_com_normais(te, e, conj, krs)
        corrige = conj in vc.CORRIGE_PM
        X, nomes = matriz(tr, e, conj, g, pa)
        D = xgb.QuantileDMatrix(X, tr.ETo.to_numpy() - (pa if corrige else 0), feature_names=nomes)
        del X
        V = xgb.DMatrix(matriz(te, e, conj, g, pb)[0], feature_names=nomes)
        for n, p in pend.items():
            m = ajustar(D, p)
            y = m.predict(V) + (pb if corrige else 0)
            saida[conj, n] = y
            if pasta is not None:
                m.save_model(pasta / f"{conj}_{n}.json")
                np.save(pasta / f"{conj}_pm.npy", pb)
                np.save(pasta / f"{conj}_{n}.npy", y.astype("float32"))  # por último: marca a tarefa como pronta
            print(conj, n, p, f"{time.time() - t0:.0f} s", flush=True)
    return saida


def ensaio():
    """Parte espacial 0 com 200 mil registros: tem de repetir os erros gravados pela etapa 13."""
    d, e = ler("desenvolvimento")
    d, conf = preparar(d), configuracoes()
    parte = e.dobra5.to_numpy()[d.est]
    av = np.zeros(len(d), bool)
    av[np.random.default_rng(es.SEMENTE).choice(len(d), len(d) // 5, replace=False)] = True
    rodar.treino = d[parte != 0]
    tr = rodar.treino.iloc[es.amostra(rodar.treino, e, es.N_TREINO, np.random.default_rng(es.SEMENTE))].reset_index(drop=True)
    te = d[av & (parte == 0)].reset_index(drop=True)
    r = rodar(tr, te, e, grades([d]), conf)
    b = pd.read_csv(RAIZ / "transferencia_blocos.csv").query("esquema == 'espacial' and rodada == 0")
    for f in pd.read_csv(FINAIS).itertuples():
        for n, metodo, s in (("final", "WOA-CSO", f.semente), ("padrao", "padrão", 0)):
            q = b[(b.conjunto == f.conjunto) & (b.busca == f.busca) & (b.metodo == metodo) & (b.semente == s)]
            a = np.sqrt(np.mean((r[f.conjunto, n].astype("float64") - te.ETo) ** 2))
            c = np.sqrt(q.sse.sum() / q.n.sum())
            print(f.conjunto, n, f"{a:.5f} etapa 13: {c:.5f}", "ok" if abs(a - c) < 1e-3 * c and q.n.sum() == len(te) else "DIFERENTE", flush=True)


def main():
    PASTA.mkdir(exist_ok=True)
    marca, h = PASTA / "configuracao.sha256", hashlib.sha256(FINAIS.read_bytes()).hexdigest()
    if marca.exists():
        assert marca.read_text() == h, "configuração mudou depois de abrir os testes"
    marca.write_text(h)
    tr, e = ler("desenvolvimento")
    L = [preparar(ler(t)[0].assign(teste=i)) for i, t in enumerate(TESTES)]
    tr, te = preparar(tr), pd.concat(L, ignore_index=True)
    del L
    est_tr = set(tr.est.unique())
    assert tr.data.dt.year.max() <= 2015 and not est_tr & set(te.est[te.teste != 1].unique())
    g = grades([tr, te])
    te[["est", "data", "ETo", "teste"]].to_parquet(PASTA / "registros.parquet", index=False)
    print(len(tr), "registros de treino;", te.groupby("teste").size().to_dict(), "de teste", flush=True)
    rodar(tr, te, e, g, configuracoes(), PASTA)
    resumo()


def resumo():
    te, e = pd.read_parquet(PASTA / "registros.parquet"), pd.read_csv(RAIZ / "estacoes_regioes.csv", dtype={"cod_estacao": str})
    clima = e.koppen.replace({"BWh": "BSh", "Cwb": "Cwa"}).to_numpy()
    y, rng = te.ETo.to_numpy("float64"), np.random.default_rng(es.SEMENTE)
    G, C, B, A = [], [], [], []
    for conj in configuracoes():
        P = {n: np.load(PASTA / f"{conj}_{n}.npy").astype("float64") for n in ("final", "padrao", "pm")}
        for i, nome in enumerate(TESTES):
            m = te.teste.to_numpy() == i
            est, o = te.est.to_numpy()[m], y[m]
            q = pd.DataFrame({"est": est, "n": 1, **{k: (p[m] - o) ** 2 for k, p in P.items()}}).groupby("est").sum()
            q["bloco"], q["clima"] = e.bloco.to_numpy()[q.index], clima[q.index]
            b = q.groupby("bloco")[["n", *P]].sum()
            B.append(b.reset_index().assign(conjunto=conj, teste=nome))
            w = rng.multinomial(len(b), np.ones(len(b)) / len(b), 2000)
            R = {k: np.sqrt((w @ b[k]) / (w @ b.n)) for k in P}
            for k, p in P.items():
                x = metricas(o, p[m])
                r = dict(teste=nome, conjunto=conj, modelo=k, n=len(o), estacoes=len(q), blocos=len(b), **x,
                         R2_meta=1 - b[k].sum() / ((o - o.mean()) ** 2).sum(), RMSE_inf=np.quantile(R[k], .025), RMSE_sup=np.quantile(R[k], .975))
                for ref in ("pm", "padrao"):
                    dif = R[k] - R[ref]
                    r |= {f"dif_{ref}": x["RMSE"] - np.sqrt(b[ref].sum() / b.n.sum()), f"dif_{ref}_inf": np.quantile(dif, .025), f"dif_{ref}_sup": np.quantile(dif, .975)}
                G.append(r)
            c = q.groupby("clima").agg(estacoes=("n", "size"), n=("n", "sum"), **{k: (k, "sum") for k in P})
            for k in P:
                c[k] = np.sqrt(c[k] / c.n)
            c["piora_pct"] = (c.final / c.pm - 1) * 100 if conj != "T+RH+u2+Rs" else np.nan
            C.append(c.reset_index().assign(conjunto=conj, teste=nome))
            if nome == "teste_final" and conj != "T+RH+u2+Rs":
                g, pior = G[-3], c[c.estacoes >= 10].piora_pct
                A.append(dict(conjunto=conj, RMSE=g["RMSE"], RMSE_pm=G[-1]["RMSE"], dif=g["dif_pm"], dif_inf=g["dif_pm_inf"], dif_sup=g["dif_pm_sup"],
                              climas_avaliados=len(pior), pior_clima=pior.idxmax() if len(pior) else "", pior_pct=pior.max(),
                              aceito=bool(g["dif_pm_sup"] < 0 and not (pior > 5).any())))
    for t, f in ((pd.DataFrame(G), "teste_final.csv"), (pd.concat(C), "teste_final_clima.csv"), (pd.concat(B), "teste_final_blocos.csv"), (pd.DataFrame(A), "teste_final_aceite.csv")):
        t.round(5).to_csv(RAIZ / f, index=False)
    print(pd.DataFrame(G)[["teste", "conjunto", "modelo", "RMSE", "R2_meta", "vies", "dif_pm", "dif_pm_inf", "dif_pm_sup", "dif_padrao", "dif_padrao_inf", "dif_padrao_sup"]].round(4).to_string(index=False))
    print(pd.DataFrame(A).round(4).to_string(index=False))


if __name__ == "__main__":
    ensaio() if "--ensaio" in sys.argv else resumo() if "--resumo" in sys.argv else main()
