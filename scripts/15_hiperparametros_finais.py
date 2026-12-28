"""Hiperparâmetros finais de cada cenário, fixados antes de abrir os testes.

Regra (plan.md, seção 0): a semente do WOA-CSO com menor RMSE na própria busca (v2 em T, T+RH e T+RH+u2; v1 nos
outros). Se ela não superar o XGBoost sem ajuste na validação espacial de 5 partes, fica o padrão.

    python scripts/15_hiperparametros_finais.py
"""
import numpy as np
import pandas as pd

from comum import RAIZ

BUSCA = {"T": "v2", "T+RH": "v2", "T+Rs": "v1", "T+RH+u2": "v2", "T+RH+Rs": "v1", "T+RH+u2+Rs": "v1"}
PARAMETROS = ["arvores", "profundidade", "taxa", "linhas", "colunas"]
PADRAO = (400, 6, .05, .85, .85)


def main():
    f = pd.read_csv(RAIZ / "otimizacao_finais.csv").query("metodo == 'WOA-CSO'")
    b = pd.read_csv(RAIZ / "transferencia_blocos.csv")
    rng, L = np.random.default_rng(2026), []
    for conj, busca in BUSCA.items():
        q = f[(f.conjunto == conj) & (f.busca == busca)]
        assert sorted(q.semente) == [1, 2, 3, 4, 5], (conj, busca)
        m = q.loc[q.rmse.idxmin()]
        r = dict(conjunto=conj, busca=busca, semente=int(m.semente), rmse_busca=m.rmse)
        t = b[(b.conjunto == conj) & (b.busca == busca)]
        for esq, nome in (("espacial", "locais"), ("temporal", "anos"), ("espaço-temporal", "ambos")):
            s = t[t.esquema == esq]
            assert s.rodada.nunique() == 5
            a = s[(s.metodo == "WOA-CSO") & (s.semente == m.semente)].groupby("bloco")[["n", "sse"]].sum()
            p = s[s.metodo == "padrão"].groupby("bloco")[["n", "sse"]].sum()
            assert (a.n == p.n).all()  # mesmos registros
            w = rng.multinomial(len(a), np.ones(len(a)) / len(a), 2000)
            g = (1 - np.sqrt((w @ a.sse) / (w @ p.sse))) * 100
            r |= {f"ganho_{nome}": (1 - np.sqrt(a.sse.sum() / p.sse.sum())) * 100, f"{nome}_inf": np.quantile(g, .025), f"{nome}_sup": np.quantile(g, .975)}
        usa = r["ganho_locais"] > 0
        L.append({**r, "origem": "WOA-CSO" if usa else "padrão", **dict(zip(PARAMETROS, m[PARAMETROS] if usa else PADRAO))})
    t = pd.DataFrame(L).astype({"arvores": int, "profundidade": int}).round(6)
    t.to_csv(RAIZ / "hiperparametros_finais.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
