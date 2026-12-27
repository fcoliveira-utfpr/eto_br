import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otimizacao import metaheuristicas as mh

ALVO = np.array([0.31, 0.72, 0.55, 0.18, 0.86])


class Contador:
    def __init__(self, f):
        self.f, self.n, self.min = f, 0, np.inf

    def __call__(self, X):
        assert X.min() >= 0 and X.max() <= 1
        v = np.array([self.f(x) for x in X])
        self.n += len(X)
        self.min = min(self.min, v.min())
        return v


def esfera(x):
    return 0.3 + ((x - ALVO) ** 2).sum()


@pytest.mark.parametrize("metodo", [m for m in mh.METODOS if m != "bayesiana"])
def test_orcamento_historico_e_melhor(metodo):
    c = Contador(esfera)
    r = mh.otimizar(metodo, c, 5, 1)
    assert c.n == 600
    assert len(r["historico"]) == 20 and np.all(np.diff(r["historico"]) <= 0)
    assert r["f"] == c.min == pytest.approx(esfera(r["x"]))


def test_bayesiana_orcamento():
    c = Contador(esfera)
    r = mh.otimizar("bayesiana", c, 5, 1, n_aval=90)
    assert c.n == 90 and len(r["historico"]) == 3 and r["f"] == c.min


@pytest.mark.parametrize("metodo", mh.METODOS)
def test_reprodutivel(metodo):
    a, b, c = (mh.otimizar(metodo, Contador(esfera), 5, s, n_aval=90) for s in (7, 7, 8))
    assert np.array_equal(a["x"], b["x"]) and not np.array_equal(a["x"], c["x"])


@pytest.mark.parametrize("metodo", ["WOA-CSO", "WOA", "CSO"])
def test_converge(metodo):
    erro = np.median([mh.otimizar(metodo, Contador(esfera), 5, s)["f"] - 0.3 for s in range(15)])
    inicial = np.median([mh.otimizar(metodo, Contador(esfera), 5, s)["historico"][0] - 0.3 for s in range(15)])
    assert erro < inicial / 4


def test_troca_por_estagnacao_e_obrigatoria():
    # função constante: não há melhora, troca assim que o mínimo de 5 atualizações é cumprido
    assert mh.otimizar("WOA-CSO", lambda X: np.ones(len(X)), 5, 1)["troca"] == 5
    # melhora contínua: troca só no limite de 14
    v = iter(np.linspace(10, 1, 600))
    assert mh.otimizar("WOA-CSO", lambda X: np.array([next(v) for _ in X]), 5, 1)["troca"] == 14
    assert mh.otimizar("WOA", lambda X: np.ones(len(X)), 5, 1)["troca"] is None


def test_hierarquia():
    b = mh.Bando(np.arange(30.0), np.random.default_rng(0))
    assert (len(b.galos), len(b.galinhas), len(b.pintos)) == (6, 18, 6)
    assert set(b.mae_de.values()) <= set(b.galinhas) and len(set(b.mae_de.values())) <= 3
