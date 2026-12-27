"""WOA, CSO e o híbrido WOA-CSO (Wu et al., 2027), com busca aleatória e bayesiana para comparação.

Todos minimizam `avaliar` no cubo [0, 1]^dim com o mesmo número de avaliações. `avaliar` recebe uma
matriz (n, dim) e devolve n valores; a conversão para hiperparâmetros fica com quem chama.

    r = otimizar("WOA-CSO", avaliar, dim=5, semente=1)
    r["x"], r["f"], r["historico"], r["troca"]

Pontos que o artigo deixa em aberto e a escolha feita aqui:
- papéis do CSO: os 6 melhores são galos, os 6 piores são pintos e os demais são galinhas (Meng et al., 2014);
- S1 e S2 das galinhas seguem Meng et al. (2014), com o expoente limitado para não estourar;
- o elitismo troca o pior indivíduo pela melhor solução quando a nova população não a iguala.
"""
import numpy as np

POP, AVALIACOES = 30, 600
T_MIN, JANELA, TOLERANCIA, T_MAX_WOA = 5, 3, 1e-4, 14
GALOS, PINTOS, MAES, RENOVAR = 6, 6, 3, 10
EPS = 1e-12
METODOS = ("WOA-CSO", "WOA", "CSO", "aleatória", "bayesiana")


def passo_woa(X, melhor, t, n_atual, rng, b=1.0):
    """Atualização t (de 0 a n_atual - 1) do WOA (Mirjalili e Lewis, 2016)."""
    n, dim = X.shape
    a = 2 - 2 * t / max(n_atual - 1, 1)
    novo = np.empty_like(X)
    for i in range(n):
        A, C = 2 * a * rng.random() - a, 2 * rng.random()
        if rng.random() < 0.5:
            alvo = melhor if abs(A) < 1 else X[rng.integers(n)]
            novo[i] = alvo - A * np.abs(C * alvo - X[i])
        else:
            l = rng.uniform(-1, 1)
            novo[i] = np.abs(melhor - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + melhor
    return np.clip(novo, 0, 1)


class Bando:
    """Hierarquia do CSO: galos, galinhas, mães e pintos."""

    def __init__(self, f, rng):
        ordem = np.argsort(f, kind="stable")
        self.galos, self.galinhas, self.pintos = ordem[:GALOS], ordem[GALOS:-PINTOS], ordem[-PINTOS:]
        self.galo_de = {h: rng.choice(self.galos) for h in self.galinhas}
        maes = rng.choice(self.galinhas, MAES, replace=False)
        self.mae_de = {c: rng.choice(maes) for c in self.pintos}


def passo_cso(X, f, bando, rng):
    """Uma geração do CSO (Meng et al., 2014)."""
    dim, novo = X.shape[1], X.copy()
    for i in bando.galos:
        k = rng.choice(bando.galos[bando.galos != i])
        s2 = 1.0 if f[i] <= f[k] else np.exp((f[k] - f[i]) / (abs(f[i]) + EPS))
        novo[i] = X[i] * (1 + rng.normal(0, np.sqrt(s2), dim))
    outros = np.concatenate([bando.galos, bando.galinhas])
    for i in bando.galinhas:
        r1 = bando.galo_de[i]
        r2 = rng.choice(outros[(outros != i) & (outros != r1)])
        s1 = np.exp(np.clip((f[i] - f[r1]) / (abs(f[i]) + EPS), -50, 1))
        s2 = np.exp(np.clip(f[r2] - f[i], -50, 1))
        novo[i] = X[i] + s1 * rng.random(dim) * (X[r1] - X[i]) + s2 * rng.random(dim) * (X[r2] - X[i])
    for i in bando.pintos:
        novo[i] = X[i] + rng.uniform(0.5, 0.9) * (X[bando.mae_de[i]] - X[i])
    return np.clip(novo, 0, 1)


def _populacional(metodo, avaliar, dim, rng, n_aval):
    n_atual = n_aval // POP - 1
    X = rng.random((POP, dim))
    f = np.asarray(avaliar(X), float)
    k = int(np.argmin(f))
    mx, mf = X[k].copy(), f[k]
    hist, troca, bando = [mf], 0 if metodo == "CSO" else None, None
    for t in range(n_atual):
        if metodo == "WOA-CSO" and troca is None and t >= T_MIN:
            melhora = (hist[-1 - JANELA] - hist[-1]) / (abs(hist[-1 - JANELA]) + EPS)
            if melhora < TOLERANCIA or t >= T_MAX_WOA:
                troca = t
        if troca is None:
            X = passo_woa(X, mx, t, n_atual, rng)
        else:
            if (t - troca) % RENOVAR == 0:
                bando = Bando(f, rng)
            X = passo_cso(X, f, bando, rng)
        f = np.asarray(avaliar(X), float)
        k = int(np.argmin(f))
        if f[k] <= mf:
            mx, mf = X[k].copy(), f[k]
        else:
            pior = int(np.argmax(f))
            X[pior], f[pior] = mx, mf
        hist.append(mf)
    return dict(x=mx, f=mf, historico=hist, troca=troca)


def _aleatoria(avaliar, dim, rng, n_aval):
    mx, mf, hist = None, np.inf, []
    for _ in range(n_aval // POP):
        X = rng.random((POP, dim))
        f = np.asarray(avaliar(X), float)
        k = int(np.argmin(f))
        if f[k] < mf:
            mx, mf = X[k].copy(), f[k]
        hist.append(mf)
    return dict(x=mx, f=mf, historico=hist, troca=None)


def _bayesiana(avaliar, dim, semente, n_aval):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=semente, multivariate=True, n_startup_trials=POP))
    esp = {f"x{j}": optuna.distributions.FloatDistribution(0, 1) for j in range(dim)}
    hist = []
    for i in range(n_aval):
        t = s.ask(esp)
        s.tell(t, float(np.asarray(avaliar(np.array([[t.params[c] for c in esp]])))[0]))
        if (i + 1) % POP == 0:
            hist.append(s.best_value)
    return dict(x=np.array([s.best_params[c] for c in esp]), f=s.best_value, historico=hist, troca=None)


def otimizar(metodo, avaliar, dim, semente, n_aval=AVALIACOES):
    """Minimiza `avaliar`. `historico` traz o melhor valor a cada 30 avaliações."""
    if metodo not in METODOS:
        raise ValueError(f"método desconhecido: {metodo}")
    if n_aval % POP:
        raise ValueError(f"n_aval deve ser múltiplo de {POP}")
    if metodo == "bayesiana":
        return _bayesiana(avaliar, dim, semente, n_aval)
    rng = np.random.default_rng(semente)
    if metodo == "aleatória":
        return _aleatoria(avaliar, dim, rng, n_aval)
    return _populacional(metodo, avaliar, dim, rng, n_aval)
