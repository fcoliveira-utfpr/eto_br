"""Etapa 2: erro dos métodos usuais no desenvolvimento, em 5 dobras espaciais (seção 7 do plano).

As calibrações por clima usam só as dobras de treino. Grava dados/referencias.csv,
dados/referencias_clima.csv e dados/referencias_blocos.csv (soma dos erros quadráticos por bloco).
"""
import numpy as np
import pandas as pd
from agrometeorologiapy import en as ag

from comum import RAIZ, eto_pm, ler, metricas


def main():
    d, e = ler("desenvolvimento")
    est = d.est.to_numpy()
    y = d.ETo.to_numpy("float64")
    Tx, Tn, Rs, RH, u2, Ra, Rso = (d[c].to_numpy("float64") for c in ("Tmax", "Tmin", "Rs", "RH", "u2", "Ra", "Rso"))
    alt = e.alt.to_numpy("float64")[est]
    u2_normal = e[[f"u2_m{m:02d}" for m in range(1, 13)]].to_numpy()[est, d.data.dt.month.to_numpy() - 1]
    clima, nomes = pd.factorize(e.clima)
    clima, dobra, bloco = clima[est], e.dobra5.to_numpy()[est], e.bloco.to_numpy()[est]
    d = None
    Tm, n = (Tx + Tn) / 2, len(nomes)
    es = (ag.saturation_vapour_pressure(Tx) + ag.saturation_vapour_pressure(Tn)) / 2
    RH_tn = np.minimum(100 * ag.saturation_vapour_pressure(Tn) / es, 100)  # ea = es(Tmin), FAO-56
    soma = lambda v, m: np.bincount(clima[m], v[m], minlength=n)

    def razao(num, den):
        """num ≈ c·den, com c por clima e sem a dobra avaliada."""
        out = np.empty_like(den)
        for k in range(5):
            t = dobra != k
            c = soma(num * den, t) / soma(den * den, t)
            out[~t] = c[clima[~t]] * den[~t]
        return out

    def linear(x):
        """y ≈ a + b·x, com a e b por clima e sem a dobra avaliada."""
        out = np.empty_like(x)
        for k in range(5):
            t = dobra != k
            q, sx, sy, sxx, sxy = soma(np.ones_like(x), t), soma(x, t), soma(y, t), soma(x * x, t), soma(x * y, t)
            b = (q * sxy - sx * sy) / (q * sxx - sx * sx)
            a = (sy - b * sx) / q
            out[~t] = a[clima[~t]] + b[clima[~t]] * x[~t]
        return out

    pt = lambda ea: ag.pet_priestley_taylor(
        Rs * 0.77 + ag.net_longwave_radiation(Tx, Tn, ea, np.minimum(Rs, Rso), Rso), 0,
        ag.slope_vapour_pressure_curve(Tm), ag.psychrometric_constant(ag.atmospheric_pressure(alt)))
    raiz = np.sqrt(Tx - Tn) * Ra
    Rs_hs, u2_clima = razao(Rs, raiz), razao(u2, np.ones_like(u2))
    hs = ag.pet_hargreaves_samani(Ra, Tx, Tn, Tm)
    pm = lambda rs, rh, u: eto_pm(Tx, Tn, rs, rh, u, alt, Rso)
    R = {
        ("T", "Hargreaves-Samani"): lambda: hs,
        ("T", "Hargreaves-Samani calibrado"): lambda: linear(hs),
        ("T", "PM FAO-56 (kRs 0,16; u2 = 2)"): lambda: pm(0.16 * raiz, RH_tn, np.full_like(u2, 2.0)),
        ("T", "PM com kRs calibrado e u2 normal"): lambda: pm(Rs_hs, RH_tn, u2_normal),
        ("T+RH", "PM com kRs calibrado e u2 do clima"): lambda: pm(Rs_hs, RH, u2_clima),
        ("T+RH", "PM com kRs calibrado e u2 normal"): lambda: pm(Rs_hs, RH, u2_normal),
        ("T+Rs", "Priestley-Taylor calibrado"): lambda: linear(pt(es * RH_tn / 100)),
        ("T+Rs", "PM com ea de Tmin e u2 do clima"): lambda: pm(Rs, RH_tn, u2_clima),
        ("T+Rs", "PM com ea de Tmin e u2 normal"): lambda: pm(Rs, RH_tn, u2_normal),
        ("T+RH+u2", "PM com kRs calibrado"): lambda: pm(Rs_hs, RH, u2),
        ("T+RH+Rs", "Priestley-Taylor calibrado"): lambda: linear(pt(es * RH / 100)),
        ("T+RH+Rs", "PM com u2 do clima"): lambda: pm(Rs, RH, u2_clima),
        ("T+RH+Rs", "PM com u2 normal"): lambda: pm(Rs, RH, u2_normal),
    }
    assert np.sqrt(np.mean((pm(Rs, RH, u2) - y) ** 2)) < 1e-3  # o PM completo é o alvo
    bl, ib = np.unique(bloco, return_inverse=True)
    geral, por_clima, blocos = [], [], pd.DataFrame({"bloco": bl, "n": np.bincount(ib)})
    for (conj, met), f in R.items():
        p = f()
        q = (p - y) ** 2
        ne = np.bincount(est, minlength=len(e))
        re = np.sqrt(np.bincount(est, q, minlength=len(e))[ne > 0] / ne[ne > 0])
        geral.append(dict(conjunto=conj, metodo=met, **metricas(y, p), RMSE_mediana_estacoes=np.median(re)))
        por_clima.append(dict(conjunto=conj, metodo=met, **dict(zip(nomes, np.sqrt(soma(q, slice(None)) / np.bincount(clima))))))
        blocos[f"{conj}|{met}"] = np.bincount(ib, q)
    geral, por_clima = pd.DataFrame(geral), pd.DataFrame(por_clima)
    geral.round(4).to_csv(RAIZ / "referencias.csv", index=False)
    por_clima.round(4).to_csv(RAIZ / "referencias_clima.csv", index=False)
    blocos.to_csv(RAIZ / "referencias_blocos.csv", index=False, float_format="%.6g")
    print(len(y), "registros")
    print(geral.round(3).to_string(index=False))
    print(por_clima.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
