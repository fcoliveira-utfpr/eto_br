"""Estilo dos gráficos e fluxogramas (cores e formas inspiradas em Wu et al., 2027, e Qian et al., 2027) e gravação em PNG."""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")
RAIZ = Path(__file__).resolve().parents[1]
DADOS, FIG = RAIZ / "dados", RAIZ / "figures"
sys.path.insert(0, str(RAIZ / "scripts"))

VERMELHO, AZUL, AMARELO, VERDE, LARANJA = "#e0282b", "#4f7cac", "#fdc02f", "#4f9d7f", "#ee7d1c"
ROXO, BEGE, CINZA, MARINHO, PETROLEO, OLIVA = "#9583c0", "#bf9d77", "#8494a8", "#1d4b8f", "#1c6e78", "#5f7d35"
TINTA, TINTA2, GRADE, EIXO = "#111111", "#444444", "#e2e2e2", "#333333"
CORES = {"T": VERMELHO, "T+RH": LARANJA, "T+RH+u2": AMARELO, "T+Rs": AZUL, "T+RH+Rs": VERDE, "T+RH+u2+Rs": ROXO}
MODELOS = {"pm": ("PM", AZUL), "xgb": ("XGBoost", VERMELHO)}
METODOS = {"grade": ("Grid search", ROXO), "aleatória": ("Random", "#d98cb3"), "bayesiana": ("Bayesian", LARANJA),
           "WOA": ("WOA", BEGE), "CSO": ("CSO", CINZA), "WOA-CSO": ("WOA-CSO", VERDE)}
RDBU, QUENTE = plt.get_cmap("RdBu_r"), plt.get_cmap("RdYlBu_r")
AGUA, DENSIDADE = plt.get_cmap("YlGnBu"), plt.get_cmap("turbo")
CENARIOS = {"T": "Temperature", "T+RH": "Temperature and humidity", "T+RH+u2": "Temperature, humidity and wind",
            "T+Rs": "Temperature and radiation", "T+RH+Rs": "Temperature, humidity and radiation",
            "T+RH+u2+Rs": "All variables"}
CURTO = {"T": "T", "T+RH": "T + RH", "T+RH+u2": "T + RH + u₂", "T+Rs": "T + Rs", "T+RH+Rs": "T + RH + Rs",
         "T+RH+u2+Rs": "All"}
ZONAS = {"Af, Am": ["Af", "Am"], "Aw, As": ["Aw", "As"], "BSh": ["BSh"], "Cfa, Cfb, Cwa": ["Cfa", "Cfb", "Cwa"]}
MESES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

plt.rcParams.update({
    "font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9.5, "axes.labelweight": "bold",
    "axes.labelcolor": TINTA, "text.color": TINTA, "xtick.color": TINTA, "ytick.color": TINTA,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": EIXO, "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in", "grid.color": GRADE, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8.5, "savefig.facecolor": "white"})


def num(v, casas=2):
    """Número com sinal de menos tipográfico."""
    return f"{v:.{casas}f}".replace("-", "−")


def eixo_num(eixo, casas=1):
    eixo.set_major_formatter(lambda v, _: num(v, casas))


def letra(ax, i, x=.03, y=.97, **k):
    ax.text(x, y, f"({'abcdefghijklmnopqrstuvwxyz'[i]})", transform=ax.transAxes, ha="left", va="top", fontweight="bold",
            fontsize=9, zorder=30, **k)


def salvar(fig, nome):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nome}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(nome, flush=True)


def barra(fig, im, ax, rotulo, **k):
    cb = fig.colorbar(im, ax=ax, **{**dict(shrink=.7, pad=.02, aspect=22), **k})
    cb.set_label(rotulo)
    return cb


def mapa_calor(ax, tabela, cmap, casas=2, vmin=None, vmax=None, cor=None, fs=8):
    """Mapa de calor anotado. `cor` (opcional) define o tom; o texto mostra sempre `tabela`."""
    c = (tabela if cor is None else cor).to_numpy(float)[::-1]
    im = ax.pcolormesh(c, cmap=cmap, vmin=vmin, vmax=vmax, edgecolors="#ffffff", linewidth=.8)
    for i, linha in enumerate(tabela.to_numpy(float)[::-1]):
        for j, v in enumerate(linha):
            if v == v:
                r, g, b, _ = im.cmap(im.norm(c[i, j]))
                ax.text(j + .5, i + .5, num(v, casas), ha="center", va="center", fontsize=fs,
                        color=TINTA if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
    ax.set_xticks([x + .5 for x in range(tabela.shape[1])], tabela.columns)
    ax.set_yticks([y + .5 for y in range(tabela.shape[0])], tabela.index[::-1])
    ax.tick_params(length=0)
    return im
