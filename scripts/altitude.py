"""Altitude a ~30 m (Copernicus GLO-30) lida sob demanda, sem baixar o Brasil inteiro.

Fonte: https://registry.opendata.aws/copernicus-dem/ (blocos de 1°, COG, acesso público).
É um modelo de superfície: inclui copa de árvores e construções.

    from altitude import recorte, pontos
    z, transform = recorte(-51.6, -25.6, -51.3, -25.3)      # oeste, sul, leste, norte
    alt = pontos([-25.70], [-53.06])

Linha de comando: python altitude.py OESTE SUL LESTE NORTE saida.tif
"""
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_origin
from rasterio.windows import Window

RES = 1 / 3600  # 1 segundo de arco; no Brasil todos os blocos têm 3600 × 3600 pixels
AMBIENTE = dict(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1")


def url(lat, lon):
    """URL do bloco cujo canto sudoeste é (lat, lon), inteiros."""
    ns, eo = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
    nome = f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{eo}{abs(lon):03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{nome}/{nome}.tif"


def _abrir(lat, lon):
    """Abre o bloco; None se ele não existir (blocos só de oceano não são publicados)."""
    try:
        return rasterio.open(url(lat, lon))
    except RasterioIOError as e:
        if "404" in str(e) or "not exist" in str(e).lower():
            return None
        raise  # falha de rede não pode virar "sem dado"


def recorte(oeste, sul, leste, norte):
    """(matriz float32 em metros, transform) da área, em EPSG:4326. NaN onde não há bloco."""
    # índices na grade global de 1"; as bordas dos blocos ficam meio pixel deslocadas dos graus inteiros
    c0, c1 = math.floor((oeste + 180) / RES + 0.5), math.ceil((leste + 180) / RES + 0.5)
    l0, l1 = math.floor((90 - norte) / RES + 0.5), math.ceil((90 - sul) / RES + 0.5)
    z = np.full((l1 - l0, c1 - c0), np.nan, "float32")

    def ler(bloco):
        bl, bc = bloco
        with rasterio.Env(**AMBIENTE):
            src = _abrir(89 - bl, bc - 180)
            if src is None:
                return
            with src:
                if src.shape != (3600, 3600):
                    raise ValueError(f"bloco com tamanho inesperado: {src.shape}")
                a0, a1 = max(l0, bl * 3600), min(l1, (bl + 1) * 3600)
                b0, b1 = max(c0, bc * 3600), min(c1, (bc + 1) * 3600)
                z[a0 - l0:a1 - l0, b0 - c0:b1 - c0] = src.read(
                    1, window=Window(b0 - bc * 3600, a0 - bl * 3600, b1 - b0, a1 - a0))

    blocos = [(i, j) for i in range(l0 // 3600, (l1 - 1) // 3600 + 1)
              for j in range(c0 // 3600, (c1 - 1) // 3600 + 1)]
    with ThreadPoolExecutor(4) as p:
        list(p.map(ler, blocos))
    return z, from_origin(-180 + (c0 - 0.5) * RES, 90 - (l0 - 0.5) * RES, RES, RES)


def pontos(lat, lon):
    """Altitude (m) do pixel que contém cada ponto."""
    lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
    out = np.full(lat.size, np.nan, "float32")
    lin, col = np.floor((90 - lat) / RES + 0.5).astype(int), np.floor((lon + 180) / RES + 0.5).astype(int)
    grupos = {}
    for k in range(lat.size):
        grupos.setdefault((lin[k] // 3600, col[k] // 3600), []).append(k)

    def ler(item):
        (bl, bc), ks = item
        with rasterio.Env(**AMBIENTE):
            src = _abrir(89 - bl, bc - 180)
            if src is None:
                return
            with src:
                for k in ks:
                    out[k] = src.read(1, window=Window(col[k] % 3600, lin[k] % 3600, 1, 1))[0, 0]

    with ThreadPoolExecutor(8) as p:
        list(p.map(ler, grupos.items()))
    return out


if __name__ == "__main__":
    z, t = recorte(*map(float, sys.argv[1:5]))
    with rasterio.open(sys.argv[5], "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1,
                       dtype="float32", crs="EPSG:4326", transform=t, nodata=np.nan,
                       compress="deflate", predictor=3, tiled=True) as d:
        d.write(z, 1)
    print(z.shape, f"{np.nanmin(z):.0f} a {np.nanmax(z):.0f} m")
