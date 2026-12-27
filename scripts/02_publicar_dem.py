"""Publica a altitude a 30 m do Brasil (Copernicus GLO-30) na release dem30-v1, um arquivo por bloco de 1°.

Feito para o GitHub Actions: cada bloco é baixado, gravado em int16 (metros inteiros), conferido,
enviado e apagado. Pode ser repetido: blocos já publicados são pulados.

    python scripts/02_publicar_dem.py --parte 0 --partes 8
    python scripts/02_publicar_dem.py --manifesto
"""
import argparse
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import rasterio

from altitude import url

REPO, TAG = "fcoliveira-utfpr/eto_br", "dem30-v1"
LISTA = Path(__file__).resolve().parents[1] / "dados" / "blocos_dem.txt"
SEM_DADO = -32768


def nome(lat, lon):
    return f"dem30_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_{'E' if lon >= 0 else 'W'}{abs(lon):03d}.tif"


def blocos():
    return [tuple(map(int, l.split())) for l in LISTA.read_text().splitlines() if l.strip()]


def tentar(f, vezes=5):
    for k in range(vezes):
        try:
            return f()
        except Exception as e:
            if k == vezes - 1:
                raise
            print(f"  nova tentativa ({e})", flush=True)
            time.sleep(10 * 2 ** k)


def gh(*args):
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout


def publicados():
    """{nome: (tamanho, sha256)} dos arquivos completos da release."""
    rid = json.loads(gh("api", f"repos/{REPO}/releases/tags/{TAG}"))["id"]
    linhas = gh("api", "--paginate", f"repos/{REPO}/releases/{rid}/assets?per_page=100", "-q",
                '.[] | select(.state=="uploaded") | [.name, .size, .digest] | @tsv')
    return {n: (int(t), d.removeprefix("sha256:")) for n, t, d in (l.split("\t") for l in linhas.splitlines())}


def converter(lat, lon, pasta):
    """Baixa um bloco e grava em int16; devolve o caminho."""
    orig, dest = Path(pasta) / "orig.tif", Path(pasta) / nome(lat, lon)
    tentar(lambda: urllib.request.urlretrieve(url(lat, lon), orig))
    with rasterio.open(orig) as s:
        z, perfil = s.read(1), dict(crs=s.crs, transform=s.transform, height=s.height, width=s.width)
        ok = np.isfinite(z) if s.nodata is None else np.isfinite(z) & (z != s.nodata)
    q = np.where(ok, np.rint(np.where(ok, z, 0)), SEM_DADO).astype("int16")
    with rasterio.open(dest, "w", driver="GTiff", count=1, dtype="int16", nodata=SEM_DADO, tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate", predictor=2, zlevel=9, **perfil) as d:
        d.write(q, 1)
        d.update_tags(fonte="Copernicus DEM GLO-30", unidade="m",
                      nota="modelo de superficie; altitude arredondada para metros inteiros")
    with rasterio.open(dest) as d:
        assert np.array_equal(d.read(1), q) and d.transform == perfil["transform"]
    orig.unlink()
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", type=int, default=0)
    ap.add_argument("--partes", type=int, default=1)
    ap.add_argument("--manifesto", action="store_true")
    a = ap.parse_args()
    feitos = tentar(publicados)
    if a.manifesto:
        falta = [nome(*b) for b in blocos() if nome(*b) not in feitos]
        if falta:
            raise SystemExit(f"faltam {len(falta)} blocos: {falta[:10]}")
        base = f"https://github.com/{REPO}/releases/download/{TAG}/"
        m = {n: dict(url=base + n, bytes=t, sha256=s) for n, (t, s) in sorted(feitos.items()) if n.endswith(".tif")}
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "manifest.json"
            f.write_text(json.dumps(m, indent=1))
            tentar(lambda: gh("release", "upload", TAG, str(f), "-R", REPO, "--clobber"))
        print(len(m), "blocos,", round(sum(v["bytes"] for v in m.values()) / 1e9, 2), "GB")
        return
    for lat, lon in blocos()[a.parte::a.partes]:
        if nome(lat, lon) in feitos:
            continue
        with tempfile.TemporaryDirectory() as t:
            f = converter(lat, lon, t)
            tentar(lambda: gh("release", "upload", TAG, str(f), "-R", REPO, "--clobber"))
            print(f.name, round(f.stat().st_size / 1e6, 1), "MB", flush=True)


if __name__ == "__main__":
    main()
