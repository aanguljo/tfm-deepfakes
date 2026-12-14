"""Descarrega de FaceForensics++ només els vídeos que fa servir el notebook.

Ús (des de la carpeta del projecte, on hi ha el notebook):
    python download_ffpp.py --preset pilot --base-url <URL>   # ~1.200 vídeos, ~1,3 GB
    python download_ffpp.py --preset mitja --base-url <URL>   # ~4.400 vídeos, ~5 GB (estimació)

Requisit: haver acceptat els termes d'ús de FaceForensics++. Els autors envien
per correu l'enllaç al seu script oficial de descàrrega; <URL> és l'adreça base
del servidor que hi apareix (la que acaba en /v3/). També es pot desar a la
variable d'entorn FFPP_BASE_URL o en un fitxer local .ffpp_url (inclòs a
.gitignore). Les dades no es poden redistribuir: no les pugis a GitHub.

La selecció de parelles és idèntica a la de load_splits() del notebook
(random.Random(SEED).sample per partició), de manera que el notebook troba
exactament els vídeos descarregats.
"""
import argparse
import json
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PRESETS = {
    "pilot": {"train": 32, "val": 8, "test": 20},
    "mitja": {"train": 120, "val": 30, "test": None},   # None = partició oficial completa
    "complet": {"train": None, "val": None, "test": None},
}
SEED = 42
BASE = None   # adreça base del servidor de l'script oficial (no es publica: vegeu la capçalera)
SPLITS = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
QUALITIES = ("c23", "c40")


def build_jobs(root, max_pairs):
    os.makedirs(f"{root}/splits", exist_ok=True)
    jobs = []
    for split, n in max_pairs.items():
        pairs = json.loads(urllib.request.urlopen(SPLITS.format(split)).read())
        json.dump(pairs, open(f"{root}/splits/{split}.json", "w"))   # particions oficials completes
        sel = random.Random(SEED).sample(pairs, min(n, len(pairs))) if n else pairs
        for a, b in sel:
            for q in QUALITIES:
                for v in (a, b):
                    jobs.append(f"original_sequences/youtube/{q}/videos/{v}.mp4")
                for m in METHODS:
                    for t, s in ((a, b), (b, a)):
                        jobs.append(f"manipulated_sequences/{m}/{q}/videos/{t}_{s}.mp4")
    return sorted(set(jobs))


def fetch(root, rel):
    out = os.path.join(root, rel)
    if os.path.exists(out):
        return "ja hi era"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    err = None
    for _ in range(3):
        try:
            urllib.request.urlretrieve(BASE + rel, out + ".tmp")
            os.replace(out + ".tmp", out)
            return "ok"
        except Exception as e:   # error de xarxa: es reintenta
            err = e
    return f"ERROR {err}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="pilot")
    ap.add_argument("--root", default="./ffpp")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--base-url", default=None, help="adreça base del servidor (de l'script oficial)")
    args = ap.parse_args()
    global BASE
    BASE = args.base_url or os.environ.get("FFPP_BASE_URL")
    if not BASE and os.path.exists(".ffpp_url"):
        BASE = open(".ffpp_url").read().strip()
    if not BASE:
        raise SystemExit("Falta l'adreça del servidor: --base-url <URL>, FFPP_BASE_URL o fitxer .ffpp_url "
                         "(la trobaràs a l'script oficial que t'han enviat els autors de FaceForensics++).")
    BASE = BASE.rstrip("/") + "/"
    jobs = build_jobs(args.root, PRESETS[args.preset])
    print(f"{len(jobs)} vídeos a descarregar a {args.root}", flush=True)
    errors = []
    with ThreadPoolExecutor(args.threads) as ex:
        for i, (rel, st) in enumerate(zip(jobs, ex.map(lambda r: fetch(args.root, r), jobs)), 1):
            if st.startswith("ERROR"):
                errors.append(rel)
                print(rel, st, flush=True)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)
    print("Fet." if not errors else f"Fet amb {len(errors)} errors: torna a executar l'script per reprendre.")


if __name__ == "__main__":
    main()
