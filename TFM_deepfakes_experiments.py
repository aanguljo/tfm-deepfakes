# %% [markdown]
# # TFM · Detecció de deepfakes i robustesa davant la compressió
# **Anna Angulo · Màster en Ciència de Dades (UOC)**
#
# Notebook experimental del capítol 3 (Materials i mètodes) i del capítol 4 (Resultats).
# Compara **Xception** (CNN) i **ViT-B/16** (transformer visual) sobre **FaceForensics++**,
# entrenant amb qualitat **c23** i avaluant sobre **c23** i **c40** amb el mateix contingut (fotogrames i retalls aparellats).
#
# Hipòtesis (secció 2.15 de la memòria):
# - **H1**: ROC-AUC > 0,5 a test c23 per a cada model.
# - **H2**: ROC-AUC(Xception) ≠ ROC-AUC(ViT-B/16) a test c23.
# - **H3**: ROC-AUC(c40) < ROC-AUC(c23) per a cada model, sense reentrenament.
# - **PE1**: distribució de FP/FN segons model, compressió i mètode de manipulació (i grup demogràfic si hi ha anotacions).
#
# Estructura del notebook:
# 0. Configuració · 1. Índex de vídeos i particions · 2. Extracció de fotogrames i cares aparellades
# 3. Anàlisi exploratòria · 4. Validació creuada agrupada · 5. Entrenament · 6. Predicció a test
# 7. Mètriques · 8. Proves d'hipòtesis · 9. Anàlisi d'errors · 10. Biaix (opcional) · 11. Exportació
#
# El mode `DRY_RUN=True` genera vídeos sintètics per comprovar que tot el flux s'executa de principi a fi.
# **Els resultats del mode DRY_RUN no tenen cap valor experimental i no s'han d'incloure a la memòria.**

# %%
# !pip install -q timm==1.0.* scikit-learn opencv-python-headless pandas matplotlib seaborn tqdm
# !pip install -q --no-deps facenet-pytorch   # MTCNN (sense dependències per no canviar la versió de torch)

# %%
import os, json, random, math, time, platform, shutil, subprocess, warnings
from pathlib import Path
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
import cv2
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, balanced_accuracy_score)

warnings.filterwarnings("ignore", category=UserWarning)

# %% [markdown]
# ## 0. Configuració
# Tots els paràmetres experimentals es concentren aquí i es desen a `results/config.json` per garantir la reproduïbilitat.

# %%
@dataclass
class Config:
    DRY_RUN: bool = False                       # True: dades sintètiques per provar el codi
    PILOT: bool = False                         # True: pilot reduït executable en CPU (subconjunt de parelles oficials)
    MITJA: bool = False                         # True: configuració intermèdia (test oficial complet) per a un portàtil
    FFPP_ROOT: str = "/kaggle/input/faceforensics" if os.path.isdir("/kaggle") else "./ffpp"  # arrel amb original_sequences/ i manipulated_sequences/
    WORK_DIR: str = "./work"                    # fotogrames i retalls extrets
    OUT_DIR: str = "./results"                  # figures, taules i prediccions
    METHODS: tuple = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
    QUALITIES: tuple = ("c23", "c40")
    C40_FALLBACK_REENCODE: bool = False         # c40 oficial disponible; True només com a alternativa (doble compressió)
    SPLITS_URL: str = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
    # Submostreig de pares (None = tots). Reduir només si hi ha límits de còmput i documentar-ho a la memòria.
    MAX_PAIRS: dict = field(default_factory=lambda: {"train": None, "val": None, "test": None})
    # Fotogrames per vídeo. Reals 4x per compensar la proporció 1:4 de vídeos reals/manipulats.
    FRAMES_REAL_TRAIN: int = 16
    FRAMES_FAKE_TRAIN: int = 4
    FRAMES_TEST: int = 16                       # mateix nombre per a reals i falsos a test
    FACE_SCALE: float = 1.3                     # ampliació de la caixa de la cara (Rössler et al., 2019)
    CROP_SAVE_SIZE: int = 320                   # retalls desats en PNG (sense pèrdua) a 320x320
    K_FOLDS: int = 5
    MAX_EPOCHS: int = 10
    PATIENCE: int = 3
    BATCH_SIZE: int = 32
    NUM_WORKERS: int = 2
    SEED: int = 42
    N_BOOT: int = 2000
    ALPHA: float = 0.05
    MODELS: dict = field(default_factory=lambda: {
        "Xception": {"timm_name": "legacy_xception.tf_in1k", "img_size": 299, "lr": 1e-4},
        "ViT-B/16": {"timm_name": "vit_base_patch16_224.augreg2_in21k_ft_in1k", "img_size": 224, "lr": 2e-5},
    })
    WEIGHT_DECAY: float = 0.05
    DROP_RATE: float = 0.2                      # dropout abans de la capa de classificació
    DEMOGRAPHICS_CSV: str = ""                  # opcional: video_id,gender,race (anotacions externes)

CFG = Config()
if CFG.DRY_RUN:
    CFG.FFPP_ROOT = "./synthetic_ffpp"; CFG.WORK_DIR = "./work_dry"; CFG.OUT_DIR = "./results_dry"
    CFG.FRAMES_REAL_TRAIN, CFG.FRAMES_FAKE_TRAIN, CFG.FRAMES_TEST = 4, 1, 4
    CFG.K_FOLDS, CFG.MAX_EPOCHS, CFG.PATIENCE, CFG.BATCH_SIZE, CFG.N_BOOT = 2, 1, 1, 8, 200
    CFG.MAX_PAIRS = {"train": 6, "val": 2, "test": 4}
    CFG.NUM_WORKERS = 0
    CFG.C40_FALLBACK_REENCODE = True             # les dades sintètiques només tenen c23

elif CFG.PILOT:
    # Pilot en CPU: subconjunt aleatori (llavor fixa) de parelles oficials, 2 folds i 3 èpoques.
    # Els resultats són preliminars i s'han de declarar com a tals a la memòria.
    CFG.OUT_DIR = "./results_pilot"; CFG.WORK_DIR = "./work_pilot"
    CFG.MAX_PAIRS = {"train": 32, "val": 8, "test": 20}
    CFG.FRAMES_REAL_TRAIN, CFG.FRAMES_FAKE_TRAIN, CFG.FRAMES_TEST = 8, 2, 8
    CFG.K_FOLDS, CFG.MAX_EPOCHS, CFG.PATIENCE, CFG.BATCH_SIZE = 2, 3, 2, 16
    CFG.NUM_WORKERS = 0                         # evita errors de memòria compartida en entorns limitats

elif CFG.MITJA:
    # Configuració intermèdia per a CPU: test oficial complet (70 parelles, 140 vídeos originals) i un subconjunt d'entrenament.
    # Cost aproximat: unes 7 vegades el pilot. Els punts de control per fold permeten reprendre l'execució.
    CFG.OUT_DIR = "./results_mitja"; CFG.WORK_DIR = "./work_mitja"
    CFG.MAX_PAIRS = {"train": 120, "val": 30, "test": None}
    CFG.FRAMES_REAL_TRAIN, CFG.FRAMES_FAKE_TRAIN, CFG.FRAMES_TEST = 8, 2, 8
    CFG.K_FOLDS, CFG.MAX_EPOCHS, CFG.PATIENCE, CFG.BATCH_SIZE = 3, 3, 2, 16
    CFG.NUM_WORKERS = 0

# En Windows/macOS o Python >= 3.14 els workers no es creen amb "fork" i no poden importar classes definides al notebook
import multiprocessing as mp
if CFG.NUM_WORKERS and mp.get_start_method(allow_none=True) not in (None, "fork") or os.name == "nt":
    CFG.NUM_WORKERS = 0
if CFG.NUM_WORKERS and mp.get_start_method(allow_none=True) is None and mp.get_all_start_methods()[0] != "fork":
    CFG.NUM_WORKERS = 0

WORK, OUT = Path(CFG.WORK_DIR), Path(CFG.OUT_DIR)
FIG, TAB = OUT / "figures", OUT / "tables"
for p in (WORK, OUT, FIG, TAB, OUT / "checkpoints", OUT / "predictions"):
    p.mkdir(parents=True, exist_ok=True)

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
seed_everything(CFG.SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
env = {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
       "opencv": cv2.__version__, "device": DEVICE,
       "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None}
json.dump({"config": asdict(CFG), "environment": env}, open(OUT / "config.json", "w"), indent=2, default=str)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10})
print(env)
_mode = "DRY_RUN" if CFG.DRY_RUN else "PILOT" if CFG.PILOT else "MITJA" if CFG.MITJA else "COMPLETA"
print(f"Configuració: {_mode} · dades: {Path(CFG.FFPP_ROOT).resolve()} · resultats: {OUT.resolve()}")

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=200); plt.close(fig)

def to_tex(df, name, caption, label, index=True, fmt="%.3f"):
    """Exporta una taula a LaTeX (booktabs) llesta per a \\input{} a la memòria."""
    df = df.copy()
    noms = {"method": "Mètode", "quality": "Qualitat", "model": "Model", "split": "Conjunt", "level": "Nivell"}
    df.index.names = [noms.get(n, n) for n in df.index.names]
    df.columns.names = [None if n in noms else n for n in df.columns.names]
    df = df.rename(columns=noms)
    df = df.map(lambda v: ("Sí" if v else "No") if isinstance(v, (bool, np.bool_)) else v)
    tex = df.to_latex(index=index, escape=True, float_format=lambda x: (fmt % x).replace(".", "{,}"), na_rep="--")
    # \cline xoca amb colortbl (carregat per TFUOC.cls): es substitueix per \cmidrule de booktabs
    import re as _re
    tex = _re.sub(r"\\cline\{[\d-]+\}\n(\\bottomrule)", r"\1", tex)
    tex = _re.sub(r"\\cline\{([\d-]+)\}", r"\\cmidrule(lr){\1}", tex)
    # \resizebox només redueix si la taula supera l'amplada de línia
    tex = ("\\begin{table}[htbp]\n\\centering\n\\small\n\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%\n"
           + tex + "}\n" + f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")
    (TAB / f"{name}.tex").write_text(tex, encoding="utf-8")

# %% [markdown]
# ### 0.0 Descàrrega de FaceForensics++ (una sola vegada)
# Cal haver sol·licitat l'accés i acceptat els termes d'ús: els autors envien per correu l'enllaç al seu script oficial
# de descàrrega, que no es reprodueix aquí. Opcions:
# - `python download_ffpp.py --preset pilot --base-url <URL>`, on `<URL>` és l'adreça base de l'script oficial
#   (descarrega només els vídeos que fa servir cada configuració).
# - L'script oficial amb `-d <mètode> -c c23|c40 -t videos` per a original, Deepfakes, Face2Face, FaceSwap i NeuralTextures
#   (no utilitzar `-d all`: inclou DeepFakeDetection i FaceShifter).
#
# A Kaggle: *Save Version* → crear un dataset **privat** amb la sortida (els termes d'ús no permeten redistribuir-lo)
# i assignar `FFPP_ROOT = "/kaggle/input/<nom-del-dataset>/ffpp"`.

# %% [markdown]
# ### 0.1 Dades sintètiques (només DRY_RUN)
# Vídeos curts amb una "cara" el·líptica; els "manipulats" tenen una textura d'alta freqüència a la regió facial,
# que la compressió c40 atenua. Serveix únicament per comprovar el codi.

# %%
def make_synthetic_ffpp(root, n_ids=24, n_frames=20, size=(256, 256)):
    root = Path(root)
    if (root / "DONE").exists():
        return
    rng = np.random.default_rng(0)
    ids = [f"{i:03d}" for i in range(n_ids)]
    pairs = [(ids[i], ids[i + 1]) for i in range(0, n_ids, 2)]
    def write(path, fake):
        path.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
        base = rng.integers(40, 200, 3)
        for t in range(n_frames):
            img = np.full((size[1], size[0], 3), base, np.uint8)
            c = (128 + int(10 * math.sin(t / 3)), 120)
            cv2.ellipse(img, c, (55, 70), 0, 0, 360, (180, 150, 130), -1)
            if fake:
                noise = rng.integers(0, 60, (140, 110, 3)).astype(np.uint8)
                y0, x0 = c[1] - 70, c[0] - 55
                img[y0:y0 + 140, x0:x0 + 110] = cv2.add(img[y0:y0 + 140, x0:x0 + 110], noise)
            vw.write(img)
        vw.release()
    for vid in ids:
        write(root / "original_sequences/youtube/c23/videos" / f"{vid}.mp4", False)
    for a, b in pairs:
        for m in CFG.METHODS:
            for t, s in ((a, b), (b, a)):
                write(root / f"manipulated_sequences/{m}/c23/videos" / f"{t}_{s}.mp4", True)
    n = len(pairs)
    splits = {"train": pairs[: n // 2], "val": pairs[n // 2: n // 2 + n // 6 or 1], "test": pairs[n // 2 + (n // 6 or 1):]}
    (root / "splits").mkdir(exist_ok=True)
    for k, v in splits.items():
        json.dump([list(p) for p in v], open(root / "splits" / f"{k}.json", "w"))
    (root / "DONE").touch()

if CFG.DRY_RUN:
    make_synthetic_ffpp(CFG.FFPP_ROOT)

# %% [markdown]
# ## 1. Índex de vídeos i particions oficials
# S'utilitzen les particions oficials de FaceForensics++ (720/140/140 vídeos originals, organitzats en parelles
# objectiu–font). Cada parella `(a, b)` defineix un **grup**: el vídeo original `a`, l'original `b` i els vídeos manipulats
# `a_b` i `b_a` de tots els mètodes. Mantenir el grup sencer dins d'un mateix conjunt evita fuites d'identitat.

# %%
def load_splits():
    out = {}
    for s in ("train", "val", "test"):
        local = Path(CFG.FFPP_ROOT) / "splits" / f"{s}.json"
        if local.exists():
            out[s] = json.load(open(local))
        else:
            import urllib.request
            out[s] = json.loads(urllib.request.urlopen(CFG.SPLITS_URL.format(s)).read())
        if CFG.MAX_PAIRS.get(s):
            rng = random.Random(CFG.SEED); out[s] = rng.sample(out[s], min(CFG.MAX_PAIRS[s], len(out[s])))
    return out

def find_video(rel_dir, name, quality):
    """Cerca robusta: estructura oficial (.../<q>/videos/<name>.mp4) o variants de miralls."""
    root = Path(CFG.FFPP_ROOT)
    cand = [root / rel_dir / quality / "videos" / f"{name}.mp4", root / rel_dir / quality / f"{name}.mp4"]
    for c in cand:
        if c.exists():
            return str(c)
    return None

SPLITS = load_splits()
rows = []
for split, pairs in SPLITS.items():
    for a, b in pairs:
        group = f"{min(a, b)}_{max(a, b)}"
        for vid in (a, b):
            rows.append(dict(video_id=vid, label=0, method="Original", group=group, split=split,
                             rel_dir="original_sequences/youtube"))
        for m in CFG.METHODS:
            for t, s in ((a, b), (b, a)):
                rows.append(dict(video_id=f"{t}_{s}", label=1, method=m, group=group, split=split,
                                 rel_dir=f"manipulated_sequences/{m}"))
videos = pd.DataFrame(rows)
videos["uid"] = videos["method"] + "/" + videos["video_id"]
videos["path_c23"] = [find_video(r, v, "c23") for r, v in zip(videos.rel_dir, videos.video_id)]
videos["path_c40"] = [find_video(r, v, "c40") for r, v in zip(videos.rel_dir, videos.video_id)]
missing = videos["path_c23"].isna().sum()
print(f"Vídeos indexats: {len(videos)} · sense fitxer c23: {missing} · amb c40 oficial: {videos.path_c40.notna().sum()}")
videos = videos[videos.path_c23.notna()].reset_index(drop=True)
if videos.empty:
    raise FileNotFoundError(
        f"No s'ha trobat cap vídeo c23 a {Path(CFG.FFPP_ROOT).resolve()}. Comprova que la descàrrega ha acabat, "
        "que la carpeta ffpp/ és al mateix directori que el notebook (o ajusta FFPP_ROOT) i que la configuració "
        "(PILOT / MITJA) coincideix amb el --preset de download_ffpp.py.")
videos.groupby(["split", "method"]).size().unstack(fill_value=0)

# %% [markdown]
# ### 1.1 Versió c40
# Si la distribució disponible no inclou c40 (p. ex. alguns miralls de Kaggle només tenen c23), es genera recodificant c23 amb
# x264 i CRF 40. **Atenció:** a la distribució oficial, c40 es codifica a partir del vídeo original sense pèrdua, no a partir de c23;
# per tant, aquesta alternativa introdueix una doble compressió que s'ha de declarar com a desviació a la memòria.

# %%
def reencode_c40(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-crf", "40",
           "-preset", "medium", "-pix_fmt", "yuv420p", "-an", dst]
    subprocess.run(cmd, check=True)
    return dst

videos["c40_source"] = np.where(videos.path_c40.notna(), "oficial", "recodificat")
if videos.path_c40.isna().any():
    assert CFG.C40_FALLBACK_REENCODE, "Falta c40 i el fallback està desactivat"
    for i in tqdm(videos.index[videos.path_c40.isna()], desc="Recodificant c40"):
        dst = WORK / "c40_reencoded" / videos.at[i, "rel_dir"] / f"{videos.at[i, 'video_id']}.mp4"
        videos.at[i, "path_c40"] = str(dst) if dst.exists() else reencode_c40(videos.at[i, "path_c23"], str(dst))
videos.c40_source.value_counts()

# %% [markdown]
# ## 2. Extracció de fotogrames i retalls facials aparellats
# - Fotogrames equiespaiats i deterministes per vídeo (mateixos índexs a c23 i c40).
# - Detecció facial amb **MTCNN** sobre el fotograma **c23**; es tria la cara més gran i s'amplia la caixa ×1,3 (quadrada).
# - **La mateixa caixa** s'aplica al fotograma c40 corresponent: l'única diferència entre parelles és la compressió.
# - Els retalls es desen en **PNG** (sense pèrdua) per no afegir una compressió JPEG addicional.
# - Si no es detecta cap cara, s'usa la caixa de l'últim fotograma vàlid del vídeo o, si no n'hi ha, un retall central (es registra).

# %%
try:
    from facenet_pytorch import MTCNN
    DETECTOR = MTCNN(keep_all=True, device=DEVICE, post_process=False)
except Exception as e:
    print("MTCNN no disponible:", e); DETECTOR = None

def read_frames(path, idxs):
    cap = cv2.VideoCapture(path); out = {}
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, fr = cap.read()
        if ok:
            out[int(i)] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    cap.release(); return out

def n_frames(path):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release(); return n

def detect_box(img):
    if DETECTOR is None:
        return None
    boxes, probs = DETECTOR.detect(img)
    if boxes is None:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[int(np.argmax(areas))]

def square_box(box, h, w, scale):
    x1, y1, x2, y2 = box; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * scale
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    return x1, y1, x2, y2

def frames_per_video(row):
    if row.split == "test":
        return CFG.FRAMES_TEST
    return CFG.FRAMES_REAL_TRAIN if row.label == 0 else CFG.FRAMES_FAKE_TRAIN

def extract_video(row):
    n = min(n_frames(row.path_c23), n_frames(row.path_c40))
    k = frames_per_video(row)
    idxs = np.unique(np.linspace(0, max(n - 1, 0), k).round().astype(int))
    f23, f40 = read_frames(row.path_c23, idxs), read_frames(row.path_c40, idxs)
    recs, last_box = [], None
    for i in idxs:
        if i not in f23 or i not in f40:
            continue
        img23, img40 = f23[i], f40[i]
        h, w = img23.shape[:2]
        box = detect_box(img23); status = "mtcnn"
        if box is None and last_box is not None:
            box, status = last_box, "anterior"
        if box is None:
            s = min(h, w) * 0.6; box = np.array([w / 2 - s / 2, h / 2 - s / 2, w / 2 + s / 2, h / 2 + s / 2]); status = "central"
        last_box = box if status == "mtcnn" else last_box
        x1, y1, x2, y2 = square_box(box, h, w, CFG.FACE_SCALE)
        for q, img in (("c23", img23), ("c40", img40)):
            crop = cv2.resize(img[y1:y2, x1:x2], (CFG.CROP_SAVE_SIZE, CFG.CROP_SAVE_SIZE), interpolation=cv2.INTER_AREA)
            p = WORK / "crops" / q / row.method / row.video_id / f"{i:04d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        recs.append(dict(uid=row.uid, frame=int(i), face_status=status, box=(x1, y1, x2, y2),
                         crop_c23=str(WORK / "crops/c23" / row.method / row.video_id / f"{i:04d}.png"),
                         crop_c40=str(WORK / "crops/c40" / row.method / row.video_id / f"{i:04d}.png")))
    return recs

FRAMES_CSV = WORK / "frames.csv"
if FRAMES_CSV.exists():
    frames = pd.read_csv(FRAMES_CSV)
else:
    recs = []
    for row in tqdm(videos.itertuples(), total=len(videos), desc="Extraient cares"):
        recs += extract_video(row)
    frames = pd.DataFrame(recs).merge(videos[["uid", "video_id", "label", "method", "group", "split"]], on="uid")
    frames.to_csv(FRAMES_CSV, index=False)
print(f"Fotogrames aparellats: {len(frames)}")
print(frames.face_status.value_counts(normalize=True).round(3))

# %% [markdown]
# ## 3. Anàlisi exploratòria
# ### 3.1 Distribució de classes per conjunt (vídeos i fotogrames)

# %%
vid_tab = videos.pivot_table(index="split", columns="method", values="uid", aggfunc="count", fill_value=0)
frm_tab = frames.pivot_table(index="split", columns="label", values="uid", aggfunc="count", fill_value=0)
frm_tab.columns = ["Reals", "Manipulats"]
vid_tab = vid_tab.reindex(["train", "val", "test"]); frm_tab = frm_tab.reindex(["train", "val", "test"])
display_tab = vid_tab.join(frm_tab.add_prefix("Fotogrames "))
display_tab.to_csv(TAB / "distribucio_dades.csv")
to_tex(display_tab, "distribucio_dades", "Distribució de vídeos per mètode i de fotogrames per classe.", "tab:distribucio", fmt="%.0f")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
vid_tab.plot.bar(stacked=True, ax=ax[0], colormap="tab20c", rot=0); ax[0].set_title("Vídeos per mètode")
ax[0].set_xlabel("Conjunt"); ax[0].set_ylabel("Nombre de vídeos")
frm_tab.plot.bar(ax=ax[1], color=["#4C78A8", "#E45756"], rot=0); ax[1].set_title("Fotogrames per classe")
ax[1].set_xlabel("Conjunt"); ax[1].set_ylabel("Nombre de fotogrames")
savefig(fig, "fig_distribucio_dades"); display_tab

# %% [markdown]
# ### 3.2 Quantificació de la degradació c23 → c40
# PSNR i SSIM entre retalls aparellats, i proporció d'energia espectral d'alta freqüència (FFT 2D, radi > 0,25 del màxim),
# que permet comprovar empíricament que c40 elimina informació d'alta freqüència (secció 2.8).

# %%
def ssim_gray(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64); C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a, (11, 11), 1.5), cv2.GaussianBlur(b, (11, 11), 1.5)
    s_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a ** 2; s_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b ** 2
    s_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + C1) * (2 * s_ab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (s_a + s_b + C2))).mean())

def hf_ratio(g, r0=0.25):
    F = np.abs(np.fft.fftshift(np.fft.fft2(g.astype(np.float64)))) ** 2
    h, w = g.shape; yy, xx = np.mgrid[:h, :w]; r = np.hypot((yy - h / 2) / (h / 2), (xx - w / 2) / (w / 2))
    return float(F[r > r0].sum() / F.sum())

sample = frames[frames.split == "test"].sample(frac=1, random_state=CFG.SEED).groupby("method").head(200)
qrows = []
for r in tqdm(sample.itertuples(), total=len(sample), desc="Qualitat"):
    a = cv2.imread(r.crop_c23, cv2.IMREAD_GRAYSCALE); b = cv2.imread(r.crop_c40, cv2.IMREAD_GRAYSCALE)
    qrows.append(dict(method=r.method, psnr=cv2.PSNR(a, b), ssim=ssim_gray(a, b), hf_c23=hf_ratio(a), hf_c40=hf_ratio(b)))
quality = pd.DataFrame(qrows)
qsum = quality.groupby("method").agg(PSNR=("psnr", "mean"), SSIM=("ssim", "mean"),
                                     HF_c23=("hf_c23", "mean"), HF_c40=("hf_c40", "mean")).round(4)
qsum.to_csv(TAB / "degradacio_c23_c40.csv")
to_tex(qsum.rename(columns={"HF_c23": "HF c23", "HF_c40": "HF c40"}), "degradacio_c23_c40",
       "Degradació mesurada entre retalls aparellats c23 i c40 (mitjanes per mètode).", "tab:degradacio", fmt="%.4f")
fig, ax = plt.subplots(figsize=(6, 3.4))
qm = quality.melt(id_vars="method", value_vars=["hf_c23", "hf_c40"], var_name="Qualitat", value_name="HF")
qm["Qualitat"] = qm["Qualitat"].str.replace("hf_", "")
sns.boxplot(data=qm, x="method", y="HF", hue="Qualitat", ax=ax, palette=["#4C78A8", "#F58518"])
ax.set_xlabel("Mètode"); ax.set_ylabel("Proporció d'energia d'alta freqüència"); ax.set_title("Energia d'alta freqüència per qualitat")
savefig(fig, "fig_alta_frequencia"); qsum

# %% [markdown]
# ### 3.3 Exemples visuals de retalls aparellats c23 / c40

# %%
ex = frames[frames.split == "test"].groupby("method").head(1)
fig, axs = plt.subplots(2, len(ex), figsize=(2.2 * len(ex), 4.6))
for j, r in enumerate(ex.itertuples()):
    for i, q in enumerate(("c23", "c40")):
        axs[i, j].imshow(cv2.cvtColor(cv2.imread(getattr(r, f"crop_{q}")), cv2.COLOR_BGR2RGB)); axs[i, j].axis("off")
        axs[i, j].set_title(f"{r.method}\n{q}" if i == 0 else q, fontsize=9)
savefig(fig, "fig_exemples_c23_c40")

# %% [markdown]
# ## 4. Validació creuada agrupada i estratificada
# Es fusionen `train` i `val` oficials (860 vídeos originals) i s'apliquen **k = 5 particions** amb `StratifiedGroupKFold`:
# - **agrupació** per parella (`group`) → cap identitat apareix a entrenament i validació alhora;
# - **estratificació** per etiqueta a nivell de vídeo.
#
# El conjunt `test` oficial (140 originals + 560 manipulats) no s'utilitza fins a l'avaluació final.

# %%
dev_videos = videos[videos.split.isin(["train", "val"])].reset_index(drop=True)
sgkf = StratifiedGroupKFold(n_splits=CFG.K_FOLDS, shuffle=True, random_state=CFG.SEED)
dev_videos["fold"] = -1
for k, (_, va) in enumerate(sgkf.split(dev_videos, dev_videos.label, dev_videos.group)):
    dev_videos.loc[va, "fold"] = k
assert dev_videos.groupby("group").fold.nunique().max() == 1, "Fuita: un grup apareix en més d'un fold"
frames = frames.merge(dev_videos[["uid", "fold"]], on="uid", how="left")
frames["fold"] = frames["fold"].fillna(-1).astype(int)
fold_tab = dev_videos.pivot_table(index="fold", columns="label", values="uid", aggfunc="count")
fold_tab.columns = ["Vídeos reals", "Vídeos manipulats"]; fold_tab.to_csv(TAB / "folds.csv"); fold_tab

# %% [markdown]
# ## 5. Entrenament (fine-tuning)
# - Models preentrenats d'ImageNet (`timm`); capa final substituïda per una sortida logit (classe positiva = manipulat).
# - Pèrdua `BCEWithLogitsLoss`; el balanceig s'aconsegueix extraient 4× més fotogrames per vídeo real; `pos_weight` corregeix
#   el desequilibri residual.
# - AdamW, *weight decay* 0,05, *warm-up* lineal d'1 època i decaïment cosinus; precisió mixta en GPU.
# - Regularització: dropout 0,2 al cap, augmentació lleu (volteig horitzontal, retall aleatori 85–100 %, variació de brillantor/contrast),
#   *early stopping* sobre la ROC-AUC de validació (paciència 3).
# - **No s'aplica augmentació de compressió**: l'objectiu de H3 és mesurar l'efecte de c40 en un model que no l'ha vist.

# %%
class FaceDataset(Dataset):
    def __init__(self, df, quality, img_size, mean, std, train):
        self.paths = df[f"crop_{quality}"].tolist(); self.y = df.label.astype(np.float32).tolist()
        self.size, self.train = img_size, train
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        if self.train:
            h, w = img.shape[:2]; s = random.uniform(0.85, 1.0); ch, cw = int(h * s), int(w * s)
            y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw); img = img[y0:y0 + ch, x0:x0 + cw]
            if random.random() < 0.5:
                img = img[:, ::-1]
            alpha, beta = random.uniform(0.9, 1.1), random.uniform(-10, 10)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        img = cv2.resize(np.ascontiguousarray(img), (self.size, self.size), interpolation=cv2.INTER_AREA)
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(x.transpose(2, 0, 1)), torch.tensor(self.y[i])

def build_model(spec):
    m = timm.create_model(spec["timm_name"], pretrained=True, num_classes=1, drop_rate=CFG.DROP_RATE)
    cfg = timm.data.resolve_model_data_config(m)
    return m, cfg["mean"], cfg["std"]

@torch.no_grad()
def predict(model, loader):
    model.eval(); out = []
    for x, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            out.append(torch.sigmoid(model(x.to(DEVICE)).float().squeeze(1)).cpu().numpy())
    return np.concatenate(out)

def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))

def train_fold(name, spec, fold):
    ck = OUT / "checkpoints" / f"{name.replace('/', '-')}_fold{fold}.pt"
    hist_path = OUT / "checkpoints" / f"{name.replace('/', '-')}_fold{fold}_history.csv"
    model, mean, std = build_model(spec); model.to(DEVICE)
    tr = frames[(frames.fold >= 0) & (frames.fold != fold)]; va = frames[frames.fold == fold]
    if ck.exists():                                    # reprendre si ja està entrenat
        state = torch.load(ck, map_location=DEVICE); model.load_state_dict(state["model"])
        return model, state["threshold"], pd.read_csv(hist_path), (mean, std)
    g = torch.Generator(); g.manual_seed(CFG.SEED + fold)
    dl_tr = DataLoader(FaceDataset(tr, "c23", spec["img_size"], mean, std, True), batch_size=CFG.BATCH_SIZE,
                       shuffle=True, num_workers=CFG.NUM_WORKERS, pin_memory=True, drop_last=True, generator=g)
    dl_va = DataLoader(FaceDataset(va, "c23", spec["img_size"], mean, std, False), batch_size=CFG.BATCH_SIZE * 2,
                       num_workers=CFG.NUM_WORKERS)
    pos_w = torch.tensor([(tr.label == 0).sum() / max((tr.label == 1).sum(), 1)], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=CFG.WEIGHT_DECAY)
    steps = CFG.MAX_EPOCHS * len(dl_tr); warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    # torch.amp.GradScaler existeix a partir de torch 2.3; en Mac Intel (torch 2.2.2) s'usa l'API antiga
    scaler = (torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda") if hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda"))
    best, bad, hist = -1, 0, []
    for ep in range(CFG.MAX_EPOCHS):
        model.train(); t0, tot, n = time.time(), 0.0, 0
        for x, y in tqdm(dl_tr, desc=f"{name} f{fold} e{ep}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = crit(model(x).squeeze(1), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y); n += len(y)
        p = predict(model, dl_va); auc = roc_auc_score(va.label, p)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6),
                                                         torch.tensor(va.label.values, dtype=torch.float32)))
        hist.append(dict(epoch=ep, train_loss=tot / n, val_loss=vloss, val_auc=auc, secs=time.time() - t0))
        print(f"  {name} fold {fold} · època {ep} · loss {tot / n:.4f} · val AUC {auc:.4f} · {time.time() - t0:.0f}s")
        if auc > best:
            best, bad = auc, 0
            torch.save({"model": model.state_dict(), "threshold": youden_threshold(va.label, p), "epoch": ep, "val_auc": auc}, ck)
        else:
            bad += 1
            if bad >= CFG.PATIENCE:
                break
    pd.DataFrame(hist).to_csv(hist_path, index=False)
    state = torch.load(ck, map_location=DEVICE); model.load_state_dict(state["model"])
    return model, state["threshold"], pd.DataFrame(hist), (mean, std)

# %% [markdown]
# ## 6. Entrenament per fold i predicció a test (c23 i c40)
# Cada model de fold prediu **els mateixos fotogrames de test** en c23 i en c40. La predicció final del model és la mitjana de
# les probabilitats dels k models de fold (ensemble de validació creuada); també es conserven les prediccions individuals per
# estimar la variabilitat entre folds.

# %%
test = frames[frames.split == "test"].reset_index(drop=True)
preds, thresholds, histories = [], {}, []
for name, spec in CFG.MODELS.items():
    for fold in range(CFG.K_FOLDS):
        pf = OUT / "predictions" / f"{name.replace('/', '-')}_fold{fold}.csv"
        model, thr, hist, (mean, std) = train_fold(name, spec, fold)
        thresholds[(name, fold)] = thr; histories.append(hist.assign(model=name, fold=fold))
        if pf.exists():
            preds.append(pd.read_csv(pf)); continue
        part = []
        for q in CFG.QUALITIES:
            dl = DataLoader(FaceDataset(test, q, spec["img_size"], mean, std, False), batch_size=CFG.BATCH_SIZE * 2,
                            num_workers=CFG.NUM_WORKERS)
            part.append(test[["uid", "frame", "label", "method", "group"]].assign(model=name, fold=fold, quality=q,
                                                                                    prob=predict(model, dl), thr=thr))
        part = pd.concat(part); part.to_csv(pf, index=False); preds.append(part)
        del model; torch.cuda.empty_cache() if DEVICE == "cuda" else None
preds = pd.concat(preds, ignore_index=True)
histories = pd.concat(histories, ignore_index=True); histories.to_csv(TAB / "historial_entrenament.csv", index=False)

# ensemble: mitjana de probabilitats i de llindars entre folds
ens = preds.groupby(["model", "quality", "uid", "frame", "label", "method", "group"], as_index=False).agg(prob=("prob", "mean"), thr=("thr", "mean"))
ens.to_csv(OUT / "predictions" / "ensemble_frames.csv", index=False)
vid = ens.groupby(["model", "quality", "uid", "label", "method", "group"], as_index=False).agg(prob=("prob", "mean"), thr=("thr", "first"))
print(ens.groupby(["model", "quality"]).size())

# %% [markdown]
# ### 6.1 Corbes d'aprenentatge

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for (m, f), h in histories.groupby(["model", "fold"]):
    c = "#4C78A8" if m == "Xception" else "#E45756"
    axs[0].plot(h.epoch, h.train_loss, color=c, alpha=.5, label=m if f == 0 else None)
    axs[0].plot(h.epoch, h.val_loss, color=c, ls="--", alpha=.5)
    axs[1].plot(h.epoch, h.val_auc, color=c, alpha=.7, label=m if f == 0 else None)
axs[0].set_title("Pèrdua (contínua: entrenament; discontínua: validació)"); axs[0].set_xlabel("Època"); axs[0].set_ylabel("BCE")
axs[1].set_title("ROC-AUC de validació (c23) per fold"); axs[1].set_xlabel("Època"); axs[1].set_ylabel("ROC-AUC")
for a in axs:
    a.legend(); a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
savefig(fig, "fig_corbes_aprenentatge")

# %% [markdown]
# ## 7. Mètriques
# - **Nivell de fotograma** (unitat principal, coherent amb el disseny) i **nivell de vídeo** (mitjana de probabilitats dels fotogrames).
# - Llindar de decisió: llindar de Youden calculat a validació c23 de cada fold (mitjana entre folds per a l'ensemble),
#   **aplicat sense canvis a c40**, com passaria en un desplegament real.
# - Variabilitat: mitjana ± desviació estàndard dels k models de fold.

# %%
def metrics(y, p, thr):
    yhat = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(AUC=roc_auc_score(y, p), Accuracy=accuracy_score(y, yhat), BalAcc=balanced_accuracy_score(y, yhat),
                Precision=precision_score(y, yhat, zero_division=0), Recall=recall_score(y, yhat, zero_division=0),
                F1=f1_score(y, yhat, zero_division=0), FPR=fp / max(fp + tn, 1), FNR=fn / max(fn + tp, 1),
                TP=tp, FP=fp, TN=tn, FN=fn)

rows = []
for level, df in (("fotograma", ens), ("vídeo", vid)):
    for (m, q), d in df.groupby(["model", "quality"]):
        rows.append(dict(level=level, model=m, quality=q, **metrics(d.label.values, d.prob.values, d.thr.iloc[0])))
main = pd.DataFrame(rows)
fold_rows = []
for (m, q, f), d in preds.groupby(["model", "quality", "fold"]):
    fold_rows.append(dict(model=m, quality=q, fold=f, **metrics(d.label.values, d.prob.values, d.thr.iloc[0])))
per_fold = pd.DataFrame(fold_rows)
fold_summary = per_fold.groupby(["model", "quality"])[["AUC", "Accuracy", "Precision", "Recall", "F1"]].agg(["mean", "std"])
main.to_csv(TAB / "metriques_principals.csv", index=False); per_fold.to_csv(TAB / "metriques_per_fold.csv", index=False)
cols = ["AUC", "Accuracy", "BalAcc", "Precision", "Recall", "F1", "FPR", "FNR"]
for level in ("fotograma", "vídeo"):
    t = main[main.level == level].set_index(["model", "quality"])[cols].rename_axis(["Model", "Qualitat"])
    tag = "video" if level == "vídeo" else "fotograma"
    to_tex(t, f"metriques_{tag}", f"Mètriques a test (nivell de {level}, ensemble de {CFG.K_FOLDS} folds).", f"tab:metriques_{tag}")
fold_summary.round(4).to_csv(TAB / "metriques_folds_resum.csv")
main.round(4)

# %% [markdown]
# ## 8. Proves d'hipòtesis (bootstrap per clústers de vídeo)
# Els fotogrames d'un mateix vídeo no són independents. Per això els intervals de confiança (IC 95 %) s'obtenen amb
# **bootstrap per clústers**: es remostregen **vídeos** (estratificant per classe) i s'hi inclouen tots els seus fotogrames.
# Les comparacions són **aparellades** (mateixos vídeos remostrejats per als dos models o per a les dues qualitats).
# - H1: IC unilateral 95 % de l'AUC amb límit inferior > 0,5.
# - H2: IC bilateral 95 % de ΔAUC = AUC(Xception) − AUC(ViT) que no inclogui 0.
# - H3: IC unilateral 95 % de ΔAUC = AUC(c23) − AUC(c40) amb límit inferior > 0.
# Els p-valors bootstrap es corregeixen per comparacions múltiples amb Holm–Bonferroni (5 contrastos).

# %%
def boot_indices(df_ref, n_boot, seed):
    rng = np.random.default_rng(seed)
    vids = df_ref.drop_duplicates("uid")[["uid", "label"]]
    by_cls = [vids.uid[vids.label == c].values for c in (0, 1)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(v, len(v), replace=True) for v in by_cls])

def auc_on(df, sample_uids):
    idx = df.groupby("uid").indices; rows = np.concatenate([idx[u] for u in sample_uids])
    d = df.iloc[rows]; return roc_auc_score(d.label.values, d.prob.values)

def get(m, q):
    return ens[(ens.model == m) & (ens.quality == q)].sort_values(["uid", "frame"]).reset_index(drop=True)

M = list(CFG.MODELS); ref = get(M[0], "c23")
cache = {(m, q): get(m, q) for m in M for q in CFG.QUALITIES}
boots = {k: np.empty(CFG.N_BOOT) for k in cache}
for b, s in enumerate(tqdm(boot_indices(ref, CFG.N_BOOT, CFG.SEED), total=CFG.N_BOOT, desc="Bootstrap")):
    for k, d in cache.items():
        boots[k][b] = auc_on(d, s)
point = {k: roc_auc_score(d.label, d.prob) for k, d in cache.items()}
pd.DataFrame([dict(model=m, quality=q, AUC=point[(m, q)], ic_inf=np.quantile(boots[(m, q)], .025),
                   ic_sup=np.quantile(boots[(m, q)], .975), ic_inf_unilateral=np.quantile(boots[(m, q)], .05))
              for (m, q) in cache]).to_csv(TAB / "auc_ic95.csv", index=False)

def ci(x, two_sided=True):
    a = CFG.ALPHA
    return (np.quantile(x, a / 2), np.quantile(x, 1 - a / 2)) if two_sided else (np.quantile(x, a), np.inf)

tests = []
for m in M:
    x = boots[(m, "c23")]; p = (np.sum(x <= 0.5) + 1) / (len(x) + 1)
    tests.append(dict(hipotesi="H1", contrast=f"AUC {m} (c23) > 0,5", estimacio=point[(m, "c23")],
                      ic_inf=ci(x, False)[0], ic_sup=np.nan, p_boot=p))
d = boots[(M[0], "c23")] - boots[(M[1], "c23")]
p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (len(d) + 1), (np.sum(d >= 0) + 1) / (len(d) + 1)))
tests.append(dict(hipotesi="H2", contrast=f"AUC {M[0]} - AUC {M[1]} (c23) diferent de 0",
                  estimacio=point[(M[0], "c23")] - point[(M[1], "c23")], ic_inf=ci(d)[0], ic_sup=ci(d)[1], p_boot=p))
for m in M:
    d = boots[(m, "c23")] - boots[(m, "c40")]; p = (np.sum(d <= 0) + 1) / (len(d) + 1)
    tests.append(dict(hipotesi="H3", contrast=f"AUC {m}: c23 - c40 > 0", estimacio=point[(m, "c23")] - point[(m, "c40")],
                      ic_inf=ci(d, False)[0], ic_sup=np.nan, p_boot=p))
tests = pd.DataFrame(tests)
order = np.argsort(tests.p_boot.values); adj = np.empty(len(tests)); running = 0
for rank, i in enumerate(order):
    running = max(running, min(1, (len(tests) - rank) * tests.p_boot.values[i])); adj[i] = running
tests["p_holm"] = adj; tests["suportada"] = tests.p_holm < CFG.ALPHA
tests.to_csv(TAB / "proves_hipotesis.csv", index=False)
to_tex(tests.rename(columns={"hipotesi": "Hipòtesi", "contrast": "Contrast", "estimacio": "Estimació", "ic_inf": "IC inf.",
                             "ic_sup": "IC sup.", "p_boot": "p (boot.)", "p_holm": "p (Holm)", "suportada": "Suport"}),
       "proves_hipotesis", f"Contrast d'hipòtesis amb bootstrap per clústers de vídeo (B = {CFG.N_BOOT}).", "tab:hipotesis",
       index=False, fmt="%.4f")
tests.round(4)

# %% [markdown]
# ### 8.1 Figures principals: ROC i AUC amb IC 95 %

# %%
fig, axs = plt.subplots(1, len(M), figsize=(5 * len(M), 4.2))
for a, m in zip(np.atleast_1d(axs), M):
    for q, c in zip(CFG.QUALITIES, ["#4C78A8", "#F58518"]):
        d = cache[(m, q)]; fpr, tpr, _ = roc_curve(d.label, d.prob)
        a.plot(fpr, tpr, color=c, label=f"{q} (AUC = {point[(m, q)]:.3f})")
    a.plot([0, 1], [0, 1], "k:", lw=1); a.set_title(f"Corba ROC · {m}")
    a.set_xlabel("Taxa de falsos positius (FPR)"); a.set_ylabel("Taxa de veritables positius (TPR)"); a.legend(loc="lower right")
savefig(fig, "fig_roc_c23_c40")

fig, ax = plt.subplots(figsize=(6, 3.6)); w = 0.35
for i, q in enumerate(CFG.QUALITIES):
    v = [point[(m, q)] for m in M]; lo = [v[j] - np.quantile(boots[(m, q)], .025) for j, m in enumerate(M)]
    hi = [np.quantile(boots[(m, q)], .975) - v[j] for j, m in enumerate(M)]
    ax.bar(np.arange(len(M)) + (i - .5) * w, v, w, yerr=[lo, hi], capsize=4, label=q, color=["#4C78A8", "#F58518"][i])
ax.set_xticks(range(len(M))); ax.set_xticklabels(M); ax.set_ylim(0.4, 1.0); ax.axhline(.5, color="k", ls=":", lw=1)
ax.set_xlabel("Model"); ax.set_ylabel("ROC-AUC (fotograma)"); ax.set_title("ROC-AUC a test amb IC 95 % (bootstrap)"); ax.legend(title="Qualitat")
savefig(fig, "fig_auc_ic95")

# %% [markdown]
# ## 9. Anàlisi d'errors (PE1)
# ### 9.1 Matrius de confusió

# %%
fig, axs = plt.subplots(len(M), len(CFG.QUALITIES), figsize=(4.2 * len(CFG.QUALITIES), 3.6 * len(M)))
for i, m in enumerate(M):
    for j, q in enumerate(CFG.QUALITIES):
        d = cache[(m, q)]; cm = confusion_matrix(d.label, (d.prob >= d.thr).astype(int), labels=[0, 1])
        cmn = cm / cm.sum(1, keepdims=True)
        sns.heatmap(cmn, annot=np.array([[f"{cmn[r, c]:.2f}\n({cm[r, c]})" for c in range(2)] for r in range(2)]), fmt="",
                    cmap="Blues", vmin=0, vmax=1, cbar=False, ax=axs[i, j], xticklabels=["Real", "Manipulat"], yticklabels=["Real", "Manipulat"])
        axs[i, j].set_title(f"{m} · {q}"); axs[i, j].set_xlabel("Predicció"); axs[i, j].set_ylabel("Classe real")
savefig(fig, "fig_matrius_confusio")

# %% [markdown]
# ### 9.2 Errors per mètode de manipulació
# Per als vídeos manipulats es mostra la **taxa de falsos negatius** (FNR) per mètode; per als reals, la **taxa de falsos positius** (FPR).

# %%
err = ens.assign(pred=(ens.prob >= ens.thr).astype(int))
err["error"] = (err.pred != err.label).astype(int)
by_m = err.groupby(["model", "quality", "method"]).error.mean().unstack("method")
by_m = by_m[["Original"] + [m for m in CFG.METHODS]]
by_m.to_csv(TAB / "errors_per_metode.csv")
to_tex(by_m, "errors_per_metode", "Taxa d'error per mètode (Original = FPR; mètodes de manipulació = FNR).", "tab:errors_metode")
fig, ax = plt.subplots(figsize=(7.5, 3.2))
sns.heatmap(by_m, annot=True, fmt=".2f", cmap="Reds", vmin=0, vmax=max(0.5, float(by_m.values.max())), ax=ax,
            cbar_kws={"label": "Taxa d'error"})
ax.set_xlabel("Mètode (Original: FPR · resta: FNR)"); ax.set_ylabel("Model · qualitat"); ax.set_title("Errors per mètode, model i qualitat")
savefig(fig, "fig_errors_per_metode")

auc_m = []
for (m, q), d in ens.groupby(["model", "quality"]):
    for meth in CFG.METHODS:
        s = d[d.method.isin(["Original", meth])]; auc_m.append(dict(model=m, quality=q, method=meth, AUC=roc_auc_score(s.label, s.prob)))
auc_m = pd.DataFrame(auc_m).pivot_table(index=["model", "quality"], columns="method", values="AUC")
auc_m.to_csv(TAB / "auc_per_metode.csv")
to_tex(auc_m, "auc_per_metode", "ROC-AUC per mètode de manipulació (originals contra cada mètode).", "tab:auc_metode")
auc_m.round(3)

# %% [markdown]
# ### 9.3 Distribució de probabilitats i exemples d'errors

# %%
fig, axs = plt.subplots(len(M), len(CFG.QUALITIES), figsize=(4.6 * len(CFG.QUALITIES), 3.0 * len(M)), sharex=True)
for i, m in enumerate(M):
    for j, q in enumerate(CFG.QUALITIES):
        d = cache[(m, q)]; a = axs[i, j]
        a.hist(d.prob[d.label == 0], bins=30, alpha=.6, density=True, label="Real", color="#4C78A8")
        a.hist(d.prob[d.label == 1], bins=30, alpha=.6, density=True, label="Manipulat", color="#E45756")
        a.axvline(d.thr.iloc[0], color="k", ls="--", lw=1); a.set_title(f"{m} · {q}")
        a.set_xlabel("Probabilitat predita de manipulació"); a.set_ylabel("Densitat"); a.legend(fontsize=8)
savefig(fig, "fig_distribucio_probabilitats")

def error_grid(m, q, kind, n=6):
    d = cache[(m, q)]
    sel = d[(d.label == 0) & (d.prob >= d.thr)].nlargest(n, "prob") if kind == "FP" else \
          d[(d.label == 1) & (d.prob < d.thr)].nsmallest(n, "prob")
    sel = sel.merge(frames[["uid", "frame", f"crop_{q}"]], on=["uid", "frame"])
    if sel.empty:
        return
    fig, axs = plt.subplots(1, len(sel), figsize=(2 * len(sel), 2.5))
    for a, r in zip(np.atleast_1d(axs), sel.itertuples()):
        a.imshow(cv2.cvtColor(cv2.imread(getattr(r, f"crop_{q}")), cv2.COLOR_BGR2RGB)); a.axis("off")
        a.set_title(f"{r.method}\np = {r.prob:.2f}", fontsize=8)
    fig.suptitle(f"{'Falsos positius' if kind == 'FP' else 'Falsos negatius'} amb més confiança · {m} · {q}", fontsize=10)
    savefig(fig, f"fig_exemples_{kind}_{m.replace('/', '-')}_{q}")

for m in M:
    for q in CFG.QUALITIES:
        for kind in ("FP", "FN"):
            error_grid(m, q, kind)

# %% [markdown]
# ## 10. Anàlisi de biaix (opcional)
# FaceForensics++ no inclou metadades demogràfiques. Si es disposa d'anotacions externes (p. ex. les publicades per treballs
# d'equitat en detecció de deepfakes) en un CSV `video_id,gender,race` per als vídeos **originals**, es calcula l'F1 per grup
# i ΔF1 = max − min. Els vídeos manipulats hereten l'atribut del vídeo objectiu (primer identificador de `t_s`).
# Els grups amb menys de 30 vídeos s'exclouen per manca de potència.

# %%
if CFG.DEMOGRAPHICS_CSV and Path(CFG.DEMOGRAPHICS_CSV).exists():
    demo = pd.read_csv(CFG.DEMOGRAPHICS_CSV, dtype={"video_id": str})
    v = vid.copy(); v["target"] = v.uid.str.split("/").str[1].str.split("_").str[0]
    v = v.merge(demo.rename(columns={"video_id": "target"}), on="target", how="left")
    out = []
    for attr in [c for c in ("gender", "race") if c in v]:
        for (m, q, g), d in v.groupby(["model", "quality", attr]):
            if d.uid.nunique() >= 30:
                out.append(dict(model=m, quality=q, attribute=attr, group=g, n=d.uid.nunique(),
                                F1=f1_score(d.label, d.prob >= d.thr, zero_division=0)))
    fair = pd.DataFrame(out); fair.to_csv(TAB / "biaix_f1_grups.csv", index=False)
    delta = fair.groupby(["model", "quality", "attribute"]).F1.agg(lambda s: s.max() - s.min()).rename("ΔF1")
    delta.to_csv(TAB / "biaix_deltaF1.csv"); display(delta)
else:
    print("Sense anotacions demogràfiques: l'anàlisi de biaix es documenta com a limitació.")

# %% [markdown]
# ## 11. Resum i exportació
# Totes les taules (`results/tables/*.tex`) es poden incloure directament a la memòria amb `\input{}` i les figures
# (`results/figures/*.pdf`) amb `\includegraphics{}`.

# %%
summary = {"n_videos": int(len(videos)), "n_frames": int(len(frames)),
           "face_detection": frames.face_status.value_counts(normalize=True).round(4).to_dict(),
           "c40_source": videos.c40_source.value_counts().to_dict(),
           "auc": {f"{m}|{q}": round(float(v), 4) for (m, q), v in point.items()},
           "tests": tests[["hipotesi", "contrast", "estimacio", "p_holm", "suportada"]].to_dict("records"),
           "dry_run": CFG.DRY_RUN}
json.dump(summary, open(OUT / "summary.json", "w"), indent=2, ensure_ascii=False, default=str)
print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
