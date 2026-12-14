# Detecció de deepfakes sota compressió: Xception vs ViT-B/16

Codi del Treball Final de Màster *Detecció i mitigació de deepfakes en ciberseguretat* (Màster en Ciència de Dades, UOC), d'Anna Angulo.

El notebook compara una xarxa convolucional (Xception) i un transformer visual (ViT-B/16) en la detecció de vídeos manipulats de FaceForensics++, i mesura com afecta la compressió H.264 al rendiment (qualitat c23 enfront de c40).

## Contingut

| Fitxer | Descripció |
|---|---|
| `TFM_deepfakes_experiments.ipynb` | Notebook principal (preprocessament, entrenament, avaluació, estadística i figures) |
| `TFM_deepfakes_experiments.py` | El mateix notebook en format text (jupytext), útil per revisar canvis |
| `TFM_deepfakes_pilot_executat.ipynb` | Execució pilot amb les sortides reals (Mac Intel Core i7, només CPU) |
| `download_ffpp.py` | Descarrega només els vídeos de FaceForensics++ que fa servir cada configuració |
| `results_pilot/` | Taules (CSV i LaTeX), figures, configuració i resum de l'execució pilot |
| `requirements*.txt` | Dependències |

Les dades, els retalls de cares, els pesos dels models i les prediccions per fotograma no s'inclouen (vegeu "Dades").

## Instal·lació

Cal Python 3.10–3.12 (3.13 també funciona fora de Mac Intel).

```bash
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # Mac amb Intel: pip install -r requirements-mac-intel.txt
pip install --no-deps facenet-pytorch  # MTCNN, sense canviar la versió de torch
jupyter notebook
```

En un Mac amb processador Intel, PyTorch 2.2.2 és l'última versió disponible. El notebook s'ha provat de principi a fi amb Python 3.12 i PyTorch 2.2.2.

## Dades

S'utilitza [FaceForensics++](https://github.com/ondyari/FaceForensics). Cal sol·licitar-ne l'accés als autors i acceptar-ne els termes d'ús, que no permeten redistribuir les dades. Per això la carpeta `ffpp/` és a `.gitignore`.

Un cop acceptats els termes, els autors envien per correu l'enllaç al seu script oficial de descàrrega. L'adreça del servidor que hi apareix no es publica en aquest repositori: cal passar-la a `download_ffpp.py` amb `--base-url`, amb la variable d'entorn `FFPP_BASE_URL` o desant-la en un fitxer local `.ffpp_url` (exclòs de Git).

```bash
python download_ffpp.py --preset pilot --base-url <URL>   # ~1.200 vídeos, ~1,3 GB
python download_ffpp.py --preset mitja --base-url <URL>   # ~4.400 vídeos, ~5 GB
```

L'script fa servir les particions oficials i la mateixa selecció aleatòria (llavor 42) que el notebook. Si s'interromp, es pot tornar a executar i continua on era.

## Configuracions

Es trien a la primera cel·la de codi (`Config`):

| Configuració | Parelles (train/val/test) | Fotogrames | Folds | Èpoques | Ús |
|---|---|---|---|---|---|
| `DRY_RUN = True` | dades sintètiques | 4 | 2 | 1 | Comprovar que el codi s'executa (uns minuts) |
| `PILOT = True` | 32 / 8 / 20 | 8 | 2 | 3 | Resultats preliminars en CPU |
| `MITJA = True` | 120 / 30 / 70 (test complet) | 8 | 3 | 3 | Execució intermèdia en un portàtil |
| per defecte | 360 / 70 / 70 | 16 | 5 | 10 | Configuració completa (GPU) |

Cada fold desa un punt de control: si l'execució s'atura, en tornar-la a llançar es reprèn des de l'últim fold acabat.

## Resultats del pilot

ROC-AUC a nivell de fotograma (IC 95 % per bootstrap per clústers):

| Model | c23 | c40 |
|---|---|---|
| Xception | 0,776 [0,719–0,830] | 0,614 [0,549–0,683] |
| ViT-B/16 | 0,745 [0,688–0,801] | 0,663 [0,593–0,733] |

Són resultats d'un pilot amb un subconjunt reduït i s'han d'interpretar com a preliminars. El detall és a `results_pilot/`.

## Referència del dataset

Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J. i Nießner, M. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV. https://arxiv.org/abs/1901.08971
