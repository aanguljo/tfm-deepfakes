# Detecció de deepfakes sota compressió: Xception vs ViT-B/16

Codi del Treball Final de Màster *Detecció i mitigació de deepfakes en ciberseguretat* (Màster en Ciència de Dades, UOC), d'Anna Angulo.

El notebook compara una xarxa convolucional (Xception) i un transformer visual (ViT-B/16) en la detecció de vídeos manipulats de FaceForensics++, i mesura com afecta la compressió H.264 al rendiment (qualitat c23 enfront de c40).

## Contingut

| Fitxer | Descripció |
|---|---|
| `TFM_deepfakes_experiments.ipynb` | Notebook principal (preprocessament, entrenament, avaluació, estadística i figures) |
| `TFM_deepfakes_experiments.py` | El mateix notebook en format text (jupytext), útil per revisar canvis |
| `TFM_deepfakes_mitja_executat.ipynb` | Execució de referència (configuració intermèdia) amb les sortides reals (Mac Intel Core i7, només CPU, unes 14 h) |
| `TFM_deepfakes_pilot_executat.ipynb` | Execució pilot amb les sortides reals (prova de viabilitat) |
| `download_ffpp.py` | Descarrega només els vídeos de FaceForensics++ que fa servir cada configuració |
| `analisi_complementaria.py` | Recalcula, a partir de les prediccions desades pel notebook, el contrast exploratori i el bootstrap per parelles (sense tornar a entrenar) |
| `results_mitja/` | Taules (CSV i LaTeX), figures, configuració i resum de l'execució de referència |
| `results_pilot/` | El mateix per a l'execució pilot |
| `requirements*.txt` | Dependències |

Les dades, les figures amb retalls de cares, els pesos dels models i les prediccions per fotograma no s'inclouen (vegeu "Dades").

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
python download_ffpp.py --preset pilot --base-url <URL>   # ~1.200 fitxers (600 vídeos en c23 i c40), ~1,3 GB
python download_ffpp.py --preset mitja --base-url <URL>   # ~4.400 fitxers (2.200 vídeos en c23 i c40), ~5 GB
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

## Resultats

ROC-AUC a nivell de fotograma a la partició oficial de test completa (configuració `MITJA`, 2.200 vídeos; IC 95 % per bootstrap per clústers de vídeo):

| Model | c23 | c40 | Caiguda |
|---|---|---|---|
| Xception | 0,949 [0,937–0,960] | 0,655 [0,621–0,692] | 0,295 |
| ViT-B/16 | 0,918 [0,900–0,933] | 0,745 [0,712–0,778] | 0,173 |

A c23, Xception supera ViT-B/16 (diferència 0,032 [0,018–0,046]). Tots dos models perden rendiment a c40, però Xception en perd més, i a c40 ViT-B/16 obté una ROC-AUC més alta, tot i que el rendiment dels dos models hi és limitat. El detall és a `results_mitja/`.

Limitacions: una sola execució (llavor 42), tres èpoques, sense cerca d'hiperparàmetres i un sol dataset. Els dos models també difereixen en resolució d'entrada, preentrenament i taxa d'aprenentatge, de manera que les diferències no es poden atribuir només a l'arquitectura.

El contrast exploratori i la comprovació amb bootstrap per parelles es reprodueixen amb les prediccions per fotograma que desa el notebook en executar-lo (no es publiquen aquí perquè deriven de FaceForensics++):

```bash
python analisi_complementaria.py results_mitja/predictions/ensemble_frames.csv
```

El pilot (600 vídeos, test de 20 parelles) va donar ROC-AUC de 0,776 / 0,614 (Xception) i 0,745 / 0,663 (ViT-B/16) a c23 / c40; el detall és a `results_pilot/`.

## Referència del dataset

Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J. i Nießner, M. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV. https://arxiv.org/abs/1901.08971
