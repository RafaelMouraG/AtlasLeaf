# 🌿 AtlasLeaf

> Soybean leaf disease diagnosis with computer vision, with an **honest evaluation** of how well it generalizes to the field.

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-red.svg)](https://pytorch.org)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-green.svg)](https://onnxruntime.ai)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.59-ff4b4b.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

🇧🇷 [Leia em português](README.pt-BR.md)

## 🏆 Highlights

- **95.3% balanced accuracy on a camera never seen in training** (7 classes, 2,477 test images). With a confidence threshold calibrated on validation only, accuracy on the confident predictions reaches 96.7% while covering 97.9% of the images.
- **Domain leakage diagnosis:** an earlier model scored 98.5% on validation and failed on external photos. A linear *probe* predicted the **source of the photo** with 99% accuracy, which showed that the model had learned the camera, not the disease.
- **Honest evaluation as a rule:** splits by source and by camera, a cross-region test (USA to India) and early stopping on balanced accuracy.
- **Full, traceable pipeline:** reproducible training (CUDA, ROCm or Colab), split hashes and git revision stored with every checkpoint, ONNX export, inference with TTA and uncertainty detection, and a Streamlit web interface.

> 📌 **Status:** this repository is the portfolio version of the project, frozen at the `field7` v2.0 model.
> Further work (new field data and new classes) continues in a private product.

---

## 🎯 About

**AtlasLeaf** classifies soybean leaf diseases from a photo, to support decisions in the field. The
current model (**field7**) covers **7 field classes** with an EfficientNet-V2-S and, more importantly,
is evaluated **honestly** on images from outside its training domain.

The motivation is personal: soybeans are the main crop in western Bahia, Brazil, where the author's
family farms, and the long-term goal is a model that works on photos taken there.

### The central lesson of the project

A first version reached **98.5% on validation** and still **failed on external images**. The
investigation showed why: each disease came mostly from **a single source** (camera or region), so a
random split let the model **memorize the source signature** (camera, compression, background) instead
of the lesion. A linear *probe* on the features predicted the **source** of each photo with **99%
accuracy**.

> **Project rule:** always evaluate with a **split by source or camera** (train on one domain, test on
> another). A random split inflates the metric and misrepresents real performance in the field.

---

## 🏗️ Architecture

The project is built around two stable contracts: the **dataset** (a `manifest.json` plus immutable
`splits_*.json` files) and the **model artifact** (`model.pth`, `model.onnx` and `metadata.json`).

```mermaid
flowchart LR
    subgraph Data["📂 Data (not versioned)"]
        RAW["Public datasets<br/>ASDID · Mendeley V2"]
        BUILD["build_colab_dataset.py<br/>reads EXIF camera, resizes to 768 px"]
        MAN["manifest.json<br/>+ splits_*.json"]
        RAW --> BUILD --> MAN
    end

    subgraph Train["🧠 Training"]
        TR["train_field7.py<br/>EfficientNet-V2-S full fine-tune<br/>domain_aug · Mixup/CutMix · Focal Loss"]
        CK["model.pth<br/>config + split SHA-256 + git revision<br/>+ calibrated threshold"]
        TR --> CK
    end

    subgraph Release["📦 Artifact"]
        EX["export_model.py"]
        ONNX["model.onnx"]
        META["metadata.json<br/>classes · preprocessing · metrics"]
        EX --> ONNX
        EX --> META
    end

    subgraph Use["🌱 Use"]
        APP["Streamlit app<br/>TTA + uncertainty"]
        EVAL["evaluate_field.py<br/>your own labeled photos"]
    end

    MAN --> TR
    CK --> EX
    ONNX --> APP
    META --> APP
    ONNX --> EVAL
```

### Inference

```mermaid
flowchart LR
    P["📷 Photo"] --> R["Resize 384×384<br/>ImageNet normalization"]
    R --> M["EfficientNet-V2-S<br/>(ONNX, or PyTorch for TTA)"]
    M --> S["Softmax over 7 classes"]
    S --> T{"Top probability<br/>≥ 0.565?"}
    T -- yes --> D["Diagnosis + confidence"]
    T -- no --> U["Low confidence:<br/>suggest human review"]
```

- **No leaf cropping** (tested and discarded).
- **Confidence threshold** calibrated on validation only (`0.565`). Below it, the prediction is
  flagged as *low confidence*.
- **Test-Time Augmentation (TTA)** when the PyTorch weights are available; the app falls back to
  plain ONNX inference otherwise. The TTA pipeline also measures prediction entropy and the variance
  between augmented views to flag uncertain images.
- The output has **7 native logits** (`masked_output: false`). `output_class_ids` in the metadata maps
  each position to the historical class ID in the manifest.

---

## 🧠 Current model: `field7` (`v2.0`)

**Recipe:** EfficientNet-V2-S (ImageNet weights) · full fine-tune · `lr=1e-4` with OneCycle ·
`domain_aug` · Mixup/CutMix · Focal Loss with gamma warm-up · label smoothing 0.1 · 384×384 input ·
best checkpoint at epoch 27 of 40.

**7 field classes** (the ones with real field data in ASDID, reinforced by a second source, Mendeley V2):

| Class | Name | Scientific name |
|---|---|---|
| `healthy` | Healthy leaf | n/a |
| `asian_rust` | Asian soybean rust | *Phakopsora pachyrhizi* |
| `target_spot` | Target spot | *Corynespora cassiicola* |
| `cercospora_blight` | Cercospora leaf blight | *Cercospora kikuchii* |
| `downy_mildew` | Downy mildew | *Peronospora manshurica* |
| `potassium_deficiency` | Potassium deficiency | n/a (nutritional) |
| `frogeye_leaf_spot` | Frogeye leaf spot | *Cercospora sojina* |

### 📊 Results

**Protocol:** camera holdout. Train and validation use ASDID's Canon photos plus Mendeley V2
(5,936 + 1,040 images); the test set is ASDID's Motorola photos (2,477 images), never seen in training.
The numbers below come from [`Back/artifacts/field7/metadata.json`](Back/artifacts/field7/metadata.json).

| Metric | Value |
|---|---:|
| Balanced accuracy (unseen camera) | **95.3%** |
| Overall accuracy | 95.5% |
| Accuracy on confident predictions (threshold `0.565`) | 96.7% |
| Coverage of confident predictions | 97.9% |

| Disease | Recall | Precision | F1 | Test images |
|---|---:|---:|---:|---:|
| Potassium deficiency | 99.5% | 100.0% | 0.998 | 413 |
| Target spot | 99.1% | 99.4% | 0.992 | 326 |
| Cercospora leaf blight | 96.7% | 99.7% | 0.981 | 301 |
| Asian soybean rust | 92.0% | 98.8% | 0.953 | 275 |
| Downy mildew | 90.1% | 98.3% | 0.940 | 191 |
| Frogeye leaf spot | 90.5% | 96.1% | 0.932 | 570 |
| Healthy leaf | 99.5% | 83.0% | 0.905 | 401 |

> **Recall** = of the leaves that really have the disease, how many the model catches. **Precision** =
> when it flags the disease, how often it is right.

**Where it fails:** most errors in the confusion matrix are diseased leaves predicted as healthy
(49 frogeye leaf spot, 19 downy mildew and 10 cercospora images), plus 21 Asian rust images predicted
as frogeye leaf spot.

> 🌍 **Cross-region test (USA to India):** holding the whole Mendeley V2 out of training (295 photos
> from another country and camera), a frozen ConvNeXt-Tiny reached **84.4%** balanced accuracy. On a
> new farm (another region or cultivar) the real number may vary: validate with real photos from your
> own field using `scripts/evaluate_field.py`.

**v2.0 finding:** full fine-tuning used to do worse because of a high learning rate (`5e-4`) on a
single source. With a **low learning rate (`1e-4`), `domain_aug` and a second field source**, full
fine-tuning beat the frozen backbone by **about 20 percentage points** (from about 74.6% to **95.3%**,
and cercospora recall from 42% to **96.7%**).

---

## 🛠️ Tech stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch 2.9, torchvision (EfficientNet-V2-S, ConvNeXt-Tiny) |
| Inference | ONNX, ONNX Runtime |
| Evaluation | scikit-learn, pandas, matplotlib, seaborn |
| Interface | Streamlit |
| Hardware | Local AMD GPU with ROCm, CUDA, or Google Colab Pro |

---

## 📦 Installation

```bash
git clone https://github.com/RafaelMouraG/AtlasLeaf.git
cd AtlasLeaf
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # streamlit>=1.59 (older versions break on Python 3.14)
```

> ⚠️ **The trained weights (`model.pth` / `model.onnx`) are not distributed.** The repository only
> ships `metadata.json`. To run the interface, train the model with the commands below (the datasets
> are public, see *Datasets and credits*).

---

## 🚀 Usage

### 1. Build the dataset and the honest splits

```bash
cd Back
../.venv/bin/python scripts/build_colab_dataset.py --archive datasets/atlasleaf_unified_resized_768.tar.gz
```

Reads the verified ZIP files in `datasets/raw/`, extracts the original EXIF camera (Canon or Motorola)
**before** resizing, saves 768 px JPEGs and writes three splits:

| Split file | Train and validation | Test |
|---|---|---|
| `splits_camera.json` | ASDID Canon | ASDID Motorola |
| `splits_camera_mendeley_train.json` | ASDID Canon + Mendeley V2 | ASDID Motorola |
| `splits_mendeley_holdout.json` | ASDID (Canon + Motorola) | Mendeley V2 (cross-region) |

The `--archive` option also packs everything into a `.tar.gz` to train on Google Colab.

### 2. Train and export

```bash
cd Back
../.venv/bin/python scripts/train_field7.py --data-dir datasets/unified_resized \
    --source-split --split-file splits_camera_mendeley_train.json \
    --field7 --domain-aug --amp --epochs 40 --batch-size 16 --accumulation-steps 3 --lr 1e-4 \
    --target-precision 0.999 --ckpt-out artifacts/field7/model.pth
# export ONNX + metadata from the checkpoint:
../.venv/bin/python scripts/export_model.py --ckpt artifacts/field7/model.pth
```

> 💡 When experimenting, **always** pass `--ckpt-out` with its own name so you don't overwrite the good
> model. On Google Colab Pro, use [colab_train_atlasleaf.ipynb](Back/colab_train_atlasleaf.ipynb).
> On a local AMD GPU, `scripts/run_overnight_rocm.sh` runs a batch of experiments and
> `scripts/run_cross_region_check.sh` runs the USA to India comparison, each saving logs and
> checkpoints in `Back/artifacts/runs/` without touching the production model.

### 3. Web interface

```bash
cd Back
../.venv/bin/streamlit run streamlit_app.py
```

Loads the `field7` model from `Back/artifacts/field7/`, shows the 7 diseases with severity and
confidence, and flags low-confidence predictions.

### 4. Test with your own photos (the number that matters)

Organize `my_photos/{disease_name}/*.jpg` and run:

```bash
cd Back
../.venv/bin/python scripts/evaluate_field.py --dir my_photos
```

Reports accuracy, balanced accuracy, the confusion matrix and the accuracy **on confident predictions
only**. `scripts/integrate_dataset.py` adds a new labeled collection to the unified dataset with a
split by farm.

---

## 📁 Project structure

```
AtlasLeaf/
├── README.md · README.pt-BR.md · requirements.txt · LICENSE
└── Back/
    ├── streamlit_app.py          # Web interface (entry point)
    ├── app_streamlit.py          # v1.0 binary interface, kept for history
    ├── atlasleaf/                # Product code: training, labels, export, inference, evaluation, app
    ├── scripts/                  # Canonical CLIs: build, train, export, evaluate, integrate, preprocess
    ├── data_pipeline/
    │   ├── config.py             # Training configuration
    │   ├── model.py              # EfficientNet-V2-S, Focal Loss, Mixup/CutMix
    │   ├── inference.py          # Inference pipeline (TTA, entropy, uncertainty)
    │   ├── augmentation.py       # Field augmentations
    │   ├── domain_aug.py         # Domain augmentation (resolution, JPEG, color)
    │   ├── leaf_segmentation.py  # Leaf cropping (available, but discarded)
    │   ├── source_split.py       # Split by SOURCE (honest evaluation)
    │   └── camera_split.py       # Split by CAMERA (field-to-field proxy)
    ├── docs/
    │   ├── architecture.md       # Dataset and artifact contracts, release cycle
    │   ├── datasets.md           # Credits, licenses and image counts per source
    │   ├── protocolo_coleta.md   # How to collect the western Bahia dataset
    │   └── prompt_busca_datasets.md
    ├── artifacts/field7/         # metadata.json (+ model.pth/.onnx after training)
    └── datasets/                 # not versioned
```

---

## 🔬 Methodology

- **Honest evaluation:** `source_split.py` holds a whole source out for testing and `camera_split.py`
  trains on one camera and tests on another. Never a random split to measure generalization.
- **Traceability:** each checkpoint stores its config, the SHA-256 of the split file, the seed and the
  git revision, and the threshold is calibrated on validation. The Motorola holdout is never used to
  choose hyperparameters or the threshold.
- **Soft balancing:** `WeightedRandomSampler` with weight `1/√(count)`, without stacking oversampling
  and loss weights (stacking both made the large classes collapse).
- **Domain augmentation:** random resolution, JPEG and color changes to erase the source signature
  from the pixels.
- **Early stopping** on validation **balanced accuracy** (not on the loss, which is misleading with
  class weights).

---

## ⚠️ Limitations

- Only **7 diseases** have reliable field data. The others (studio images or a single source) were
  **removed**: they are not reliable in the field and would pollute the predictions.
- **Healthy leaf** has the lowest precision (83%): about 1 in 6 leaves flagged as healthy is actually
  diseased. This is the most costly error in the field, because the disease goes unnoticed.
- The 95.3% is **cross-camera within the same dataset** and is still optimistic for a new farm (the
  cross-region test gave 84.4%). Validate with your own photos.
- The base dataset (ASDID) is real field data, but from **few cameras and probably a single region**,
  hence the collection plan below.

---

## 🗺️ Roadmap

- [x] field7 model (7 diseases) with honest per-camera evaluation
- [x] Web interface + confidence threshold
- [x] Evaluation tools for real photos (`scripts/evaluate_field.py`)
- [x] Collection protocol for western Bahia (`docs/protocolo_coleta.md`)
- [x] New dataset integration + split by farm (`scripts/integrate_dataset.py`)
- [ ] **Collect a western Bahia dataset** (several farms and phones) to become *in-domain* for the region
- [ ] Find complementary public field datasets, such as Embrapa's Digipathos
- [ ] Strengthen cercospora and re-evaluate with a split by region
- [ ] Expand to new Cerrado diseases (anthracnose, white mold, ...)

### History

- **v1.0:** binary healthy or diseased (SoyNet).
- **v2.0:** 10 diseases (Kaggle, small dataset).
- **v3.0/3.1:** dataset unification (ASDID + Kaggle + SoyNet) and the discovery of the source bias.
- **field7 v1:** focus on the 7 field classes, honest evaluation, frozen backbone (about 75% cross-camera).
- **field7 v2.0** *(current)*: low learning rate fine-tune + `domain_aug` + Mendeley V2: **95.3%** cross-camera.

---

## 📚 Datasets and credits

Credit, license and use of each source in [docs/datasets.md](Back/docs/datasets.md).

The published **`field7` (`v2.0`) model is trained on ASDID + Mendeley V2** (camera split, keeping
Motorola as an exclusive holdout):

- **ASDID**: Bevers, N., Sikora, E. J., & Hardy, N. B. (2022). *Auburn Soybean Disease Image Dataset*.
  Dryad. https://doi.org/10.5061/dryad.41ns1rnj3 · CC0 1.0
- **Mendeley V2**: Thorwat, M., Magdum, P., Jadhav, S., Sutar, A., & Oswal, R. (2026). *Multi-Class
  Soybean Leaf Disease Dataset: Healthy and Diseased Leaf Images for Machine Learning* (V2). Mendeley
  Data. https://data.mendeley.com/datasets/6fhphxg297/2 · **CC BY 4.0**

Other sources (**SoyNet** and a **Kaggle** dataset) remain in the unified dataset from older versions,
but **are not used by the current model**; details and citations are in the doc.

> The **MIT license covers the code**, not the images. Each dataset keeps its own license.

---

## 📝 License

MIT, see [LICENSE](LICENSE).

## 👨‍💻 Author

**Rafael Moura**, [@RafaelMouraG](https://github.com/RafaelMouraG)
