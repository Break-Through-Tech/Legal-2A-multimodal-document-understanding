# Legal 2A: multimodal document understanding

This project takes a scanned page and decides what kind of document it is, whether a person needs to check it, and what its main fields are. A frozen vision model (SigLIP) turns the page into numbers, a small classifier picks one of 19 classes (18 document types plus `Unknown`, which means out of scope), and for known types a vision language model returns the fields as JSON that is checked against a schema. Built as a Break Through Tech AI Studio project.

```mermaid
flowchart TD
    A[Scanned page image] --> B[Frozen SigLIP embedding of 4 rotations]
    B --> C[Logistic regression: keep the most confident rotation]
    C -->|Unknown| R[NEEDS REVIEW, no extraction]
    C -->|18 known types| D[Vision language model fills the class schema]
    D --> E[Check the JSON against the schema]
    E --> F{Review rule}
    F -->|no reason found| G[AUTO]
    F -->|any reason| H[NEEDS REVIEW]
```

## When a page goes to a person

| Reason shown | When |
|---|---|
| predicted Unknown | The classifier says the page is out of scope |
| low confidence | Classifier confidence is below **0.80** |
| no fixed structure for this document type | CHART and NUTRITION, always |
| output cut off - table may be incomplete | The model stopped at its output limit (900 tokens by default) |
| model answer could not be read | No usable JSON came back |
| answer does not fit the schema | The JSON still breaks the class schema after one retry |
| extraction empty | Less than 30% of the fields were filled |

If the model call itself fails (for example a rate limit), the app says so in the same NEEDS REVIEW box.

**AUTO does not mean the fields are correct.** It means none of the checks above fired. See [Limitations](#limitations).

## Setup

You need Python 3.12 on Linux or WSL.

```bash
git clone https://github.com/Break-Through-Tech/Legal-2A-multimodal-document-understanding.git
cd Legal-2A-multimodal-document-understanding
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # use requirements-dev.txt for tests, lint and notebooks
pip install -e .
cp .env.example .env                 # then put your own LLM_API_KEY in .env
```

The key is only needed for extraction. The default service is Groq (any OpenAI-compatible service works). Never commit `.env`.

### Get the data and embeddings

The dataset (1,000 business document pages) and the SigLIP model download from Hugging Face on first use. The dataset ID is in [src/legal2a/config.py](src/legal2a/config.py).

The classifier needs three files in `data/embeddings/` (not in git): `split.csv`, `ids.npy` and `siglip_rot4.npy`. If you have the team's benchmark download folders, copy the files from their `embeddings` folder. Otherwise make them:

```bash
mkdir -p data/embeddings && cp data/split.csv data/embeddings/
python - <<'PY'
import numpy as np
from legal2a import config
from legal2a.data import load_benchmark
from legal2a.embed import embed_image

pages = load_benchmark("id", "image")
np.save(config.EMBEDDINGS_DIR / "ids.npy", np.array(pages["id"]))
vectors = np.stack([embed_image(page["image"]) for page in pages], axis=1)  # (4 rotations, pages, 768)
np.save(config.EMBEDDINGS_DIR / "siglip_rot4.npy", vectors)
PY
```

This embeds 4,000 images on the CPU; it took 24 minutes on the development machine (20 cores). The new vectors differ very slightly from the team's cached ones, which were made on a GPU. Classifying them gave the same test-split macro-F1 (0.980 / 0.993); 1 of the 1,000 pages got a different class.

## Quick start

```bash
python -m legal2a classify              # train the classifier -> outputs/
python -m legal2a app                   # web app: upload a page
python -m legal2a extract page.png      # one page on the command line
python -m legal2a run --split test --limit 20     # many pages -> results.csv
```

| Command | What it does |
|---|---|
| `classify` | Train the classifier, write `outputs/classifier.joblib` and `outputs/predictions.csv` |
| `run` | Classify and extract a split, one CSV row per page. Saved after every page; a re-run skips finished pages and retries rate-limited ones. `--no-extract` needs no key |
| `extract` | Classify one image and extract its fields |
| `app` | Start the web app, reachable from this computer only |
| `build-schemas` | Rebuild `schemas/` from the training pages |
| `test-extraction` | Score extraction on a few pages per class (live model calls) |
| `inspect data/embeddings ID` | Show one page's answer key next to the model's answer (one live call) |
| `export-pages` | Save sample pages to `test_docs/` for trying the app |
| `embed`, `predict-check` | Check that live results match the saved vectors and predictions |

Run them as `python -m legal2a <command>`; add `--help` for options. The old commands `python classify_and_flag.py data/embeddings` and `python run_all.py` still work for one release. Settings and paths are in [config.py](src/legal2a/config.py) and can be changed in `.env`.

## Results

### Classification (macro-F1, 19 classes)

| How it was measured | No rotation | Try 4 rotations |
|---|---|---|
| **Template-aware** cross-validation, 10 folds. The realistic number | **0.835** | **0.893** |
| Fixed test split, 150 pages. Optimistic | 0.980 | 0.993 |

- Many pages of one type share a template. A random split puts near-copies in both train and test, so the fixed-split score is higher than you should expect on new layouts.
- Template-aware means similar pages are grouped and each group stays in one fold. The groups come from clustering, not from true template labels. These two numbers are saved output in [notebooks/Classification.ipynb](notebooks/Classification.ipynb) (spread across folds about 0.10 and 0.09).
- The fixed-split numbers are printed by `python -m legal2a classify`.

### Extraction

**Partial run: 49 of 150 test pages, 2026-12-01.** The run stopped because of Groq free-tier limits and speed. The 49 are the first 51 test pages by id, minus 2 that were rate limited and left unsaved. All 19 classes appear, with 1 to 6 pages each, so this is a first look and not a full test result. Model `qwen/qwen3.8-27b`.

| Measure | Value |
|---|---|
| Pages run / pages with extraction | 49 / 44 (5 predicted Unknown go straight to review) |
| JSON valid against the schema | 44 of 44 |
| Pages sent to review | 30 of 49 (61%) |
| Accuracy on all answer-key values (39 scored pages, CHART and NUTRITION excluded) | 0.55 per page, 0.53 averaged over 16 classes |

Review reasons (a page can have more than one): output cut off 20, predicted Unknown 5, free-form class 5, extraction empty 4, low confidence 1. The run saves only each page's score, not its answer, so coverage, strict accuracy and order-free recall were not computed for this run.

Older check, **one validation page per class** (16 classes), so treat every number as rough:

| Measure | Value |
|---|---|
| JSON valid against the schema | 100% |
| Schema coverage: share of the answer key the schema has a field for | 0.92 |
| Strict accuracy on schema fields: right value in the right field | 0.51 |
| Order-free recall on schema fields: right value anywhere | 0.62 |
| Accuracy on all answer-key values | 0.45 |

- **Strong (strict accuracy 0.88 or higher, rounded):** PATENT, FORM_1040, ACCOUNT_STATEMENT, EQUIPMENT_INSPECTION, COMMERCIAL_LEASE_AGREEMENT. PATIENT_INTAKE scores 0.89 too, but its schema covers only 0.26 of that page's values.
- **In between (0.42 to 0.55):** PROXY_VOTING, PAY_IN_SHEET, REAL_ESTATE.
- **Weak (0.31 or lower):** CREDIT_CARD_STATEMENT, GLOSSARY, SHIFT_SCHEDULE, SHIPPING_INVOICE, BANK_CHECK, DELIVERY_NOTE, PETITION_FORM. These are mostly long tables or digit-heavy pages. Their schemas cover 0.76 to 1.00 of the answer key, so the schema is not the main limit; the likely causes are the free-tier model and its limits. For the credit card page, a higher token limit did not fix it.

Per-class numbers are in [docs/PROJECT.md](docs/PROJECT.md).

## Limitations

- **Wrong values can pass as AUTO.** Strict accuracy is 0.51, and nothing checks for invented or misread values.
- **Free-tier limits.** Requests are rate limited and capped in size. Batch runs wait and retry; the app waits at most about 60 seconds.
- **Long tables get cut.** The page is flagged for review, but the missing rows are not recovered.
- **Very tall pages** (credit card statements) extract poorly; raising the token limit does not fix it. The likely cause, not proven, is that the page is shrunk until the text is tiny.
- **Free-form classes.** CHART and NUTRITION pages share no fields, so their extraction is unreliable and they always go to a person.
- **Thin evidence for extraction.** The full test-split run was not completed: 49 of 150 pages were run, and the other numbers use one validation page per class.
- **Out-of-scope detection** was measured here only on rare types that were also in training. The test on unseen types comes from an earlier experiment that this repo cannot re-run.
- **Not a legal corpus.** The dataset is general business documents, only part of them legal.

## Tests

```bash
pip install -r requirements-dev.txt && pip install -e .
pytest              # offline: made-up data, stand-in model, no key or downloads
pytest -m live      # real embeddings, dataset, SigLIP model; one real model call
ruff check . && black --check .
```

GitHub Actions runs the offline tests and both linters on every pull request.

## Project layout

```text
src/legal2a/       the package
  config.py          every setting and path
  data.py            shared loaders
  embed.py           SigLIP vectors for 4 rotations
  classify.py        train the classifier
  pipeline.py        classify one page
  schemas.py         build the class schemas
  extract.py         model calls, retries, error messages
  scoring.py         compare JSON with the answer key
  review.py          AUTO or NEEDS REVIEW
  batch.py, evaluate.py, inspect_doc.py, export_pages.py    command-line tools
app/               Streamlit app
tests/             pytest suite
schemas/           one JSON schema per class, plus the free-form list
data/              shared split and the data loader
notebooks/         experiments (embeddings, clustering, classifier comparison)
docs/              PROJECT.md (the story) and the program documents
ah-clustering-experiment/    separate clustering study with its own dashboard
```

## Reproduce the numbers

1. **Fixed split:** get the embeddings, then run `python -m legal2a classify`.
2. **Template-aware:** run [notebooks/Classification.ipynb](notebooks/Classification.ipynb). It was written for Google Colab and also needs the Jina vectors (`jina_v4.npy`, made by notebook 02).
3. **Extraction:** run `python -m legal2a test-extraction --per-class 1`. These are live model calls, so results can differ between runs.

## Clustering dashboard

See [the dashboard quickstart](ah-clustering-experiment/DASHBOARD_QUICKSTART.md) to clone this repository and run the saved experiments locally. The dashboard includes 18 saved runs and requires no GPU.

## More

- [docs/PROJECT.md](docs/PROJECT.md): how the project got here, decisions and mistakes
- [TODO.md](TODO.md): what is left to do
- [Challenge project overview](docs/program/Challenge-Project-Overview.md)
