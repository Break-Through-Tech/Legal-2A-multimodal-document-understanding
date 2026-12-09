# Project story

Legal teams look at each incoming document, decide what it is, route it and retype the important fields. This project automates the first pass and says when a person is still needed. The order below is the order the work happened in.

## 1. Dataset

- A public benchmark of 1,000 scanned business documents. Each page comes with its type, a JSON schema and the correct JSON (the answer key). The ID is in `src/legal2a/config.py`.
- 36 raw types. 18 of them have 49 to 59 pages each (925 pages). The other 75 pages, from 18 rare types, are grouped as `Unknown`, meaning out of scope.
- Shared split in `data/split.csv`, stratified: 700 train, 150 validation, 150 test. The test split has 139 known pages and 11 `Unknown` pages.
- These are general business documents. Only part of them are legal.

## 2. SigLIP embeddings

Each page is padded to a white square and passed through `google/siglip-base-patch16-224`, giving 768 numbers per page. The model is frozen: nothing is fine-tuned.

SigLIP was compared with Jina v4 (2,048 numbers per page). Details are in [the clustering notes](../notebooks/clustering_results_and_model_decision.md).

| Check | SigLIP | Jina v4 |
|---|---|---|
| Agglomerative clustering, 18 types, agreement with true types (ARI) | 0.895 | 0.813 |
| Template-aware classification, 20 folds, macro-F1 | 0.825 | 0.785 |

SigLIP agreed better with the true types and is much cheaper to run, so it was chosen. Its weakness: a page is resized to 224 x 224, so fine print is mostly lost and pages are told apart mainly by layout.

## 3. Classifier comparison

On the fixed split (saved output in [Classification.ipynb](../notebooks/Classification.ipynb), SigLIP, validation macro-F1):

| Model | Macro-F1 |
|---|---|
| Always guess the most common class | 0.007 |
| 1 nearest neighbour | 0.967 |
| Logistic regression, default settings | 0.974 |
| Logistic regression, C chosen on validation (1000) | 0.986 (test: 0.993) |

Logistic regression was kept. The pipeline uses C = 100 and scores 0.980 on the fixed test split without rotation.

**These fixed-split scores are optimistic.** Many pages of a type share one template, so near-copies land in both train and test. To check this, similar pages of each class were grouped (5 clusters per class, built from both embeddings) and each group was kept inside one fold. This is a stand-in for real template labels, which the dataset does not have.

| SigLIP + logistic regression (C = 100) | Random folds | Template-aware folds |
|---|---|---|
| 10 folds | 0.983 | 0.835 |

The template-aware score, with a spread of about 0.10 between folds, is the realistic one.

An earlier comparison of other classifiers is listed under [Earlier Colab experiments](#earlier-colab-experiments-not-re-run-in-this-repo).

## 4. Rotation

Some pages are stored sideways or upside down. A classifier that had not seen the page gave the true class a probability below 0.5 for 27 of 1,000 pages as stored; 13 of those rose above 0.8 after some rotation.

Template-aware, 10 folds:

| Method | Macro-F1 |
|---|---|
| Pages as stored | 0.835 |
| Add rotated copies to training | 0.854 |
| Try 4 rotations and keep the most confident answer | 0.893 |

The third method was chosen. It needs no retraining. For an `Unknown` page the most confident angle does not tell which way up the page is, so the app shows rotation as "n/a".

## 5. Out of scope and the review rule

`Unknown` is one of the 19 classes. A page goes to a person if the classifier says `Unknown` or its confidence is below 0.80.

Fixed split with rotation, from `python -m legal2a classify`:

| Split | Unknown pages sent to review | Known pages sent to review |
|---|---|---|
| Validation | 11 of 11 | 0 of 139 |
| Test | 11 of 11 | 4 of 139 (2.9%) |

Read this with care: the rare types behind `Unknown` were also in training. How the rule does on types it never saw was only measured in an [earlier experiment](#earlier-colab-experiments-not-re-run-in-this-repo).

After extraction, more reasons can send a page to review: a free-form class, a cut-off answer, an answer that cannot be read, an answer that does not fit the schema, or fewer than 30% of fields filled. The full table is in the [README](../README.md#when-a-page-goes-to-a-person). All of this lives in `src/legal2a/review.py`, shared by the app and the batch run.

## 6. Schema design

The dataset has one schema per page, but a new page arrives without one. So there is one schema per class, learned from **training pages only**.

1. First version: every field seen in any training page of the class. This gave large schemas, so a limit of 100 fields and a shorter copy of the schema for the prompt were added.
2. Current version, as the advisor suggested: keep the **most common** fields. A field is kept if at least 50% of the class's pages have it, with at least 20 fields (or all, if fewer exist) and at most 100.
3. A class with fewer than 5 common fields is **free-form**. Its pages share no structure, so no fixed schema can fit them. It always goes to a person. The list is in `schemas/_freeform.json`.

| Class | Fields seen | In at least 50% of pages | Kept |
|---|---|---|---|
| CHART (free-form) | 189 | 0 | 20 |
| NUTRITION (free-form) | 119 | 0 | 20 |
| FORM_1040 | 81 | 69 | 69 |
| PATIENT_INTAKE | 90 | 9 | 20 |
| DELIVERY_NOTE | 37 | 37 | 37 |
| PATENT | 8 | 5 | 8 |

All fields are optional and may be empty, and the model may not add fields of its own.

## 7. Extraction and scoring

The page image and the class schema go to a vision language model (`qwen/qwen3.8-27b` on Groq) with temperature 0 and a 900-token output limit. If the request is too large, the image and schema text are shrunk and sent again. If the answer does not fit the schema, the model gets one more try with the errors.

**Definitions.** A value is any non-empty leaf in the answer key. Case, extra spaces, commas and dollar signs in numbers are ignored.

| Measure | Meaning |
|---|---|
| JSON valid | The answer passes the class schema |
| Filled | Share of the returned fields that hold a value |
| Coverage | Share of the answer-key values the class schema has a field for. A limit set by the schema |
| Strict accuracy | Of the covered values, the share returned with the same value in the same field and row |
| Order-free recall | Of the covered values, the share that appear anywhere in the answer |
| Accuracy on all values | Strict accuracy over the whole answer key, covered or not |

### Partial test-split run (49 of 150 pages, 2026-12-01)

`python -m legal2a run --split test --out outputs/test_full` was stopped because of Groq free-tier limits and speed. The saved CSV is not in git. Scored offline from that CSV.

- **Which pages.** The first 51 test pages by id, minus 2 (ids 364 and 365) that were rate limited and left unsaved. This is not a stratified sample: classes have 1 to 6 pages (REAL_ESTATE 6, five classes 1), and all 19 classes are present.
- **Classification on these pages.** 48 of 49 correct; one CHART page was predicted NUTRITION.
- **Extraction.** 44 pages were extracted (5 predicted Unknown go to review with no extraction). All 44 were valid JSON.
- **Review.** 30 of 49 pages (61%) went to review. Reasons, where a page can have several: output cut off 20, predicted Unknown 5, free-form class 5, extraction empty 4, low confidence 1. 19 pages were AUTO.
- **What was not computed.** The run CSV stores each page's "Filled" and "Accuracy on all values" but not the answer, so coverage, strict accuracy and order-free recall are missing for this run. Getting them needs the answers again, which means new model calls.

Accuracy on all answer-key values, 39 scored pages (CHART and NUTRITION excluded): **0.55 per page; 0.53 averaged over the 16 classes**. Mean filled share 0.87.

| Class | Pages scored | Accuracy on all values | Pages cut off |
|---|---|---|---|
| ACCOUNT_STATEMENT | 2 | 0.35 | 2 |
| BANK_CHECK | 3 | 0.62 | 1 |
| COMMERCIAL_LEASE_AGREEMENT | 2 | 0.72 | 0 |
| CREDIT_CARD_STATEMENT | 4 | 0.06 | 4 |
| DELIVERY_NOTE | 3 | 0.84 | 2 |
| EQUIPMENT_INSPECTION | 1 | 0.75 | 1 |
| FORM_1040 | 2 | 0.69 | 0 |
| GLOSSARY | 1 | 0.05 | 0 |
| PATENT | 3 | 1.00 | 0 |
| PATIENT_INTAKE | 1 | 0.28 | 0 |
| PAY_IN_SHEET | 3 | 0.45 | 3 |
| PETITION_FORM | 1 | 0.39 | 1 |
| PROXY_VOTING | 2 | 0.34 | 2 |
| REAL_ESTATE | 6 | 0.91 | 0 |
| SHIFT_SCHEDULE | 4 | 0.10 | 4 |
| SHIPPING_INVOICE | 1 | 0.86 | 0 |

Many of the weak classes are the ones whose pages were cut off at the token limit (CREDIT_CARD_STATEMENT, SHIFT_SCHEDULE, PAY_IN_SHEET). With 1 to 6 pages per class, per-class numbers are rough.

### Older check, one validation page per class

Results (measured with `test-extraction`; the saved CSV is not in git):

| Class | Filled | Coverage | Strict | Recall | All values |
|---|---|---|---|---|---|
| ACCOUNT_STATEMENT | 0.85 | 0.85 | 1.00 | 1.00 | 0.85 |
| FORM_1040 | 0.92 | 0.86 | 1.00 | 1.00 | 0.86 |
| PATENT | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| EQUIPMENT_INSPECTION | 0.74 | 1.00 | 0.91 | 0.91 | 0.91 |
| PATIENT_INTAKE | 0.78 | 0.26 | 0.89 | 1.00 | 0.24 |
| COMMERCIAL_LEASE_AGREEMENT | 1.00 | 1.00 | 0.88 | 0.88 | 0.88 |
| PROXY_VOTING | 0.95 | 0.93 | 0.55 | 0.71 | 0.51 |
| PAY_IN_SHEET | 0.43 | 1.00 | 0.54 | 0.54 | 0.54 |
| REAL_ESTATE | 1.00 | 1.00 | 0.42 | 0.67 | 0.42 |
| PETITION_FORM | 1.00 | 1.00 | 0.31 | 0.31 | 0.31 |
| DELIVERY_NOTE | 1.00 | 1.00 | 0.30 | 0.56 | 0.30 |
| BANK_CHECK | 0.84 | 1.00 | 0.19 | 0.33 | 0.19 |
| SHIPPING_INVOICE | 1.00 | 0.76 | 0.16 | 0.74 | 0.12 |
| SHIFT_SCHEDULE | 1.00 | 1.00 | 0.10 | 0.14 | 0.10 |
| GLOSSARY | 1.00 | 1.00 | 0.02 | 0.07 | 0.02 |
| CREDIT_CARD_STATEMENT | 1.00 | 1.00 | 0.00 | 0.07 | 0.00 |
| **Average of 16** | | **0.92** | **0.51** | **0.62** | **0.45** |

All 16 answers were valid JSON. CHART and NUTRITION are not scored; their schemas cover 0.00 of the answer key on these pages.

Reading it: a high "Filled" with low accuracy means the model returned values that are wrong or misplaced. A large gap between recall and strict accuracy (SHIPPING_INVOICE) means values were found but put in the wrong field or row.

### Credit card page: higher token limit (2026-12-08)

Validation page 85, the CREDIT_CARD_STATEMENT page in the table above, was run again. A higher token limit did not fix it, so the default stays at 900.

| Run | finish_reason | JSON valid | Coverage | Strict | All values |
|---|---|---|---|---|---|
| Earlier check (900 limit) | not saved | yes | 1.00 | 0.00 | 0.00 |
| 3000 limit | `length` (used all 3000) | yes | 1.00 | 0.00 | 0.00 |
| 6000 limit + full-size image | `length` (used all 6000) | yes | 1.00 | 0.16 | 0.16 |

One extra call at the 3000 limit finished without being cut off but invented content: the period came back as August to September 2018, where the answer key says August to October 2016, and the transaction dates and amounts compared did not match. "JSON valid" means the answer fits the schema, not that it is complete or correct.

**Likely cause, not proven:** the page is very tall (1772 x 5082) and is shrunk to 1600 px on its longest side, about 558 px wide, so the text is tiny. The full-size image helped a little (0.00 to 0.16), but the token limit changed in the same run, it is a single run, and the reported input token count did not change, so the service may resize the image itself.

Not checked:

- The 4 credit card test pages.
- Other long-table classes at a 3000 limit.
- A higher limit uses up the Groq free tier faster; one run was rate limited.

Commands are in [the check report](../reports/CREDIT_CARD_TOKEN_LIMIT_CHECK.md).

## 8. Decisions and mistakes we corrected

| Problem | What we did |
|---|---|
| Random-split scores looked nearly perfect | Added the template-aware check and report both |
| Review threshold started at 0.70 | Raised to 0.80 |
| Schemas built from every field ever seen were too large | Most common fields only; free-form classes named |
| A 15-row table came back with 7 rows and was marked AUTO | The API's "stopped at the length limit" signal now sends the page to review. Valid JSON alone is not proof of a complete answer |
| The free-form list was written, but the app and the batch run ignored it | The review rule reads it |
| A rotation was shown for `Unknown` pages although it meant nothing there | Shows "n/a" |
| The offline test passed while every fake extraction in it failed | Fixed the stand-in model; tests now check the extracted result |
| Unreadable answers were first reported as "cut off" | Separate reason |
| On a rate limit the app could wait about 9 minutes | Waits at most about 60 seconds and says when to try again |
| A rate-limit message containing "413" was treated as "page too large" | The error's status code decides |

## 9. Next steps

See [TODO.md](../TODO.md). The most useful ones: finish the full test-split run (only 49 of 150 pages were run), measure invented values, try a stronger model or paid tier on long tables, and make a second call when a table is cut off.

## Earlier Colab experiments (not re-run in this repo)

These come from earlier team experiments in Google Colab. The code and outputs for them are not in this repository, so they cannot be checked or reproduced here.

- **Classifier comparison**, template-aware 10-fold, macro-F1: logistic regression 0.895, linear SVM (LinearSVC) 0.906, 1 nearest neighbour 0.823.
- **Unseen document types:** with the review threshold at 0.80, about 96% of pages of unseen raw types were sent to review, and about 9% of in-scope pages were too.
