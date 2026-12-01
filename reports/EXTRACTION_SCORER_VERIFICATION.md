# Extraction schemas and scorer: verification

Covers the November verification issue: check the JSON Schema validator and the field
scorer against known examples, document how the scorer treats missing values and which
records count toward each metric, and provide a scoring command for prediction files.

Note: the scorer checks below cover the all-values accuracy (`field_accuracy` with no schema filter,
the old measure kept for comparison). Coverage and the in-schema scores are tested in `tests/test_scoring.py`.

Two defects in the committed schemas are reported under Findings; neither is fixed here,
because they belong to the extraction code and its generated artifacts. Eight defects
found in the scoring command during this verification were fixed and are listed under
Defects found and fixed.

All checks run offline. No API key, no model call. The only network use is reading the
dataset's `true_json_output` column to confirm the scorer against real truth.

## Reproduce

```text
python -m pytest tests/test_scorer.py
python verify_scorer_on_dataset.py
python score_predictions.py --predictions preds.jsonl --schemas schemas/ --per-class
python score_predictions.py --predictions preds.jsonl --truth truth.jsonl --schemas schemas/ --per-class
python score_predictions.py --predictions a.jsonl --compare b.jsonl --schemas schemas/
python score_predictions.py --predictions results.csv --from-csv
```

`tests/test_scorer.py` runs 51 checks in under a second and needs no network. It imports Pillow
only to exercise `extract()` with a fake client, still making no model call.
`verify_scorer_on_dataset.py` reads the dataset's `id` and `true_json_output` columns and
is the only command here that uses the network.

## The five required cases

| Required case | Test | Observed behaviour |
| --- | --- | --- |
| Correct extraction | `Validator.test_correct_extraction_validates`, `Scorer.test_correct_extraction_scores_one` | Validates; field accuracy 1.0 |
| Missing or null values | `Scorer.test_null_for_a_field_the_truth_fills_counts_as_wrong`, `test_absent_field_counts_as_wrong`, `test_null_in_the_truth_is_not_counted` | A null where the truth has a value counts as wrong; a null in the truth is skipped |
| Incorrect value | `Scorer.test_one_incorrect_value` | One wrong value in three leaves gives 0.667 |
| Extra field | `Validator.test_extra_field_is_rejected`, `test_extra_field_does_not_lower_field_accuracy` | Rejected by `additionalProperties: false`; field accuracy unchanged |
| Failed model call | `FailedCall.*` | Recorded as a failure with no field accuracy; excluded from the pass rate, counted separately |

## Scorer behaviour

### `field_accuracy(pred, truth)`

| Question | Answer |
| --- | --- |
| Denominator | The truth's **non-empty** leaves. `None`, `""`, `[]`, `{}` are dropped first |
| Truth has no values | Returns `None`, not 0. Pandas turns that into NaN and the mean skips it |
| Prediction returns `null` where the truth has a value | Counted wrong |
| Prediction omits a field the truth fills | Counted wrong |
| Prediction adds a field outside the truth | Not counted in numerator or denominator; caught by schema validation instead |
| Truth value is `null` | Not counted at all |
| List positions | **Significant.** `flatten` builds `items[0].name`, so a reordered list scores 0 even when every value is present |

### `norm(v)`

Strings are lowercased and whitespace-collapsed, then a numeric parse is attempted after
stripping `,` and `$`. `"$1,234.00"`, `"1,234"` and `1234` all normalise to `1234.0`.
Booleans are returned unchanged, so `True` never equals `"yes"`.

Consequence worth knowing: **numeric-looking identifiers are merged.** `norm("0001")` is
`1.0`, so a zero-padded code compares equal to the number `1`. Locked in by
`Helpers.test_numeric_looking_identifiers_are_merged`.

### `value_recall(pred, truth)`

Order-free and name-free: the share of the truth's values that appear anywhere in the
prediction, consumed as a multiset. When it is much higher than `field_accuracy`, the
model found the values but placed them at the wrong path or list position.

### Which records count toward each metric

The two code paths disagree, and that matters before comparing runs.

| | `run_all.py: summary()` | `score_predictions.py: summarise()` |
| --- | --- | --- |
| Records with `json_valid is None` (Unknown class, `--no-extract`) | Excluded | Excluded |
| Failed model call in schema pass rate | **Counted, as `False`** | **Excluded; counted as a failure** |
| Failed model call in mean field accuracy | Excluded (NaN skipped) | Excluded |
| Schema pass rate denominator | Records with an extraction attempt | Answered records only |

On the same four records (one valid, one invalid, one failed call, one not attempted) the
two paths report a pass rate of **33.3 %** and **50.0 %**. Both are defensible; the second
separates "produced something that did not validate" from "produced nothing". Either way
the failure count must be printed next to the rate, which the new command does.

## Verified against the real dataset

The scorer was checked against the dataset's own `true_json_output` for all 1000 records,
read from the `id` and `true_json_output` columns only, without decoding images.

| Check | Result |
| --- | --- |
| Root type of `true_json_output` | **dict for 1000 / 1000** |
| Truth with no non-empty leaf | 0 |
| `field_accuracy(truth, truth)` equals 1.0 | **1000 / 1000** |
| `value_recall(truth, truth)` equals 1.0 | 1000 / 1000 |
| Leaves per truth record | min 1, median 45, max 508 |

Two consequences. The scorer is self-consistent on every real record, so a score below
1.0 reflects the prediction, not a mismatch between the scorer and the data. And the leaf
count varies by more than two orders of magnitude, so a document with one leaf contributes
a 0-or-1 score to the macro average while a 508-leaf document contributes a graded one.
Macro averages across documents therefore weight documents unequally in practice.

A synthetic null-filled object of the same shape as a real truth scored 0.0, which is the
intended behaviour.

## The scoring command

`score_predictions.py` reads prediction records and reports schema pass rate, field
accuracy and failure counts.

Prediction file, one JSON object per line:

```json
{"id": 12, "class": "BANK_CHECK", "data": {"checks": []}}
{"id": 13, "class": "BANK_CHECK", "error": "provider returned 429 after 6 tries"}
```

Truth file, optional:

```json
{"id": 12, "truth": {"checks": [{"bankInfo": {"bank": "CHASE"}}]}}
```

Sample output on seven deliberately mixed records:

```text
records                : 7
answered               : 4
model call failures    : 2
    - provider returned 429 after 6 tries            1
    - timeout                                        1
malformed records      : 1
    - record has neither 'data' nor 'error'          1

schema pass rate       : 25.0%  (over 4 answered)
schema failures        : 3
    of which broken schema : 2
non-object answers     : 1  (a string or number, not a JSON object)
mean field accuracy    : n/a  (over 0 with truth)
mean value recall      : n/a
mean filled ratio      : 0.250
answered without truth : 4

class                             n    pass  field acc   filled  fail  bad
--------------------------------------------------------------------------
ACCOUNT_STATEMENT                 4   50.0%        n/a    0.000     1    1
BANK_CHECK                        3    0.0%        n/a    0.500     1    0
```

That output is the finding in miniature: `BANK_CHECK` reaches a 0 % pass rate with both
answered records failing for a **schema** reason, not a model reason.

`--compare` scores a second file and warns when the two means rest on different
denominators:

```text
WARNING: schema pass rate uses different denominators (4 vs 3); the two rates are not directly comparable
```

`--from-csv` aggregates an existing `results.csv`. It cannot re-validate or re-score,
because `run_all.py` does not store the extracted JSON, only the aggregate columns.

## Findings

### Finding 1: every schema accepts an empty object

`build_schemas.py: finalize()` sets `"required": []` and `"additionalProperties": false`
on every object node, so no field is mandatory. Measured across all 18 committed schemas:
`Draft7Validator(schema).iter_errors({})` returns **0 errors for 18 of 18**.

Consequence: **schema pass rate alone carries almost no signal.** A model that returns `{}`
or an all-null object scores 100 % on validation. Covered by
`Leniency.test_empty_object_passes_validation` and `test_all_null_object_passes_validation`,
which assert `valid is True` alongside `filled == 0.0`.

Recommendation: always report schema pass rate next to mean filled ratio, as the command
does. If a stricter rate is wanted, require a minimum fill before counting a record as
passing.

### Finding 2: `schemas/BANK_CHECK.json` is not a valid JSON Schema

```
checks[].bankInfo.bank  ->  "type": ["enum", "null"]
```

`enum` is not one of the seven draft-07 types. `Draft7Validator.check_schema()` raises
`SchemaError` for this schema and passes the other 17. It is the only invalid type in the
set.

Effect on scores: `Draft7Validator.iter_errors` raises `UnknownType` when it reaches that
node, `extract()` catches it, and the record is stored as `valid=False` with
`errors=["SCHEMA PROBLEM: ..."]`. So every `BANK_CHECK` extraction is recorded as invalid
for a reason unrelated to the model, and that class's schema pass rate is pinned at 0 %
regardless of extraction quality. Any comparison of extraction methods that includes
`BANK_CHECK` is biased against whichever method ran on it.

Cause: the committed schemas were generated before `types_of()` learned to map `enum` to
`string`. The current code produces the correct node:

```text
build_schemas.finalize({"type": "enum", "enum": ["A", "B"]})
  -> {"type": ["null", "string"], "enum": ["A", "B", None]}
```

Git history agrees: `4f58f07` added `build_schemas.py` and generated `schemas/`;
`fd816d3` added the `enum` mapping to `types_of` and re-committed `schemas/` without
regenerating it.

Recommendation: rerun `python build_schemas.py data/embeddings` and confirm no schema
contains a `type` value outside the seven primitives. This is a generated artifact, so
regenerating it changes no source code.

### Finding 3: `extract()` reports `filled = 1.0` for a non-object answer

`extract()` computes `filled` with `filled_ratio(data)` directly. Because `flatten()` turns
a bare string or number into a single leaf, `filled_ratio("Acme")` and `filled_ratio(123)`
both return 1.0 — while the answer fails validation for not being an object. The recorded
record is therefore self-contradictory: `json_valid=False` alongside `filled=1.0`.

Measured with a fake client, no network:

```text
bare string (non-object)     valid=False filled=1.0   data='Acme'
bare number (non-object)     valid=False filled=1.0   data=123
```

`run_all.py` stores `extract()`'s `filled` verbatim, so this inconsistency lands in
`results.csv`. `score_predictions.py` uses `filled_of()` instead, which reports 0.0 for
any non-object answer, so the two tools disagree on the same input. Locked in by
`ExtractContract.test_bare_string_is_invalid_but_extract_reports_filled_one`.

Recommendation: make `filled_ratio` return 0.0 for non-object input, or have `extract()`
set `filled = 0.0` whenever `valid is False`.

### Schema inventory

18 class schemas. Leaf property counts from 8 (`GLOSSARY`, `PATENT`, `REAL_ESTATE`) to 189
(`CHART`); `NUTRITION` 119, `PATIENT_INTAKE` 90, `FORM_1040` 81. One invalid type in total.
All 18 accept `{}`.

## Defects found and fixed

The first version of the scoring command passed the five required cases but failed on
inputs the required cases do not cover. Each is now guarded and tested.

| # | Symptom | Fix |
| --- | --- | --- |
| 1 | A bare string or number as `data` reported `filled = 1.0`, because `filled_ratio` flattens it to one non-empty leaf | `filled_of()` reports 0.0 for any non-object answer; the raw behaviour is pinned by `test_raw_filled_ratio_would_have_reported_one` |
| 2 | `id: null` raised a bare `TypeError` | `load_predictions` rejects it with a named error |
| 3 | A record with neither `data` nor `error` was silently scored as an empty extraction | New `malformed` state, counted separately |
| 4 | Duplicate document ids were scored twice, inflating every count | Rejected with both line numbers |
| 5 | `--from-csv` on a file without the required columns raised `KeyError` | Named error listing the missing columns |
| 6 | A missing prediction, truth or schema path raised a raw traceback | Named error for each |
| 7 | `--compare` printed a Python list instead of a table | Joined into lines |
| 8 | Nothing warned when two runs rested on different denominators | `--compare` warns and withholds the comparison |

Records are now in exactly one of three states — `answered`, `failure`, `malformed` — and
no rate mixes them.

## Recommendations

1. Regenerate `schemas/` from the current `build_schemas.py`; verify with
   `Draft7Validator.check_schema` on all classes.
2. Call `check_schema` inside the schema build step so an invalid schema fails at
   generation time rather than at extraction time.
3. Persist the extracted JSON in `run_all.py`. Without it, scores cannot be audited,
   re-scored or compared after the fact, and `--from-csv` is the only option.
4. Report schema pass rate together with mean filled ratio, and always print the failure
   count beside the rate.
5. Decide whether a failed model call belongs in the schema pass-rate denominator and use
   the same rule in `run_all.summary()` and `score_predictions.py`.
6. When comparing two methods, compare denominators before comparing means. `--compare`
   warns, but the numbers still need a matching document set.
7. Fix `filled_ratio` for non-object input (Finding 3), or store `filled = 0.0` whenever
   `valid is False` in `extract()`.

## Limitations

- Verified against the schemas committed at `0e3b96a`. Regenerating them leaves Finding 1
  unchanged and removes Finding 2 entirely.
- The scorer was exercised with constructed examples and with real truth records, not with
  real model output. `extract()` was not called; the functions it returns into are pure and
  are what these tests cover.
- `field_accuracy` is a strict path-and-value match. It gives no credit for a value placed
  at a different path; `value_recall` exposes that case but is not a substitute.
- Numeric comparison goes through `float()`, so distinct identifiers such as `"0001"` and
  `1` compare equal.
- Leaf counts per truth range from 1 to 508, so a macro average over documents is not a
  macro average over fields.
- No claim is made about extraction quality. This report verifies the measuring
  instrument, not the thing measured.
