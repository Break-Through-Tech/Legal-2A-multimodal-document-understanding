# Credit card extraction: token limit check

**2026-12-08.** Validation page 85 (CREDIT_CARD_STATEMENT), model `qwen/qwen3.8-27b` on Groq. A higher token limit did not fix the low score. No code or default was changed.

| Run | finish_reason | JSON valid | Coverage | Strict | All values |
|---|---|---|---|---|---|
| Earlier check (900 limit) | not saved | yes | 1.00 | 0.00 | 0.00 |
| 3000 limit | `length` (used all 3000) | yes | 1.00 | 0.00 | 0.00 |
| 6000 limit + full-size image | `length` (used all 6000) | yes | 1.00 | 0.16 | 0.16 |

One extra call at the 3000 limit finished without being cut off but invented content: the period came back as August to September 2018, where the answer key says August to October 2016, and the transaction dates and amounts compared did not match. "JSON valid" means the answer fits the schema, not that it is complete or correct.

**Likely cause, not proven:** the page is very tall (1772 x 5082) and is shrunk to 1600 px on its longest side, about 558 px wide, so the text is tiny. The full-size image helped a little (0.00 to 0.16), but the token limit changed in the same run, it is a single run, and the reported input token count did not change, so the service may resize the image itself.

## Commands

`cache/split.csv` is the header of `data/embeddings/split.csv` plus the row for id 85. A separate outputs folder keeps the saved `outputs/extraction_test.csv` from being overwritten. The API key comes from `.env`.

```bash
LLM_MAX_TOKENS=3000 LEGAL2A_OUTPUTS_DIR=out python -m legal2a test-extraction cache --per-class 1 --split val
```

- `finish_reason` is not printed by the command. It was logged with a temporary wrapper around `legal2a.extract.call_llm`.
- The 6000 run used `LLM_MAX_TOKENS=6000` and a temporary in-memory override, `legal2a.extract.LEVELS[0] = (True, 5100)`, so the image was not shrunk before sending.

## Not checked

- The 4 credit card test pages.
- Other long-table classes at a 3000 limit.
- A higher limit uses up the Groq free tier faster; one run was rate limited.
