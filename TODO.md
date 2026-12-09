# What is left to do

## Measure
- Finish extraction on the test split: 49 of 150 pages are done (partial run, 2026-12-01). Resume with the same `run` command; it needs a paid tier or several days on the free tier.
- Re-check the Pay-In Sheet page in the app: it should show NEEDS REVIEW with "output cut off - table may be incomplete" when the model stops at its token limit. Not checked yet.
- Add a metric for invented values (values the model returns that are not on the page).
- Turn the template-aware evaluation into a script; it only exists as a notebook.

## Extraction quality
- Use a paid tier or a stronger model for long tables.
- Credit card statements: try splitting tall pages into overlapping pieces and merging rows; try a stronger model; test on the 4 credit card test pages.
- Make a second call for a cut-off table and join the rows.
- Tune the prompt (empty values, number formats, examples) and try structured outputs.
- Check whether shrinking large images hurts dense pages.

## Classifier
- Tune C (100) and the review threshold (0.80) on the validation split, then report test once.
- Test how well pages of unseen types are rejected, with a script in this repo.
- Speed: every page is embedded 4 times on the CPU; skip the other rotations when 0 degrees is already confident.
