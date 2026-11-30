# What is left to do

## Measure
- Run extraction on the full test split (150 pages). Today there is one validation page per class.
- Add a metric for invented values (values the model returns that are not on the page).
- Turn the template-aware evaluation into a script; it only exists as a notebook.

## Extraction quality
- Use a paid tier or a stronger model for long tables.
- Make a second call for a cut-off table and join the rows.
- Decide whether a schema-invalid answer should always go to review (today it does not by itself).
- Tune the prompt (empty values, number formats, examples) and try structured outputs.
- Check whether shrinking large images hurts dense pages.

## Classifier
- Tune C (100) and the review threshold (0.80) on the validation split, then report test once.
- Test how well pages of unseen types are rejected, with a script in this repo.
- Speed: every page is embedded 4 times on the CPU; skip the other rotations when 0 degrees is already confident.
