# Decisions

Each entry: what was decided, and why. Numbers here come from local scripts that print
counts only (no image was viewed).

## Session 1

- **Side letter in the patient field.** 5 ACR3 patients have files with `d` and `g` after
  their number (droite / gauche), 757 files each. Every other file has no letter.
  The patient is the number only (`get_patient_id`), so both sides stay in the same split.
  The slice key includes the letter (class + patient + side + index), otherwise the
  `d` and `g` images with the same index would be mixed up as one slice.
  `data/selection.csv` therefore has an extra `side` column.
- **`e2_all_images` uses every slice, phases after injection only.** Only the lesion
  selection differs from `e2`, so the comparison measures the selection alone.
  W0 is never used for training (no contrast).
- **Validation is always on the selected images**, for every experiment, so all runs are
  compared on the same images.
- **Fake outputs** (`outputs/**/fake/`) are git-ignored so they can never be mistaken
  for real results.
- **Fake review**: `review.py --simulate` (fake data only) writes the choices a perfect
  reviewer would make from the generator's hidden truth, to test the pipeline end to end.
  It refuses to run on real data.
- **Validation loss is unweighted** even when training uses class weights, so validation
  losses stay comparable between runs.
