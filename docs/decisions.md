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

## Corrections, 18 December

- **No duplicates across classes in the real data:**
  - 0 exact copies (file hash) and 0 near-identical images (32x32 thumbnail correlation >= 0.99), for same-patient and for different-patient pairs.
  - Same patient, phase and index in two classes (4494 pairs): correlation median 0.16, max 0.49, so these are two different breasts.
  - The check is `check_cross_class()` in `src/check_format.py`.
- **Split rule:** random split of the patients, 60/20/20 (22/7/7 of 36), at least 2 patients per class in validation and in test, seeds tried from 42 upwards. Decided from patient counts only, before any training. The earlier rule (at least 4 per class) was impossible with 9 ACR5 and 12 ACR4 patients.
- **Why not `StratifiedGroupKFold`:**
  - It gave only 3 different splits over seeds 42 to 141.
  - In all of the first 500 seeds it left 1 ACR4 patient in validation or test.
  - Its stratification balances image proportions, which these 36 patients cannot give anyway. The random split controls what matters here: patients per class.
- **Frozen split:** the split depends only on the patients and their classes, not on the review, because every case keeps at least 3 slices. So it was drawn on 19 December, before the review and any training, and saved in `data/patient_split.csv`.
  - Seed 46: 22 / 7 / 7 patients.
  - Patients per class in train / val / test: ACR2 10/4/3, ACR3 13/3/4, ACR4 6/3/3, ACR5 5/2/2.
  - `split.py --freeze` refuses to overwrite the file. `split.py` without it copies the file into `splits.csv` after the review and never draws again.

## Session 2

- **Grad-CAM target layer:** `layer4[-1]` for ResNet18 (7x7 maps), the last conv block
  for SmallCNN (14x14). Deepest layers that still keep a spatial layout.
- **Grad-CAM limit found while testing:** the gradients are averaged into one weight per
  feature map, so the map can be non-zero in areas the class score never used.
  A map is a hint, not a proof of where the model looked.
- **Frozen backbone:** no weight needs a gradient, so `gradcam()` asks for a gradient on
  the input image; otherwise nothing flows back to the feature maps.
