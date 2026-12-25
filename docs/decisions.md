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

## Session 3

**Lesion review (REAL, finished before any training on real data, not changed since).**
All 1612 slices have a choice.

| Class | Lesion | None | Unsure | Total | Cases | Cases with < 3 lesion + unsure | of which 0 |
|---|---|---|---|---|---|---|---|
| ACR2 | 0 | 426 | 22 | 448 | 17 | 15 | 8 |
| ACR3 | 1 | 529 | 43 | 573 | 20 | 14 | 9 |
| ACR4 | 29 | 250 | 56 | 335 | 12 | 3 | 2 |
| ACR5 | 43 | 155 | 58 | 256 | 9 | 2 | 1 |
| Total | 73 | 1360 | 179 | 1612 | 58 | 34 | 20 |

Cases with fewer than 3 lesion + unsure slices get their 3 highest-scoring slices (34 cases):

| Class | Lesion | Unsure | Added by top-up | Selected slices |
|---|---|---|---|---|
| ACR2 | 0 | 22 | 45 | 67 |
| ACR3 | 1 | 43 | 40 | 84 |
| ACR4 | 29 | 56 | 9 | 94 |
| ACR5 | 43 | 58 | 6 | 107 |
| Total | 73 | 179 | 100 | 352 |

- **Limit 1:** ACR2 and ACR3 have almost no clear lesion (1 slice in total), and many of their
  slices (45 of 67 and 40 of 84) come from the automatic top-up, not from the student's choice.
- **Limit 2:** the model may partly learn whether a lesion is visible rather than the exact ACR
  category. ACR2 and ACR3 could then be hard to tell apart.

**Final split (frozen file, seed 46), selected slices, phases after injection.**
Each cell is train / val / test.

| Class | Images | Slices | Patients |
|---|---|---|---|
| ACR2 | 273 / 119 / 77 | 39 / 17 / 11 | 10 / 4 / 3 |
| ACR3 | 360 / 84 / 91 | 59 / 12 / 13 | 13 / 3 / 4 |
| ACR4 | 342 / 84 / 231 | 49 / 12 / 33 | 6 / 3 / 3 |
| ACR5 | 504 / 146 / 98 | 72 / 21 / 14 | 5 / 2 / 2 |

- **Limit:** one patient gives 76% of the ACR4 test slices and one gives 71% of the ACR5 test
  slices, so the per-case result must be read next to the per-image one.
- **Limit:** no ACR4 validation slice is marked "lesion" (6 unsure, 6 added), against 14 of 33 in
  the test set. Validation and test are not equally difficult.
- The split is kept anyway: it was frozen before the review, and changing it now would be a choice
  made after seeing the data.

**Shortcuts:** none found. Image size, brightness, borders and sharpness have close medians in all
classes. A random forest using only these numbers, tested on patients it has not seen, gets a
macro-F1 of 0.214 (0.179 with size only), no better than guessing among 4 classes (about 0.25).

**No denoising of the model input.** The images are not corrupted, and smoothing could remove small
lesions or their edges. The clip to the 1st-99th percentiles already handles extreme pixels.
Smoothing is used only for the enhancement score.

**Brightness between phases:** the mean intensity is lower in W1 than in W0 (chart
`eda_intensity.png`), although the 99th percentile is higher. The conversion to JPEG probably
rescaled each image, so the difference W1 - W0 is a help for the review, not a measurement of
contrast uptake.
