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

**Shortcuts: two found by the student on the example grid, fixed before any training.** A first check
on size, brightness, borders and sharpness (macro-F1 0.214) had missed them.

1. **Burned-in text** in one bottom corner: right corner or left corner, on every image.
2. **Breast side:** the chest (bright, at the top) is on the left or on the right.

They are the same shortcut: each MRI was cut into two images, one per breast, so the text and the
chest are always in opposite corners. Measured on all 12494 images:

| Class | Chest left (brightness) | Chest right (brightness) | Text left | Text right |
|---|---|---|---|---|
| ACR2 | 2379 | 1195 | 1216 | 2358 |
| ACR3 | 1815 | 2394 | 2340 | 1869 |
| ACR4 | 704 | 1966 | 1967 | 703 |
| ACR5 | 1162 | 879 | 879 | 1162 |

- No image has no text or two texts. Chest and text are opposite on 12418 images (99.4%). The other
  76 are brightness errors (75 in W0 or W1), and no slice is wrong in most of its phases.
- The link with the class is real but partial: ACR2 is mostly chest left (66%), ACR4 mostly chest
  right (74%), ACR3 and ACR5 are mixed (43% and 57% chest left).
- Worse in the selected validation images: **all** ACR4 and ACR5 images (84 and 146) have the chest on the
  right before the fix. (Corrected on 25 December: this line said "left" by mistake.)
- The image width (226 or 227) also gives the side. After resizing, both become 163 pixels wide.

**Fix, in `preprocess()`, so training, evaluation and the app all use it:**
- `orient()`: flips the image if needed, so the chest is always on the left. The side is read from
  the text, which is the same in all phases of a slice, so a slice is never flipped in one phase
  only. Brightness is used only for an image without text.
- `mask_text()`: sets the bottom 18 rows, and 34 rows x 42 columns in both bottom corners, to 0
  (for 226 x 311). The same area on every image, otherwise the mask itself would show which text was
  there. Done before the percentile clip, so the text no longer changes the contrast.

**Check:** random forest that sees only the chest side and the corner text, tested on patients it has
not seen (random guessing: about 0.25).

| Images | Macro-F1 before | Macro-F1 after |
|---|---|---|
| All | 0.371 | 0.240 |
| Selected | 0.278 | 0.273 |

- **Limit:** each class comes from different breasts, and the side is not balanced between classes.
  Orienting removes the direction, not every difference between a left and a right breast (the heart,
  for example, is near the left breast only).
- **Limit:** the margin of the mask can hide a little tissue at the bottom: at most 1.5% of the bright
  pixels of a selected image, 0.03% on average. Tissue already covered by the text is not counted.
- **Checked by the student** on 24 processed images (12 random, 12 difficult): every chest is on the
  left, no text remains, no lesion is hidden.
- **Limit (accepted):** in some difficult cases where the breast reaches the bottom of the image (a few
  ACR3 and ACR4), the bottom-left mask cuts a small part of the edge or tip of the breast.

**No random flip in the augmentation (any level).** All images are now oriented the same way, so a
flip would create an orientation that never appears in validation, test or the app. Rotation,
brightness and contrast stay, plus zoom and shift for "strong".

**Nearly empty images are excluded from every experiment** (`nearly_empty()`, called by
`images_for()`): once the text is hidden, less than 1% of the pixels are brighter than 20 out of 255.
The rule never looks at the class.
- Removed after injection: ACR2 0, ACR3 0, ACR4 1, ACR5 0. The image was not in the selected set.
- The limit is not delicate: that image has 0% such pixels, every other one has at least 9%.

**No denoising of the model input.** The images are not corrupted, and smoothing could remove small
lesions or their edges. The clip to the 1st-99th percentiles already handles extreme pixels.
Smoothing is used only for the enhancement score.

**Brightness between phases:** the mean intensity is lower in W1 than in W0 (chart
`eda_intensity.png`), although the 99th percentile is higher. The conversion to JPEG probably
rescaled each image, so the difference W1 - W0 is a help for the review, not a measurement of
contrast uptake.

## Session 3B: training (REAL, validation only)

**Overfit check:** SmallCNN, frozen ResNet18 and fine-tuned ResNet18 all reach 100% on 20 training
images (5 per class), so the models, loss and labels work.

**e3c uses the unweighted loss**, because e3a (0.243) beat e3b (0.216) on validation macro-F1.

| Experiment | Train images | Best epoch | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 per case (12 cases) |
|---|---|---|---|---|---|---|
| e1_cnn_scratch | 1479 | 4 | 0.439 | 0.273 | 0.335 | 0.208 |
| **e2_resnet18_frozen** | 1479 | 2 | 0.349 | **0.349** | 0.327 | 0.454 |
| e2_all_images | 6548 | 2 | 0.303 | 0.285 | 0.270 | 0.368 |
| e3a_finetune | 1479 | 11 | 0.268 | 0.243 | 0.274 | 0.125 |
| e3b_weighted | 1479 | 4 | 0.219 | 0.216 | 0.214 | 0.181 |
| e3c_augment | 1479 | 10 | 0.289 | 0.264 | 0.267 | 0.359 |
| Always ACR5 (largest train class) | - | - | 0.337 | 0.126 | - | - |

**Final model: `e2_resnet18_frozen`, written before any use of the test set.** It has the best
validation macro-F1 (0.349), the rule fixed at the start. It also has the best macro-F1 per case.
The choice does not change after the test.

- **The result is weak.** Random guessing gives about 0.25. Validation has only 7 patients, and the
  best epoch was chosen on them, so 0.349 is probably optimistic.
- **Accuracy alone would mislead:** e1 has the best accuracy (0.439) but gets no ACR3 or ACR4 image right.
- **Overfitting everywhere:** train accuracy reaches 0.85 to 1.00 while validation stays low. With 22
  training patients, the models probably learn the patients more than the ACR category.
- **Changes that did not help are kept as results:** unfreezing `layer4` and class weights lowered the
  score. Stronger augmentation with weight decay helped a little (0.264 against 0.243), still below e2.
- **Selection:** training on the selected slices beat training on all slices (0.349 against 0.285).
- These gaps come from one seed and 7 patients: they show a direction, not a proof.
- No setting was changed after seeing these results.

## Session 3C: final test (REAL, run once on 25 December)

497 images, 7 patients, 12 cases. Each cell is validation / test.

| Experiment | Accuracy | Macro-F1 | Weighted-F1 | Macro-F1 per case |
|---|---|---|---|---|
| e1_cnn_scratch | 0.439 / 0.147 | 0.273 / 0.131 | 0.335 / 0.096 | 0.208 / 0.183 |
| **e2_resnet18_frozen (final)** | 0.349 / 0.159 | 0.349 / **0.099** | 0.327 / 0.094 | 0.454 / 0.115 |
| e3c_augment | 0.289 / 0.135 | 0.264 / 0.135 | 0.267 / 0.113 | 0.359 / 0.222 |
| Always ACR5 | 0.337 / 0.197 | 0.126 / 0.082 | - | - |

- **The final model does not generalise to new patients.** Its test macro-F1 (0.099) is below random
  guessing (about 0.24 with these class sizes). The ranking of validation is not confirmed either.
- **The final model stays e2.** It was chosen before the test, so a better test score of another
  model changes nothing.
- e2 predicts ACR3 for 362 of the 497 test images. It recognises no ACR5 image.
- One ACR4 patient gives 175 of the 231 ACR4 test images, so one patient weighs a lot.
- **Checked that this is not a bug:** the class in the name matches the folder for every selected image,
  e2 gets 0.707 accuracy on its own training images with the same evaluation code, and the app gives
  the same scores as `evaluate.py` on 12 real images.

**Grad-CAM, described by the student (not a medical reading):** large blobs, never on the masked corners,
rarely exactly on an apparent lesion, sometimes on the chest even for correct predictions. Maps of
correct and wrong predictions look alike. Details in the report, section 8.

## Session 4A: report

- **Random baseline** (`evaluate.py --baselines`, saved in `outputs/results/real/baselines/chance.json`): each
  class is guessed with probability 1/4, 10000 simulated draws from the saved class counts only. No model and
  no image is used. Macro-F1: 0.246 in validation, 0.237 on the test. Per case (12 cases): 0.229 on average,
  and 95% of the draws are between 0 and 0.50, so no per-case score is clearly better than chance.
- **Shortcut check, data used:** "All" = the 12494 images of the 36 patients, W0 to W7, so validation and test
  patients are included. "Selected" = the 2409 selected images. The check only sees 3 numbers per image
  (chest side, text left, text right), before any ACR model was trained.
- **Shortcut check, why 0.240 after the fix:** the 3 inputs are continuous (`side_stats()` in `src/eda.py`).
  "Before" is measured on the raw image, "after" on the 224x224 image without its black side bands. After the
  fix both text shares are exactly 0 on every image, but the brightness contrast of the top corners still
  varies (12494 distinct values, median -0.609, negative on 99.4%). So the forest gets one varying input that
  no longer gives the class: chance is 0.246 with these class sizes. Always answering one class would give
  0.07 to 0.13. The forest was not refitted for this explanation.
- **Example grid** (`eda_examples.png`): now drawn after preprocessing, so the corner text is hidden.
- **Marks of the selected slices** (lesion / unsure / added automatically), from `selection.csv` and `splits.csv`:

| Class | Train | Validation | Test |
|---|---|---|---|
| ACR2 | 0 / 12 / 27 | 0 / 8 / 9 | 0 / 2 / 9 |
| ACR3 | 1 / 35 / 23 | 0 / 7 / 5 | 0 / 1 / 12 |
| ACR4 | 15 / 34 / 0 | 0 / 6 / 6 | 14 / 16 / 3 |
| ACR5 | 32 / 37 / 3 | 10 / 11 / 0 | 1 / 10 / 3 |

- One ACR5 patient gives 189 of the 504 ACR5 training images.
- **Recomputed on the images (numbers only):** 59.7% of the 12494 images reach 255 (the first estimate in 1A was
  55%). On 300 random slices, the 99th percentile of W1 to W7 is 1.15 to 1.20 times the one of W0, and
  neighbouring phases after injection correlate at 0.95 (median).
- **Checks of the report numbers:** `docs/verification_rapport.md`.
