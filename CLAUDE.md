# Breast MRI classification (ACR2 / ACR3 / ACR4 / ACR5)

Academic project: Projet semestriel 4, Sujet 1, Dr.Ing Rihab Laajili, Polytechnique Sousse.
- **Deadline: Friday 1 January 2027** on Google Classroom, -1 point per day late.
- Oral defence during exam week, with a live demo.
- One student, working alone. He knows Python, ML and some computer vision (YOLO), but is not an expert.
- Machine: RTX 3050, 4 GB VRAM. Everything runs locally.
- **The real dataset arrived on 17 December** and is in `data/raw/`. Sessions 1 and 2 still build and test the code on small fake images, which Claude is allowed to view. Session 3 uses the real data.
- Full requirements: `docs/cahier_des_charges.pdf`. If this file and the PDF disagree, the PDF wins.

## How to work (read this first, every time)

When the user says "start the next session" (or "start the next step", same meaning):
1. Read **Progress** at the bottom. Continue from the first unchecked part.
2. Say in 3 lines what you will do, then do all parts of that session in order without asking for approval between them. Stop only where the plan says **STOP**, or if you are blocked.
3. After each part (1A, 1B...): run its check, tick it, write at most 2 lines in Progress, commit **locally**. Do not push.
4. At the end of the session, print a **review report** and wait. The user has it checked before pushing. It contains:
   - what was built, file by file, one line each
   - the real output of `pytest` and of the main commands (short, not paraphrased)
   - the results table, if there is one, marked FAKE or REAL
   - anything that differs from this plan, and anything not working or not verified
   - the output of `git status --short` and `git ls-files`, with any patient ID masked
5. If the user sends corrections: fix them, rerun the checks, commit, and show a short updated report.
6. When the user says "approved": check that no data, model or private figure is tracked by git, update Progress, commit, push to `origin`, and tell him he can `/clear`.

**Saving context**
- Read only the files you need. Do not re-read files you just wrote.
- Training prints one line per epoch to a log file, not to the terminal. Read only the final summary.
- If the context is getting full, finish the current part, update Progress, commit locally and tell the user to `/clear` and say "start the next session". Work resumes at the next unchecked part.

## Rules that are never broken

**Data confidentiality (required by the cahier des charges)**
- Never open or view a real image, or a figure containing one. Viewing sends it to an external service. Run local scripts and read only numbers. Fake images may be viewed.
- Never print real filenames, patient IDs or DICOM headers. Print masked patterns (letters become `A`, digits become `9`).
- Never upload the real data anywhere (Colab, Kaggle, Drive, GitHub).
- `.gitignore` is created and committed before anything else. Never use `git add -f`.
- Figures containing MRI images go in `outputs/private/` (git-ignored). Charts without images go in `outputs/figures/`.
- The report must show MRI examples and Grad-CAM maps, so the final Word/PDF report contains real images: it goes in `report/private/` (git-ignored) and is submitted only on Google Classroom. `rapport.md` on GitHub only contains links to those figures, never the images.

**Scientific rigour**
- Split by **patient**, never by image.
- Augmentation and class weights use the **train set only**.
- Choose models with **validation macro-F1**. The test set is used once, at the end.
- **Results from fake images never appear in the report, README or slides.** Never invent or adjust a number. Poor real results are reported honestly.
- Fixed seed (42) for Python, NumPy and PyTorch, deterministic settings where possible, exact versions in `requirements.txt`.

**Simplicity**
- Short functions, clear names, comments that explain *why*. The student will learn this code afterwards and must be able to explain it.
- Code and comments in English, report in French.
- Do not add: PyTorch Lightning, Hydra, Docker, FastAPI, a database, ensembles, Vision Transformers, GANs, automatic hyperparameter search.

## The real dataset

Filename pattern: `ACR{class}_{patient}_W{phase}_{index}`, for example `ACR3_99_W4_7` (invented example).

| Class | Images | Patients |
|---|---|---|
| ACR2 | 3574 | 17 |
| ACR3 | 4209 | 20 |
| ACR4 | 2670 | 12 |
| ACR5 | 2041 | 9 |

Total 12494 images, largest/smallest class about 2.1. **Checked in 1A (numbers only):**
- **36 distinct patients**, 22 of them in two classes, so 58 cases. **1612 slices.**
- All 12494 filenames match the pattern, and the class in the name always matches the folder.
- **Side letters:** 5 ACR3 patients have `d` or `g` after their number (droite / gauche, 757 files each). The patient is still the number only. The slice key includes the letter.
- **Missing phases:** 56 cases have W0 to W7. One case has only W4 to W7 and one has W1, W2, W5, W6, W7, so **2 cases have no W0**: their slices get no score and are reviewed on the early phase only. 11 of the 1612 slices miss a phase that their case has.
- Images are 226 or 227 x 311, 8-bit grayscale JPEG. All phases of a slice have the same size.
- W0 is darker at the 99th percentile than the phases after injection (ratio 1.14 to 1.19), and W1 to W7 correlate at 0.94 to 0.95 with each other. So W0 is treated as the only phase before injection and the subtraction is used. About 60% of images reach 255 (recomputed in 4A) (the conversion probably cut the brightest values).
- **No duplicates across classes:** 0 exact copies (file hash) and 0 near-identical images (thumbnail correlation >= 0.99), for both same-patient and different-patient pairs. For the same patient, phase and index in two classes, the correlation is at most 0.49 (two different breasts).

**Split rule (decided 18-19 December, from patient counts only, before any training):** random split of the 36 patients, 60/20/20 (22/7/7 patients), at least 2 patients per class in validation and in test. Seeds are tried from 42 upwards and the first that works is kept: **seed 46**. The split is **frozen** in `data/patient_split.csv` (patient, split; git-ignored), drawn before the review because it depends only on the patients and their classes. `data/splits.csv` is copied from it after the review and a new split is never drawn. `StratifiedGroupKFold` was dropped: it gave only 3 different splits over 100 seeds and always left 1 ACR4 patient in validation or test.

**Confirmed by the professor (18 December):**
- The second field is the patient. The same number in two classes **can be the same patient**, because each breast can have its own ACR class. So the same number always goes in one split.
- `W0` to `W7` are the time phases of the dynamic MRI, before and after contrast injection.
- The last number is the index of the image after DICOM to JPEG conversion and separation of the two breasts. One image shows one breast.
- The lesion is **not visible on every image**. It depends on the slice, the phase and the breast. **The student must identify the images that contain it** (see "Lesion selection").

**Checked in 1A:** `W0` is the only phase before injection, and the same index shows the same slice and breast in every phase (see the numbers above).

**Vocabulary used in the code**
- *patient*: the second field. Used for the split.
- *case*: class + patient. Used for selection and for the per-patient result.
- *slice*: class + patient + side letter + index, across all its phases.

Images of one patient look very similar, so always report patients as well as images.

## Lesion selection (done by hand by the student)

The professor asked the student to identify the images that really contain the lesion. This is a yes/no choice per slice. **No boxes and no outlines:** segmentation is a different subject.

Lesions usually become brighter after contrast injection, so comparing a phase after injection with `W0` helps to find them. The lesion should stay at about the same place in all phases, so each **slice** is reviewed once and the choice applies to all its phases.

1. `select_slices.py`: for each slice, subtract `W0` from an early phase after injection (`W1` or `W2`), smooth slightly, and compute an enhancement score (a high percentile of the positive difference inside the breast). The score is only a help. The script never removes a slice by itself.
2. `review.py` (local matplotlib window, keyboard only): goes through **every** slice one by one and shows `W0`, the early phase and the difference side by side.
   - Keys: `L` lesion visible, `N` no visible lesion, `U` unsure, `B` go back.
   - Saves after each slice, can be stopped and resumed, shows progress.
   - Random order. **Hides the class and patient number**, so the choice is not influenced by the label.
3. Output `data/selection.csv`: class, patient, index, choice (lesion / none / unsure), score.
4. Selected slices: lesion + unsure. If a case ends with fewer than 3 slices, its 3 highest-scoring slices are added, so no patient disappears. Report how many cases needed this.
5. Training and evaluation use the selected slices, phases after injection only. The class always comes from the folder name.

- The review is finished **before** any training on real data, and never changed after seeing model results.
- Limits to write in the report: selected by a student, not a radiologist. Vessels and normal tissue also become brighter. ACR2 cases may have no clear lesion. JPEG conversion may have changed intensities.
- If brightness is not comparable between phases, or indexes do not match, do not use the subtraction: tell the user, and review the early phase only.

## Technical choices

| Topic | Choice | Why (for the oral) |
|---|---|---|
| Framework | PyTorch + torchvision, CUDA build | Standard, pretrained models included |
| Approach 1 | Small CNN, 4 conv blocks | Simple baseline learned only from our data |
| Approach 2 | ResNet18 (ImageNet), frozen, new 4-class head | Small, suited to limited data and 4 GB VRAM |
| Approach 3 | Fine-tuning ResNet18 in stages | Measures each change separately |
| Main metric | Macro-F1 | All classes count equally, even rare ones |
| Tracking | MLflow, local, `sqlite:///mlflow.db` | Recommended by the professor |
| Explainability | Grad-CAM written by hand (~40 lines) | Can be explained line by line |
| App | Streamlit | Listed in the cahier des charges |

- 4 GB VRAM: 224x224 images, batch size 32, mixed precision. If memory runs out, use 16 for **all** experiments so they stay comparable.
- About 12500 images: if loading is slower than the GPU, save the preprocessed 224x224 images once in `data/cache/` and train from there.
- Other libraries: numpy, pandas, scikit-learn, matplotlib, pillow, pyyaml, pytest. Add pydicom only if the real images are DICOM.

## Structure

```
configs/        one YAML per experiment
data/fake/      generated images              (git-ignored)
data/raw/       real ACR2/ ACR3/ ACR4/ ACR5/  (git-ignored)
src/
  make_fake_data.py   fake dataset, for testing the code only
  data.py             load_image, get_patient_id, preprocessing, augmentation, Dataset
  eda.py              statistics and figures
  select_slices.py    enhancement score to help the review
  review.py           local window to mark slices with a visible lesion
  split.py            patient-level split, frozen in data/patient_split.csv
  models.py           SmallCNN, build_resnet18
  train.py            python -m src.train --config configs/x.yaml
  evaluate.py         metrics, confusion matrix, comparison table
  gradcam.py
  predict.py          load the final model, predict one image (used by the app)
app.py          Streamlit app
tests/
models/         checkpoints                   (git-ignored)
outputs/figures/   outputs/private/ (git-ignored)
docs/           cahier des charges, decisions.md, code_guide.md, oral_notes.md, experiments.csv
report/rapport.md     report/private/ (git-ignored, final Word/PDF)
```

- `load_image()` and `get_patient_id()` are the only two functions that depend on the format of the real data. Keep them isolated.
- Every script takes `--data fake` or `--data real`. Splits, checkpoints, figures and MLflow experiments are stored separately for each.
- Training, evaluation and the app use the same preprocessing function.

---

# The plan: 4 sessions

## Session 1 - The whole training pipeline, on fake data
*Cahier des charges: parties A, B, C, E (code). Real data is only used for the format check in 1A.*

**1A. Setup**
- Structure, virtual environment, `requirements.txt`, git, `.gitignore` (`data/`, `models/`, `outputs/private/`, `report/private/`, `mlflow.db`, `mlruns/`, `mlartifacts/`).
- Install the CUDA build of PyTorch and check that the RTX 3050 is detected.
- `.claude/settings.json` denies reading `data/raw/**`, `outputs/private/**` and `report/private/**`.
- Order matters: `.gitignore` and `.claude/settings.json` first, then run `git check-ignore data/raw` to prove the data is ignored, then the first commit.
- Format check of the real data with a local script, text output only: folder names, number of images per class, extensions, dimensions, subfolders, **masked** filename patterns. Write `load_image()` and `get_patient_id()` for this format.
- Parse every filename with one strict regex. Report how many do not match, whether the class in the name matches the folder, the real number of patients per class, how many patient numbers appear in several classes, and the phases and indexes per case. Check that each slice exists in all phases and that brightness is comparable between `W0` and the other phases (numbers only). **STOP** only if many files do not match the pattern.
- `make_fake_data.py`: same folder and filename format as the real data, 4 classes, about 12 patients per class, 6 slices, phases W0 to W3, uneven class sizes, some patient numbers shared between classes. A simple shape that differs by class appears only on some slices and only after `W0`, plus noise.

**1B. Data code**
- `eda.py`: images and patients per class, images per patient, sizes, formats, intensities, quality (corrupted, nearly empty or blurry images), exact duplicates (file hash). Charts plus a grid of examples (private).
- `select_slices.py` and `review.py`, as described in "Lesion selection". Test on fake data that slices containing the shape get the highest scores.
- The user tests `review.py` on fake data himself before starting on the real images.
- `split.py`: random split by patient, following the split rule in "The real dataset" (60/20/20, at least 2 patients per class in validation and test). `--freeze` draws it once into `patient_split.csv`; without it, `splits.csv` is copied from the frozen file.
- Preprocessing: grayscale, chest oriented to the left, burned-in text masked (both added in 3A), clip to the image's 1st-99th percentiles, scale to 0-1, resize to 224x224 with padding, 3 channels, ImageNet normalisation.
- Light augmentation, train only: rotation up to 10 degrees, small brightness/contrast change. No flip (changed in 3A, agreed with the user: images are oriented, chest top left).
- Tests: no patient or duplicate in two splits, all classes in every split, same seed gives the same split.

**1C. Models and training**
- `SmallCNN`: 4 blocks (Conv 3x3, BatchNorm, ReLU, MaxPool) with 32, 64, 128, 256 filters, global average pooling, dropout, linear layer.
- `build_resnet18(unfreeze)`: frozen backbone, or `layer4` unfrozen. Frozen BatchNorm layers stay in `eval()` mode, otherwise their statistics still change.
- `train.py`: cross-entropy, AdamW, mixed precision, early stopping, best checkpoint on validation macro-F1. The checkpoint stores config, class order and preprocessing parameters. For every run, MLflow logs: architecture, all hyperparameters, preprocessing and augmentation used, loss and accuracy curves (train and validation), validation metrics, and a short written observation.

| Config | What it is |
|---|---|
| `e1_cnn_scratch` | Approach 1 |
| `e2_resnet18_frozen` | Approach 2 |
| `e2_all_images` | Same as e2, trained on **all** images, evaluated on the same selected validation images. Shows the effect of the selection |
| `e3a_finetune` | e2 + unfreeze `layer4`, small learning rate (1e-4, head 1e-3) |
| `e3b_weighted` | e3a + class-weighted loss |
| `e3c_augment` | best of e3a/e3b + stronger augmentation (small zoom and shift) and weight decay |

**1D. Evaluation**
- `evaluate.py`: accuracy, precision/recall/F1 per class, macro-F1, weighted-F1, confusion matrix, score of always predicting the largest class. Also one extra result per patient: average the scores of all images of a patient within a class, then predict (a *case*). Validation by default. The test set requires `--final`.
- Comparison table with validation and test in separate columns. Export MLflow runs to `docs/experiments.csv` with the observations (real runs only).

**Done when:** tests pass, and all 6 configs train and evaluate on fake data from start to finish.

## Lesion review - Done by the user, between sessions 1 and 3
- The user runs `select_slices.py` then `review.py` on the real data, a few hundred slices at a time. Session 2 can run in parallel.
- Claude never opens the images. It may read the counts in `data/selection.csv`.
- If this is the only unchecked item before session 2, continue with session 2.

## Session 2 - Grad-CAM, app and everything that needs no data
*Parties D and F (code), section 5.*

**2A. Grad-CAM:** `gradcam.py` with hooks on the last block of `layer4`, or the last conv block for `SmallCNN`.

**2B. App:** upload an image, display it, show the predicted class, 4 scores and the Grad-CAM overlay. Permanent message "Prototype académique. Non destiné au diagnostic médical." State that the model expects a phase after contrast injection, one breast per image. Load the model once, never train, clear error for an invalid file, do not save uploads. Check that it predicts the same as `evaluate.py`.

**2C. State of the art** (in French, in the report): at least 3 papers from the PDF. Really open each one. If one is not accessible, say so and do not summarise from memory. Table: problem, architecture, dataset, metrics, results, contributions, limits. Separate **binary** (benign/malignant) from **multiclass ACR/BI-RADS** work.

**2D. Report and README skeleton:** every section of 6.2, with the method, preprocessing, architectures and app already written. Justify every choice: each type of layer in the CNN, the loss, the optimizer, the main hyperparameters, why ResNet18, and the training strategy. Results marked `[À COMPLÉTER]`.

**Done when:** the app runs with a fake-data model and only the parts that depend on real results are missing.

## Session 3 - Real data and real results
*Parties A to E, for real. **Starts only when `data/raw/` contains the real images.***

**3A. Adapt and explore**
- Confirm that `load_image()` and `get_patient_id()` work on every real image.
- Check for shortcuts: if image size, borders or brightness differ clearly between classes, the model could learn that instead of the tissue. Report it.
- Run `eda.py`. **STOP:** the user looks at the example grid and describes anything strange (text, black borders, different views).
- Adjust preprocessing only if there is a reason, and write it in `docs/decisions.md`. Justify using or not using denoising.
- **STOP** if the review is not finished. Then report lesion / none / unsure counts per class and per case, from `data/selection.csv`.
- Run `split.py` (it reuses the frozen `data/patient_split.csv`) and the tests. Report images **and** patients per class in each split. Very few patients in a set is a limitation to write down.

**3B. Train**
- Check that the model can overfit about 20 training images, to detect bugs.
- Run e1, e2, e2_all_images, e3a, e3b, e3c. If classes are balanced, replace e3b with a learning-rate comparison.
- Choose the final model with validation macro-F1 and write the reason in `docs/decisions.md` **before** using the test set. A change that did not help is still a valid result.

**3C. Final test**
- Run `evaluate.py --final` once on e1, e2 and the best e3. The chosen model does not change afterwards.
- Grad-CAM on at least 2 correct images per class where possible, and at least 4 errors. **STOP:** the user describes where the model looks.

**Done when:** all real results and figures exist and the app uses the final real model.

## Session 4 - Finish and submit
*Sections 6 and 7.*

**4A. Report:** fill every `[À COMPLÉTER]` with real results. Analyse best and worst classes, confusions (neighbouring errors like ACR3/ACR4 versus serious ones like ACR5 predicted as ACR2), influence of the imbalance, overfitting **and** underfitting from the curves, impact of each Approach 3 change, Grad-CAM limits (a map is not a medically validated lesion location), limits of the lesion selection, difficulties, perspectives. Mention the use of AI tools. Cite the sources and licences of the pretrained model and libraries. Check every number against its source. Convert to Word or PDF with a script that inserts the private figures, into `report/private/`. The user checks the pages himself.

**4B. Submission check:** finish the README, test installation in a fresh environment, check the whole git history for images or patient IDs, go through the cahier des charges line by line and list anything missing. Package for Google Classroom: code, final report, final model with its preprocessing parameters, app, GitHub link, plus `data/selection.csv`, `data/patient_split.csv` and `data/splits.csv` so the results can be reproduced. These CSV files are never put on GitHub. Check that the app runs from the package.

**4C. Learning material:** `docs/code_guide.md` explains each file in simple words, in the order data moves through the project. `docs/oral_notes.md` has about 30 likely professor questions with short answers using the real results.

**Done when:** the package is ready to submit.

## After submission - Understand the project
When the user says "teach me the project": go through `docs/code_guide.md` one file at a time, in simple words. After each file ask 2 questions and correct the answers. Finish with a mock oral exam and the slides for the defence, covering every point of section 8, and a rehearsal of the live demo.

---

# Progress

**Patient ID rule:** second field of the filename, same number = same patient (see "The real dataset")
**Lesion review:** finished 25 Dec (73 lesion / 1360 none / 179 unsure), never changed afterwards
**Final model:** `e2_resnet18_frozen` (validation macro-F1 0.349), chosen before the test, never changed afterwards

- [x] 1A Setup — venv (torch 2.14.1+cu126, RTX 3050 OK), real format: 0 bad names, 36 patients (22 in 2 classes), ACR5 only 9 patients, 5 ACR3 patients have d/g side letter, 2 cases without W0.
  Phases same size, post phases 15-19% brighter at p99 than W0: subtraction usable (see docs/decisions.md).
- [x] 1B Data code — eda, select_slices (fake: lesion slices all score above others), review (keys/back/resume checked headless; user still to test by hand), split, preprocessing, augmentation, 10 tests pass.
  Split: random by patient 60/20/20, >=2 patients per class in val/test, real split frozen (seed 46) in data/patient_split.csv. No cross-class duplicates.
- [x] 1C Models and training — SmallCNN, ResNet18 (frozen BN kept in eval), train.py (AMP, AdamW, early stop, MLflow, curves). All 6 configs train on fake.
  Same seed gives identical epoch logs. e3c `class_weights` must be set to the e3a/e3b winner in 3B.
- [x] 1D Evaluation — evaluate.py: per-class metrics, macro/weighted-F1, confusion matrix, majority baseline, per-case result, --final for test, --compare, --note, --export (real only).
  Session 1 approved and pushed on 19 Dec (14 tests pass). Before the real review: the user tests review.py by hand on fake data.
- [x] Lesion review by the user (real data) — 34 of 58 cases topped up, 352 slices selected (see docs/decisions.md).
- [x] 2A Grad-CAM — src/gradcam.py: hooks on layer4[-1] / last SmallCNN block, works with a frozen backbone; `python -m src.gradcam --name X` saves correct+error grids to outputs/private/.
  Fake: e2 8 correct + 4 errors, e1 8 + 2 (only 2 errors exist). Streamlit added to requirements.
- [x] 2B App — src/predict.py (FINAL_MODEL constant, set in 3B) + app.py; same scores as evaluate.py (test, atol 1e-5), red banner when the model is FAKE.
  Checked in the browser on a fake ACR4 image (pred ACR4, Grad-CAM on the shape) and on a broken file (clear error).
- [x] 2C State of the art — report/rapport.md section 2: articles 1-3 read in full text (all binary), comparison table.
  Article 4 added from its abstract (given by the user): trained on BI-RADS but evaluated benign/malignant only. No article reports per-ACR results.
- [x] 2D Report and README skeleton — report/rapport.md: all 11 sections of 6.2, method/architectures/app written and justified, results [À COMPLÉTER]. README in French.
  Session 2 approved and pushed on 19 Dec (17 tests pass). Next: lesion review by the user, then session 3.
- [x] 3A Adapt and explore (real data) — EDA, splits and docs done. Two shortcuts found by the user (corner text, breast side) fixed in preprocess() with orient() and mask_text(), checked by eye.
  No random flip any more; 1 nearly empty image (ACR4, not selected) excluded by content. No denoising.
- [x] 3B Train (real data) — val macro-F1: e1 0.273, e2 0.349, e2_all 0.285, e3a 0.243, e3b 0.216, e3c 0.264 (chance ~0.25). Strong overfitting.
  Final model e2, reason in docs/decisions.md. Test set NOT used yet: 3C runs --final on e1, e2 and e3c (best e3).
- [x] 3C Final test (real data) — done ONCE, never rerun: test macro-F1 e1 0.131, e2 0.099, e3c 0.135 (chance ~0.24). App checked with e2.
  Grad-CAM described by the user (report section 8). Session 3 approved and pushed on 25 Dec (23 tests pass). Next: session 4.
- [x] 4A Report — rapport.md complete, src/build_report.py makes report/private/rapport.docx (16 figures, 35 pages), numbers checked in docs/verification_rapport.md.
  Example grid redrawn after preprocessing; random baseline saved (chance.json). README results still to fill in 4B.
  4A approved and pushed on 25 Dec (24 tests pass). Final reading of the Word report by the user still to do. Next: 4B.
- [x] 4B Submission check — README done, clean install OK (GPU and CPU), no image or real filename in the history, `python -m src.make_submission` builds submission/classification_IRM.zip (46 MB).
  Rerun it after any change to the report or docs. 4B approved and pushed on 25 Dec (26 tests pass). To do by the user: invite the professor, final reading of the Word report. Next: 4C.
  **Repo public, agreed by the professor: never add images, dataset files, the final model, the Word report or patient numbers.**
- [x] 4C Learning material — docs/code_guide.md (English) and docs/oral_notes.md (French, 34 questions, git-ignored). All numbers and 35 code extracts checked by script.
  4C approved on 26 Dec, small corrections made, Word report and zip rebuilt (code guide included). Next: the user submits on Google Classroom.
