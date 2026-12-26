# Code guide

This guide explains the code in the order the data moves: from the raw image to the app.
Key words have the French term in brackets, because the oral is in French.
The code extracts are copied from the real files. `...` means that some lines were left out.

---

# Overview (read this page first)

**Goal.** Put one breast MRI image (IRM mammaire) into one of 4 classes: ACR2, ACR3, ACR4 or ACR5.
ACR is a scale of suspicion: ACR2 is benign (bénin), ACR5 is very suspicious.

**The path of the data**

```text
raw image            data/raw/ACRx/*.jpg          src/data.py
   |                 look for problems            src/eda.py
   v
slice selection      data/selection.csv           src/select_slices.py, src/review.py
   v
split by patient     data/splits.csv              src/split.py
   v
preprocessing        224 x 224, 3 channels        src/data.py
   v
models               SmallCNN or ResNet18         src/models.py
   v
training             models/real/<name>.pt        src/train.py + configs/*.yaml
   v
evaluation           outputs/results/real/*.json  src/evaluate.py
   v
Grad-CAM             heat map on the image        src/gradcam.py
   v
app                  streamlit run app.py         src/predict.py, app.py
```

**The numbers to know by heart**

| What | Value |
|---|---|
| Images / slices / patients | 12494 / 1612 / 36 |
| Slices selected by the review | 352 |
| Patients in train / validation / test | 22 / 7 / 7 |
| Images in train / validation / test | 1479 / 433 / 497 |
| Final model | `e2_resnet18_frozen` |
| Its macro-F1 in validation | 0.349 (chance: 0.246) |
| Its macro-F1 on the test | 0.099 (chance: 0.237) |

**The result in one sentence.** The pipeline works from start to finish, but the final model does not
work on new patients: it does not generalise (il ne généralise pas).

**Words used everywhere**

- **Patient** (patiente): the number in the filename. One person.
- **Slice** (coupe): one flat image through the breast. The same slice exists in several phases.
- **Phase** (phase): the moment of the picture. `W0` is before the contrast product, `W1` to `W7` are after.
- **Case** (cas): one class + one patient. A patient can have two cases, because each breast can have
  its own class.
- **Model** (modèle): a function with many adjustable numbers. It takes an image and gives 4 scores.
- **Weights** (poids): these adjustable numbers. Training means finding good values for them.
- **Macro-F1**: the main score, from 0 (bad) to 1 (perfect). Each class counts the same. See section 9.
- **Chance** (hasard): the score of random answers. A useful model must do better.
- **Tensor** (tenseur): a table of numbers with several dimensions, used by PyTorch.
- **PyTorch**: the Python library we use to build and train the models.

**Fake or real.** Every script takes `--data fake` or `--data real`. Fake images are drawings made by
the computer. They only test the code. Only real results are in the report.

---

# 1. Raw image: `src/data.py` (first part)

**Role.** Reads the images and understands their filenames.
It is the only file that knows the format of the real data.

**In:** the JPEG files of `data/raw/`.
**Out:** a table with one row per image (path, class, patient, side, phase, index).

**Main functions**
- `parse_name(path)`: cuts the filename into fields.
- `get_patient_id(path)`: returns the patient number only.
- `load_image(path)`: opens one image as a 2D table of gray values.
- `list_images(data)`: builds the table of all images.

**Lines to explain**

From `src/data.py`:
```python
NAME_RE = re.compile(r"^ACR([2-5])_(\d+)([dg]?)_W(\d+)_(\d+)$")
```
This is a regular expression (expression régulière): a pattern that text must follow. The parts in
brackets are the fields: class, patient, optional side letter, phase, index. `\d+` means "one or more digits".
`^` and `$` mean that the whole name must match, not only a part of it.

From `src/data.py`:
```python
def load_image(path):
    """Load one image as a 2D float32 grayscale array (the real data is 8-bit JPEG)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32)
```
`"L"` means gray levels (niveaux de gris), from 0 (black) to 255 (white). `float32` means decimal
numbers, needed for the calculations later.

From `src/data.py`:
```python
    # slice = class + patient + side + index, across all phases
    df["slice_id"] = (df["folder_cls"] + "_" + df["patient"].astype(str) + df["side"]
                      + "_" + df["index"].astype(str))
```
The phase is not in the slice name. So all phases of one slice share the same name, and one choice in
the review applies to all of them.

**Why this way.** If the format of the data changes, only this file changes. The class comes from the
folder. All 12494 names match the pattern and agree with their folder.

**Common mistake.** Treating the same number in two classes as two patients. It is the same person with
two breasts. 22 of the 36 patients are in this situation.

---

# 2. Looking for problems: `src/eda.py`

**Role.** Counts images, checks quality and searches for shortcuts.
EDA means exploratory data analysis (analyse exploratoire): looking at the data before training.

**In:** all images.
**Out:** numbers in the terminal, charts in `outputs/figures/`, image grids in `outputs/private/`.

**Main functions**
- `image_stats(path)`: size, brightness, sharpness and file hash of one image. A hash (empreinte) is a code
  computed from the file: two identical files have the same one.
- `side_stats(img, name)`: where the chest is and where the text is.
- `side_only_f1(df, name)`: can we guess the class from the side and the text only?

**Lines to explain**

From `src/eda.py`:
```python
    pred = cross_val_predict(model, df[[f"{c}_{name}" for c in SIDE_FEATURES]], df["folder_cls"],
                             groups=df["patient"], cv=GroupKFold(5))
    return f1_score(df["folder_cls"], pred, average="macro")
```
A shortcut (raccourci) is a detail that gives the class without looking at the tissue. Here a small
model, a random forest (forêt aléatoire, many decision trees that vote), sees only 3 numbers: the side
of the chest and the text in the two bottom corners. `GroupKFold` cuts the patients into 5 groups and
always tests on patients that were not learned.

**What we found.** The student saw two shortcuts by eye on the example grid: a text burned into a
bottom corner, and the side of the breast. They were removed before any training.

| Images | Macro-F1 before | Macro-F1 after |
|---|---|---|
| All | 0.371 | 0.240 |
| Selected | 0.278 | 0.273 |

Chance is about 0.25 here. After the correction, side and text no longer help to guess the class.

**Why this way.** If a model used the text, it could get a good score for a bad reason.

**Common mistake.** Trusting only averages. Size, brightness and borders looked normal. The shortcuts
were found only by looking at the images.

---

# 3. Slice selection, the score: `src/select_slices.py`

**Role.** Gives each slice an enhancement score (score de rehaussement).
The score only helps the human review. It never removes a slice.

**In:** the image before injection (`W0`) and the first phase after (`W1`).
**Out:** `data/scores.csv`, one row per slice.

Contrast product (produit de contraste): a liquid injected in the blood. Lesions often take more of it
and become brighter. A lesion (lésion) is an abnormal area.

**Main functions**
- `difference(w0, early)`: image after minus image before, slightly blurred.
- `breast_mask(w0)`: finds the breast, to ignore the black background.
- `enhancement_score(w0, early)`: one number for the slice.
- `score_slices(df)`: does it for all slices.

**Lines to explain**

From `src/select_slices.py`:
```python
    return gaussian_filter(early - w0, sigma=2)
```
A Gaussian filter (filtre gaussien) is a soft blur. It removes small random dots, which would look like
enhancement.

From `src/select_slices.py`:
```python
    diff = np.clip(difference(w0, early), 0, None)
    mask = breast_mask(w0)
    return float(np.percentile(diff[mask], 99)) if mask.any() else 0.0
```
Line 1 keeps only the pixels that became brighter. Line 2 keeps only the breast. Line 3 takes the 99th
percentile (percentile): the value that 99% of the pixels do not exceed.

**Why this way.** The maximum would depend on one single pixel. The average would hide a small lesion.
The 99th percentile is between the two.

**Common mistake.** Calling the score a medical measure. Vessels and normal tissue also become brighter,
and the JPEG conversion probably changed the brightness of each image.

---

# 4. Slice selection, the human choice: `src/review.py`

**Role.** A window to say, slice by slice, if a lesion is visible.
The student did this for all 1612 slices, before any training on real data.

**In:** `data/scores.csv` and the images.
**Out:** `data/selection.csv` with the choice: lesion, none or unsure.

**Main functions**
- `Reviewer.show()`: draws W0, the early phase and the difference, side by side.
- `Reviewer.on_key(event)`: reads the key (L, N, U, or B to go back) and saves.
- `Reviewer.next_unreviewed(start)`: finds the next slice, so the work can stop and restart.

**Lines to explain**

From `src/review.py`:
```python
        # Random but fixed order, so classes and patients are mixed.
        self.scores = scores.sample(frac=1, random_state=42).reset_index(drop=True)
```
The order is random, and the window hides the class and the patient. So the choice cannot be influenced
by the label (étiquette, the true class). This is a blind review (lecture en aveugle).

From `src/review.py`:
```python
        self.selection[COLUMNS].to_csv(self.out_path, index=False)  # save after every slice
```
Nothing is lost if the window closes.

**The rule after the review** is in `src/data.py`:
```python
    keep = set(sel.loc[sel["choice"].isin(["lesion", "unsure"]), "slice_id"])
    topped_up = 0
    for _, g in sel.groupby("case_id"):
        if len(keep & set(g["slice_id"])) < MIN_SLICES_PER_CASE:
            keep |= set(top_slices(g))
            topped_up += 1
    return keep, topped_up
```
We keep "lesion" and "unsure". If a case has fewer than 3 slices, its 3 slices with the best score are
added. `|=` adds elements to a set. So no patient disappears.

**Result:** 73 lesion, 1360 none, 179 unsure. 34 cases of 58 needed extra slices. 352 slices are kept.

**Why this way.** The professor said that the lesion is not visible on every image. The lesion stays at
about the same place in all phases, so one choice per slice is enough.

**Common mistake.** Changing the selection after seeing the results. That would be adjusting the data to
get a better score. The review was never changed.

---

# 5. Split by patient: `src/split.py`

**Role.** Puts each patient in one set only: train, validation or test.
The draw was done once, then frozen in a file.

- **Train set** (ensemble d'entraînement): the images the model learns from.
- **Validation set** (ensemble de validation): used to compare the models and choose one.
- **Test set** (ensemble de test): used once at the end, on patients never used before.

**In:** the list of patients and their classes.
**Out:** `data/patient_split.csv` (frozen), copied to `data/splits.csv`.

**Main functions**
- `random_patient_split(patients, seed)`: shuffles the patients and cuts 60/20/20.
- `make_split(df)`: tries seeds until the rule is respected.
- `freeze_split(data)`: saves the draw and refuses to do it again.
- `write_splits(data)`: copies the frozen file for training.

**Lines to explain**

From `src/split.py`:
```python
    shuffled = np.random.default_rng(seed).permutation(sorted(patients))
    n_test, n_val = round(len(shuffled) * TEST_SHARE), round(len(shuffled) * VAL_SHARE)
```
We shuffle **patients**, not images. A seed (graine) is a start number for the random generator. The same
seed always gives the same draw.

From `src/split.py`:
```python
    for seed in range(SEED, SEED + MAX_SEEDS):
        split_of = random_patient_split(patients, seed)
        if patients_per_class(df, split_of).loc[["val", "test"]].min().min() >= MIN_PATIENTS:
            return split_of, seed
```
We start at seed 42 and keep the first seed that gives at least 2 patients per class in validation and
in test. It is seed 46. We looked only at patient counts, never at a score.

From `src/split.py`:
```python
    if path.exists():
        raise SystemExit(f"{path} exists: the split is frozen, it is never drawn again.")
```
The program stops if someone tries to draw again.

**Why this way.** Images of one patient look almost the same. If one patient were in train and in test,
the model could recognise the person instead of the disease. This is data leakage (fuite de données).

**Common mistake.** Splitting by image. The score would look very good and would be false.

---

# 6. Preprocessing: `src/data.py` (second part)

**Role.** Turns a raw image into the exact input of the model.
The same steps are used by training, evaluation and the app.

**In:** a gray image of about 226 x 311 pixels.
**Out:** a tensor of size 3 x 224 x 224.

**Main functions**
- `orient(img)`: flips the image if needed, so the chest is always on the left.
- `mask_text(img)`: hides the text in the bottom corners.
- `to_unit_square(img)`: contrast, resize, padding.
- `normalize(x)`: 3 channels and ImageNet values.

**Lines to explain**

From `src/data.py`:
```python
    img = mask_text(orient(img))
    lo, hi = np.percentile(img, CLIP_PERCENTILES)
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
```
- Line 1: first `orient`, because it reads the text to know the side. Then `mask_text` hides the text.
- Line 2: finds the 1st and 99th percentiles of this image.
- Line 3: puts the values between 0 and 1. `clip` (écrêtage) cuts what is outside.
  `max(hi - lo, 1e-6)` avoids a division by zero.

From `src/data.py`:
```python
    out = np.zeros((size, size), dtype=np.float32)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top:top + new_h, left:left + new_w] = np.clip(img, 0, 1)
```
This is padding (marges noires): the image is placed in the middle of a black square. We do not stretch
it, so the breast keeps its real shape.

From `src/data.py`:
```python
    x = x.expand(3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std
```
ResNet18 learned on colour images with 3 channels (canaux: red, green, blue). We copy our gray channel 3
times. Then we subtract the mean and divide by the standard deviation (écart-type) of ImageNet, because
the model learned with these values. ImageNet is a very large set of everyday photos.

**Augmentation** (augmentation de données): small random changes of the training images, so the model
does not see exactly the same image each time.

From `src/data.py`:
```python
        x = to_unit_square(load_image(self.paths[i]))
        if self.augment is not None:
            x = self.augment(x).clamp(0, 1)
        return normalize(x), self.labels[i]
```
This is in `MRIDataset`, the object that gives images one by one to PyTorch. Validation and test images
have `augment=None`: they are never changed at random.

- Light level: rotation up to 10 degrees, and 10% of brightness and contrast.
- Strong level (e3c only): also a zoom of 95 to 105% and a shift of 5%.
- No random flip (symétrie): all images already have the chest on the left. A flip would create an
  orientation that never appears.

**Why this way.** The same area is hidden on **every** image. If we hid only the corner with text, the
black area itself would show where the text was. We also use no denoising (débruitage): it could erase a
small lesion.

**Common mistake.** Using a different preprocessing in the app and in training. The model would then get
images that it does not know.

---

# 7. Models: `src/models.py`

**Role.** Defines the two networks.
Both take a 3 x 224 x 224 image and return 4 scores, one per class.

**In:** the settings of the experiment (`cfg`).
**Out:** a PyTorch model.

A neural network (réseau de neurones) is a chain of layers (couches). A CNN, convolutional neural network
(réseau de neurones convolutif), is a network made for images.

**Main functions**
- `conv_block(c_in, c_out)`: one block of the small CNN.
- `SmallCNN`: approach 1, learned only from our images.
- `build_resnet18(unfreeze)`: approaches 2 and 3.
- `set_train_mode(model)`: keeps the frozen layers really frozen.

**Lines to explain**

From `src/models.py`:
```python
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))
```
- **Conv2d** (convolution): small 3 x 3 filters slide over the image and look for patterns, such as edges.
- **BatchNorm** (normalisation par lot): keeps the values in a stable range, so training is easier.
- **ReLU**: replaces negative values by 0. Without it, all the layers together would act like one simple
  layer.
- **MaxPool**: keeps the largest value in each 2 x 2 square. Width and height are divided by 2.

From `src/models.py`:
```python
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))
        # Global average pooling: one number per filter, far fewer weights than Flatten.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)  # against overfitting on a small dataset
        self.fc = nn.Linear(256, N_CLASSES)
```
The size goes 224, 112, 56, 28, 14. The number of filters goes 32, 64, 128, 256. The picture gets smaller,
but each point describes more.
- **Global average pooling** (moyenne globale): each of the 256 maps becomes one number, its average.
- **Dropout**: switches off 30% of these values at random during training, against overfitting.
- **Linear** (couche linéaire): turns the 256 numbers into 4 scores.

From `src/models.py`:
```python
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    for p in model.parameters():
        p.requires_grad = False
```
ResNet18 is a known network with 18 layers. It has residual connections (connexions résiduelles): shortcuts
inside the network that make training easier. Its weights already learned on ImageNet. Reusing them is
transfer learning (apprentissage par transfert). `requires_grad = False` freezes (geler) the weights: they
do not change.

From `src/models.py`:
```python
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)  # new head, trainable
```
The last layer, the head (tête), had 1000 classes. We replace it with a new one of 4 classes. In e2, only
this layer learns: 512 x 4 weights + 4 = 2052 values, out of about 11 million.

From `src/models.py`:
```python
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
```
BatchNorm also stores averages. In training mode they change, even if the weights are frozen. `m.eval()`
stops this.

**Why this way.** ResNet18 is small, it fits in 4 GB of graphics memory, and it is common in the articles
we read. A bigger network would have more weights to adapt with very few patients.

**Common mistake.** Thinking that `requires_grad = False` is enough to freeze a network. It does not stop
the BatchNorm averages.

---

# 8. Training: `src/train.py` and `configs/*.yaml`

**Role.** Trains one experiment and saves its best version.
Each YAML file in `configs/` is one experiment: a short text file with its settings.

**In:** a config file, the images, `data/splits.csv`.
**Out:** `models/real/<name>.pt`, a log (`outputs/logs/`), the curves, and a record in MLflow.

MLflow is a tool that stores the settings and the scores of each run.

| Config | What changes |
|---|---|
| `e1_cnn_scratch` | Approach 1: SmallCNN, from scratch (à partir de zéro) |
| `e2_resnet18_frozen` | Approach 2: frozen ResNet18, only the head learns |
| `e2_all_images` | Like e2, but trained on all slices |
| `e3a_finetune` | Like e2, and the last block `layer4` also learns |
| `e3b_weighted` | Like e3a, with class weights |
| `e3c_augment` | Like e3a, with strong augmentation and more weight decay |

"Like" means the same settings, not the same trained weights. Every ResNet18 run starts again from the
ImageNet weights with a new head. In e3, `layer4` and the head learn together from the first epoch.

**Main functions**
- `get_frames(cfg, data)`: gives the training and validation images.
- `make_optimizer(model, cfg)`: chooses which weights learn, and how fast.
- `train_one_epoch(...)`: shows all training images once.
- `train(cfg, data)`: repeats, measures, keeps the best epoch.

An epoch (époque) is one full pass over the training images. A batch (lot) is a group of 32 images treated
together.

**Lines to explain**

From `src/train.py`:
```python
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=device.type == "cuda"):  # mixed precision
            logits = model(x)
            loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```
This is the heart of learning:
1. `zero_grad`: forget the gradients of the last batch.
2. `model(x)`: the model gives 4 raw scores per image, called logits.
3. `loss_fn`: the loss (fonction de perte) says how wrong the model is. We use cross-entropy (entropie
   croisée): it is very high when the model is sure and wrong.
4. `backward`: computes the gradient (gradient) of each weight: which way to move it to lower the loss.
5. `step`: the optimizer (optimiseur) moves the weights a little.

`autocast` is mixed precision (précision mixte): some calculations use shorter numbers. It is faster and
uses less memory. `scaler` keeps very small gradients from becoming 0.

From `src/train.py`:
```python
    groups = [{"params": head, "lr": cfg["head_lr"]}]
    if rest:
        groups.append({"params": rest, "lr": cfg["lr"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
```
The learning rate (taux d'apprentissage) is the size of the steps. The new head uses 1e-3. In approach 3,
`layer4` uses 1e-4: small steps, so we do not erase what it learned on ImageNet. This is fine-tuning.
AdamW is the optimizer: it adapts the step of each weight. Weight decay pulls the weights towards 0, to
keep the model simple.

From `src/train.py`:
```python
            if va_f1 > best_f1:  # keep the best epoch on validation macro-F1
                best_f1, best_acc, best_epoch = va_f1, va_acc, epoch
                torch.save(checkpoint(model, cfg, data, epoch, va_f1), ckpt_path)
            elif epoch - best_epoch >= cfg["patience"]:
                break  # early stopping: no progress for `patience` epochs
```
We save the model only when validation improves. After 5 epochs without progress for the ResNet18
experiments, and 8 for e1 (the small CNN), we stop: this is early
stopping (arrêt anticipé). For e2, the best epoch is 2, so training stopped at epoch 7.
The saved file is a checkpoint (point de sauvegarde): weights, settings, class order and preprocessing.

From `src/train.py`:
```python
    return torch.tensor(len(train_df) / (len(CLASSES) * counts.clip(lower=1).values),
                        dtype=torch.float32)
```
Class weights (e3b only). Example: ACR2 has 273 of the 1479 training images, so its weight is
1479 / (4 x 273) = 1.35. ACR5 has 504, so its weight is 0.73. The rare class counts more.

**Overfitting** (sur-apprentissage): the model learns the training images by heart and fails on new ones.
We see it in all 6 experiments. For e2, training accuracy goes up to 0.852 while validation stays near
0.3. For e3a it reaches 1.000.

**Why this way.** All experiments use the same validation images, so we can compare them.

**Common mistake.** Changing many things at once. e3a and e3b change one thing each. e3c changes two
(augmentation and weight decay), so we cannot separate their effects. Say it before the professor does.

**Do not run** training on real data again: it replaces the saved model.

---

# 9. Evaluation: `src/evaluate.py`

**Role.** Measures a trained model.
It uses validation by default. The test set needs `--final`, and it was used once.

**In:** a saved model and the selected images of one set.
**Out:** a JSON file in `outputs/results/real/` and a confusion matrix image.

**The metrics** (métriques)
- **Accuracy**: share of correct images.
- **Precision** (précision): when the model says ACR3, how often is it right?
- **Recall** (rappel): of the real ACR3 images, how many does it find?
- **F1**: one number that is high only if precision **and** recall are high.
- **Macro-F1**: average of the 4 F1 scores. Each class counts the same.
- **Weighted-F1**: average of the F1 scores, where big classes count more.
- **Confusion matrix** (matrice de confusion): a table. Rows are the true classes, columns the predictions.

**Example with the final model on the test, class ACR3.** It says ACR3 362 times, and 65 are right:
precision = 65 / 362 = 0.18. There are 91 real ACR3 images: recall = 65 / 91 = 0.71.
F1 = 2 x 0.18 x 0.71 / (0.18 + 0.71) = 0.29.

**Main functions**
- `metrics(labels, preds)`: computes all the scores.
- `per_case(df, probs)`: one answer per case instead of one per image.
- `evaluate(name, data, split)`: loads the model, predicts, saves.
- `chance_level(support)`: the score of random answers.

**Lines to explain**

From `src/evaluate.py`:
```python
    if split == "test" and data == "real" and out.exists():
        raise SystemExit(f"{out} exists: the test set is used only once.")
```
The program refuses to compute a saved test result again. This protects the rule "test only once".

From `src/evaluate.py`:
```python
    scores = pd.DataFrame(probs, index=df.index).groupby(df["case_id"]).mean()
    labels = df.groupby("case_id")["label"].first().loc[scores.index].values
    return {"n_cases": len(scores), **metrics(labels, scores.values.argmax(1))}
```
We average the scores of all images of a case, then take the best class. `argmax` gives the position of
the largest value.

From `src/evaluate.py`:
```python
    cm = np.stack([rng.multinomial(n, [1 / k] * k, size=draws) for n in support], axis=1)
```
This is the chance level (niveau du hasard): 10000 times, we guess each class with probability 1/4. It uses
only the number of images per class, no model and no image.

**The results**

| Experiment | Validation macro-F1 | Test macro-F1 |
|---|---|---|
| e1_cnn_scratch | 0.273 | 0.131 |
| **e2_resnet18_frozen (final)** | 0.349 | 0.099 |
| e2_all_images | 0.285 | not tested |
| e3a_finetune | 0.243 | not tested |
| e3b_weighted | 0.216 | not tested |
| e3c_augment | 0.264 | 0.135 |
| Chance | 0.246 | 0.237 |

On the test, the final model says ACR3 for 362 of the 497 images. So it is almost always wrong on the other
classes, and the macro-F1 is very low.

**Why this way.** Accuracy alone can lie. In validation, e1 has the best accuracy (0.439) but finds no
ACR3 and no ACR4 image.

**Common mistake.** Choosing the model with the test. We chose e2 with validation, before using the test.

---

# 10. Grad-CAM: `src/gradcam.py`

**Role.** Draws a heat map (carte de chaleur) that shows which areas pushed the model towards a class.
It is written by hand, without an extra library.

**In:** a model and one preprocessed image.
**Out:** a 224 x 224 map with values from 0 to 1, the class and the 4 probabilities.

A feature map (carte de caractéristiques) is the output of one filter: a small image that shows where the
filter found its pattern. The last block of ResNet18 gives maps of 7 x 7 points.

**Main functions**
- `target_layer(model)`: chooses the last convolution block.
- `gradcam(model, x, class_idx)`: computes the map.
- `overlay(gray, cam)`: puts the colours on the gray image.

**Lines to explain**

From `src/gradcam.py`:
```python
    def keep(module, inputs, output):
        saved["maps"] = output
        output.register_hook(lambda grad: saved.__setitem__("grads", grad))
```
A hook is a small function that PyTorch calls by itself when data passes through a layer. Here it saves
the feature maps, and later their gradients.

From `src/gradcam.py`:
```python
        x = x[None].clone().requires_grad_(True)
```
In e2 the network is frozen, so no weight asks for a gradient. We ask for one on the input image. Without
this line, nothing would come back to the feature maps.

From `src/gradcam.py`:
```python
        logits[0, class_idx].backward()
```
We go backwards from the score of **one** class. Nothing is trained here: no weight changes.

From `src/gradcam.py`:
```python
    weights = saved["grads"].mean(dim=(2, 3), keepdim=True)  # one weight per feature map
    cam = F.relu((weights * saved["maps"]).sum(1, keepdim=True))  # positive evidence only
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
```
1. The average gradient of a map says how important this map is for the class.
2. We multiply each map by its importance and add them all. ReLU keeps only what supports the class.
3. We enlarge the 7 x 7 map to 224 x 224. This is why the map shows big blobs.

**What we saw.** Large blobs, rarely exactly on an apparent lesion, sometimes on the chest. Correct and
wrong predictions have similar maps.

**Why this way.** About 40 lines that we can explain one by one, instead of a library we cannot explain.

**Common mistake.** Saying "the red area is the lesion". It is not a medically validated location. Each
point of the 7 x 7 map covers 32 x 32 pixels, so it cannot show a small lesion precisely.

---

# 11. App: `src/predict.py` and `app.py`

**Role.** `predict.py` loads the final model and predicts one image. `app.py` is the web page.
Streamlit is a Python library that makes a web page without HTML.

**In:** one image file chosen by the user (JPEG or PNG).
**Out:** the class, the 4 scores and the Grad-CAM map on the screen.

**Main functions**
- `load_final()` in `predict.py`: loads the final model on the CPU (processeur).
- `predict(model, image_file)` in `predict.py`: does the full path for one image.
- `get_model()` in `app.py`: loads the model once.

**Lines to explain**

From `src/predict.py`:
```python
    gray = to_unit_square(load_image(image_file))  # raises if the file is not an image
    cam, idx, probs = gradcam(model, normalize(gray))
    return {"class": CLASSES[idx], "scores": dict(zip(CLASSES, probs.tolist())),
            "gray": gray[0].numpy(), "cam": cam}
```
These are the same functions as in training. The scores come from softmax: it turns the 4 raw scores into
4 positive numbers whose sum is 1.

From `app.py`:
```python
@st.cache_resource  # load the model once, not at every click
def get_model():
    return load_final()
```
Streamlit runs the whole file again at every click. The cache keeps the model in memory.

From `app.py`:
```python
    try:
        result = predict(model, uploaded)
    except Exception:  # corrupted file or not an image: clear message instead of a traceback
        st.error("Fichier invalide : impossible de lire cette image.")
        st.stop()
```
A bad file gives a clear message, not a crash.

**Why this way.** A test checks that the app gives the same scores as `evaluate.py`. The uploaded image
stays in memory and is never saved.

**Common mistake.** Calling a score of 0.90 "90% sure". The model can give a high score and be wrong. The
app has no medical value. Also, it accepts any image, even a photo that is not an MRI.

**To start it for the demo** (from the project folder, with the environment activated):
```powershell
python -m streamlit run app.py
```

---

# 12. The other files, in short

| File | Role |
|---|---|
| `src/check_format.py` | Checks names, sizes, phases and duplicates of the real data. Prints numbers only |
| `src/make_fake_data.py` | Draws fake images in the same format: a disc, square, triangle or cross per class |
| `src/build_report.py` | Turns `report/rapport.md` into a Word file with the private figures |
| `src/make_submission.py` | Builds the zip for Google Classroom |
| `tests/` | 26 small automatic checks, run with `python -m pytest` |
| `docs/decisions.md` | Each important choice and its reason |
| `docs/experiments.csv` | The 6 real training runs with their settings and scores |

**Three tests worth knowing**
- `test_no_patient_in_two_splits`: no patient is in two sets.
- `test_model_input_does_not_reveal_side_or_text`: the two shortcuts are really gone.
- `test_app_predicts_like_evaluate`: the app and the evaluation agree.

# 13. How to study this guide

1. Learn the overview until you can draw the path of the data on a blank page.
2. Read one section, open the real file next to it, and find each extract.
3. Close the guide and explain the extracts out loud.
4. Give more time to sections 5, 6, 8 and 9: split, preprocessing, training and evaluation.
