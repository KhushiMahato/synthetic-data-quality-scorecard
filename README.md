# Synthetic Data Quality Scorecard

Generate synthetic images with Stable Diffusion, **score how closely they match real data**, and test whether they actually help a classifier. Built as a helmet / no-helmet computer vision case study.

**Tech:** Python · Stable Diffusion (Hugging Face `diffusers`) · OpenCV · Albumentations · PyTorch (ResNet18) · scikit-learn · Google Colab

---

## Key results

| Question | Finding |
|---|---|
| Can the quality of a synthetic dataset be measured automatically? | Yes. A 7-check scorecard rated the raw synthetic set **80.8/100 (B)** and flagged a large sharpness gap to the real images. |
| Can the gap be reduced? | Matching synthetic images to real camera characteristics raised the score to **94.8/100 (A)**. |
| Can a model trained only on synthetic images work on real photos? | A classifier that never saw a real image reached **79.5%** accuracy on real test images (chance is 50%). |
| Does synthetic data help when real data is plentiful? | **No.** With all real data, accuracy stayed at about 95% with or without synthetic images. |
| Does synthetic data help when real data is scarce? | **Yes.** With 5 real images per class, accuracy rose from **74.1% to 82.4%**, and run-to-run variation dropped from ±9.2 to ±4.0. |

The benefit shrinks steadily as real data grows and disappears by 40 real images per class. Details and caveats are below.

---

## Pipeline

```
Real images (Kaggle)          Stable Diffusion prompts
        |                              |
        v                              v
01 collect + crop            02 generate synthetic images
        \                              /
         v                            v
        03 clean, resize, split, augment
                      |
                      v
        04 quality scorecard (real vs. synthetic)
                      |
                      v
        05 train classifiers: real vs. synthetic vs. mixed
                      |
                      v
        06 low-data experiment (5 to 40 real images per class)
```

| Notebook | What it does |
|---|---|
| [`01_data_collection`](notebooks/01_data_collection.ipynb) | Downloads the Kaggle *Helmet Detection* dataset and crops each labelled box into a `helmet` or `no_helmet` image. |
| [`02_synthetic_generation`](notebooks/02_synthetic_generation.ipynb) | Generates 150 images per class with Stable Diffusion v1.5. Prompts vary the person, helmet type, lighting and background, and about 40% use a CCTV-style look. |
| [`03_augmentation_cleaning`](notebooks/03_augmentation_cleaning.ipynb) | Removes unreadable, near-duplicate (perceptual hash) and very blurry images, resizes to 224x224, makes an 80/20 real train/test split, and augments the real training images. |
| [`04_quality_scorecard`](notebooks/04_quality_scorecard.ipynb) | Scores synthetic data against real data on 7 checks, produces charts and a report, and builds the "matched" synthetic set. |
| [`05_model_comparison`](notebooks/05_model_comparison.ipynb) | Trains ResNet18 on five training sets and tests all of them on the same held-out real images. |
| [`06_low_data_experiment`](notebooks/06_low_data_experiment.ipynb) | Repeats the comparison with only 5, 10, 20 and 40 real images per class. |

---

## 1. The quality scorecard

Every check gives a score from 0 to 100, where 100 means the synthetic set matches or exceeds the real set. The overall score is a weighted average.

| Check | What it measures | Weight |
|---|---|---|
| Class balance | smallest class count ÷ largest class count | 15 |
| Near-duplicates | share of near-identical images (perceptual hash) | 15 |
| Sharpness match | median blur (Laplacian variance), synthetic vs. real | 15 |
| Brightness match | median brightness | 10 |
| Contrast match | median contrast | 10 |
| Diversity | spread of ResNet18 embeddings within a class | 15 |
| Coverage | how close synthetic images get to real ones, relative to how close real images are to each other | 20 |

### Before: raw synthetic images (80.8/100, grade B)

![Raw scorecard](reports/scorecard_helmet_raw.png)

The raw Stable Diffusion images are clean, sharp portraits, while the real images are small, blurry camera crops. The sharpness chart shows almost no overlap, and the embedding map shows synthetic and real images forming two separate clouds. A model trained on this mix could learn "sharp = synthetic".

### After: matched synthetic images (94.8/100, grade A)

![Matched scorecard](reports/scorecard_helmet_matched.png)

To close the gap, each synthetic image was degraded to look like a camera crop: downscaled to 28 to 80 px and upscaled again, Gaussian blur, JPEG compression (quality 25 to 70), and random brightness and contrast shifts. The original synthetic files are untouched.

| Check | Score |
|---|---|
| Class balance | 97.3 |
| Near-duplicates | 100.0 |
| Sharpness match | 95.5 |
| Brightness match | 91.5 |
| Contrast match | 86.7 |
| Diversity | 100.0 |
| Coverage | 90.2 |
| **Overall** | **94.8 (A)** |

The matching was tuned using the scorecard statistics only, never the model's test accuracy.

---

## 2. Does synthetic data help a classifier?

Every model is a ImageNet-pretrained ResNet18 fine-tuned on a two-class problem. All setups are tested on the **same 41 held-out real images**, which are never augmented and never mixed with synthetic data. Each result is the mean of 5 random seeds.

| Training data | Accuracy on real test images |
|---|---|
| Real only (with augmentation) | **95.6%** ± 1.1 |
| Raw synthetic only | 77.1% ± 4.1 |
| Matched synthetic only | 79.5% ± 1.3 |
| Real + raw synthetic | 95.6% ± 2.0 |
| Real + matched synthetic | 93.2% ± 2.0 |

![Model comparison](reports/model_comparison_helmet.png)

- A model trained **only on synthetic images** transfers to real photos with about 77 to 80% accuracy.
- Matching raised synthetic-only accuracy by about 2.4 points and reduced variation between runs. This is a small change on a small test set.
- **Adding synthetic data to the full real set did not help.** Real data alone is already enough for this easy task.

---

## 3. When does synthetic data help? The low-data experiment

The same comparison, but with only a few real images per class. Both setups use the same number of training steps, so the comparison is about the data, not the amount of training.

| Real images per class | Real only | Real + matched synthetic | Gain (points) |
|---|---|---|---|
| 5 | 74.1% ± 9.2 | **82.4% ± 4.0** | +8.3 |
| 10 | 82.4% ± 11.1 | **86.8% ± 4.4** | +4.4 |
| 20 | 86.3% ± 8.0 | 87.3% ± 4.0 | +1.0 |
| 40 | 92.2% ± 2.0 | 91.7% ± 3.7 | -0.5 |

![Low-data experiment](reports/low_data_helmet.png)

- The gain is largest with the least real data (+8.3 points at 5 images per class) and fades as real data grows.
- Adding synthetic data also **made training more stable**. At 5 and 10 real images, the spread across runs fell from about ±9 to 11 down to about ±4.
- At 5 real images per class, synthetic-only training (79.5%) beat real-only training (74.1%).

---

## Limitations

- **Small test set.** The test set has 41 real images, so one image is about 2.4 percentage points. Differences under about 5 points should be treated as noise, and the error bars of the two low-data curves overlap at every size. The consistent trend across all four sizes is the main evidence, not any single number.
- **Few runs.** Each result uses 5 random seeds.
- **One dataset, one task.** Results come from a single helmet dataset made of head crops and a two-class task. They may not carry over to other classes or to full-scene detection.
- **Domain gap beyond simple statistics.** Matching sharpness, brightness and contrast closed most of the measured gap, but synthetic-only accuracy is still about 16 points below real-only. The real images include occlusion, unusual angles, head coverings and motion blur that the generated portraits do not.
- **Different training setups.** Notebook 05 trains for a fixed number of epochs and notebook 06 for a fixed number of steps, so the two sets of numbers should not be compared directly.
- **Class imbalance in the real data.** The real set has 113 helmet and 98 no-helmet images (balance 0.87), which the scorecard reports.

## Ideas for future work

- Run the same pipeline on other class sets (person vs. no person, vehicle types).
- Use a larger test set or cross-validation for tighter confidence intervals.
- Try image-to-image generation or ControlNet so synthetic images follow real poses and layouts.
- Extend from classification to object detection with bounding boxes.

---

## How to reproduce

1. Open the notebooks in order in Google Colab (**Runtime → Change runtime type → T4 GPU**).
2. Mount Google Drive. All notebooks read and write a `synthetic_project/` folder in Drive.
3. Run notebooks `01` to `06` in order. Later notebooks depend on files created by earlier ones.

Drive layout used by the notebooks:

```
synthetic_project/
└── helmet/
    ├── real/{helmet, no_helmet}
    ├── synthetic/{helmet, no_helmet}
    └── processed/{train_real, train_real_aug, train_synthetic,
                   train_synthetic_matched, test_real}
```

The image datasets are not stored in this repository because of their size. Random seeds are fixed in every notebook.

## Repository structure

```
synthetic-data-quality-scorecard/
├── notebooks/    # 01 to 06, run in order
├── reports/      # charts and result tables
└── README.md
```

## Credits

- Real images: the *Helmet Detection* dataset on Kaggle by andrewmvd.
- Image generation: Stable Diffusion v1.5 via Hugging Face `diffusers`.
- Classifier: ResNet18 with ImageNet weights from `torchvision`.

## Author

Khushi Mahato · [GitHub: KhushiMahato](https://github.com/KhushiMahato)
