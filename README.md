# Medical Specialty Classification from Clinical Transcriptions

**End-to-end NLP multiclass text classification: from raw data to a deployed web application.**

### 🔗 Live application: **https://medical-specialty.streamlit.app/**

> **Educational project. Not a medical device.** Do not enter real patient information or use the output for clinical decisions.

---

## Table of contents
1. [Overview](#overview)
2. [Live demo and screenshots](#live-demo-and-screenshots)
3. [Dataset](#dataset)
4. [Methodology](#methodology)
5. [Results](#results)
6. [Streamlit application](#streamlit-application)
7. [Repository structure](#repository-structure)
8. [Run locally](#run-locally)
9. [Deployment](#deployment)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Acknowledgements](#acknowledgements)

---

## Overview

Hospitals produce large volumes of free-text medical notes, and routing each note to the right department by hand is slow. This project reads the text of a medical transcription and predicts which of **7 medical specialties** it belongs to, using classical, explainable NLP techniques (TF-IDF with machine-learning classifiers).

| | |
|---|---|
| **Task** | Multiclass text classification (7 classes) |
| **Input column** | `transcription` |
| **Target column** | `medical_specialty` |
| **Representation** | TF-IDF (single words and word pairs, 20,000 features) |
| **Models compared** | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| **Selected model** | Linear SVM with sigmoid probability calibration |
| **Test accuracy / macro F1** | **95.6% / 0.959** on 249 unseen notes |

**Real-world applications:** routing documents to departments, organising clinical archives, and supporting search and medical coding.

---

## Live demo and screenshots

Try it here: **[https://medical-specialty.streamlit.app/](https://medical-specialty.streamlit.app/)**

If the app is asleep (Streamlit Community Cloud pauses inactive apps), press the wake-up button and wait a few seconds.

  **Home page**

<img width="680" height="530" alt="image" src="https://github.com/user-attachments/assets/9f7da677-76e0-403b-9182-1b23641405d2" />


**Text classification**

<img width="665" height="692" alt="image" src="https://github.com/user-attachments/assets/c36b7fb0-aebe-446f-aad7-5efb4f78e4f1" />


**Model information**

<img width="642" height="401" alt="image" src="https://github.com/user-attachments/assets/49d1d002-247e-49a9-b462-85ddf939571c" />


**How to use the app**
1. Open **Classify Text** in the sidebar.
2. Paste an English clinical note, or click one of the five example buttons.
3. Press **Predict**.
4. Read the predicted specialty and the probability for every class.

---

## Dataset

**Medical Transcriptions**, compiled by Tara Boyle from [mtsamples.com](https://mtsamples.com).

- Kaggle: <https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions>
- Licence: listed as CC0 (public domain) in the [`clinspacy` R documentation](https://search.r-project.org/CRAN/refmans/clinspacy/html/dataset_mtsamples.html). Please confirm on the Kaggle page.
- File in this repository: `data/mtsamples.csv`. Source details: `data/dataset_source.md`.

**Verified structure:** 4,999 rows and 6 columns (`Unnamed: 0`, `description`, `medical_specialty`, `sample_name`, `transcription`, `keywords`). 33 transcriptions are missing and 1,068 keyword values are missing.

### Data quality findings and cleaning decisions

The main finding was that **2,148 of 2,357 unique transcriptions were filed under two or more categories**, for example both "Surgery" and "Orthopedic". A single-label model cannot learn from identical text with different correct answers, and copies could end up in both the training and test sets. The cleaning steps were therefore:

| Step | Records |
|---|---:|
| Raw rows | 4,999 |
| Rows with text | 4,966 |
| Unique transcriptions | 2,357 |
| Exactly one specialty label (document-type and broad categories removed) | 1,699 |
| At least 20 words (truncated fragments removed) | 1,679 |
| Classes with 80 or more notes | 1,248 |
| After near-duplicate removal | **1,242** |

The `keywords` and `description` columns were **not** used as inputs, because they often name the specialty and would leak the answer.

**Final classes (1,242 notes):** Cardiovascular / Pulmonary (346), Orthopedic (223), Gastroenterology (188), Obstetrics / Gynecology (140), Urology (134), Neurology (125), ENT – Otolaryngology (86).

---

## Methodology

```
Load data → EDA → Quality checks → Clean labels and duplicates → Stratified 80:20 split
→ Text cleaning → TF-IDF → 5-fold CV and tuning (training data only)
→ Evaluate once on the test set → Save pipeline → Streamlit app
```

**Text preprocessing:** lowercasing; removal of HTML, URLs, digits and punctuation; tokenisation; stopword removal while **keeping negations** (`no`, `not`, `without`). Stemming was tested and gave no clear gain, so it was not used.

**TF-IDF:** `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.9`, `max_features=20000`, `sublinear_tf=True`. It is fitted inside a scikit-learn `Pipeline`, so vocabulary and IDF weights are learned from training data only (no data leakage).

**Models:** Multinomial Naive Bayes, Logistic Regression and a Linear SVM. The SVM has no native probabilities, so it is wrapped in `CalibratedClassifierCV` (sigmoid), and the calibrated model is the one evaluated and deployed.

**Selection rule:** highest cross-validated macro F1 on the training set. The test set is used only to report performance.

---

## Results

Evaluated on **249 unseen test notes**.

| Model | Accuracy | Macro F1 | Weighted F1 | CV macro F1 (train) |
|---|---:|---:|---:|---:|
| **Linear SVM (calibrated), selected** | **0.956** | **0.959** | **0.956** | **0.955** |
| Logistic Regression | 0.952 | 0.952 | 0.952 | 0.951 |
| Multinomial Naive Bayes | 0.912 | 0.906 | 0.911 | 0.907 |
| Baseline (most frequent class) | 0.277 | 0.062 | 0.120 | n/a |

- 95% bootstrap interval for the selected model's test macro F1: **0.932 to 0.980**.
- The SVM's lead over Logistic Regression is very small (one test note), so the two are effectively comparable. Both clearly beat Naive Bayes and the baseline.
- The hardest class is **Gastroenterology** (F1 0.89), which shares vocabulary such as *scope*, *abdomen* and *chest* with other specialties.

### Per-class results (selected model)

| Specialty | Precision | Recall | F1 | Test notes |
|---|---:|---:|---:|---:|
| Cardiovascular / Pulmonary | 0.943 | 0.957 | 0.950 | 69 |
| ENT – Otolaryngology | 1.000 | 1.000 | 1.000 | 17 |
| Gastroenterology | 0.895 | 0.895 | 0.895 | 38 |
| Neurology | 0.960 | 0.960 | 0.960 | 25 |
| Obstetrics / Gynecology | 0.964 | 0.964 | 0.964 | 28 |
| Orthopedic | 1.000 | 1.000 | 1.000 | 45 |
| Urology | 0.962 | 0.926 | 0.943 | 27 |

### Confusion matrix

![Confusion matrix](results/confusion_matrix.png)

Further outputs are in the `results/` folder: `model_comparison.csv`, `classification_report.csv`, `cleaning_funnel.csv`, `design_experiments.csv`, `sensitivity.csv` and the exploratory charts.

---

## Streamlit application

The app loads the saved pipeline (`models/best_model.joblib`) and **never retrains**.

| Page | Content |
|---|---|
| **Home** | Project introduction, objective, how it works, instructions |
| **Classify Text** | Text box, five examples, predicted specialty, probability for every class |
| **Model Information** | Selected model, metrics, model comparison, confusion matrix, per-class results, dataset |
| **About Project** | Methodology, preprocessing, TF-IDF explanation, models, dataset source |

**Input validation and safeguards:** rejects empty text, very short text (fewer than 10 words), non-English text, text the model barely recognises, and text over 30,000 characters. A warning appears when the top probability is below 60%.

**About the probabilities:** they come from sigmoid calibration of the SVM scores. They are estimates over these 7 specialties only, so an unrelated note can still receive a high value.

---

## Repository structure

```
NLP-Multiclass-Text-Classification/
├── NLP_Multiclass_Text_Classification.ipynb   Main implementation (notebook)
├── app.py                        Streamlit application
├── text_preprocessing.py         Cleaning function (written by the notebook, shared with the app)
├── requirements.txt              App dependencies
├── requirements-notebook.txt     Extra notebook dependencies
├── README.md
├── .streamlit/config.toml        App theme
├── models/
│   ├── best_model.joblib         Saved pipeline: cleaning + TF-IDF vectorizer + classifier
│   └── metadata.json             Classes, metrics, versions, top terms
├── data/
│   ├── mtsamples.csv             Dataset
│   └── dataset_source.md         Source, licence, structure
├── results/                      Metrics tables, confusion matrix, charts
├── screenshots/                  Images used in this README
├── presentation/
│   └── NLP_Project_Presentation.pptx
└── docs/
    ├── DEPLOYMENT.md
    └── Viva_Preparation.docx
```

The TF-IDF vectorizer is saved **inside** `best_model.joblib` as part of one pipeline, so the vectorizer and classifier can never get out of sync.

---

## Run locally

```bash
git clone https://github.com/HamnahFatimaKhan/NLP-Multiclass-Text-Classification.git
cd NLP-Multiclass-Text-Classification
pip install -r requirements.txt        # Python 3.12 recommended
streamlit run app.py
```

**Reproduce the training:**

```bash
pip install -r requirements-notebook.txt
jupyter notebook NLP_Multiclass_Text_Classification.ipynb    # Restart kernel and Run All (about 3 minutes)
```

**Google Colab:** upload the notebook and choose *Runtime → Run all*. It downloads the dataset by itself and checks its fingerprint. The notebook was tested in standard Jupyter; Colab was not tested.

> The saved model must be loaded with the same scikit-learn version it was created with (see `models/metadata.json`). Only load `.joblib` files you trust.

---

## Deployment

The app is deployed on **Streamlit Community Cloud** from the `main` branch with `app.py` as the entry point and Python 3.12.

**Live link:** <https://medical-specialty.streamlit.app/>

To deploy your own copy:
1. Fork or upload this repository to GitHub (public).
2. Sign in at <https://share.streamlit.io> with GitHub and click **Create app**.
3. Select the repository, branch `main` and main file `app.py`.
4. In **Advanced settings** choose Python 3.12, then click **Deploy**.

More detail and troubleshooting: `docs/DEPLOYMENT.md`.

---

## Limitations

- Only 7 specialties. Any other note is still forced into one of them.
- Label filtering removed ambiguous and document-type categories, which makes the task easier than the raw 40-class problem. A sensitivity check in the notebook shows scores falling as smaller classes are added (CV macro F1: 0.965 with 7 classes, 0.945 with 9, 0.930 with 11).
- The data comes from one website and may differ from real hospital notes. No external or clinical validation was done.
- Related notes (templates, several reports on one case) may appear on both sides of the split, which can make scores optimistic.
- The label rules and class threshold were chosen after exploring the whole dataset, so the reported scores should be read as somewhat optimistic.
- Bag-of-words models ignore most word order and negation scope.

## Future work

- More and more varied data from several sources.
- Multi-label classification to use the overlapping labels instead of removing them.
- An "other / unsure" class for unsupported notes.
- Grouped splitting by patient or case, if identifiers become available.
- Comparison with a clinical language model such as ClinicalBERT.

---

## Acknowledgements

- Dataset: Tara Boyle, *Medical Transcriptions* (source: [mtsamples.com](https://mtsamples.com)).
- Built with [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [Streamlit](https://streamlit.io) and [Altair](https://altair-viz.github.io).
- Developed as an NLP semester project by **Hamnah Fatima Khan**.
