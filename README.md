# Medical Specialty Classification (NLP multiclass text classification)

Predicts the medical specialty of an English clinical transcription (7 classes) with TF-IDF and a
calibrated Linear SVM, served by a Streamlit app.

> Educational project. Not a medical device. Do not enter real patient information.

## Results (249 unseen test notes)
| Model | Accuracy | Macro F1 | Weighted F1 | CV macro F1 (train) |
|---|---|---|---|---|
| **Linear SVM (calibrated), selected** | 0.956 | 0.959 | 0.956 | 0.955 |
| Logistic Regression | 0.952 | 0.952 | 0.952 | 0.951 |
| Multinomial Naive Bayes | 0.912 | 0.906 | 0.911 | 0.907 |
| Baseline (most frequent class) | 0.277 | 0.062 | 0.120 | - |

The model was chosen by cross-validated macro F1. Its lead over Logistic Regression is very small (one test note).

**Classes:** Cardiovascular / Pulmonary, ENT, Gastroenterology, Neurology, Obstetrics / Gynecology, Orthopedic, Urology.

## Data
[Medical Transcriptions](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions): 4,999 rows, 40 raw categories.
Many notes are repeated under several categories, so the data was reduced to 1,242 unique single-specialty notes.
Details: `data/dataset_source.md` and `results/cleaning_funnel.csv`.

## Run it
```bash
pip install -r requirements.txt          # Python 3.12 or newer
streamlit run app.py
```
Reproduce the training:
```bash
pip install -r requirements-notebook.txt
jupyter notebook NLP_Multiclass_Text_Classification.ipynb   # Restart and Run All
```
**Google Colab:** upload the notebook and choose *Runtime > Run all*. It downloads the data itself.
The last cell downloads the new model files. (Colab itself was not tested during preparation.)

## Structure
```
├── NLP_Multiclass_Text_Classification.ipynb   main implementation
├── app.py                       Streamlit app
├── text_preprocessing.py        written by the notebook, used by model and app
├── requirements.txt             app dependencies
├── requirements-notebook.txt    extra notebook dependencies
├── .streamlit/config.toml       theme
├── models/        best_model.joblib (cleaning + TF-IDF + classifier), metadata.json
├── data/          dataset_source.md
├── results/       metrics, confusion matrices, charts
├── presentation/  NLP_Project_Presentation.pptx
└── docs/          DEPLOYMENT.md, Viva_Preparation.docx
```

## Method
Quality checks → remove duplicates and overlapping labels → stratified 80:20 split (seed 42) →
cleaning (negations kept) → TF-IDF (1-2 grams) → 5-fold CV and light grid search on training data →
one test evaluation → save the whole pipeline.

## Limitations
Seven specialties only; one data source; label filtering makes the task easier than the raw 40 classes;
related notes may appear on both sides of the split; no external or clinical validation.

## Deployment
See `docs/DEPLOYMENT.md`.
