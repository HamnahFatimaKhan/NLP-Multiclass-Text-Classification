"""Streamlit app: medical specialty classification. Loads the model saved by the notebook."""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from text_preprocessing import clean_text  # noqa: F401 (the saved pipeline needs this module)

BASE = Path(__file__).parent
NAVY, TEAL, GREY = "#1F4E79", "#12877F", "#C5CED8"
MIN_WORDS, MIN_KNOWN_TERMS, MAX_CHARS, LOW_CONFIDENCE = 10, 5, 30_000, 0.60

# Short illustrative notes written for this demo (not taken from the dataset)
EXAMPLES = {
    "Heart / lungs": "Patient presents with crushing substernal chest pain and shortness of breath. ECG shows ST elevation. Cardiac catheterization revealed severe stenosis of the left anterior descending coronary artery and a stent was deployed.",
    "Knee": "Right knee pain after a twisting injury while playing football. Joint line tenderness and effusion noted. MRI shows a torn medial meniscus. Arthroscopy of the knee with partial meniscectomy is planned.",
    "Digestive": "Patient reports rectal bleeding and change in bowel habits. Colonoscopy was performed and the scope was advanced to the cecum. Two sessile polyps in the sigmoid colon were removed with snare polypectomy.",
    "Urinary": "Elderly male with gross hematuria and difficulty voiding. Cystoscopy shows an enlarged prostate obstructing the urethra and a small bladder tumor. PSA is elevated and transrectal biopsy is advised.",
    "Brain / nerves": "Patient has recurrent seizures and new weakness of the left arm. Neurological exam shows hyperreflexia and an unsteady gait. MRI of the brain and EEG were ordered. Cranial nerves are intact.",
}

st.set_page_config(page_title="Clinical Note Classifier", page_icon="🩺", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1100px; padding-top: 3.5rem;}
.hero {background: linear-gradient(120deg,#1F4E79,#12877F); color:#fff; padding:2rem; border-radius:14px; margin-bottom:1.2rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2rem;} .hero p {margin:.5rem 0 0; font-size:1.05rem;}
.result {border:1px solid #C5CED8; border-left:6px solid #12877F; border-radius:10px; padding:1rem 1.3rem; margin:.5rem 0 1rem;}
.result .label {font-size:1.7rem; font-weight:700; color:#1F4E79;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return joblib.load(BASE / "models" / "best_model.joblib")


@st.cache_data
def load_metadata():
    return json.loads((BASE / "models" / "metadata.json").read_text())


@st.cache_data
def load_csv(name):
    return pd.read_csv(BASE / "results" / name)


try:
    model, meta = load_model(), load_metadata()
except Exception as error:
    st.error("The saved model could not be loaded. Check that the `models/` folder was uploaded and that "
             "the installed scikit-learn version matches requirements.txt.")
    st.exception(error)
    st.stop()


def bar_chart(frame, x, y, highlight=None, percent=True):
    axis = alt.Axis(format=".0%") if percent else alt.Axis()
    color = alt.condition(alt.datum[y] == highlight, alt.value(TEAL), alt.value(GREY)) if highlight else alt.value(NAVY)
    base = alt.Chart(frame).encode(
        y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(f"{x}:Q", title=None, axis=axis, scale=alt.Scale(domain=[0, 1]) if percent else alt.Undefined))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=color, tooltip=[y, alt.Tooltip(f"{x}:Q", format=".1%" if percent else "d")])
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text(f"{x}:Q", format=".1%" if percent else "d"))
    st.altair_chart((bars + labels).properties(height=38 * len(frame)), width="stretch")


def check_input(text):
    """Return an error message, or None if the text can be classified."""
    if not text.strip():
        return "Please enter some text first."
    if len(text) > MAX_CHARS:
        return f"The text is too long. Please keep it under {MAX_CHARS:,} characters."
    if len(text.split()) < MIN_WORDS:
        return f"Please enter at least {MIN_WORDS} words so there is enough information."
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < 0.8:
        return "Only English text is supported."
    known = model[:-1].transform([text]).nnz
    if known < MIN_KNOWN_TERMS:
        return "The model recognises almost none of these words. Please enter an English clinical note."
    return None


def home():
    st.markdown('<div class="hero"><h1>Clinical Note Classifier</h1><p>NLP semester project: predicting the medical '
                'specialty of a transcription with TF-IDF and machine learning.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Specialties", len(meta["classes"]))
    c2.metric("Unique notes used", f'{meta["n_samples"]:,}')
    c3.metric("Test macro F1", f'{meta["metrics"]["f1_macro"]:.3f}')
    left, right = st.columns(2)
    with left:
        st.subheader("Objective")
        st.write("Suggest which department a free-text medical note belongs to, to support document routing and search.")
        st.subheader("How it works")
        st.markdown("1. The text is cleaned (negations such as *no* and *not* are kept).\n"
                    "2. TF-IDF turns words and word pairs into numbers.\n"
                    f"3. A {meta['model_name']} scores all {len(meta['classes'])} specialties.")
    with right:
        st.subheader("How to use")
        st.markdown("1. Open **Classify Text** in the sidebar.\n2. Paste an English clinical note, or pick an example.\n"
                    "3. Press **Predict** and read the probabilities.")
        st.subheader("Supported specialties")
        st.markdown("\n".join(f"- {c}" for c in meta["classes"]))
    st.warning("Educational demo, not a medical device. Do not enter real patient information.")


def classify():
    st.title("Classify Text")
    st.caption("The model only knows these specialties: " + ", ".join(meta["classes"]) +
               ". Do not enter real patient information.")
    st.write("**Try an example**")
    for column, (name, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(name, width="stretch", on_click=st.session_state.update, kwargs={"note": text})
    note = st.text_area("Clinical note", key="note", height=220, placeholder="Paste or type an English clinical note...")
    if not st.button("Predict", type="primary"):
        return
    problem = check_input(note)
    if problem:
        st.error(problem)
        return
    probabilities = model.predict_proba([note])[0]
    table = pd.DataFrame({"Specialty": model.classes_, "Probability": probabilities}).sort_values("Probability", ascending=False)
    top = table.iloc[0]
    st.markdown(f'<div class="result">Predicted specialty<div class="label">{top.Specialty}</div>'
                f'Estimated probability: <b>{top.Probability:.1%}</b></div>', unsafe_allow_html=True)
    if top.Probability < LOW_CONFIDENCE:
        st.warning("Low confidence: the note may be vague, mixed, or outside the supported specialties.")
    st.subheader("Probability across all specialties")
    bar_chart(table, "Probability", "Specialty", highlight=top.Specialty)
    st.caption("Probabilities come from sigmoid calibration of the SVM. They are estimates over these specialties only, "
               "so an unrelated note can still receive a high value.")


def model_info():
    m = meta["metrics"]
    st.title("Model Information")
    st.write(f"**Selected model:** {meta['model_name']}, chosen by highest cross-validated macro F1.")
    cols = st.columns(4)
    for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Macro precision", "precision_macro"),
                                        ("Macro recall", "recall_macro"), ("Macro F1", "f1_macro")]):
        col.metric(label, f"{m[key]:.1%}")
    st.caption(f"Measured on {meta['n_test']} unseen test notes. 95% bootstrap interval for macro F1: "
               f"{m['f1_macro_ci95'][0]:.3f} to {m['f1_macro_ci95'][1]:.3f}.")
    tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Confusion matrix", "Per class", "Dataset"])
    with tab1:
        comparison = load_csv("model_comparison.csv")
        shown = comparison[["Model", "Accuracy", "F1 (macro)", "F1 (weighted)", "CV macro F1"]].copy()
        for column in shown.columns[1:]:
            shown[column] = shown[column].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
        st.dataframe(shown, hide_index=True, width="stretch")
        st.write("**Test macro F1 by model**")
        bar_chart(comparison, "F1 (macro)", "Model", highlight=meta["model_name"])
    with tab2:
        st.image(str(BASE / "results" / "confusion_matrix.png"), width=700)
        st.write("Rows are the true specialty, columns the prediction. The diagonal holds correct answers.")
    with tab3:
        report = load_csv("classification_report.csv").set_index("class")
        st.dataframe(report.style.format("{:.3f}", subset=["precision", "recall", "f1-score"], na_rep="-")
                     .format("{:.0f}", subset=["support"]), width="stretch")
    with tab4:
        st.write(f"{meta['n_raw_rows']:,} raw rows → {meta['n_samples']:,} unique notes "
                 f"({meta['n_train']} train, {meta['n_test']} test).")
        counts = pd.DataFrame(list(meta["class_counts"].items()), columns=["Specialty", "Notes"])
        bar_chart(counts, "Notes", "Specialty", percent=False)


def about():
    st.title("About the Project")
    st.subheader("Methodology")
    st.write("Explore → check quality → remove duplicates and overlapping labels → stratified 80:20 split → "
             "TF-IDF → compare three models with 5-fold cross-validation → test once → save the pipeline.")
    st.subheader("Preprocessing")
    st.write("Lowercasing, removal of HTML, URLs, digits and punctuation, tokenisation and stopword removal. "
             "Negations are kept. Stemming was tested and gave no clear benefit.")
    st.subheader("TF-IDF")
    st.write("A term gets a high weight when it is frequent in this note but rare across notes. "
             f"We use single words and word pairs, up to {meta['vocabulary_size']:,} features.")
    st.subheader("Models")
    st.write("Multinomial Naive Bayes, Logistic Regression and a Linear SVM with sigmoid calibration for probabilities.")
    st.subheader("Typical words per specialty (training data)")
    st.dataframe(pd.DataFrame([(c, ", ".join(w)) for c, w in meta["top_terms"].items()],
                              columns=["Specialty", "Terms"]), hide_index=True, width="stretch")
    st.subheader("Dataset source and acknowledgements")
    st.markdown("*Medical Transcriptions*, compiled by Tara Boyle from [mtsamples.com](https://mtsamples.com): "
                "[Kaggle page](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions). "
                "Built with scikit-learn and Streamlit.")
    st.subheader("Limitations")
    st.write("Seven specialties only, one data source, no clinical validation. Not for medical decisions.")


st.navigation([
    st.Page(home, title="Home", icon=":material/home:", default=True),
    st.Page(classify, title="Classify Text", icon=":material/edit_note:"),
    st.Page(model_info, title="Model Information", icon=":material/monitoring:"),
    st.Page(about, title="About Project", icon=":material/info:"),
]).run()
