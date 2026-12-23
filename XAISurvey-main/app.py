import os
import random
import re
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# ==========================================================
# CONFIGURATION
# ==========================================================
st.set_page_config(page_title="Text Interpretation Survey", layout="wide")
st.title("Text Interpretation Study")

# Set this to False to hide the optional explanation box on EVERY question.
# The multiple-choice answer remains mandatory in either setting.
SHOW_TEXT = True

# Each survey contains 25 original dataset examples.
# Each example is shown on four separate pages (one anonymous explanation
# per page), giving 100 mandatory multiple-choice questions per survey.
N_SURVEYS = 43
EXAMPLES_PER_SURVEY = 25
EXAMPLES_PER_DATASET = {
    "FairRationales": 8,
    "HateXplain": 8,
    "e-SNLI": 9,
}

# Seven fixed examples appear in every survey version: 2 FairRationales,
# 2 HateXplain and 3 e-SNLI.
SHARED_PER_DATASET = {
    "FairRationales": 2,
    "HateXplain": 2,
    "e-SNLI": 3,
}
RANDOM_SEED = 42

# Classification choices are specific to the source dataset.
CLASS_OPTIONS = {
    "HateXplain": ["Hate speech", "Normal", "Offensive"],
    "FairRationales": ["Positive", "Negative", "No sentiment"],
    "e-SNLI": ["Entailment", "Contradiction", "Neutral"],
}

# Read ALL survey content and model classifications directly from the
# original experiment-results file. No separate survey_data.csv is required.
MODEL_NAMES = ["GPT", "Claude", "Gemini", "Llama"]
MODEL_COLUMNS = [(name, f"explanation_{name}") for name in MODEL_NAMES]


def clean_display_text(value):
    """Remove anonymization tokens such as <user> from participant-facing text.

    The original results CSV is not modified. No replacement tags are added.
    """
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"<\s*user\s*>", "", text, flags=re.IGNORECASE)
    # Clean up extra spaces left where username placeholders were removed.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.;!?])", r"\1", text)
    return text.strip()

# ==========================================================
# LOAD AND PREPARE THE ORIGINAL RESULTS FILE
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, "track_A_llm_results.csv")

if not os.path.isfile(RESULTS_FILE):
    st.error(
        "track_A_llm_results.csv was not found. Keep it in the same folder as app.py."
    )
    st.stop()

results_df = pd.read_csv(RESULTS_FILE, dtype=str).fillna("")
required_results_columns = [
    "dataset", "example_id", "input_text", "model", "predicted_label", "explanation"
]
missing_results = [c for c in required_results_columns if c not in results_df.columns]
if missing_results:
    st.error(
        "track_A_llm_results.csv is missing required columns: "
        + ", ".join(missing_results)
    )
    st.stop()

# Keep only the four models used in this survey.
results_df = results_df[results_df["model"].isin(MODEL_NAMES)].copy()
if results_df.empty:
    st.error("No results were found for GPT, Claude, Gemini and Llama.")
    st.stop()

if results_df.duplicated(["dataset", "example_id", "model"]).any():
    st.error(
        "track_A_llm_results.csv contains duplicate dataset/example_id/model records."
    )
    st.stop()

# Every original example must have the same input text across its four model rows.
text_counts = results_df.groupby(["dataset", "example_id"])["input_text"].nunique()
if (text_counts > 1).any():
    st.error("An example has inconsistent input_text values across its model results.")
    st.stop()

model_counts = results_df.groupby(["dataset", "example_id"])["model"].nunique()
if (model_counts != len(MODEL_NAMES)).any():
    st.error(
        "Every example must have one result from each of the four models "
        "(GPT, Claude, Gemini and Llama)."
    )
    st.stop()

# Build one internal row per original example. The explanations and labels are
# taken directly from the original CSV; no data is duplicated into another file.
base_df = (
    results_df.pivot(
        index=["dataset", "example_id"],
        columns="model",
        values=["explanation", "predicted_label"],
    )
    .reset_index()
)
base_df.columns = [
    "_".join(str(part) for part in col if str(part)) if isinstance(col, tuple) else str(col)
    for col in base_df.columns
]

# Recover the original input text for each dataset/example pair.
input_texts = (
    results_df.drop_duplicates(["dataset", "example_id"])
    .set_index(["dataset", "example_id"])["input_text"]
)
base_df["sample_text"] = [
    input_texts.loc[(row.dataset, row.example_id)]
    for row in base_df[["dataset", "example_id"]].itertuples(index=False)
]
base_df["id"] = base_df["dataset"].astype(str) + "_" + base_df["example_id"].astype(str)

# Create direct lookup from the original model output rows. These classifications
# are used in the participant-facing explanation sentence, but model names are
# never displayed in the survey.
classification_lookup = {
    (str(row.dataset), str(row.example_id), str(row.model)): str(row.predicted_label).strip()
    for row in results_df[["dataset", "example_id", "model", "predicted_label"]]
        .itertuples(index=False)
}

unknown_datasets = sorted(set(base_df["dataset"]) - set(CLASS_OPTIONS))
if unknown_datasets:
    st.error("No classification options are configured for: " + ", ".join(unknown_datasets))
    st.stop()

# Confirm that all four explanations are present for every example.
for model_name in MODEL_NAMES:
    explanation_column = f"explanation_{model_name}"
    if explanation_column not in base_df.columns:
        st.error(f"Could not prepare explanation data for {model_name}.")
        st.stop()
    if (base_df[explanation_column].astype(str).str.strip() == "").any():
        st.error(f"Some examples have an empty explanation for {model_name}.")
        st.stop()

# Stable dataset order for reproducible survey composition.
dataset_order = ["FairRationales", "HateXplain", "e-SNLI"]
base_df["dataset"] = pd.Categorical(base_df["dataset"], categories=dataset_order, ordered=True)
base_df = base_df.sort_values(["dataset", "example_id"]).reset_index(drop=True)
base_df["dataset"] = base_df["dataset"].astype(str)

# ==========================================================
# SURVEY GENERATION
# ==========================================================
def generate_survey_examples(dataframe, n_surveys=N_SURVEYS):
    """Create 43 versions: 7 fixed plus 18 variable examples per version.

    Each version contains 8 FairRationales, 8 HateXplain and 9 e-SNLI
    examples (25 total). Variable examples are allocated without reuse.
    """
    shared_parts = []
    remaining_by_dataset = {}

    for dataset_name, required_count in EXAMPLES_PER_DATASET.items():
        group = dataframe[dataframe["dataset"] == dataset_name].copy()
        if len(group) < required_count:
            raise ValueError(
                f"{dataset_name} has {len(group)} examples; "
                f"{required_count} are required per survey."
            )

        shared_count = SHARED_PER_DATASET[dataset_name]
        shared = group.sample(n=shared_count, random_state=RANDOM_SEED)
        shared_parts.append(shared)
        remaining_by_dataset[dataset_name] = group.drop(index=shared.index).sample(
            frac=1, random_state=RANDOM_SEED
        ).reset_index(drop=True)

    shared_examples = pd.concat(shared_parts, ignore_index=True)
    unique_counts = {
        name: count - SHARED_PER_DATASET[name]
        for name, count in EXAMPLES_PER_DATASET.items()
    }

    for name, count in unique_counts.items():
        needed = count * n_surveys
        if len(remaining_by_dataset[name]) < needed:
            raise ValueError(
                f"Not enough unique {name} examples for {n_surveys} survey versions."
            )

    versions = {}
    for survey_number in range(n_surveys):
        selected = [shared_examples]
        for dataset_name, count in unique_counts.items():
            start = survey_number * count
            selected.append(remaining_by_dataset[dataset_name].iloc[start:start + count])

        examples = pd.concat(selected, ignore_index=True)
        examples = examples.sample(frac=1, random_state=RANDOM_SEED + survey_number)
        versions[f"survey_{survey_number + 1}"] = examples.reset_index(drop=True)

    return versions


def expand_examples_to_questions(examples, survey_number):
    """Turn 25 examples into 100 pages, hiding and randomizing model identity."""
    rng = random.Random(RANDOM_SEED + survey_number * 1009)
    pages = []

    for _, example in examples.iterrows():
        approaches = MODEL_COLUMNS.copy()
        rng.shuffle(approaches)

        for anonymous_position, (source_model, explanation_column) in enumerate(approaches, start=1):
            lookup_key = (str(example["dataset"]), str(example["example_id"]), source_model)
            # Preserve the exact original model output for the researcher's
            # response dataset, separately from any participant-facing wording.
            ai_original_classification = classification_lookup[lookup_key]
            ai_original_explanation = str(example[explanation_column]).strip()

            model_class = ai_original_classification
            model_explanation = ai_original_explanation

            # A single GPT response was a refusal rather than a valid class label.
            # Keep it transparent without presenting the refusal text as a class.
            if model_class.lower().startswith("i'm sorry"):
                model_class = "no classification provided"

            if example["dataset"] == "e-SNLI":
                framed_explanation = (
                    f"I think this hypothesis has {model_class} because {model_explanation}"
                )
            else:
                framed_explanation = (
                    f"I think this sentence is {model_class} because {model_explanation}"
                )

            pages.append({
                "question_id": f"{example['id']}_p{anonymous_position}",
                "dataset": example["dataset"],
                "example_id": example["example_id"],
                "sample_text": example["sample_text"],
                "explanation": framed_explanation,
                # Researcher-side metadata; never displayed to participants.
                "source_model": source_model,
                "model_classification": model_class,
                "ai_original_classification": ai_original_classification,
                "ai_original_explanation": ai_original_explanation,
                "anonymous_position": anonymous_position,
            })

    # Mix all 100 pages so the four versions of an example are not adjacent.
    rng.shuffle(pages)
    return pd.DataFrame(pages)


if "survey_examples" not in st.session_state:
    st.session_state.survey_examples = generate_survey_examples(base_df)

survey_names = list(st.session_state.survey_examples.keys())
survey_choice = st.sidebar.selectbox("Select Survey Version", survey_names)
survey_number = int(survey_choice.split("_")[-1])

# Reset progress if the selected survey version changes.
if st.session_state.get("active_survey") != survey_choice:
    st.session_state.active_survey = survey_choice
    st.session_state.page_idx = 0
    st.session_state.finished = False
    st.session_state.demographics = {}
    st.session_state.answers = {}

selected_examples = st.session_state.survey_examples[survey_choice]
survey_df = expand_examples_to_questions(selected_examples, survey_number)
TOTAL_QUESTIONS = len(survey_df)

if len(selected_examples) != EXAMPLES_PER_SURVEY or TOTAL_QUESTIONS != 100:
    st.error("Survey generation check failed: expected 25 examples and 100 questions.")
    st.stop()

RESPONSES_FILE = os.path.join(BASE_DIR, f"Responses_{survey_choice}.csv")

# ==========================================================
# SESSION STATE
# ==========================================================
st.session_state.setdefault("page_idx", 0)
st.session_state.setdefault("finished", False)
st.session_state.setdefault("demographics", {})
st.session_state.setdefault("answers", {})

# ==========================================================
# SAVE RESPONSES
# ==========================================================
def save_question(question_index):
    question = survey_df.iloc[question_index]
    answer = st.session_state.answers.get(str(question_index), {})

    response = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "survey_version": survey_choice,
        "question_number": question_index + 1,
        "question_id": question["question_id"],
        "dataset": question["dataset"],
        "example_id": question["example_id"],
        "selected_class": answer.get("selected_class", ""),
        "participant_reason": answer.get("participant_reason", ""),
        # Researcher-side metadata; not shown in the participant interface.
        "source_model": question["source_model"],
        "ai_original_classification": question["ai_original_classification"],
        "ai_original_explanation": question["ai_original_explanation"],
        "anonymous_position": question["anonymous_position"],
    }
    for key, value in st.session_state.demographics.items():
        response[f"demo_{key}"] = value

    new_row = pd.DataFrame([response])
    if os.path.exists(RESPONSES_FILE):
        old = pd.read_csv(RESPONSES_FILE, dtype=str).fillna("")

        # Backward compatibility: response files created by older app versions
        # may not contain the newer survey_version/question_number columns.
        if "survey_version" not in old.columns:
            old["survey_version"] = ""
        if "question_number" not in old.columns:
            old["question_number"] = ""

        # Remove an earlier saved copy of this exact question, if present.
        same_question = (
            (old["survey_version"].astype(str) == str(survey_choice)) &
            (old["question_number"].astype(str) == str(question_index + 1))
        )
        old = old.loc[~same_question].copy()
        new_row = pd.concat([old, new_row], ignore_index=True, sort=False).fillna("")

    new_row.to_csv(RESPONSES_FILE, index=False)


def save_all_completed_answers():
    for index in range(TOTAL_QUESTIONS):
        answer = st.session_state.answers.get(str(index), {})
        if answer.get("selected_class"):
            save_question(index)

# ==========================================================
# NAVIGATION HELPERS
# ==========================================================
def go_previous():
    st.session_state.page_idx -= 1
    st.rerun()


def go_next():
    index = st.session_state.page_idx - 2
    selected_class = st.session_state.get(f"class_{index}")
    if not selected_class:
        st.error("Please select one classification option before continuing.")
        return

    reason = st.session_state.get(f"reason_{index}", "") if SHOW_TEXT else ""
    st.session_state.answers[str(index)] = {
        "selected_class": selected_class,
        "participant_reason": reason,
    }
    save_question(index)
    st.session_state.page_idx += 1
    st.rerun()

# ==========================================================
# PAGE 0 — INTRODUCTION (NO AI/LLM DISCLOSURE)
# ==========================================================
page_idx = st.session_state.page_idx

if page_idx == 0:
    st.header("Study Information")
    st.markdown("""
Thank you for participating in this study.

You will read short text samples and a short explanation about each sample. Please decide which category best describes the text. There are no right or wrong answers for this survey; we are interested in your own judgment.

Your classification choice is required for every question. You may optionally explain the reason for your choice when the text box is available.
""")
    st.info("Please read each text and explanation carefully before answering.")
    if st.button("I Understand — Start Survey"):
        st.session_state.page_idx = 1
        st.rerun()
    st.stop()

# ==========================================================
# PAGE 1 — DEMOGRAPHICS (RETAINED FROM THE PREVIOUS APP)
# ==========================================================
if page_idx == 1:
    st.header("Demographics")
    d = st.session_state.demographics

    age_options = ["Select..."] + [str(x) for x in range(18, 101)]
    gender_options = ["Select...", "Female", "Male", "Other", "Prefer not to say"]
    ethnicity_options = [
        "Select...", "American Indian or Alaska Native", "Asian",
        "Black or African American", "Native Hawaiian or Other Pacific Islander",
        "White", "Other", "Prefer not to say",
    ]
    education_options = [
        "Select...", "No Education", "High school", "College",
        "Bachelor’s", "Master's", "PhD", "Prefer not to say",
    ]
    employment_options = [
        "Select...", "Full-time", "Part-time", "Student", "Unemployed", "Other",
    ]
    income_options = ["Select...", "<25k", "25k–50k", "50k–75k", "75k+", "Prefer not to say"]
    marital_options = ["Select...", "Single", "Married", "Divorced", "Widowed", "Prefer not to say"]
    nationality_options = [
        "Select...", "Afghan", "Albanian", "Algerian", "American", "Argentine",
        "Australian", "Austrian", "Bangladeshi", "Belgian", "Brazilian", "British",
        "Canadian", "Chinese", "Danish", "Dutch", "Egyptian", "Finnish", "French",
        "German", "Greek", "Indian", "Indonesian", "Iranian", "Iraqi", "Irish",
        "Italian", "Japanese", "Malaysian", "Nepalese", "New Zealander", "Nigerian",
        "Norwegian", "Pakistani", "Polish", "Portuguese", "Russian", "Saudi",
        "Somali", "South African", "South Korean", "Spanish", "Sri Lankan", "Swedish",
        "Swiss", "Syrian", "Turkish", "Ukrainian", "Other", "Prefer not to say",
    ]

    def demographic_select(label, key, options):
        current = d.get(key, "Select...")
        index = options.index(current) if current in options else 0
        d[key] = st.selectbox(label, options, index=index, key=f"demo_widget_{key}")

    demographic_select("Age", "age", age_options)
    demographic_select("Gender", "gender", gender_options)
    demographic_select("Ethnicity", "ethnicity", ethnicity_options)
    demographic_select("Education", "education", education_options)
    demographic_select("Employment", "employment", employment_options)
    demographic_select("Income", "income", income_options)
    demographic_select("Marital Status", "marital_status", marital_options)
    demographic_select("Nationality", "nationality", nationality_options)

    left, right = st.columns(2)
    with left:
        if st.button("Previous"):
            st.session_state.page_idx = 0
            st.rerun()
    with right:
        if st.button("Continue to Survey"):
            missing_demographics = [
                label for label, key in [
                    ("Age", "age"), ("Gender", "gender"), ("Ethnicity", "ethnicity"),
                    ("Education", "education"), ("Employment", "employment"),
                    ("Income", "income"), ("Marital status", "marital_status"),
                    ("Nationality", "nationality"),
                ] if not d.get(key) or d.get(key) == "Select..."
            ]
            if missing_demographics:
                st.error("Please complete: " + ", ".join(missing_demographics))
            else:
                st.session_state.page_idx = 2
                st.rerun()
    st.stop()

# ==========================================================
# QUESTION PAGES — ONE EXPLANATION AND ONE REQUIRED MCQ PER PAGE
# ==========================================================
if page_idx >= 2:
    question_index = page_idx - 2

    if question_index >= TOTAL_QUESTIONS:
        st.success("You have completed the survey. Thank you for participating!")
        save_all_completed_answers()
        if os.path.exists(RESPONSES_FILE):
            with open(RESPONSES_FILE, "rb") as file:
                st.download_button(
                    "Download responses CSV", file,
                    file_name=os.path.basename(RESPONSES_FILE),
                    mime="text/csv",
                )
        st.stop()

    q = survey_df.iloc[question_index]
    question_number = question_index + 1
    dataset_name = q["dataset"]
    options = CLASS_OPTIONS[dataset_name]
    previous_answer = st.session_state.answers.get(str(question_index), {})

    st.markdown(f"## Question {question_number} out of {TOTAL_QUESTIONS}")
    st.write(
        "Please read the text and the explanation below. Then choose the category "
        "that you think best describes the text."
    )

    st.markdown("### Here is the text:")
    st.info(clean_display_text(q["sample_text"]))

    st.markdown("### My explanation about this text:")
    st.write(clean_display_text(q["explanation"]))

    st.markdown("---")
    st.markdown(
        "**If you were asked to classify the text above, which one of the following "
        "represents it best?**"
    )

    saved_choice = previous_answer.get("selected_class", "")
    widget_key = f"class_{question_index}"
    if widget_key not in st.session_state:
        st.session_state[widget_key] = saved_choice if saved_choice in options else None

    st.radio(
        "Select one classification (required):",
        options,
        key=widget_key,
        index=None,
    )

    if SHOW_TEXT:
        st.markdown("**Why do you think the option selected by you best represents this text?**")
        st.caption("Optional — you may leave this blank.")
        st.text_area(
            "Your reason (optional)",
            value=previous_answer.get("participant_reason", ""),
            key=f"reason_{question_index}",
            height=100,
            label_visibility="collapsed",
        )

    st.markdown("---")
    previous_col, next_col = st.columns(2)
    with previous_col:
        if st.button("Previous", disabled=(question_index == 0)):
            current_choice = st.session_state.get(widget_key)
            if current_choice:
                st.session_state.answers[str(question_index)] = {
                    "selected_class": current_choice,
                    "participant_reason": st.session_state.get(f"reason_{question_index}", "") if SHOW_TEXT else "",
                }
                save_question(question_index)
            go_previous()

    with next_col:
        button_label = "Finish & Save" if question_index == TOTAL_QUESTIONS - 1 else "Next"
        if st.button(button_label, type="primary"):
            selected_class = st.session_state.get(widget_key)
            if not selected_class:
                st.error("Please select one classification option before continuing.")
            else:
                st.session_state.answers[str(question_index)] = {
                    "selected_class": selected_class,
                    "participant_reason": st.session_state.get(f"reason_{question_index}", "") if SHOW_TEXT else "",
                }
                save_question(question_index)
                if question_index == TOTAL_QUESTIONS - 1:
                    st.session_state.finished = True
                    st.session_state.page_idx = TOTAL_QUESTIONS + 2
                else:
                    st.session_state.page_idx += 1
                st.rerun()
