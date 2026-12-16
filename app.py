"""Streamlit interface for Gemini-powered rubric-guided answer evaluation."""

import math

from dotenv import load_dotenv
import streamlit as st

import evaluator as ev

load_dotenv()


st.set_page_config(
    page_title="Rubric-Guided Answer Evaluator",
    page_icon="📝",
    layout="wide",
)

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.total-box {background:#eef4ff; border:1px solid #c7d9ff; border-radius:12px;
            padding:18px; text-align:center;}
.total-box h1 {margin:0; color:#1d4ed8;}
</style>
""",
    unsafe_allow_html=True,
)

st.title("📝 AI-Based Rubric-Guided Evaluation of Handwritten Answers")
st.caption(
    "Upload a handwritten answer. Gemini reads it, marks it "
    "criterion-by-criterion against your rubric, and explains every mark."
)

with st.sidebar:
    st.header("⚙️ Settings")
    st.write("Scoring: Gemini API")
    st.warning(
        "Predicted marks are provisional and must be verified by a human "
        "before they are used."
    )
    st.caption(
        "The answer image and extracted text are sent to Gemini for "
        "transcription and scoring."
    )

left, right = st.columns([3, 2])
with left:
    question = st.text_area(
        "1. Question",
        height=90,
        placeholder="Explain the advantages of cloud computing.",
    )
    rubric_text = st.text_area(
        "3. Rubric (one criterion per line: `Criterion - marks`)",
        height=170,
        placeholder="Definition of cloud computing - 2 marks\nScalability - 2 marks",
    )
    model_answer = st.text_area("4. Model Answer (optional)", height=100)
with right:
    max_marks = st.number_input(
        "2. Maximum Marks",
        min_value=1.0,
        value=10.0,
        step=1.0,
    )
    uploaded = st.file_uploader(
        "5. Upload Handwritten Answer",
        type=["png", "jpg", "jpeg", "webp"],
    )
    if uploaded:
        st.image(uploaded, caption="Uploaded answer", use_container_width=True)

run = st.button("6. Evaluate Answer", type="primary", use_container_width=True)


def validate():
    """Return parsed criteria and an error message, if any."""
    if not question.strip():
        return None, "Please enter the question."

    criteria, bad_lines = ev.parse_rubric(rubric_text)
    if not criteria:
        return None, (
            "Could not read the rubric. Use lines like: "
            "Scalability - 2 marks"
        )
    if bad_lines:
        return None, (
            "These rubric lines could not be understood: "
            + "; ".join(bad_lines)
        )

    for criterion in criteria:
        maximum = criterion["max_marks"]
        if not math.isfinite(maximum) or maximum <= 0:
            return None, "Each rubric criterion must have a positive mark value."
        if not math.isclose(maximum / 0.5, round(maximum / 0.5), abs_tol=1e-8):
            return None, (
                "Each criterion maximum must use 0.5-mark increments because "
                "Gemini scores are requested in half-mark steps."
            )

    total = sum(criterion["max_marks"] for criterion in criteria)
    if not math.isclose(total, max_marks, rel_tol=0.0, abs_tol=1e-9):
        return None, (
            f"Rubric marks add up to {total:g} but Maximum Marks is "
            f"{max_marks:g}. Please make them match."
        )
    return criteria, None


def show_evaluation_error(exc, stage):
    """Show actionable messages for Gemini API failures."""
    if stage == "Gemini transcription":
        st.error(
            "Gemini could not transcribe the answer image. Check "
            "GEMINI_API_KEY, your network connection, and Gemini API access. "
            f"Details: {exc}"
        )
    elif stage == "Gemini scoring":
        st.error(
            "Gemini scoring failed. Check GEMINI_API_KEY, your network "
            f"connection, and Gemini API access. Details: {exc}"
        )
    else:
        st.error(f"{stage} failed: {exc}")


def show_results():
    result = st.session_state.get("result")
    ocr = st.session_state.get("ocr")
    if not ocr:
        return

    st.divider()
    st.subheader("7. Extracted Answer")
    if ocr.get("low_confidence"):
        st.warning(
            "Some portions of the handwriting could not be read confidently. "
            "Please verify the extracted text."
        )
        unclear_parts = ocr.get("unclear_parts", [])
        if unclear_parts:
            st.caption("Doubtful parts: " + ", ".join(map(str, unclear_parts)))

    edited = st.text_area(
        "You can correct the text and re-evaluate:",
        value=ocr.get("text", ""),
        height=180,
        key="edited_text",
    )
    if st.button("🔁 Re-evaluate with corrected text"):
        st.session_state["reeval"] = edited
        st.rerun()

    if not result:
        return

    st.subheader("8. Rubric-Based Evaluation")
    table = []
    for row in result["rows"]:
        evidence = row.get("evidence", "")
        if not evidence:
            evidence_text = "— none found —"
        elif row.get("evidence_verified"):
            evidence_text = f"“{evidence}”"
        else:
            evidence_text = f"⚠️ could not be verified: “{evidence}”"
        table.append(
            {
                "Criterion": row["criterion"],
                "Marks": f"{row['awarded']:g}/{row['max_marks']:g}",
                "Reason": row["reason"],
                "Evidence from answer": evidence_text,
            }
        )
    st.table(table)

    st.subheader("9. Total Marks")
    st.markdown(
        f"<div class='total-box'><h1>{result['total']:g} / "
        f"{result['max_total']:g}</h1></div>",
        unsafe_allow_html=True,
    )
    st.progress(min(result["total"] / result["max_total"], 1.0))

    st.subheader("10. Feedback")
    st.warning(
        "These predicted marks are provisional. A human must verify the "
        "extracted text, evidence, and every criterion score."
    )
    st.success(result.get("feedback") or "No feedback returned.")


def run_evaluation(criteria, text):
    with st.spinner("Sending the answer to Gemini for rubric-based scoring..."):
        st.session_state["result"] = ev.evaluate_answer(
            ev.create_gemini_client(),
            question,
            criteria,
            text,
            model_answer,
        )


if run:
    criteria, error = validate()
    if error:
        st.error(error)
    elif not uploaded:
        st.error("Please upload an image of the handwritten answer.")
    else:
        st.session_state.pop("result", None)
        st.session_state.pop("ocr", None)
        st.session_state.pop("reeval", None)
        st.session_state.pop("edited_text", None)
        try:
            image = ev.prepare_image(uploaded.getvalue())
        except (OSError, ValueError) as exc:
            st.error(f"The uploaded file could not be read as an image: {exc}")
        else:
            try:
                with st.spinner("Reading handwriting with Gemini..."):
                    ocr_result = ev.extract_text(ev.create_gemini_client(), image)
                if not isinstance(ocr_result, dict):
                    raise ValueError("Gemini returned an invalid transcription result.")
            except Exception as exc:
                show_evaluation_error(exc, "Gemini transcription")
            else:
                extracted_text = ocr_result.get("text")
                if not isinstance(extracted_text, str) or not extracted_text.strip():
                    ocr_result["text"] = ""
                    ocr_result["low_confidence"] = True
                    st.session_state["ocr"] = ocr_result
                    st.warning(
                        "No text could be read from this image. You can enter "
                        "the answer below manually or upload a clearer image."
                    )
                else:
                    st.session_state["ocr"] = ocr_result
                    try:
                        run_evaluation(criteria, extracted_text)
                    except Exception as exc:
                        show_evaluation_error(exc, "Gemini scoring")

elif st.session_state.get("reeval") is not None:
    corrected_text = st.session_state["reeval"]
    st.session_state["reeval"] = None
    criteria, error = validate()
    if error:
        st.error(error)
    elif not corrected_text.strip():
        st.error("Please enter or keep some extracted answer text.")
    else:
        try:
            st.session_state.pop("result", None)
            st.session_state["ocr"]["text"] = corrected_text
            run_evaluation(criteria, corrected_text)
        except Exception as exc:
            show_evaluation_error(exc, "Gemini scoring")

show_results()
