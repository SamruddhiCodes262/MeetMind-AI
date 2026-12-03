
import streamlit as st
import pandas as pd
import json
import os
import re
import io
from datetime import datetime, date
from difflib import SequenceMatcher
from google import genai
from pypdf import PdfReader
import dateparser
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="MeetMind AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #100b24, #21113c, #32164b);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
[data-testid="stSidebar"] {
    background-color: #170e2b;
}
.stButton button {
    background: linear-gradient(90deg, #8b5cf6, #c084fc);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: bold;
}
div[data-testid="stMetric"] {
    background-color: #291b43;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# API CONFIGURATION
# ==================================================

api_key = st.secrets.get(
    "GEMINI_API_KEY",
    os.getenv("GEMINI_API_KEY", "")
)

with st.sidebar:
    st.title("🧠 MeetMind AI")
    st.caption("Your intelligent meeting assistant")
    st.divider()

    if not api_key:
        api_key = st.text_input(
            "Enter Gemini API Key",
            type="password"
        )

    st.info(
        "Convert meeting conversations into "
        "organized summaries and action plans."
    )

if not api_key:
    st.warning(
        "Please add GEMINI_API_KEY in Streamlit Secrets."
    )
    st.stop()

client = genai.Client(api_key=api_key)

# ==================================================
# SESSION STATE
# ==================================================

defaults = {
    "tasks": [],
    "summary": "",
    "decisions": [],
    "speaker_segments": [],
    "meeting_history": [],
    "evaluation": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ==================================================
# FILE TEXT EXTRACTION
# ==================================================

def extract_text(uploaded_file):

    if uploaded_file is None:
        return ""

    if uploaded_file.name.lower().endswith(".txt"):
        return uploaded_file.getvalue().decode(
            "utf-8",
            errors="ignore"
        )

    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return ""

# ==================================================
# SPEAKER-WISE SEGMENTATION
# ==================================================

def segment_transcript(transcript):

    segments = []

    for line in transcript.splitlines():

        line = line.strip()

        if not line:
            continue

        match = re.match(
            r"^([A-Za-z][A-Za-z .'-]{0,40}):\s*(.+)$",
            line
        )

        if match:
            segments.append({
                "speaker": match.group(1).strip(),
                "statement": match.group(2).strip()
            })

        else:
            segments.append({
                "speaker": "Unknown",
                "statement": line
            })

    return segments

# ==================================================
# DATE VALIDATION
# ==================================================

def validate_deadline(deadline):

    if not deadline or str(deadline).strip().lower() in [
        "not specified",
        "none",
        "unknown",
        ""
    ]:
        return "Not specified", "Missing deadline"

    deadline = str(deadline).strip()

    current_date = datetime.now()

    parsed = None

    # Try common date formats first
    formats = [
        "%d %B %Y",
        "%d %b %Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%d %B",
        "%d %b"
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(deadline, fmt)

            # If the year was not provided, use current year
            if "%Y" not in fmt:
                parsed = parsed.replace(
                    year=current_date.year
                )

            break

        except ValueError:
            continue

    # Handle relative expressions such as tomorrow,
    # next Friday, today and next week
    if parsed is None:
        parsed = dateparser.parse(
            deadline,
            settings={
                "RELATIVE_BASE": current_date,
                "PREFER_DATES_FROM": "current_period",
                "DATE_ORDER": "DMY",
                "STRICT_PARSING": True
            }
        )

    if parsed is None:
        return deadline, "Unrecognized date - Review required"

    parsed_date = parsed.date()

    if parsed_date < current_date.date():
        return (
            parsed_date.strftime("%d %b %Y"),
            "Past deadline"
        )

    return (
        parsed_date.strftime("%d %b %Y"),
        "Valid"
    )

# ==================================================
# OWNER VALIDATION
# ==================================================

def validate_owner(owner):

    if not owner or str(owner).strip().lower() in [
        "unassigned",
        "not specified",
        "none",
        "unknown",
        ""
    ]:
        return "Missing owner"

    return "Assigned"

# ==================================================
# DUPLICATE DETECTION
# ==================================================

def detect_duplicates(tasks):

    results = []

    for i, task in enumerate(tasks):

        task_text = re.sub(
            r"\W+",
            " ",
            str(task.get("task", "")).lower()
        ).strip()

        duplicate_of = ""

        for j in range(i):

            previous = re.sub(
                r"\W+",
                " ",
                str(tasks[j].get("task", "")).lower()
            ).strip()

            similarity = SequenceMatcher(
                None,
                task_text,
                previous
            ).ratio()

            if task_text and (
                task_text == previous
                or similarity >= 0.85
            ):
                duplicate_of = f"Task {j + 1}"
                break

        if duplicate_of:
            task["duplicate_check"] = (
                f"Possible duplicate of {duplicate_of}"
            )
        else:
            task["duplicate_check"] = "Unique"

        results.append(task)

    return results

# ==================================================
# TASK VALIDATION
# ==================================================

def process_tasks(tasks):

    processed = []

    for original_task in tasks:

        task = dict(original_task)

        task["owner_check"] = validate_owner(
            task.get("owner", "")
        )

        normalized_date, date_status = validate_deadline(
            task.get("deadline", "")
        )

        task["validated_deadline"] = normalized_date
        task["date_check"] = date_status

        processed.append(task)

    return detect_duplicates(processed)

# ==================================================
# GEMINI RESPONSE CLEANING
# ==================================================

def clean_json(text):

    text = text.strip()

    text = re.sub(
        r"^```json\s*",
        "",
        text
    )

    text = re.sub(
        r"^```\s*",
        "",
        text
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    return text.strip()

# ==================================================
# MEETING ANALYSIS
# ==================================================

def analyze_meeting(transcript, segments):

    speaker_text = "\n".join(
        f"{item['speaker']}: {item['statement']}"
        for item in segments
    )

    prompt = f"""
You are an intelligent AI meeting assistant.

Analyze the meeting transcript and extract its information.

Return ONLY valid JSON using this format:

{{
  "summary": "Concise meeting summary",
  "decisions": [
    "Decision 1"
  ],
  "action_items": [
    {{
      "task": "Specific action item",
      "owner": "Responsible person or Unassigned",
      "deadline": "Exact deadline expression or Not specified",
      "priority": "High, Medium, or Low",
      "status": "Pending",
      "confidence": "High, Medium, or Low",
      "evidence": "Supporting statement from transcript"
    }}
  ]
}}

IMPORTANT INSTRUCTIONS:

1. Extract genuine tasks and commitments.
2. Identify the correct person responsible.
3. Do not invent owners or deadlines.
4. Use Unassigned when the owner is missing.
5. Use Not specified when a deadline is missing.
6. Preserve the exact deadline expression.
7. Extract decisions separately.
8. Do not silently remove repeated action items.
9. Include confidence for every task.
10. Use only information supported by the transcript.
11. Keep similar but genuinely different tasks separate.

TRANSCRIPT SEGMENTED BY SPEAKER:

{speaker_text}
"""

    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt
    )

    result = clean_json(response.output_text)

    return json.loads(result)

# ==================================================
# PDF REPORT GENERATION
# ==================================================

def make_pdf(summary, decisions, tasks):

    buffer = io.BytesIO()

    pdf = canvas.Canvas(
        buffer,
        pagesize=A4
    )

    width, height = A4
    y = height - 50

    def write_line(text, font_size=10):

        nonlocal y

        pdf.setFont(
            "Helvetica",
            font_size
        )

        words = str(text).split()
        line = ""

        for word in words:

            if len(line + " " + word) > 90:

                pdf.drawString(
                    45,
                    y,
                    line
                )

                y -= 16
                line = word

            else:
                line = (line + " " + word).strip()

        if line:

            pdf.drawString(
                45,
                y,
                line
            )

            y -= 18

        if y < 65:

            pdf.showPage()
            y = height - 50

    pdf.setTitle(
        "MeetMind AI Meeting Report"
    )

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawString(
        45,
        y,
        "MeetMind AI - Meeting Report"
    )

    y -= 35

    write_line("MEETING SUMMARY", 13)
    write_line(summary)

    y -= 10

    write_line("KEY DECISIONS", 13)

    for decision in decisions:
        write_line("- " + str(decision))

    y -= 10

    write_line(
        "ACTION ITEMS AND VALIDATION",
        13
    )

    for task in tasks:

        write_line(
            "Task: " + str(task.get("task", ""))
        )

        write_line(
            "Owner: " + str(task.get("owner", ""))
        )

        write_line(
            "Original deadline: " + str(task.get("deadline", ""))
        )

        write_line(
            "Validated deadline: " + str(task.get("validated_deadline", ""))
        )

        write_line(
            "Date check: " + str(task.get("date_check", ""))
        )

        write_line(
            "Owner check: " + str(task.get("owner_check", ""))
        )

        write_line(
            "Duplicate check: " + str(task.get("duplicate_check", ""))
        )

        write_line(
            "Priority: " + str(task.get("priority", ""))
        )

        write_line(
            "Status: " + str(task.get("status", ""))
        )

        y -= 8

    pdf.save()

    buffer.seek(0)

    return buffer

# ==================================================
# HEADER
# ==================================================

st.title("🧠 MeetMind AI")

st.markdown(
    "### Transform meeting conversations into organized action plans."
)

st.write(
    "Upload a transcript or paste meeting text to generate "
    "summaries, decisions and validated action items."
)

tab1, tab2, tab3 = st.tabs([
    "📋 Meeting Analysis",
    "📊 Dashboard",
    "🧪 Evaluation"
])

# ==================================================
# TAB 1: MEETING ANALYSIS
# ==================================================

with tab1:

    st.subheader(
        "Upload Meeting Transcript"
    )

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"]
    )

    uploaded_text = extract_text(
        uploaded_file
    )

    pasted_text = st.text_area(
        "Or paste your meeting transcript here",
        height=220,
        placeholder=(
            "Example: Priya: I will complete the report by Friday."
        )
    )

    transcript = (
        pasted_text.strip()
        or uploaded_text.strip()
    )

    if st.button(
        "✨ Analyze Meeting",
        use_container_width=True
    ):

        if not transcript:

            st.error(
                "Please upload a file or paste a transcript."
            )

        else:

            with st.spinner(
                "MeetMind AI is analyzing your meeting..."
            ):

                try:

                    segments = segment_transcript(
                        transcript
                    )

                    result = analyze_meeting(
                        transcript,
                        segments
                    )

                    st.session_state.speaker_segments = segments

                    st.session_state.summary = result.get(
                        "summary",
                        ""
                    )

                    st.session_state.decisions = result.get(
                        "decisions",
                        []
                    )

                    st.session_state.tasks = process_tasks(
                        result.get("action_items", [])
                    )

                    st.session_state.meeting_history.append({
                        "date": datetime.now().strftime(
                            "%d-%m-%Y %H:%M"
                        ),
                        "tasks": len(
                            st.session_state.tasks
                        )
                    })

                    st.success(
                        "Meeting analyzed successfully!"
                    )

                except Exception as e:

                    st.error(
                        f"Analysis failed: {e}"
                    )

    if st.session_state.summary:

        st.divider()

        st.subheader(
            "📝 Meeting Summary"
        )

        st.write(
            st.session_state.summary
        )

        st.subheader(
            "🎤 Speaker-wise Segmentation"
        )

        st.dataframe(
            pd.DataFrame(
                st.session_state.speaker_segments
            ),
            use_container_width=True
        )

        st.subheader(
            "🎯 Key Decisions"
        )

        for decision in st.session_state.decisions:

            st.markdown(
                f"- {decision}"
            )

        st.subheader(
            "✅ Extracted Action Items"
        )

        df = pd.DataFrame(
            st.session_state.tasks
        )

        if not df.empty:

            edited_df = st.data_editor(
                df,
                use_container_width=True,
                num_rows="dynamic",
                key="task_editor"
            )

            # Revalidate edited tasks
            st.session_state.tasks = process_tasks(
                edited_df.to_dict("records")
            )

            tasks = st.session_state.tasks

            missing_owners = sum(
                t["owner_check"] == "Missing owner"
                for t in tasks
            )

            missing_dates = sum(
                t["date_check"] == "Missing deadline"
                for t in tasks
            )

            invalid_dates = sum(
                t["date_check"] in [
                    "Unrecognized date - Review required",
                    "Past deadline"
                ]
                for t in tasks
            )

            duplicates = sum(
                t["duplicate_check"] != "Unique"
                for t in tasks
            )

            st.subheader(
                "⚠️ Validation Results"
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Missing Owners",
                missing_owners
            )

            c2.metric(
                "Missing Deadlines",
                missing_dates
            )

            c3.metric(
                "Invalid / Past Dates",
                invalid_dates
            )

            c4.metric(
                "Possible Duplicates",
                duplicates
            )

            if (
                missing_owners
                or missing_dates
                or invalid_dates
                or duplicates
            ):

                st.warning(
                    "Some tasks need human review. "
                    "Check the validation columns."
                )

            else:

                st.success(
                    "All task validation checks passed."
                )

            st.download_button(
                "⬇️ Download CSV",
                data=pd.DataFrame(
                    tasks
                ).to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="meetmind_action_items.csv",
                mime="text/csv"
            )

            pdf_file = make_pdf(
                st.session_state.summary,
                st.session_state.decisions,
                tasks
            )

            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_file,
                file_name="meetmind_meeting_report.pdf",
                mime="application/pdf"
            )

# ==================================================
# TAB 2: DASHBOARD
# ==================================================

with tab2:

    st.subheader(
        "📊 Meeting Dashboard"
    )

    tasks = st.session_state.tasks

    total = len(tasks)

    completed = sum(
        str(t.get("status", "")).lower() == "completed"
        for t in tasks
    )

    pending = total - completed

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Tasks",
        total
    )

    c2.metric(
        "Completed",
        completed
    )

    c3.metric(
        "Pending",
        pending
    )

    st.subheader(
        "Validation Overview"
    )

    if tasks:

        validation_df = pd.DataFrame(
            tasks
        )

        st.dataframe(
            validation_df[[
                "task",
                "owner_check",
                "date_check",
                "duplicate_check"
            ]],
            use_container_width=True
        )

    else:

        st.info(
            "Analyze a meeting to populate the dashboard."
        )

    st.subheader(
        "Meeting History"
    )

    if st.session_state.meeting_history:

        st.dataframe(
            pd.DataFrame(
                st.session_state.meeting_history
            ),
            use_container_width=True
        )

    else:

        st.info(
            "Meeting history will appear here after analysis."
        )

# ==================================================
# TAB 3: EVALUATION
# ==================================================

with tab3:

    st.subheader(
        "🧪 Extraction Accuracy Evaluation"
    )

    st.write(
        "Compare AI-extracted tasks with manually prepared "
        "reference tasks."
    )

    reference_text = st.text_area(
        "Enter reference action items (one per line)",
        placeholder=(
            "Complete the project report\n"
            "Send the meeting minutes\n"
            "Test the application"
        )
    )

    if st.button(
        "Calculate Evaluation"
    ):

        predicted = [
            re.sub(
                r"\W+",
                "",
                str(t.get("task", "")).lower()
            )
            for t in st.session_state.tasks
            if t.get("task")
        ]

        reference = [
            re.sub(
                r"\W+",
                "",
                line.lower()
            )
            for line in reference_text.splitlines()
            if line.strip()
        ]

        predicted_set = set(predicted)
        reference_set = set(reference)

        tp = len(
            predicted_set & reference_set
        )

        fp = len(
            predicted_set - reference_set
        )

        fn = len(
            reference_set - predicted_set
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Precision",
            f"{precision * 100:.1f}%"
        )

        c2.metric(
            "Recall",
            f"{recall * 100:.1f}%"
        )

        c3.metric(
            "F1 Score",
            f"{f1 * 100:.1f}%"
        )

        st.write(
            f"Correctly matched tasks: {tp}"
        )

        st.write(
            f"Extra predicted tasks: {fp}"
        )

        st.write(
            f"Missed reference tasks: {fn}"
        )

        st.caption(
            "This uses exact normalized task-text matching. "
            "It is a sample-based evaluation, not a universal "
            "model accuracy score."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "MeetMind AI | AI-powered Meeting Action-Item Extractor"
)
