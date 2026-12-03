
import io
import json
import re
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st
import dateparser
from google import genai
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.units import mm

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="MeetMind AI",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
    radial-gradient(ellipse at 10% 0%,rgba(110,82,230,.22),transparent 35%),
    radial-gradient(ellipse at 95% 8%,rgba(45,190,180,.12),transparent 30%),
    #0b1020;
    color:#f5f7ff;
    font-family:'DM Sans',sans-serif;
}
[data-testid="stSidebar"] {
    background:#10182b;
    border-right:1px solid #26324c;
}
.block-container {max-width:1360px;padding-top:1.6rem}
h1,h2,h3,h4 {
    font-family:'Space Grotesk',sans-serif!important;
    color:white!important;
}
p,label {color:#dce3f5}
.hero {
    padding:30px;
    border:1px solid #45416f;
    border-radius:24px;
    background:linear-gradient(115deg,rgba(94,72,190,.34),rgba(20,37,65,.9));
    margin-bottom:22px;
}
.hero-title {
    font-family:'Space Grotesk';
    font-size:clamp(2.2rem,4vw,3.4rem);
    font-weight:700;
    color:white;
    line-height:1.1;
    margin:10px 0;
}
.eyebrow,.kicker {
    color:#61dfcf;
    font-size:.72rem;
    font-weight:700;
    letter-spacing:.15em;
}
.hero-copy,.muted {color:#aebbd8}
.metric {
    background:linear-gradient(145deg,#1a2946,#141e34);
    border:1px solid #2c3a59;
    border-radius:17px;
    padding:17px;
}
.metric-label {color:#aebbd8;font-size:.82rem}
.metric-value {
    color:white;
    font-size:1.9rem;
    font-weight:700;
    font-family:'Space Grotesk';
}
.panel {
    background:#141e34;
    border:1px solid #2c3a59;
    border-radius:18px;
    padding:20px;
}
.stTextArea textarea {
    background:white!important;
    color:#172033!important;
    -webkit-text-fill-color:#172033!important;
    border-radius:12px!important;
}
div.stButton>button,div.stDownloadButton>button {
    border-radius:11px!important;
    font-weight:700!important;
    min-height:2.7rem;
}
div.stButton>button[kind="primary"],
div.stDownloadButton>button {
    background:linear-gradient(100deg,#795fff,#4b91ff)!important;
    color:white!important;
    border:0!important;
}
hr {border-color:#293650!important}
</style>
""", unsafe_allow_html=True)

COLS = [
    "Task",
    "Responsible Person",
    "Deadline",
    "Priority",
    "Status",
    "Confidence",
    "Validation"
]

# ------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------

if "meetings" not in st.session_state:
    st.session_state.meetings = []

if "current_transcript" not in st.session_state:
    st.session_state.current_transcript = ""

if "latest_meeting" not in st.session_state:
    st.session_state.latest_meeting = None

# ------------------------------------------------------------
# TEXT EXTRACTION
# ------------------------------------------------------------

def extract_uploaded_text(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        return uploaded_file.getvalue().decode(
            "utf-8", errors="ignore"
        )

    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []

        for page in reader.pages:
            pages.append(page.extract_text() or "")

        return "\n".join(pages)

    raise ValueError("Only TXT and PDF files are supported.")

# ------------------------------------------------------------
# GEMINI AI ANALYSIS
# ------------------------------------------------------------

def ai_analyze(transcript, api_key):

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are MeetMind AI, a meeting action-item extraction assistant.

Analyze the transcript carefully.

Return ONLY valid JSON with this exact structure:

{{
  "meeting_title": "Short meeting title",
  "summary": "A concise meeting summary",
  "key_decisions": ["Decision 1"],
  "action_items": [
    {{
      "task": "Specific action to complete",
      "responsible_person": "Speaker name or Not specified",
      "deadline": "Deadline phrase or Not specified",
      "priority": "High, Medium or Low",
      "status": "Pending",
      "confidence": 85,
      "evidence": "Exact short phrase supporting the task"
    }}
  ]
}}

RULES:
1. Identify speakers and their statements.
2. Assign an owner only when the transcript clearly supports it.
3. Never invent a person, task or deadline.
4. If the owner is unclear, write Not specified.
5. Preserve deadline expressions as spoken.
6. Do not invent calendar dates.
7. Remove repeated action items.
8. High priority means urgent or critical.
9. Medium is the normal default.
10. Low means explicitly optional or non-urgent.
11. Confidence must be an integer from 0 to 100.
12. Confidence is an estimated AI assessment, not a calibrated probability.
13. Evidence must quote or closely reflect the transcript.
14. Do not treat general discussion as a commitment.
15. Return an empty action_items array if no genuine tasks exist.

TRANSCRIPT:
{transcript}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "temperature": 0.2
        }
    )

    raw = (response.text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)

    return json.loads(raw)

# ------------------------------------------------------------
# VALIDATE DEADLINES
# ------------------------------------------------------------

def validate_deadline(deadline):

    deadline = str(deadline or "").strip()

    if not deadline or deadline.lower() in [
        "not specified", "none", "null", "unknown"
    ]:
        return "Not specified", "Missing deadline"

    parsed = dateparser.parse(
        deadline,
        settings={
            "RELATIVE_BASE": datetime.now(),
            "PREFER_DATES_FROM": "future"
        }
    )

    if parsed is None:
        return deadline, "Needs manual date review"

    return parsed.strftime("%d %b %Y"), "Date recognized"

# ------------------------------------------------------------
# CLEAN AND VALIDATE ACTION ITEMS
# ------------------------------------------------------------

def make_tasks(data):

    rows = []
    seen = set()

    for item in data.get("action_items", []) or []:

        task = str(item.get("task", "")).strip()

        if not task:
            continue

        normalized = re.sub(
            r"\s+", " ", task
        ).casefold()

        if normalized in seen:
            continue

        seen.add(normalized)

        owner = str(
            item.get("responsible_person", "Not specified")
        ).strip()

        if not owner:
            owner = "Not specified"

        if owner.lower() in ["none", "null", "unknown"]:
            owner = "Not specified"

        deadline, date_status = validate_deadline(
            item.get("deadline", "Not specified")
        )

        priority = str(
            item.get("priority", "Medium")
        ).title()

        if priority not in ["High", "Medium", "Low"]:
            priority = "Medium"

        status = str(
            item.get("status", "Pending")
        ).title()

        if status not in [
            "Pending", "In Progress", "Completed"
        ]:
            status = "Pending"

        try:
            confidence = int(item.get("confidence", 50))
        except (ValueError, TypeError):
            confidence = 50

        confidence = max(0, min(100, confidence))

        issues = []

        if owner == "Not specified":
            issues.append("Missing owner")

        if date_status != "Date recognized":
            issues.append(date_status)

        if confidence < 60:
            issues.append("Low AI confidence")

        validation = (
            "Needs review: " + ", ".join(issues)
            if issues else "Validated"
        )

        rows.append({
            "Task": task,
            "Responsible Person": owner,
            "Deadline": deadline,
            "Priority": priority,
            "Status": status,
            "Confidence": confidence,
            "Validation": validation
        })

    return pd.DataFrame(rows, columns=COLS)

# ------------------------------------------------------------
# PDF REPORT
# ------------------------------------------------------------

def create_pdf(meeting):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=15*mm,
        leftMargin=15*mm
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="Brand",
            parent=styles["Title"],
            textColor=colors.HexColor("#49368f"),
            fontSize=22
        )
    )

    story = [
        Paragraph("MeetMind AI", styles["Brand"]),
        Paragraph(
            "MEETING SUMMARY AND ACTION-ITEM REPORT",
            styles["Normal"]
        ),
        Spacer(1, 12),
        Paragraph(meeting["title"], styles["Heading1"]),
        Paragraph(meeting["date"], styles["Normal"]),
        Spacer(1, 10),
        Paragraph("Meeting Summary", styles["Heading2"]),
        Paragraph(
            meeting["summary"].replace("&", "&amp;"),
            styles["BodyText"]
        ),
        Spacer(1, 10),
        Paragraph("Key Decisions", styles["Heading2"])
    ]

    for decision in meeting["decisions"]:
        story.append(
            Paragraph(
                "• " + str(decision).replace("&", "&amp;"),
                styles["BodyText"]
            )
        )

    story.append(
        Paragraph("Action Items", styles["Heading2"])
    )

    table_data = [[
        "Task", "Owner", "Deadline", "Priority",
        "Status", "Confidence"
    ]]

    for _, row in meeting["tasks"].iterrows():
        table_data.append([
            str(row["Task"]),
            str(row["Responsible Person"]),
            str(row["Deadline"]),
            str(row["Priority"]),
            str(row["Status"]),
            str(row["Confidence"]) + "%"
        ])

    if len(table_data) == 1:
        table_data.append([
            "No action items", "-", "-", "-", "-", "-"
        ])

    table = Table(
        table_data,
        repeatRows=1,
        colWidths=[49*mm, 28*mm, 25*mm, 19*mm, 20*mm, 20*mm]
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#49368f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP")
    ]))

    story.append(table)

    document.build(story)

    return buffer.getvalue()

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

with st.sidebar:

    st.markdown("## 🧠 MeetMind AI")
    st.caption("MEETING INTELLIGENCE")

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "New Analysis",
            "Action Items",
            "Meeting History",
            "Evaluation"
        ]
    )

    st.divider()

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        help="Enter your Google AI Studio API key."
    )

    st.caption("Your API key is not stored in this application.")

    st.divider()

    st.caption(
        str(len(st.session_state.meetings))
        + " meetings in this session"
    )

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------

st.markdown("""
<div class="hero">
  <div class="eyebrow">MEETING INTELLIGENCE, SIMPLIFIED</div>
  <div class="hero-title">
    Turn every meeting into
    <span style="color:#aa9aff">momentum.</span>
  </div>
  <div class="hero-copy">
    Transform conversations into summaries, decisions
    and accountable next steps.
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# DASHBOARD
# ------------------------------------------------------------

if page == "Dashboard":

    total_meetings = len(st.session_state.meetings)

    total_tasks = sum(
        len(m["tasks"]) for m in st.session_state.meetings
    )

    completed = sum(
        int((m["tasks"]["Status"] == "Completed").sum())
        for m in st.session_state.meetings
    )

    needs_review = sum(
        int(
            m["tasks"]["Validation"].str.startswith(
                "Needs review"
            ).sum()
        )
        for m in st.session_state.meetings
    )

    cols = st.columns(4)

    metrics = [
        ("Meetings analyzed", total_meetings),
        ("Action items", total_tasks),
        ("Completed tasks", completed),
        ("Needs review", needs_review)
    ]

    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="metric">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    st.subheader("Welcome to your meeting workspace")

    st.info(
        "Choose New Analysis to paste a transcript or upload a PDF/TXT file."
    )

    if st.session_state.meetings:
        st.subheader("Recent meetings")

        for meeting in reversed(st.session_state.meetings[-5:]):
            with st.container(border=True):
                st.markdown("**" + meeting["title"] + "**")
                st.caption(
                    meeting["date"]
                    + " · "
                    + str(len(meeting["tasks"]))
                    + " action items"
                )

# ------------------------------------------------------------
# NEW ANALYSIS
# ------------------------------------------------------------

elif page == "New Analysis":

    st.markdown('<div class="kicker">01 / NEW MEETING</div>',
                unsafe_allow_html=True)

    st.subheader("Start with a transcript")

    uploaded_file = st.file_uploader(
        "Upload a meeting transcript (PDF or TXT)",
        type=["pdf", "txt"]
    )

    transcript_input = st.text_area(
        "Or paste your meeting transcript",
        height=250,
        placeholder=(
            "Asha will complete the homepage by Friday.\n"
            "Rahul will test the login flow tomorrow."
        )
    )

    transcript = transcript_input.strip()

    if uploaded_file is not None:
        try:
            uploaded_text = extract_uploaded_text(uploaded_file)

            if uploaded_text.strip():
                transcript = uploaded_text.strip()
                st.success(
                    "Transcript loaded from " + uploaded_file.name
                )
            else:
                st.warning(
                    "No readable text found. Scanned PDFs may need OCR."
                )

        except Exception as error:
            st.error("Could not read file: " + str(error))

    if st.button(
        "✦ Analyze Meeting",
        type="primary",
        use_container_width=True
    ):

        if not transcript:
            st.warning("Please paste or upload a transcript.")

        elif not api_key.strip():
            st.warning("Enter your Gemini API key in the sidebar.")

        else:
            try:
                with st.spinner(
                    "MeetMind AI is analyzing your meeting..."
                ):

                    result = ai_analyze(
                        transcript,
                        api_key.strip()
                    )

                    tasks = make_tasks(result)

                    meeting = {
                        "id": str(uuid.uuid4()),
                        "title": result.get(
                            "meeting_title", "Meeting analysis"
                        ),
                        "date": datetime.now().strftime(
                            "%d %b %Y, %I:%M %p"
                        ),
                        "transcript": transcript,
                        "summary": result.get("summary", ""),
                        "decisions": result.get(
                            "key_decisions", []
                        ),
                        "tasks": tasks
                    }

                    st.session_state.meetings.append(meeting)
                    st.session_state.latest_meeting = meeting
                    st.session_state.current_transcript = transcript

                st.success("Meeting analyzed successfully!")

            except Exception as error:
                st.error("Analysis failed: " + str(error))

    meeting = st.session_state.latest_meeting

    if meeting:

        st.divider()
        st.subheader("AI Meeting Summary")
        st.write(meeting["summary"])

        st.subheader("Key Decisions")

        for decision in meeting["decisions"]:
            st.markdown("- " + str(decision))

        st.subheader("Extracted Action Items")

        st.dataframe(
            meeting["tasks"],
            use_container_width=True,
            hide_index=True
        )

        if not meeting["tasks"].empty:
            flagged = meeting["tasks"][
                meeting["tasks"]["Validation"].str.startswith(
                    "Needs review"
                )
            ]

            if not flagged.empty:
                st.warning(
                    str(len(flagged))
                    + " task(s) need manual review."
                )

        st.download_button(
            "Download PDF Report",
            data=create_pdf(meeting),
            file_name="MeetMind_AI_Report.pdf",
            mime="application/pdf",
            type="primary"
        )

        st.download_button(
            "Download Action Items CSV",
            data=meeting["tasks"].to_csv(index=False),
            file_name="MeetMind_AI_Action_Items.csv",
            mime="text/csv"
        )

        with st.expander("View original transcript"):
            st.text(meeting["transcript"])

# ------------------------------------------------------------
# ACTION ITEM WORKSPACE
# ------------------------------------------------------------

elif page == "Action Items":

    st.markdown('<div class="kicker">02 / TASK MANAGEMENT</div>',
                unsafe_allow_html=True)

    st.subheader("Action-item workspace")

    combined = []

    for meeting in st.session_state.meetings:

        for _, row in meeting["tasks"].iterrows():

            combined.append({
                "Meeting": meeting["title"],
                "Task": row["Task"],
                "Responsible Person": row["Responsible Person"],
                "Deadline": row["Deadline"],
                "Priority": row["Priority"],
                "Status": row["Status"],
                "Confidence": row["Confidence"],
                "Validation": row["Validation"]
            })

    if combined:

        edited = st.data_editor(
            pd.DataFrame(combined),
            use_container_width=True,
            hide_index=True,
            num_rows="fixed",
            column_config={
                "Meeting": st.column_config.TextColumn(
                    disabled=True
                ),
                "Priority": st.column_config.SelectboxColumn(
                    options=["High", "Medium", "Low"]
                ),
                "Status": st.column_config.SelectboxColumn(
                    options=[
                        "Pending", "In Progress", "Completed"
                    ]
                ),
                "Confidence": st.column_config.NumberColumn(
                    disabled=True
                ),
                "Validation": st.column_config.TextColumn(
                    disabled=True
                )
            }
        )

        # Save edited task fields back into session history
        cursor = 0

        for meeting in st.session_state.meetings:

            count = len(meeting["tasks"])

            if count:
                updated = edited.iloc[
                    cursor:cursor + count
                ].copy()

                for col in [
                    "Task",
                    "Responsible Person",
                    "Deadline",
                    "Priority",
                    "Status"
                ]:
                    meeting["tasks"][col] = (
                        updated[col].values
                    )

                cursor += count

        st.download_button(
            "Download all tasks CSV",
            data=edited.to_csv(index=False),
            file_name="MeetMind_All_Tasks.csv",
            mime="text/csv"
        )

    else:
        st.info("Analyze a meeting to see your action items.")

# ------------------------------------------------------------
# MEETING HISTORY
# ------------------------------------------------------------

elif page == "Meeting History":

    st.markdown('<div class="kicker">03 / YOUR MEETINGS</div>',
                unsafe_allow_html=True)

    st.subheader("Meeting history")

    if not st.session_state.meetings:

        st.info("Your analyzed meetings will appear here.")

    else:

        options = {
            m["id"]: m["title"] + " — " + m["date"]
            for m in reversed(st.session_state.meetings)
        }

        selected = st.selectbox(
            "Select a meeting",
            list(options.keys()),
            format_func=lambda x: options[x]
        )

        meeting = next(
            m for m in st.session_state.meetings
            if m["id"] == selected
        )

        st.markdown("### " + meeting["title"])
        st.caption(meeting["date"])

        st.subheader("Summary")
        st.write(meeting["summary"])

        st.subheader("Key Decisions")

        for decision in meeting["decisions"]:
            st.markdown("- " + str(decision))

        st.subheader("Action Items")

        st.dataframe(
            meeting["tasks"],
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Original transcript"):
            st.text(meeting["transcript"])

        st.download_button(
            "Download PDF Report",
            data=create_pdf(meeting),
            file_name="MeetMind_AI_Report.pdf",
            mime="application/pdf"
        )

# ------------------------------------------------------------
# EVALUATION MODULE
# ------------------------------------------------------------

elif page == "Evaluation":

    st.markdown('<div class="kicker">04 / MODEL EVALUATION</div>',
                unsafe_allow_html=True)

    st.subheader("Evaluate action-item extraction")

    st.write(
        "Compare AI-extracted tasks with manually prepared "
        "reference tasks. This gives a transparent evaluation "
        "of extraction performance."
    )

    if not st.session_state.meetings:

        st.info("Analyze a meeting before evaluating extraction.")

    else:

        meeting_options = {
            m["id"]: m["title"] + " — " + m["date"]
            for m in st.session_state.meetings
        }

        selected_id = st.selectbox(
            "Choose analyzed meeting",
            list(meeting_options.keys()),
            format_func=lambda x: meeting_options[x]
        )

        selected_meeting = next(
            m for m in st.session_state.meetings
            if m["id"] == selected_id
        )

        st.write(
            "Enter the correct action-item task descriptions "
            "below, one per line. These are your manually "
            "verified reference answers."
        )

        reference_text = st.text_area(
            "Reference action items",
            height=180,
            placeholder=(
                "Prepare the project report\n"
                "Complete the database design\n"
                "Test the login page"
            )
        )

        if st.button("Calculate Evaluation Metrics"):

            references = [
                re.sub(r"\s+", " ", x).strip().casefold()
                for x in reference_text.splitlines()
                if x.strip()
            ]

            predictions = [
                re.sub(r"\s+", " ", str(x)).strip().casefold()
                for x in selected_meeting["tasks"]["Task"].tolist()
                if str(x).strip()
            ]

            if not references:

                st.warning(
                    "Enter at least one reference action item."
                )

            else:

                matched = set(references) & set(predictions)

                true_positive = len(matched)
                false_positive = len(predictions) - true_positive
                false_negative = len(references) - true_positive

                precision = (
                    true_positive /
                    (true_positive + false_positive)
                    if true_positive + false_positive else 0
                )

                recall = (
                    true_positive /
                    (true_positive + false_negative)
                    if true_positive + false_negative else 0
                )

                f1 = (
                    2 * precision * recall /
                    (precision + recall)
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

                st.caption(
                    "Exact normalized task-text matching is used. "
                    "This is an evaluation of the selected transcript, "
                    "not a universal model accuracy score."
                )

                st.write("Matched action items:", true_positive)
                st.write("Extra predicted tasks:", false_positive)
                st.write("Missed reference tasks:", false_negative)

# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.markdown("""
<div style="
text-align:center;
color:#8391b2;
padding:28px 0 5px;
font-size:.78rem">
MEETMIND AI · MAKE EVERY MEETING COUNT
</div>
""", unsafe_allow_html=True)
