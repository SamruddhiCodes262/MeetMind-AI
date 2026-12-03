
import streamlit as st
import pandas as pd
import json
import os
import re
import io
from datetime import datetime
from google import genai
from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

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

# ---------------- API KEY ----------------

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

    st.info("Upload a meeting transcript or paste meeting text to extract action items.")

if not api_key:
    st.warning("Please add GEMINI_API_KEY in Streamlit Secrets to continue.")
    st.stop()

client = genai.Client(api_key=api_key)

# ---------------- SESSION STATE ----------------

if "tasks" not in st.session_state:
    st.session_state.tasks = []

if "summary" not in st.session_state:
    st.session_state.summary = ""

if "decisions" not in st.session_state:
    st.session_state.decisions = []

if "meeting_history" not in st.session_state:
    st.session_state.meeting_history = []

# ---------------- HELPER FUNCTIONS ----------------

def extract_text(uploaded_file):
    if uploaded_file is None:
        return ""

    if uploaded_file.name.lower().endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    return ""

def clean_json(text):
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()

def remove_duplicates(tasks):
    unique = []
    seen = set()

    for task in tasks:
        key = re.sub(
            r"\W+", "",
            str(task.get("task", "")).lower()
        )

        if key and key not in seen:
            seen.add(key)
            unique.append(task)

    return unique

def analyze_meeting(transcript):
    prompt = f"""
You are an AI meeting assistant.

Analyze the following meeting transcript.

Return ONLY valid JSON in this format:

{{
  "summary": "Short meeting summary",
  "decisions": [
    "Decision 1"
  ],
  "action_items": [
    {{
      "task": "Specific task",
      "owner": "Person responsible or Unassigned",
      "deadline": "Date or Not specified",
      "priority": "High, Medium, or Low",
      "status": "Pending",
      "confidence": "High, Medium, or Low",
      "evidence": "Short supporting phrase from transcript"
    }}
  ]
}}

Rules:
- Extract only genuine action items.
- Do not invent owners or deadlines.
- Use Unassigned when no owner is mentioned.
- Use Not specified when no deadline is mentioned.
- Avoid duplicate tasks.
- Keep task descriptions clear and specific.

TRANSCRIPT:
{transcript}
"""

    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt
    )

    result = clean_json(response.output_text)
    return json.loads(result)

def make_pdf(summary, decisions, tasks):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50

    def write_line(text, font_size=10):
        nonlocal y
        pdf.setFont("Helvetica", font_size)

        words = str(text).split()
        line = ""

        for word in words:
            if len(line + " " + word) > 95:
                pdf.drawString(45, y, line)
                y -= 16
                line = word
            else:
                line = (line + " " + word).strip()

        if line:
            pdf.drawString(45, y, line)
            y -= 18

        if y < 60:
            pdf.showPage()
            y = height - 50

    pdf.setTitle("MeetMind AI Meeting Report")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(45, y, "MeetMind AI - Meeting Report")
    y -= 35

    write_line("MEETING SUMMARY", 13)
    write_line(summary)
    y -= 10

    write_line("KEY DECISIONS", 13)
    for decision in decisions:
        write_line("- " + str(decision))

    y -= 10
    write_line("ACTION ITEMS", 13)

    for task in tasks:
        write_line("Task: " + str(task.get("task", "")))
        write_line("Owner: " + str(task.get("owner", "")))
        write_line("Deadline: " + str(task.get("deadline", "")))
        write_line("Priority: " + str(task.get("priority", "")))
        write_line("Status: " + str(task.get("status", "")))
        y -= 5

    pdf.save()
    buffer.seek(0)
    return buffer

# ---------------- HEADER ----------------

st.title("🧠 MeetMind AI")
st.markdown("### Transform meeting conversations into organized action plans.")
st.write(
    "Upload your meeting transcript or paste the conversation "
    "to generate summaries, decisions, and assigned tasks."
)

tab1, tab2, tab3 = st.tabs([
    "📋 Meeting Analysis",
    "📊 Dashboard",
    "🧪 Evaluation"
])

# ---------------- MEETING ANALYSIS ----------------

with tab1:
    st.subheader("Upload Meeting Transcript")

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"]
    )

    transcript = extract_text(uploaded_file) if uploaded_file else ""

    st.markdown("**Or paste your meeting transcript below:**")

    pasted_text = st.text_area(
        "Meeting transcript",
        height=220,
        placeholder="Paste your meeting conversation here..."
    )

    if pasted_text.strip():
        transcript = pasted_text.strip()

    if st.button("✨ Analyze Meeting", use_container_width=True):
        if not transcript.strip():
            st.error("Please upload a transcript or paste meeting text.")
        else:
            with st.spinner("MeetMind AI is analyzing your meeting..."):
                try:
                    result = analyze_meeting(transcript)

                    st.session_state.summary = result.get("summary", "")
                    st.session_state.decisions = result.get("decisions", [])
                    st.session_state.tasks = remove_duplicates(
                        result.get("action_items", [])
                    )

                    st.session_state.meeting_history.append({
                        "date": datetime.now().strftime("%d-%m-%Y %H:%M"),
                        "summary": st.session_state.summary,
                        "tasks": len(st.session_state.tasks)
                    })

                    st.success("Meeting analyzed successfully!")

                except Exception as e:
                    st.error(f"Analysis failed: {e}")

    if st.session_state.summary:
        st.divider()
        st.subheader("📝 Meeting Summary")
        st.write(st.session_state.summary)

        st.subheader("🎯 Key Decisions")
        for decision in st.session_state.decisions:
            st.markdown(f"- {decision}")

        st.subheader("✅ Extracted Action Items")

        df = pd.DataFrame(st.session_state.tasks)

        if not df.empty:
            edited_df = st.data_editor(
                df,
                use_container_width=True,
                num_rows="dynamic",
                key="task_editor"
            )

            st.session_state.tasks = edited_df.to_dict("records")

            missing_owner = sum(
                1 for task in st.session_state.tasks
                if str(task.get("owner", "")).lower() in
                ["unassigned", "", "none"]
            )

            missing_deadline = sum(
                1 for task in st.session_state.tasks
                if str(task.get("deadline", "")).lower() in
                ["not specified", "", "none"]
            )

            st.markdown("### ⚠️ Review Required")

            col1, col2 = st.columns(2)
            col1.metric("Missing Owners", missing_owner)
            col2.metric("Missing Deadlines", missing_deadline)

            st.download_button(
                "⬇️ Download CSV",
                data=edited_df.to_csv(index=False).encode("utf-8"),
                file_name="meetmind_action_items.csv",
                mime="text/csv"
            )

            pdf_file = make_pdf(
                st.session_state.summary,
                st.session_state.decisions,
                st.session_state.tasks
            )

            st.download_button(
                "⬇️ Download PDF Report",
                data=pdf_file,
                file_name="meetmind_meeting_report.pdf",
                mime="application/pdf"
            )

# ---------------- DASHBOARD ----------------

with tab2:
    st.subheader("📊 Meeting Dashboard")

    total_tasks = len(st.session_state.tasks)

    completed = sum(
        1 for task in st.session_state.tasks
        if str(task.get("status", "")).lower() == "completed"
    )

    pending = total_tasks - completed

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Action Items", total_tasks)
    col2.metric("Completed", completed)
    col3.metric("Pending", pending)

    st.subheader("Meeting History")

    if st.session_state.meeting_history:
        st.dataframe(
            pd.DataFrame(st.session_state.meeting_history),
            use_container_width=True
        )
    else:
        st.info("Your meeting history will appear here after analysis.")

# ---------------- EVALUATION ----------------

with tab3:
    st.subheader("🧪 Action Item Evaluation")

    st.write(
        "Compare the AI-extracted action items with manually prepared "
        "reference action items to calculate precision, recall, and F1."
    )

    reference_text = st.text_area(
        "Enter reference action items (one per line)",
        placeholder="Prepare the project report\nSend the meeting minutes"
    )

    if st.button("Calculate Evaluation"):
        predicted = [
            re.sub(r"\W+", "", str(task.get("task", "")).lower())
            for task in st.session_state.tasks
        ]

        reference = [
            re.sub(r"\W+", "", line.lower())
            for line in reference_text.splitlines()
            if line.strip()
        ]

        matched = set(predicted) & set(reference)

        tp = len(matched)
        fp = len(set(predicted) - set(reference))
        fn = len(set(reference) - set(predicted))

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Precision", f"{precision * 100:.1f}%")
        col2.metric("Recall", f"{recall * 100:.1f}%")
        col3.metric("F1 Score", f"{f1 * 100:.1f}%")

        st.write(f"Matched: {tp}")
        st.write(f"Extra predictions: {fp}")
        st.write(f"Missed reference items: {fn}")

st.divider()
st.caption("MeetMind AI | AI-powered Meeting Action-Item Extractor")
