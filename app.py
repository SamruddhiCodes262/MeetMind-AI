
import streamlit as st
import pandas as pd
import json
import re
import os
from datetime import date
from google import genai

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MeetMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #090d1c, #17142e, #101a35);
    color: #f5f3ff;
}
[data-testid="stSidebar"] {
    background: #15132b;
    border-right: 1px solid #38345e;
}
h1, h2, h3 {
    color: #ffffff !important;
}
p, label, .stMarkdown {
    color: #e2e0f2;
}
.hero {
    background: linear-gradient(120deg, #30246b, #5141a8, #2866b8);
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 24px;
    border: 1px solid #7770d9;
}
.hero h1 {
    font-size: 38px;
    margin-bottom: 8px;
}
.hero p {
    font-size: 16px;
    color: #e6e4ff;
}
.metric-card {
    background: #201e3e;
    border: 1px solid #47416f;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
}
.metric-number {
    font-size: 30px;
    font-weight: bold;
    color: #a99bff;
}
.metric-label {
    color: #d4d0ef;
    font-size: 14px;
}
div.stButton > button {
    background: linear-gradient(90deg, #7558ed, #4285f4);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 600;
    min-height: 48px;
}
div.stButton > button:hover {
    border: 1px solid #b6aaff;
    color: white;
}
textarea {
    background-color: #f8f8ff !important;
    color: #17142e !important;
    border-radius: 12px !important;
}
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
    border-radius: 12px;
}
.small-note {
    color: #aaa5ce;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- GEMINI SETTINGS ----------------
MODEL_NAME = "gemini-3.5-flash-lite"

def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

# ---------------- SESSION STATE ----------------
if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "tasks" not in st.session_state:
    st.session_state.tasks = pd.DataFrame(
        columns=["Task", "Responsible Person", "Deadline", "Priority", "Status"]
    )

if "last_transcript" not in st.session_state:
    st.session_state.last_transcript = ""

# ---------------- HELPERS ----------------
def extract_json(text):
    """Extract JSON even if the model wraps it in Markdown."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError("The AI response was not valid JSON. Please try again.")

def clean_tasks(items):
    """Remove duplicate tasks while keeping the first occurrence."""
    cleaned = []
    seen = set()

    for item in items:
        task = str(item.get("task", "")).strip()
        if not task:
            continue

        key = re.sub(r"\W+", " ", task.lower()).strip()

        if key in seen:
            continue

        seen.add(key)

        priority = str(item.get("priority", "Medium")).title()
        if priority not in ["High", "Medium", "Low"]:
            priority = "Medium"

        cleaned.append({
            "Task": task,
            "Responsible Person": str(
                item.get("owner", "Not specified")
            ).strip() or "Not specified",
            "Deadline": str(
                item.get("deadline", "Not specified")
            ).strip() or "Not specified",
            "Priority": priority,
            "Status": "Pending"
        })

    return cleaned

def analyze_meeting(transcript, api_key):
    """Send the transcript to Gemini and receive structured results."""
    client = genai.Client(api_key=api_key)

    prompt = f"""
You are MeetMind AI, an intelligent meeting assistant.

Today's date is {date.today().isoformat()}.

Analyze the meeting transcript below carefully.

Extract:
1. A concise meeting summary.
2. Important decisions.
3. Every distinct action item.
4. The person responsible for each action item.
5. The deadline for each action item.
6. Priority: High, Medium or Low.

Rules:
- Do not invent tasks, names or deadlines.
- If the responsible person is unknown, write "Not specified".
- If no deadline is mentioned, write "Not specified".
- Resolve relative dates such as tomorrow using today's date.
- Avoid duplicate action items.
- Assign High priority to urgent or critical tasks.
- Return only valid JSON. Do not include Markdown fences.

Required JSON format:
{{
  "summary": "Meeting summary here",
  "decisions": [
    "Decision 1"
  ],
  "action_items": [
    {{
      "task": "Description of task",
      "owner": "Person responsible",
      "deadline": "Date or Not specified",
      "priority": "High"
    }}
  ]
}}

MEETING TRANSCRIPT:
{transcript}
"""

    response = client.interactions.create(
        model=MODEL_NAME,
        input=prompt
    )

    result = extract_json(response.output_text)

    if not isinstance(result, dict):
        raise ValueError("Unexpected response format from AI.")

    return result

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🧠 MeetMind AI")
    st.caption("Your intelligent meeting assistant")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "✨ New Analysis", "📋 My Tasks", "ℹ️ About"]
    )

    st.divider()
    st.markdown("### AI Status")
    if get_api_key():
        st.success("Gemini API key configured")
    else:
        st.warning("Gemini API key missing")

    st.caption("Powered by Google Gemini")

# ---------------- DASHBOARD ----------------
if page == "🏠 Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🧠 MeetMind AI</h1>
        <p>Turn meeting conversations into clear summaries,
        actionable tasks and organized responsibilities.</p>
    </div>
    """, unsafe_allow_html=True)

    total = len(st.session_state.tasks)
    completed = (
        len(st.session_state.tasks[
            st.session_state.tasks["Status"] == "Completed"
        ]) if total else 0
    )
    pending = total - completed

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">'
            f'{total}</div><div class="metric-label">Total Tasks</div></div>',
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">'
            f'{pending}</div><div class="metric-label">Pending Tasks</div></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-number">'
            f'{completed}</div><div class="metric-label">Completed Tasks</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("## 🚀 Quick Start")
    st.write("Start a new meeting analysis to extract useful information.")

    if st.button("✨ Start New Meeting Analysis", use_container_width=True):
        st.session_state.page_redirect = True
        st.rerun()

    if st.session_state.analysis:
        st.markdown("## Latest Meeting Summary")
        st.write(st.session_state.analysis["summary"])

# ---------------- NEW ANALYSIS ----------------
elif page == "✨ New Analysis":

    st.markdown("## ✨ New Meeting Analysis")
    st.write("Paste your meeting transcript below to get started.")

    transcript = st.text_area(
        "Meeting Transcript",
        height=250,
        placeholder=(
            "Example: Manager: We need to complete the project by Friday..."
        ),
        key="meeting_transcript"
    )

    st.caption("Include names, decisions and deadlines for better extraction.")

    if st.button("✨ Analyze Meeting", use_container_width=True):

        api_key = get_api_key()

        if not api_key:
            st.error(
                "Gemini API key not found. Add GEMINI_API_KEY "
                "in Streamlit Settings → Secrets."
            )

        elif not transcript.strip():
            st.warning("Please enter a meeting transcript first.")

        elif len(transcript.strip()) < 15:
            st.warning("Please enter a longer meeting transcript.")

        else:
            with st.spinner("MeetMind AI is analyzing your meeting..."):
                try:
                    result = analyze_meeting(transcript, api_key)

                    summary = str(result.get("summary", "No summary generated."))
                    decisions = result.get("decisions", [])
                    items = result.get("action_items", [])

                    if not isinstance(items, list):
                        raise ValueError("Action items were not returned correctly.")

                    cleaned = clean_tasks(items)

                    st.session_state.analysis = {
                        "summary": summary,
                        "decisions": decisions,
                        "transcript": transcript
                    }

                    st.session_state.tasks = pd.DataFrame(
                        cleaned,
                        columns=[
                            "Task",
                            "Responsible Person",
                            "Deadline",
                            "Priority",
                            "Status"
                        ]
                    )

                    st.session_state.last_transcript = transcript

                    st.success("Meeting analyzed successfully!")

                except Exception as e:
                    st.error(f"Analysis failed: {str(e)}")

    # Show results after successful analysis
    if (
        st.session_state.analysis
        and st.session_state.last_transcript == transcript
    ):
        result = st.session_state.analysis

        st.divider()
        st.markdown("## 📝 Meeting Summary")
        st.info(result["summary"])

        st.markdown("## 🎯 Important Decisions")

        decisions = result.get("decisions", [])

        if decisions:
            for decision in decisions:
                st.markdown(f"- {decision}")
        else:
            st.write("No specific decisions identified.")

        st.markdown("## 📌 Extracted Action Items")

        tasks = st.session_state.tasks

        if not tasks.empty:
            st.dataframe(
                tasks,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No action items were identified in this meeting.")

# ---------------- MY TASKS ----------------
elif page == "📋 My Tasks":

    st.markdown("## 📋 My Action Items")

    tasks = st.session_state.tasks

    if tasks.empty:
        st.info("No tasks available yet. Analyze a meeting first.")

    else:
        st.write("Edit task details and update their status below.")

        edited = st.data_editor(
            tasks,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            key="editable_tasks",
            column_config={
                "Priority": st.column_config.SelectboxColumn(
                    "Priority",
                    options=["High", "Medium", "Low"]
                ),
                "Status": st.column_config.SelectboxColumn(
                    "Status",
                    options=["Pending", "In Progress", "Completed"]
                )
            }
        )

        st.session_state.tasks = edited

        st.divider()

        csv = edited.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Tasks as CSV",
            data=csv,
            file_name="meetmind_action_items.csv",
            mime="text/csv",
            use_container_width=True
        )

        report_lines = [
            "MEETMIND AI - MEETING REPORT",
            "=" * 40,
            "",
            "SUMMARY:",
            (
                st.session_state.analysis["summary"]
                if st.session_state.analysis
                else "No summary available."
            ),
            "",
            "ACTION ITEMS:"
        ]

        for index, row in edited.iterrows():
            report_lines.extend([
                f"{index + 1}. {row['Task']}",
                f"   Owner: {row['Responsible Person']}",
                f"   Deadline: {row['Deadline']}",
                f"   Priority: {row['Priority']}",
                f"   Status: {row['Status']}",
                ""
            ])

        st.download_button(
            "📄 Download Meeting Report",
            data="\n".join(report_lines),
            file_name="MeetMind_Meeting_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

# ---------------- ABOUT ----------------
elif page == "ℹ️ About":

    st.markdown("## ℹ️ About MeetMind AI")

    st.markdown("""
    MeetMind AI is an AI-powered meeting assistant designed to
    convert lengthy meeting transcripts into structured,
    actionable information.

    **Main Features**

    - AI-powered meeting summaries
    - Automatic action-item extraction
    - Responsible person identification
    - Deadline detection
    - Priority classification
    - Editable task management
    - Downloadable meeting reports

    **Technologies Used**

    - Python
    - Streamlit
    - Google Gemini API
    - Pandas

    **Purpose**

    To reduce manual meeting documentation and help teams
    track their responsibilities more effectively.
    """)

    st.caption("MeetMind AI | Intelligent Meeting Assistant")
