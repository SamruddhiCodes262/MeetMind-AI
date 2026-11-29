import re
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MeetMind AI | Meeting Action Extractor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    .stApp {
        background:
          radial-gradient(ellipse at 10% 0%, rgba(111,76,255,.20), transparent 38%),
          radial-gradient(ellipse at 90% 12%, rgba(35,205,190,.12), transparent 32%),
          #090b18;
        color: #f5f6ff;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    h1,h2,h3 { font-family: 'Space Grotesk',sans-serif !important; color: #fff !important; }
    .hero {
        border: 1px solid rgba(164,151,255,.28);
        border-radius: 26px;
        padding: 34px 36px;
        margin-bottom: 26px;
        background: linear-gradient(120deg,rgba(92,68,210,.30),rgba(20,29,58,.82));
        box-shadow: 0 18px 60px rgba(0,0,0,.22);
    }
    .eyebrow { color:#70e2d4; letter-spacing:.18em; font-size:.76rem; font-weight:700; }
    .hero-title { font-family:'Space Grotesk',sans-serif; font-size:clamp(2.5rem,5vw,4rem); font-weight:700; line-height:1.08; margin:10px 0; color:#fff; }
    .hero-sub { color:#d4d8f2; font-size:1.08rem; margin-bottom:12px; }
    .hero-meta { color:#b8c0e6; font-size:.9rem; }
    .section-kicker { color:#70e2d4; font-weight:700; letter-spacing:.13em; font-size:.75rem; margin-bottom:.3rem; }
    .panel { background:rgba(20,24,48,.76); border:1px solid rgba(159,167,218,.20); border-radius:20px; padding:20px; }
    .metric { background:rgba(20,24,48,.80); border:1px solid rgba(159,167,218,.20); border-radius:16px; padding:16px 18px; }
    .metric-label { color:#b8c0e6; font-size:.82rem; }
    .metric-value { color:#fff; font-family:'Space Grotesk',sans-serif; font-size:1.7rem; font-weight:700; }
    /* Explicit readable text colour for the transcript input */
    .stTextArea textarea, textarea, [data-baseweb="textarea"] textarea {
        background:#fff !important;
        color:#172033 !important;
        -webkit-text-fill-color:#172033 !important;
        caret-color:#172033 !important;
        border:1px solid #cbd5e1 !important;
        border-radius:13px !important;
        opacity:1 !important;
    }
    .stTextArea textarea::placeholder, textarea::placeholder {
        color:#64748b !important;
        -webkit-text-fill-color:#64748b !important;
        opacity:1 !important;
    }
    .stTextArea label, .stTextArea label p { color:#f1f2ff !important; }
    div.stButton > button[kind="primary"], div.stDownloadButton > button {
        background:linear-gradient(100deg,#7457ff,#4c8dff) !important;
        color:#fff !important; border:0 !important; border-radius:12px !important;
        font-weight:700 !important; min-height:2.8rem;
    }
    div.stButton > button, div.stDownloadButton > button { border-radius:12px !important; }
    [data-testid="stDataEditor"],[data-testid="stDataFrame"] { border:1px solid rgba(159,167,218,.20); border-radius:14px; overflow:hidden; }
    .stMarkdown p, .stCaption { color:#d5d9ef; }
    .footer { text-align:center; color:#969fca; padding:30px 0 8px; font-size:.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- LOAD AI MODEL ----------------
@st.cache_resource(show_spinner="Loading the AI summarization model for the first time...")
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=device,
    )

# ---------------- PROJECT LOGIC FROM THE COLAB PROJECT ----------------
def extract_action_items(text):
    sentences = re.split(r"(?<=[.!?])\\s+|\\n+", text)
    action_pattern = re.compile(
        r"\\b(will|must|should|need to|needs to|assigned|responsible|"
        r"complete|prepare|submit|develop|create|send|review|test|"
        r"finish|follow up)\\b",
        re.IGNORECASE,
    )

    extracted = []
    seen = set()
    for sentence in sentences:
        sentence = sentence.strip()
        if sentence and action_pattern.search(sentence):
            # Remove duplicate sentences while preserving their first occurrence.
            normalized = re.sub(r"\\s+", " ", sentence).strip().casefold()
            if normalized not in seen:
                seen.add(normalized)
                extracted.append(sentence)
    return extracted


def extract_task_details(tasks):
    rows = []
    for task in tasks:
        person_match = re.search(
            r"\\b([A-Z][a-z]+(?:\\s+[A-Z][a-z]+)?)\\s+(?:will|should|must|needs to)",
            task,
        )
        person = person_match.group(1) if person_match else "Not specified"

        deadline_match = re.search(
            r"\\b(today|tomorrow|tonight|next week|Monday|Tuesday|Wednesday|"
            r"Thursday|Friday|Saturday|Sunday)\\b",
            task,
            re.IGNORECASE,
        )
        deadline = deadline_match.group(0) if deadline_match else "Not specified"

        rows.append({
            "Task": task,
            "Responsible Person": person,
            "Deadline": deadline,
        })

    return pd.DataFrame(
        rows,
        columns=["Task", "Responsible Person", "Deadline"],
    )


def add_task_priority(task_table):
    if task_table is None or task_table.empty:
        return pd.DataFrame(
            columns=["Task", "Responsible Person", "Deadline", "Priority"]
        )

    updated = task_table.copy()
    updated["Priority"] = "Medium"

    for index, row in updated.iterrows():
        task = str(row["Task"]).lower()
        if any(word in task for word in ["urgent", "immediately", "critical"]):
            updated.at[index, "Priority"] = "High"
        elif any(word in task for word in ["later", "optional"]):
            updated.at[index, "Priority"] = "Low"

    return updated


def analyze_transcript(transcript):
    if not transcript or not transcript.strip():
        raise ValueError("Please enter a meeting transcript before analyzing.")

    summarizer = load_summarizer()
    result = summarizer(
        transcript.strip(),
        max_length=100,
        min_length=20,
        do_sample=False,
        truncation=True,
    )
    summary = result[0]["summary_text"]

    action_items = extract_action_items(transcript)
    task_table = add_task_priority(extract_task_details(action_items))
    return summary, task_table


def create_report(summary, original_transcript, task_table):
    report_lines = [
        "MEETMIND AI — MEETING ACTION-ITEM REPORT",
        "=" * 52,
        "",
        "ORIGINAL MEETING TRANSCRIPT",
        "-" * 52,
        original_transcript,
        "",
        "AI-GENERATED MEETING SUMMARY",
        "-" * 52,
        summary,
        "",
        "ACTION ITEMS",
        "-" * 52,
    ]

    if task_table is None or task_table.empty:
        report_lines.append("No action items were detected.")
    else:
        for number, (_, row) in enumerate(task_table.iterrows(), start=1):
            report_lines.extend([
                "",
                f"Task {number}",
                f"Action: {row.get('Task', '')}",
                f"Responsible Person: {row.get('Responsible Person', '')}",
                f"Deadline: {row.get('Deadline', '')}",
                f"Priority: {row.get('Priority', 'Medium')}",
            ])

    report_lines.extend([
        "",
        "-" * 52,
        f"Generated by MeetMind AI on {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
    ])
    return "\\n".join(report_lines)


# ---------------- SESSION STATE ----------------
defaults = {
    "original_transcript": "",
    "summary": "",
    "tasks": pd.DataFrame(columns=["Task", "Responsible Person", "Deadline", "Priority"]),
    "analysis_complete": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------- HEADER ----------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">MEETING INTELLIGENCE, SIMPLIFIED</div>
      <div class="hero-title">MeetMind <span style="color:#9c8bff">AI</span></div>
      <div class="hero-sub">Turn conversations into clear summaries, accountable tasks, and next steps.</div>
      <div class="hero-meta">✦ AI-powered summaries &nbsp; · &nbsp; Smart action extraction &nbsp; · &nbsp; Editable tasks &nbsp; · &nbsp; Downloadable reports</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- INPUT AND SUMMARY ----------------
left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.markdown('<div class="section-kicker">01 / YOUR MEETING</div>', unsafe_allow_html=True)
    st.subheader("Start with a transcript")
    transcript_input = st.text_area(
        "Paste meeting transcript",
        value=st.session_state.original_transcript,
        height=300,
        placeholder=(
            "Paste your meeting conversation here...\\n\\n"
            "Example: Rahul will complete the homepage design by Friday. "
            "Priya will prepare the database by tomorrow."
        ),
        key="transcript_input",
        help="Include names, decisions and dates for more useful task extraction.",
    )
    analyze_button = st.button(
        "✦  Analyze meeting",
        type="primary",
        use_container_width=True,
    )
    if st.button("Clear meeting", use_container_width=True):
        st.session_state.original_transcript = ""
        st.session_state.summary = ""
        st.session_state.tasks = pd.DataFrame(
            columns=["Task", "Responsible Person", "Deadline", "Priority"]
        )
        st.session_state.analysis_complete = False
        st.rerun()

with right:
    st.markdown('<div class="section-kicker">02 / AI MEETING SUMMARY</div>', unsafe_allow_html=True)
    st.subheader("The conversation, distilled")
    if st.session_state.summary:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.write(st.session_state.summary)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="panel" style="min-height:245px">
              <div style="font-size:2rem">✧</div>
              <div style="font-family:'Space Grotesk';font-size:1.15rem;color:#fff;margin:8px 0">Your summary will appear here</div>
              <div style="color:#c3c9e6">Paste a transcript and select Analyze meeting to generate the key points.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="panel" style="margin-top:14px">
          <span style="color:#70e2d4;font-weight:700">PRO TIP</span><br>
          <span style="color:#c3c9e6">Include names and clear deadlines in your transcript to help identify task owners and due dates.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Process only when the user presses the button.
if analyze_button:
    try:
        with st.spinner("MeetMind AI is summarizing the meeting and extracting action items..."):
            new_summary, new_tasks = analyze_transcript(transcript_input)
        st.session_state.original_transcript = transcript_input
        st.session_state.summary = new_summary
        st.session_state.tasks = new_tasks
        st.session_state.analysis_complete = True
        st.success(f"Analysis complete. Found {len(new_tasks)} unique action item(s).")
        st.rerun()
    except Exception as error:
        st.error(f"Unable to analyze the transcript: {error}")

# ---------------- ORIGINAL TRANSCRIPT ----------------
st.divider()
st.markdown('<div class="section-kicker">02A / ORIGINAL TRANSCRIPT</div>', unsafe_allow_html=True)
st.subheader("Your meeting conversation")
if st.session_state.original_transcript:
    with st.expander("View original meeting transcript", expanded=True):
        st.text(st.session_state.original_transcript)
else:
    st.caption("Your original transcript will appear here after you analyze a meeting.")

# ---------------- ACTION ITEMS ----------------
st.divider()
st.markdown('<div class="section-kicker">03 / ACTION-ITEM WORKSPACE</div>', unsafe_allow_html=True)
st.subheader("Turn decisions into next steps")

if st.session_state.analysis_complete:
    st.caption("Review and edit the extracted tasks, assigned people, deadlines and priorities.")
    edited_tasks = st.data_editor(
        st.session_state.tasks,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        key="meetmind_task_editor",
        column_config={
            "Task": st.column_config.TextColumn("Action item", width="large"),
            "Responsible Person": st.column_config.TextColumn("Responsible person"),
            "Deadline": st.column_config.TextColumn("Deadline"),
            "Priority": st.column_config.SelectboxColumn(
                "Priority",
                options=["High", "Medium", "Low"],
                required=True,
            ),
        },
    )
    st.session_state.tasks = edited_tasks

    total_tasks = len(edited_tasks)
    high_priority = int((edited_tasks["Priority"] == "High").sum()) if total_tasks else 0
    assigned_people = int(
        (edited_tasks["Responsible Person"].fillna("").str.strip() != "Not specified").sum()
    ) if total_tasks else 0

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="metric"><div class="metric-label">Unique action items</div><div class="metric-value">{total_tasks}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="metric"><div class="metric-label">High priority</div><div class="metric-value">{high_priority}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric"><div class="metric-label">Assigned owners</div><div class="metric-value">{assigned_people}</div></div>',
            unsafe_allow_html=True,
        )

    report = create_report(
        st.session_state.summary,
        st.session_state.original_transcript,
        edited_tasks,
    )
    st.download_button(
        "↓  Download complete meeting report",
        data=report.encode("utf-8"),
        file_name="MeetMind_AI_Meeting_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )
else:
    st.info("Analyze a meeting to see the editable action-item table here.")

st.markdown(
    '<div class="footer">MeetMind AI · Turn every meeting into momentum.</div>',
    unsafe_allow_html=True,
)
