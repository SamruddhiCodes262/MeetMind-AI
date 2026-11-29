import re
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

# ------------------------------------------------------------
# Page setup and visual styling
# ------------------------------------------------------------
st.set_page_config(
    page_title="MeetMind AI | Meeting Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(111, 76, 255, .20), transparent 38%),
          radial-gradient(ellipse at 88% 12%, rgba(35, 205, 190, .12), transparent 32%),
          #090b18;
        color: #f5f6ff;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(9,11,24,0); }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: #fff !important; }
    .hero {
        border: 1px solid rgba(164,151,255,.25);
        border-radius: 26px;
        padding: 34px 36px;
        margin-bottom: 24px;
        background: linear-gradient(120deg, rgba(92,68,210,.28), rgba(20,29,58,.78));
        box-shadow: 0 18px 60px rgba(0,0,0,.22);
    }
    .eyebrow { color: #70e2d4; letter-spacing: .18em; font-size: .76rem; font-weight: 700; }
    .hero-title { font-family: 'Space Grotesk',sans-serif; font-size: clamp(2.5rem,5vw,4rem); font-weight: 700; line-height: 1.08; margin: 10px 0; color: #fff; }
    .hero-sub { color: #c4c8e5; font-size: 1.08rem; margin-bottom: 12px; }
    .hero-meta { color: #aeb5da; font-size: .9rem; }
    .section-kicker { color: #70e2d4; font-weight: 700; letter-spacing: .12em; font-size: .72rem; margin-bottom: .3rem; }
    .panel {
        background: rgba(20,24,48,.72);
        border: 1px solid rgba(159,167,218,.18);
        border-radius: 20px;
        padding: 20px;
    }
    .metric {
        background: rgba(20,24,48,.72);
        border: 1px solid rgba(159,167,218,.18);
        border-radius: 16px;
        padding: 16px 18px;
    }
    .metric-label { color: #aeb5da; font-size: .82rem; }
    .metric-value { color: #fff; font-family: 'Space Grotesk',sans-serif; font-size: 1.7rem; font-weight: 700; }
    div.stButton > button[kind="primary"], div.stDownloadButton > button {
        background: linear-gradient(100deg,#7457ff,#4c8dff);
        color: white;
        border: 0;
        border-radius: 12px;
        font-weight: 700;
        min-height: 2.8rem;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 12px;
    }
    textarea, [data-baseweb="input"] { border-radius: 12px !important; }
    [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
        border: 1px solid rgba(159,167,218,.18);
        border-radius: 14px;
        overflow: hidden;
    }
    .footer { text-align:center; color:#858bab; padding: 30px 0 8px; font-size:.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Same AI model and processing logic as the submitted notebook
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=device,
    )


def extract_action_items(text):
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    action_pattern = re.compile(
        r"\b(will|must|should|need to|needs to|"
        r"assigned|responsible|complete|prepare|"
        r"submit|develop|create|send|review|test|"
        r"finish|follow up)\b",
        re.IGNORECASE,
    )
    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip() and action_pattern.search(sentence)
    ]


def extract_task_details(tasks):
    results = []
    for task in tasks:
        person_match = re.search(
            r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:will|should|must|needs to)",
            task,
        )
        person = person_match.group(1) if person_match else "Not specified"

        deadline_match = re.search(
            r"\b(today|tomorrow|tonight|next week|Monday|Tuesday|Wednesday|"
            r"Thursday|Friday|Saturday|Sunday)\b",
            task,
            re.IGNORECASE,
        )
        deadline = deadline_match.group(0) if deadline_match else "Not specified"

        results.append(
            {
                "Task": task,
                "Responsible Person": person,
                "Deadline": deadline,
            }
        )
    return pd.DataFrame(
        results,
        columns=["Task", "Responsible Person", "Deadline"],
    )


def add_task_priority(task_table):
    if task_table is None or len(task_table) == 0:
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


def process_meeting(transcript):
    if not transcript or not transcript.strip():
        raise ValueError("Please enter a meeting transcript.")

    summarizer = load_summarizer()
    result = summarizer(
        transcript,
        max_length=100,
        min_length=20,
        do_sample=False,
        truncation=True,
    )
    summary = result[0]["summary_text"]

    extracted_tasks = extract_action_items(transcript)
    task_table = extract_task_details(extracted_tasks)
    task_table = add_task_priority(task_table)
    return summary, task_table


def build_report(summary, task_table):
    lines = [
        "MEETMIND AI — FINAL MEETING REPORT",
        "=" * 44,
        "",
        "MEETING SUMMARY",
        "-" * 44,
        summary or "No summary available.",
        "",
        "ACTION ITEMS",
        "-" * 44,
    ]
    for index, row in task_table.iterrows():
        lines.extend(
            [
                "",
                f"Task {index + 1}",
                f"Action: {row.get('Task', '')}",
                f"Person: {row.get('Responsible Person', '')}",
                f"Deadline: {row.get('Deadline', '')}",
                f"Priority: {row.get('Priority', 'Medium')}",
            ]
        )
    return "\n".join(lines)


# ------------------------------------------------------------
# Session state
# ------------------------------------------------------------
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "tasks" not in st.session_state:
    st.session_state.tasks = pd.DataFrame(
        columns=["Task", "Responsible Person", "Deadline", "Priority"]
    )
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

# ------------------------------------------------------------
# User interface
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">MEETING INTELLIGENCE, SIMPLIFIED</div>
      <div class="hero-title">MeetMind <span style="color:#9c8bff">AI</span></div>
      <div class="hero-sub">Turn conversations into clear summaries, accountable tasks, and next steps.</div>
      <div class="hero-meta">✦ AI-powered summaries &nbsp; · &nbsp; Smart action extraction &nbsp; · &nbsp; Downloadable reports</div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown('<div class="section-kicker">01 / YOUR MEETING</div>', unsafe_allow_html=True)
    st.subheader("Start with a transcript")
    transcript = st.text_area(
        "Paste meeting transcript",
        height=300,
        placeholder=(
            "Example:\n"
            "The team discussed the development of a new website.\n"
            "John will complete the homepage design by Friday.\n"
            "Priya will prepare the database by tomorrow.\n"
            "Rahul will test the application next week."
        ),
        help="Include names, decisions and dates for more useful extracted tasks.",
    )
    analyze_clicked = st.button("✦  Analyze meeting", type="primary", use_container_width=True)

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
            <div class="panel" style="min-height:245px;display:flex;flex-direction:column;justify-content:center">
              <div style="font-size:2rem">✧</div>
              <div style="font-family:'Space Grotesk';font-size:1.2rem;color:#fff;margin:8px 0">Your summary will appear here</div>
              <div style="color:#aeb5da">Add a transcript and select Analyze meeting to turn a long discussion into its key points.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="panel" style="margin-top:14px">
          <span style="color:#70e2d4;font-weight:700">PRO TIP</span><br>
          <span style="color:#c4c8e5">Mention names and deadlines clearly in the transcript so the task extractor can identify them.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

if analyze_clicked:
    try:
        with st.spinner("MeetMind AI is summarizing your meeting and finding action items..."):
            new_summary, new_tasks = process_meeting(transcript)
        st.session_state.summary = new_summary
        st.session_state.tasks = new_tasks
        st.session_state.analyzed = True
        st.success(f"Analysis complete — found {len(new_tasks)} potential action item(s).")
        st.rerun()
    except Exception as exc:
        st.error(f"Could not analyze this transcript: {exc}")

st.divider()
st.markdown('<div class="section-kicker">03 / ACTION-ITEM WORKSPACE</div>', unsafe_allow_html=True)
st.subheader("Make the next steps happen")

if st.session_state.analyzed:
    tasks_df = st.session_state.tasks.copy()
    st.caption("Review and edit the extracted tasks below. You can change the task, owner, deadline, and priority.")
    edited_tasks = st.data_editor(
        tasks_df,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Task": st.column_config.TextColumn("Action item", width="large"),
            "Responsible Person": st.column_config.TextColumn("Owner"),
            "Deadline": st.column_config.TextColumn("Deadline"),
            "Priority": st.column_config.SelectboxColumn(
                "Priority",
                options=["High", "Medium", "Low"],
                required=True,
            ),
        },
        key="meetmind_task_editor",
    )
    st.session_state.tasks = edited_tasks

    total = len(edited_tasks)
    high = int((edited_tasks["Priority"] == "High").sum()) if total else 0
    owners = int(
        (edited_tasks["Responsible Person"].fillna("").str.strip() != "Not specified").sum()
    ) if total else 0

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'<div class="metric"><div class="metric-label">Action items</div><div class="metric-value">{total}</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric"><div class="metric-label">High priority</div><div class="metric-value">{high}</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric"><div class="metric-label">Assigned owners</div><div class="metric-value">{owners}</div></div>', unsafe_allow_html=True)

    report_text = build_report(st.session_state.summary, edited_tasks)
    st.download_button(
        "↓  Download meeting report",
        data=report_text.encode("utf-8"),
        file_name="MeetMind_AI_Meeting_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )
else:
    st.info("Your editable action-item table will appear here after you analyze a meeting.")

st.markdown(
    '<div class="footer">MeetMind AI · Turn every meeting into momentum.</div>',
    unsafe_allow_html=True,
)
