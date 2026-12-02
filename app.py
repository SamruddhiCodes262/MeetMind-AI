import io, json, re
from datetime import datetime
import pandas as pd
import streamlit as st
from google import genai
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.units import mm

st.set_page_config(page_title="MeetMind AI", page_icon="🧠", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp{background:radial-gradient(ellipse at 10% 0%,rgba(110,82,230,.22),transparent 35%),radial-gradient(ellipse at 95% 8%,rgba(45,190,180,.12),transparent 30%),#0b1020;color:#f5f7ff;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"]{background:#10182b;border-right:1px solid #26324c}
.block-container{max-width:1360px;padding-top:1.6rem}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;color:#fff!important}
p,label{color:#dce3f5}
.hero{padding:30px;border:1px solid #45416f;border-radius:24px;background:linear-gradient(115deg,rgba(94,72,190,.34),rgba(20,37,65,.9));margin-bottom:22px}
.eyebrow{color:#61dfcf;font-size:.72rem;font-weight:700;letter-spacing:.17em}
.hero-title{font-family:'Space Grotesk';font-size:clamp(2.2rem,4vw,3.4rem);font-weight:700;color:white;line-height:1.1;margin:10px 0}
.hero-copy,.muted{color:#aebbd8}
.kicker{color:#61dfcf;font-size:.72rem;font-weight:700;letter-spacing:.15em;margin:8px 0}
.metric{background:linear-gradient(145deg,#1a2946,#141e34);border:1px solid #2c3a59;border-radius:17px;padding:17px}
.metric-label{color:#aebbd8;font-size:.82rem}.metric-value{color:white;font-size:1.9rem;font-weight:700;font-family:'Space Grotesk'}
.panel{background:#141e34;border:1px solid #2c3a59;border-radius:18px;padding:20px}
.stTextArea textarea{background:white!important;color:#172033!important;-webkit-text-fill-color:#172033!important;caret-color:#172033!important;border-radius:12px!important}
.stTextArea textarea::placeholder{color:#64748b!important;-webkit-text-fill-color:#64748b!important}
.stTextArea label,.stTextArea label p{color:#eef2ff!important}
div.stButton>button,div.stDownloadButton>button{border-radius:11px!important;font-weight:700!important;min-height:2.7rem}
div.stButton>button[kind="primary"],div.stDownloadButton>button{background:linear-gradient(100deg,#795fff,#4b91ff)!important;color:white!important;border:0!important}
hr{border-color:#293650!important}
</style>
""", unsafe_allow_html=True)

COLS=["Task","Responsible Person","Deadline","Priority","Status"]
if "meetings" not in st.session_state: st.session_state.meetings=[]

def ai_analyze(transcript,key):
    client=genai.Client(api_key=key)
    prompt = f"""Analyze this meeting transcript. Return ONLY valid JSON with this schema:
{{"meeting_title":"short title","summary":"3-6 sentence summary","key_decisions":["decision"],"action_items":[{{"task":"specific task","responsible_person":"name or Not specified","deadline":"phrase or Not specified","priority":"High, Medium, or Low","status":"Pending"}}]}}
Do not invent facts. Extract genuine commitments only. Remove duplicates. Use High only for urgent/critical work; otherwise Medium. Use Low only if explicitly optional. Empty array if no actions.
TRANSCRIPT:
{transcript}"""
    response=client.models.generate_content(model="gemini-2.5-flash",contents=prompt,config={"response_mime_type":"application/json","temperature":0.2})
    raw=re.sub(r"^```(?:json)?\s*|\s*```$","",(response.text or "").strip())
    return json.loads(raw)

def make_meeting(data,transcript):
    rows=[]; seen=set()
    for item in data.get("action_items",[]) or []:
        task=str(item.get("task","")).strip()
        normalized=re.sub(r"\s+"," ",task).casefold()
        if not task or normalized in seen: continue
        seen.add(normalized)
        priority=str(item.get("priority","Medium")).title()
        if priority not in ["High","Medium","Low"]: priority="Medium"
        status=str(item.get("status","Pending")).title()
        if status not in ["Pending","In Progress","Completed"]: status="Pending"
        rows.append([task,item.get("responsible_person","Not specified"),item.get("deadline","Not specified"),priority,status])
    return {"id":datetime.now().strftime("%Y%m%d%H%M%S%f"),"title":data.get("meeting_title","Meeting analysis"),"date":datetime.now().strftime("%d %b %Y, %I:%M %p"),"transcript":transcript,"summary":data.get("summary",""),"decisions":data.get("key_decisions",[]) or [],"tasks":pd.DataFrame(rows,columns=COLS)}

def pdf_report(m):
    buf=io.BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=16*mm,leftMargin=16*mm)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Brand",parent=styles["Title"],textColor=colors.HexColor("#49368f"),fontSize=22))
    styles.add(ParagraphStyle(name="Section",parent=styles["Heading2"],textColor=colors.HexColor("#49368f"),fontSize=12,spaceBefore=12))
    story=[Paragraph("MeetMind AI",styles["Brand"]),Paragraph("MEETING SUMMARY & ACTION-ITEM REPORT",styles["Normal"]),Spacer(1,12),Paragraph(m["title"],styles["Heading1"]),Paragraph(m["date"],styles["Normal"]),Paragraph("Meeting Summary",styles["Section"]),Paragraph(m["summary"].replace("&","&amp;"),styles["BodyText"]),Paragraph("Key Decisions",styles["Section"])]
    for d in m["decisions"]: story.append(Paragraph("• "+str(d).replace("&","&amp;"),styles["BodyText"]))
    story.append(Paragraph("Action Items",styles["Section"]))
    rows=[["#","Task","Owner","Deadline","Priority","Status"]]
    for i,r in m["tasks"].iterrows(): rows.append([str(i+1),str(r["Task"]),str(r["Responsible Person"]),str(r["Deadline"]),str(r["Priority"]),str(r["Status"])])
    if len(rows)==1: rows.append(["—","No action items found","—","—","—","—"])
    table=Table(rows,repeatRows=1,colWidths=[8*mm,57*mm,28*mm,25*mm,19*mm,19*mm])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#49368f")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#d5dbea")),("FONTSIZE",(0,0),(-1,-1),7),("VALIGN",(0,0),(-1,-1),"TOP")]))
    story += [table,Paragraph("Original Transcript",styles["Section"]),Paragraph(m["transcript"].replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br/>"),styles["BodyText"])]
    doc.build(story); return buf.getvalue()

with st.sidebar:
    st.markdown("## 🧠 MeetMind AI")
    st.caption("MEETING INTELLIGENCE")
    page=st.radio("WORKSPACE",["Dashboard","New Analysis","Action Items","Meeting History"])
    st.divider()
    api_key=st.text_input("Gemini API key",type="password",help="Enter your Google AI Studio key. Never commit it to GitHub.")
    st.caption("Used only when you analyze a meeting.")
    st.divider()
    st.caption(f"{len(st.session_state.meetings)} meetings in this session")

st.markdown("""<div class="hero"><div class="eyebrow">MEETING INTELLIGENCE, SIMPLIFIED</div><div class="hero-title">Turn every meeting into <span style="color:#aa9aff">momentum.</span></div><div class="hero-copy">Transform conversations into clear summaries, decisions and accountable next steps — all in one workspace.</div></div>""",unsafe_allow_html=True)

if page=="Dashboard":
    st.markdown('<div class="kicker">YOUR WORKSPACE</div>',unsafe_allow_html=True); st.subheader("Your meeting command centre")
    meetings=len(st.session_state.meetings)
    total=sum(len(m["tasks"]) for m in st.session_state.meetings)
    done=sum(int((m["tasks"]["Status"]=="Completed").sum()) for m in st.session_state.meetings)
    high=sum(int((m["tasks"]["Priority"]=="High").sum()) for m in st.session_state.meetings)
    cols=st.columns(4)
    for col,label,value,emoji in zip(cols,["Meetings analyzed","Action items","Completed tasks","High priority"],[meetings,total,done,high],["🗓️","☑️","✨","⚡"]):
        with col: st.markdown(f'<div class="metric"><div class="metric-label">{emoji} {label}</div><div class="metric-value">{value}</div><div class="muted">This session</div></div>',unsafe_allow_html=True)
    st.write(""); left,right=st.columns([1.2,.8])
    with left:
        st.markdown('<div class="panel">',unsafe_allow_html=True); st.markdown("### 🚀 Quick start"); st.write("Turn a meeting conversation into a clear, shareable plan.")
        st.info("Choose **New Analysis** from the sidebar to begin.")
        st.markdown("</div>",unsafe_allow_html=True); st.write("### 🕘 Recent meetings")
        if st.session_state.meetings:
            for m in reversed(st.session_state.meetings[-4:]):
                with st.container(border=True):
                    st.markdown(f"**{m['title']}**"); st.caption(f"{m['date']} · {len(m['tasks'])} action items")
        else: st.info("Your analyzed meetings will appear here. Start your first analysis.")
    with right:
        st.markdown('<div class="panel">### ✦ MeetMind tools<br><br>🧠 AI meeting summaries<br><br>🎯 Smart action extraction<br><br>👥 Owner identification<br><br>📅 Deadline detection<br><br>📄 PDF reporting</div>',unsafe_allow_html=True)

elif page=="New Analysis":
    st.markdown('<div class="kicker">01 / NEW MEETING</div>',unsafe_allow_html=True); st.subheader("Start with a transcript")
    transcript=st.text_area("Meeting transcript",height=290,placeholder="Paste your meeting transcript here...\n\nExample:\nAsha will complete the homepage by Friday.\nRahul will test the login flow tomorrow.")
    st.caption("Tip: Include names, decisions and deadlines for better extraction.")
    if st.button("✦  Analyze meeting",type="primary",use_container_width=True):
        if not transcript.strip(): st.warning("Please enter a meeting transcript.")
        elif not api_key.strip(): st.warning("Enter your Gemini API key in the sidebar first.")
        else:
            try:
                with st.spinner("MeetMind AI is analyzing your meeting..."):
                    data=ai_analyze(transcript.strip(),api_key.strip()); m=make_meeting(data,transcript.strip()); st.session_state.meetings.append(m)
                st.success("Meeting analyzed successfully!"); st.subheader("AI Meeting Summary"); st.write(m["summary"])
                st.subheader("Key Decisions")
                for d in m["decisions"]: st.markdown("- "+str(d))
                st.subheader("Extracted Action Items")
                st.dataframe(m["tasks"],use_container_width=True,hide_index=True)
                st.download_button("↓ Download PDF report",pdf_report(m),file_name="MeetMind_AI_Report.pdf",mime="application/pdf")
            except Exception as e: st.error(f"Analysis failed: {e}")

elif page=="Action Items":
    st.markdown('<div class="kicker">02 / TASK MANAGEMENT</div>',unsafe_allow_html=True); st.subheader("Action-item workspace")
    combined=[]
    for m in st.session_state.meetings:
        for _,r in m["tasks"].iterrows(): combined.append({"Meeting":m["title"],"Task":r["Task"],"Responsible Person":r["Responsible Person"],"Deadline":r["Deadline"],"Priority":r["Priority"],"Status":r["Status"]})
    if combined:
        edited=st.data_editor(pd.DataFrame(combined),use_container_width=True,hide_index=True,num_rows="fixed",column_config={"Meeting":st.column_config.TextColumn(disabled=True),"Priority":st.column_config.SelectboxColumn(options=["High","Medium","Low"]),"Status":st.column_config.SelectboxColumn(options=["Pending","In Progress","Completed"])})
        cursor=0
        for m in st.session_state.meetings:
            n=len(m["tasks"])
            if n: m["tasks"]=edited.iloc[cursor:cursor+n][COLS].reset_index(drop=True); cursor+=n
    else: st.info("Analyze a meeting to see action items here.")

elif page=="Meeting History":
    st.markdown('<div class="kicker">03 / YOUR MEETINGS</div>',unsafe_allow_html=True); st.subheader("Meeting history")
    if not st.session_state.meetings: st.info("Your analyzed meetings will appear here.")
    else:
        options={m["id"]:f"{m['title']} — {m['date']}" for m in reversed(st.session_state.meetings)}
        selected=st.selectbox("Select a meeting",list(options),format_func=lambda x:options[x])
        m=next(x for x in st.session_state.meetings if x["id"]==selected)
        st.markdown(f"### {m['title']}"); st.caption(m["date"]); st.markdown("#### AI Meeting Summary"); st.write(m["summary"])
        st.markdown("#### Key Decisions")
        for d in m["decisions"]: st.markdown("- "+str(d))
        st.markdown("#### Action Items"); st.dataframe(m["tasks"],use_container_width=True,hide_index=True)
        with st.expander("View original transcript"): st.text(m["transcript"])
        st.download_button("↓ Download complete PDF report",pdf_report(m),file_name="MeetMind_AI_Report.pdf",mime="application/pdf",type="primary")

st.markdown('<div style="text-align:center;color:#8391b2;padding:28px 0 5px;font-size:.78rem">MEETMIND AI · MAKE EVERY MEETING COUNT</div>',unsafe_allow_html=True)
