# MeetMind AI — Meeting Action-Item Extractor

Features: Gemini-powered meeting summaries and decisions; action-item extraction; owner, deadline, priority and status identification; editable task workspace; session-only meeting history; PDF reports; dark navy/violet/teal dashboard.

## Deployment
Upload `app.py`, `requirements.txt`, and `README.md` to the root of your GitHub repository. In Streamlit Community Cloud set the main file path to `app.py` and Python to 3.11. Enter a Gemini API key in the app sidebar at runtime. Never commit API keys to GitHub.

Meeting history is kept only for the active Streamlit session; it is not permanent storage.
