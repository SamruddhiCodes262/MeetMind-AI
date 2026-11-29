# MeetMind AI

MeetMind AI turns meeting transcripts into summaries and editable action items.

## Features
- Meeting transcript input
- AI summary using `sshleifer/distilbart-cnn-12-6`
- Action-item extraction using the keyword rules from the Colab notebook
- Responsible-person and deadline extraction using the notebook's regular expressions
- Priority labels using the notebook's High / Medium / Low rules
- Editable action-item table
- Downloadable meeting report

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push `app.py`, `requirements.txt`, and this README to a GitHub repository. In Streamlit Community Cloud, create an app from that repository and select `app.py` as the main file.
