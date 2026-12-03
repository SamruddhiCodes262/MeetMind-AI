# MeetMind AI

AI Meeting Action-Item Extractor.

## Features
- Gemini-powered meeting summaries and key decisions
- PDF and TXT transcript upload
- Speaker-aware task owner extraction
- Action-item extraction
- Deadline recognition and validation
- Duplicate removal
- Priority and status labels
- AI-estimated task confidence
- Missing-owner and manual-review warnings
- Editable action-item workspace
- PDF and CSV downloads
- Reference-based precision, recall and F1 evaluation

## Deployment
Upload app.py, requirements.txt and README.md to the root of your GitHub repository.

Set the Streamlit main file path to app.py.
Use Python 3.11 if available.

Enter your Gemini API key in the application sidebar.
Never commit API keys to GitHub.

## Limitations
Meeting history is stored in the active Streamlit session only.
AI confidence is an estimate, not a calibrated probability.
Deadline expressions that cannot be interpreted are flagged for manual review.
Scanned PDFs without selectable text may require OCR.
Evaluation metrics depend on manually entered reference action items.
