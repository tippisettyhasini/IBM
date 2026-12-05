# 🔎 Real-Time Fact-Checking Website

An AI-powered web app that verifies any news headline, viral claim, or historical
statement using **live web search** (DuckDuckGo + Wikipedia) and **Google Gemini 2.5 Flash**.

---

## Features

| Feature | Detail |
|---------|--------|
| **Live evidence retrieval** | DuckDuckGo (6 snippets) + Wikipedia summary |
| **AI analysis** | Google Gemini 2.5 Flash reads the evidence and returns a structured verdict |
| **Verdict types** | ✅ REAL (Verified) · 🚨 FAKE (False / Misleading) · ⚠️ UNVERIFIED |
| **Confidence score** | Integer 0–100% with a colour progress bar |
| **Source links** | Clickable pills for every web result used as evidence |
| **Key evidence** | The single most decisive snippet cited by Gemini |
| **Sample claims** | Three one-click sample buttons for instant testing |

---

## Project structure

```
.
├── app.py              # Streamlit fact-checking web app  ← main file
├── train_model.py      # (Legacy) TF-IDF / LR demo model trainer
├── requirements.txt    # Python dependencies
├── news_dataset.csv    # Auto-generated demo dataset
├── model.pkl           # (Legacy) saved classifier
├── vectorizer.pkl      # (Legacy) saved TF-IDF vectorizer
└── README.md
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Python 3.9 or later** is required.

---

### 2. Get a free Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in with your Google account.
3. Click **Create API key** — it's free, no billing required.

---

### 3. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

### 4. Use the app

1. Paste your Gemini API key into the **sidebar** field (it is never stored).
2. Type or paste any claim, headline, or statement in the main text box.
   - Or click one of the **sample buttons** for a quick test.
3. Click **🔎 Verify Claim**.
4. The app will:
   - Query **DuckDuckGo** for live web snippets.
   - Query **Wikipedia** for encyclopaedic context.
   - Send everything to **Gemini 2.5 Flash** for analysis.
   - Display a colour-coded verdict with confidence, explanation, and source links.

---

## How it works (architecture)

```
User Claim
    │
    ├─► DuckDuckGo Search  ──► 6 live web snippets
    │
    ├─► Wikipedia Summary  ──► encyclopaedic context
    │
    └─► Evidence block ──► Gemini 2.5 Flash prompt
                                    │
                                    ▼
                        Structured JSON response
                        { verdict, confidence,
                          explanation, key_evidence }
                                    │
                                    ▼
                        Colour-coded verdict card + sources
```

| Step | Technology |
|------|-----------|
| Search | `duckduckgo-search` (`DDGS.text`) |
| Encyclopaedia | `wikipedia` (`wikipedia.summary`) |
| AI reasoning | `google-genai` v2 (`genai.Client.models.generate_content`) |
| UI | Streamlit |

---

## Environment variables (optional)

Instead of pasting the key in the sidebar every time, you can set it as an
environment variable and read it in the sidebar default:

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY = "AIza..."

# Linux / macOS
export GEMINI_API_KEY="AIza..."
```

Then update the `st.text_input` default in `app.py`:

```python
import os
api_key = st.text_input(
    "Gemini API Key",
    value=os.getenv("GEMINI_API_KEY", ""),
    type="password",
)
```

---

## Disclaimer

AI fact-checking can be wrong. The model reasons over web snippets that may
themselves be inaccurate. Always cross-check important claims with authoritative
news organisations and primary sources.
