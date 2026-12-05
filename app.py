"""
app.py  –  Fake News Detector
Powered by DuckDuckGo Search  +  Wikipedia  +  Google Gemini 3.5 Flash Lite
"""

import textwrap

import streamlit as st
import wikipedia
from duckduckgo_search import DDGS
from google import genai
from google.genai import types as genai_types

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔎",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background: #f1f3f8; }
    html, body, [class*="css"] { font-family: "Segoe UI", system-ui, sans-serif; }

    section[data-testid="stSidebar"] { background: #1e2130; }
    section[data-testid="stSidebar"] * { color: #d1d5db !important; }
    section[data-testid="stSidebar"] a { color: #93c5fd !important; }

    .verdict-real {
        background: #d1fae5; border: 3px solid #059669;
        padding: 32px; border-radius: 12px; text-align: center;
        font-size: 2.8rem; font-weight: 900; color: #065f46;
        letter-spacing: 0.08em;
    }
    .verdict-fake {
        background: #fee2e2; border: 3px solid #dc2626;
        padding: 32px; border-radius: 12px; text-align: center;
        font-size: 2.8rem; font-weight: 900; color: #7f1d1d;
        letter-spacing: 0.08em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — API key
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔎 Fake News Detector")
    st.divider()
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Your key is never stored and is used only for the current session.",
    )
    st.markdown(
        "[🔑 Get a free API key at Google AI Studio](https://aistudio.google.com/app/apikey)"
    )

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------
st.title("Fake News Detector")
st.divider()

# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------
claim = st.text_area(
    "Paste news here",
    height=120,
    placeholder="Paste any news headline or statement here…",
    label_visibility="collapsed",
)

check_clicked = st.button("Check News", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ddg_search(query: str, max_results: int = 6) -> list[dict]:
    try:
        with DDGS() as ddgs:
            return ddgs.text(query, max_results=max_results) or []
    except Exception:
        return []


def wiki_summary(query: str, sentences: int = 4) -> str:
    try:
        wikipedia.set_lang("en")
        return wikipedia.summary(query, sentences=sentences, auto_suggest=True)
    except Exception:
        return ""


def build_evidence_block(ddg_results: list[dict], wiki_text: str) -> str:
    lines: list[str] = []
    if wiki_text:
        lines.append("=== Wikipedia ===")
        lines.append(textwrap.fill(wiki_text, 120))
        lines.append("")
    if ddg_results:
        lines.append("=== Web Search Results ===")
        for i, r in enumerate(ddg_results, 1):
            title = r.get("title", "")
            body = r.get("body", "")
            href = r.get("href", "")
            lines.append(f"[{i}] {title}")
            if body:
                lines.append(f"    {body}")
            if href:
                lines.append(f"    URL: {href}")
            lines.append("")
    return "\n".join(lines)


PROMPT_TEMPLATE = """\
You are an expert fact-checker. Analyse the CLAIM below using ONLY the EVIDENCE provided.
Reply with exactly one word — either REAL or FAKE — and nothing else.

CLAIM:
{claim}

EVIDENCE:
{evidence}
"""


def call_gemini(api_key: str, claim: str, evidence: str) -> str:
    """Call Gemini and return 'REAL' or 'FAKE'."""
    client = genai.Client(api_key=api_key)
    prompt = PROMPT_TEMPLATE.format(claim=claim, evidence=evidence)
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=8,
        ),
    )
    return response.text.strip().upper()


# ---------------------------------------------------------------------------
# Main verification flow
# ---------------------------------------------------------------------------
if check_clicked:
    claim_text = claim.strip()

    if not claim_text:
        st.warning("Please paste a news headline or statement to check.")
    elif not api_key:
        st.error(
            "A Gemini API key is required. Enter it in the sidebar. "
            "[Get one free at Google AI Studio](https://aistudio.google.com/app/apikey)."
        )
    else:
        with st.spinner("Checking…"):
            ddg_results = ddg_search(claim_text, max_results=6)
            wiki_text = wiki_summary(claim_text, sentences=5)
            evidence_text = build_evidence_block(ddg_results, wiki_text)
            if not evidence_text.strip():
                evidence_text = "No web evidence could be retrieved."
            try:
                verdict = call_gemini(api_key, claim_text, evidence_text)
            except Exception as exc:
                err = str(exc)
                if "API_KEY_INVALID" in err or "API key" in err:
                    st.error("Invalid Gemini API key. Please check the key in the sidebar.")
                else:
                    st.error(f"Gemini request failed: {err}")
                st.stop()

        st.divider()
        if "FAKE" in verdict:
            st.markdown('<div class="verdict-fake">FAKE</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="verdict-real">REAL</div>', unsafe_allow_html=True)
