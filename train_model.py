"""
train_model.py
--------------
Generates a starter labeled dataset, trains a TF-IDF + Logistic Regression
fake-news classifier, prints accuracy, and saves the model artifacts.
"""

import re
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# ---------------------------------------------------------------------------
# 1.  Starter dataset (40 examples: 20 real, 20 fake)
# ---------------------------------------------------------------------------
REAL_SAMPLES = [
    "Federal Reserve raises interest rates by 0.25% amid inflation concerns",
    "NASA's James Webb Space Telescope captures earliest galaxies ever observed",
    "WHO reports decline in global measles vaccination rates following pandemic disruptions",
    "Scientists develop new battery technology that could double electric vehicle range",
    "United Nations Security Council holds emergency session on regional conflict",
    "Stock markets close lower as investors await key inflation data",
    "Study finds Mediterranean diet linked to lower risk of heart disease",
    "Major earthquake strikes coastal region, rescue teams deployed",
    "Congress passes bipartisan infrastructure bill worth $1.2 trillion",
    "Tech giant reports record quarterly earnings driven by cloud services growth",
    "Climate scientists warn of accelerating Arctic ice melt in new IPCC report",
    "Court rules in favour of privacy protections in landmark surveillance case",
    "Global oil prices rise following OPEC production cut announcement",
    "New COVID-19 variant detected, health officials monitoring spread",
    "Unemployment rate falls to lowest level in two decades, Labour Department says",
    "Astronomers confirm detection of water vapour on distant exoplanet",
    "European Union reaches deal on stricter AI regulations",
    "Central bank intervenes to stabilise currency after sharp decline",
    "Researchers discover antibiotic compound effective against drug-resistant bacteria",
    "City council approves new zoning laws to increase affordable housing supply",
]

FAKE_SAMPLES = [
    "SHOCKING: Government secretly adding mind-control chemicals to tap water, whistleblower reveals",
    "You won't BELIEVE what doctors are hiding about this miracle cancer cure they don't want you to know",
    "BOMBSHELL: Celebrity faked their own death to escape globalist elite shadow government",
    "5G towers proven to cause permanent DNA damage — mainstream media SILENT",
    "Exclusive: Hillary Clinton arrested at airport, media blackout keeping story suppressed",
    "URGENT: Bill Gates microchip found inside COVID vaccine by brave patriot scientists",
    "Shocking truth: The moon landing was filmed in a Hollywood studio, new evidence proves it",
    "Deep state plot exposed: Lizard people confirmed in leaked documents from Pentagon",
    "Big Pharma FURIOUS as this common kitchen spice cures diabetes in just 48 hours",
    "SHARE BEFORE DELETED: Proof that chemtrails contain toxic nano-bots controlling the population",
    "Breaking: Alien spacecraft crashed in New Mexico — survivors taken to Area 51 last night",
    "Doctors STUNNED as man cures stage 4 cancer by drinking bleach mixed with lemon",
    "GLOBALIST AGENDA: UN troops spotted training in Montana to confiscate American guns",
    "Exposed: Every major election in the past 50 years was rigged by a single shadowy banker",
    "Secret study PROVES fluoride in water lowers IQ by 30 points — government cover-up EXPOSED",
    "This one weird trick will eliminate your mortgage — banks are TERRIFIED and trying to ban it",
    "PROPHECY FULFILLED: Blood moon signals end of times, rapture imminent say evangelical leaders",
    "THEY DON'T WANT YOU TO SEE THIS: Eating raw onions every day makes you immune to any virus",
    "Whistle-blower nurse confirms hospitals killing patients for insurance money with fake diagnoses",
    "ALERT: George Soros funding secret army of illegal immigrants to overthrow the US government",
]

data = (
    [{"text": t, "label": "real"} for t in REAL_SAMPLES]
    + [{"text": t, "label": "fake"} for t in FAKE_SAMPLES]
)

df = pd.DataFrame(data)
df.to_csv("news_dataset.csv", index=False)
print(f"Dataset saved -> news_dataset.csv  ({len(df)} rows)")

# ---------------------------------------------------------------------------
# 2.  Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)   # keep only letters + spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean"] = df["text"].apply(clean_text)

# ---------------------------------------------------------------------------
# 3.  Train / test split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=11, stratify=df["label"]
)

# ---------------------------------------------------------------------------
# 4.  TF-IDF vectoriser
# ---------------------------------------------------------------------------
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=5000,
    sublinear_tf=True,
    stop_words="english",
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

# ---------------------------------------------------------------------------
# 5.  Logistic Regression
# ---------------------------------------------------------------------------
model = LogisticRegression(max_iter=1000, C=1.0, random_state=11)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc * 100:.1f}%")

# ---------------------------------------------------------------------------
# 6.  Save artefacts
# ---------------------------------------------------------------------------
joblib.dump(model,      "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Model saved  -> model.pkl")
print("Vectoriser   -> vectorizer.pkl")
