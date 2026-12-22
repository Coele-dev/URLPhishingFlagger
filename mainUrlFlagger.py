import math
import re
from collections import Counter
from urllib.parse import urlsplit

import joblib
import pandas as pd
import streamlit as st

# Page configuration
st.set_page_config(page_title="Domain-Level Phishing Flagger", layout="wide")

#  1. LOAD SAVED MODEL, FEATURE LIST & THRESHOLDS 
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.pkl')
    model.set_params(device="cpu")
    features = joblib.load('features.pkl')
    thresholds = joblib.load('thresholds.pkl')
    return model, features, thresholds

try:
    model, features, thresholds = load_artifacts()
except FileNotFoundError:
    st.error("Missing .pkl files. Make sure model.pkl, features.pkl, and thresholds.pkl "
             "are in the same folder as mainUrlFlagger.py.")
    st.stop()

SUSPICIOUS = thresholds['suspicious']
DANGER = thresholds['danger']
PHISH_IDX = list(model.classes_).index(0)   # label 0 = Phishing, 1 = Legitimate

SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
              "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc", "rb.gy", "t.ly"}


#  2. DOMAIN FEATURE EXTRACTOR (must match the training notebook exactly) 
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu"}

def hostname_of(url):
    u = str(url).strip()
    if "://" not in u:
        u = "http://" + u
    try:
        h = urlsplit(u).hostname or ""      # drops scheme, port, user@, path, query, fragment
    except ValueError:
        h = re.split(r"[/?#]", re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u))[0]
        h = h.split("@")[-1].split(":")[0]
    return re.sub(r"^www\d*\.", "", h.lower().rstrip("."))


def shannon_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_features_from_url(url: str) -> dict:
    host = hostname_of(url)
    n = max(len(host), 1)

    letters = sum(c.isalpha() for c in host)
    digits = sum(c.isdigit() for c in host)
    equals = host.count("=")
    qmarks = host.count("?")
    amps = host.count("&")
    other = n - letters - digits - equals - qmarks - amps
    obf = len(re.findall(r"%[0-9a-fA-F]{2}|&#", host))
    is_ip = bool(re.fullmatch(r"[\d.]+", host)) or ":" in host
    tld = host.rsplit(".", 1)[-1]
    max_digit_run = max((len(m.group(0)) for m in re.finditer(r"\d+", host)), default=0)

    feats = {
        "DomainLength": len(host),
        "IsDomainIP": int(is_ip),
        "TLDLength": len(tld),
        "HasObfuscation": int(obf > 0),
        "NoOfObfuscatedChar": obf,
        "ObfuscationRatio": obf / n,
        "LetterRatioInURL": letters / n,
        "DegitRatioInURL": digits / n,
        "NoOfEqualsInURL": equals,
        "NoOfQMarkInURL": qmarks,
        "NoOfAmpersandInURL": amps,
        "SpacialCharRatioInURL": (equals + qmarks + amps + other) / n,
        "DomainEntropy": shannon_entropy(host),
        "HyphenCount": host.count("-"),
        "MaxDigitRun": max_digit_run,
    }
    # TLD flags are rebuilt from the column names saved in features.pkl
    for f in features:
        if f.startswith("tld_"):
            feats[f] = int(tld == f[4:])
    return feats


def to_model_input(urls):
    rows = [extract_features_from_url(u) for u in urls]
    return pd.DataFrame(rows).reindex(columns=features, fill_value=0)


def phishing_risk(X):
    return model.predict_proba(X)[:, PHISH_IDX]


def verdict_for(p):
    if p >= DANGER:
        return "Likely phishing"
    if p >= SUSPICIOUS:
        return "Suspicious"
    return "No red flags"


#  3. STYLING HELPER FOR VERDICT COLUMN 
def color_verdict(val):
    if val == 'No red flags':
        return 'background-color: #d4edda; color: #155724; font-weight: bold;'
    elif val == 'Suspicious':
        return 'background-color: #fff3cd; color: #856404; font-weight: bold;'
    elif val == 'Likely phishing':
        return 'background-color: #f8d7da; color: #721c24; font-weight: bold;'
    return ''


def banner(color, text_color, message):
    st.markdown(
        f"""
        <div style="background-color: {color}; color: {text_color}; padding: 15px; border-radius: 8px; font-size: 18px; font-weight: bold;">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )


#  4. STREAMLIT UI 
st.title("Domain-Level URL Phishing Flagger")
st.write("Domain-level phishing detection using lexical analysis. URL paths and query parameters are "
         "stripped to evaluate the root domain.")

tab1, tab2 = st.tabs(["Single URL Checker", "Batch CSV Scanner"])

#  TAB 1: SINGLE URL 
with tab1:
    url_input = st.text_input("Enter a URL to check:", placeholder="https://example.com/login")

    if st.button("Check URL", type="primary"):
        host = hostname_of(url_input) if url_input.strip() else ""
        if not host:
            st.warning("Please enter a valid link first.")
        else:
            st.caption(f"Evaluated Domain: `{host}`")

            input_df = to_model_input([url_input])
            p = float(phishing_risk(input_df)[0])
            verdict = verdict_for(p)

            if verdict == "Likely phishing":
                banner("#dc3545", "white",
                       f"Likely Phishing &nbsp;|&nbsp; Risk Score: {p * 100:.1f}%<br>"
                       "This link looks like a scam. Do not open it.")
            elif verdict == "Suspicious":
                banner("#ffc107", "#212529",
                       f"Suspicious &nbsp;|&nbsp; Risk Score: {p * 100:.1f}%<br>"
                       "We couldn't confirm this link is safe. Check with someone you trust before clicking.")
            else:
                banner("#28a745", "white",
                       f"No Red Flags Found &nbsp;|&nbsp; Risk Score: {p * 100:.1f}%<br>"
                       "The website name doesn't look suspicious, but this check can't catch everything.")

            if host in SHORTENERS:
                st.warning("This is a shortened link. It hides where it really goes, so the result above "
                           "says nothing about the final website. Do not trust it.")

            st.caption("This tool only checks the website name, not the page or the rest of the link. "
                       "Never enter passwords or card numbers from a link you didn't expect.")

            with st.expander("View Extracted Lexical Features"):
                st.dataframe(input_df, width="stretch")

#  TAB 2: BATCH CSV 
with tab2:
    uploaded_file = st.file_uploader("Upload a CSV file containing URLs", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        # Basic cleaning: strip whitespace from headers and drop completely empty rows
        df.columns = df.columns.str.strip()
        df = df.dropna(how='all').reset_index(drop=True)

        st.write(f"Loaded **{len(df)}** rows.")

        # Try to auto-detect a URL column, or let the user pick one
        possible_url_cols = [c for c in df.columns if any(k in c.lower() for k in ['url', 'link', 'site', 'domain'])]
        default_idx = df.columns.get_loc(possible_url_cols[0]) if possible_url_cols else 0
        url_col = st.selectbox("Select the column containing the URLs:", df.columns, index=default_idx)

        if st.button("Scan CSV", type="primary"):
            # Clean missing URLs and anything with no readable domain
            display_df = df.dropna(subset=[url_col]).copy().reset_index(drop=True)
            hosts = display_df[url_col].map(hostname_of)
            valid = hosts.str.len() > 0
            skipped = int((~valid).sum())
            display_df, hosts = display_df[valid].reset_index(drop=True), hosts[valid].reset_index(drop=True)

            if display_df.empty:
                st.warning("No readable URLs were found in that column.")
            else:
                X_batch = to_model_input(display_df[url_col])
                risk = phishing_risk(X_batch)

                display_df.insert(0, 'Verdict', [verdict_for(p) for p in risk])
                display_df.insert(1, 'Risk Score %', (risk * 100).round(1))
                display_df.insert(2, 'Evaluated Domain', hosts)

                # Summary counts
                counts = display_df['Verdict'].value_counts()
                col1, col2, col3 = st.columns(3)
                col1.metric("No Red Flags", int(counts.get('No red flags', 0)))
                col2.metric("Suspicious", int(counts.get('Suspicious', 0)))
                col3.metric("Likely Phishing", int(counts.get('Likely phishing', 0)))
                if skipped:
                    st.caption(f"{skipped} row(s) skipped because no domain could be read.")

                # Display color-coded table
                styled_df = display_df.style.map(color_verdict, subset=['Verdict'])
                st.dataframe(styled_df, width="stretch")

                # Download button for results
                csv_output = display_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Results CSV",
                    data=csv_output,
                    file_name="phishing_scan_results.csv",
                    mime="text/csv"
                )