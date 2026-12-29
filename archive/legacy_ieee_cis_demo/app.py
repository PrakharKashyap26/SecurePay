"""Small CSV-in / result-out demo UI. Run: streamlit run IEEE-CIS/app.py"""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_securepay import score_dataframe, OUT  # noqa: E402

st.set_page_config(page_title="SecurePay transaction check", page_icon="🔒")
st.title("SecurePay transaction check")
st.caption("College project demo using the IEEE-CIS dataset. No real bank connection.")
st.write("Upload a CSV with one transaction row. Use the IEEE-CIS feature columns. The model will check it and show an estimated risk score.")

if not OUT.exists():
    st.info("Train the model first by running: python IEEE-CIS/train_securepay.py")
    st.stop()

uploaded = st.file_uploader("Choose a transaction CSV", type=["csv"])
if uploaded:
    rows = pd.read_csv(uploaded)
    if rows.empty:
        st.error("The file has no transaction rows.")
    else:
        result = score_dataframe(rows)
        for i, item in result.iterrows():
            st.subheader(f"Transaction {i + 1}")
            pct = float(item["risk_percent"])
            st.metric("Estimated fraud risk", f"{pct:.1f}%")
            st.write(f"Model suggestion: **{item['decision'].replace('_', ' ').title()}**")
            st.progress(min(max(pct / 100, 0.0), 1.0))
            if item["decision"] == "REVIEW":
                st.warning("This transaction has patterns the model associates with fraud. Pause and verify it with your bank through its official app or phone number.")
            else:
                st.info("The model found a lower risk pattern. This does not guarantee the transaction is safe.")
            st.caption("The percentage is a model estimate from anonymized card transaction data. It is not proof that fraud occurred.")
        st.download_button("Download results", result.to_csv(index=False), "securepay_results.csv", "text/csv")
