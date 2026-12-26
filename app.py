import pandas as pd
import streamlit as st

from main import HERE, analyze, load_corpus, summarize, resolve_data_file

st.title("HumanitarianAid AI")


@st.cache_data
def corpus():
    return load_corpus()


@st.cache_data
def summary():
    texts = pd.read_csv(resolve_data_file("test.csv"), low_memory=False)["message"].fillna("").tolist()
    return summarize(texts)


report = st.text_area("Report (in English)")
if st.button("Analyze"):
    if not report.strip():
        st.warning("The report is empty.")
    else:
        result = analyze(report, corpus())
        st.subheader("Predicted categories")
        cats = result["categories"]
        st.write("Model not added yet" if cats is None else ", ".join(cats) or "None")
        st.subheader("Entities")
        for key, values in result["entities"].items():
            st.write(f"**{key.title()}:** {', '.join(values) or 'none'}")
        st.subheader("Similar reports")
        if result["similar"]:
            st.dataframe(pd.DataFrame(result["similar"]), hide_index=True)
        else:
            st.write("No similar reports found")

if st.checkbox("Show summary of test reports"):
    data = summary()
    for key, title in (("locations", "Frequent locations"), ("categories", "Frequent categories")):
        st.subheader(title)
        if data[key]:
            st.dataframe(pd.DataFrame(data[key], columns=["name", "count"]), hide_index=True)
        else:
            st.write("Not available yet")
