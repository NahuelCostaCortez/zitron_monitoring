import streamlit as st

st.set_page_config(page_title="Monitorización ZITRON", layout="wide")

gemelos_page = st.Page("streamlit_gemelos.py", title="GEMELOS")
mediciones_page = st.Page("streamlit_mediciones.py", title="MEDICIONES")

pg = st.navigation([gemelos_page, mediciones_page])
pg.run()