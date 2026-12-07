import streamlit as st

from frontend.components.container import get_cached_container

container = get_cached_container()

st.title("Glassbox RAG")
st.success("Backend connected")
st.write(f"Data directory: `{container.settings.data_dir}`")
