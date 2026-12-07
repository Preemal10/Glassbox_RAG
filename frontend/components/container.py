import streamlit as st

from db.container import Container, get_container


@st.cache_resource
def get_cached_container() -> Container:
    return get_container()
