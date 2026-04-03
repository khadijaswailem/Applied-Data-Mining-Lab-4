import streamlit as st
from app import zero_shot, few_shot, cot

st.set_page_config(page_title="AI Meeting Notes Analyzer", page_icon="", layout="wide")

st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 2rem;
    }
    .column-header {
        text-align: center;
        padding: 0.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .zero-shot { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; }
    .few-shot { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); color: white; }
    .cot { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); color: white; }
    .result-box {
        background-color: #f8f9fa;
        border-radius: 0.5rem;
        padding: 1rem;
        min-height: 200px;
    }
    .divider {
        margin: 1rem 0;
        border-top: 2px dashed #dee2e6;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header"><h1> AI Meeting Notes Analyzer</h1></div>', unsafe_allow_html=True)

notes = st.text_area(
    "Paste your meeting notes below:",
    height=200,
    placeholder="Enter meeting notes here..."
)

col_button = st.columns([1, 2, 1])
with col_button[1]:
    analyze_button = st.button("Analyze Meeting", type="primary", use_container_width=True)

if analyze_button:
    if not notes.strip():
        st.warning("Please enter meeting notes to analyze.")
    else:
        with st.spinner("Analyzing with all three methods..."):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="column-header zero-shot"><h3> Zero-Shot</h3></div>', unsafe_allow_html=True)
                with st.container():
                    result = zero_shot(notes)
                    st.markdown('<div class="result-box">' + result.replace('\n', '<br>') + '</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="column-header few-shot"><h3> Few-Shot</h3></div>', unsafe_allow_html=True)
                with st.container():
                    result = few_shot(notes)
                    st.markdown('<div class="result-box">' + result.replace('\n', '<br>') + '</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="column-header cot"><h3> Chain-of-Thought</h3></div>', unsafe_allow_html=True)
                with st.container():
                    result = cot(notes)
                    st.markdown('<div class="result-box">' + result.replace('\n', '<br>') + '</div>', unsafe_allow_html=True)
