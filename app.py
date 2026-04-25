"""
Academic City RAG Chatbot - Editorial / Data-Terminal UI

Bloomberg Terminal meets modern newsroom. A research tool.
"""

import streamlit as st
from rag_pipeline import retrieve_chunks, select_context, build_prompt_pipeline, generate_response


# --- PAGE SETUP ---

st.set_page_config(
    page_title="Academic City RAG Chatbot",
    page_icon="🎓",
    layout="wide"
)

# --- EDITORIAL / DATA-TERMINAL DESIGN ---

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@700&display=swap');
    
    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'IBM Plex Sans', sans-serif;
    }
    
    body, .stApp {
        background-color: #f5f3f0;
        color: #1a1a1a;
    }
    
    /* Header - bold condensed */
    h1 {
        font-family: 'IBM Plex Sans Condensed', sans-serif;
        font-weight: 700;
        font-size: 48px;
        letter-spacing: -1px;
        color: #1a1a1a;
        margin: 0;
        line-height: 1;
    }
    
    h2, h3 {
        font-family: 'IBM Plex Sans Condensed', sans-serif;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: #1a1a1a;
        text-transform: uppercase;
        font-size: 14px;
        margin-top: 24px;
        margin-bottom: 12px;
    }
    
    /* Data display - monospaced */
    .data-mono {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 13px;
        line-height: 1.6;
        color: #333;
    }
    
    /* Red accent (Ghana flag) */
    .accent-red {
        color: #CE1126;
    }
    
    .border-top-red {
        border-top: 3px solid #CE1126;
        padding-top: 16px;
    }
    
    /* Input styling - sharp, minimal */
    .stTextInput > div > div > input {
        background-color: #ffffff;
        color: #1a1a1a;
        border: 1px solid #ddd;
        border-radius: 0;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        font-size: 14px;
        padding: 10px 12px;
    }
    
    .stTextInput > div > div > input:focus {
        border: 2px solid #CE1126;
        box-shadow: none;
    }
    
    /* Button - sharp, red accent */
    .stButton > button {
        background-color: #CE1126;
        color: white;
        border: none;
        border-radius: 0;
        font-weight: 600;
        font-size: 13px;
        padding: 10px 16px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        background-color: #a80d1e;
    }
    
    /* Answer card - sharp editorial style */
    .answer-card {
        background-color: #ffffff;
        border-left: 4px solid #CE1126;
        padding: 20px;
        margin: 16px 0;
        border-radius: 0;
    }
    
    .answer-label {
        font-family: 'IBM Plex Sans Condensed', sans-serif;
        font-weight: 700;
        font-size: 12px;
        letter-spacing: 1px;
        color: #CE1126;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    
    .answer-text {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        font-size: 15px;
        line-height: 1.7;
        color: #1a1a1a;
    }
    
    /* Chunk cards - terminal style */
    .chunk-card {
        background-color: #ffffff;
        padding: 16px;
        margin: 12px 0;
        border-left: 2px solid #999;
        border-radius: 0;
    }
    
    .chunk-source {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }
    
    .chunk-text {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        font-size: 14px;
        line-height: 1.6;
        color: #1a1a1a;
        margin-bottom: 8px;
    }
    
    .chunk-score {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        font-weight: 600;
    }
    
    .score-high {
        color: #034611;
    }
    
    .score-medium {
        color: #7d6c01;
    }
    
    .score-low {
        color: #820000;
    }
    
    /* Explanation card */
    .explanation-card {
        background-color: #ffffff;
        padding: 16px;
        border-left: 2px solid #ccc;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        color: #666;
        margin: 16px 0;
    }
    
    /* Divider - sharp line */
    .divider-red {
        border-top: 1px solid #CE1126;
        margin: 24px 0;
    }
    
    /* Example pills - terminal style */
    .example-pill {
        display: inline-block;
        background-color: transparent;
        color: #CE1126;
        padding: 6px 10px;
        border: 1px solid #CE1126;
        margin: 4px;
        cursor: pointer;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        white-space: nowrap;
        border-radius: 0;
    }
    
    .example-pill:hover {
        background-color: #CE1126;
        color: #f5f3f0;
    }
    
    /* Footer - clean terminal */
    .footer-stack {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        color: #999;
    }
    
    .tech-tag {
        display: inline-block;
        background-color: transparent;
        color: #666;
        padding: 4px 8px;
        border: 1px solid #ccc;
        margin: 2px;
        border-radius: 0;
        font-size: 11px;
    }
    </style>
""", unsafe_allow_html=True)


# --- HEADER ---

st.markdown("""
    <h1>ACADEMIC CITY<br><span class='accent-red'>RAG RESEARCH TERMINAL</span></h1>
    <p style='color: #666; font-size: 14px; margin-top: 8px; margin-bottom: 24px;'>
    Ghana election data • Economic indicators • Real-time retrieval
    </p>
""", unsafe_allow_html=True)

st.markdown("<div style='border-top: 2px solid #1a1a1a; margin: 16px 0;'></div>", unsafe_allow_html=True)


# --- INPUT SECTION ---

col1, col2 = st.columns([5, 1])

with col1:
    query = st.text_input(
        label="Query",
        placeholder="Ask about Ghana's economy, elections, fiscal policy...",
        key="query_input",
        label_visibility="collapsed"
    )

with col2:
    submit_button = st.button("SEARCH", use_container_width=True)


# --- EMPTY STATE: EXAMPLE QUERIES ---

if not query or not submit_button:
    st.markdown("""
        <p style='color: #999; font-size: 13px; margin-top: 32px; margin-bottom: 12px; text-align: center;'>
        Popular searches:
        </p>
    """, unsafe_allow_html=True)
    
    examples = [
        "GDP growth rate",
        "2020 election results",
        "Inflation trends",
        "Fiscal policy 2025",
        "Ashanti Region votes"
    ]
    
    st.markdown("""
        <div style='text-align: center; margin: 20px 0;'>
    """ + " ".join([f'<span class="example-pill">{ex}</span>' for ex in examples]) + """
        </div>
    """, unsafe_allow_html=True)


# --- MAIN LOGIC ---

if submit_button and query:
    
    with st.spinner("⟳ Processing..."):
        
        # Step 1: Retrieve chunks
        st.markdown("<h2>📋 RETRIEVED DOCUMENTS</h2>", unsafe_allow_html=True)
        chunks = retrieve_chunks(query, num_results=5)
        
        if chunks:
            for i, chunk in enumerate(chunks, 1):
                score = chunk.score
                if score >= 0.85:
                    score_class = "score-high"
                    status = "HIGH"
                elif score >= 0.70:
                    score_class = "score-medium"
                    status = "MEDIUM"
                else:
                    score_class = "score-low"
                    status = "LOW"
                
                st.markdown(f"""
                    <div class='chunk-card'>
                        <div class='chunk-source'>[ DOC {i} ] {chunk.source}</div>
                        <div class='chunk-text'>{chunk.text}</div>
                        <div class='chunk-score'><span class='{score_class}'>RELEVANCE: {status} ({score:.3f})</span></div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("No relevant documents found.")
        
        
        # Step 2: Select context & generate
        context, selected_chunks = select_context(chunks, max_chunks=3, max_chars=2000)
        prompt = build_prompt_pipeline(context, query, version="v2")
        response = generate_response(query, context, api_key=None)
        
        
        # Step 3: Display answer
        st.markdown("<div class='divider-red'></div>", unsafe_allow_html=True)
        st.markdown("""
            <div class='answer-card'>
                <div class='answer-label'>📊 ANALYSIS</div>
                <div class='answer-text'>
        """ + response.answer + """
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        
        # Step 4: Explanation
        st.markdown("""
            <div class='explanation-card'>
                <strong>SOURCE SUMMARY:</strong> {0} documents retrieved • {1} selected for analysis • {2} tokens processed
            </div>
        """.format(len(chunks), len(selected_chunks), response.tokens_used), unsafe_allow_html=True)
        
        
        # Step 5: Expandables
        st.markdown("<div class='divider-red'></div>", unsafe_allow_html=True)
        
        with st.expander("📑 View Full Prompt", expanded=False):
            st.code(prompt, language="text")
        
        with st.expander("📊 Detailed Scores", expanded=False):
            scores_data = {
                "Doc": [f"#{c.rank}" for c in chunks],
                "Source": [c.source for c in chunks],
                "Score": [f"{c.score:.4f}" for c in chunks]
            }
            st.table(scores_data)


# --- FOOTER ---

st.markdown("<div style='border-top: 2px solid #1a1a1a; margin-top: 40px; padding-top: 20px;'></div>", unsafe_allow_html=True)
st.markdown("""
    <div style='text-align: center; color: #999; font-size: 12px;'>
        <p style='margin: 0; font-family: IBM Plex Sans Condensed, sans-serif; font-weight: 700; letter-spacing: 1px;'>ACADEMIC CITY</p>
        <div class='footer-stack' style='margin-top: 8px;'>
            <span class='tech-tag'>FAISS</span>
            <span class='tech-tag'>TF-IDF</span>
            <span class='tech-tag'>RAG</span>
            <span class='tech-tag'>RETRIEVAL</span>
            <span class='tech-tag'>PYTHON</span>
        </div>
    </div>
""", unsafe_allow_html=True)
