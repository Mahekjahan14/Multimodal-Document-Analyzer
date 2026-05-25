from dotenv import load_dotenv
import os

# Load environmental configurations at the very top for LangChain & LangSmith tracing compatibility
load_dotenv()

import streamlit as st
import pandas as pd
from PIL import Image
import pdfplumber
import plotly.express as px
from collections import Counter
import io
import re
import hashlib
import json
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

# Page Configuration
st.set_page_config(
    page_title="Multimodal Document Analyzer AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Premium Glassmorphic Dark UI)
st.markdown(
    '''
    <style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    * {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 50% 0%, #1e1b4b 0%, #0f172a 50%, #020617 100%);
        color: #f8fafc;
    }

    /* Style titles & headers */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #f8fafc 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }

    .app-title {
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 50%, #4f46e5 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        text-align: center;
        margin-bottom: 0.2rem;
        padding-top: 1rem;
    }

    .app-subtitle {
        text-align: center;
        color: #94a3b8 !important;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }

    /* Glassmorphic Container Blocks */
    .glass-card {
        background: rgba(15, 23, 42, 0.45);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 24px;
        box-shadow: 0 10px 35px -10px rgba(0, 0, 0, 0.6);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 20px;
    }

    .glass-card:hover {
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 15px 35px -5px rgba(99, 102, 241, 0.12);
        transform: translateY(-2px);
    }

    /* Metric Grid dashboard */
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 20px;
    }

    @media (max-width: 768px) {
        .metric-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }

    .metric-card {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        background: rgba(99, 102, 241, 0.04);
        border-color: rgba(99, 102, 241, 0.25);
    }

    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }

    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    /* Sidebar custom styling */
    section[data-testid="stSidebar"] {
        background-color: #090d16 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Streamlit tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.4);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 10px;
        color: #94a3b8 !important;
        font-weight: 600;
        border: none;
        padding: 0 20px;
        transition: all 0.2s ease;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #ffffff !important;
        background-color: rgba(255, 255, 255, 0.03);
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%) !important;
        color: #c7d2fe !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 12px !important;
        padding: 10px 20px !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.25) !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        width: 100%;
    }

    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px 0 rgba(99, 102, 241, 0.35) !important;
        border-color: rgba(255,255,255,0.15) !important;
    }

    /* File Uploader Custom design */
    .stFileUploader {
        border: 2px dashed rgba(99, 102, 241, 0.25) !important;
        border-radius: 18px !important;
        background: rgba(15, 23, 42, 0.3) !important;
        padding: 16px !important;
        transition: all 0.3s ease;
    }

    .stFileUploader:hover {
        border-color: rgba(99, 102, 241, 0.5) !important;
        background: rgba(15, 23, 42, 0.45) !important;
    }

    /* Inputs, select boxes, dropdowns, and text areas overrides */
    input, 
    textarea, 
    select,
    div[data-baseweb="input"], 
    div[data-baseweb="textarea"], 
    div[data-baseweb="select"],
    div[data-testid="stDateInput"],
    div[data-testid="stChatInput"],
    .stTextInput div, 
    .stTextArea div, 
    .stSelectbox div,
    div.stDateInput div,
    .stChatInput div {
        background-color: #0f172a !important;
        background: #0f172a !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border-radius: 12px !important;
    }

    /* Target borders on input wrappers */
    div[data-baseweb="input"], 
    div[data-baseweb="textarea"], 
    div[data-baseweb="select"],
    div[data-testid="stDateInput"],
    .stTextInput>div, 
    .stTextArea>div, 
    .stSelectbox>div {
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
    }

    div[data-baseweb="input"]:focus-within, 
    div[data-baseweb="textarea"]:focus-within,
    div[data-baseweb="select"]:focus-within,
    div[data-testid="stDateInput"]:focus-within,
    .stTextInput div:focus-within,
    .stTextArea div:focus-within,
    .stSelectbox div:focus-within {
        border-color: rgba(99, 102, 241, 0.8) !important;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.4) !important;
    }

    /* Placeholders color */
    input::placeholder, textarea::placeholder {
        color: #94a3b8 !important;
        -webkit-text-fill-color: #94a3b8 !important;
    }

    /* Target select box selected value text */
    div[data-baseweb="select"] [data-testid="stSelectboxSelectedValue"],
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    /* Dropdown list popup styling */
    div[role="listbox"], ul[role="listbox"], [data-baseweb="popover"], [data-baseweb="menu"] {
        background-color: #0f172a !important;
        color: #ffffff !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
        border-radius: 12px !important;
    }

    div[role="option"], li[role="option"], [role="menuitem"] {
        background-color: #0f172a !important;
        color: #ffffff !important;
    }

    div[role="option"]:hover, 
    li[role="option"]:hover,
    [role="menuitem"]:hover,
    div[role="option"][aria-selected="true"],
    li[role="option"][aria-selected="true"] {
        background-color: #4f46e5 !important;
        color: #ffffff !important;
    }

    /* Success/Info Banners custom rounded corners */
    div[data-testid="stNotification"] {
        border-radius: 12px !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
    }

    /* Custom chat bubbles */
    div[data-testid="stChatMessage"] {
        background-color: rgba(15, 23, 42, 0.35) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 16px !important;
        padding: 12px !important;
        margin-bottom: 8px;
    }
    
    div[data-testid="stChatMessageUser"] {
        background-color: rgba(99, 102, 241, 0.1) !important;
        border: 1px solid rgba(99, 102, 241, 0.2) !important;
    }
    </style>
    ''',
    unsafe_allow_html=True
)

# Header
st.markdown('<div class="app-title">📄 Multimodal Document Analyzer AI</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Upload PDFs, TXT files, or Images and get intelligent AI insights instantly.</div>', unsafe_allow_html=True)

# ----------------- Helper Functions -----------------

def clean_text(text):
    """Clean extracted text while perfectly preserving line structure and paragraphs."""
    if not text:
        return ""
    # Standardize newlines
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Split text into lines, trim each line of excessive spaces
    cleaned_lines = []
    for line in text.split('\n'):
        cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_lines.append(cleaned_line)
        
    result = "\n".join(cleaned_lines)
    # Cap excessive blank lines to at most a double newline (standard paragraph separation)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()

def extract_keywords(text, top_n=10):
    """Extract most relevant words excluding typical English stopwords."""
    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    
    stop_words = {
        "this","that","with","from","have","there","their",
        "about","would","could","should","which","when",
        "your","into","while","where","been","them","they",
        "were","what","some","these","other","than","then"
    }
    
    filtered = [w for w in words if w not in stop_words]
    counter = Counter(filtered)
    return counter.most_common(top_n)

def get_file_hash(file_bytes):
    """Generate MD5 hash of file to handle state caching."""
    return hashlib.md5(file_bytes).hexdigest()

# ----------------- Sidebar Setup -----------------

with st.sidebar:
    st.markdown("### 🔑 AI Settings")
    st.markdown("Unlock state-of-the-art vision OCR, summarization, and interactive document chat.")
    
    # Load defaults from env (syncing LangChain / LangSmith setups)
    env_api_key = os.environ.get("GOOGLE_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_api_key,
        type="password",
        help="Get an API key from Google AI Studio. Leave empty to use local offline parsers."
    )
    
    # API key resolution
    api_key = api_key_input.strip() if api_key_input else None
    
    selected_model = st.selectbox(
        "AI Model",
        options=["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0,
        help="gemini-2.5-flash is highly recommended for speed and outstanding multimodal capabilities."
    )
    
    st.markdown("---")
    
    # Initialize LangChain model if API key is provided
    llm = None
    if api_key:
        # Sync environment variables so that both the Gemini SDK and LangChain automatically locate it
        os.environ["GOOGLE_API_KEY"] = api_key
        os.environ["GEMINI_API_KEY"] = api_key
        try:
            llm = ChatGoogleGenerativeAI(
                model=selected_model,
                temperature=0.3,
                google_api_key=api_key
            )
        except Exception as e:
            st.warning(f"Could not load LangChain Gemini model: {str(e)}")

    if api_key:
        st.success("🟢 Advanced AI & Tracing Unlocked")
        st.markdown(
            """
            **Features Enabled:**
            * 📸 LangChain Gemini Chat Model
            * 🔍 LangSmith Observability Active
            * 📸 Pixel-Perfect Image OCR
            * 📖 Scanned PDF Deep Extraction
            * 🧠 True AI Summary & Insights
            * 💬 Live Chat with Document
            """
        )
    else:
        st.warning("⚠️ Standard Local Mode")
        st.markdown(
            """
            **Features Enabled:**
            * 📄 PDF Selectable Text Extraction
            * 📜 TXT Reading & Statistics
            
            *💡 Tip: Input a Gemini API key to enable OCR for Images and interactive Document Q&A Chat!*
            """
        )
    
    st.markdown("---")
    st.markdown("<div style='text-align: center; color: #64748b; font-size: 0.8rem;'>Multimodal Document Analyzer v3.0</div>", unsafe_allow_html=True)

# ----------------- File Processing -----------------

st.markdown('<div class="glass-card">', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload Document",
    type=["pdf", "txt", "png", "jpg", "jpeg"]
)
st.markdown('</div>', unsafe_allow_html=True)

if uploaded:
    file_bytes = uploaded.read()
    file_hash = get_file_hash(file_bytes)
    file_type = uploaded.type
    
    # State reset logic when a new file is uploaded
    if "current_file_hash" not in st.session_state or st.session_state.current_file_hash != file_hash:
        st.session_state.current_file_hash = file_hash
        st.session_state.extracted_text = None
        st.session_state.ai_insights = None
        st.session_state.chat_history = []
        
    extracted_text = st.session_state.get("extracted_text")
    
    # Perform extraction if not cached
    if not extracted_text:
        with st.spinner("Extracting content... Please wait."):
            if "image" in file_type:
                # Process image
                image = Image.open(io.BytesIO(file_bytes))
                
                # Display preview in a separate card above
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.subheader("🖼️ Image Preview")
                st.image(image, use_container_width=True, caption=uploaded.name)
                st.markdown('</div>', unsafe_allow_html=True)
                
                if api_key:
                    try:
                        genai.configure(api_key=api_key)
                        model = genai.GenerativeModel(selected_model)
                        prompt = "Perform accurate pixel-perfect OCR on this image and extract all readable text. Maintain paragraphs, lists, structures, and headings. If there is no text, briefly describe the image content."
                        response = model.generate_content([image, prompt])
                        extracted_text = clean_text(response.text)
                    except Exception as e:
                        st.error(f"Failed calling Gemini API for OCR: {str(e)}")
                        extracted_text = "Image OCR parsing failed. Please verify your Gemini API key."
                else:
                    extracted_text = "⚠️ Gemini API Key Required for Image OCR.\n\nPlease enter a Gemini API Key in the sidebar to perform real-time pixel-perfect OCR and extract text from images!"
                    
            elif file_type == "application/pdf":
                # PDF parsing
                local_pdf_text = ""
                try:
                    pdf_bytes = io.BytesIO(file_bytes)
                    with pdfplumber.open(pdf_bytes) as pdf:
                        pages = []
                        for page in pdf.pages:
                            text = page.extract_text()
                            if text:
                                pages.append(text)
                        local_pdf_text = "\n".join(pages).strip()
                except Exception as e:
                    local_pdf_text = ""
                    st.warning(f"Local PDF extractor encountered issues: {str(e)}")
                
                # If PDF text is empty (scanned PDF) or API key is available, leverage Gemini
                if not local_pdf_text:
                    if api_key:
                        try:
                            genai.configure(api_key=api_key)
                            model = genai.GenerativeModel(selected_model)
                            response = model.generate_content([
                                {
                                    'mime_type': 'application/pdf',
                                    'data': file_bytes
                                },
                                "Extract all text from this scanned PDF document. Perform high-quality OCR. Maintain headings, bullet points, paragraphs, and list layout."
                            ])
                            extracted_text = clean_text(response.text)
                        except Exception as e:
                            st.error(f"Failed calling Gemini API for scanned PDF: {str(e)}")
                            extracted_text = "PDF appears to be scanned or empty, and AI OCR failed. Please check your API key."
                    else:
                        extracted_text = "⚠️ Gemini API Key Required for Scanned PDFs.\n\nThis PDF has no selectable text (scanned PDF). Please enter a Gemini API key in the sidebar to analyze scanned pages with Gemini's high-fidelity Vision OCR."
                else:
                    if llm:
                        try:
                            # Use LangChain to clean the extracted PDF text (Logs trace to LangSmith)
                            response = llm.invoke(
                                f"Please clean up, format, and structure the following extracted text from a PDF. Correct any hyphenation, spacing issues, or formatting glitches. Keep every word exactly as it is, just make it beautiful and readable:\n\n{local_pdf_text}"
                            )
                            extracted_text = clean_text(response.content)
                        except Exception:
                            # Fallback to local text if LangChain cleaning fails
                            extracted_text = clean_text(local_pdf_text)
                    else:
                        extracted_text = clean_text(local_pdf_text)
            else:
                # Text files
                raw_text = file_bytes.decode("utf-8", errors="ignore")
                extracted_text = clean_text(raw_text)
                
            st.session_state.extracted_text = extracted_text
            
    # Check if the extracted text contains the API warning message
    has_warning = "⚠️ Gemini API Key Required" in extracted_text
    
    # ----------------- Render Main Tabs -----------------
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📜 Extracted Text & Chat",
        "📊 Dynamic Analytics",
        "🧠 Smart AI Insights",
        "📥 Professional Export"
    ])
    
    with tab1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📜 Document Extracted Content")
        
        # Display Text
        st.text_area(
            "Extracted Text",
            extracted_text,
            height=300,
            disabled=has_warning,
            help="Displays the plain text extracted from the document."
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Chat Interface
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("💬 Interactive Q&A Chat")
        
        if api_key and not has_warning:
            st.caption("Ask questions, extract specifics, or translate sections using Gemini AI.")
            
            # Display chat logs
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
            
            # Chat input
            if user_query := st.chat_input("Ask a question about this document...", key="document_chat_input"):
                # Render user message
                with st.chat_message("user"):
                    st.markdown(user_query)
                st.session_state.chat_history.append({"role": "user", "content": user_query})
                
                # Generate answer
                with st.chat_message("assistant"):
                    with st.spinner("AI is thinking..."):
                        try:
                            # Use LangChain LLM for Q&A Chat (Logs trace to LangSmith)
                            prompt = f"""You are a professional document analysis assistant. 
                            
Here is the text extracted from the user's uploaded document:
--- START OF DOCUMENT ---
{extracted_text}
--- END OF DOCUMENT ---

User Question: {user_query}

Provide a well-structured, precise, and contextual answer based on the document's content. If the answer cannot be found in the document, mention that clearly, but provide any helpful general context."""
                            
                            if llm:
                                response = llm.invoke(prompt)
                                ans = response.content
                            else:
                                # Fallback to genai if LangChain initialization failed
                                genai.configure(api_key=api_key)
                                model = genai.GenerativeModel(selected_model)
                                response = model.generate_content(prompt)
                                ans = response.text
                                
                            st.markdown(ans)
                            st.session_state.chat_history.append({"role": "assistant", "content": ans})
                        except Exception as e:
                            st.error(f"Chat error: {str(e)}")
        else:
            if has_warning:
                st.info("🔒 Chat disabled. Please upload a valid document or add a Gemini API Key to enable OCR text extraction.")
            else:
                st.info("🔒 Enter a Gemini API Key in the sidebar to unlock interactive Chat with your document!")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📊 Document Statistics")
        
        if has_warning:
            total_chars = 0
            total_words = 0
            total_lines = 0
            total_paragraphs = 0
        else:
            total_chars = len(extracted_text)
            total_words = len(extracted_text.split())
            total_lines = len(extracted_text.splitlines())
            total_paragraphs = len([p for p in extracted_text.split('\n\n') if p.strip()])
            
        # Metric Cards Layout
        st.markdown(
            f'''
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value">{total_chars:,}</div>
                    <div class="metric-label">Characters</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_words:,}</div>
                    <div class="metric-label">Words</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_lines:,}</div>
                    <div class="metric-label">Lines</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{total_paragraphs:,}</div>
                    <div class="metric-label">Paragraphs</div>
                </div>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
        # Word Frequency analysis
        if not has_warning and extracted_text.strip():
            keywords = extract_keywords(extracted_text, 12)
            if keywords:
                df = pd.DataFrame(keywords, columns=["Keyword", "Frequency"])
                
                c1, c2 = st.columns([3, 2])
                
                with c1:
                    fig = px.bar(
                        df,
                        x="Keyword",
                        y="Frequency",
                        color="Frequency",
                        color_continuous_scale="Viridis",
                        labels={"Frequency": "Occurrences"},
                        title="📈 Top Keyword Frequency"
                    )
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#f8fafc",
                        title_font_size=18,
                        xaxis=dict(showgrid=False, linecolor="rgba(255,255,255,0.15)"),
                        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", linecolor="rgba(255,255,255,0.15)"),
                        coloraxis_showscale=False,
                        margin=dict(l=30, r=20, t=50, b=30),
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                with c2:
                    st.markdown("<br><br>", unsafe_allow_html=True)
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True
                    )
            else:
                st.info("Insufficient text data to compute keyword statistics.")
        else:
            st.info("No analytics available. Please provide text inputs or unlock OCR.")
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab3:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🧠 Smart AI Insights")
        
        if has_warning:
            st.info("Please resolve the API warning to compute AI insights.")
        elif api_key:
            # AI Insight Cache Logic
            if "ai_insights" not in st.session_state or st.session_state.get("insights_doc_hash") != file_hash:
                with st.spinner("AI is reading and compiling insights..."):
                    try:
                        prompt = f"""Conduct a deep analysis on the following document text and output a rich summary structured with beautiful headers and icons. Include:
1. 💡 **Executive Summary**: 2-3 sentence strategic summary.
2. 🎭 **Tone & Style**: The writing style (formal, technical, administrative, etc.) and overall emotional sentiment.
3. 🎯 **Key Core Concepts**: Bulleted list of key themes, topics or takeaways.
4. 🚀 **Actionability & Recommendations**: Practical next steps based on the text.

Below is the document content:
---
{extracted_text}
---
Ensure the formatting is flawless, concise, and professional."""
                        
                        # Use LangChain LLM for smart insights (Logs trace to LangSmith)
                        if llm:
                            response = llm.invoke(prompt)
                            st.session_state.ai_insights = response.content
                        else:
                            # Fallback to genai if LangChain initialization failed
                            genai.configure(api_key=api_key)
                            model = genai.GenerativeModel(selected_model)
                            response = model.generate_content(prompt)
                            st.session_state.ai_insights = response.text
                            
                        st.session_state.insights_doc_hash = file_hash
                    except Exception as e:
                        st.error(f"Failed generating AI Insights: {str(e)}")
                        st.session_state.ai_insights = "Failed to run insights. Please check API Key status."
            
            st.markdown(st.session_state.ai_insights)
            
        else:
            # Standalone Local Analytics Fallback
            st.warning("⚠️ Enter a Gemini API Key in the sidebar to unlock executive summaries, sentiment profiling, and action items.")
            
            # Simple offline metrics
            st.markdown("### 📊 Local Heuristic Insights")
            
            read_speed_wpm = 200
            read_time_mins = max(1, round(total_words / read_speed_wpm))
            
            if total_words < 60:
                complexity = "Very Short / Snippet"
                readability = "High (Quick Read)"
            elif total_words < 250:
                complexity = "Medium / Short Form"
                readability = "Moderate"
            else:
                complexity = "Large / Long Form"
                readability = "Complex / Informative"
                
            c1, c2 = st.columns(2)
            c1.info(f"⏳ Estimated Read Time: **~{read_time_mins} Minute(s)**")
            c2.success(f"📌 Estimated Structure: **{complexity}**")
            
            st.markdown(
                f"""
                ---
                #### ✨ Unique Features Available (Unlocked with Gemini Key):
                *   **AI Smart Summary**: Professional-grade condensed synopsis.
                *   **Key Action Items**: Automatically flags tasks and recommendations.
                *   **Interactive QA**: Question the document in real time!
                *   **Multi-language Translation**: Instantly translate the document text.
                """
            )
            
        st.markdown('</div>', unsafe_allow_html=True)
        
    with tab4:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("📥 Professional Export Center")
        st.markdown("Export your extracted text or a comprehensive structured JSON analysis report.")
        
        if not has_warning and extracted_text.strip():
            c1, c2 = st.columns(2)
            
            with c1:
                st.markdown("#### 📜 Download Plain Text")
                st.caption("Perfect for copy-pasting, archival text files, or importing into other tools.")
                st.download_button(
                    label="📥 Download Extracted Text",
                    data=extracted_text,
                    file_name=f"extracted_{uploaded.name.split('.')[0]}.txt",
                    mime="text/plain"
                )
                
            with c2:
                st.markdown("#### 📊 Download Structured Report")
                st.caption("JSON document report containing the text, computed stats, and AI insights (if unlocked).")
                
                # Construct JSON
                report_data = {
                    "filename": uploaded.name,
                    "statistics": {
                        "characters": total_chars,
                        "words": total_words,
                        "lines": total_lines,
                        "paragraphs": total_paragraphs
                    },
                    "extracted_text": extracted_text,
                    "ai_insights": st.session_state.ai_insights if api_key else "Heuristic local run only."
                }
                
                report_json = json.dumps(report_data, indent=4)
                
                st.download_button(
                    label="📥 Download JSON Report",
                    data=report_json,
                    file_name=f"analysis_{uploaded.name.split('.')[0]}.json",
                    mime="application/json"
                )
        else:
            st.info("Upload and successfully parse a document to unlock the export options.")
            
        st.markdown('</div>', unsafe_allow_html=True)

else:
    # Beautiful Empty State UI
    st.markdown('<div class="glass-card" style="text-align: center; padding: 50px 20px;">', unsafe_allow_html=True)
    st.markdown("<h2 style='text-align: center; margin-bottom: 10px;'>👋 Welcome to Multimodal Document Analyzer AI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem; max-width: 600px; margin: 0 auto 30px;'>Upload any PDF, text file, or image in the box above to extract text, run keyword frequencies, analyze sentiment, and chat directly with your document.</p>", unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.markdown(
            '''
            <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); padding: 24px; border-radius: 16px; text-align: center;">
                <div style="font-size: 2.5rem; margin-bottom: 10px;">📄</div>
                <h4 style="margin-bottom: 8px;">Documents</h4>
                <p style="color: #64748b; font-size: 0.9rem;">Clean OCR extraction for selectable or scanned PDFs and plain text files.</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
    with c2:
        st.markdown(
            '''
            <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); padding: 24px; border-radius: 16px; text-align: center;">
                <div style="font-size: 2.5rem; margin-bottom: 10px;">🖼️</div>
                <h4 style="margin-bottom: 8px;">Images</h4>
                <p style="color: #64748b; font-size: 0.9rem;">State-of-the-art multimodal vision OCR to read screenshots and photos.</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
    with c3:
        st.markdown(
            '''
            <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); padding: 24px; border-radius: 16px; text-align: center;">
                <div style="font-size: 2.5rem; margin-bottom: 10px;">💬</div>
                <h4 style="margin-bottom: 8px;">Interactive Chat</h4>
                <p style="color: #64748b; font-size: 0.9rem;">Engage in real-time conversation to ask questions or summarize data.</p>
            </div>
            ''',
            unsafe_allow_html=True
        )
        
    st.markdown('</div>', unsafe_allow_html=True)
