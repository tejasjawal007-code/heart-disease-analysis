import streamlit as st
from pathlib import Path

# ===========================
# PAGE CONFIGURATION
# ===========================
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================
# CUSTOM CSS STYLING
# ===========================
st.markdown("""
    <style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Card styling for buttons */
    .nav-card {
        background: white;
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.3s ease;
        height: 100%;
    }
    
    .nav-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 12px rgba(0, 0, 0, 0.2);
    }
    
    /* Title styling */
    .main-title {
        font-size: 3.5rem;
        font-weight: bold;
        color: white;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
    }
    
    .subtitle {
        font-size: 1.5rem;
        color: #f0f0f0;
        text-align: center;
        margin-bottom: 3rem;
    }
    
    /* Icon styling */
    .nav-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    
    .nav-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #333;
        margin-bottom: 1rem;
    }
    
    .nav-description {
        font-size: 1rem;
        color: #666;
        margin-bottom: 1.5rem;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        transform: scale(1.05);
    }
    
    /* Feature box styling */
    .feature-box {
        background: rgba(255, 255, 255, 0.1);
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid white;
    }
    
    .feature-title {
        color: white;
        font-weight: bold;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
    }
    
    .feature-text {
        color: #f0f0f0;
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ===========================
# MAIN HEADER
# ===========================
st.markdown('<h1 class="main-title">🫀 Heart Disease Prediction System</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Advanced AI-Powered Cardiac Risk Assessment</p>', unsafe_allow_html=True)

# ===========================
# NAVIGATION CARDS
# ===========================
st.markdown("---")
st.markdown("## 🧭 Navigation")

# Create three columns for navigation cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">📖</div>
            <div class="nav-title">Introduction</div>
            <div class="nav-description">
                Learn about our models and how our AI system works
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    if st.button("📖 Go to Introduction", key="intro_btn", use_container_width=True):
        st.switch_page("pages/page1_intro.py")

with col2:
    st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">🔍</div>
            <div class="nav-title">Prediction</div>
            <div class="nav-description">
                Enter patient data and get instant AI-powered heart disease risk assessment
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    if st.button("🔍 Start Prediction", key="predict_btn", use_container_width=True):
        st.switch_page("pages/page2_predict.py")

with col3:
    st.markdown("""
        <div class="nav-card">
            <div class="nav-icon">💝</div>
            <div class="nav-title">About & Thanks</div>
            <div class="nav-description">
                Learn more about the project, team, and acknowledgments
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    if st.button("💝 View Credits", key="thanks_btn", use_container_width=True):
        st.switch_page("pages/page3_thanks.py")



# ===========================
# FOOTER WITH QUICK START
# ===========================
st.markdown("---")
st.markdown("## 🚀 Quick Start Guide")

with st.expander("📝 How to Use This System", expanded=False):
    st.markdown("""
    ### Step-by-Step Instructions:
    
    1. **📖 Read the Introduction** (Optional but recommended)
       - Understand heart disease risk factors
       - Learn how the AI models work
       - See what data is required
    
    2. **🔍 Go to Prediction Page**
       - Enter patient information in the sidebar
       - All fields are required for accurate prediction
       - Click "Predict" to get results
    
    3. **📊 Review Results**
       - See overall risk probability
       - Check individual model predictions
       - View feature importance
       - Read personalized recommendations
    
    4. **💝 Acknowledgments** (Optional)
       - Learn about the project
       - View team information
       - See data sources and references
    
    """)


# ===========================
# SIDEBAR INFO
# ===========================
with st.sidebar:
    st.markdown("## 🏠 Main Menu")
    st.markdown("---")
    
    st.markdown("### 🎯 Current Page")
    st.info("**Home / Navigation**")
    
    

