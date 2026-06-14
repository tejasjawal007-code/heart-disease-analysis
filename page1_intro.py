import streamlit as st
import pandas as pd
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded")

st.title("🫀 Heart Disease Prediction System")

st.markdown("""<style>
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
# QUICK STATS
# ===========================
st.markdown("---")
st.markdown("## 📈 System Performance")

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric(
        label="🎯 Accuracy",
        value="95.44%",
        delta="Meta model"
    )

with metric_col2:
    st.metric(
        label="⚡ Models",
        value="5+1",
        delta="Ensemble"
    )

with metric_col3:
    st.metric(
        label="🔍 Features",
        value="325",
        delta="Deep learning"
    )

with metric_col4:
    st.metric(
        label="⏱️ Speed",
        value="< 1s",
        delta="Real-time"
    )

 # Show sample statistics
st.markdown("---")
st.markdown("### 📊 Model Performance")

results_df = pd.read_csv('final_results.csv')
st.dataframe(results_df.style.format({
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}',
            'ROC-AUC': '{:.4f}'
        }), use_container_width=True, hide_index=True)


# ===========================
# SYSTEM OVERVIEW
# ===========================
st.markdown("---")
st.markdown("## 🎯 System Overview")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">🤖 Multi-Model Analysis</div>
            <div class="feature-text">
                Our system employs five distinct deep learning architectures, each designed to analyze patient data from different perspectives. This diversity ensures that no single pattern or risk factor is overlooked. Each model brings its own strengths - some excel at identifying complex patterns, others at sequential relationships, and some at understanding feature interactions. By combining multiple approaches, we achieve more reliable and accurate predictions than any single model could provide.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">🧠 Meta-Learning Intelligence</div>
            <div class="feature-text">
                Rather than simply averaging predictions, our advanced meta-learning system intelligently weighs each model's contribution based on its confidence and reliability for specific patient profiles. This sophisticated ensemble approach learns which models to trust more in different scenarios, creating a prediction that's smarter than the sum of its parts. The meta-learner has been trained on thousands of cases to understand the optimal way to combine individual model insights.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">📊 Explainable AI</div>
            <div class="feature-text">
                Transparency is crucial in medical applications. Our system doesn't just give you a number - it shows you exactly how that prediction was made. You can see each model's individual assessment, understand which models agreed or disagreed, and view their relative contributions to the final decision. This explainability builds trust and helps medical professionals understand the reasoning behind each prediction.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">📈 Continuous Validation </div>
            <div class="feature-text">
                The system's performance has been rigorously validated using industry-standard metrics including accuracy, precision, recall, F1-score, and ROC-AUC. Every prediction comes with confidence levels, so you know when the system is highly certain versus when additional clinical evaluation might be needed.
            </div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">🔍 Feature Importance Analysis</div>
            <div class="feature-text">
                Understanding what drives a prediction is as important as the prediction itself. Our system identifies which patient characteristics (age, cholesterol, blood pressure, etc.) had the most significant impact on the risk assessment. This helps clinicians focus on the most relevant factors for each patient and provides actionable insights for preventive care and lifestyle modifications.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">⚡ Real-Time Processing </div>
            <div class="feature-text">
                Despite the complexity of running five deep learning models simultaneously, our optimized system delivers predictions in under one second. This real-time capability makes it practical for use in clinical settings where time is valuable.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">🎯 Optimized Decision Thresholds </div>
            <div class="feature-text">
                Not all predictions are created equal. Our system uses carefully calibrated decision thresholds that have been optimized on validation data to maximize both sensitivity (catching true positive cases) and specificity (avoiding false alarms). This ensures the most reliable classification possible.
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div class="feature-box">
            <div class="feature-title">🔒 Privacy & Security </div>
            <div class="feature-text">
                All processing happens locally on your device. No patient data is transmitted to external servers or stored in databases. Your privacy is completely protected, making this suitable for handling sensitive medical information.
            </div>
        </div>
    """, unsafe_allow_html=True)
# ===========================

st.markdown("---")

st.markdown("""This application uses an advanced **Deep Learning Ensemble** with 5 specialized models + 1 meta-learner to predict heart disease risk.
    
    
## 🔬 MODEL ARCHITECTURE
#### ResMLP (Residual MLP) - Deep Feedforward Network with Skip Connections
Standard, highly effective deep learning model for tabular data. The Residual Blocks prevent vanishing gradients, allowing the network to be deeper and learn more complex, non-linear relationships in the features.

#### CNN1D (1D Convolutional Neural Network) - Local Pattern Extraction
Treats the features as a sequence (or signal) where local groupings might be important. It automatically learns spatially invariant features, which can sometimes detect patterns in feature groups that a standard MLP might miss.

#### GRU (Gated Recurrent Unit) - Recurrent Network with Gating
Designed for sequential data, it models the dependencies between features as if they were steps in a sequence. Although tabular data isn't inherently sequential, GRU can capture interactions between features based on their order in the input vector.

#### Transformer - Self-Attention Mechanism
Uses self-attention to weigh the importance of every feature relative to all others. It's used here to see if explicitly modeling the global dependencies among all features (regardless of their order) yields better feature representations.

#### TabNet - Tabular-Specific Deep Learning Architecture
A model specifically designed for tabular data. It uses a sequential attention mechanism to select a subset of features at each step, making the model interpretable and efficient. This focuses the model on the most relevant features for prediction at each stage.

    """)

st.markdown("---")
st.markdown("""#### Meta-Ensemble - Deep Neural Network Combining All Outputs
The ultimate goal of the project is not to rely on any single model, but to combine their diverse strengths using a Stacking Ensemble approach.

-----------------------------------------
#### 🧩 Stacking Ensemble Process

1.Base Models (Level 0): The five models (ResMLP, CNN1D, GRU, Transformer, TabNet) are the base learners.
Function: Each model is trained on the same training data to learn the classification task, but each approaches the problem differently

2.Feature Extraction: After training, it don't just use their final predictions, but also their extracted features (val_feats, test_feats).
Function: The extract_features method returns the output from a bottleneck or intermediate layer (e.g., the feat_layer output), which represents the model's internal and higher-level representation of the input data.

3.Meta-Features Creation (Level 1 Input): Now combine two things to create the new dataset for the meta-model:
The Predicted Probabilities from all 5 base models.The Extracted Features (bottleneck layer output) from all 5 base models.Result: The new Meta-Feature Vector for each sample is a concatenation of 5 x (1 probability) + 5 x (64 features) = 325 features. This vector encapsulates what each base model thinks the outcome is, and how it arrived at that conclusion.
 
4.Meta-Model Training: The UltimateMetaDeepEnsembler is a simple Multi-Layer Perceptron (MLP).
Function: It is trained on the combined Meta-Features (from the validation set) to learn how to optimally combine the diverse outputs and internal representations of the five base models. It essentially acts as a smart weighted averaging and feature-interaction layer, deciding which base model is most trustworthy for a given input.
""")
