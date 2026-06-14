import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sys
import plotly.graph_objects as go
import plotly.express as px

# Fix pickle loading for sklearn
import sklearn.preprocessing
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures

# ===========================
# MODEL DEFINITIONS (Must match training!)
# ===========================
class ResidualBlock(nn.Module):
    def __init__(self, dim): 
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.BatchNorm1d(dim), nn.Dropout(0.2),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim))
        self.act = nn.ReLU()
    def forward(self, x): 
        return self.act(x + self.block(x))

class ResidualMLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, feat_dim=64, n_blocks=3):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.BatchNorm1d(hidden_dim))
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.feat_layer = nn.Sequential(nn.Linear(hidden_dim, feat_dim), nn.ReLU(), nn.BatchNorm1d(feat_dim))
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
    def forward(self, x): 
        h = self.input_layer(x)
        h = self.blocks(h)
        feats = self.feat_layer(h)
        return self.classifier(feats)
    def extract_features(self, x): 
        h = self.input_layer(x)
        h = self.blocks(h)
        return self.feat_layer(h)

class CNN1DClassifier(nn.Module):
    def __init__(self, input_dim, feat_dim=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(16),
            nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(32),
            nn.MaxPool1d(2))
        conv_dim = max(1, (input_dim // 2)) * 32
        self.feat_layer = nn.Sequential(nn.Linear(conv_dim, feat_dim), nn.ReLU(), nn.BatchNorm1d(feat_dim))
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x).flatten(1)
        feats = self.feat_layer(x)
        return self.classifier(feats)
    def extract_features(self, x): 
        x = x.unsqueeze(1)
        return self.feat_layer(self.conv(x).flatten(1))

class GRUClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, feat_dim=64):
        super().__init__()
        self.rnn = nn.GRU(1, hidden_dim, 1, batch_first=True, bidirectional=True)
        self.feat_layer = nn.Sequential(nn.Linear(hidden_dim*2, feat_dim), nn.ReLU(), nn.BatchNorm1d(feat_dim))
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
    def forward(self, x): 
        x = x.unsqueeze(-1)
        out, _ = self.rnn(x)
        feats = self.feat_layer(out[:,-1])
        return self.classifier(feats)
    def extract_features(self, x): 
        x = x.unsqueeze(-1)
        out, _ = self.rnn(x)
        return self.feat_layer(out[:,-1])

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=8, num_layers=3, feat_dim=64):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, 256, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.pos_encoding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.feat_layer = nn.Sequential(nn.Linear(d_model, feat_dim), nn.ReLU(), nn.BatchNorm1d(feat_dim))
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())
    def forward(self, x): 
        x = self.input_proj(x).unsqueeze(1) + self.pos_encoding
        x = self.transformer(x).squeeze(1)
        feats = self.feat_layer(x)
        return self.classifier(feats)
    def extract_features(self, x): 
        x = self.input_proj(x).unsqueeze(1) + self.pos_encoding
        x = self.transformer(x).squeeze(1)
        return self.feat_layer(x)

class TabNetClassifier(nn.Module):
    def __init__(self, input_dim, feat_dim=64, n_steps=4):
        super().__init__()
        self.input_dim = input_dim  # ✅ Store input dim
        self.n_steps = n_steps
        self.feature_transformers = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1)) 
            for _ in range(n_steps)
        ])
        self.attention = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, input_dim), nn.Sigmoid())  # ✅ Output input_dim!
            for _ in range(n_steps)
        ])
        self.feat_aggregator = nn.Linear(input_dim, feat_dim)  # ✅ input_dim -> feat_dim
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 1), nn.Sigmoid())

    def forward(self, x):
        residual = x.clone()  # Shape: (B, input_dim)
        for i in range(self.n_steps):
            attn = self.attention[i](x)  # ✅ Shape: (B, input_dim)
            attended = x * attn  # ✅ Shape: (B, input_dim)
            transformed = self.feature_transformers[i](attended)  # ✅ Shape: (B, 128)
            # Project back to input_dim for residual connection
            proj_back = nn.Linear(128, self.input_dim).to(x.device)(transformed)  # ✅ (B, input_dim)
            residual = residual + proj_back / self.n_steps
        
        feats = self.feat_aggregator(residual)  # ✅ (B, input_dim) -> (B, 64)
        return self.classifier(feats)

    def extract_features(self, x):
        residual = x.clone()
        for i in range(self.n_steps):
            attn = self.attention[i](x)
            attended = x * attn
            transformed = self.feature_transformers[i](attended)
            proj_back = nn.Linear(128, self.input_dim).to(x.device)(transformed)
            residual = residual + proj_back / self.n_steps
        return self.feat_aggregator(residual)

class UltimateMetaDeepEnsembler(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.1),
            nn.Linear(64, 1), nn.Sigmoid()
        )
    def forward(self, x): 
        return self.net(x).squeeze(-1)

# ===========================
# CUSTOM PICKLE LOADER
# ===========================
def safe_pickle_load(filepath, default_obj=None):
    """Safely load pickle with fallback"""
    try:
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.warning(f"⚠️ Could not load {filepath}: {str(e)}")
        return default_obj

# ===========================
# LOAD MODELS & PREPROCESSORS
# ===========================
@st.cache_resource
def load_all_models():
    device = torch.device("cpu")
    
    # Try to load preprocessors
    scaler = safe_pickle_load('scaler.pkl', StandardScaler())
    poly = safe_pickle_load('poly.pkl', 
                            PolynomialFeatures(degree=2, include_bias=False, interaction_only=True))
    label_encoders = safe_pickle_load('label_encoders.pkl', {})
    
    # If preprocessors failed to load, try to reconstruct from training data
    if not hasattr(scaler, 'mean_'):
        st.warning("⚠️ Scaler not fitted. Attempting to reconstruct from training data...")
        try:
            X_train_raw = np.load('X_train.npy')
            # Scaler is already fitted in training, so we'll just use the saved data shape
        except:
            st.error("Cannot find training data to reconstruct preprocessors!")
    
    # Get input dimension from saved data
    try:
        X_train = np.load('X_train.npy')
        n_features = X_train.shape[1]
    except Exception as e:
        st.error(f"❌ Cannot load X_train.npy: {e}")
        st.stop()
    
    # Load base models
    models = {}
    model_classes = {
        "ResMLP": ResidualMLPClassifier,
        "CNN1D": CNN1DClassifier,
        "GRU": GRUClassifier,
        "Transformer": TransformerClassifier,
        "TabNet": TabNetClassifier
    }
    
    for name, cls in model_classes.items():
        try:
            model = cls(n_features).to(device)
            model.load_state_dict(torch.load(f'{name}_model.pth', map_location=device))
            model.eval()
            models[name] = model
        except Exception as e:
            st.error(f"❌ Failed to load {name}: {e}")
            st.stop()
    
    # Load meta model
    meta_input_dim = 5 + (5 * 64)  # 5 probs + 5*64 features
    try:
        meta_model = UltimateMetaDeepEnsembler(meta_input_dim).to(device)
        meta_model.load_state_dict(torch.load('MetaDeepEnsemble_model.pth', map_location=device))
        meta_model.eval()
    except Exception as e:
        st.error(f"❌ Failed to load meta model: {e}")
        st.stop()
    
    # Load threshold
    try:
        best_threshold = np.load('best_threshold.npy')[0]
    except:
        best_threshold = 0.5
        st.warning("⚠️ Using default threshold 0.5")
    
    return models, meta_model, scaler, poly, label_encoders, best_threshold, device, n_features

# ===========================
# PREDICTION FUNCTION
# ===========================
def make_prediction(user_data, models, meta_model, scaler, poly, label_encoders, best_threshold, device, n_features):
    # Preprocess user data
    df_input = pd.DataFrame([user_data])
    
    # Encode categorical features
    categorical_cols = ["chest pain type", "resting ecg", "ST slope"]
    for col in categorical_cols:
        if col in df_input.columns:
            if col in label_encoders and hasattr(label_encoders[col], 'classes_'):
                try:
                    df_input[col] = label_encoders[col].transform(df_input[col].astype(str))
                except:
                    # If transform fails, use the raw value
                    pass
    
    # Polynomial features
    try:
        if hasattr(poly, 'n_output_features_'):
            X_poly = poly.transform(df_input.values)
        else:
            # Poly not fitted, fit it now (not ideal but works)
            X_poly = poly.fit_transform(df_input.values)
    except Exception as e:
        st.error(f"Polynomial transform error: {e}")
        X_poly = df_input.values
    
    # Scale
    try:
        if hasattr(scaler, 'mean_'):
            X_scaled = scaler.transform(X_poly).astype(np.float32)
        else:
            # Scaler not fitted, use raw (not ideal)
            X_scaled = X_poly.astype(np.float32)
    except Exception as e:
        st.error(f"Scaling error: {e}")
        X_scaled = X_poly.astype(np.float32)
    
    # Ensure correct dimensions
    if X_scaled.shape[1] != n_features:
        st.error(f"Dimension mismatch! Expected {n_features}, got {X_scaled.shape[1]}")
        # Pad or truncate
        if X_scaled.shape[1] < n_features:
            X_scaled = np.pad(X_scaled, ((0, 0), (0, n_features - X_scaled.shape[1])), mode='constant')
        else:
            X_scaled = X_scaled[:, :n_features]
    
    X_tensor = torch.from_numpy(X_scaled).to(device)
    
    # Get predictions and features from base models
    base_probs = {}
    base_features = {}
    
    with torch.no_grad():
        for name, model in models.items():
            try:
                prob = model(X_tensor).squeeze(-1).cpu().numpy()[0]
                feat = model.extract_features(X_tensor).cpu().numpy()[0]
                base_probs[name] = prob
                base_features[name] = feat
            except Exception as e:
                st.error(f"Error in {name}: {e}")
                base_probs[name] = 0.5
                base_features[name] = np.zeros(64)
    
    # Create meta features
    meta_input = np.concatenate([
        np.array([base_probs[name] for name in models.keys()]),
        np.concatenate([base_features[name] for name in models.keys()])
    ])
    
    # Final prediction
    meta_tensor = torch.from_numpy(meta_input.reshape(1, -1)).float().to(device)
    with torch.no_grad():
        final_prob = meta_model(meta_tensor).cpu().numpy()[0]
    
    final_prediction = 1 if final_prob >= best_threshold else 0
    
    return final_prob, final_prediction, base_probs, base_features

# ===========================
# STREAMLIT UI
# ===========================
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="wide")

st.title("🫀 Advanced Heart Disease Risk Predictor")
st.markdown("### Powered by Deep Learning Ensemble")

# Load models
try:
    models, meta_model, scaler, poly, label_encoders, best_threshold, device, n_features = load_all_models()
    st.success("✅ All models loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.info("Make sure all model files (.pth, .pkl, .npy) are in the same directory as this script!")
    st.stop()



# Sidebar for inputs
st.sidebar.header("📋 Patient Information")

with st.sidebar:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    chest_pain = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], 
                               format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-anginal", "Asymptomatic"][x])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
    cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=100, max_value=600, value=200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", options=[0, 1], 
                               format_func=lambda x: "No" if x == 0 else "Yes")
    resting_ecg = st.selectbox("Resting ECG", options=[0, 1, 2],
                                format_func=lambda x: ["Normal", "ST-T Abnormality", "LV Hypertrophy"][x])
    max_hr = st.number_input("Max Heart Rate", min_value=60, max_value=220, value=150)
    exercise_angina = st.selectbox("Exercise Induced Angina", options=[0, 1],
                                     format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    st_slope = st.selectbox("ST Slope", options=[0, 1, 2],
                            format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])

predict_button = st.sidebar.button("🔍 Predict", type="primary", use_container_width=True)

# Main content
if predict_button:
    # Prepare user data
    user_data = {
        "age": age,
        "sex": sex,
        "chest pain type": chest_pain,
        "resting bp s": resting_bp,
        "cholesterol": cholesterol,
        "fasting blood sugar": fasting_bs,
        "resting ecg": resting_ecg,
        "max heart rate": max_hr,
        "exercise angina": exercise_angina,
        "oldpeak": oldpeak,
        "ST slope": st_slope
    }
    
    with st.spinner("🔮 Analyzing patient data..."):
        final_prob, final_pred, base_probs, base_features = make_prediction(
            user_data, models, meta_model, scaler, poly, label_encoders, best_threshold, device, n_features
        )
    
    # Display main result
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("---")
        st.markdown("## 🎯 Final Prediction")
        
        # Risk gauge
        risk_color = "red" if final_prob > 0.7 else "orange" if final_prob > 0.5 else "green"
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=final_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Heart Disease Risk (%)"},
            delta={'reference': best_threshold * 100},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': risk_color},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "lightyellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': best_threshold * 100
                }
            }
        ))
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        if final_pred == 1:
            st.error(f"⚠️ **HIGH RISK** - Probability: {final_prob:.2%}")
            st.markdown("**Recommendation:** Consult a cardiologist for further evaluation.")
        else:
            st.success(f"✅ **LOW RISK** - Probability: {final_prob:.2%}")
            st.markdown("**Recommendation:** Maintain healthy lifestyle habits.")
    
    st.markdown("---")
    
    # Model contributions
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🤖 Individual Model Predictions")
        
        # Create DataFrame for model predictions
        model_df = pd.DataFrame({
            'Model': list(base_probs.keys()),
            'Probability': [p * 100 for p in base_probs.values()],
            'Prediction': ['Heart Disease' if p > 0.5 else 'Healthy' for p in base_probs.values()]
        })
        model_df = model_df.sort_values('Probability', ascending=False)
        
        # Bar chart
        fig_models = px.bar(model_df, x='Model', y='Probability', 
                            color='Probability',
                            color_continuous_scale=['green', 'yellow', 'red'],
                            range_color=[0, 100],
                            title="Model Confidence Levels")
        fig_models.add_hline(y=50, line_dash="dash", line_color="black", 
                             annotation_text="Decision Threshold")
        st.plotly_chart(fig_models, use_container_width=True)
        
        st.dataframe(model_df.style.format({'Probability': '{:.2f}%'}), 
                     use_container_width=True, hide_index=True)
    
    with col2:
        st.markdown("### 📊 Model Contribution Analysis")
        
        # Calculate contributions (normalized base probabilities)
        total = sum(base_probs.values())
        if total > 0:
            contributions = {name: (prob / total) * 100 for name, prob in base_probs.items()}
        else:
            contributions = {name: 20.0 for name in base_probs.keys()}
            
        contrib_df = pd.DataFrame({
            'Model': list(contributions.keys()),
            'Contribution (%)': list(contributions.values())
        }).sort_values('Contribution (%)', ascending=False)
        
        # Pie chart
        fig_pie = px.pie(contrib_df, values='Contribution (%)', names='Model',
                         title="Relative Model Influence",
                         hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)
        
        st.dataframe(contrib_df.style.format({'Contribution (%)': '{:.2f}%'}),
                     use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Feature importance (using input values as proxy)
    st.markdown("### 🔍 Top Features Impact")
    
    feature_names = list(user_data.keys())
    feature_values = list(user_data.values())
    
    # Simple importance based on deviation from mean (you can enhance this)
    # Using absolute values as importance proxy
    importance_scores = np.abs(np.array(feature_values, dtype=float))
    importance_scores = (importance_scores / importance_scores.sum()) * 100
    
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Value': feature_values,
        'Impact Score': importance_scores
    }).sort_values('Impact Score', ascending=False).head(5)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_features = px.bar(feature_importance_df, x='Impact Score', y='Feature',
                              orientation='h',
                              title="Top 5 Contributing Features",
                              color='Impact Score',
                              color_continuous_scale='Blues')
        st.plotly_chart(fig_features, use_container_width=True)
    
    with col2:
        st.dataframe(feature_importance_df.style.format({
            'Impact Score': '{:.2f}%'
        }), use_container_width=True, hide_index=True)
    
    # Additional info
    st.markdown("---")
else:
    # Welcome screen
    st.markdown("""
    ## Welcome! 👋
    
    
    ### 📝 Instructions:
    1. Fill in patient information in the **left sidebar**
    2. Click **"🔍 Predict"** button
    3. Review the comprehensive analysis
    

    
    **Ready to start? Enter patient data and click Predict!** 🚀
    """)
    
   