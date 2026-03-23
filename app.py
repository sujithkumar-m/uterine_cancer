import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.impute import SimpleImputer

# Set page configuration
st.set_page_config(
    page_title="Cervical Cancer Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ff6b6b;
        padding: 10px;
        border-radius: 5px;
        color: white;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #ffa500;
        padding: 10px;
        border-radius: 5px;
        color: white;
        font-weight: bold;
    }
    .risk-low {
        background-color: #51cf66;
        padding: 10px;
        border-radius: 5px;
        color: white;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .feature-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

class CervicalCancerDashboard:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_selector = None
        self.feature_names = None
        self.training_columns = None
        self.all_feature_names = None
        self.results = None
        self.best_model_name = None
        self.imputer = SimpleImputer(strategy='median')  # Add imputer for NaN values
        
    def load_model(self, model_path):
        """Load the trained model and preprocessing objects"""
        try:
            if not os.path.exists(model_path):
                st.error(f"Model file not found: {model_path}")
                return False
            
            loaded_objects = joblib.load(model_path)
            self.model = loaded_objects['model']
            self.scaler = loaded_objects['scaler']
            self.feature_selector = loaded_objects['feature_selector']
            self.feature_names = loaded_objects['feature_names']
            self.training_columns = loaded_objects['training_columns']
            self.all_feature_names = loaded_objects.get('all_feature_names', 
                                                       list(self.training_columns) if self.training_columns is not None else [])
            self.results = loaded_objects.get('results', {})
            self.best_model_name = loaded_objects.get('best_model_name', 'unknown')
            
            # Convert to list if needed
            if hasattr(self.all_feature_names, 'tolist'):
                self.all_feature_names = self.all_feature_names.tolist()
            
            st.success(f"✅ Model loaded successfully! (Best model: {self.best_model_name})")
            return True
            
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def prepare_features(self, patient_data):
        """Prepare features including feature engineering and handle NaN values"""
        try:
            # Convert to DataFrame
            if isinstance(patient_data, dict):
                patient_df = pd.DataFrame([patient_data])
            else:
                patient_df = patient_data.copy()
            
            # Ensure we have all the original training columns
            if self.all_feature_names is not None:
                missing_cols = set(self.all_feature_names) - set(patient_df.columns)
                for col in missing_cols:
                    patient_df[col] = 0  # Fill missing columns with 0
                
                # Select only the training columns in correct order
                patient_df = patient_df[self.all_feature_names]
            
            # Apply feature engineering (same as during training)
            patient_df = self._apply_feature_engineering(patient_df)
            
            # Handle NaN values - replace with 0 for all columns
            patient_df = patient_df.fillna(0)
            
            # Convert all data to numeric to ensure no NaN values
            for col in patient_df.columns:
                patient_df[col] = pd.to_numeric(patient_df[col], errors='coerce').fillna(0)
            
            # Apply feature selection to get only the features used in training
            if self.feature_selector is not None:
                patient_selected = self.feature_selector.transform(patient_df)
            else:
                patient_selected = patient_df.values
            
            # Scale features
            patient_scaled = self.scaler.transform(patient_selected)
            
            return patient_scaled
            
        except Exception as e:
            st.error(f"Feature preparation error: {e}")
            return None
    
    def _apply_feature_engineering(self, df):
        """Apply the same feature engineering as during training"""
        df_engineered = df.copy()
        
        # Age groups (same as training)
        if 'Age' in df_engineered.columns:
            age_series = pd.to_numeric(df_engineered['Age'], errors='coerce').fillna(35)
            df_engineered['age_group'] = pd.cut(age_series, 
                                               bins=[0, 25, 35, 45, 55, 100], 
                                               labels=[0, 1, 2, 3, 4]).astype(float).fillna(2)
        
        # Early sexual activity
        if 'First sexual intercourse' in df_engineered.columns:
            first_sex = pd.to_numeric(df_engineered['First sexual intercourse'], errors='coerce').fillna(17)
            df_engineered['early_sexual_activity'] = (first_sex < 18).astype(int)
        
        # Smoking impact
        if 'Smokes (years)' in df_engineered.columns and 'Smokes (packs/year)' in df_engineered.columns:
            smokes_years = pd.to_numeric(df_engineered['Smokes (years)'], errors='coerce').fillna(0)
            smokes_packs = pd.to_numeric(df_engineered['Smokes (packs/year)'], errors='coerce').fillna(0)
            df_engineered['smoking_impact'] = smokes_years * smokes_packs
        
        # STD summary
        std_columns = [col for col in df_engineered.columns if 'STDs' in str(col) and 'number' not in str(col).lower() and 'time' not in str(col).lower()]
        if std_columns:
            # Convert all STD columns to numeric
            for col in std_columns:
                df_engineered[col] = pd.to_numeric(df_engineered[col], errors='coerce').fillna(0)
            
            df_engineered['any_std'] = (df_engineered[std_columns].sum(axis=1) > 0).astype(int)
        
        # Fill any remaining NaN values
        df_engineered = df_engineered.fillna(0)
        
        return df_engineered
    
    def predict_single(self, patient_data):
        """Make prediction for a single patient"""
        try:
            patient_scaled = self.prepare_features(patient_data)
            if patient_scaled is None:
                return None, None
            
            # Make prediction based on model type
            if self.best_model_name == 'deep_neural_network':
                probability = self.model.predict(patient_scaled)[0][0]
                prediction = 1 if probability > 0.5 else 0
            elif hasattr(self.model, 'predict_proba'):
                probability = self.model.predict_proba(patient_scaled)[0, 1]
                prediction = self.model.predict(patient_scaled)[0]
            else:
                prediction = self.model.predict(patient_scaled)[0]
                probability = prediction
            
            return prediction, probability
            
        except Exception as e:
            st.error(f"Prediction error: {e}")
            return None, None
    
    def predict_batch(self, batch_data):
        """Make predictions for batch data"""
        try:
            predictions = []
            probabilities = []
            
            for _, row in batch_data.iterrows():
                pred, prob = self.predict_single(row.to_dict())
                if pred is not None and prob is not None:
                    predictions.append(pred)
                    probabilities.append(prob)
                else:
                    predictions.append(0)
                    probabilities.append(0.0)
            
            return predictions, probabilities
            
        except Exception as e:
            st.error(f"Batch prediction error: {e}")
            return None, None

def get_sample_data():
    """Get sample data with all required features"""
    return {
        'Age': 35,
        'Number of sexual partners': 2,
        'First sexual intercourse': 17,
        'Num of pregnancies': 2,
        'Smokes': 0,
        'Smokes (years)': 0.0,
        'Smokes (packs/year)': 0.0,
        'Hormonal Contraceptives': 1,
        'Hormonal Contraceptives (years)': 2.0,
        'IUD': 0,
        'IUD (years)': 0.0,
        'STDs': 0,
        'STDs (number)': 0,
        'STDs:condylomatosis': 0,
        'STDs:cervical condylomatosis': 0,
        'STDs:vaginal condylomatosis': 0,
        'STDs:vulvo-perineal condylomatosis': 0,
        'STDs:syphilis': 0,
        'STDs:pelvic inflammatory disease': 0,
        'STDs:genital herpes': 0,
        'STDs:molluscum contagiosum': 0,
        'STDs:AIDS': 0,
        'STDs:HIV': 0,
        'STDs:Hepatitis B': 0,
        'STDs:HPV': 0,
        'STDs: Number of diagnosis': 0
    }

def find_latest_model():
    """Find the most recent model file automatically"""
    model_dir = "saved_models"
    if not os.path.exists(model_dir):
        return None
    
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.pkl')]
    if not model_files:
        return None
    
    # Sort by modification time and get the latest
    model_files_with_path = [(f, os.path.getmtime(os.path.join(model_dir, f))) for f in model_files]
    model_files_with_path.sort(key=lambda x: x[1], reverse=True)
    
    return os.path.join(model_dir, model_files_with_path[0][0])

def main():
    # Initialize dashboard
    dashboard = CervicalCancerDashboard()
    
    # Auto-load the latest model
    if dashboard.model is None:
        latest_model = find_latest_model()
        if latest_model:
            dashboard.load_model(latest_model)
    
    # Sidebar
    st.sidebar.title("🏥 Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose App Mode",
        ["Home", "Single Prediction", "Batch Prediction", "Model Insights", "About"]
    )
    
    # Model loading section
    st.sidebar.markdown("---")
    st.sidebar.subheader("Model Configuration")
    
    # Try to find model files automatically
    model_files = []
    if os.path.exists("saved_models"):
        model_files = [f for f in os.listdir("saved_models") if f.endswith('.pkl')]
    
    if model_files:
        selected_model = st.sidebar.selectbox("Select Model", model_files)
        model_path = os.path.join("saved_models", selected_model)
        
        if st.sidebar.button("Load Selected Model"):
            dashboard.load_model(model_path)
    else:
        st.sidebar.warning("No model files found in 'saved_models' directory")
    
    # Manual model upload
    uploaded_model = st.sidebar.file_uploader(
        "Or Upload Model File", 
        type=['pkl'],
        help="Upload your trained cervical cancer model file"
    )
    
    if uploaded_model:
        # Save uploaded file temporarily
        with open("temp_model.pkl", "wb") as f:
            f.write(uploaded_model.getbuffer())
        dashboard.load_model("temp_model.pkl")
    
    # Show current model status
    st.sidebar.markdown("---")
    st.sidebar.subheader("Current Status")
    if dashboard.model is not None:
        st.sidebar.success("✅ Model Loaded")
        if dashboard.best_model_name:
            st.sidebar.write(f"**Best Model:** {dashboard.best_model_name}")
        if dashboard.feature_names is not None:
            st.sidebar.write(f"**Features:** {len(dashboard.feature_names)}")
    else:
        st.sidebar.warning("⚠️ No Model Loaded")
    
    # Main content based on selected mode
    if app_mode == "Home":
        show_home_page(dashboard)
    
    elif app_mode == "Single Prediction":
        show_single_prediction(dashboard)
    
    elif app_mode == "Batch Prediction":
        show_batch_prediction(dashboard)
    
    elif app_mode == "Model Insights":
        show_model_insights(dashboard)
    
    elif app_mode == "About":
        show_about_page()

def show_model_loading_help():
    """Show help for loading models"""
    st.info("""
    **How to load a model:**
    1. Train your model using the Python script (this will create .pkl files in 'saved_models' folder)
    2. Use the model selector in the sidebar to choose a trained model
    3. Or upload a model file manually using the file uploader
    4. Click 'Load Model' to initialize the prediction system
    
    **Note:** The system automatically loads the latest model on startup.
    """)

def show_home_page(dashboard):
    """Display home page with overview and instructions"""
    st.markdown('<div class="main-header">🏥 Cervical Cancer Risk Predictor</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Welcome to the Cervical Cancer Risk Assessment System
        
        This AI-powered tool helps healthcare professionals assess cervical cancer risk 
        based on patient clinical data and lifestyle factors.
        
        **Key Features:**
        - 🔍 **Single Patient Prediction**: Individual risk assessment
        - 📊 **Batch Processing**: Analyze multiple patients at once
        - 📈 **Model Insights**: Understand feature importance and performance
        - 🎯 **Risk Stratification**: Categorize patients by risk levels
        
        **How to Use:**
        1. Load your trained model in the sidebar
        2. Navigate to different sections using the sidebar menu
        3. Input patient data for predictions
        4. View insights and recommendations
        """)
    
    with col2:
        st.image("https://via.placeholder.com/300x200/1f77b4/ffffff?text=Cervical+Cancer+Awareness", 
                caption="Early Detection Saves Lives")
    
    # Quick stats if model is loaded
    if dashboard.model is not None:
        st.markdown("---")
        st.subheader("📊 Model Status: Loaded ✅")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model Type", dashboard.best_model_name.upper() if dashboard.best_model_name else "Unknown")
        
        with col2:
            if dashboard.results and 'best_model_evaluation' in dashboard.results:
                auc = dashboard.results['best_model_evaluation'].get('auc_score', 'N/A')
                if isinstance(auc, (int, float)):
                    st.metric("AUC Score", f"{auc:.3f}")
                else:
                    st.metric("AUC Score", auc)
        
        with col3:
            if dashboard.feature_names is not None:
                st.metric("Features Used", len(dashboard.feature_names))
            else:
                st.metric("Features Used", "N/A")
        
        with col4:
            if dashboard.all_feature_names is not None:
                st.metric("Total Features", len(dashboard.all_feature_names))
            else:
                st.metric("Total Features", "N/A")

def show_single_prediction(dashboard):
    """Display single prediction interface"""
    st.header("🔍 Single Patient Prediction")
    
    if dashboard.model is None:
        st.warning("⚠️ Please load a trained model first.")
        show_model_loading_help()
        return
    
    # Show feature information
    if dashboard.all_feature_names is not None and len(dashboard.all_feature_names) > 0:
        with st.expander("📋 Required Features Info"):
            st.write(f"Total features expected: {len(dashboard.all_feature_names)}")
            if dashboard.feature_names is not None:
                st.write(f"Selected features for model: {len(dashboard.feature_names)}")
            st.write("All required features will be automatically handled.")
    
    # Create input form with tabs for better organization
    tab1, tab2, tab3 = st.tabs(["Basic Information", "Lifestyle Factors", "Medical History"])
    
    patient_data = get_sample_data()  # Start with sample data
    
    with tab1:
        st.subheader("Demographic & Basic Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            patient_data['Age'] = st.number_input("Age", min_value=15, max_value=80, value=35)
            patient_data['Number of sexual partners'] = st.number_input("Number of Sexual Partners", 
                                                                      min_value=1, max_value=20, value=2)
            patient_data['First sexual intercourse'] = st.number_input("Age at First Sexual Intercourse", 
                                                                      min_value=10, max_value=30, value=17)
        
        with col2:
            patient_data['Num of pregnancies'] = st.number_input("Number of Pregnancies", 
                                                               min_value=0, max_value=10, value=2)
            patient_data['Hormonal Contraceptives'] = st.selectbox("Hormonal Contraceptives", [0, 1], 
                                                                 format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['Hormonal Contraceptives (years)'] = st.number_input("Hormonal Contraceptives Years", 
                                                                            min_value=0.0, max_value=30.0, value=2.0, step=0.5)
    
    with tab2:
        st.subheader("Lifestyle Factors")
        
        col1, col2 = st.columns(2)
        
        with col1:
            patient_data['Smokes'] = st.selectbox("Smokes", [0, 1], 
                                                format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['Smokes (years)'] = st.number_input("Smoking Years", 
                                                           min_value=0.0, max_value=50.0, value=0.0, step=0.5)
            patient_data['Smokes (packs/year)'] = st.number_input("Packs per Year", 
                                                                min_value=0.0, max_value=50.0, value=0.0, step=0.1)
        
        with col2:
            patient_data['IUD'] = st.selectbox("IUD", [0, 1], 
                                             format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['IUD (years)'] = st.number_input("IUD Years", 
                                                        min_value=0.0, max_value=30.0, value=0.0, step=0.5)
    
    with tab3:
        st.subheader("Medical History")
        
        col1, col2 = st.columns(2)
        
        with col1:
            patient_data['STDs'] = st.selectbox("History of STDs", [0, 1], 
                                              format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['STDs (number)'] = st.number_input("Number of STD Diagnoses", 
                                                          min_value=0, max_value=10, value=0)
            patient_data['STDs: Number of diagnosis'] = st.number_input("STD Diagnosis Count", 
                                                                     min_value=0, max_value=10, value=0)
            patient_data['STDs:condylomatosis'] = st.selectbox("Condylomatosis", [0, 1], 
                                                             format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['STDs:genital herpes'] = st.selectbox("Genital Herpes", [0, 1], 
                                                             format_func=lambda x: "No" if x == 0 else "Yes")
        
        with col2:
            patient_data['STDs:HIV'] = st.selectbox("HIV", [0, 1], 
                                                  format_func=lambda x: "No" if x == 0 else "Yes")
            patient_data['STDs:HPV'] = st.selectbox("HPV", [0, 1], 
                                                  format_func=lambda x: "No" if x == 0 else "Yes")
            # Set remaining STD features to 0
            std_features = ['STDs:cervical condylomatosis', 'STDs:vaginal condylomatosis', 
                          'STDs:vulvo-perineal condylomatosis', 'STDs:syphilis',
                          'STDs:pelvic inflammatory disease', 'STDs:molluscum contagiosum',
                          'STDs:AIDS', 'STDs:Hepatitis B']
            for feature in std_features:
                patient_data[feature] = 0
    
    # Submit button
    if st.button("🔍 Predict Risk", type="primary"):
        # Make prediction
        with st.spinner("Analyzing patient data..."):
            prediction, probability = dashboard.predict_single(patient_data)
        
        if prediction is not None and probability is not None:
            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                risk_color = "risk-high" if probability > 0.7 else "risk-medium" if probability > 0.3 else "risk-low"
                risk_text = "HIGH RISK" if probability > 0.7 else "MEDIUM RISK" if probability > 0.3 else "LOW RISK"
                st.markdown(f'<div class="{risk_color}">Risk Level: {risk_text}</div>', unsafe_allow_html=True)
            
            with col2:
                st.metric("Risk Probability", f"{probability:.4f}")
            
            with col3:
                st.metric("Prediction", "Positive" if prediction == 1 else "Negative")
            
            # Risk interpretation and recommendations
            st.subheader("📋 Clinical Recommendations")
            
            if probability > 0.7:
                st.error("""
                **🚨 HIGH RISK - Immediate Action Required**
                - Schedule immediate consultation with gynecologist/oncologist
                - Recommend colposcopy and biopsy
                - Consider HPV DNA testing
                - Close monitoring every 3-6 months
                - Smoking cessation counseling if applicable
                """)
            elif probability > 0.5:
                st.warning("""
                **⚠️ MEDIUM-HIGH RISK - Further Investigation Needed**
                - Schedule gynecological consultation within 1-2 weeks
                - Repeat Pap smear in 3-6 months
                - Consider colposcopy if persistent abnormalities
                - Annual screening recommended
                - Safe sex practices counseling
                """)
            elif probability > 0.3:
                st.info("""
                **📊 MODERATE RISK - Enhanced Monitoring**
                - Regular Pap smear screening (annual)
                - Annual gynecological checkups
                - Lifestyle counseling (smoking cessation, safe sex practices)
                - Consider HPV vaccination if eligible
                - Maintain healthy weight and diet
                """)
            else:
                st.success("""
                **✅ LOW RISK - Routine Care**
                - Continue routine screening as per guidelines
                - Maintain healthy lifestyle
                - Regular annual checkups
                - HPV vaccination consideration
                - Practice safe sex
                """)
            
            # Feature importance visualization
            if dashboard.results and 'feature_importance' in dashboard.results:
                st.subheader("📈 Key Risk Factors")
                importance_df = pd.DataFrame(dashboard.results['feature_importance'])
                top_features = importance_df.head(10)
                
                fig = px.bar(top_features, x='importance', y='feature', 
                            orientation='h', title="Top 10 Most Important Features",
                            color='importance', color_continuous_scale='viridis')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Prediction failed. Please check the model and input data.")

def show_batch_prediction(dashboard):
    """Display batch prediction interface"""
    st.header("📊 Batch Prediction")
    
    if dashboard.model is None:
        st.warning("⚠️ Please load a trained model first.")
        show_model_loading_help()
        return
    
    st.info("""
    **Batch Prediction Instructions:**
    - Upload a CSV file with patient data
    - The file should include all the features used during model training
    - Missing features will be automatically filled with default values
    - NaN values will be automatically handled
    - Download results for further analysis
    """)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file with patient data", 
        type=['csv'],
        help="Upload a CSV file with patient data columns"
    )
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            batch_data = pd.read_csv(uploaded_file)
            st.success(f"✅ Successfully loaded {len(batch_data)} patients")
            
            # Show data preview
            st.subheader("Data Preview")
            st.dataframe(batch_data.head())
            
            # Check for missing features and NaN values
            if dashboard.all_feature_names is not None:
                missing_features = set(dashboard.all_feature_names) - set(batch_data.columns)
                if missing_features:
                    st.warning(f"⚠️ Missing {len(missing_features)} features. They will be filled with default values.")
            
            # Check for NaN values
            nan_count = batch_data.isna().sum().sum()
            if nan_count > 0:
                st.warning(f"⚠️ Found {nan_count} NaN values in the data. They will be automatically handled.")
            
            # Make predictions
            if st.button("🚀 Run Batch Prediction", type="primary"):
                with st.spinner(f"Processing {len(batch_data)} patients..."):
                    predictions, probabilities = dashboard.predict_batch(batch_data)
                
                if predictions is not None:
                    # Add predictions to dataframe
                    results_df = batch_data.copy()
                    results_df['Prediction'] = predictions
                    results_df['Risk_Probability'] = probabilities
                    results_df['Risk_Level'] = results_df['Risk_Probability'].apply(
                        lambda x: 'High' if x > 0.7 else 'Medium' if x > 0.3 else 'Low'
                    )
                    
                    # Display results
                    st.subheader("📋 Batch Prediction Results")
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Patients", len(results_df))
                    
                    with col2:
                        high_risk = len(results_df[results_df['Risk_Level'] == 'High'])
                        st.metric("High Risk Patients", high_risk)
                    
                    with col3:
                        positive_cases = results_df['Prediction'].sum()
                        st.metric("Positive Predictions", positive_cases)
                    
                    with col4:
                        avg_prob = results_df['Risk_Probability'].mean()
                        st.metric("Average Risk", f"{avg_prob:.4f}")
                    
                    # Results table
                    st.dataframe(results_df[['Prediction', 'Risk_Probability', 'Risk_Level']].head(20))
                    
                    # Download results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name=f"cervical_cancer_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        type="primary"
                    )
                    
                    # Visualization
                    st.subheader("📊 Results Visualization")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Risk level distribution
                        risk_counts = results_df['Risk_Level'].value_counts()
                        fig1 = px.pie(values=risk_counts.values, names=risk_counts.index, 
                                    title="Risk Level Distribution",
                                    color=risk_counts.index,
                                    color_discrete_map={'High':'red', 'Medium':'orange', 'Low':'green'})
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        # Probability distribution
                        fig2 = px.histogram(results_df, x='Risk_Probability', 
                                          title="Risk Probability Distribution",
                                          nbins=20, color_discrete_sequence=['#1f77b4'])
                        fig2.update_layout(xaxis_title="Risk Probability", yaxis_title="Number of Patients")
                        st.plotly_chart(fig2, use_container_width=True)
                else:
                    st.error("Batch prediction failed. Please check the input data.")
        
        except Exception as e:
            st.error(f"Error processing file: {e}")

def show_model_insights(dashboard):
    """Display model insights and performance metrics"""
    st.header("📈 Model Insights")
    
    if dashboard.model is None:
        st.warning("⚠️ Please load a trained model first.")
        show_model_loading_help()
        return
    
    if not dashboard.results:
        st.warning("No model results available in the loaded model.")
        return
    
    # Model performance metrics
    st.subheader("🎯 Model Performance")
    
    if 'model_performance' in dashboard.results:
        # Create performance comparison
        performance_data = []
        for model_name, metrics in dashboard.results['model_performance'].items():
            performance_data.append({
                'Model': model_name.upper(),
                'AUC': metrics['auc_score'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        performance_df = pd.DataFrame(performance_data)
        
        # Display metrics table
        st.dataframe(performance_df.style.format({
            'AUC': '{:.4f}',
            'Accuracy': '{:.4f}',
            'Precision': '{:.4f}',
            'Recall': '{:.4f}',
            'F1-Score': '{:.4f}'
        }).background_gradient(cmap='Blues'))
        
        # Performance visualization
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = px.bar(performance_df, x='Model', y='AUC', title="AUC Score by Model",
                         color='AUC', color_continuous_scale='viridis')
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            metrics_to_plot = performance_df.melt(id_vars=['Model'], 
                                                value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                                                var_name='Metric', value_name='Score')
            fig2 = px.bar(metrics_to_plot, x='Model', y='Score', color='Metric',
                         title="Performance Metrics by Model", barmode='group')
            st.plotly_chart(fig2, use_container_width=True)
    
    # Feature importance
    if 'feature_importance' in dashboard.results:
        st.subheader("🔍 Feature Importance")
        
        importance_df = pd.DataFrame(dashboard.results['feature_importance'])
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Top features visualization
            top_features = importance_df.head(15)
            fig = px.bar(top_features, x='importance', y='feature', 
                        orientation='h', title="Top 15 Most Important Features",
                        color='importance', color_continuous_scale='viridis')
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Feature importance table
            st.dataframe(importance_df.head(10).style.format({'importance': '{:.4f}'}))
    
    # Confusion matrix
    if 'best_model_evaluation' in dashboard.results:
        st.subheader("📊 Confusion Matrix")
        
        cm = dashboard.results['best_model_evaluation']['confusion_matrix']
        fig = px.imshow(cm, 
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       x=['Negative', 'Positive'],
                       y=['Negative', 'Positive'],
                       title="Confusion Matrix",
                       color_continuous_scale='Blues')
        st.plotly_chart(fig, use_container_width=True)
    
    # Model information
    st.subheader("ℹ️ Model Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Best Model", dashboard.results.get('best_model', 'N/A').upper())
        if dashboard.feature_names is not None:
            st.metric("Number of Features", len(dashboard.feature_names))
        else:
            st.metric("Number of Features", "N/A")
        
        if dashboard.all_feature_names is not None:
            st.metric("Total Available Features", len(dashboard.all_feature_names))
        else:
            st.metric("Total Available Features", "N/A")
    
    with col2:
        if 'best_model_evaluation' in dashboard.results:
            eval_data = dashboard.results['best_model_evaluation']
            st.metric("AUC Score", f"{eval_data.get('auc_score', 'N/A'):.4f}")
            st.metric("Accuracy", f"{eval_data.get('accuracy', 'N/A'):.4f}")
            st.metric("F1-Score", f"{eval_data.get('f1_score', 'N/A'):.4f}")

def show_about_page():
    """Display about page with information about the project"""
    st.header("ℹ️ About Cervical Cancer Risk Predictor")
    
    st.markdown("""
    ### Overview
    This AI-powered cervical cancer risk prediction system uses machine learning to assess 
    individual patient risk based on clinical, demographic, and lifestyle factors.
    
    ### 🎯 Purpose
    - Early detection of cervical cancer risk
    - Personalized risk assessment
    - Data-driven clinical decision support
    - Population health analytics
    
    ### 🔬 Methodology
    The system employs multiple machine learning algorithms:
    - **Logistic Regression**: Baseline model for interpretability
    - **Random Forest**: Ensemble method for robust performance
    - **Support Vector Machines**: Effective for complex decision boundaries
    - **Gradient Boosting**: State-of-the-art performance
    - **XGBoost**: Optimized gradient boosting
    - **Deep Neural Networks**: Complex pattern recognition
    - **Ensemble Methods**: Combined model predictions
    
    ### 📊 Data Features
    The model considers various risk factors including:
    - Demographic information (Age, etc.)
    - Sexual history and behavior
    - Reproductive history
    - Smoking habits
    - Contraceptive use
    - STD history
    - Previous diagnoses
    
    ### 🛡️ Privacy & Security
    - Patient data is processed locally
    - No data is stored or transmitted
    - HIPAA-compliant data handling
    - Secure model deployment
    
    ### 👥 Target Users
    - Healthcare providers
    - Clinical researchers
    - Public health organizations
    - Medical institutions
    
    ### 📝 Disclaimer
    This tool is designed to assist healthcare professionals and should not replace 
    clinical judgment or medical consultation. Always consult with qualified healthcare 
    providers for medical decisions.
    """)
    
    st.markdown("---")
    st.markdown("""
    *Developed with ❤️ for better healthcare outcomes*
    """)

# Create dashboard instance
dashboard = CervicalCancerDashboard()

if __name__ == "__main__":
    main()