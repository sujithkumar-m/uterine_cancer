import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
import os
import joblib
import json
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings('ignore')

class CervicalCancerPredictor:
    def __init__(self, model_dir="saved_models", results_dir="results"):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.best_model = None
        self.label_encoders = {}
        self.model_dir = model_dir
        self.results_dir = results_dir
        self.training_columns = None
        self.results = {}
        self.feature_names = None
        self.X_original = None
        self.nn_model = None
        self.all_feature_names = None
        
        # Create directories if they don't exist
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
    
    def load_data(self, file_path):
        """Load the cervical cancer dataset with proper parsing"""
        try:
            print(f"Loading data from {file_path}...")
            
            # Try different separators and encodings
            separators = ['\t', ',', ';']
            encodings = ['utf-8', 'latin-1', 'iso-8859-1']
            
            for encoding in encodings:
                for separator in separators:
                    try:
                        df = pd.read_csv(file_path, sep=separator, encoding=encoding)
                        if df.shape[1] > 1:  # If we have multiple columns, we found the right separator
                            print(f"Successfully loaded with separator '{separator}' and encoding '{encoding}'")
                            print(f"Dataset shape: {df.shape}")
                            print(f"Columns: {df.columns.tolist()}")
                            return df
                    except:
                        continue
            
            # If above fails, try reading the file and manually parsing
            print("Trying manual parsing...")
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # Extract column names from first line
            first_line = lines[0].strip()
            if '\t' in first_line:
                columns = first_line.split('\t')
                separator = '\t'
            elif ',' in first_line:
                columns = first_line.split(',')
                separator = ','
            else:
                columns = first_line.split()
                separator = None
            
            print(f"Detected separator: {repr(separator)}")
            print(f"Number of columns: {len(columns)}")
            
            # Parse data
            data = []
            for line in lines[1:]:
                if separator:
                    row = line.strip().split(separator)
                else:
                    row = line.strip().split()
                data.append(row)
            
            df = pd.DataFrame(data, columns=columns)
            print(f"Manually parsed dataset shape: {df.shape}")
            return df
            
        except Exception as e:
            print(f"Error loading data: {e}")
            # Create sample data for testing
            return self._create_sample_data()
    
    def _create_sample_data(self):
        """Create sample data for testing"""
        print("Creating sample data for demonstration...")
        sample_data = {
            'Age': [18, 15, 34, 52, 46, 42, 51, 26, 45, 44, 35, 38, 29, 31, 48],
            'Number of sexual partners': [4, 1, 1, 5, 3, 3, 3, 1, 1, 3, 2, 4, 1, 2, 6],
            'First sexual intercourse': [15, 14, 20, 16, 21, 23, 17, 26, 20, 15, 18, 16, 19, 17, 15],
            'Num of pregnancies': [1, 1, 1, 4, 4, 2, 6, 3, 5, 4, 2, 3, 1, 2, 5],
            'Smokes': [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1],
            'Smokes (years)': [0, 0, 0, 37, 0, 0, 34, 0, 0, 1.27, 0, 15, 0, 0, 25],
            'Smokes (packs/year)': [0, 0, 0, 37, 0, 0, 3.4, 0, 0, 2.8, 0, 10.5, 0, 0, 15.2],
            'Hormonal Contraceptives': [0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1],
            'Hormonal Contraceptives (years)': [0, 0, 0, 3, 15, 0, 0, 2, 0, 0, 5, 0, 3, 0, 12],
            'IUD': [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1],
            'IUD (years)': [0, 0, 0, 0, 0, 0, 7, 7, 0, 0, 0, 0, 0, 0, 8],
            'STDs': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
            'STDs (number)': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 2],
            'Hinselmann': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1],
            'Schiller': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            'Citology': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            'Biopsy': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1]
        }
        
        df = pd.DataFrame(sample_data)
        return df
    
    def preprocess_data(self, df):
        """Preprocess the dataset"""
        print("Preprocessing data...")
        
        # Create a copy to avoid modifying original data
        df_processed = df.copy()
        
        # Handle missing values - replace empty strings and specific patterns
        df_processed = df_processed.replace(['', ' ', '?', 'NA', 'N/A', 'nan', 'NaN', 'NULL', 'null'], np.nan)
        
        # Convert all columns to numeric where possible
        for col in df_processed.columns:
            try:
                df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
            except:
                # If conversion fails, keep as string for now
                pass
        
        # Fill missing values with median for numeric columns
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_processed[col].isna().any():
                median_val = df_processed[col].median()
                df_processed[col] = df_processed[col].fillna(median_val)
                print(f"Filled missing values in {col} with median: {median_val}")
        
        # For non-numeric columns, fill with mode or 'Unknown'
        non_numeric_cols = df_processed.select_dtypes(exclude=[np.number]).columns
        for col in non_numeric_cols:
            if df_processed[col].isna().any():
                if not df_processed[col].mode().empty:
                    mode_val = df_processed[col].mode()[0]
                    df_processed[col] = df_processed[col].fillna(mode_val)
                    print(f"Filled missing values in {col} with mode: {mode_val}")
                else:
                    df_processed[col] = df_processed[col].fillna('Unknown')
        
        print(f"Missing values handled. Dataset shape: {df_processed.shape}")
        return df_processed
    
    def feature_engineering(self, df):
        """Perform feature engineering"""
        print("Performing feature engineering...")
        
        df_engineered = df.copy()
        
        # Convert all columns to numeric to avoid type errors
        for col in df_engineered.columns:
            if df_engineered[col].dtype == 'object':
                try:
                    df_engineered[col] = pd.to_numeric(df_engineered[col], errors='coerce')
                    # Fill any new NaN values created by conversion
                    if df_engineered[col].isna().any():
                        df_engineered[col] = df_engineered[col].fillna(0)
                except:
                    # If conversion fails, use label encoding
                    le = LabelEncoder()
                    df_engineered[col] = le.fit_transform(df_engineered[col].astype(str))
                    self.label_encoders[col] = le
        
        # Basic feature engineering - only if columns exist
        if 'Age' in df_engineered.columns:
            # Age groups
            df_engineered['age_group'] = pd.cut(df_engineered['Age'], 
                                               bins=[0, 25, 35, 45, 55, 100], 
                                               labels=[0, 1, 2, 3, 4])
        
        if 'First sexual intercourse' in df_engineered.columns:
            # Early sexual activity
            df_engineered['early_sexual_activity'] = (df_engineered['First sexual intercourse'] < 18).astype(int)
        
        if 'Smokes (years)' in df_engineered.columns and 'Smokes (packs/year)' in df_engineered.columns:
            # Smoking impact
            df_engineered['smoking_impact'] = df_engineered['Smokes (years)'] * df_engineered['Smokes (packs/year)']
            df_engineered['smoking_impact'] = df_engineered['smoking_impact'].fillna(0)
        
        # Create STD summary features - safely check for columns
        std_columns = [col for col in df_engineered.columns if 'STDs' in str(col) and 'number' not in str(col).lower() and 'time' not in str(col).lower()]
        if std_columns:
            # Ensure all STD columns are numeric
            for col in std_columns:
                df_engineered[col] = pd.to_numeric(df_engineered[col], errors='coerce').fillna(0)
            
            df_engineered['any_std'] = (df_engineered[std_columns].sum(axis=1) > 0).astype(int)
        
        print(f"Feature engineering completed. New shape: {df_engineered.shape}")
        return df_engineered
    
    def prepare_features_target(self, df):
        """Prepare features and target variable"""
        print("Preparing features and target...")
        
        # Define target columns (any positive diagnosis)
        target_columns = ['Hinselmann', 'Schiller', 'Citology', 'Biopsy', 'Dx:Cancer', 'Dx:CIN', 'Dx:HPV', 'Dx']
        
        # Find available target columns
        available_targets = [col for col in target_columns if col in df.columns]
        print(f"Available target columns: {available_targets}")
        
        if not available_targets:
            # If no target columns found, create synthetic target for demonstration
            print("No target columns found. Creating synthetic target for demonstration.")
            np.random.seed(42)
            y = pd.Series(np.random.randint(0, 2, len(df)))
            # Use all columns except potential targets as features
            X = df.drop(target_columns, axis=1, errors='ignore')
        else:
            # Create binary target (1 if any diagnosis is positive)
            y = (df[available_targets].sum(axis=1) > 0).astype(int)
            # Prepare features - exclude target columns and time columns
            exclude_columns = available_targets + ['STDs: Time since first diagnosis', 'STDs: Time since last diagnosis']
            X = df.drop([col for col in exclude_columns if col in df.columns], axis=1)
        
        print(f"Features shape: {X.shape}, Target shape: {y.shape}")
        print(f"Target distribution:\n{y.value_counts()}")
        
        return X, y
    
    def select_features(self, X, y, k=20):
        """Select most important features and return both original and selected features"""
        print("Selecting features...")
        
        # Ensure all data is numeric
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        # Store original X for column reference
        self.X_original = X.copy()
        self.all_feature_names = X.columns.tolist()
        
        # Ensure k is not larger than number of features
        k = min(k, X.shape[1])
        self.feature_selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = self.feature_selector.fit_transform(X, y)
        
        # Get selected feature names
        self.feature_names = X.columns[self.feature_selector.get_support()]
        print(f"Selected {len(self.feature_names)} features")
        print("All selected features:", list(self.feature_names))
        
        # Return both the selected array and the feature names
        return X_selected
    
    def build_dnn_model(self, input_dim):
        """Build Deep Neural Network model"""
        model = Sequential([
            Dense(128, activation='relu', input_shape=(input_dim,)),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.2),
            
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        return model
    
    def train_models(self, X_selected, y):
        """Train multiple models including DNN and Ensemble"""
        print("\nTraining machine learning models...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        # Handle class imbalance with SMOTE
        try:
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            print(f"After SMOTE - Training set: {X_train_resampled.shape}")
        except Exception as e:
            print(f"SMOTE failed: {e}. Using original data.")
            X_train_resampled, y_train_resampled = X_train, y_train
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train_resampled)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store training columns for later use (using ALL feature names, not just selected ones)
        self.training_columns = self.all_feature_names
        
        # Define all models
        models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
            'random_forest': RandomForestClassifier(n_estimators=200, random_state=42, max_depth=10, class_weight='balanced'),
            'svm': SVC(probability=True, random_state=42, class_weight='balanced'),
            'gradient_boosting': GradientBoostingClassifier(n_estimators=200, random_state=42, max_depth=5),
            'xgboost': xgb.XGBClassifier(n_estimators=200, random_state=42, max_depth=6, 
                                       scale_pos_weight=len(y_train_resampled[y_train_resampled==0])/len(y_train_resampled[y_train_resampled==1]))
        }
        
        # Train and evaluate models
        best_score = 0
        self.best_model = None
        model_results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            try:
                start_time = time.time()
                
                if name == 'svm':
                    # SVM needs smaller dataset for reasonable training time
                    rus = RandomUnderSampler(random_state=42)
                    X_svm, y_svm = rus.fit_resample(X_train_scaled, y_train_resampled)
                    model.fit(X_svm, y_svm)
                else:
                    model.fit(X_train_scaled, y_train_resampled)
                
                training_time = time.time() - start_time
                
                self.models[name] = model
                
                # Evaluate on test set
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                auc_score = roc_auc_score(y_test, y_pred_proba)
                precision = precision_score(y_test, y_pred, zero_division=0)
                recall = recall_score(y_test, y_pred, zero_division=0)
                f1 = f1_score(y_test, y_pred, zero_division=0)
                
                print(f"{name} - Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}")
                print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
                print(f"Training time: {training_time:.2f} seconds")
                
                # Store results
                model_results[name] = {
                    'accuracy': accuracy,
                    'auc_score': auc_score,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'training_time': training_time
                }
                
                # Update best model
                if auc_score > best_score:
                    best_score = auc_score
                    self.best_model = model
                    self.best_model_name = name
                    
            except Exception as e:
                print(f"Error training {name}: {e}")
        
        # Train Deep Neural Network
        print("\nTraining Deep Neural Network...")
        try:
            dnn_start_time = time.time()
            self.nn_model = self.build_dnn_model(X_train_scaled.shape[1])
            
            # Callbacks
            early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
            reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7)
            
            # Train DNN
            history = self.nn_model.fit(
                X_train_scaled, y_train_resampled,
                validation_data=(X_test_scaled, y_test),
                epochs=100,
                batch_size=32,
                callbacks=[early_stopping, reduce_lr],
                verbose=0
            )
            
            dnn_training_time = time.time() - dnn_start_time
            
            # Evaluate DNN
            y_pred_dnn = (self.nn_model.predict(X_test_scaled) > 0.5).astype(int).flatten()
            y_pred_proba_dnn = self.nn_model.predict(X_test_scaled).flatten()
            
            accuracy_dnn = accuracy_score(y_test, y_pred_dnn)
            auc_dnn = roc_auc_score(y_test, y_pred_proba_dnn)
            precision_dnn = precision_score(y_test, y_pred_dnn, zero_division=0)
            recall_dnn = recall_score(y_test, y_pred_dnn, zero_division=0)
            f1_dnn = f1_score(y_test, y_pred_dnn, zero_division=0)
            
            print(f"deep_neural_network - Accuracy: {accuracy_dnn:.4f}, AUC: {auc_dnn:.4f}")
            print(f"Precision: {precision_dnn:.4f}, Recall: {recall_dnn:.4f}, F1: {f1_dnn:.4f}")
            print(f"Training time: {dnn_training_time:.2f} seconds")
            
            model_results['deep_neural_network'] = {
                'accuracy': accuracy_dnn,
                'auc_score': auc_dnn,
                'precision': precision_dnn,
                'recall': recall_dnn,
                'f1_score': f1_dnn,
                'training_time': dnn_training_time
            }
            
            if auc_dnn > best_score:
                best_score = auc_dnn
                self.best_model = self.nn_model
                self.best_model_name = 'deep_neural_network'
                
        except Exception as e:
            print(f"Error training Deep Neural Network: {e}")
        
        # Create Ensemble Model
        print("\nTraining Ensemble Model...")
        try:
            ensemble_start_time = time.time()
            
            # Create voting classifier with best performing models
            estimators = []
            for name, model in self.models.items():
                if name in ['random_forest', 'xgboost', 'gradient_boosting']:
                    estimators.append((name, model))
            
            if len(estimators) >= 2:
                ensemble_model = VotingClassifier(
                    estimators=estimators,
                    voting='soft',
                    n_jobs=-1
                )
                
                ensemble_model.fit(X_train_scaled, y_train_resampled)
                self.models['ensemble'] = ensemble_model
                
                # Evaluate ensemble
                y_pred_ensemble = ensemble_model.predict(X_test_scaled)
                y_pred_proba_ensemble = ensemble_model.predict_proba(X_test_scaled)[:, 1]
                
                accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
                auc_ensemble = roc_auc_score(y_test, y_pred_proba_ensemble)
                precision_ensemble = precision_score(y_test, y_pred_ensemble, zero_division=0)
                recall_ensemble = recall_score(y_test, y_pred_ensemble, zero_division=0)
                f1_ensemble = f1_score(y_test, y_pred_ensemble, zero_division=0)
                
                print(f"ensemble_model - Accuracy: {accuracy_ensemble:.4f}, AUC: {auc_ensemble:.4f}")
                print(f"Precision: {precision_ensemble:.4f}, Recall: {recall_ensemble:.4f}, F1: {f1_ensemble:.4f}")
                print(f"Training time: {time.time() - ensemble_start_time:.2f} seconds")
                
                model_results['ensemble'] = {
                    'accuracy': accuracy_ensemble,
                    'auc_score': auc_ensemble,
                    'precision': precision_ensemble,
                    'recall': recall_ensemble,
                    'f1_score': f1_ensemble,
                    'training_time': time.time() - ensemble_start_time
                }
                
                if auc_ensemble > best_score:
                    best_score = auc_ensemble
                    self.best_model = ensemble_model
                    self.best_model_name = 'ensemble'
                    
        except Exception as e:
            print(f"Error training Ensemble Model: {e}")
        
        # Store all results
        self.results['model_performance'] = model_results
        self.results['best_model'] = self.best_model_name
        
        # Final evaluation of best model
        if self.best_model is not None:
            if self.best_model_name == 'deep_neural_network':
                self._evaluate_dnn_model(self.best_model, X_test_scaled, y_test)
            else:
                self._evaluate_model(self.best_model, X_test_scaled, y_test, self.best_model_name)
        
        return self.best_model
    
    def _evaluate_model(self, model, X_test, y_test, model_name):
        """Comprehensive model evaluation for traditional ML models"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
        
        print("\n" + "="*60)
        print(f"BEST MODEL EVALUATION: {model_name.upper()}")
        print("="*60)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Store detailed results
        self.results['best_model_evaluation'] = {
            'model_name': model_name,
            'accuracy': accuracy,
            'auc_score': auc_score,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        }
    
    def _evaluate_dnn_model(self, model, X_test, y_test):
        """Comprehensive model evaluation for DNN"""
        y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
        y_pred_proba = model.predict(X_test).flatten()
        
        print("\n" + "="*60)
        print(f"BEST MODEL EVALUATION: DEEP_NEURAL_NETWORK")
        print("="*60)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        print("Confusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Store detailed results
        self.results['best_model_evaluation'] = {
            'model_name': 'deep_neural_network',
            'accuracy': accuracy,
            'auc_score': auc_score,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        }
    
    def get_feature_importance(self):
        """Get feature importance from the best model"""
        if self.best_model is None or self.feature_names is None:
            print("Model not trained or features not selected.")
            return None
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n" + "="*50)
            print("FEATURE IMPORTANCE ANALYSIS")
            print("="*50)
            print("Top 15 Most Important Features:")
            print(importance_df.head(15))
            
            # Store feature importance
            self.results['feature_importance'] = importance_df.to_dict('records')
            
            return importance_df
        else:
            print("Feature importance not available for this model type.")
            return None
    
    def save_model(self, filename=None):
        """Save the trained model and preprocessing objects"""
        if self.best_model is None:
            print("No model trained to save.")
            return
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"cervical_cancer_model_{timestamp}"
        
        model_path = os.path.join(self.model_dir, filename)
        
        # Save model and preprocessing objects
        save_objects = {
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'feature_names': self.feature_names,
            'training_columns': self.training_columns,
            'all_feature_names': self.all_feature_names,
            'label_encoders': self.label_encoders,
            'results': self.results,
            'all_models': self.models,
            'nn_model': self.nn_model if hasattr(self, 'nn_model') else None,
            'best_model_name': self.best_model_name
        }
        
        joblib.dump(save_objects, model_path + '.pkl')
        print(f"Model saved to: {model_path}.pkl")
        
        # Save results as JSON
        results_path = os.path.join(self.results_dir, f"results_{timestamp}.json")
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"Results saved to: {results_path}")
        
        # Save feature importance as CSV
        if 'feature_importance' in self.results:
            importance_df = pd.DataFrame(self.results['feature_importance'])
            importance_csv_path = os.path.join(self.results_dir, f"feature_importance_{timestamp}.csv")
            importance_df.to_csv(importance_csv_path, index=False)
            print(f"Feature importance saved to: {importance_csv_path}")
        
        return model_path
    
    def predict_single(self, patient_data):
        """Make prediction for a single patient"""
        if self.best_model is None:
            raise ValueError("No model trained or loaded.")
        
        # Convert to DataFrame if it's a dictionary
        if isinstance(patient_data, dict):
            patient_df = pd.DataFrame([patient_data])
        else:
            patient_df = patient_data.copy()
        
        # Ensure we have all the training columns (ALL original features, not just selected ones)
        missing_cols = set(self.training_columns) - set(patient_df.columns)
        for col in missing_cols:
            patient_df[col] = 0  # Fill missing columns with 0
        
        # Select only the training columns in the correct order
        patient_df = patient_df[self.training_columns]
        
        # Apply feature selection to get only the features used in training
        if self.feature_selector is not None:
            patient_selected = self.feature_selector.transform(patient_df)
        else:
            patient_selected = patient_df.values
        
        # Scale features
        patient_scaled = self.scaler.transform(patient_selected)
        
        # Make prediction based on model type
        if self.best_model_name == 'deep_neural_network':
            probability = self.best_model.predict(patient_scaled)[0][0]
            prediction = 1 if probability > 0.5 else 0
        elif hasattr(self.best_model, 'predict_proba'):
            probability = self.best_model.predict_proba(patient_scaled)[0, 1]
            prediction = self.best_model.predict(patient_scaled)[0]
        else:
            prediction = self.best_model.predict(patient_scaled)[0]
            probability = prediction
        
        return prediction, probability
    
    def generate_report(self):
        """Generate a comprehensive report"""
        if not self.results:
            print("No results available. Please train the model first.")
            return
        
        print("\n" + "="*70)
        print("COMPREHENSIVE MODEL REPORT")
        print("="*70)
        
        # Model performance summary
        if 'model_performance' in self.results:
            print("\nMODEL PERFORMANCE SUMMARY (Sorted by AUC Score):")
            print("-" * 60)
            
            # Sort models by AUC score
            sorted_models = sorted(
                self.results['model_performance'].items(),
                key=lambda x: x[1]['auc_score'],
                reverse=True
            )
            
            for model_name, metrics in sorted_models:
                print(f"{model_name.upper():<25} AUC: {metrics['auc_score']:.4f} | "
                      f"Accuracy: {metrics['accuracy']:.4f} | "
                      f"F1-Score: {metrics['f1_score']:.4f} | "
                      f"Recall: {metrics['recall']:.4f}")
        
        # Best model details
        if 'best_model_evaluation' in self.results:
            best_eval = self.results['best_model_evaluation']
            print(f"\nBEST MODEL: {best_eval['model_name'].upper()}")
            print(f"AUC Score: {best_eval['auc_score']:.4f}")
            print(f"Accuracy: {best_eval['accuracy']:.4f}")
            print(f"Precision: {best_eval['precision']:.4f}")
            print(f"Recall: {best_eval['recall']:.4f}")
            print(f"F1-Score: {best_eval['f1_score']:.4f}")
        
        # Dataset information
        print(f"\nDATASET INFORMATION:")
        print(f"Total patients: {self.results.get('total_patients', 'N/A')}")
        print(f"Positive cases: {self.results.get('positive_cases', 'N/A')}")
        print(f"Negative cases: {self.results.get('negative_cases', 'N/A')}")
        print(f"Class imbalance ratio: {self.results.get('positive_cases', 0)/self.results.get('total_patients', 1):.3f}")

def main():
    """Main function to run the cervical cancer prediction system"""
    
    # Initialize the predictor
    predictor = CervicalCancerPredictor()
    
    # Load your data file
    file_path = r"C:\Users\Sikkandhar Jabbar\Desktop\uterine_cancer\cervical_cancer_data.csv"
    
    # Load data
    df = predictor.load_data(file_path)
    
    if df is not None:
        # Preprocess data
        df_processed = predictor.preprocess_data(df)
        
        # Feature engineering
        df_engineered = predictor.feature_engineering(df_processed)
        
        # Prepare features and target
        X, y = predictor.prepare_features_target(df_engineered)
        
        # Store dataset info in results
        predictor.results['positive_cases'] = int(y.sum())
        predictor.results['negative_cases'] = int(len(y) - y.sum())
        predictor.results['total_patients'] = int(len(y))
        
        # Feature selection
        X_selected = predictor.select_features(X, y, k=15)
        
        # Train models
        best_model = predictor.train_models(X_selected, y)
        
        # Feature importance
        feature_importance = predictor.get_feature_importance()
        
        # Save model and results
        saved_model_path = predictor.save_model()
        
        # Generate comprehensive report
        predictor.generate_report()
        
        # Example prediction
        print("\n" + "="*50)
        print("EXAMPLE PREDICTION")
        print("="*50)
        
        # Create example patient with ALL original features
        example_patient = {}
        for feature in predictor.all_feature_names:
            if feature in X.columns:
                example_patient[feature] = X[feature].median()
        
        try:
            prediction, probability = predictor.predict_single(example_patient)
            risk_level = "HIGH RISK" if prediction == 1 else "LOW RISK"
            print(f"Prediction: {risk_level}")
            print(f"Risk Probability: {probability:.4f}")
            
            # Risk interpretation
            if probability > 0.7:
                print("RECOMMENDATION: Immediate medical consultation advised")
                print("ACTION: Schedule colposcopy and biopsy")
            elif probability > 0.5:
                print("RECOMMENDATION: Further investigation recommended")
                print("ACTION: Repeat Pap smear in 3-6 months")
            elif probability > 0.3:
                print("RECOMMENDATION: Regular monitoring advised")
                print("ACTION: Annual screening recommended")
            else:
                print("RECOMMENDATION: Continue routine checkups")
                print("ACTION: Regular screening as per guidelines")
                
        except Exception as e:
            print(f"Prediction error: {e}")

if __name__ == "__main__":
    main()