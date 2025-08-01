# ==============================================================================
# Appendix A: Full Project Codebase for Phish-VQC
# ==============================================================================

# --- 1. Environment Setup ---
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import time
from urllib.parse import urlparse, urlsplit

# Scikit-learn for classical ML and preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Qiskit for Quantum ML
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import Sampler
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_machine_learning.exceptions import QiskitMachineLearningError

# UCI ML Repo for data fetching
from ucimlrepo import fetch_ucirepo

# Set a random seed for reproducibility
np.random.seed(42)

# --- 2. Data Loading and Feature Selection ---
print("Fetching dataset from UCI Repository...")
try:
    phiusiil_phishing_url = fetch_ucirepo(id=967)
    X_raw = phiusiil_phishing_url.data.features
    y_raw = phiusiil_phishing_url.data.targets
    # The dataset uses 1 for legitimate, 0 for phishing. We will stick to this.
    print("Dataset fetched successfully.")
except Exception as e:
    print(f"Failed to fetch dataset. Please check your internet connection or the UCI repository status. Error: {e}")
    exit()

# Based on correlation analysis (as described in Section 3.2), we select 32 features.
# This list is derived from a separate analysis script for brevity.
selected_features =

# For simplicity in this script, we'll use a subset of numerical features that are readily available.
# A full implementation would require encoding categorical features like 'TLD'.
# Let's select a smaller, purely numerical subset for this demonstration code to run smoothly.
numerical_features_for_demo =
num_features = len(numerical_features_for_demo)
print(f"\nUsing a subset of {num_features} numerical features for this demonstration.")

X = X_raw[numerical_features_for_demo]
y = y_raw.values.ravel()

# --- 3. Data Preprocessing ---
# Scale features to the range  for quantum encoding
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split data into training and testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.20, random_state=42, stratify=y)

print(f"\nData preprocessed and split:")
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# --- 4. Classical Model Benchmarking ---
print("\n--- Benchmarking Classical Models ---")

# a) Random Forest
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
start_time = time.time()
rf_model.fit(X_train, y_train)
rf_training_time = time.time() - start_time
y_pred_rf = rf_model.predict(X_test)

print(f"RF Training Time: {rf_training_time:.2f} seconds")
print("RF Performance:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_rf):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_rf):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_rf):.4f}")

# b) Support Vector Machine
print("\nTraining Support Vector Machine Classifier...")
svm_model = SVC(kernel='rbf', C=1.0, random_state=42)
start_time = time.time()
svm_model.fit(X_train, y_train)
svm_training_time = time.time() - start_time
y_pred_svm = svm_model.predict(X_test)

print(f"SVM Training Time: {svm_training_time:.2f} seconds")
print("SVM Performance:")
print(f"  Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred_svm):.4f}")
print(f"  Recall: {recall_score(y_test, y_pred_svm):.4f}")
print(f"  F1-Score: {f1_score(y_test, y_pred_svm):.4f}")

# --- 5. Quantum Model (VQC) Implementation ---
print("\n--- Implementing Variational Quantum Classifier ---")
# For demonstration purposes, we will use a smaller subset of the data
# as simulating a large dataset is computationally intensive.
num_train_samples_q = 100
num_test_samples_q = 25

X_train_q = X_train[:num_train_samples_q]
y_train_q = y_train[:num_train_samples_q]
X_test_q = X_test[:num_test_samples_q]
y_test_q = y_test[:num_test_samples_q]

print(f"Using a smaller dataset for VQC demonstration:")
print(f"Quantum training set size: {len(X_train_q)}")
print(f"Quantum testing set size: {len(X_test_q)}")

# a) Define VQC Architecture
feature_map = ZZFeatureMap(feature_dimension=num_features, reps=2, entanglement='linear')
ansatz = RealAmplitudes(num_qubits=num_features, reps=3)
optimizer = COBYLA(maxiter=100)
sampler = Sampler()

# Callback function to observe training progress
objective_func_vals =
def callback_graph(weights, obj_func_eval):
    objective_func_vals.append(obj_func_eval)
    print(f"Iteration {len(objective_func_vals)}: Cost = {obj_func_eval:.4f}", end='\r')

# b) Instantiate and Train VQC
vqc = VQC(
    sampler=sampler,
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
    callback=callback_graph
)

print("\nTraining VQC... (This will take a significant amount of time)")
start_time = time.time()
vqc.fit(X_train_q, y_train_q)
vqc_training_time = time.time() - start_time

print(f"\nVQC Training Time: {vqc_training_time:.2f} seconds")

# Plot the training progress
plt.figure(figsize=(10, 6))
plt.title("VQC Training Progress")
plt.plot(range(len(objective_func_vals)), objective_func_vals, label="Cost Function")
plt.xlabel("Optimization Iteration")
plt.ylabel("Cost")
plt.legend()
plt.grid(True)
plt.show()

# c) Evaluate VQC
print("\nEvaluating VQC Performance...")
try:
    y_pred_vqc = vqc.predict(X_test_q)
    print("VQC Performance:")
    print(f"  Accuracy: {accuracy_score(y_test_q, y_pred_vqc):.4f}")
    print(f"  Precision: {precision_score(y_test_q, y_pred_vqc, zero_division=0):.4f}")
    print(f"  Recall: {recall_score(y_test_q, y_pred_vqc, zero_division=0):.4f}")
    print(f"  F1-Score: {f1_score(y_test_q, y_pred_vqc, zero_division=0):.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test_q, y_pred_vqc)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Phishing', 'Legitimate'], yticklabels=['Phishing', 'Legitimate'])
    plt.title('VQC Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()

except QiskitMachineLearningError as e:
    print(f"Could not evaluate VQC. This might happen if the model did not converge well. Error: {e}")


# --- 6. Real-Time Prediction Function ---
print("\n--- Real-Time URL Prediction Function ---")

def extract_features_from_url(url):
    """
    A simplified feature extractor for demonstration.
    This should be expanded to match the 32 features used in the full paper.
    """
    features = {}
    parsed_url = urlparse(url)
    
    # Extract features matching the demo set
    features = len(url)
    features = len(parsed_url.netloc)
    features['HostnameLength'] = len(parsed_url.hostname if parsed_url.hostname else "")
    features['PathLength'] = len(parsed_url.path)
    features['QueryLength'] = len(parsed_url.query)
    
    sensitive_words = ['secure', 'login', 'signin', 'bank', 'account', 'password']
    features = sum(word in url.lower() for word in sensitive_words)
    
    # Placeholder values for other features
    features['PctExtHyperlinks'] = 0.5 # Dummy value
    features = 0.5 # Dummy value
    features = 0.1 # Dummy value

    # Return as a pandas DataFrame row
    return pd.DataFrame([features], columns=numerical_features_for_demo)


def predict_url(input_url, vqc_model, scaler_obj):
    """
    Takes a URL string, extracts features, scales them, and predicts
    if it is phishing or legitimate using the trained VQC model.
    """
    print(f"\nAnalyzing URL: {input_url}")
    
    # 1. Extract features
    try:
        feature_vector = extract_features_from_url(input_url)
    except Exception as e:
        return f"Could not parse URL. Error: {e}"

    # 2. Scale features
    scaled_vector = scaler_obj.transform(feature_vector)
    
    # 3. Predict using the VQC model
    try:
        prediction = vqc_model.predict(scaled_vector)
        result = 'Legitimate' if prediction == 1 else 'Phishing'
        return f"Prediction: The URL is likely {result}."
    except QiskitMachineLearningError as e:
        return f"Prediction failed. The VQC model may not be trained properly. Error: {e}"
    except Exception as e:
        return f"An unexpected error occurred during prediction: {e}"

# --- Example Usage ---
# Note: The VQC model must be successfully trained for this to work.
test_url_legit = "https://www.google.com/search?q=quantum+computing"
test_url_phish = "http://secure-login-update-account.com/paypal.html"

print(predict_url(test_url_legit, vqc, scaler))
print(predict_url(test_url_phish, vqc, scaler))

print("\n--- End of Script ---")