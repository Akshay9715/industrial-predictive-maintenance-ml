# 🔧 Industrial Predictive Maintenance using Machine Learning

🚀 **Live Deployment:**  
👉 https://industrial-predictive-maintenance-ml.streamlit.app/

---

## 📌 Overview

This project implements an **AI-powered Industrial Predictive Maintenance System** designed to detect potential machine failures using real-world sensor data.

The system leverages machine learning and feature engineering techniques to:

- Predict equipment failure  
- Identify abnormal operating conditions  
- Support proactive maintenance decisions  
- Reduce downtime and operational risk  

The solution includes end-to-end ML modeling, anomaly detection, and real-time deployment using Streamlit.

---

## 🏭 Problem Statement

Industrial machines continuously generate sensor data such as:

- Air temperature  
- Process temperature  
- Rotational speed  
- Torque  
- Tool wear  

Unexpected failures can lead to:

- Production downtime  
- High repair costs  
- Energy inefficiencies  
- Safety risks  

This project builds a predictive system that learns patterns from historical machine data and identifies early signs of failure.

---

## 📊 Dataset

**Dataset:** AI4I Predictive Maintenance Dataset  

The dataset contains:

- 10,000+ machine observations  
- Structured sensor readings  
- Failure labels  
- Different machine types  

**Target Variable:**

- `Target` → Machine Failure  
  - `0` = No Failure  
  - `1` = Failure  

---

## ⚙️ Approach

### 1️⃣ Data Preprocessing

- Removed non-informative identifiers  
- Encoded categorical features  
- Scaled numerical features using `StandardScaler`  
- Checked class imbalance  

---

### 2️⃣ Feature Engineering (Industrial Focus)

To simulate real-world predictive maintenance systems, the following domain-inspired features were created:

- **Temperature Difference**  
  `Process temperature - Air temperature`

- **Torque to RPM Ratio**  
  Represents mechanical load intensity

- **Wear-Torque Interaction**  
  Captures combined mechanical stress

These engineered features improved model performance and interpretability.

---

### 3️⃣ Modeling

**Primary Model:** Random Forest Classifier  

Why Random Forest?

- Robust to noisy industrial data  
- Handles nonlinear interactions  
- Provides feature importance insights  

**Evaluation Metrics:**

- Precision  
- Recall  
- F1-score  
- ROC-AUC  

---

### 4️⃣ Anomaly Detection

To simulate real-world monitoring systems:

- Implemented `Isolation Forest`  
- Identified abnormal operating patterns  
- Compared unsupervised anomalies with labeled failures  

This mimics AI + IoT monitoring systems used in smart factories.

---

## 📈 Results

- Achieved strong ROC-AUC for failure prediction  
- Identified key contributors to machine failure  
- Demonstrated how engineered stress indicators improve detection accuracy  
- Successfully deployed model for real-time prediction  

---

## 🖥 Deployment

The model is deployed using **Streamlit**, enabling:

- Real-time sensor input  
- Instant failure prediction  
- Failure probability score  
- Risk level indicator (Low / Medium / High)  

🔗 **Live App:**  
https://industrial-predictive-maintenance-ml.streamlit.app/

---

## 🛠 Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib / Seaborn  
- Streamlit  
- Joblib  

---

## 📁 Project Structure

industrial-predictive-maintenance-ml/
│
├── app.py
├── predictive_maintenance_model.pkl
├── scaler.pkl
├── predictive_maintenance.ipynb
├── requirements.txt
└── README.md


---

## 🧠 Key Learnings

- Importance of domain-aware feature engineering  
- Handling structured industrial sensor data  
- Preventing data leakage in predictive systems  
- Building end-to-end ML pipelines  
- Deploying models for real-time decision support  

---

## 🎯 Industrial Relevance

This project demonstrates practical application of:

- Predictive Maintenance  
- AI for Industrial Automation  
- Sensor Data Modeling  
- Failure Risk Estimation  
- AI + IoT System Thinking  

Such systems are widely used in:

- Smart manufacturing  
- Energy systems  
- Water treatment plants  
- Process optimization industries  

---

## 👨‍💻 Author

**Akshay Choudhary**  
B.Tech Biotechnology | Applied Machine Learning & AI  
National Institute of Technology, Rourkela  

---

⭐ If you found this project useful, consider starring the repository!

## 📁 Project Structure

