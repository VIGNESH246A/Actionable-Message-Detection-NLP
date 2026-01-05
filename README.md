# 📩 Actionable Message Detection using NLP & Machine Learning

## 📌 Project Overview
Organizations receive thousands of customer messages daily through emails, chats, and social media. However, not all messages require a response.

This project builds an NLP-based classification system that automatically detects whether a customer message is:

- 🔴 **Actionable** → Requires a response
- 🟢 **Non-Actionable** → Informational / No response needed

The system helps customer support teams prioritize messages, reduce response backlog, and improve efficiency.

---

## 🎯 Problem Statement
Traditional customer service systems struggle to quickly identify which messages require immediate attention. Manual filtering is time-consuming and inefficient.

**Goal:**  
Automatically classify incoming messages as **Actionable (1)** or **Non-Actionable (0)** using NLP and ML/DL techniques.

---

## 🧠 Solution Approach
The project follows an end-to-end NLP pipeline:

### 1. Text Preprocessing
- Lowercasing
- Removing URLs, punctuation, special characters
- Stopword removal
- Lemmatization

### 2. Feature Extraction
- Bag of Words (CountVectorizer)
- TF-IDF Vectorizer

### 3. Machine Learning Models
- Logistic Regression
- Random Forest (with feature importance)

### 4. Deep Learning Model
- LSTM with word embeddings

### 5. Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

### 6. Deployment
- Interactive Streamlit web application

---

## 📂 Project Structure
```
NLP_Project/
│
├── data/
│   ├── messages_base.csv
│   └── messages_cleaned.csv
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   ├── random_forest_model.pkl
│   └── lstm_model.h5
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_text_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_ml_models.ipynb
│   ├── 05_lstm_model.ipynb
│   └── 06_evaluation.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 📊 Dataset Description
**Format:** CSV

**Columns Used:**
- `message` → Text content of the message
- `label`
  - `1` → Actionable
  - `0` → Non-Actionable

**Example Messages:**

| Message | Label |
|---------|-------|
| My order has not arrived yet | 1 |
| Thanks for your quick support | 0 |

---

## 🧪 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 |
| LSTM | 1.00 | 1.00 | 1.00 | 1.00 |

⚠️ **Note:**  
Perfect performance is due to the structured, template-based nature of the dataset. In real-world noisy data, performance would vary.

---

## 🖥️ Streamlit Application
The Streamlit app allows users to:

- Enter a customer message
- Select a prediction model
- View classification result
- See confidence score and detected keywords

### ▶️ Run the App
```bash
streamlit run app.py
```

Then open the application in your browser:
```
http://localhost:8501
```

---

## 🛠️ Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- TensorFlow / Keras
- SpaCy / NLTK
- Streamlit
- Joblib

---

## 🧠 Key Learnings
- Practical NLP preprocessing techniques
- Feature extraction using TF-IDF and Bag of Words
- Comparison of Machine Learning vs Deep Learning approaches
- Importance of training data coverage in NLP models
- Model explainability using feature importance
- End-to-end Machine Learning project deployment

---

## 📌 Business Use Cases
- Customer support ticket prioritization
- Email classification and filtering
- Social media monitoring
- CRM message routing
- Helpdesk automation

---

## 🚀 Future Improvements
- Add more diverse real-world customer data
- Support multilingual messages
- Integrate transformer-based models (BERT)
- Deploy on cloud platforms (Streamlit Cloud / AWS)
- Add confidence calibration and advanced explainability

---

## 👤 Author
**Vignesh**  
Aspiring AI/ML Engineer

---

## ⭐ Acknowledgement
This project was built as part of a hands-on learning journey in **Natural Language Processing, Machine Learning, and Deep Learning**.

---

## 📬 Feedback
Feel free to suggest improvements or enhancements!