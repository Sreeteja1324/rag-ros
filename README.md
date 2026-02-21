# 🔎 RAG-ROS — Retrieval-Augmented Generation App

An intelligent AI application built with Retrieval-Augmented Generation (RAG) that combines semantic search with large language models to deliver accurate, context-aware answers from custom data sources.

Built using Python and deployed with Streamlit.

---

## 🚀 Features

* 📚 Document ingestion and retrieval
* 🧠 Context-aware question answering
* ⚡ Zero-shot classification support
* 🔍 Semantic search over custom data
* 🖥️ Interactive web interface
* 📦 Lightweight and easy to deploy

---

## 🛠️ Tech Stack

* Python
* Streamlit
* Transformers (Hugging Face)
* PyTorch
* RAG architecture
* NLP models (BART / MNLI)

---

## 📂 Project Structure

```
rag-ros/
│
├── app.py                # Main Streamlit application
├── requirements.txt      # Dependencies
├── data/                 # Optional: knowledge base / documents
├── models/               # Optional: local models
└── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository

```
git clone https://github.com/Sreeteja1324/rag-ros.git
cd rag-ros
```

### 2️⃣ Create virtual environment (recommended)

```
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```
streamlit run app.py
```

The app will open in your browser at:

```
http://localhost:8501
```

---

## 🌐 Deployment

This app can be deployed easily using Streamlit Community Cloud.

---

## 📸 Demo

(Add screenshots here after deployment)

---

## 🎯 Use Cases

* Intelligent document search
* Customer support automation
* Knowledge base assistants
* Research tools
* AI chat over private data

---

## 👤 Author

**Sreeteja Cherkucherla**
Data Science Student

---

## ⭐ Future Improvements

* Support for multiple file formats
* Vector database integration
* LLM API support
* Conversation memory
* Authentication

---

## 📜 License

This project is open-source and available under the MIT License.
