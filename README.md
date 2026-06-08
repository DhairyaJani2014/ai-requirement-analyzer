#  AI Requirement Analyzer

An intelligent tool that automatically extracts and structures 
software requirements from plain text using NLP and Deep Learning.

---

##  Problem Statement

When a client sends a requirement like:
> "I want an e-commerce website where users can register, login, 
browse products, add items to cart, make online payments and track orders."

A Business Analyst has to manually read and extract requirements. 
This tool does it **automatically** using AI.

---

##  What It Does

- Extracts **Functional Requirements**
- Identifies **Non-Functional Requirements**
- Suggests relevant **Modules**
- Recommends **Database Tables**
- Generates **User Stories** in Agile format

---

##  Tech Stack

| Component      | Technology        |
|----------------|-------------------|
| Language       | Python            |
| NLP            | NLTK              |
| Deep Learning  | PyTorch (LSTM)    |
| Web App        | Streamlit         |
| IDE            | Jupyter Notebook  |

---

##  Project Structure
ai_requirement_analyzer/
│
├── data/
│   ├── requirements.csv
│   ├── vocab.pkl
│   ├── X_tensor.pt
│   ├── y_module_tensor.pt
│   └── y_type_tensor.pt
│
├── models/
│   └── requirement_classifier.pth
│
├── 01_NLP_Pipeline.ipynb
├── 02_Dataset_Creation.ipynb
├── 03_Model_Training.ipynb
├── 04_User_Story_Generator.ipynb
└── app.py

---

## 🚀 How To Run

**1. Clone the repository**
```bash
git clone https://github.com/DhairyaJani2014/ai-requirement-analyzer.git
cd ai-requirement-analyzer
```

**2. Install dependencies**
```bash
pip install nltk torch streamlit
```

**3. Run the app**
```bash
streamlit run app.py
```

---

## 👨‍💻 Developer

**Dhairya Jani**  
AI & Machine Learning Enthusiast