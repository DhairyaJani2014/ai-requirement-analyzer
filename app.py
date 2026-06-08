import streamlit as st
import torch
import torch.nn as nn
import pickle
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title = "AI Requirement Analyzer",
    page_icon  = "📋",
    layout     = "wide"
)

# ─── CSS ───────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #F5F5F0;
        font-family: 'Georgia', serif;
    }
    
    /* Header */
    .main-header {
        background-color: #FFFFFF;
        padding: 20px 40px;
        border-bottom: 2px solid #E0E0E0;
        margin-bottom: 30px;
    }
    
    .main-title {
        color: #2C3E50;
        font-size: 32px;
        font-weight: bold;
        font-family: 'Georgia', serif;
    }
    
    .main-subtitle {
        color: #7F8C8D;
        font-size: 16px;
        font-family: 'Georgia', serif;
    }
    
    /* Cards */
    .result-card {
        background-color: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
    }
    
    .card-title {
        color: #2C3E50;
        font-size: 18px;
        font-weight: bold;
        border-bottom: 2px solid #E0E0E0;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    
    .card-item {
        color: #34495E;
        font-size: 14px;
        padding: 5px 0;
        border-bottom: 1px solid #F0F0F0;
    }

    /* Button */
    .stButton > button {
        background-color: #2C3E50;
        color: white;
        border: none;
        padding: 10px 30px;
        border-radius: 5px;
        font-size: 16px;
        font-family: 'Georgia', serif;
        width: 100%;
    }
    
    .stButton > button:hover {
        background-color: #34495E;
    }

    /* Text area */
    .stTextArea > div > div > textarea {
        background-color: #FFFFFF;
        border: 1px solid #E0E0E0;
        border-radius: 5px;
        font-family: 'Georgia', serif;
        font-size: 14px;
        color: #2C3E50;
    }

    /* Sidebar */
    .css-1d391kg {
        background-color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)

# ─── LSTM Model ────────────────────────────────────────────
class RequirementClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_modules, num_types):
        super(RequirementClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm      = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc_module = nn.Linear(hidden_dim, num_modules)
        self.fc_type   = nn.Linear(hidden_dim, num_types)

    def forward(self, x):
        embedded             = self.embedding(x)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        last_hidden          = hidden[-1]
        module_out           = self.fc_module(last_hidden)
        type_out             = self.fc_type(last_hidden)
        return module_out, type_out

# ─── Load Model and Vocab ──────────────────────────────────
@st.cache_resource
def load_model():
    vocab = pickle.load(open('data/vocab.pkl', 'rb'))
    model = RequirementClassifier(
        vocab_size  = len(vocab),
        embed_dim   = 32,
        hidden_dim  = 64,
        num_modules = 6,
        num_types   = 2
    )
    model.load_state_dict(torch.load(
        'models/requirement_classifier.pth',
        map_location=torch.device('cpu')
    ))
    model.eval()
    return model, vocab

model, vocab = load_model()

# ─── Labels ────────────────────────────────────────────────
module_labels = {
    0: 'Authentication',
    1: 'Product',
    2: 'Cart',
    3: 'Payment',
    4: 'Order',
    5: 'Non-Functional'
}

type_labels = {
    0: 'Functional',
    1: 'Non-Functional'
}

# ─── Helper Functions ──────────────────────────────────────
def text_to_numbers(text, vocab, max_len=10):
    text       = text.lower()
    text       = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens     = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    numbers    = []
    for token in tokens:
        if token in vocab:
            numbers.append(vocab[token])
        else:
            numbers.append(vocab['<UNK>'])
    if len(numbers) < max_len:
        numbers = numbers + [0] * (max_len - len(numbers))
    else:
        numbers = numbers[:max_len]
    return numbers

def generate_user_story(requirement, module):
    req = requirement.lower()
    req = re.sub(r'i want an ecommerce website where', '', req)
    req = re.sub(r'user can|admin can|system should|users can', '', req)
    req = req.strip()
    if module == 'Non-Functional':
        return f"As a system, I want to {req} so that performance is maintained."
    elif 'admin' in requirement.lower():
        return f"As an admin, I want to {req} so that I can manage the platform."
    else:
        return f"As a user, I want to {req} so that I can use the platform effectively."

def suggest_db_tables(keywords):
    table_mapping = {
        'user': 'Users', 'users': 'Users',
        'product': 'Products', 'products': 'Products',
        'order': 'Orders', 'orders': 'Orders',
        'payment': 'Payments', 'payments': 'Payments',
        'cart': 'Cart', 'delivery': 'Delivery',
        'review': 'Reviews', 'category': 'Categories',
        'register': 'Users', 'login': 'Users',
        'track': 'Delivery', 'search': 'Products'
    }
    tables = set()
    for ktype, word in keywords:
        if word in table_mapping:
            tables.add(table_mapping[word])
    for table in ['Users', 'Products', 'Orders', 'Payments']:
        tables.add(table)
    return list(tables)

def analyze_requirement(text):
    cleaned    = text.lower()
    cleaned    = re.sub(r'[^a-zA-Z\s]', '', cleaned)
    tokens     = word_tokenize(cleaned)
    stop_words = set(stopwords.words('english'))
    tokens     = [w for w in tokens if w not in stop_words]
    pos_tags   = pos_tag(tokens)
    keywords   = []
    for word, tag in pos_tags:
        if tag.startswith('NN'):
            keywords.append(('NOUN', word))
        elif tag.startswith('VB'):
            keywords.append(('VERB', word))

    sentences      = text.split(',')
    functional     = []
    non_functional = []
    modules_found  = set()
    user_stories   = []

    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) < 5:
            continue
        numbers     = text_to_numbers(sentence, vocab)
        tensor      = torch.tensor([numbers], dtype=torch.long)
        with torch.no_grad():
            module_pred, type_pred = model(tensor)
        module_idx  = torch.argmax(module_pred).item()
        type_idx    = torch.argmax(type_pred).item()
        module_name = module_labels[module_idx]
        type_name   = type_labels[type_idx]
        if type_name == 'Functional':
            functional.append(sentence)
        else:
            non_functional.append(sentence)
        if module_name != 'Non-Functional':
            modules_found.add(module_name)
        user_stories.append(generate_user_story(sentence, module_name))

    return {
        'functional_requirements'     : functional,
        'non_functional_requirements' : non_functional,
        'modules'                     : list(modules_found),
        'database_tables'             : suggest_db_tables(keywords),
        'user_stories'                : user_stories
    }

# ─── Sidebar Navigation ────────────────────────────────────
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📋 Analyzer", "ℹ️ About"]
)

# ─── Home Page ─────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown("""
    <div class='main-header'>
        <div class='main-title'>📋 AI Requirement Analyzer</div>
        <div class='main-subtitle'>
            Automatically extract requirements from plain text
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<h3 style='color: #555555;'>What does this tool do?</h3>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>✅ Requirements</div>
            <div class='card-item'>
                Automatically extracts Functional and 
                Non-Functional requirements from plain text.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>📦 Modules</div>
            <div class='card-item'>
                Identifies system modules like Authentication, 
                Payment, Cart, and Orders.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>📖 User Stories</div>
            <div class='card-item'>
                Generates professional user stories 
                in standard Agile format.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Get Started →"):
        st.info("Go to 📋 Analyzer from the left sidebar!")

# ─── Analyzer Page ─────────────────────────────────────────
elif page == "📋 Analyzer":
    st.markdown("""
    <div class='main-header'>
        <div class='main-title'>📋 Requirement Analyzer</div>
        <div class='main-subtitle'>
            Paste your client requirement below and click Analyze
        </div>
    </div>
    """, unsafe_allow_html=True)

    requirement = st.text_area(
        "Enter Requirement",
        placeholder = "Example: I want an ecommerce website where users can register, login, search products, place orders, pay online and track delivery.",
        height      = 150
    )

    if st.button("🔍 Analyze Requirement"):
        if requirement.strip() == "":
            st.warning("Please enter a requirement first!")
        else:
            with st.spinner("Analyzing..."):
                result = analyze_requirement(requirement)

            st.markdown("---")
            col1, col2 = st.columns(2)

            with col1:
                # Functional Requirements
                st.markdown("""
                <div class='result-card'>
                    <div class='card-title'>✅ Functional Requirements</div>
                """, unsafe_allow_html=True)
                for req in result['functional_requirements']:
                    st.markdown(f"<div class='card-item'>• {req}</div>",
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                # Modules
                st.markdown("""
                <div class='result-card'>
                    <div class='card-title'>📦 Modules</div>
                """, unsafe_allow_html=True)
                for mod in result['modules']:
                    st.markdown(f"<div class='card-item'>• {mod}</div>",
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with col2:
                # Non Functional Requirements
                st.markdown("""
                <div class='result-card'>
                    <div class='card-title'>⚠️ Non-Functional Requirements</div>
                """, unsafe_allow_html=True)
                if result['non_functional_requirements']:
                    for req in result['non_functional_requirements']:
                        st.markdown(f"<div class='card-item'>• {req}</div>",
                                    unsafe_allow_html=True)
                else:
                    st.markdown("<div class='card-item'>None detected</div>",
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                # Database Tables
                st.markdown("""
                <div class='result-card'>
                    <div class='card-title'>🗄️ Database Tables</div>
                """, unsafe_allow_html=True)
                for table in result['database_tables']:
                    st.markdown(f"<div class='card-item'>• {table}</div>",
                                unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # User Stories
            st.markdown("""
            <div class='result-card'>
                <div class='card-title'>📖 User Stories</div>
            """, unsafe_allow_html=True)
            for story in result['user_stories']:
                st.markdown(f"<div class='card-item'>• {story}</div>",
                            unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

# ─── About Page ────────────────────────────────────────────
elif page == "ℹ️ About":
    st.markdown("""
    <div class='main-header'>
        <div class='main-title'>ℹ️ About</div>
        <div class='main-subtitle'>AI Requirement Analyzer</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>📋 About This Tool</div>
            <div class='card-item'>
                AI Requirement Analyzer is an intelligent tool that 
                automatically extracts and structures software requirements 
                from plain text client descriptions.
            </div>
            <br>
            <div class='card-item'>
                It uses Natural Language Processing and Deep Learning 
                to understand requirements and generate structured outputs 
                including functional requirements, modules, database tables, 
                and user stories.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>🛠️ Technologies Used</div>
            <div class='card-item'>• Python</div>
            <div class='card-item'>• NLTK — Natural Language Processing</div>
            <div class='card-item'>• PyTorch — Deep Learning (LSTM Model)</div>
            <div class='card-item'>• Streamlit — Web Application</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class='result-card'>
            <div class='card-title'>👨‍💻 Developer</div>
            <div class='card-item'>Dhairy Jani</div>
            <div class='card-item'>AI & Machine Learning Enthusiast</div>
        </div>
        """, unsafe_allow_html=True)