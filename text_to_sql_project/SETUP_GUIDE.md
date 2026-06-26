# 🚀 Text-to-SQL Project — Setup Guide

## What This Project Does

A Streamlit web app where you select a database, type a question in plain English, and it generates + runs a SQL query using **Google Gemini 2.5 Flash**. The project also includes custom-trained encoder-decoder and T5 models for SQL generation.

---

## 📁 Final Project Structure

```
text_to_sql_project/
│
├── app.py                      ← Streamlit UI (main entry point)
├── inference.py                ← CLI inference with custom Encoder-Decoder model
├── inference_t5.py             ← CLI inference with custom T5 model
├── train_model.py              ← Train the Encoder-Decoder model
├── train_t5.py                 ← Train the T5 model
├── train_preprocessing.py      ← Preprocess Spider dataset
├── evaluate.py                 ← Evaluation logic (BLEU + clause matching)
├── print_evaluation.py         ← Print evaluation results + charts
├── database_listing.py         ← Export all DB schemas to Excel
├── schema_utils.py             ← Draw DB relationship graphs
├── file_utils.py               ← CSV/XLSX file upload helper
├── requirements.txt            ← All dependencies
├── .env                        ← Your Gemini API key (keep secret!)
│
├── preprocess/
│   ├── __init__.py
│   ├── schema_parser.py        ← Parses tables.json into schema dicts
│   ├── preprocessor.py         ← Tokenize, lemmatize, schema-linking
│   └── data_loader.py          ← Loads Spider dataset + generates schema tokens
│
├── model/
│   ├── __init__.py
│   ├── vocab_builder.py        ← Vocabulary class (token ↔ index)
│   ├── text2sql_model.py       ← Encoder + Attention + Decoder (GRU-based)
│   ├── text2sql_model_wrapper.py ← Text2SQLModel combining Enc+Dec
│   └── t5model.py              ← Custom T5 config model
│
├── utils/
│   ├── __init__.py
│   ├── query_predictor.py      ← Gemini API call + SQL execution ← CORE
│   └── db_manager.py           ← Create/manage SQLite databases
│
├── dataloader/
│   ├── __init__.py
│   └── text2sql_dataset.py     ← PyTorch Dataset + collate_fn
│
├── data/
│   ├── tables.json             ← Spider schema file (download below)
│   ├── train_spider.json       ← Spider training set
│   ├── dev.json
│   └── test.json
│
├── database/                   ← Spider SQLite databases (download below)
│   ├── car_1/car_1.sqlite
│   ├── concert_singer/concert_singer.sqlite
│   └── ... (200+ databases)
│
└── saved_models/               ← Created after training
    ├── vocab.pkl
    ├── best_model.pt
    └── best_t5_model.pt
```

---

## ✅ Step-by-Step Setup

### Step 1 — Install Python 3.10+

Make sure you have Python 3.10 or 3.11 installed.

```bash
python --version
```

---

### Step 2 — Create a Virtual Environment

```bash
# Navigate to your project folder
cd text_to_sql_project

# Create venv
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

Then download the NLTK data needed by the preprocessor:

```python
# Run this once in Python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('stopwords')
```

Or just run this in your terminal:

```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt'); nltk.download('stopwords')"
```

---

### Step 4 — Download the Spider Dataset

The `data/` folder and `database/` folder come from the **Spider dataset**.

1. Go to: https://yale-nlp.github.io/spider/
2. Download the dataset ZIP
3. Extract and copy:
   - `tables.json` → `data/tables.json`
   - `train_spider.json` → `data/train_spider.json`
   - `dev.json` → `data/dev.json`
   - `test.json` → `data/test.json`
   - The entire `database/` folder → `database/`

---

### Step 5 — Set Up Your Gemini API Key

1. Go to: https://aistudio.google.com/app/apikey
2. Create a free API key
3. Open the `.env` file and replace the placeholder:

```
data_model=AIzaSy...your_actual_key_here
```

> ⚠️ Never share your `.env` file or commit it to GitHub. Add it to `.gitignore`.

---

### Step 6 — Run the App!

```bash
streamlit run app.py
```

Your browser will open at `http://localhost:8501`. You'll see:
- A dropdown to select any Spider database
- The database schema shown in the sidebar
- A text box to type your question
- The generated SQL + query results

---

## 🏋️ Optional: Train the Custom Models

You only need to do this if you want to use the custom models (not needed for the Gemini-powered app).

```bash
# Train the Encoder-Decoder model
python train_model.py

# Train the T5 model  
python train_t5.py
```

Trained models will be saved in `saved_models/`.

---

## 📊 Evaluation

```bash
python print_evaluation.py
```

This shows BLEU scores and clause-matching accuracy with charts.

---

## 🔍 CLI Inference (without the UI)

```bash
# Using the custom Encoder-Decoder model (requires training first)
python inference.py

# Using the custom T5 model (requires training first)
python inference_t5.py
```

---

## ❓ Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: No module named 'google.genai'` | Run `pip install google-genai` |
| `ModuleNotFoundError: No module named 'streamlit'` | Run `pip install streamlit` |
| `FileNotFoundError: data/tables.json` | Download Spider dataset (Step 4) |
| `LookupError: nltk wordnet` | Run the NLTK download commands in Step 3 |
| `Error executing query` in app | The SQL was invalid — rephrase your question |
| Sidebar shows empty schema | Check that the `database/` folder exists with `.sqlite` files |
| `.env` key not loading | Make sure `.env` is in the project root (same folder as `app.py`) |

---

## 📌 Key Things for Your Resume

When describing this project, you can say:

- Built a **Text-to-SQL system** using **Google Gemini 2.5 Flash** via the Gemini API
- Developed a **Streamlit web interface** for interactive natural language database querying
- Implemented **custom encoder-decoder and T5 models** trained on the **Spider benchmark dataset**
- Applied **schema linking**, **lemmatization**, and **BLEU/clause-matching evaluation**
- Worked with **200+ SQLite databases** from the Spider dataset

---

## 📞 Tech Stack Summary

| Component | Technology |
|-----------|------------|
| UI | Streamlit |
| LLM inference | Google Gemini 2.5 Flash |
| Custom models | PyTorch (GRU Encoder-Decoder + T5) |
| Dataset | Spider (Yale) |
| Preprocessing | NLTK, regex |
| Databases | SQLite3 |
| Evaluation | BLEU score, clause matching |
