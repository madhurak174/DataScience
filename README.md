# Data Science Projects

A collection of beginner-friendly data science and machine learning exercises using Python, Jupyter notebooks, and Streamlit. The repository includes regression examples, datasets for practice, and small interactive apps.

## What's included

- **Jupyter notebooks:** K-nearest neighbors, simple and multiple linear regression, and polynomial regression exercises.
- **Streamlit apps:** regression demos (`linearRegression.py`, `polynomialReggresion.py`), widget examples (`streamlitControlls.py`), and Ollama-powered chat apps (`app.py`, `cppApp.py`).
- **Datasets:** CSV files used by the notebooks and apps, including hotel prices, study hours and scores, salaries, and startup data.
- **C++ Q&A material:** `cppData.txt` and a retrieval-based question-answering app.

## Setup (Windows)

Use Python 3.10 or later. From the repository directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To open a notebook, start Jupyter:

```powershell
python -m pip install notebook
python -m notebook
```

## Run the Streamlit apps

Run each app from the repository directory:

```powershell
python -m streamlit run streamlitControlls.py
python -m streamlit run linearRegression.py
python -m streamlit run polynomialReggresion.py
python -m streamlit run app.py
python -m streamlit run cppApp.py
```

The regression apps ask you to upload a CSV file:

- `linearRegression.py`: upload `hotel_records.csv` (expects `Days_Before_Checkin` and `Room_Price_INR` columns).
- `polynomialReggresion.py`: upload `student_scores.csv` (expects `Hours` and `Scores` columns).

The two chat apps use Ollama and the `gemma2:2b` model. Install Ollama, then download the model before launching either app:

```powershell
ollama pull gemma2:2b
```

`cppApp.py` also downloads the `all-MiniLM-L6-v2` embedding model on its first run.

## Environment files

Python virtual environments and cache files are excluded through `.gitignore`. Create your own `.venv` locally; do not commit environment folders.
