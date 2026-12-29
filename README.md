# Assignment 1 & Mini Project 1

Complete deliverables for **Assignment 1: Prompt Design & Evaluation** and **Mini Project 1: AI Text Summarizer**.

## Files
- [`assignment_1_prompt_design_and_evaluation.md`](assignment_1_prompt_design_and_evaluation.md) — Core LLM concepts, prompt templates for 4 tasks, 10-example basic vs. improved comparison, error log & taxonomy, and Prompting vs. RAG vs. Fine-Tuning comparison.
- [`mini_project_1_ai_text_summarizer.ipynb`](mini_project_1_ai_text_summarizer.ipynb) — Working Hugging Face `transformers` notebook (`google/flan-t5-base` default, toggleable to `facebook/bart-large-cnn`) with input validation, length control, token-aware chunking + hierarchical map-reduce for long inputs, 5 factual-accuracy evaluation examples, charts, and CSV/JSON export.
- [`requirements.txt`](requirements.txt) — Python dependencies for running the notebook locally.

## How to Run the Notebook

### Option A: Google Colab (Recommended — Fastest, No Local Setup)
1. Go to [Google Colab](https://colab.research.google.com/) and upload `mini_project_1_ai_text_summarizer.ipynb`.
2. In the first code cell (imports cell), uncomment the `!pip install -q ...` line so `rouge-score` is also installed (other packages are usually pre-installed).
3. *(Optional)* Switch runtime to **T4 GPU** (`Runtime → Change runtime type → T4 GPU`) for faster inference.
4. Click **Runtime → Run all**.
5. Download `summarizer_evaluation_results.csv` and `summarizer_evaluation_results.json` from the Colab file pane and complete the `human_*` grading columns using the printed Key Facts Checklists.

### Option B: Local Setup (Python 3.10–3.12 Recommended)
> **Note:** Your system currently has Python 3.14.3 with only `pip` installed. PyTorch wheels typically lag behind the newest Python release, so using Python 3.11 or 3.12 in a virtual environment (or Google Colab) is strongly recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook mini_project_1_ai_text_summarizer.ipynb
```
