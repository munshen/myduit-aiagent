# MyDuit AI Agent
**An AI-powered multi-agent financial analysis system for stock research, automated company summarization, news sentiment extraction, and forecasting — powered by Google Gemini.**

---

## ⭐ Overview

MyDuit AI Agent is a multi-agent financial intelligence system designed to:

- Fetch historical market data
- Extract and summarize financial news
- Retrieve and summarize company filings (10-K / 10-Q)
- Analyze fundamentals
- Perform sentiment analysis
- Produce a complete AI-generated final assessment

This project demonstrates modern agentic AI architectures using multiple specialized agents.

---

# 📦 1. Installation & Setup (Beginner-Friendly)

Follow these steps carefully.

---

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/munshen/myduit-aiagent.git

cd myduit-aiagent
```

---

## 2️⃣ Check Python Version (Required: Python 3.10–3.12)

```bash
python --version
```

If not installed: https://www.python.org/downloads/

---

## 3️⃣ Create a Virtual Environment

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If you get a script execution error:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate again:

```powershell
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

You should now see:

```
(venv)
```

---

## 4️⃣ Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If any package fails to install:

```bash
pip install google-generativeai
pip install yfinance
pip install sec-edgar-downloader
pip install pandas requests matplotlib
```

---

## 5️⃣ Set Your Google Gemini API Key

### Step 1 — Get API Key
Go to:
https://aistudio.google.com/app/apikey

### Step 2 — Export API Key

#### Windows (PowerShell)

```powershell
$env:GOOGLE_API_KEY="YOUR_ACTUAL_GOOGLE_API_KEY"
```

Check:

```powershell
echo $env:GOOGLE_API_KEY
```

#### macOS / Linux

```bash
export GOOGLE_API_KEY="YOUR_ACTUAL_GOOGLE_API_KEY"
```

Make it permanent:

```bash
echo 'export GOOGLE_API_KEY="YOUR_ACTUAL_GOOGLE_API_KEY"' >> ~/.bashrc
```

---

# 🛰 2. Running the Project

Run the full intelligent multi-agent pipeline:

```bash
python test_pipeline.py
```

This triggers:

MarketDataAgent → Downloads historical stock price data

NewsAgent → Fetches & summarizes financial news

FilingsAgent → Retrieves SEC filings

FundamentalsAgent → Extracts basic financial metrics

AnalysisAgent → Uses Gemini to create the final decision report

Output file:

```
analysis_<TICKER>.json
```

Example:

```
analysis_AAPL.json
```

---

# 🧠 3. Project Architecture

```
myduit-aiagent/
│
├── agents/
│ ├── market_agent.py
│ ├── news_agent.py
│ ├── filings_agent.py
│ ├── fundamentals_agent.py
│ └── analysis_agent.py
│
├── utils/
│ ├── helpers.py
│ └── logger.py
│
├── test_pipeline.py
├── requirements.txt
└── README.md
```

### Agent Overview

| Agent | Description |
|-------|-------------|
| MarketDataAgent | Downloads historical price data |
| NewsAgent | Fetches & summarizes financial news |
| FilingsAgent | Retrieves and summarizes SEC filings |
| FundamentalsAgent | Basic company financials |
| AnalysisAgent | Combines everything using Gemini |

---

# 🧩 4. Features & Concepts Implemented

This project uses at least three required agent concepts:

✔ Multi-Agent Orchestration
✔ Tool Use
✔ LLM Reasoning & Prompt Chaining
✔ Memory / Data Passing

---

# 🧪 5. How to Modify

## Change the stock symbol

Edit `test_pipeline.py`:

```python
ticker = "AAPL"
```

Replace with:

```python
ticker = "TSLA"
ticker = "GOOGL"
ticker = "MSFT"
ticker = "NVDA"
ticker = "AMZN"
```

---

# ⚙ 6. Troubleshooting

## ❗ “module 'google.generativeai' has no attribute 'responses'”
```bash
pip install --upgrade google-generativeai
```

## ❗ “CIK not found”
Non-US companies do not have SEC filings.

## ❗ “Invalid API Key”
```powershell
echo \$env:GOOGLE_API_KEY
```

---

# 🎉 Done!

Last edited: 27 Nov 2025
