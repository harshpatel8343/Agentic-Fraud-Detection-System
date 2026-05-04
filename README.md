# Agentic Fraud Detection & Investigation System

A full end-to-end fraud detection pipeline built on 1.8 million real credit card transactions. It doesn't just flag suspicious transactions — it investigates them. The system ranks alerts using an explainable ML model, then deploys a team of LangGraph AI agents to write investigator-ready fraud reports grounded in academic research.

---

## The Problem

Fraud detection is not just a classification problem. In practice, a fraud team has a fixed daily review capacity — say 200 analysts reviewing 1,000 alerts. They need a system that:

1. **Ranks** transactions by fraud probability (not binary predict/no-predict)
2. **Explains** why each transaction looks suspicious with actual evidence
3. **Grounds** those explanations in research — not just model outputs
4. **Scales** from raw data to investigation-ready report without manual work

This project solves all four.

---

## How It Works

The pipeline has two distinct stages.

### Stage 1 — Detection (Notebook)

The notebook (`AgenticFraudDetection.ipynb`) handles everything from raw data to case files:

**Data Ingestion**
- Load 1.8M transactions from `fraudTrain.csv` and `fraudTest.csv`
- Strict train/test split using a pre-defined column — no data leakage

**Feature Engineering**
Four binary rule signals are engineered from raw transaction data:

| Rule | What it detects | How |
|------|----------------|-----|
| `rule_odd_hour` | Late-night transactions | Hour in 21-23 or 0-5 |
| `rule_user_amt_spike` | Amount outlier for this cardholder | Z-score vs cardholder's rolling history |
| `rule_high_velocity` | Rapid-fire transactions | 3+ transactions in a 60-minute window |
| `rule_far_distance` | Geographic anomaly | Haversine distance > 99.5th percentile (~135km) |

**Model Training**
Logistic regression is trained on the 4 rule columns. The model learns interpretable weights — the coefficient for each rule tells you exactly how much it contributes to the fraud score:

| Rule | Learned Weight | Meaning |
|------|---------------|---------|
| `rule_user_amt_spike` | **4.17** | Strongest signal — spending outliers are very predictive |
| `rule_odd_hour` | **2.78** | Strong — late-night timing correlates heavily with fraud |
| `rule_high_velocity` | **2.25** | Strong — burst activity suggests stolen card use |
| `rule_far_distance` | **0.065** | Very weak — geographic distance barely moves the needle |

**Evaluation**
Instead of accuracy (meaningless on 0.36% imbalanced data), the model is evaluated using Precision@K — the fraction of the top-K alerts that are actual fraud:

| Alert Queue Size (K) | Precision@K | Lift vs Random |
|---------------------|-------------|----------------|
| 200 | **43.0%** | ~119x |
| 1,000 | **14.7%** | ~40x |

In other words, if you review the top 200 alerts, nearly half of them are real fraud. Random selection would give you 0.36%.

**Escalation**
- Top 1,000 alerts → `outputs/escalate.csv` (immediate review queue)
- Next 4,000 alerts → `outputs/watchlist.csv` (monitoring queue)
- Top 200 alerts → 200 JSON case files in `outputs/cases/`

---

### Stage 2 — Investigation (Multi-Agent RAG)

The investigation stage takes each JSON case file and produces a full investigator report using LangGraph agents backed by FAISS vector search over 14 fraud research papers.

**The old approach:** One giant LLM prompt trying to do everything at once. Hard to debug. No evidence validation.

**The new approach:** A stateful LangGraph pipeline where four agents each do one job.

```
Case JSON (outputs/cases/case_XXXX.json)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│  Node 1 — Risk Analysis Agent      (no LLM)         │
│  Reads model weights, ranks triggered rules,        │
│  identifies primary fraud driver                    │
│  → writes: risk_analysis                            │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│  Node 2 — Research Retrieval Agent  (no LLM)        │
│  Generates rule-specific queries, searches FAISS    │
│  index (1,055 chunks from 14 papers), reranks       │
│  → writes: research_context                         │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│  Node 3 — Evidence QA Agent         (LLM call #1)   │
│  Checks if evidence strongly supports fraud,        │
│  flags weak signals (rule_far_distance = 0.065),    │
│  assesses false-positive risk                       │
│  → writes: evidence_review                          │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│  Node 4 — Final Report Agent        (LLM call #2)   │
│  Combines everything into a bullet-point report:    │
│  Case Summary · Risk Drivers · Research Support ·   │
│  Recommended Actions · Limitations                  │
│  → writes: final_report                             │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
         outputs/rag_results/graph_result_XXXX.txt
```

Two focused LLM calls instead of one monolithic prompt. Each intermediate result is visible in the shared state, making the pipeline easy to debug and improve one agent at a time.

---

## Key Results

- **1.8M transactions** processed
- **43% precision in the top-200 alert queue** (119x lift over random)
- **14.7% precision at 1,000 alerts** (~40x lift)
- **86 out of 200 escalated cases** confirmed as real fraud
- **1,055 research paper chunks** indexed in FAISS from 14 academic papers
- **2 LLM calls per case** (down from 1 monolithic call, better quality)

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data processing | Pandas, NumPy |
| ML model | Scikit-learn — Logistic Regression |
| PDF ingestion | LangChain + PyPDF |
| Text chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | SentenceTransformers — all-MiniLM-L6-v2 (384-dim) |
| Vector search | FAISS — IndexFlatIP with L2 normalization (cosine similarity) |
| Multi-agent orchestration | LangGraph |
| LLM | OpenAI GPT-4o-mini |
| Dashboard | Streamlit |
| Environment | python-dotenv |

---

## Project Structure

```
.
├── AgenticFraudDetection.ipynb     # Full pipeline: data → features → model → case files
├── app.py                          # Streamlit dashboard (6 tabs)
├── main.py                         # CLI: single / batch / build-index / graph modes
├── requirements.txt
├── pdfs/                           # 14 fraud research papers (indexed by FAISS)
├── faiss_store/                    # Pre-built FAISS index (ready to use)
│   ├── faiss.index
│   └── metadata.pkl
├── outputs/
│   ├── cases/                      # 200 JSON case files (top-200 escalated alerts)
│   ├── rag_results/                # LangGraph / RAG investigation reports
│   ├── escalate.csv                # Top 1,000 alerts
│   └── watchlist.csv               # Next 4,000 alerts
└── src/
    ├── data_loader.py              # Load PDFs with LangChain PyPDFLoader
    ├── embedding.py                # Chunk + embed with SentenceTransformer
    ├── vectorstore.py              # FAISS index: build, save, load, query
    ├── query_generator.py          # Rule-based query generation (if/else per rule)
    ├── retriever.py                # Retrieve + rerank FAISS results
    ├── prompt_builder.py           # Build LLM prompt (original single-agent mode)
    ├── llm_reviewer.py             # OpenAI API call utility
    ├── rag_pipeline.py             # Original single-agent orchestrator
    ├── agents/
    │   ├── risk_agent.py           # Node 1: deterministic risk scoring
    │   ├── research_agent.py       # Node 2: FAISS retrieval (closure over vector store)
    │   ├── evidence_qa_agent.py    # Node 3: LLM evidence validation with fallback
    │   └── final_report_agent.py   # Node 4: LLM synthesis
    └── graph/
        ├── state.py                # FraudGraphState TypedDict
        └── fraud_graph.py          # StateGraph builder and compiler
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/harshpatel8343/Agentic-Fraud-Detection-System.git
cd Agentic-Fraud-Detection-System
```

**2. Create a virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.venv\Scripts\activate         # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add your OpenAI API key**

Create a `.env` file in the project root:
```
OPENAI_KEY=sk-your-key-here
```

**5. The FAISS index is already built** (included in the repo under `faiss_store/`). If you want to rebuild it from the PDFs:
```bash
python main.py --mode build-index
```

---

## Running the Dashboard

```bash
streamlit run app.py
```

The dashboard opens in your browser with 6 tabs:

| Tab | What it shows |
|-----|--------------|
| Overview | Project summary, pipeline diagram, KPI cards |
| Model Performance | Precision@K table and lift charts |
| Rule Analytics | Per-rule trigger rates, fraud rates, distribution charts |
| Alert Queue | Filtered view of escalate.csv and watchlist.csv |
| Case Investigation | Select a case, view evidence, generate LLM report |
| LangGraph Workflow | Visual graph, agent descriptions, state diagram |

---

## Running from the CLI

**Single case — LangGraph workflow:**
```bash
python main.py --mode graph --case outputs/cases/case_00006.json
```

**Single case — original RAG pipeline:**
```bash
python main.py --mode single --case outputs/cases/case_00006.json
```

**Batch — run on all 200 cases:**
```bash
python main.py --mode batch
```

**Rebuild FAISS index:**
```bash
python main.py --mode build-index
```

---

## Sample Investigation Report

Here is a real output generated by the LangGraph workflow for CASE-00006 (transaction of $780.19 at hour 23, z-score 6.97):

```
• Case Summary: Transaction of $780.19 at fraud_Predovic Inc flagged with risk score 0.999.
  Three rules triggered — amount spike (z=6.97), odd hour (23:00), high velocity (3 txns/60min).

• Main Risk Drivers:
  - rule_user_amt_spike [weight=4.17, High]: Z-score 6.97 — extreme outlier vs cardholder baseline
  - rule_odd_hour [weight=2.78, Medium]: Transaction at hour 23 — suspicious window 21-23
  - rule_high_velocity [weight=2.25, Medium]: 3 transactions in prior 60 minutes

• Research Support:
  - Source 1: Fraud detection relies on aggregate cardholder behavior, not single transaction data
  - Source 4: Per-cardholder profiling is essential for detecting spending anomalies

• Recommended Actions:
  - Contact cardholder to verify the transaction
  - Monitor card for additional anomalous activity

• Limitations:
  - Evidence is strong but legitimate high-value late-night purchases do occur
  - Model does not account for cardholder-reported travel or special events
```

---

## Why Not Fine-Tune an LLM?

Short answer: it wouldn't help here.

The task is grounded summarization over structured evidence — the LLM already knows how to do this. Fine-tuning would require hundreds of hand-labeled ideal reports, is expensive, and would likely hurt RAG performance by baking in memorized patterns instead of following the retrieved context. The right tool for this problem is prompting + retrieval, not weight updates.

---

## Dataset

The project uses the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle (Sparkov simulation). The raw CSV files are not included in this repo due to their size (~500MB combined). Download them from Kaggle and update the paths in the notebook before running Stage 1.
