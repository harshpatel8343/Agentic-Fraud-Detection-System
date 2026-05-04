import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pathlib import Path
from collections import defaultdict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

LANGGRAPH_AVAILABLE = False
RAG_AVAILABLE = False

try:
    from src.graph.fraud_graph import build_fraud_graph
    from src.vectorstore import FaissVectorStore
    LANGGRAPH_AVAILABLE = True
except Exception:
    pass

try:
    from src.rag_pipeline import RAGPipeline
    RAG_AVAILABLE = True
except Exception:
    pass

st.set_page_config(
    page_title="Multi-Agent Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)


# ── Helper functions ──────────────────────────────────────────────

@st.cache_data
def load_case_files():
    cases_dir = Path("outputs/cases")
    if not cases_dir.exists():
        return []
    return sorted([f.name for f in cases_dir.glob("case_*.json")])


@st.cache_data
def load_all_cases():
    cases_dir = Path("outputs/cases")
    if not cases_dir.exists():
        return []
    cases = []
    for f in sorted(cases_dir.glob("case_*.json")):
        try:
            cases.append(json.loads(f.read_text()))
        except Exception:
            pass
    return cases


def load_case_json(case_path: str) -> dict:
    with open(case_path) as f:
        return json.load(f)


@st.cache_data
def load_alert_csv(path: str):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def extract_case_number(filename: str) -> str:
    return filename.replace("case_", "").replace(".json", "")


def find_report_for_case(case_number: str):
    graph_path = Path(f"outputs/rag_results/graph_result_{case_number}.txt")
    rag_path   = Path(f"outputs/rag_results/rag_result_{case_number}.txt")
    if graph_path.exists():
        return str(graph_path), "LangGraph"
    if rag_path.exists():
        return str(rag_path), "RAG Pipeline"
    return None, None


def load_report(path: str) -> str:
    try:
        return Path(path).read_text()
    except Exception:
        return None


def save_report(case_number: str, report_text: str, mode: str = "graph") -> str:
    os.makedirs("outputs/rag_results", exist_ok=True)
    prefix = "graph_result" if mode == "graph" else "rag_result"
    path = f"outputs/rag_results/{prefix}_{case_number}.txt"
    Path(path).write_text(report_text)
    return path


@st.cache_data
def compute_rule_analytics(cases_json: str):
    cases = json.loads(cases_json)
    rules = ["rule_user_amt_spike", "rule_odd_hour", "rule_high_velocity", "rule_far_distance"]
    rows = []
    for rule in rules:
        triggered    = [c for c in cases if rule in c.get("rules_triggered", [])]
        actual_fraud = [c for c in triggered if c.get("ground_truth_is_fraud") == 1]
        rate         = len(actual_fraud) / len(triggered) if triggered else 0
        rows.append({
            "Rule":             rule,
            "Triggered Cases":  len(triggered),
            "Actual Fraud":     len(actual_fraud),
            "Fraud Rate":       f"{rate:.1%}"
        })
    return pd.DataFrame(rows)


@st.cache_data
def compute_rules_count_distribution(cases_json: str):
    cases = json.loads(cases_json)
    dist = defaultdict(lambda: {"total": 0, "fraud": 0})
    for c in cases:
        count = c.get("rules_triggered_count", 0)
        dist[count]["total"] += 1
        if c.get("ground_truth_is_fraud") == 1:
            dist[count]["fraud"] += 1
    rows = []
    for count in sorted(dist.keys()):
        total = dist[count]["total"]
        fraud = dist[count]["fraud"]
        rows.append({
            "Rules Triggered": count,
            "Total Cases":     total,
            "Actual Fraud":    fraud,
            "Fraud Rate":      f"{fraud/total:.1%}" if total > 0 else "N/A"
        })
    return pd.DataFrame(rows)


def run_langgraph_summary(case: dict):
    api_key = os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_KEY not found in .env file.")
    vector_store = FaissVectorStore(persist_dir="faiss_store")
    if not vector_store.index_exists():
        raise FileNotFoundError("FAISS index not found. Run: python main.py --mode build-index")
    vector_store.load()
    app = build_fraud_graph(vector_store)
    final_state = app.invoke({"case": case})
    return final_state["final_report"], "graph"


def run_fallback_rag_summary(case: dict):
    api_key = os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_KEY not found in .env file.")
    pipeline = RAGPipeline()
    pipeline.initialize()
    result = pipeline.run(case)
    return result, "rag"


def badge(label: str, triggered: bool) -> str:
    color = "#d32f2f" if triggered else "#616161"
    status = "✅ Triggered" if triggered else "○ Not Triggered"
    return f'<span style="background:{color};color:white;padding:3px 10px;border-radius:12px;font-size:0.8em;font-weight:600">{label}: {status}</span>'


def bar_chart(labels, values, title, xlabel, color="#1f77b4"):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(labels, values, color=color)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


# ── Tabs ──────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "📈 Model Performance",
    "🔍 Rule Analytics",
    "🚨 Alert Queue",
    "🕵️ Case Investigation",
    "🤖 LangGraph Workflow"
])


# ══════════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════

with tab1:
    st.title("Multi-Agent Fraud Detection & Investigation System")

    st.markdown("""
    > **An end-to-end fraud triage system** that ranks suspicious credit card transactions using
    > explainable rule-based ML, then uses RAG and LangGraph agents to generate investigator-ready
    > fraud summaries backed by fraud research papers.
    """)

    st.markdown("---")

    st.subheader("End-to-End Pipeline")
    st.markdown("""
    ```
    Raw Transactions (1.8M)
         ↓
    Feature Engineering  →  rule_odd_hour · rule_user_amt_spike · rule_high_velocity · rule_far_distance
         ↓
    Logistic Regression Risk Scoring  →  Learns rule weights from data
         ↓
    Top-K Alert Queue  →  Ranked by fraud probability (Escalate + Watchlist)
         ↓
    JSON Case Files  →  200 structured investigation packages
         ↓
    FAISS RAG Retrieval  →  1,055 chunks from 14 research papers
         ↓
    LangGraph Agents  →  Risk · Research · Evidence QA · Final Report
         ↓
    Investigator Report  →  Grounded bullet-point fraud summary
    ```
    """)

    st.markdown("---")
    st.subheader("System KPIs")

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Total Transactions", "1.8M")
    r1c2.metric("Fraud Baseline Rate", "~0.36%")
    r1c3.metric("Precision @ 1,000", "14.7%")
    r1c4.metric("Lift vs Random", "~40x")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Escalated Alerts", "1,000")
    r2c2.metric("Watchlist Alerts", "4,000")
    r2c3.metric("Case Files Generated", "200")
    r2c4.metric("Fraud in Top-200 Cases", "86 / 200 (43%)")

    r3c1, r3c2, r3c3, r3c4 = st.columns(4)
    r3c1.metric("Research Papers Indexed", "14")
    r3c2.metric("FAISS Chunks Indexed", "1,055")
    r3c3.metric("Embedding Model", "all-MiniLM-L6-v2")
    r3c4.metric("LLM", "GPT-4o-mini")

    st.markdown("---")
    st.subheader("Model Learned Weights (Logistic Regression)")
    st.caption("Higher weight = rule contributes more to the fraud probability score")

    weights_df = pd.DataFrame([
        {"Rule": "rule_user_amt_spike", "Weight": 4.1707, "Importance": "High — strongest signal"},
        {"Rule": "rule_odd_hour",       "Weight": 2.7809, "Importance": "High — late-night timing"},
        {"Rule": "rule_high_velocity",  "Weight": 2.2522, "Importance": "Medium — burst activity"},
        {"Rule": "rule_far_distance",   "Weight": 0.0653, "Importance": "Low — very weak signal"},
    ])
    st.dataframe(weights_df, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════
# TAB 2: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════

with tab2:
    st.header("Model Performance")
    st.caption(
        "Fraud operations review a ranked alert queue — not a fixed threshold. "
        "Precision@K measures what fraction of the top-K ranked alerts are actual fraud. "
        "A higher Precision@K means fewer wasted investigator hours."
    )

    baseline = 0.0036
    st.metric("Baseline Fraud Rate (random selection)", f"{baseline:.2%}")

    st.markdown("---")
    st.subheader("Precision @ K")

    perf_df = pd.DataFrame([
        {"K": 200,  "Precision@K": "43.0%",  "Frauds Found": 86,  "Lift vs Baseline": "~119x",  "Source": "Case files (observed)"},
        {"K": 500,  "Precision@K": "N/A",     "Frauds Found": "N/A", "Lift vs Baseline": "N/A",    "Source": "Not available"},
        {"K": 1000, "Precision@K": "14.7%",  "Frauds Found": "~147", "Lift vs Baseline": "~40x",  "Source": "Known result"},
        {"K": 2000, "Precision@K": "N/A",     "Frauds Found": "N/A", "Lift vs Baseline": "N/A",    "Source": "Not available"},
        {"K": 5000, "Precision@K": "N/A",     "Frauds Found": "N/A", "Lift vs Baseline": "N/A",    "Source": "Not available"},
    ])
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Lift vs Baseline")

    col_l, col_r = st.columns(2)

    with col_l:
        fig, ax = plt.subplots(figsize=(5, 3))
        ks      = [200, 1000]
        lifts   = [119, 40]
        ax.bar([str(k) for k in ks], lifts, color=["#1f77b4", "#2ca02c"])
        ax.axhline(1, color="red", linestyle="--", linewidth=1, label="Baseline (1x)")
        ax.set_title("Lift vs Baseline", fontweight="bold")
        ax.set_xlabel("K (Alert Queue Size)")
        ax.set_ylabel("Lift")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        st.caption("Lift at K=200 is ~119x because nearly half of the top-200 alerts are real fraud.")

    with col_r:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ks2     = [200, 1000]
        prec    = [43.0, 14.7]
        ax2.bar([str(k) for k in ks2], prec, color=["#1f77b4", "#2ca02c"])
        ax2.axhline(baseline * 100, color="red", linestyle="--", linewidth=1, label=f"Baseline ({baseline*100:.2f}%)")
        ax2.set_title("Precision @ K (%)", fontweight="bold")
        ax2.set_xlabel("K (Alert Queue Size)")
        ax2.set_ylabel("Precision (%)")
        ax2.legend()
        fig2.tight_layout()
        st.pyplot(fig2)
        st.caption("Precision drops as K grows — fewer high-confidence alerts remain in the queue.")

    st.markdown("---")
    st.info(
        "💡 **Why Precision@K instead of accuracy?**  "
        "The dataset is highly imbalanced (~0.36% fraud). A model that predicts 'not fraud' for every "
        "transaction gets 99.64% accuracy but catches zero frauds. Fraud operations use a ranked alert "
        "queue with a fixed daily review capacity — Precision@K directly measures business value."
    )


# ══════════════════════════════════════════════════════════════════
# TAB 3: RULE ANALYTICS
# ══════════════════════════════════════════════════════════════════

with tab3:
    st.header("Rule Analytics")
    st.caption("Computed from 200 escalated case files in outputs/cases/")

    all_cases = load_all_cases()

    if not all_cases:
        st.warning("No case files found in outputs/cases/. Run the notebook first to generate them.")
    else:
        cases_json = json.dumps(all_cases)

        st.subheader("Per-Rule Performance")
        rule_df = compute_rule_analytics(cases_json)
        st.dataframe(rule_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)

        with col_a:
            fig = bar_chart(
                rule_df["Rule"],
                rule_df["Triggered Cases"],
                "Triggered Cases by Rule",
                "Number of Cases"
            )
            st.pyplot(fig)

        with col_b:
            fig = bar_chart(
                rule_df["Rule"],
                rule_df["Actual Fraud"],
                "Actual Fraud by Rule",
                "Actual Fraud Cases",
                color="#d62728"
            )
            st.pyplot(fig)

        fraud_rates = rule_df["Fraud Rate"].str.replace("%", "").astype(float)
        fig = bar_chart(
            rule_df["Rule"],
            fraud_rates,
            "Fraud Rate by Rule (%)",
            "Fraud Rate (%)",
            color="#ff7f0e"
        )
        st.pyplot(fig)
        st.caption("Fraud rate = fraction of triggered cases that are actual fraud.")

        st.markdown("---")
        st.subheader("Rules Triggered Count Distribution")
        st.caption("Cases with more rules triggered tend to have higher fraud rates.")

        dist_df = compute_rules_count_distribution(cases_json)
        st.dataframe(dist_df, use_container_width=True, hide_index=True)

        col_c, col_d = st.columns(2)

        with col_c:
            fig = bar_chart(
                dist_df["Rules Triggered"].astype(str),
                dist_df["Total Cases"],
                "Total Cases by Rules Triggered Count",
                "Number of Cases",
                color="#1f77b4"
            )
            st.pyplot(fig)

        with col_d:
            dist_rates = dist_df["Fraud Rate"].str.replace("%", "").replace("N/A", "0").astype(float)
            fig = bar_chart(
                dist_df["Rules Triggered"].astype(str),
                dist_rates,
                "Fraud Rate by Rules Triggered Count (%)",
                "Fraud Rate (%)",
                color="#9467bd"
            )
            st.pyplot(fig)

        st.info(
            f"📌 All 200 escalated cases triggered **rule_user_amt_spike** and **rule_odd_hour** — "
            f"these two rules are always present in the top alerts. "
            f"rule_far_distance (weight 0.065) fired in only 12 / 200 cases."
        )


# ══════════════════════════════════════════════════════════════════
# TAB 4: ALERT QUEUE
# ══════════════════════════════════════════════════════════════════

with tab4:
    st.header("Alert Queue")
    st.caption("High-priority escalation queue and watchlist generated from logistic regression risk scores.")

    escalate_df  = load_alert_csv("outputs/escalate.csv")
    watchlist_df = load_alert_csv("outputs/watchlist.csv")

    col_e, col_w = st.columns(2)
    col_e.metric("🚨 Escalate Queue", f"{len(escalate_df):,} alerts" if escalate_df is not None else "Not found")
    col_w.metric("👁️ Watchlist Queue", f"{len(watchlist_df):,} alerts" if watchlist_df is not None else "Not found")

    st.markdown("---")

    if escalate_df is None and watchlist_df is None:
        st.error("No alert CSVs found. Run the notebook to generate outputs/escalate.csv and outputs/watchlist.csv.")
    else:
        combined = []
        if escalate_df is not None:
            escalate_df["alert_source"] = "Escalate"
            combined.append(escalate_df)
        if watchlist_df is not None:
            watchlist_df["alert_source"] = "Watchlist"
            combined.append(watchlist_df)

        df = pd.concat(combined, ignore_index=True)

        st.subheader("Filters")
        fcol1, fcol2, fcol3, fcol4 = st.columns(4)

        with fcol1:
            source_options = ["All"] + df["alert_source"].unique().tolist()
            source_filter = st.selectbox("Alert Source", source_options)

        with fcol2:
            if "risk_proba" in df.columns:
                min_score = st.slider("Min Risk Score", 0.0, 1.0, 0.99, 0.001, format="%.3f")
            else:
                min_score = None
                st.caption("risk_proba column not found")

        with fcol3:
            if "rules_triggered_v2" in df.columns:
                rule_count_filter = st.multiselect(
                    "Rules Triggered Count",
                    sorted(df["rules_triggered_v2"].dropna().unique().astype(int).tolist()),
                    default=[]
                )
            else:
                rule_count_filter = []

        with fcol4:
            if "is_fraud" in df.columns:
                fraud_filter = st.selectbox("Fraud Label", ["All", "Fraud (1)", "Not Fraud (0)"])
            else:
                fraud_filter = "All"

        filtered = df.copy()

        if source_filter != "All":
            filtered = filtered[filtered["alert_source"] == source_filter]

        if min_score is not None and "risk_proba" in filtered.columns:
            filtered = filtered[filtered["risk_proba"] >= min_score]

        if rule_count_filter and "rules_triggered_v2" in filtered.columns:
            filtered = filtered[filtered["rules_triggered_v2"].isin(rule_count_filter)]

        if fraud_filter == "Fraud (1)" and "is_fraud" in filtered.columns:
            filtered = filtered[filtered["is_fraud"] == 1]
        elif fraud_filter == "Not Fraud (0)" and "is_fraud" in filtered.columns:
            filtered = filtered[filtered["is_fraud"] == 0]

        display_cols = [c for c in [
            "alert_rank", "alert_source", "risk_proba", "amt", "merchant",
            "category", "hour", "rules_triggered_v2", "is_fraud"
        ] if c in filtered.columns]

        st.subheader(f"Showing {len(filtered):,} alerts")
        st.dataframe(filtered[display_cols].head(200), use_container_width=True, hide_index=True)

        if "is_fraud" in df.columns:
            st.markdown("---")
            st.subheader("Fraud Distribution in Alert Queues")

            if escalate_df is not None and "is_fraud" in escalate_df.columns:
                esc_fraud = int(escalate_df["is_fraud"].sum())
                esc_total = len(escalate_df)
                st.metric("Escalate: Confirmed Fraud", f"{esc_fraud} / {esc_total} ({esc_fraud/esc_total:.1%})")

            if watchlist_df is not None and "is_fraud" in watchlist_df.columns:
                wl_fraud = int(watchlist_df["is_fraud"].sum())
                wl_total = len(watchlist_df)
                st.metric("Watchlist: Confirmed Fraud", f"{wl_fraud} / {wl_total} ({wl_fraud/wl_total:.1%})")


# ══════════════════════════════════════════════════════════════════
# TAB 5: CASE INVESTIGATION
# ══════════════════════════════════════════════════════════════════

with tab5:
    st.header("Case Investigation")
    st.caption("Select a case file to inspect evidence and generate an LLM investigation summary.")

    case_files = load_case_files()

    if not case_files:
        st.error("No case files found in outputs/cases/. Run the notebook first.")
    else:
        selected_file = st.selectbox("Select Case File", case_files)
        case_number   = extract_case_number(selected_file)
        case_path     = f"outputs/cases/{selected_file}"
        case          = load_case_json(case_path)

        st.markdown("---")

        tx      = case.get("transaction", {})
        ev      = case.get("evidence", {})
        weights = case.get("model_learned_weights", {})
        rules   = case.get("rules_triggered", [])

        ci1, ci2, ci3, ci4 = st.columns(4)
        ci1.metric("Case ID",         case.get("case_id", "N/A"))
        ci2.metric("Model Risk Score", f"{case.get('model_risk_score', 0):.4f}")
        ci3.metric("Risk Level",       case.get("risk_interpretation", "N/A"))
        ci4.metric("Ground Truth",     "✅ FRAUD" if case.get("ground_truth_is_fraud") == 1 else "❌ NOT FRAUD")

        st.markdown("---")

        left, right = st.columns(2)

        with left:
            st.subheader("Transaction Details")
            st.markdown(f"**Amount:** ${tx.get('amount_usd', 'N/A')}")
            st.markdown(f"**Merchant:** {tx.get('merchant', 'N/A')}")
            st.markdown(f"**Category:** {tx.get('category', 'N/A')}")
            st.markdown(f"**Timestamp:** {tx.get('timestamp', 'N/A')}")

            st.subheader("Engineered Features")
            st.markdown(f"**Hour of Day:** {ev.get('hour_of_day', 'N/A')}")
            st.markdown(f"**Amount Z-Score:** {ev.get('amt_z_score_vs_user_history', 'N/A')}")
            st.markdown(f"**Txns in Prior 60 min:** {ev.get('txns_in_prior_60min', 'N/A')}")
            st.markdown(f"**Distance (km):** {ev.get('customer_merchant_distance_km', 'N/A')}")

        with right:
            st.subheader("Rule Status")
            rule_map = {
                "rule_user_amt_spike": "Amount Spike",
                "rule_odd_hour":       "Odd Hour",
                "rule_high_velocity":  "High Velocity",
                "rule_far_distance":   "Far Distance"
            }
            for rule_key, label in rule_map.items():
                triggered = rule_key in rules
                st.markdown(badge(label, triggered), unsafe_allow_html=True)
                st.markdown("")

            st.subheader("Model Learned Weights")
            weights_data = pd.DataFrame([
                {"Rule": k, "Weight": v}
                for k, v in weights.items()
            ]).sort_values("Weight", ascending=False)
            st.dataframe(weights_data, use_container_width=True, hide_index=True)

        st.markdown("---")

        with st.expander("📄 Raw Case JSON"):
            st.json(case)

        st.markdown("---")
        st.subheader("Investigation Report")

        report_path, report_source = find_report_for_case(case_number)

        if report_path:
            saved_report = load_report(report_path)
            if saved_report:
                st.success(f"✅ Saved {report_source} report found for this case.")
                st.markdown(saved_report)
        else:
            st.info("No saved investigation report found for this case. Click the button below to generate one.")

        st.markdown("---")
        use_cache = st.checkbox("Use cached report if available", value=True)

        if st.button("🔍 Generate Investigation Summary", type="primary"):
            if use_cache and report_path:
                cached = load_report(report_path)
                if cached:
                    st.success(f"Loaded cached {report_source} report.")
                    st.markdown(cached)
                    st.stop()

            api_key = os.getenv("OPENAI_KEY") or os.getenv("OPENAI_API_KEY")
            if not api_key:
                st.error("OPENAI_KEY not found in .env file. Add it and restart the app.")
            else:
                report_text = None
                mode = None
                error_messages = []

                if LANGGRAPH_AVAILABLE:
                    with st.spinner("Running LangGraph fraud investigation agents..."):
                        try:
                            report_text, mode = run_langgraph_summary(case)
                            st.success("✅ LangGraph multi-agent workflow completed.")
                        except FileNotFoundError as e:
                            error_messages.append(f"FAISS index missing: {e}")
                            st.warning(str(e))
                        except Exception as e:
                            error_messages.append(f"LangGraph failed: {e}")
                            st.warning(f"LangGraph failed: {e}. Trying fallback RAG pipeline...")
                else:
                    st.info("LangGraph not available. Using fallback RAG pipeline.")

                if report_text is None and RAG_AVAILABLE:
                    with st.spinner("Running fallback RAG pipeline..."):
                        try:
                            report_text, mode = run_fallback_rag_summary(case)
                            st.success("✅ RAG pipeline completed (fallback mode).")
                        except Exception as e:
                            error_messages.append(f"RAG pipeline failed: {e}")

                if report_text:
                    saved_path = save_report(case_number, report_text, mode)
                    st.markdown("---")
                    st.subheader("Generated Investigation Report")
                    st.markdown(report_text)
                    st.caption(f"Report saved to: {saved_path}")
                else:
                    st.error(
                        "Failed to generate report. Errors:\n" +
                        "\n".join(f"- {m}" for m in error_messages)
                    )


# ══════════════════════════════════════════════════════════════════
# TAB 6: LANGGRAPH WORKFLOW
# ══════════════════════════════════════════════════════════════════

with tab6:
    st.header("LangGraph Multi-Agent Workflow")
    st.caption(
        "LangGraph replaced the original single monolithic RAG prompt with a stateful "
        "multi-agent pipeline where each agent has a single focused responsibility."
    )

    st.markdown("---")
    st.subheader("Workflow Topology")

    st.markdown("""
    ```
    ┌──────────────────────────────────────────────────────────────┐
    │                        INPUT                                 │
    │              Case JSON  (outputs/cases/case_XXXX.json)       │
    └───────────────────────────┬──────────────────────────────────┘
                                ↓
    ┌───────────────────────────────────────────────────────────────┐
    │  NODE 1 — Risk Analysis Agent           (pure Python, no LLM) │
    │  • Reads model_risk_score and model_learned_weights           │
    │  • Ranks triggered rules by weight (High / Medium / Low)      │
    │  • Identifies primary fraud driver                            │
    │  Writes → risk_analysis                                       │
    └───────────────────────────┬────────────────────────────────── ┘
                                ↓
    ┌───────────────────────────────────────────────────────────────┐
    │  NODE 2 — Research Retrieval Agent      (pure Python, no LLM) │
    │  • Generates queries from triggered rules (if/else per rule)  │
    │  • Searches FAISS index (1,055 chunks from 14 papers)         │
    │  • Deduplicates and reranks: 0.6×similarity + 0.3×keywords    │
    │  Writes → research_context                                    │
    └───────────────────────────┬────────────────────────────────── ┘
                                ↓
    ┌───────────────────────────────────────────────────────────────┐
    │  NODE 3 — Evidence QA Agent               (LLM call #1)       │
    │  • Reviews whether evidence strongly supports fraud           │
    │  • Flags rule_far_distance (weight 0.065) as weak signal      │
    │  • Assesses false-positive risk if < 3 rules triggered        │
    │  Writes → evidence_review  { strong_signals, weak_signals,    │
    │            false_positive_risk, false_positive_reasons }      │
    └───────────────────────────┬──────────────────────────────────-┘
                                ↓
    ┌───────────────────────────────────────────────────────────────┐
    │  NODE 4 — Final Report Agent              (LLM call #2)       │
    │  • Combines risk_analysis + research_context + evidence_review│
    │  • Generates full investigator-ready bullet-point report      │
    │  • Sections: Summary · Risk Drivers · Research · Actions ·    │
    │              Limitations / False Positive Risks               │
    │  Writes → final_report                                        │
    └───────────────────────────┬──────────────────────────────────-┘
                                ↓
    ┌──────────────────────────────────────────────────────────────┐
    │                        OUTPUT                                │
    │         outputs/rag_results/graph_result_XXXX.txt            │
    └──────────────────────────────────────────────────────────────┘
    ```
    """)

    st.markdown("---")
    st.subheader("Shared State — FraudGraphState")
    st.caption("Each node reads from the shared state and writes exactly one field back.")

    state_df = pd.DataFrame([
        {"Field":            "case",             "Written by": "main.py (input)",       "Contains": "Raw case JSON from outputs/cases/"},
        {"Field":            "risk_analysis",     "Written by": "risk_agent (Node 1)",   "Contains": "Ranked risk drivers, model score, transaction summary"},
        {"Field":            "research_context",  "Written by": "research_agent (Node 2)","Contains": "Top 6 research paper chunks with relevance scores"},
        {"Field":            "evidence_review",   "Written by": "evidence_qa_agent (Node 3)", "Contains": "Strong/weak signals, false positive risk, QA assessment"},
        {"Field":            "final_report",      "Written by": "final_report_agent (Node 4)", "Contains": "Full bullet-point investigator report (string)"},
    ])
    st.dataframe(state_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Why LangGraph?")

    wl1, wl2 = st.columns(2)

    with wl1:
        st.markdown("""
        **Before LangGraph (monolithic)**
        - One giant prompt combining everything
        - One LLM call — no intermediate visibility
        - No evidence validation step
        - Hard to debug or improve individual steps
        """)

    with wl2:
        st.markdown("""
        **After LangGraph (multi-agent)**
        - 4 focused agents, each with one job
        - 2 targeted LLM calls (evidence QA + final report)
        - Intermediate state visible at every step
        - Evidence validation catches weak signals before report generation
        - Each agent independently testable and replaceable
        """)

    st.markdown("---")
    st.subheader("Agent File Map")

    agent_df = pd.DataFrame([
        {"Agent":  "Risk Analysis Agent",    "File": "src/agents/risk_agent.py",         "LLM": "No",  "Role": "Deterministic rule ranking"},
        {"Agent":  "Research Retrieval Agent","File": "src/agents/research_agent.py",     "LLM": "No",  "Role": "FAISS retrieval + reranking"},
        {"Agent":  "Evidence QA Agent",      "File": "src/agents/evidence_qa_agent.py",  "LLM": "Yes", "Role": "Evidence strength + FP risk"},
        {"Agent":  "Final Report Agent",     "File": "src/agents/final_report_agent.py", "LLM": "Yes", "Role": "Narrative synthesis"},
        {"Agent":  "Graph Compiler",         "File": "src/graph/fraud_graph.py",         "LLM": "No",  "Role": "Wires nodes and edges"},
        {"Agent":  "Shared State",           "File": "src/graph/state.py",               "LLM": "No",  "Role": "TypedDict passed between nodes"},
    ])
    st.dataframe(agent_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    lg_status = "LangGraph modules loaded" if LANGGRAPH_AVAILABLE else "⚠️ LangGraph not importable (check src/ imports)"
    rag_status = "RAG pipeline loaded" if RAG_AVAILABLE else "⚠️ RAG pipeline not importable"
    st.info(f"{lg_status}  \n{rag_status}")
