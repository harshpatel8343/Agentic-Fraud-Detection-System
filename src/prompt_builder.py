from typing import List, Dict


def build_prompt(case: Dict, retrieved_chunks: List[Dict]) -> str:
    case_block = build_case_block(case)
    context_block = build_context_block(retrieved_chunks)
    rules_block = build_rules_block(case)

    prompt = f"""You are a fraud analyst. Generate a structured fraud case summary grounded ONLY in the evidence and research context provided below. Do NOT hallucinate or invent facts.

=====================================
FRAUD CASE EVIDENCE
=====================================
{case_block}

=====================================
RULES ANALYSIS
=====================================
{rules_block}

=====================================
RETRIEVED RESEARCH CONTEXT
=====================================
{context_block}

=====================================
INSTRUCTIONS
=====================================
Using the case evidence above AND the research context, produce a clear bullet-point summary covering these sections:

• **Case ID**: State the case ID from the evidence
• **Summary**: A concise 2-3 sentence overview of the case
• **Risk Explanation**: Why this transaction is suspicious (use exact numbers from evidence)
• **Top Risk Drivers**: List each triggered rule as a bullet with its factor, evidence, and importance (High/Medium/Low)
   - Rank by the model_learned_weights (higher weight = more important)
   - Only include drivers for rules that were actually triggered
• **Research Support**: For each relevant paper from the retrieved context, list the source and key insight
   - Only cite papers from the retrieved context above
• **Recommended Actions**: Actionable steps for the investigator
• **Preventive Measures**: Long-term prevention strategies (cite research if possible)
• **Limitations**: Caveats or uncertainties in this analysis

Use bullet points (•) and sub-bullets (-) for all sections. Keep it readable and well-structured. Do NOT return JSON."""

    return prompt.strip()


def build_case_block(case: Dict) -> str:
    tx = case.get("transaction", {})
    ev = case.get("evidence", {})
    weights = case.get("model_learned_weights", {})

    return f"""- Case ID: {case.get("case_id", "N/A")}
- Risk Tier: {case.get("risk_interpretation", case.get("risk_tier", "N/A"))}
- Model Risk Score: {case.get("model_risk_score", "N/A")}
- Ground Truth (if available): {case.get("ground_truth_is_fraud", case.get("ground_truth", "N/A"))}

Transaction Details:
  - Transaction ID: {tx.get("trans_num", "N/A")}
  - Card Number: {tx.get("cc_num", "N/A")}
  - Timestamp: {tx.get("timestamp", "N/A")}
  - Amount (USD): ${tx.get("amount_usd", "N/A")}
  - Merchant: {tx.get("merchant", "N/A")}
  - Category: {tx.get("category", "N/A")}

Evidence (Engineered Features):
  - Hour of Day: {ev.get("hour_of_day", "N/A")}
  - Amount Z-Score vs User History: {ev.get("amt_z_score_vs_user_history", "N/A")}
  - Transactions in Prior 60 min: {ev.get("txns_in_prior_60min", "N/A")}
  - Customer-to-Merchant Distance (km): {ev.get("customer_to_merchant_dist_km", ev.get("customer_merchant_distance_km", "N/A"))}

Model Learned Weights:
  - rule_odd_hour: {weights.get("rule_odd_hour", "N/A")}
  - rule_user_amt_spike: {weights.get("rule_user_amt_spike", "N/A")}
  - rule_high_velocity: {weights.get("rule_high_velocity", "N/A")}
  - rule_far_distance: {weights.get("rule_far_distance", "N/A")}"""


def build_rules_block(case: Dict) -> str:
    triggered = case.get("rules_triggered", [])
    evidence = case.get("evidence", {})
    weights = case.get("model_learned_weights", {})
    rules_count = case.get("rules_triggered_count", len(triggered))

    lines = []
    lines.append(f"Total Rules Triggered: {rules_count} out of 4")
    lines.append(f"Rules Triggered: {', '.join(triggered)}")
    lines.append("")

    if "rule_odd_hour" in triggered:
        hour = evidence.get("hour_of_day", "?")
        weight = weights.get("rule_odd_hour", "?")
        lines.append(f"[TRIGGERED] rule_odd_hour (weight: {weight})")
        lines.append(f"  → Transaction at hour {hour} falls in suspicious window (21-23, 0-1)")
        lines.append(f"  → Late-night transactions have higher fraud probability")
    else:
        lines.append("[NOT TRIGGERED] rule_odd_hour")
        lines.append("  → Transaction occurred during normal business hours")

    lines.append("")

    if "rule_user_amt_spike" in triggered:
        z_score = evidence.get("amt_z_score_vs_user_history", "?")
        weight = weights.get("rule_user_amt_spike", "?")
        lines.append(f"[TRIGGERED] rule_user_amt_spike (weight: {weight}) — STRONGEST signal")
        lines.append(f"  → Amount z-score: {z_score} standard deviations above user's normal")
        lines.append(f"  → This is an extreme outlier in the cardholder's spending history")
    else:
        lines.append("[NOT TRIGGERED] rule_user_amt_spike")
        lines.append("  → Transaction amount is within normal range for this cardholder")

    lines.append("")

    if "rule_high_velocity" in triggered:
        velocity = evidence.get("txns_in_prior_60min", "?")
        weight = weights.get("rule_high_velocity", "?")
        lines.append(f"[TRIGGERED] rule_high_velocity (weight: {weight})")
        lines.append(f"  → {velocity} transactions in the prior 60 minutes (threshold: >=3)")
        lines.append(f"  → Rapid-fire transactions suggest automated or stolen card usage")
    else:
        lines.append("[NOT TRIGGERED] rule_high_velocity")
        lines.append("  → Transaction frequency is within normal limits")

    lines.append("")

    if "rule_far_distance" in triggered:
        dist = evidence.get("customer_to_merchant_dist_km",
                            evidence.get("customer_merchant_distance_km", "?"))
        weight = weights.get("rule_far_distance", "?")
        lines.append(f"[TRIGGERED] rule_far_distance (weight: {weight})")
        lines.append(f"  → Distance from cardholder to merchant: {dist} km")
        lines.append(f"  → Exceeds 99.5th percentile threshold (~135 km)")
    else:
        lines.append("[NOT TRIGGERED] rule_far_distance")
        lines.append("  → Merchant is within normal geographic range for this cardholder")

    return "\n".join(lines)


def build_context_block(retrieved_chunks: List[Dict]) -> str:
    if not retrieved_chunks:
        return "No relevant research context was retrieved."

    lines = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        lines.append(f"[Chunk {i}]")
        lines.append(f"Source: {chunk.get('paper_title', 'Unknown Paper')}")
        lines.append(f"Page: {chunk.get('page', 'N/A')}")
        lines.append(f"Relevance Score: {chunk.get('relevance_score', 'N/A')}")
        lines.append(f"Text: {chunk['text']}")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    import json
    with open("outputs/cases/case_00001.json", "r") as f:
        case = json.load(f)
    mock_chunks = [
        {
            "text": "Transaction velocity is a key fraud indicator...",
            "paper_title": "Fraud Detection Survey 2023",
            "page": 5,
            "relevance_score": 0.85
        }
    ]
    prompt = build_prompt(case, mock_chunks)
    print(prompt)
