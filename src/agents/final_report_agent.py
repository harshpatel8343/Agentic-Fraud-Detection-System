from typing import Dict, Any, List
from src.graph.state import FraudGraphState
from src.llm_reviewer import call_llm


def _build_final_report_prompt(
    risk_analysis:    Dict,
    research_context: List[Dict],
    evidence_review:  Dict
) -> str:
    txn = risk_analysis.get("transaction_summary", {})

    case_block = (
        f"CASE ID: {risk_analysis.get('case_id')}\n"
        f"Model Risk Score: {risk_analysis.get('model_risk_score')}\n"
        f"Risk Level: {risk_analysis.get('risk_interpretation')}\n"
        f"Rules Triggered: {risk_analysis.get('rules_triggered_count')} / 4\n"
        f"Transaction: ${txn.get('amount_usd')} at {txn.get('merchant')} "
        f"({txn.get('category')}) on {txn.get('timestamp')}"
    )

    drivers = risk_analysis.get("ranked_risk_drivers", [])
    drivers_block = ""
    for d in drivers:
        drivers_block += (
            f"  • {d['rule']} [weight={d['weight']}, {d['importance']}]: "
            f"{d['evidence']}\n"
        )

    research_block = ""
    for i, chunk in enumerate(research_context, 1):
        research_block += (
            f"[{i}] Source: {chunk['source']} "
            f"(page {chunk['page']}, relevance: {chunk['relevance_score']:.3f})\n"
            f"     {chunk['text'][:300]}...\n\n"
        )

    ev = evidence_review
    evidence_block = (
        f"Strong Signals:         {', '.join(ev.get('strong_signals', []))}\n"
        f"Weak Signals:           {', '.join(ev.get('weak_signals', []))}\n"
        f"False Positive Risk:    {ev.get('false_positive_risk')}\n"
        f"False Positive Reasons: {'; '.join(ev.get('false_positive_reasons', []))}\n"
        f"QA Assessment:          {ev.get('overall_assessment')}"
    )

    return f"""You are a senior fraud investigator writing a case investigation report.

===== CASE OVERVIEW =====
{case_block}

===== RISK DRIVERS (ranked by model weight) =====
{drivers_block}
===== RESEARCH CONTEXT (retrieved from fraud literature) =====
{research_block}
===== EVIDENCE QA REVIEW =====
{evidence_block}

===== INSTRUCTIONS =====
Using ONLY the information above, write an investigator-ready report in bullet-point format.
Use exact numbers from the evidence. Only cite papers that appear in the research context above.

Format:

• **Case Summary**: 2-3 sentences summarising what happened and why it was flagged

• **Main Risk Drivers**: One bullet per triggered rule — include the rule name, evidence value, and importance
  - Rank by model weight (highest weight = list first)

• **Research Support**: For each relevant paper in the context, cite the source and state what it says about this fraud type

• **Recommended Investigator Actions**: Specific, actionable steps the analyst should take now

• **Limitations / False Positive Risks**: Based on the Evidence QA review, list caveats and false positive concerns

Do NOT return JSON. Write in clean, readable bullet-point format only."""


def final_report_agent_node(state: FraudGraphState) -> Dict[str, Any]:
    print("\n[FINAL REPORT] Generating investigator report from all agent outputs...")

    risk_analysis    = state["risk_analysis"]
    research_context = state["research_context"]
    evidence_review  = state["evidence_review"]

    prompt = _build_final_report_prompt(risk_analysis, research_context, evidence_review)
    report = call_llm(prompt, model="gpt-4o-mini")

    print(f"[FINAL REPORT] Report generated — {len(report)} characters")
    return {"final_report": report}
