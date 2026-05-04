import os
import json
import time
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
from src.graph.state import FraudGraphState

load_dotenv()

WEAK_SIGNAL_WEIGHT_THRESHOLD = 1.0
FP_RISK_RULE_COUNT_THRESHOLD = 3


def _build_evidence_qa_prompt(case: Dict, risk_analysis: Dict) -> str:
    drivers = risk_analysis.get("ranked_risk_drivers", [])
    txn     = risk_analysis.get("transaction_summary", {})

    drivers_text = ""
    for d in drivers:
        drivers_text += (
            f"  - {d['rule']}: weight={d['weight']}, "
            f"importance={d['importance']}, evidence={d['evidence']}\n"
        )

    return f"""You are a fraud analyst performing an evidence quality review.

CASE: {risk_analysis.get('case_id')}
Model Risk Score: {risk_analysis.get('model_risk_score')}
Rules Triggered: {risk_analysis.get('rules_triggered_count')} out of 4
Primary Driver: {risk_analysis.get('primary_driver')}

Transaction:
  Amount:    ${txn.get('amount_usd')}
  Merchant:  {txn.get('merchant')}
  Category:  {txn.get('category')}
  Timestamp: {txn.get('timestamp')}

Risk Drivers (ranked by model weight, highest = most important):
{drivers_text}
IMPORTANT CONTEXT ABOUT THE MODEL WEIGHTS:
- rule_far_distance has learned weight 0.065 — it is an extremely weak signal, almost ignored by the model
- rule_user_amt_spike (weight 4.17) is the strongest signal — a Z-score above 5.0 is very strong evidence
- rule_odd_hour (weight 2.78) is a strong signal — late night transactions correlate heavily with fraud
- rule_high_velocity (weight 2.25) is a strong signal — rapid-fire transactions are a reliable fraud indicator
- If fewer than 3 rules triggered, false positive risk is elevated because the model has less corroboration

Assess the evidence quality and return a JSON object with exactly these fields:
{{
  "strong_signals": ["list of rules that have strong, reliable evidence"],
  "weak_signals": ["list of rules with weak or insufficient supporting evidence"],
  "false_positive_risk": "High or Medium or Low",
  "false_positive_reasons": ["specific reasons why this might be a false positive, if any"],
  "overall_assessment": "one concise sentence summarizing evidence quality"
}}

Return ONLY the JSON object. No text outside the JSON."""


def _rule_based_fallback(case: Dict) -> Dict:
    weights   = case.get("model_learned_weights", {})
    triggered = case.get("rules_triggered", [])

    strong = [r for r in triggered if weights.get(r, 0) >= WEAK_SIGNAL_WEIGHT_THRESHOLD]
    weak   = [r for r in triggered if weights.get(r, 0) <  WEAK_SIGNAL_WEIGHT_THRESHOLD]
    fp_risk = "High" if len(triggered) < FP_RISK_RULE_COUNT_THRESHOLD else "Low"

    return {
        "strong_signals":         strong,
        "weak_signals":           weak,
        "false_positive_risk":    fp_risk,
        "false_positive_reasons": ["LLM assessment unavailable — rule-based fallback used"],
        "overall_assessment":     (
            f"{len(strong)} strong signal(s) and {len(weak)} weak signal(s) detected. "
            f"False positive risk: {fp_risk}."
        )
    }


def evidence_qa_agent_node(state: FraudGraphState) -> Dict[str, Any]:
    print("\n[EVIDENCE QA] Reviewing evidence quality and false positive risk...")

    case          = state["case"]
    risk_analysis = state["risk_analysis"]
    client        = OpenAI(api_key=os.getenv("OPENAI_KEY"))
    prompt        = _build_evidence_qa_prompt(case, risk_analysis)
    last_error    = None

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a fraud analyst specializing in evidence quality assessment. "
                            "Be critical. Flag weak signals and potential false positives. "
                            "Return only valid JSON — no explanation outside the JSON."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )

            evidence_review = json.loads(response.choices[0].message.content)

            print(f"[EVIDENCE QA] FP Risk: {evidence_review.get('false_positive_risk')} | "
                  f"Strong: {evidence_review.get('strong_signals')} | "
                  f"Weak: {evidence_review.get('weak_signals')}")

            return {"evidence_review": evidence_review}

        except Exception as e:
            last_error = e
            wait = 0.6 * (attempt + 1)
            print(f"[EVIDENCE QA] Attempt {attempt + 1} failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    print(f"[EVIDENCE QA] LLM failed after 3 attempts ({last_error}). Using rule-based fallback.")
    return {"evidence_review": _rule_based_fallback(case)}
