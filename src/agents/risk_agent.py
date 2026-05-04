from typing import Dict, Any
from src.graph.state import FraudGraphState

HIGH_WEIGHT_THRESHOLD = 3.0
LOW_WEIGHT_THRESHOLD = 1.0


def _get_evidence_for_rule(rule: str, evidence: Dict) -> str:
    if rule == "rule_odd_hour":
        hour = evidence.get("hour_of_day", "?")
        return f"Transaction at hour {hour} — suspicious window: 21-23 or 0-5"
    elif rule == "rule_user_amt_spike":
        z = evidence.get("amt_z_score_vs_user_history", "?")
        return f"Amount Z-score: {z} standard deviations above cardholder baseline"
    elif rule == "rule_high_velocity":
        v = evidence.get("txns_in_prior_60min", "?")
        return f"{v} transactions in the prior 60 minutes"
    elif rule == "rule_far_distance":
        d = evidence.get("customer_merchant_distance_km", "?")
        return f"Customer-to-merchant distance: {d} km"
    return "No evidence detail available for this rule"


def _classify_importance(weight: float) -> str:
    if weight >= HIGH_WEIGHT_THRESHOLD:
        return "High"
    elif weight >= LOW_WEIGHT_THRESHOLD:
        return "Medium"
    return "Low"


def risk_agent_node(state: FraudGraphState) -> Dict[str, Any]:
    print("\n[RISK AGENT] Analyzing case risk factors...")

    case = state["case"]
    case_id              = case.get("case_id", "UNKNOWN")
    model_risk_score     = case.get("model_risk_score", 0.0)
    risk_interpretation  = case.get("risk_interpretation", "?")
    rules_triggered      = case.get("rules_triggered", [])
    rules_triggered_count = case.get("rules_triggered_count", 0)
    evidence             = case.get("evidence", {})
    weights              = case.get("model_learned_weights", {})
    transaction          = case.get("transaction", {})

    ranked_drivers = sorted(
        [
            {
                "rule":       rule,
                "weight":     weights.get(rule, 0.0),
                "importance": _classify_importance(weights.get(rule, 0.0)),
                "evidence":   _get_evidence_for_rule(rule, evidence)
            }
            for rule in rules_triggered
        ],
        key=lambda x: -x["weight"]
    )

    primary_driver = ranked_drivers[0]["rule"] if ranked_drivers else None

    risk_analysis = {
        "case_id":               case_id,
        "model_risk_score":      model_risk_score,
        "risk_interpretation":   risk_interpretation,
        "rules_triggered_count": rules_triggered_count,
        "ranked_risk_drivers":   ranked_drivers,
        "primary_driver":        primary_driver,
        "transaction_summary": {
            "amount_usd": transaction.get("amount_usd"),
            "merchant":   transaction.get("merchant"),
            "category":   transaction.get("category"),
            "timestamp":  transaction.get("timestamp")
        }
    }

    print(f"[RISK AGENT] {case_id} | Score: {model_risk_score:.4f} | "
          f"{rules_triggered_count} rules | Primary driver: {primary_driver}")

    return {"risk_analysis": risk_analysis}
