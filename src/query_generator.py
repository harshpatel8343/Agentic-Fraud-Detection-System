from typing import List, Dict


RULE_QUERY_MAP = {
    "rule_odd_hour": [
        "nocturnal fraud patterns late night transaction timing anomaly detection",
        "temporal features fraud detection unusual transaction hours credit card"
    ],
    "rule_user_amt_spike": [
        "transaction amount anomaly detection spending deviation z-score fraud",
        "cardholder spending behavior profiling unusual amount spike financial fraud"
    ],
    "rule_high_velocity": [
        "transaction velocity rapid successive purchases card fraud burst pattern",
        "high frequency transaction monitoring fraud detection velocity features"
    ],
    "rule_far_distance": [
        "geolocation distance fraud detection impossible travel card not present",
        "geographic anomaly merchant distance cardholder location fraud indicator"
    ]
}

BASE_QUERIES = {
    "risk_explanation": "credit card fraud risk factors indicators detection techniques machine learning",
    "prevention": "fraud prevention techniques transaction monitoring real time authentication controls",
    "explainability": "explainable fraud detection feature importance model interpretability financial"
}


def generate_queries(case: Dict) -> List[Dict]:
    queries = []

    for query_type, query_text in BASE_QUERIES.items():
        queries.append({
            "query": query_text,
            "type": query_type,
            "source_rule": "base"
        })

    triggered_rules = case.get("rules_triggered", [])
    print(f"[QUERY_GEN] Rules triggered: {triggered_rules}")

    for rule in triggered_rules:
        if rule in RULE_QUERY_MAP:
            for query_text in RULE_QUERY_MAP[rule]:
                queries.append({
                    "query": query_text,
                    "type": "rule_specific",
                    "source_rule": rule
                })
        else:
            print(f"[QUERY_GEN] WARNING: Unknown rule '{rule}', skipping")

    evidence = case.get("evidence", {})
    category = case.get("transaction", {}).get("category", "")
    composite_parts = [f"{category} fraud"]

    if "rule_odd_hour" in triggered_rules:
        hour = evidence.get("hour_of_day", "")
        composite_parts.append(f"late night transaction hour {hour}")

    if "rule_user_amt_spike" in triggered_rules:
        z_score = evidence.get("amt_z_score_vs_user_history", "")
        composite_parts.append(f"amount deviation z-score {z_score} standard deviations")

    if "rule_high_velocity" in triggered_rules:
        velocity = evidence.get("txns_in_prior_60min", "")
        composite_parts.append(f"velocity {velocity} transactions rapid succession")

    if "rule_far_distance" in triggered_rules:
        distance = evidence.get("customer_to_merchant_dist_km", "")
        composite_parts.append(f"geographic distance {distance} km anomaly")

    queries.append({
        "query": " ".join(composite_parts),
        "type": "composite",
        "source_rule": "all_triggered"
    })

    print(f"[QUERY_GEN] Generated {len(queries)} total queries")
    return queries


if __name__ == "__main__":
    import json
    with open("outputs/cases/case_00001.json", "r") as f:
        sample_case = json.load(f)
    queries = generate_queries(sample_case)
    for i, q in enumerate(queries, 1):
        print(f"\n  Query {i} [{q['type']}] (from: {q['source_rule']})")
        print(f"    {q['query']}")
