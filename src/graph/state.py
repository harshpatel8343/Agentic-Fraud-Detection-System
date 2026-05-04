from typing import TypedDict, List, Dict, Any


class FraudGraphState(TypedDict):
    case: Dict[str, Any]
    risk_analysis: Dict[str, Any]
    research_context: List[Dict[str, Any]]
    evidence_review: Dict[str, Any]
    final_report: str
