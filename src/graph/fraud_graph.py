from langgraph.graph import StateGraph, START, END
from src.graph.state import FraudGraphState
from src.agents.risk_agent import risk_agent_node
from src.agents.research_agent import make_research_agent
from src.agents.evidence_qa_agent import evidence_qa_agent_node
from src.agents.final_report_agent import final_report_agent_node
from src.vectorstore import FaissVectorStore


def build_fraud_graph(vector_store: FaissVectorStore):
    builder = StateGraph(FraudGraphState)

    builder.add_node("risk_agent", risk_agent_node)
    builder.add_node("research_agent", make_research_agent(vector_store))
    builder.add_node("evidence_qa_agent", evidence_qa_agent_node)
    builder.add_node("final_report_agent", final_report_agent_node)

    builder.add_edge(START, "risk_agent")
    builder.add_edge("risk_agent", "research_agent")
    builder.add_edge("research_agent", "evidence_qa_agent")
    builder.add_edge("evidence_qa_agent", "final_report_agent")
    builder.add_edge("final_report_agent", END)

    app = builder.compile()

    print("[GRAPH] Fraud investigation graph compiled successfully")
    print("[GRAPH] Flow: START → risk_agent → research_agent → evidence_qa_agent → final_report_agent → END")

    return app
