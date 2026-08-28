from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

from vector_store import load_chunks, build_index, vector_search
from graph_store import load_graph, find_entity_mentions, traverse_graph

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

doc_chunks = load_chunks()
doc_embeddings = build_index(doc_chunks)
knowledge_graph = load_graph()


class KGState(TypedDict):
    question: str
    vector_evidence: List[str]
    mentioned_entities: List[str]
    graph_paths: List[str]
    final_answer: str
    evidence_trail: str


def vector_retrieve_node(state: KGState) -> KGState:
    state["vector_evidence"] = vector_search(state["question"], doc_chunks, doc_embeddings)
    return state


def entity_link_node(state: KGState) -> KGState:
    state["mentioned_entities"] = find_entity_mentions(state["vector_evidence"], knowledge_graph)
    return state


def graph_traverse_node(state: KGState) -> KGState:
    all_paths = []
    for entity in state["mentioned_entities"]:
        all_paths.extend(traverse_graph(entity, knowledge_graph))
    state["graph_paths"] = all_paths
    return state


def synthesize_node(state: KGState) -> KGState:
    evidence_text = "Vector evidence (matched text):\n" + "\n".join(state["vector_evidence"])
    evidence_text += "\n\nGraph evidence (relationship paths):\n" + "\n".join(state["graph_paths"][:5])

    prompt = f"""Answer the question using ONLY the evidence below.
Explain your reasoning by referencing which evidence supports your answer.

{evidence_text}

Question: {state['question']}
"""
    response = llm.invoke(prompt)
    state["final_answer"] = response.content
    state["evidence_trail"] = evidence_text
    return state


def build_agent_graph():
    graph = StateGraph(KGState)
    graph.add_node("vector_retrieve", vector_retrieve_node)
    graph.add_node("entity_link", entity_link_node)
    graph.add_node("graph_traverse", graph_traverse_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("vector_retrieve")
    graph.add_edge("vector_retrieve", "entity_link")
    graph.add_edge("entity_link", "graph_traverse")
    graph.add_edge("graph_traverse", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
