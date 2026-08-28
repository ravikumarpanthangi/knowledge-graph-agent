# 🧠 Enterprise Employee & Project Knowledge Graph Agent

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent%20Orchestration-1C3C3C?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM%20Inference-F55036?style=for-the-badge&logo=groq&logoColor=white)
![GraphRAG](https://img.shields.io/badge/GraphRAG-Hybrid%20Retrieval-9C27B0?style=for-the-badge)
![NetworkX](https://img.shields.io/badge/NetworkX-Graph%20Engine-orange?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Working-brightgreen?style=for-the-badge)

An **enterprise knowledge graph agent** that answers questions about employees, projects, and reporting structures — using **hybrid retrieval** (vector search + graph traversal) with full **explainability** for every answer.

Unlike plain RAG, this agent doesn't just find similar text — it follows real **relationships** between people, projects, and departments, and shows you exactly *how* it arrived at its answer.

---

## 🎯 Why This Matters

Plain vector-based RAG struggles with questions like:

> "Who does the leader of the Cloud Migration Project report to?"

That requires **chaining two facts together** — vector similarity alone won't reliably connect "Ravi leads Project X" with "Project X reports to Department Y." A **knowledge graph** stores these as explicit, traceable relationships — so the agent can *walk* from one fact to the next.

---

## 🔄 How It Works (Flow)

```mermaid
flowchart TD
    A[Employee/Project Documents] --> B[Ingest: Extract entities and relationships]
    B --> C[(In-Memory Knowledge Graph)]
    A --> D[Vector Index of document text]

    Q[User Question] --> E[Vector Search: find relevant text]
    E --> F[Entity Linking: match entities mentioned in results]
    F --> G[Graph Traversal: walk relationships from those entities]
    G --> H[LLM Synthesizes Answer + Evidence Trail]
    D -.-> E
    C -.-> F
    C -.-> G
```

---

## 🧩 Core Concepts Demonstrated

| Concept | How It's Implemented |
|---|---|
| **Ingest docs → entities → graph** | `graph_store.py` parses text into `(subject, relation, object)` triples and builds a graph |
| **Hybrid retrieval** | `vector_store.py` (semantic search) + `graph_store.py` (relationship traversal), combined in `agent_graph.py` |
| **Explainability** | Every answer returns both the matched text *and* the exact graph path used — no black-box answers |
| **Provenance** | Each graph relationship stores its original source sentence, so you can trace every fact back to its origin |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **LangGraph** | Orchestrates the multi-step retrieval + reasoning pipeline |
| **Groq API** (`openai/gpt-oss-120b`) | LLM for synthesizing the final, explained answer |
| **NetworkX** | In-memory graph database — stores entities & relationships |
| **sentence-transformers** (`all-MiniLM-L6-v2`) | Embeddings for vector search |
| **python-dotenv** | Secure API key handling |

> 💡 **Why NetworkX instead of Neo4j?** This project uses an in-memory graph for a fast, dependency-free local demo. The same logic maps directly onto Neo4j/Cypher for production scale — see *Next Steps*.

---

## 📁 Project Structure

knowledge_graph_agent/
├── docs/
│ └── employees.txt # Source documents (employees, projects, departments)
├── graph_store.py # Entity/relationship extraction + graph build & traversal
├── vector_store.py # Embedding-based semantic search
├── agent_graph.py # LangGraph pipeline: retrieve → link → traverse → synthesize
├── main.py # Entry point — interactive chat loop
├── requirements.txt
└── .env # API key (not committed)


---

## 🚀 Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/ravikumarpanthangi/knowledge-graph-agent.git
cd knowledge-graph-agent

# 2. Create and activate a virtual environment
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash)
# source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# 5. Run it (the knowledge graph builds automatically on first run)
python main.py
```

---

## 💬 Example Interaction

You: Who leads the Cloud Migration Project and who do they report to?

Bot: Leader of the Cloud Migration Project: Ravi Kumar.
Person he reports to: Arjun Mehta, the Head of the Infrastructure Department.

 Reasoning with evidence:
 1. Leadership of the project — "Ravi Kumar leads the Cloud Migration
    Project" [Vector evidence], graph shows: Ravi Kumar -[LEADS]-> 
    Cloud Migration Project
 2. Reporting line — Cloud Migration Project is managed by the 
    Infrastructure Department [Vector evidence], graph shows the 
    same relationship. Head of that department is Arjun Mehta.

> 💡 Notice the answer cites **both** the matched source text and the exact graph relationship path — that's the explainability layer in action.

---

## 🔮 Next Steps

- [ ] Swap NetworkX for **Neo4j** (via `langchain-neo4j`) for production-scale graph storage
- [ ] Replace regex-based entity extraction with an **LLM-based or NER extractor** for real, unstructured documents
- [ ] Add multi-hop path ranking (currently returns all paths up to depth 2)
- [ ] Add a graph visualization UI (e.g. with `pyvis` or Neo4j Bloom)
- [ ] Support document updates without rebuilding the entire graph

---

⭐ Part of a hands-on GenAI engineering learning journey — combining vector search, knowledge graphs, and agentic orchestration with LangGraph.