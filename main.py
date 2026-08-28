from dotenv import load_dotenv
from agent_graph import build_agent_graph

load_dotenv()
app = build_agent_graph()

if __name__ == "__main__":
    print("Enterprise Knowledge Graph Agent (type 'exit' to quit)\n")

    while True:
        question = input("You: ")
        if question.lower() == "exit":
            break

        result = app.invoke({
            "question": question,
            "vector_evidence": [],
            "mentioned_entities": [],
            "graph_paths": [],
            "final_answer": "",
            "evidence_trail": "",
        })

        print(f"\nBot: {result['final_answer']}")
        print(f"\n--- Evidence Trail ---\n{result['evidence_trail']}\n")
