import re
import glob
import pickle
import os
import networkx as nx

GRAPH_FILE = "knowledge_graph.pkl"


def extract_triples(line: str):
    """
    Simple rule-based entity/relationship extractor for demo purposes.
    In production, replace with an LLM-based or NER-based extractor.
    """
    patterns = [
        (r"(.+?) works as a (.+?) on the (.+)", "HAS_ROLE_IN"),
        (r"(.+?) leads the (.+)", "LEADS"),
        (r"(.+?) contributes to the (.+)", "CONTRIBUTES_TO"),
        (r"(.+?) is managed by the (.+)", "MANAGED_BY"),
        (r"(.+?) is the Head of the (.+)", "HEADS"),
    ]
    for pattern, relation in patterns:
        match = re.match(pattern, line.strip().rstrip("."))
        if match:
            groups = match.groups()
            return groups[0].strip(), relation, groups[-1].strip()
    return None


def build_graph(folder="docs"):
    """Read docs, extract entities/relationships, build a NetworkX graph."""
    G = nx.MultiDiGraph()

    for filepath in glob.glob(f"{folder}/*.txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                triple = extract_triples(line)
                if triple:
                    subject, relation, obj = triple
                    G.add_node(subject)
                    G.add_node(obj)
                    G.add_edge(subject, obj, relation=relation, source_text=line)

    with open(GRAPH_FILE, "wb") as f:
        pickle.dump(G, f)

    print(f"Graph built: {G.number_of_nodes()} entities, {G.number_of_edges()} relationships.")
    return G


def load_graph():
    if not os.path.exists(GRAPH_FILE):
        return build_graph()
    with open(GRAPH_FILE, "rb") as f:
        return pickle.load(f)


def find_entity_mentions(text_chunks, G):
    """Find which known entities appear in the retrieved vector chunks."""
    mentioned = set()
    for chunk in text_chunks:
        for node in G.nodes:
            if node.lower() in chunk.lower():
                mentioned.add(node)
    return list(mentioned)


def traverse_graph(entity_name, G, depth=2):
    """Walk relationships out from an entity, returning readable paths for explainability."""
    paths = []
    if entity_name not in G:
        return paths

    for _, target, data in G.out_edges(entity_name, data=True):
        paths.append(f"{entity_name} -[{data['relation']}]-> {target}  (source: \"{data['source_text']}\")")

    for source, _, data in G.in_edges(entity_name, data=True):
        paths.append(f"{source} -[{data['relation']}]-> {entity_name}  (source: \"{data['source_text']}\")")

    return paths
