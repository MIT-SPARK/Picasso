
import json

import networkx as nx
from collections import deque


def bfs_total_order(Gu, roots=None):
    visited = set()
    order = []

    if roots:
        for r in roots:
            if r in Gu and r not in visited:
                q = deque([r])
                visited.add(r)
                while q:
                    u = q.popleft()
                    order.append(u)
                    for w in Gu.neighbors(u):
                        if w not in visited:
                            visited.add(w)
                            q.append(w)

    remaining = [n for n in Gu.nodes if n not in visited]
    remaining.sort(key=lambda n: (-Gu.degree(n), str(n)))
    for start in remaining:
        if start in visited:
            continue
        q = deque([start])
        visited.add(start)
        while q:
            u = q.popleft()
            order.append(u)
            for w in Gu.neighbors(u):
                if w not in visited:
                    visited.add(w)
                    q.append(w)

    return order

def orient_undirected_to_dag(Gu, order=None, roots=None):
    if order is None:
        order = bfs_total_order(Gu, roots=roots)
    pos = {n: i for i, n in enumerate(order)}

    D = nx.DiGraph()
    D.add_nodes_from(Gu.nodes(data=True))
    for u, v, attrs in Gu.edges(data=True):
        if pos[u] < pos[v]:
            D.add_edge(u, v, **attrs)
        else:
            D.add_edge(v, u, **attrs)

    assert nx.is_directed_acyclic_graph(D)
    return D, order


def process_order_from_root(D, root="Table"):
    if not nx.is_directed_acyclic_graph(D):
        raise ValueError("D must be a DAG")

    indeg = dict(D.in_degree())
    processed = []
    q = deque()

    if indeg.get(root, None) is None:
        raise KeyError(f"Root '{root}' not in graph")
    if indeg[root] != 0:
        raise ValueError(f"Root '{root}' has indegree {indeg[root]} (not a root)")

    q.append(root)

    standby = deque([n for n, d in indeg.items() if d == 0 and n != root])

    while q or standby:
        u = q.popleft() if q else standby.popleft()
        processed.append(u)

        for v in D.successors(u):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

        if not q and not standby:
            standby.extend([n for n, d in indeg.items() if d == 0 and n not in processed])

    if len(processed) != D.number_of_nodes():
        missing = set(D.nodes()) - set(processed)
        raise RuntimeError(f"Did not process all nodes: {missing}")
    return processed


def load_dependency_graph(graph_json):
    with open(graph_json, "r") as ff:
        payload = json.load(ff)

    graph = nx.Graph()
    graph.add_node("Table", label="Table")

    for node in payload.get("nodes", []):
        node_id = node.get("id")
        if node_id is None:
            continue
        attrs = {k: v for k, v in node.items() if k != "id"}
        graph.add_node(node_id, **attrs)

    for edge in payload.get("edges", []):
        u = edge.get("from")
        v = edge.get("to")
        if u is None or v is None:
            continue
        attrs = {k: val for k, val in edge.items() if k not in ("from", "to")}
        graph.add_edge(u, v, **attrs)

    dag, _ = orient_undirected_to_dag(graph, roots=["Table"])
    order = process_order_from_root(dag, root="Table")
    return dag, order
