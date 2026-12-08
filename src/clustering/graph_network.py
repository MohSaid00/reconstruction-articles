import networkx as nx


def build_article_graph(links, page_nodes):
    graph = nx.Graph()

    valid_links = links[
        (links["pred"] == 1)
        & ~((links["dist_y"] > 300) & (links["is_jump"] == 0))
    ]

    for _, row in valid_links.iterrows():
        graph.add_edge(row["id_A"], row["id_B"])

    graph.add_nodes_from(page_nodes)

    clusters = [
        list(component)
        for component in nx.connected_components(graph)
    ]

    return clusters
