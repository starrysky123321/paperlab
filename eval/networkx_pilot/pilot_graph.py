import json
import networkx as nx

def main():
    G = nx.path_graph(6)
    degrees = [G.degree(i) for i in range(6)]
    density = nx.density(G)
    diameter = nx.diameter(G)
    histogram = list(nx.degree_histogram(G))
    bc = nx.betweenness_centrality(G)
    betweenness = [bc[i] for i in range(6)]

    result = {
        "degrees": degrees,
        "density": density,
        "diameter": diameter,
        "histogram": histogram,
        "betweenness": betweenness
    }
    print(json.dumps(result))

if __name__ == "__main__":
    main()
