from app.graph.build_graph import build_graph

g = build_graph(with_critic=True)
png = g.get_graph().draw_mermaid_png()
with open("graph_diagram.png", "wb") as f:
    f.write(png)
print("saqlandi: graph_diagram.png")
