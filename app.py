import time
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from road_network import RoadNetwork
from solvers import exact_branch_and_bound, greedy_max_degree, greedy_2_approx

st.set_page_config(page_title="Fiscalização Rodoviária - PAA", layout="wide")
st.title("Posicionamento de Postos de Fiscalização em Malha Rodoviária")
st.caption("Modelagem via Cobertura Mínima de Vértices (Minimum Vertex Cover) — PAA 2026.2")

# Barra lateral de configuração
st.sidebar.header("Configuração da Malha")
mode = st.sidebar.radio(
    "Tipo de Instância:",
    ["Malha Armadilha (Contraexemplo)", "Malha Aleatória G(n, p)"]
)

if mode == "Malha Armadilha (Contraexemplo)":
    net = RoadNetwork.generate_greedy_trap()
else:
    n = st.sidebar.slider("Número de Entroncamentos (|V|)", min_value=5, max_value=32, value=14)
    p = st.sidebar.slider("Densidade de Rodovias (p)", min_value=0.10, max_value=0.60, value=0.25, step=0.05)
    seed = st.sidebar.number_input("Semente Aleatória (Seed)", min_value=1, max_value=999, value=42)
    net = RoadNetwork.generate_random(n, p, seed=int(seed))

algo = st.sidebar.selectbox(
    "Algoritmo de Otimização:",
    [
        "Exato (Branch & Bound)",
        "Guloso por Grau Máximo",
        "Guloso de 2-Aproximação"
    ]
)

# Execução do algoritmo selecionado
t0 = time.perf_counter()
nodes_explored = None
if algo == "Exato (Branch & Bound)":
    checkpoints, nodes_explored = exact_branch_and_bound(net)
elif algo == "Guloso por Grau Máximo":
    checkpoints = greedy_max_degree(net)
else:
    checkpoints = greedy_2_approx(net)
elapsed_ms = (time.perf_counter() - t0) * 1000

# Métricas no topo
col1, col2, col3, col4 = st.columns(4)
col1.metric("Entroncamentos (|V|)", net.num_junctions)
col2.metric("Trechos Rodoviários (|E|)", len(net.segments))
col3.metric("Postos Instalados (|C|)", len(checkpoints))
col4.metric("Tempo de Execução", f"{elapsed_ms:.3f} ms")

if nodes_explored is not None:
    st.info(f"Nós expandidos na árvore do Branch & Bound: **{nodes_explored}**")

# Desenho do grafo
G = nx.Graph()
G.add_nodes_from(range(net.num_junctions))
G.add_edges_from(net.segments)

fig, ax = plt.subplots(figsize=(9, 5.5))
if mode == "Malha Armadilha (Contraexemplo)":
    pos = {3: (0.5, 0.9), 0: (0.2, 0.5), 1: (0.5, 0.5), 2: (0.8, 0.5), 4: (0.2, 0.1), 5: (0.5, 0.1), 6: (0.8, 0.1)}
else:
    pos = nx.spring_layout(G, seed=42)

node_colors = ["#E921DF" if v in checkpoints else "#1E293B" for v in G.nodes()]
labels = {v: f"E{v}" for v in G.nodes()}

nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#04D4F8", width=2.2, alpha=0.85)
nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=650, edgecolors="#FFFFFF", linewidths=2)
nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_color="white", font_weight="bold", font_size=9)

ax.set_title("Vermelho = Entroncamento com Posto  |  Escuro = Sem Posto  |  Verde = Trecho Vigiado", fontsize=10)
ax.axis("off")
st.pyplot(fig)

st.success(f"Entroncamentos selecionados: {', '.join(f'E{v}' for v in sorted(checkpoints))}")