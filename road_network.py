import random
from typing import Dict, Set, Tuple, List


class RoadNetwork:
    """
    Representa uma malha rodoviária como um grafo não direcionado G = (V, E):
    - Vértices (V): entroncamentos / cidades.
    - Arestas (E): trechos rodoviários que precisam de fiscalização.
    """

    def __init__(self, num_junctions: int):
        self.num_junctions = num_junctions
        self.adj: Dict[int, Set[int]] = {i: set() for i in range(num_junctions)}
        self.segments: List[Tuple[int, int]] = []

    def add_segment(self, u: int, v: int) -> None:
        """Adiciona um trecho rodoviário bidirecional entre os entroncamentos u e v."""
        if u != v and v not in self.adj[u]:
            self.adj[u].add(v)
            self.adj[v].add(u)
            self.segments.append((min(u, v), max(u, v)))

    def is_fully_monitored(self, checkpoints: Set[int]) -> bool:
        """Verifica se todos os trechos possuem posto em pelo menos uma extremidade."""
        return all(u in checkpoints or v in checkpoints for u, v in self.segments)

    @staticmethod
    def generate_random(num_junctions: int, road_density: float, seed: int = None) -> "RoadNetwork":
        """Gera uma malha rodoviária aleatória (modelo Erdős–Rényi G(n, p))."""
        if seed is not None:
            random.seed(seed)
        network = RoadNetwork(num_junctions)
        for u in range(num_junctions):
            for v in range(u + 1, num_junctions):
                if random.random() < road_density:
                    network.add_segment(u, v)
        return network

    @staticmethod
    def generate_greedy_trap() -> "RoadNetwork":
        """
        Gera a malha rodoviária contraexemplo (7 entroncamentos, 6 trechos):
        - Entroncamento central E3 conecta-se a {E0, E1, E2} (grau 3).
        - Cada um de {E0, E1, E2} conecta-se a uma saída local {E4, E5, E6}.
        - Plano ótimo: {E0, E1, E2} -> 3 postos.
        - Guloso por grau: escolhe E3 primeiro e precisa de +3 postos -> 4 postos.
        """
        network = RoadNetwork(7)
        network.add_segment(3, 0)
        network.add_segment(3, 1)
        network.add_segment(3, 2)
        network.add_segment(0, 4)
        network.add_segment(1, 5)
        network.add_segment(2, 6)
        return network