import math
from typing import Set, List, Tuple
from road_network import RoadNetwork


def greedy_max_degree(network: RoadNetwork) -> Set[int]:
    """
    Heurística Gulosa por Grau Máximo:
    Instala postos iterativamente no entroncamento incidente ao maior número
    de trechos rodoviários ainda não fiscalizados.
    Complexidade: O(|V|^2 + |E|).
    """
    uncovered_segments = set(network.segments)
    checkpoints: Set[int] = set()

    while uncovered_segments:
        degree = {v: 0 for v in range(network.num_junctions)}
        for u, v in uncovered_segments:
            degree[u] += 1
            degree[v] += 1

        best_junction = max(degree, key=degree.get)
        checkpoints.add(best_junction)

        uncovered_segments = {
            (u, v) for (u, v) in uncovered_segments
            if u != best_junction and v != best_junction
        }

    return checkpoints


def greedy_2_approx(network: RoadNetwork) -> Set[int]:
    """
    Algoritmo Guloso de 2-Aproximação (baseado em emparelhamento maximal):
    Seleciona um trecho descoberto (u, v) e instala postos em AMBOS os
    entroncamentos u e v. Garante |C| <= 2 * |C*| em tempo O(|V| + |E|).
    """
    checkpoints: Set[int] = set()

    for u, v in network.segments:
        if u not in checkpoints and v not in checkpoints:
            checkpoints.add(u)
            checkpoints.add(v)

    return checkpoints


def _compute_lower_bound(uncovered_segments: List[Tuple[int, int]], num_junctions: int) -> int:
    """
    Calcula um limite inferior admissível combinando:
    1) Tamanho de um emparelhamento maximal guloso (trechos disjuntos).
    2) Cota pelo grau máximo residual: ceil(|E_rest| / Delta).
    """
    if not uncovered_segments:
        return 0

    matched_junctions: Set[int] = set()
    matching_size = 0
    degree = [0] * num_junctions

    for u, v in uncovered_segments:
        degree[u] += 1
        degree[v] += 1
        if u not in matched_junctions and v not in matched_junctions:
            matched_junctions.add(u)
            matched_junctions.add(v)
            matching_size += 1

    max_deg = max(degree)
    degree_bound = math.ceil(len(uncovered_segments) / max_deg) if max_deg > 0 else 0

    return max(matching_size, degree_bound)


def exact_branch_and_bound(network: RoadNetwork) -> Tuple[Set[int], int]:
    """
    Algoritmo Exato com Backtracking e Poda (Branch and Bound):
    - Upper Bound inicial: solução do Guloso por Grau Máximo.
    - Ramificação assimétrica: escolhe o entroncamento v de maior grau residual.
      * Ramo 1: instala posto em v.
      * Ramo 2: não instala em v (obriga instalar em todos os vizinhos de v).
    - Poda por Lower Bound admissível.
    Retorna: (conjunto ótimo de entroncamentos, total de nós expandidos).
    """
    best_checkpoints: Set[int] = greedy_max_degree(network)
    nodes_visited = 0

    def backtrack(uncovered_segments: List[Tuple[int, int]], current_checkpoints: Set[int]) -> None:
        nonlocal best_checkpoints, nodes_visited
        nodes_visited += 1

        if not uncovered_segments:
            if len(current_checkpoints) < len(best_checkpoints):
                best_checkpoints = set(current_checkpoints)
            return

        lb = _compute_lower_bound(uncovered_segments, network.num_junctions)
        if len(current_checkpoints) + lb >= len(best_checkpoints):
            return

        degree = {}
        for u, v in uncovered_segments:
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
        branch_v = max(degree, key=degree.get)

        # Ramo 1: INSTALA posto em branch_v
        next_with_v = [
            (u, w) for (u, w) in uncovered_segments
            if u != branch_v and w != branch_v
        ]
        current_checkpoints.add(branch_v)
        backtrack(next_with_v, current_checkpoints)
        current_checkpoints.remove(branch_v)

        # Ramo 2: NÃO INSTALA posto em branch_v -> todos os vizinhos recebem postos
        neighbors = {
            w if u == branch_v else u
            for (u, w) in uncovered_segments
            if u == branch_v or w == branch_v
        }
        if len(current_checkpoints) + len(neighbors) < len(best_checkpoints):
            next_without_v = [
                (u, w) for (u, w) in uncovered_segments
                if u not in neighbors and w not in neighbors
            ]
            current_checkpoints.update(neighbors)
            backtrack(next_without_v, current_checkpoints)
            current_checkpoints.difference_update(neighbors)

    backtrack(list(network.segments), set())
    return best_checkpoints, nodes_visited