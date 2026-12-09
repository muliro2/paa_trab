import time
import matplotlib.pyplot as plt
from road_network import RoadNetwork
from solvers import exact_branch_and_bound, greedy_max_degree, greedy_2_approx


def format_junctions(junctions: set) -> str:
    return "{" + ", ".join(f"E{j}" for j in sorted(junctions)) + "}"


def run_counterexample_demo() -> None:
    print("=== 1. DEMONSTRAÇÃO DE CONTRAEXEMPLO (MALHA ARMADILHA) ===")
    net = RoadNetwork.generate_greedy_trap()

    opt, nodes = exact_branch_and_bound(net)
    g_deg = greedy_max_degree(net)
    g_2ap = greedy_2_approx(net)

    print(f"Entroncamentos: {net.num_junctions} | Trechos rodoviários: {len(net.segments)}")
    print(f"Exato (Branch & Bound): {len(opt)} postos -> {format_junctions(opt)} (nós: {nodes})")
    print(f"Guloso (Grau Máximo)  : {len(g_deg)} postos -> {format_junctions(g_deg)}")
    print(f"Guloso (2-Aproximação): {len(g_2ap)} postos -> {format_junctions(g_2ap)}\n")


def run_benchmark() -> None:
    print("=== 2. BENCHMARK EXPERIMENTAL (MALHAS ALEATÓRIAS G(n, p=0.25)) ===")
    sizes = [10, 14, 18, 22, 26, 30, 34]
    road_density = 0.25

    times_exact, times_deg, times_2ap = [], [], []
    sizes_exact, sizes_deg, sizes_2ap = [], [], []

    header = (
        f"{'|V|':>4} | {'|E|':>4} | {'Ótimo':>6} | {'G.Grau':>6} | {'G.2-Ap':>6} | "
        f"{'Nós B&B':>8} | {'T.Exato(ms)':>11} | {'T.Grau(ms)':>10} | {'T.2Ap(ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    for idx, n in enumerate(sizes):
        net = RoadNetwork.generate_random(n, road_density, seed=42 + idx)

        # 1. Exato (Branch & Bound)
        t0 = time.perf_counter()
        c_exact, nodes = exact_branch_and_bound(net)
        t_exact = (time.perf_counter() - t0) * 1000

        # 2. Guloso por Grau Máximo
        t0 = time.perf_counter()
        c_deg = greedy_max_degree(net)
        t_deg = (time.perf_counter() - t0) * 1000

        # 3. Guloso de 2-Aproximação
        t0 = time.perf_counter()
        c_2ap = greedy_2_approx(net)
        t_2ap = (time.perf_counter() - t0) * 1000

        assert (
            net.is_fully_monitored(c_exact)
            and net.is_fully_monitored(c_deg)
            and net.is_fully_monitored(c_2ap)
        )

        times_exact.append(t_exact)
        times_deg.append(t_deg)
        times_2ap.append(t_2ap)

        sizes_exact.append(len(c_exact))
        sizes_deg.append(len(c_deg))
        sizes_2ap.append(len(c_2ap))

        print(
            f"{n:>4} | {len(net.segments):>4} | {len(c_exact):>6} | {len(c_deg):>6} | {len(c_2ap):>6} | "
            f"{nodes:>8} | {t_exact:>11.3f} | {t_deg:>10.3f} | {t_2ap:>9.3f}"
        )

    generate_plots(sizes, times_exact, times_deg, times_2ap, sizes_exact, sizes_deg, sizes_2ap)


def generate_plots(sizes, t_exact, t_deg, t_2ap, s_exact, s_deg, s_2ap) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, t_exact, marker="o", label="Exato (Branch & Bound)")
    plt.plot(sizes, t_deg, marker="s", label="Guloso (Grau Máximo)")
    plt.plot(sizes, t_2ap, marker="^", label="Guloso (2-Aproximação)")
    plt.title("Tempo de Execução vs. Número de Entroncamentos")
    plt.xlabel("Entroncamentos na Malha (|V|)")
    plt.ylabel("Tempo (ms)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("tempo_execucao.png", dpi=300)

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, s_exact, marker="o", label="Ótimo (Branch & Bound)")
    plt.plot(sizes, s_deg, marker="s", label="Guloso (Grau Máximo)")
    plt.plot(sizes, s_2ap, marker="^", label="Guloso (2-Aproximação)")
    plt.title("Postos de Fiscalização Instalados (Menor é Melhor)")
    plt.xlabel("Entroncamentos na Malha (|V|)")
    plt.ylabel("Postos Instalados (|C|)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("qualidade_solucao.png", dpi=300)
    print("\nGráficos salvos: 'tempo_execucao.png' e 'qualidade_solucao.png'")


if __name__ == "__main__":
    run_counterexample_demo()
    run_benchmark()