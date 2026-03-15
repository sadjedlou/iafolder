# -*- coding: utf-8 -*-
"""
TP 1 - Algorithmes de Recherche - Reseau Routier Algerien (Carte Simulee)
1CS - Intelligence Artificielle

Algorithmes implementes :
  - BFS  (Breadth-First Search)
  - UCS  (Uniform Cost Search)
  - A*   (A-Star Search)

Carte simulee : villes algeriennes avec coordonnees GPS reelles
"""

import heapq
import math
import time
import matplotlib.pyplot as plt
from collections import deque

# ─────────────────────────────────────────────────────────────
# 1. DEFINITION DE LA CARTE (Villes algeriennes simulees)
# ─────────────────────────────────────────────────────────────

CITIES = {
    "Alger":       (36.7372, 3.0865),
    "Blida":       (36.4703, 2.8277),
    "Medea":       (36.2637, 2.7539),
    "Boufarik":    (36.5742, 2.9156),
    "Larbaa":      (36.5603, 3.1619),
    "Bougara":     (36.5269, 3.0781),
    "Mouzaia":     (36.4800, 2.6900),
    "Ain Defla":   (36.2641, 1.9669),
    "Chlef":       (36.1647, 1.3317),
    "Tipaza":      (36.5894, 2.4469),
    "Boumerdes":   (36.7663, 3.4773),
    "Tizi Ouzou":  (36.7169, 4.0497),
}

# Routes : (ville_A, ville_B, distance_km)
ROADS = [
    ("Alger",    "Blida",      45),
    ("Alger",    "Boufarik",   35),
    ("Alger",    "Larbaa",     30),
    ("Alger",    "Bougara",    32),
    ("Alger",    "Boumerdes",  28),
    ("Alger",    "Tipaza",     68),
    ("Blida",    "Boufarik",   12),
    ("Blida",    "Medea",      60),
    ("Blida",    "Mouzaia",    20),
    ("Boufarik", "Larbaa",     25),
    ("Boufarik", "Bougara",    18),
    ("Medea",    "Ain Defla",  80),
    ("Ain Defla","Chlef",      75),
    ("Tipaza",   "Chlef",     110),
    ("Boumerdes","Tizi Ouzou", 60),
    ("Larbaa",   "Bougara",    10),
    ("Mouzaia",  "Ain Defla",  90),
]

# ─────────────────────────────────────────────────────────────
# 2. CONSTRUCTION DU GRAPHE
# ─────────────────────────────────────────────────────────────

def build_graph(cities, roads):
    graph = {city: [] for city in cities}
    for city_a, city_b, dist in roads:
        graph[city_a].append((city_b, dist))
        graph[city_b].append((city_a, dist))
    return graph

GRAPH = build_graph(CITIES, ROADS)

# ─────────────────────────────────────────────────────────────
# 3. HEURISTIQUE EUCLIDIENNE (pour A*)
# ─────────────────────────────────────────────────────────────

def heuristic(city_a, city_b):
    """
    Distance a vol d'oiseau en km.
    Admissible  : ne surestime jamais la distance reelle sur route.
    Consistante : h(n) <= cout(n->n') + h(n')
    """
    lat1, lon1 = CITIES[city_a]
    lat2, lon2 = CITIES[city_b]
    dx = (lon2 - lon1) * 111.32 * math.cos(math.radians((lat1 + lat2) / 2))
    dy = (lat2 - lat1) * 110.54
    return math.sqrt(dx**2 + dy**2)

# ─────────────────────────────────────────────────────────────
# 4. RECONSTRUCTION DU CHEMIN
# ─────────────────────────────────────────────────────────────

def reconstruct_path(came_from, start, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from.get(node)
    path.reverse()
    return path if path[0] == start else []

def path_cost(path):
    total = 0
    for i in range(len(path) - 1):
        u, v = path[i], path[i+1]
        for neighbor, cost in GRAPH[u]:
            if neighbor == v:
                total += cost
                break
    return total

# ─────────────────────────────────────────────────────────────
# 5. BFS - Breadth-First Search
# ─────────────────────────────────────────────────────────────

def bfs(start, goal):
    """
    BFS : file FIFO, explore niveau par niveau.
    NON optimal dans un graphe pondere.
    """
    frontier = deque([start])
    came_from = {start: None}
    expanded = 0
    t0 = time.perf_counter()

    while frontier:
        node = frontier.popleft()
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, path_cost(path), expanded, time.perf_counter() - t0
        for neighbor, _ in GRAPH[node]:
            if neighbor not in came_from:
                came_from[neighbor] = node
                frontier.append(neighbor)

    return [], float('inf'), expanded, time.perf_counter() - t0

# ─────────────────────────────────────────────────────────────
# 6. UCS - Uniform Cost Search
# ─────────────────────────────────────────────────────────────

def ucs(start, goal):
    """
    UCS : file de priorite sur le cout cumule.
    OPTIMAL si tous les couts >= 0.
    """
    frontier = [(0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}
    expanded = 0
    t0 = time.perf_counter()

    while frontier:
        current_cost, node = heapq.heappop(frontier)
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, path_cost(path), expanded, time.perf_counter() - t0
        for neighbor, edge_cost in GRAPH[node]:
            new_cost = current_cost + edge_cost
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = node
                heapq.heappush(frontier, (new_cost, neighbor))

    return [], float('inf'), expanded, time.perf_counter() - t0

# ─────────────────────────────────────────────────────────────
# 7. A* - A-Star Search
# ─────────────────────────────────────────────────────────────

def astar(start, goal):
    """
    A* : f(n) = g(n) + h(n)
    g(n) = cout reel, h(n) = heuristique euclidienne.
    OPTIMAL si h est admissible.
    """
    h0 = heuristic(start, goal)
    frontier = [(h0, 0, start)]
    came_from = {start: None}
    g_score = {start: 0}
    expanded = 0
    t0 = time.perf_counter()

    while frontier:
        f, g, node = heapq.heappop(frontier)
        expanded += 1
        if node == goal:
            path = reconstruct_path(came_from, start, goal)
            return path, path_cost(path), expanded, time.perf_counter() - t0
        for neighbor, edge_cost in GRAPH[node]:
            new_g = g + edge_cost
            if neighbor not in g_score or new_g < g_score[neighbor]:
                g_score[neighbor] = new_g
                came_from[neighbor] = node
                h = heuristic(neighbor, goal)
                heapq.heappush(frontier, (new_g + h, new_g, neighbor))

    return [], float('inf'), expanded, time.perf_counter() - t0

# ─────────────────────────────────────────────────────────────
# 8. VISUALISATION DE LA CARTE
# ─────────────────────────────────────────────────────────────

def visualize_paths(results_dict, title="Carte Algerienne - BFS / UCS / A*"):
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.patch.set_facecolor('#1a1a2e')

    algo_colors = {"BFS": "#FFA500", "UCS": "#4A90D9", "A*": "#00CED1"}

    for ax, (algo_name, (path, dist, expanded, elapsed)) in zip(axes, results_dict.items()):
        ax.set_facecolor('#16213e')

        # Toutes les routes en gris
        for city_a, city_b, _ in ROADS:
            la1, lo1 = CITIES[city_a]
            la2, lo2 = CITIES[city_b]
            ax.plot([lo1, lo2], [la1, la2], color='#444466', linewidth=1.5, zorder=1)

        # Chemin trouve
        color = algo_colors[algo_name]
        if path and len(path) > 1:
            for i in range(len(path) - 1):
                la1, lo1 = CITIES[path[i]]
                la2, lo2 = CITIES[path[i+1]]
                ax.plot([lo1, lo2], [la1, la2], color=color,
                        linewidth=5, zorder=3, solid_capstyle='round')

        # Toutes les villes
        for city, (lat, lon) in CITIES.items():
            ax.scatter(lon, lat, color='white', s=50, zorder=4)
            ax.annotate(city, (lon, lat), textcoords="offset points",
                        xytext=(5, 4), fontsize=7.5, color='#cccccc', zorder=5)

        # Depart (vert) et Arrivee (rouge)
        if path:
            la_s, lo_s = CITIES[path[0]]
            la_g, lo_g = CITIES[path[-1]]
            ax.scatter(lo_s, la_s, color='#00FF88', s=180, zorder=6,
                       edgecolors='white', linewidths=2, label='Depart')
            ax.scatter(lo_g, la_g, color='#FF4444', s=180, zorder=6,
                       edgecolors='white', linewidths=2, label='Arrivee')

        status = "NON optimal" if algo_name == "BFS" else "Optimal"
        ax.set_title(
            f"{algo_name} ({status})\n"
            f"{dist:.0f} km  |  {expanded} noeuds  |  {elapsed*1000:.2f} ms",
            color='white', fontsize=11, fontweight='bold', pad=10
        )
        ax.tick_params(colors='#888888', labelsize=7)
        for spine in ax.spines.values():
            spine.set_color('#333355')
        ax.legend(loc='lower left', fontsize=8,
                  facecolor='#16213e', labelcolor='white', edgecolor='#555577')

    fig.suptitle(title, color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("shortest_path.png", dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print("Image sauvegardee : shortest_path.png")
    plt.show()

# ─────────────────────────────────────────────────────────────
# 9. TABLEAU COMPARATIF
# ─────────────────────────────────────────────────────────────

def plot_table(all_results):
    fig, ax = plt.subplots(figsize=(13, len(all_results) * 0.55 + 2))
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#1a1a2e')
    ax.axis('off')

    col_labels = ["Paire de villes", "Algo", "Distance (km)", "Noeuds", "Temps (ms)"]
    table_data = [
        [r['pair'], r['algo'], f"{r['dist']:.0f}", str(r['expanded']), f"{r['time']*1000:.3f}"]
        for r in all_results
    ]

    color_map = {"BFS": "#FFA50044", "UCS": "#4A90D944", "A*": "#00CED144"}
    row_colors = [[color_map[r['algo']]] * len(col_labels) for r in all_results]

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellColours=row_colors,
        loc='center', cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.9)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#444466')
        if row == 0:
            cell.set_facecolor('#2a2a4e')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_text_props(color='white')

    ax.set_title("Tableau comparatif : BFS / UCS / A*",
                 color='white', fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig("comparison_table.png", dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    print("Tableau sauvegarde : comparison_table.png")
    plt.show()

# ─────────────────────────────────────────────────────────────
# 10. EXPERIENCES (5 paires de villes)
# ─────────────────────────────────────────────────────────────

city_pairs = [
    ("Alger",    "Medea"),
    ("Blida",    "Chlef"),
    ("Alger",    "Tizi Ouzou"),
    ("Boufarik", "Ain Defla"),
    ("Mouzaia",  "Boumerdes"),
]

print("=" * 65)
print("        RESULTATS EXPERIMENTAUX")
print("=" * 65)
print(f"{'Paire':<25} {'Algo':<5} {'Dist(km)':>10} {'Noeuds':>8} {'Temps(ms)':>11}")
print("-" * 65)

all_results = []

for start, goal in city_pairs:
    for algo_name, algo_fn in [("BFS", bfs), ("UCS", ucs), ("A*", astar)]:
        path, dist, expanded, elapsed = algo_fn(start, goal)
        all_results.append({
            'pair': f"{start} -> {goal}",
            'algo': algo_name,
            'dist': dist,
            'expanded': expanded,
            'time': elapsed,
            'path': path,
        })
        print(f"{start+' -> '+goal:<25} {algo_name:<5} {dist:>10.0f} {expanded:>8} {elapsed*1000:>11.3f}")

print("=" * 65)

# ─────────────────────────────────────────────────────────────
# 11. VISUALISATION (premiere paire : Alger -> Medea)
# ─────────────────────────────────────────────────────────────

first_start, first_goal = city_pairs[0]
title_str = f"{first_start} -> {first_goal}  |  BFS vs UCS vs A*"

results_to_plot = {}
for r in all_results:
    if r['pair'] == f"{first_start} -> {first_goal}":
        results_to_plot[r['algo']] = (r['path'], r['dist'], r['expanded'], r['time'])

visualize_paths(results_to_plot, title=title_str)
plot_table(all_results)

# ─────────────────────────────────────────────────────────────
# 12. REPONSES AUX QUESTIONS THEORIQUES
# ─────────────────────────────────────────────────────────────

print("""
=================================================================
       REPONSES AUX QUESTIONS THEORIQUES
=================================================================
Q1 - Pourquoi BFS n'est pas optimal dans un graphe pondere ?
  BFS minimise le nombre d'aretes, pas la somme des poids.
  Un chemin avec moins d'etapes peut etre plus long en distance.

Q2 - UCS est-il optimal ?
  Oui, si tous les couts sont >= 0. UCS etend toujours le
  noeud de cout cumule minimal => solution optimale garantie.

Q3 - Sous quelle condition A* est-il optimal ?
  Si l'heuristique h est ADMISSIBLE (ne surestime jamais).
  Notre heuristique euclidienne est admissible car la distance
  a vol d'oiseau <= distance reelle sur route.

Q4 - Que se passe-t-il si h surestime ?
  A* n'est plus optimal. Il peut ignorer de bons chemins
  et retourner une solution sous-optimale.
=================================================================
""")
