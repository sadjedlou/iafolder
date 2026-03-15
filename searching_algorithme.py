import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt 

# CHOOSING A GEOGRAPHIC REGION TO EXTRACT WITH osmnx :
place = "Algiers, Algeria"

# CONVERTING THE REGION INTO A GRAPH WITH osmnx :
G = ox.graph_from_place(place, network_type="drive")

# CONVERTING A REGION NAME INTO COORDINATES: (LATITUDE, LONGITUDE)
start = ox.geocode("Blida, Algeria")
goal = ox.geocode("Algiers, Algeria")

# CONVERTING THE GEOGRAPHIC COORDINATES INTO GRAPHE NODES: (LONGITUDE, LATITUDE), THAT'S WHY WE USE THE "start[1], start[0]" AND NOT THE OPPOSITE: 
orig_node = ox.distance.nearest_nodes(G, start[1], start[0])
dest_node = ox.distance.nearest_nodes(G, goal[1], goal[0])

# SO "start" IS A GEOGRAPHIC POINT NOT A NODE OF THE GRAPH.. BUT "orig_node" IS THE CORRESPONDING GRAPH NODE



# IMPLEMENTING THE SEARCH ALGORITHMS:

    # BREADTH FIRST SEARCH (BFS):
    
def BFS(G, start, goal):
    queue = [[start]]
    visited = set()
    
    while queue:
        path = queue.pop(0) # pop(0) to work in a FIFO way
        current_node = path[-1] # we take the last element in the "path" list
        
        # in case the last node in the path is already visited:
        if current_node in visited:
            continue # we move to the next element in the same list 
        
        visited.add(current_node) # add the node to the visited nodes list
        
        # in case we reached the goal state:
        if current_node == goal:
            return path # returning the result
        
        # exploring the adjacent nodes of the current node:
        else:
            neighbors = G.neighbors(current_node)
            for next_node in neighbors:
                new_path = path.copy()
                new_path.append(next_node)
                queue.append(new_path)
                
    # UNIFORM COST SEARCH (UCS):
        # FUNCTION TO CALCULATE THE TOTAL COST OF A PATH:
        
def PATH_COST(path):
    total_cost = 0 # initialization
    for (node, cost) in path: # exploring every node in the path
        total_cost = total_cost + cost # summing the costs of the explored edges
    return total_cost # returning the result

        #UCS:
        
def UCS(G, start, goal):
    priority_queue = [[(start, 0)]] # we use the form: (edge, cost) to consider the weights of the edges
    visited = set()
    while priority_queue:
        priority_queue.sort(key=PATH_COST) # sorting paths according to their COST
        path = priority_queue.pop(0) # pop(0) to work in a FIFO way, extracting the path with the least cost
        
        # we follow the same steps as the BFS's:
        
        current_node = path[-1][0] # retrieving the last element of the list
        
        # in case the last node in the path is already visited:
        if current_node in visited:
            continue # we move to the next element in the same list 
        
        visited.add(current_node) # add the node to the visited nodes list
        
        # in case we reached the goal state:
        if current_node == goal:
            return path # returning the result
        
        
        # exploring the adjacent nodes of the current node:
        neighbors = G.neighbors(current_node)

        for next_node in neighbors:
            if next_node in visited:
                continue

            edge_data = G.get_edge_data(current_node, next_node) # retrieving data of the edge
            cost = edge_data[0].get("length", 1) # retrieving the cost of the edge

            new_path = path.copy()
            new_path.append((next_node, cost))
            priority_queue.append(new_path)

    return None

    # A-STAR ALGORITHM:
        # HEURISTIC FUNCTION:

def HEURISTIC(G, start, goal):
    x1 = G.nodes[start]['x']
    y1 = G.nodes[start]['y']
    
    x2 = G.nodes[goal]['x']
    y2 = G.nodes[goal]['y']
    
    return ((x1 - x2)**2 + (y1 - y2)**2) ** (1/2)

        # f(n):
        
def f_score(path, G, goal):
    g_cost = PATH_COST(path)
    
    current_node = path[-1][0]
    
    h_cost = HEURISTIC(G, current_node, goal)
    
    return g_cost + h_cost

        # A* :

def A_STAR(G, start, goal):
    priority_queue = [[(start, 0)]] # we use the form: (edge, cost) to consider the weights of the edges
    visited = set()

    while priority_queue:
        priority_queue.sort(
            key=lambda path: PATH_COST(path) + HEURISTIC(G, path[-1][0], goal) # sorting paths according to f(n) = g(n) + h(n)
        )
        
        path = priority_queue.pop(0)
        current_node = path[-1][0]

        if current_node in visited:
            continue

        visited.add(current_node)

        if current_node == goal:
            return path

        neighbors = G.neighbors(current_node)

        for next_node in neighbors:
            if next_node in visited:
                continue

            edge_data = G.get_edge_data(current_node, next_node)
            cost = edge_data[0].get("length", 1)

            new_path = path.copy()
            new_path.append((next_node, cost))
            priority_queue.append(new_path)

    return None

# APPLYING THE SEARCH ALGORITHMS:
    # CHOOSING THE 5 PAIRS OF CITIES TO TEST:
tests = [
    ("Blida, Algeria", "Algiers, Algeria"),         #PAIR 01: BLIDA --> ALGIERS
    ("Boumerdes, Algeria", "Algiers, Algeria"),     #PAIR 02: BOUMERDES --> ALGIERS
    ("Tipaza, Algeria", "Blida, Algeria"),          #PAIR 03: TIPAZA --> BLIDA
    ("Cherchell, Algeria", "Algiers, Algeria"),     #PAIR 04: CHERCHELL --> ALGIERS
    ("Medea, Algeria", "Algiers, Algeria"),         #PAIR 05: MEDEA --> ALGIERS
]

    # TESTING EVERY SINGLE PAIR OF CITIES:
for start_city, goal_city in tests:
    
    print(f"\nTesting: {start_city} -> {goal_city}")
    
    # CONVERTING A REGION NAME INTO COORDINATES: (LATITUDE, LONGITUDE)
    start = ox.geocode(start_city)
    goal = ox.geocode(goal_city)
    
    # CONVERTING THE GEOGRAPHIC COORDINATES INTO GRAPHE NODES: (LONGITUDE, LATITUDE)
    orig_node = ox.distance.nearest_nodes(G, start[1], start[0])
    dest_node = ox.distance.nearest_nodes(G, goal[1], goal[0])
    
    # APPLYING BFS:
    
    bfs_path = BFS(G, orig_node, dest_node)

    if bfs_path:
        print("BFS path found, length:", len(bfs_path))
        fig, ax = ox.plot_graph_route( G, bfs_path, route_color='blue', node_size=0)
    else:
        print("BFS: No path found")
    
    # APPLYING UCS:
    
    ucs_path = UCS(G, orig_node, dest_node)
    if ucs_path:
        ucs_nodes = [node for node, _ in ucs_path]  # extraire uniquement les nœuds
        print("✅ UCS path found, length:", len(ucs_nodes))
        fig, ax = ox.plot_graph_route(G, ucs_nodes, route_color='red', node_size=0)
    else:
        print("❌ UCS: No path found")    
    
    # APPLYING A*:
    
    a_star_path = A_STAR(G, orig_node, dest_node)
    if a_star_path:
        a_star_nodes = [node for node, _ in a_star_path]  # extraire uniquement les nœuds
        print("✅ A* path found, length:", len(a_star_nodes))
        fig, ax = ox.plot_graph_route(G, a_star_nodes, route_color='green', node_size=0)
    else:
        print("❌ A*: No path found")
