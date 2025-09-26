# kolam_analyzer.py
import cv2
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import turtle

# -----------------------------
# IMPROVED DOT DETECTION
# -----------------------------

def detect_dots(image_path, show=True):
    """
    Robust dot detection using SimpleBlobDetector for white dots on dark background.
    Returns list of (x, y) positions and binary mask.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read image. Check path.")

    # Invert image so dots are black on white
    img_inv = cv2.bitwise_not(img)

    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(img_inv)

    # Threshold
    _, th = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Morphology to remove noise
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

    # SimpleBlobDetector parameters
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 5
    params.maxArea = 5000
    params.filterByCircularity = True
    params.minCircularity = 0.5
    params.filterByInertia = False
    params.filterByConvexity = False
    detector = cv2.SimpleBlobDetector_create(params)

    keypoints = detector.detect(th)
    points = [(int(k.pt[0]), int(k.pt[1])) for k in keypoints]

    if show:
        plt.figure(figsize=(8,8))
        plt.imshow(img, cmap='gray')
        if points:
            xs, ys = zip(*points)
            plt.scatter(xs, ys, c='r', s=40)
        plt.title(f"Detected {len(points)} dots")
        plt.axis('off')
        plt.show()

    if not points:
        print("❌ No dots detected. Try adjusting blob parameters or input image.")
    return points, th



# -----------------------------
# STEP 2: Cluster dots into grid
# -----------------------------
def cluster_to_grid(points, approximate_rows=7, approximate_cols=7):
    """
    Map detected points to a rectangular grid by clustering x and y separately.
    Returns grid (binary matrix) and mapping grid->image centers.
    """
    if not points:   # no dots detected
        print("⚠️ No points detected, returning empty grid.")
        return np.zeros((0,0), dtype=int), []

    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])

    def cluster_1d(vals, k_guess):
        vals_sorted = np.sort(vals)
        diffs = np.diff(vals_sorted)
        if len(diffs) < k_guess-1:
            centers = np.linspace(vals_sorted[0], vals_sorted[-1], k_guess)
            return centers
        idxs = np.argsort(diffs)[-(k_guess-1):] if k_guess-1 > 0 else []
        cut_positions = np.sort(idxs + 1)
        groups = []
        start = 0
        for cp in cut_positions:
            groups.append(vals_sorted[start:cp])
            start = cp
        groups.append(vals_sorted[start:])
        centers = [np.mean(g) for g in groups if len(g) > 0]
        return centers

    x_centers = cluster_1d(xs, approximate_cols)
    y_centers = cluster_1d(ys, approximate_rows)

    # Create grid cell centers
    grid_centers = []
    for ry in y_centers:
        row = []
        for cx in x_centers:
            row.append((cx, ry))
        grid_centers.append(row)

    # Map detected points to nearest grid cell
    rows = len(y_centers)
    cols = len(x_centers)
    grid = np.zeros((rows, cols), dtype=int)
    for (px, py) in points:
        dmin = 1e9
        best = None
        for i in range(rows):
            for j in range(cols):
                cx, cy = grid_centers[i][j]
                d = (px-cx)**2 + (py-cy)**2
                if d < dmin:
                    dmin = d
                    best = (i,j)
        if best:
            grid[best] = 1
    return grid, grid_centers


# -----------------------------
# STEP 3: Trace Kolam Path
# -----------------------------
def trace_path(grid, centers):
    """
    Build graph of dot grid and trace path using DFS/Eulerian logic.
    Returns list of path points (image coords).
    """
    G = nx.Graph()
    rows, cols = grid.shape

    # Add nodes and edges
    for i in range(rows):
        for j in range(cols):
            if grid[i,j] == 1:
                G.add_node((i,j), pos=centers[i][j])
                for di, dj in [(-1,0),(1,0),(0,-1),(0,1), (-1,-1),(1,1),(-1,1),(1,-1)]:
                    ni, nj = i+di, j+dj
                    if 0<=ni<rows and 0<=nj<cols and grid[ni,nj]==1:
                        G.add_edge((i,j),(ni,nj))

    if G.number_of_edges() == 0:
        return []

    # Eulerian path if possible
    if nx.is_eulerian(G):
        path = list(nx.eulerian_circuit(G))
    else:
        path = list(nx.dfs_edges(G))

    traced = [centers[i][j] for (i,j) in [path[0][0]] + [v for u,v in path]]
    return traced


# -----------------------------
# STEP 4: Draw with Turtle
# -----------------------------
def draw_with_turtle(path_points, scale=1.0):
    """
    Recreate kolam path using turtle graphics.
    """
    turtle.speed(0)
    turtle.hideturtle()
    turtle.penup()
    if not path_points:
        print("No path points to draw.")
        return
    start = path_points[0]
    turtle.goto(start[0]*scale, -start[1]*scale)
    turtle.pendown()

    for (x,y) in path_points[1:]:
        turtle.goto(x*scale, -y*scale)

    turtle.done()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    image_path = "my_kolam-2.jpg"  # replace with your input image
    points, binmask = detect_dots(image_path, show=True)

    if not points:
        print("❌ No dots detected. Try adjusting thresholding or using a clearer image.")
        exit()
    # Cluster into grid
    grid, centers = cluster_to_grid(points, approximate_rows=7, approximate_cols=7)
    print("Detected grid:\n", grid)

    # Path tracing
    path_points = trace_path(grid, centers)
    print(f"Traced {len(path_points)} path points")

    # Optional: visualize traced path on image
    plt.figure(figsize=(6,6))
    plt.imshow(binmask, cmap='gray')
    if path_points:
        xs, ys = zip(*path_points)
        plt.plot(xs, ys, 'r-', linewidth=2)
    plt.axis('off')
    plt.show()

    # Draw using turtle
    draw_with_turtle(path_points, scale=0.5)



