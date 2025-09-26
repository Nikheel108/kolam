# kolam_toolkit.py
"""
Kolam Toolkit
- Robust dot detection (Hough + Blob + morphology + subpixel)
- Perspective correction (warp to grid)
- Grid inference
- Single-stroke generation (Eulerian heuristic)
- Image exports
"""

import cv2
import numpy as np
import math
import os
from PIL import Image, ImageDraw
import networkx as nx  # pip install networkx
from collections import defaultdict
import matplotlib.pyplot as plt

# ---------- Helpers ----------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def imread_rgb(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def save_rgb(img_rgb, path):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)

# ---------- Perspective correction ----------
def find_document_corners(img_gray, debug=False):
    # find largest contour that looks like a rectangle (assumes kolam area has strong edges)
    blurred = cv2.GaussianBlur(img_gray, (5,5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:10]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4,2)
            if debug: print("Found quad by contours.")
            return order_points(pts)
    # fallback: use convex hull of strong edges, then bounding rect
    pts = np.column_stack(np.where(edged > 0))[::-1].T
    if pts.size == 0:
        return None
    hull = cv2.convexHull(np.array(pts).reshape(-1,2))
    peri = cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, 0.02*peri, True)
    if approx.shape[0] >= 4:
        # take bounding rect of hull
        x,y,w,h = cv2.boundingRect(hull)
        quad = np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])
        return order_points(quad)
    return None

def order_points(pts):
    # order: tl, tr, br, bl
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def warp_to_rect(img_rgb, dst_size=(800,800), debug=False):
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    corners = find_document_corners(img_gray, debug=debug)
    if corners is None:
        return img_rgb  # no warp
    dst = np.array([[0,0],[dst_size[0]-1,0],[dst_size[0]-1,dst_size[1]-1],[0,dst_size[1]-1]], dtype='float32')
    M = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), M, dst_size)
    return cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

# ---------- Dot detection (combined) ----------
def detect_dots_combined(img_rgb, params=None, debug=False):
    """
    Returns list of (x,y) centroids (float) in image coordinates (RGB space).
    params: dict to tweak thresholds
    """
    if params is None: params = {}
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # 1) Adaptive threshold + morphology for bright-white dots on dark bg
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    # 2) Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < params.get('min_area', 10) or area > params.get('max_area', 2000):
            continue
        x,y,wc,hc = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        ar = wc / (hc + 1e-6)
        # accept roughly circular-ish
        if 0.4 < ar < 2.5:
            candidates.append(tuple(centroids[i]))

    # 3) Hough Circles on blurred image for robust circle detection (scale)
    bl = cv2.medianBlur(gray, 5)
    circles = None
    try:
        circles = cv2.HoughCircles(bl, cv2.HOUGH_GRADIENT, dp=1.2, minDist=10,
                                   param1=50, param2=30,
                                   minRadius=params.get('min_radius', 3), maxRadius=params.get('max_radius', 40))
    except Exception:
        circles = None
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x,y,r) in circles:
            candidates.append((float(x), float(y)))

    # 4) SimpleBlobDetector fallback for irregular dots
    blob_params = cv2.SimpleBlobDetector_Params()
    blob_params.filterByArea = True
    blob_params.minArea = params.get('blob_min_area', 10)
    blob_params.maxArea = params.get('blob_max_area', 2000)
    blob_params.filterByCircularity = False
    blob_params.filterByConvexity = False
    blob_params.filterByInertia = False
    detector = cv2.SimpleBlobDetector_create(blob_params)
    keypoints = detector.detect(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    for k in keypoints:
        candidates.append((k.pt[0], k.pt[1]))

    # 5) Remove duplicates (within small radius) and refine centroids
    pts = []
    for c in candidates:
        x,y = c
        found = False
        for i,(xx,yy) in enumerate(pts):
            if (xx - x)**2 + (yy - y)**2 < 25:  # within 5 px
                # average
                pts[i] = ((xx + x)/2.0, (yy + y)/2.0)
                found = True
                break
        if not found:
            pts.append((x,y))

    # 6) Subpixel refinement: for each centroid, use image moments or cornerSubPix
    corners = np.float32([[p] for p in pts])
    if len(corners) >= 1:
        try:
            win = (5,5)
            zero = (-1,-1)
            gray_f = np.float32(gray)
            cv2.cornerSubPix(gray, np.float32(corners), win, zero,
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
            pts = [(float(c[0][0]), float(c[0][1])) for c in corners]
        except Exception:
            # skip refinement if fails
            pass

    # Sort for deterministic order
    pts = sorted(pts, key=lambda p: (p[1], p[0]))
    if debug:
        print(f"Detected {len(pts)} candidate dots.")
    return pts

# ---------- Grid inference (clustering rows/cols) ----------
def infer_grid(pts, debug=False):
    # pts: list of (x,y)
    if len(pts) == 0:
        return None
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    # cluster rows by y using 1D clustering with gap threshold = median gap * 1.3
    def cluster_1d(vals):
        vals = np.sort(vals)
        if len(vals) == 1: return [vals]
        diffs = np.diff(vals)
        med = np.median(diffs)
        th = med * 1.4 if med>0 else 10
        groups = []
        cur = [vals[0]]
        for v,d in zip(vals[1:], diffs):
            if d > th:
                groups.append(cur)
                cur = [v]
            else:
                cur.append(v)
        groups.append(cur)
        return groups
    row_groups = cluster_1d(ys)
    col_groups = cluster_1d(xs)
    rows = [float(np.mean(r)) for r in row_groups]
    cols = [float(np.mean(c)) for c in col_groups]
    # map into grid coordinates (r,c)
    grid = {}
    for x,y in pts:
        r = int(np.argmin([abs(y - rr) for rr in rows]))
        c = int(np.argmin([abs(x - cc) for cc in cols]))
        grid[(r,c)] = (x,y)
    if debug:
        print(f"Grid estimated: {len(rows)} rows x {len(cols)} cols")
    return grid, rows, cols

# ---------- Path generation & single-stroke attempt ----------
def build_candidate_edges(grid, rows, cols):
    # Edges between adjacent dots (4-neighbors + some diagonals if desired)
    edges = []
    for r in range(len(rows)):
        for c in range(len(cols)):
            if (r,c) not in grid: continue
            p = grid[(r,c)]
            # right
            if (r, c+1) in grid:
                q = grid[(r, c+1)]
                edges.append(( (r,c), (r,c+1) ))
            # down
            if (r+1, c) in grid:
                q = grid[(r+1, c)]
                edges.append(( (r,c), (r+1,c) ))
            # optionally diagonals (comment/uncomment)
            if (r+1, c+1) in grid:
                edges.append(((r,c),(r+1,c+1)))
            if (r+1, c-1) in grid:
                edges.append(((r,c),(r+1,c-1)))
    return edges

def nodes_to_points(grid):
    # return mapping from node-id to coord
    mapping = {}
    for node, pt in grid.items():
        mapping[node] = pt
    return mapping

def make_graph_from_edges(edges, mapping):
    G = nx.MultiGraph()
    for n,pt in mapping.items():
        G.add_node(n, pos=pt)
    for a,b in edges:
        # weight = euclidean distance
        pa = mapping[a]; pb = mapping[b]
        w = math.hypot(pa[0]-pb[0], pa[1]-pb[1])
        G.add_edge(a,b,weight=w)
    return G

def make_graph_eulerian(G):
    # make a copy and pair odd-degree nodes by shortest path adding duplicate edges
    G = G.copy()
    odd = [n for n in G.nodes() if G.degree(n) % 2 == 1]
    if not odd:
        return G
    # compute all-pairs shortest path lengths (on simple graph with weights)
    # convert to simple graph for routing
    SG = nx.Graph()
    for u,v,data in G.edges(data=True):
        w = data.get('weight',1.0)
        if SG.has_edge(u,v):
            if SG[u][v]['weight'] > w:
                SG[u][v]['weight'] = w
        else:
            SG.add_edge(u,v,weight=w)
    # pair odd nodes greedily by minimum shortest-path distance
    pairs = []
    while odd:
        a = odd.pop()
        # find best partner
        best = None; bestd = 1e9
        for b in odd:
            try:
                d = nx.dijkstra_path_length(SG, a, b, weight='weight')
            except Exception:
                d = 1e9
            if d < bestd:
                bestd = d; best = b
        if best is None:
            break
        odd.remove(best)
        pairs.append((a,b))
    # for each pair find shortest path and add duplicate edges along that path
    for a,b in pairs:
        path = nx.dijkstra_path(SG, a, b, weight='weight')
        for i in range(len(path)-1):
            u,v = path[i], path[i+1]
            # add duplicated edges to make degrees even
            G.add_edge(u,v,weight=SG[u][v]['weight'])
    return G

def extract_eulerian_circuit(G):
    # G must be Eulerian multigraph
    if not nx.is_eulerian(G):
        raise ValueError("Graph not Eulerian")
    circuit = list(nx.eulerian_circuit(G))
    # circuit edges are (u,v)
    return circuit

def circuit_to_paths(circuit, mapping):
    # Turn sequences into geometric piecewise lists (smoothed)
    pts = []
    for u,v in circuit:
        a = mapping[u]; b = mapping[v]
        # simple straight or small bezier
        mid = ((a[0]+b[0])/2.0, (a[1]+b[1])/2.0)
        perp = (-(b[1]-a[1]), b[0]-a[0])
        norm = math.hypot(perp[0], perp[1]) + 1e-9
        ctrl = (mid[0] + perp[0]/norm*12, mid[1] + perp[1]/norm*12)
        # convert to small polyline of bezier approximated
        steps = 10
        for t in np.linspace(0,1,steps):
            x = (1-t)**2 * a[0] + 2*(1-t)*t * ctrl[0] + t**2 * b[0]
            y = (1-t)**2 * a[1] + 2*(1-t)*t * ctrl[1] + t**2 * b[1]
            pts.append((x,y))
    return [pts]

# ---------- High-level pipeline ----------
def process_image(path_in, out_dir="out", params=None, debug=False):
    ensure_dir(out_dir)
    img_rgb = imread_rgb(path_in)
    # 1) warp to rectangle for perspective correction
    warped = warp_to_rect(img_rgb, dst_size=(900,900), debug=debug)
    save_rgb(warped, os.path.join(out_dir, "warped.png"))

    # 2) dot detection
    dots = detect_dots_combined(warped, params=params, debug=debug)
    # draw dots on image
    overlay = warped.copy()
    for (x,y) in dots:
        cv2.circle(overlay, (int(round(x)), int(round(y))), 6, (255,0,0), -1)
    save_rgb(overlay, os.path.join(out_dir, "dots_overlay.png"))

    # 3) grid inference
    grid, rows, cols = infer_grid(dots, debug=debug)
    if grid is None:
        raise ValueError("No grid inferred")
    mapping = nodes_to_points(grid)

    # 4) build candidate edges and graph
    edges = build_candidate_edges(grid, rows, cols)
    G = make_graph_from_edges(edges, mapping)
    G_euler = make_graph_eulerian(G)
    circuit = extract_eulerian_circuit(G_euler)
    paths = circuit_to_paths(circuit, mapping)

    # 5) render recreated kolam on white canvas
    canvas = np.ones_like(warped) * 255
    for path in paths:
        for i in range(len(path)-1):
            a = (int(round(path[i][0])), int(round(path[i][1])))
            b = (int(round(path[i+1][0])), int(round(path[i+1][1])))
            cv2.line(canvas, a, b, (0,0,0), 2)
    save_rgb(canvas, os.path.join(out_dir, "recreated.png"))

    # 6) traced overlay on original warped
    trace_layer = canvas.copy()
    alpha = 0.7
    traced = (warped.astype(float)*(1-alpha) + trace_layer.astype(float)*alpha).astype(np.uint8)
    save_rgb(traced, os.path.join(out_dir, "traced_overlay.png"))

    results = {
        "warped": os.path.join(out_dir, "warped.png"),
        "dots_overlay": os.path.join(out_dir, "dots_overlay.png"),
        "recreated": os.path.join(out_dir, "recreated.png"),
        "traced_overlay": os.path.join(out_dir, "traced_overlay.png"),
        "dots": dots,
        "paths": paths
    }
    return results

# ---------- Example usage ----------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input image path")
    parser.add_argument("--out", default="out", help="Output folder")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    r = process_image(args.input, out_dir=args.out, debug=args.debug)
    print("Saved outputs to", args.out)
