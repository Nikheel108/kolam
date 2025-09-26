# kolam_pipeline.py
import cv2
import numpy as np
import math
import os
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import turtle
import sys

# ---------- Utility functions ----------
def save_image_from_cv(img, path):
    cv2.imwrite(path, img)

def draw_bezier(p0, p1, p2, steps=30):
    """Quadratic Bezier points from p0->p2 with control p1"""
    pts = []
    for t in np.linspace(0, 1, steps):
        x = (1 - t)**2 * p0[0] + 2*(1 - t)*t*p1[0] + t**2 * p2[0]
        y = (1 - t)**2 * p0[1] + 2*(1 - t)*t*p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts

# ---------- Dot detection ----------
def detect_dots(image_path, debug=False):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Preprocess: blur and adaptive threshold/enhance contrast
    blur = cv2.GaussianBlur(gray, (7,7), 0)
    # Invert if background dark
    # Setup blob detector params
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = 20   # may need tweaking
    params.maxArea = 5000
    params.filterByCircularity = True
    params.minCircularity = 0.6
    params.filterByConvexity = False
    params.filterByInertia = False
    params.minThreshold = 10
    params.maxThreshold = 220
    detector = cv2.SimpleBlobDetector_create(params)
    # Detect blobs
    keypoints = detector.detect(blur)
    pts = [(int(k.pt[0]), int(k.pt[1])) for k in keypoints]
    if debug:
        print(f"Detected {len(pts)} blobs")
    # return original image and points
    return img, pts

# ---------- Grid inference ----------
def infer_grid_from_points(points, debug=False):
    if len(points) == 0:
        return None, None, None
    xs = sorted([p[0] for p in points])
    ys = sorted([p[1] for p in points])
    # Group by gaps for columns
    def group_sorted(vals):
        vals = sorted(vals)
        diffs = np.diff(vals)
        if len(diffs)==0:
            return [vals]
        median_gap = np.median(diffs)
        # threshold: if diff much larger than typical gap => new group
        th = median_gap * 1.5
        groups = []
        cur = [vals[0]]
        for v, d in zip(vals[1:], diffs):
            if d > th:
                groups.append(cur)
                cur = [v]
            else:
                cur.append(v)
        groups.append(cur)
        return groups
    x_groups = group_sorted(xs)
    y_groups = group_sorted(ys)
    cols = [int(np.mean(g)) for g in x_groups]
    rows = [int(np.mean(g)) for g in y_groups]
    # map each point to nearest (col, row) coordinate
    grid_positions = {}
    for (x,y) in points:
        col = min(range(len(cols)), key=lambda i: abs(cols[i]-x))
        row = min(range(len(rows)), key=lambda j: abs(rows[j]-y))
        grid_positions[(row, col)] = (x,y)
    if debug:
        print(f"Inferred grid: {len(rows)} rows x {len(cols)} cols")
    return grid_positions, rows, cols

# ---------- Generate kolam - simple rule-based generator ----------
def generate_kolam_from_grid(grid_positions, rows, cols, mirror=True):
    """
    For each dot in grid, connect to right and down neighbor
    using gentle bezier arcs. Apply mirroring to create symmetry.
    Return list of paths where each path is list of points.
    """
    paths = []
    nrows = len(rows); ncols = len(cols)
    for r in range(nrows):
        for c in range(ncols):
            if (r,c) not in grid_positions:
                continue
            p = grid_positions[(r,c)]
            # connect to right neighbor
            if c+1 < ncols and (r, c+1) in grid_positions:
                q = grid_positions[(r, c+1)]
                mid = ((p[0]+q[0])/2, (p[1]+q[1])/2)
                # control point offset perpendicular for arc
                dx = q[0]-p[0]; dy = q[1]-p[1]
                perp = (-dy, dx)
                norm = math.hypot(perp[0], perp[1]) + 1e-6
                ctrl = (mid[0] + perp[0]/norm*20, mid[1] + perp[1]/norm*20)
                pts = draw_bezier(p, ctrl, q, steps=30)
                paths.append(pts)
            # connect to down neighbor
            if r+1 < nrows and (r+1, c) in grid_positions:
                q = grid_positions[(r+1, c)]
                mid = ((p[0]+q[0])/2, (p[1]+q[1])/2)
                dx = q[0]-p[0]; dy = q[1]-p[1]
                perp = (-dy, dx)
                norm = math.hypot(perp[0], perp[1]) + 1e-6
                ctrl = (mid[0] + perp[0]/norm*20, mid[1] + perp[1]/norm*20)
                pts = draw_bezier(p, ctrl, q, steps=30)
                paths.append(pts)
    # Mirror horizontally through central vertical axis (optional)
    if mirror:
        # compute center x
        xs = [pt[0] for pt in grid_positions.values()]
        cx = sum(xs)/len(xs)
        mirrored = []
        for path in paths:
            newp = [ (2*cx - x, y) for (x,y) in path ]
            mirrored.append(newp)
        # combine original + mirrored (avoid duplicates)
        paths = paths + mirrored
    return paths

# ---------- Drawing helpers ----------
def draw_paths_on_image(img, grid_positions, paths, save_prefix):
    # original + overlay dots
    overlay = img.copy()
    for (x,y) in grid_positions.values():
        cv2.circle(overlay, (int(x),int(y)), 6, (0,0,255), -1)
    save_image_from_cv(overlay, save_prefix + "_dots.png")
    # create blank white canvas same size
    h, w = img.shape[:2]
    canvas = np.ones((h,w,3), dtype=np.uint8)*255
    # draw each path
    for path in paths:
        pts = np.array(path, dtype=np.int32)
        for i in range(len(pts)-1):
            cv2.line(canvas, tuple(pts[i]), tuple(pts[i+1]), (0,0,0), 2)
    save_image_from_cv(canvas, save_prefix + "_recreated.png")
    # path traced image: draw stroke with transparency over original
    traced = img.copy()
    trace_layer = np.ones_like(img, dtype=np.uint8)*255
    for path in paths:
        pts = np.array(path, dtype=np.int32)
        for i in range(len(pts)-1):
            cv2.line(trace_layer, tuple(pts[i]), tuple(pts[i+1]), (0,0,0), 3)
    alpha = 0.7
    traced = cv2.addWeighted(traced, alpha, trace_layer, 1-alpha, 0)
    save_image_from_cv(traced, save_prefix + "_traced.png")
    return overlay, canvas, traced

# ---------- Turtle replay ----------
def turtle_replay(paths):
    screen = turtle.Screen()
    screen.setup(width=900, height=900)
    t = turtle.Turtle()
    t.speed(0)
    t.hideturtle()
    t.pensize(2)
    # map points to turtle canvas: get bounding box
    all_pts = [p for path in paths for p in path]
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    w = maxx - minx
    h = maxy - miny
    scale = min(700/max(w,1), 700/max(h,1))
    # center offset
    for path in paths:
        if len(path)==0: continue
        first = path[0]
        tx = (first[0]-minx - w/2) * scale
        ty = (maxy - (first[1])) * scale - h/2 * scale
        t.penup()
        t.goto(tx, ty)
        t.pendown()
        for pt in path[1:]:
            x = (pt[0]-minx - w/2)*scale
            y = (maxy - pt[1])*scale - h/2*scale
            t.goto(x,y)
    screen.mainloop()

# ---------- Main pipeline ----------
def run_pipeline(input_image_path, out_prefix="out/kolam"):
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    img, pts = detect_dots(input_image_path, debug=True)
    grid_positions, rows, cols = infer_grid_from_points(pts, debug=True)
    if grid_positions is None:
        print("No points found - aborting.")
        return
    paths = generate_kolam_from_grid(grid_positions, rows, cols, mirror=True)
    overlay, recreated, traced = draw_paths_on_image(img, grid_positions, paths, out_prefix)
    print("Saved:", out_prefix + "_dots.png", out_prefix + "_recreated.png", out_prefix + "_traced.png")
    # Show results using matplotlib quickly
    fig, axs = plt.subplots(1,3, figsize=(15,5))
    axs[0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)); axs[0].set_title("Detected dots")
    axs[1].imshow(cv2.cvtColor(traced, cv2.COLOR_BGR2RGB)); axs[1].set_title("Path traced")
    axs[2].imshow(cv2.cvtColor(recreated, cv2.COLOR_BGR2RGB)); axs[2].set_title("Recreated Kolam")
    for ax in axs: ax.axis('off')
    plt.show()
    # Optionally run turtle (comment out if headless)
    try:
        print("Starting turtle replay (close turtle window to continue).")
        turtle_replay(paths)
    except Exception as e:
        print("Could not run turtle (maybe headless). Error:", e)

# ---------- CLI ----------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python kolam_pipeline.py path/to/image.jpg")
    else:
        input_image_path = sys.argv[1]
        run_pipeline(input_image_path, out_prefix="out/kolam")

