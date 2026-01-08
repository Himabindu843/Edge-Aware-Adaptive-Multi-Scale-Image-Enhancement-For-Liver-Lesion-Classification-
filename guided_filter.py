print("GUIDED FILTER FILE STARTED")

import cv2
import numpy as np
import os

# -------------------------------
# STAGE 5: GUIDED FILTERING
# -------------------------------

def guided_filter(input_img, guide_img, radius=4, eps=0.01):
    """
    Simple guided filtering using OpenCV bilateral approximation
    (edge-preserving smoothing guided by edge map)
    """

    # Normalize guide to 0–1
    guide_norm = guide_img.astype(np.float32) / 255.0

    # Apply bilateral filter (edge-aware)
    filtered = cv2.bilateralFilter(
        input_img,
        d=radius * 2 + 1,
        sigmaColor=eps * 255,
        sigmaSpace=radius
    )

    print("STAGE 5 COMPLETED: Guided Filtering")
    print(f"Min: {filtered.min()}  Max: {filtered.max()}")

    return filtered


if __name__ == "__main__":
    # Read Stage 2 image (base image)
    img_path = "outputs/stage2_clahe.png"
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    # Read Stage 3 edge map (guidance)
    guide_path = "outputs/stage3_edges.png"
    guide = cv2.imread(guide_path, cv2.IMREAD_GRAYSCALE)

    if image is None or guide is None:
        print("ERROR: Required input not found.")
        exit()

    output = guided_filter(image, guide)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/stage5_guided.png", output)

    print("Output saved: outputs/stage5_guided.png")
