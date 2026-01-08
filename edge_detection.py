print("EDGE DETECTION FILE STARTED")

import cv2
import numpy as np
import os

# -------------------------------
# STAGE 3: EDGE DETECTION
# -------------------------------

def edge_detection(image):
    # Canny edge detection
    edges = cv2.Canny(
        image,
        threshold1=50,
        threshold2=150
    )

    # Morphological operations
    kernel_dilate = np.ones((3, 3), np.uint8)
    kernel_erode = np.ones((2, 2), np.uint8)

    edges = cv2.dilate(edges, kernel_dilate, iterations=1)
    edges = cv2.erode(edges, kernel_erode, iterations=1)

    # Convert to edge weight map using Gaussian blur
    edge_weight = cv2.GaussianBlur(edges, (0, 0), sigmaX=2)

    print("STAGE 3 COMPLETED: Edge Detection")
    print(f"Min: {edge_weight.min()}  Max: {edge_weight.max()}")

    return edge_weight


if __name__ == "__main__":
    # Read Stage 2 output
    img_path = "outputs/stage2_clahe.png"
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("ERROR: Stage 2 output not found.")
        exit()

    output = edge_detection(image)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/stage3_edges.png", output)

    print("Output saved: outputs/stage3_edges.png")
