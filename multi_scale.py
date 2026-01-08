print("MULTI-SCALE FILE STARTED")

import cv2
import numpy as np
import os

# -------------------------------
# STAGE 4: MULTI-SCALE PYRAMID
# -------------------------------

def multi_scale_fusion(image):
    scales = [1.0, 0.5, 0.25]
    h, w = image.shape

    fused = np.zeros((h, w), dtype=np.float32)
    total_weight = 0.0

    for scale in scales:
        # Resize image
        resized = cv2.resize(
            image,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_LINEAR
        )

        # Edge detection at this scale
        edges = cv2.Canny(resized, 50, 150)

        # Resize edges back to original size
        edges_up = cv2.resize(edges, (w, h), interpolation=cv2.INTER_LINEAR)

        # Weight based on scale
        weight = 1 / (scale ** 2)

        fused += edges_up * weight
        total_weight += weight

    # Normalize fused output
    fused = fused / total_weight
    fused = np.clip(fused, 0, 255).astype(np.uint8)

    print("STAGE 4 COMPLETED: Multi-Scale Fusion")
    print(f"Min: {fused.min()}  Max: {fused.max()}")

    return fused


if __name__ == "__main__":
    # Read Stage 2 output
    img_path = "outputs/stage2_clahe.png"
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("ERROR: Stage 2 output not found.")
        exit()

    output = multi_scale_fusion(image)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/stage4_multiscale.png", output)

    print("Output saved: outputs/stage4_multiscale.png")
