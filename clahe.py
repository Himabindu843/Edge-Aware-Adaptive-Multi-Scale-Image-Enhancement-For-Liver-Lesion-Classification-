print("CLAHE FILE STARTED")
import cv2
import numpy as np
import os

# -------------------------------
# STAGE 2: CLAHE ENHANCEMENT
# -------------------------------

def apply_clahe(image):
    """
    Contrast Limited Adaptive Histogram Equalization
    """
    clahe = cv2.createCLAHE(
        clipLimit=0.01,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(image)

    print("STAGE 2 COMPLETED: CLAHE Enhancement")
    print(f"Min: {enhanced.min()}  Max: {enhanced.max()}")

    return enhanced


if __name__ == "__main__":
    # Read Stage 1 output
    img_path = "outputs/stage1_hu_windowing.png"
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("ERROR: Stage 1 output not found.")
        exit()

    output = apply_clahe(image)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/stage2_clahe.png", output)

    print("Output saved: outputs/stage2_clahe.png")
