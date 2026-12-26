"""Print candidate boxes without ROS, cameras or robot hardware."""
from pathlib import Path
import cv2
from src.target_box import mandarin_contours

if __name__ == "__main__":
    image = cv2.imread(str(Path(__file__).parent / "docs/top.png"))
    if image is None:
        raise SystemExit("Cannot load docs/top.png")
    for contour in mandarin_contours(image):
        print("x, y, width, height =", cv2.boundingRect(contour))
