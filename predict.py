"""Run a trained EGSA-YOLO checkpoint on images, a folder or a video and save the annotated results.

  python predict.py --weights weights/egsa-yolo11s_second-best.pt --source path/to/images --conf 0.25
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/egsa-yolo11s_second-best.pt")
    ap.add_argument("--source", required=True, help="image, folder, video or URL")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs/predict")
    ap.add_argument("--name", default="exp")
    a = ap.parse_args()
    YOLO(a.weights).predict(source=a.source, imgsz=a.imgsz, conf=a.conf, device=a.device, save=True,
                            project=a.project, name=a.name, exist_ok=True)


if __name__ == "__main__":
    main()
