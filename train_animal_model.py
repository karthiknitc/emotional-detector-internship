from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")
    results = model.train(
        data="animal_data/data.yaml",
        epochs=20,
        imgsz=640,
        batch=8,       # Safe for 4GB VRAM (drop to 4 if OOM)
        workers=2,     # Prevents Windows DataLoader crashes
        device=0,      # Uses your RTX 3050 GPU
        project="runs_animal",
        name="custom_animal_detector"
    )
    metrics = model.val()
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
    print("Saved best weights to:", results.save_dir)


if __name__ == "__main__":
    main()