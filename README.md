# PV Inspect

Thermal anomaly inspection for photovoltaic arrays: upload a drone infrared image and get a maintenance priority (P1–P4).

- **Detection:** an ensemble of YOLO26s, YOLO11s and YOLOv9s, fused with Weighted Boxes Fusion (mAP50 0.808 on the clean validation set).
- **Reasoning:** a forward-chaining expert system with 12 IF-THEN rules that validates the detections and decides the priority.
- **Runs on your device:** the models run in ONNX Runtime Web and the Python code in Pyodide, in the browser. No image is sent to a server for analysis.
- **Storage:** Supabase (PostgreSQL, Auth, Storage), after sign-in.

University project (KBS, Tema 26). The app is published from the `pwa/` folder of the project.

`py/ensemble_boxes/ensemble_boxes_wbf.py` comes unchanged from [ensemble-boxes](https://github.com/ZFTurbo/Weighted-Boxes-Fusion) (MIT licence).
