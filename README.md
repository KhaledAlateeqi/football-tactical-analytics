# Football Tactical Computer Vision Analytics

End-to-end Computer Vision and Sports Analytics pipeline that transforms broadcast football footage into a **4-panel 1080p tactical intelligence dashboard** featuring multi-object tracking, unsupervised jersey-based team clustering, 32-keypoint homography pitch calibration, convex hull team compactness metrics, and cumulative KDE positional heatmaps.

![Tactical Analytics Dashboard](assets/dashboard_showcase.jpg)

## Key Capabilities
- **Multi-Object Detection & Tracking:** YOLO object detection paired with **ByteTrack** (`ByteTrackTracker`) for persistent cross-frame player tracking.
- **Unsupervised Team Classification:** Clusters teams from jersey crops via **SigLIP embeddings + UMAP + K-Means**, with spatial centroid assignment for goalkeepers.
- **32-Keypoint Pitch Calibration & Homography:** Projects broadcast coordinates onto a standardized $105 \times 68\text{ m}$ 2D pitch.
- **Tactical Compactness & Convex Hulls:** Computes real-time team spread dimensions (length $\times$ width in meters) and renders dynamic convex hulls.
- **Cumulative Positional Heatmaps:** Generates Gaussian Kernel Density Estimation (**KDE**) heatmaps tracking spatial dominance.

## Quick Start
1. `pip install -r requirements.txt`
2. Download pretrained weights (`player_model.pt`, `pitch_model.pt`) and sample video (`match.mp4`).
3. Run `python pipeline.py` or open `football_tactical_analytics.ipynb` in Google Colab (T4 GPU).
