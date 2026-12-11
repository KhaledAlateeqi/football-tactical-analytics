import cv2, numpy as np, supervision as sv
from ultralytics import YOLO
from trackers import ByteTrackTracker
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde
from tqdm.auto import tqdm
from sports.common.team import TeamClassifier
from sports.configs.soccer import SoccerPitchConfiguration
from sports.common.view import ViewTransformer
from sports.annotators.soccer import draw_pitch, draw_points_on_pitch

VIDEO_PATH = "match.mp4"
player_model, pitch_model, CONFIG = YOLO("player_model.pt"), YOLO("pitch_model.pt"), SoccerPitchConfiguration()
names = {v.lower(): k for k, v in player_model.names.items()}
BALL_ID, GK_ID, PL_ID, REF_ID = names.get("ball", 0), names.get("goalkeeper", 1), names.get("player", 2), names.get("referee", 3)

crops = []
for f in sv.get_video_frames_generator(VIDEO_PATH, stride=30):
    d = sv.Detections.from_ultralytics(player_model(f, conf=0.3, verbose=False)[0]).with_nms(threshold=0.5, class_agnostic=True)
    crops.extend([sv.crop_image(f, b) for b in d[d.class_id == PL_ID].xyxy])
team_clf = TeamClassifier(device="cuda")
team_clf.fit(crops)

def resolve_gk(pl, gk):
    if len(gk) == 0: return np.array([], dtype=int)
    g_xy, p_xy = gk.get_anchors_coordinates(sv.Position.BOTTOM_CENTER), pl.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    c0 = p_xy[pl.class_id == 0].mean(axis=0) if np.any(pl.class_id == 0) else np.zeros(2)
    c1 = p_xy[pl.class_id == 1].mean(axis=0) if np.any(pl.class_id == 1) else np.zeros(2)
    return np.array([0 if np.linalg.norm(x - c0) < np.linalg.norm(x - c1) else 1 for x in g_xy], dtype=int)

def in_bounds(pts):
    return pts[(pts[:, 0] >= 0) & (pts[:, 0] <= CONFIG.length) & (pts[:, 1] >= 0) & (pts[:, 1] <= CONFIG.width)] if len(pts) else pts

def draw_hull(img, pts, col):
    v = in_bounds(pts)
    if len(v) >= 3:
        poly = np.column_stack([v[ConvexHull(v).vertices][:, 0] * 0.1 + 50, v[ConvexHull(v).vertices][:, 1] * 0.1 + 50]).astype(np.int32)
        ov = img.copy(); cv2.fillPoly(ov, [poly], col); img = cv2.addWeighted(ov, 0.22, img, 0.78, 0); cv2.polylines(img, [poly], True, col, 2)
    return img

def spread_txt(pts):
    v = in_bounds(pts)
    return f"{(v[:,0].max()-v[:,0].min())/CONFIG.length*105:.0f} x {(v[:,1].max()-v[:,1].min())/CONFIG.width*68:.0f} m" if len(v) >= 2 else "0 x 0 m"

def header(img, txt, col):
    out = img.copy(); cv2.rectangle(out, (0, 0), (out.shape[1], 40), (18, 22, 28), -1); cv2.line(out, (0, 40), (out.shape[1], 40), col, 2)
    cv2.putText(out, txt, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA); return out

base_pitch = draw_pitch(CONFIG)
def heatmap(pts_list):
    c = base_pitch.copy()
    if len(pts_list) < 15: return c
    pts = np.array(pts_list, dtype=np.float32)
    try:
        gx, gy = np.mgrid[0:CONFIG.length:120j, 0:CONFIG.width:70j]
        dens = gaussian_kde(pts.T, bw_method=0.18)(np.vstack([gx.ravel(), gy.ravel()])).reshape(120, 70).T
    except Exception:
        dens = cv2.GaussianBlur(np.histogram2d(pts[:, 1], pts[:, 0], bins=[70, 120], range=[[0, CONFIG.width], [0, CONFIG.length]])[0], (15, 15), 0)
    if dens.max() <= 0: return c
    norm = np.clip(dens / dens.max() * 255, 0, 255).astype(np.uint8)
    rsz = cv2.resize(norm, (1200, 700), interpolation=cv2.INTER_CUBIC)
    alp = (rsz.astype(np.float32) / 255.0)[..., None] * 0.72
    c[50:750, 50:1250] = np.clip(c[50:750, 50:1250].astype(np.float32) * (1 - alp) + cv2.applyColorMap(rsz, cv2.COLORMAP_JET).astype(np.float32) * alp, 0, 255).astype(np.uint8)
    return c

pal = sv.ColorPalette.from_hex(["#FF2D2D", "#FFFFFF", "#FFD700"])
ell, lbl, tri = sv.EllipseAnnotator(color=pal, thickness=2), sv.LabelAnnotator(color=pal, text_color=sv.Color.BLACK, text_position=sv.Position.BOTTOM_CENTER, text_scale=0.45, text_padding=3), sv.TriangleAnnotator(color=sv.Color(255, 215, 0), base=20, height=17)
vinfo = sv.VideoInfo.from_video_path(VIDEO_PATH)
trk, tf, h0, h1 = ByteTrackTracker(track_activation_threshold=0.25, minimum_consecutive_frames=1), None, [], []

with sv.VideoSink("output_analytics.mp4", video_info=sv.VideoInfo(width=1920, height=1080, fps=vinfo.fps)) as sink:
    for f in tqdm(sv.get_video_frames_generator(VIDEO_PATH), total=vinfo.total_frames):
        det = sv.Detections.from_ultralytics(player_model(f, conf=0.3, verbose=False)[0])
        ball = det[det.class_id == BALL_ID]; ball.xyxy = sv.pad_boxes(ball.xyxy, px=10)
        oth = trk.update(det[det.class_id != BALL_ID].with_nms(threshold=0.5, class_agnostic=True))
        if oth.tracker_id is not None: oth = oth[oth.tracker_id != -1]
        pl, gk, rf = (oth[oth.class_id == PL_ID], oth[oth.class_id == GK_ID], oth[oth.class_id == REF_ID]) if len(oth) else (sv.Detections.empty(),)*3
        if len(pl): pl.class_id = team_clf.predict([sv.crop_image(f, b) for b in pl.xyxy])
        gk.class_id, rf.class_id = resolve_gk(pl, gk), np.full(len(rf), 2, dtype=int)
        parts = [d for d in (pl, gk, rf) if len(d)]
        m = sv.Detections.merge(parts) if parts else sv.Detections.empty()
        ann = f.copy()
        if len(m) and m.tracker_id is not None: ann = lbl.annotate(ell.annotate(ann, m), m, [f"#{t}" for t in m.tracker_id])
        if len(ball): ann = tri.annotate(ann, ball)
        pr = pitch_model(f, conf=0.3, verbose=False)[0]; kps = sv.KeyPoints.from_ultralytics(pr)
        kc = kps.keypoint_confidence[0] if kps.keypoint_confidence is not None else pr.keypoints.conf[0].cpu().numpy()
        km = kc > 0.5; n_kp = int(km.sum())
        if n_kp >= 4: tf = ViewTransformer(source=kps.xy[0][km], target=np.array(CONFIG.vertices)[km])
        t0p = [d for d in ([pl[pl.class_id == 0]] if len(pl) else []) + ([gk[gk.class_id == 0]] if len(gk) else []) if len(d)]
        t1p = [d for d in ([pl[pl.class_id == 1]] if len(pl) else []) + ([gk[gk.class_id == 1]] if len(gk) else []) if len(d)]
        t0d, t1d = sv.Detections.merge(t0p) if t0p else sv.Detections.empty(), sv.Detections.merge(t1p) if t1p else sv.Detections.empty()
        t0xy = tf.transform_points(t0d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)) if (tf and len(t0d)) else np.empty((0, 2))
        t1xy = tf.transform_points(t1d.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)) if (tf and len(t1d)) else np.empty((0, 2))
        rfxy = tf.transform_points(rf.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)) if (tf and len(rf)) else np.empty((0, 2))
        blxy = tf.transform_points(ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)) if (tf and len(ball)) else np.empty((0, 2))
        v0, v1 = in_bounds(t0xy), in_bounds(t1xy)
        if len(v0): h0.extend(v0.tolist())
        if len(v1): h1.extend(v1.tolist())
        rad = draw_hull(draw_hull(base_pitch.copy(), t0xy, (45, 45, 255)), t1xy, (255, 255, 255))
        rad = draw_points_on_pitch(CONFIG, v0, sv.Color(255, 45, 45), sv.Color.WHITE, 14, rad)
        rad = draw_points_on_pitch(CONFIG, v1, sv.Color.WHITE, sv.Color.BLACK, 14, rad)
        rad = draw_points_on_pitch(CONFIG, in_bounds(rfxy), sv.Color(255, 215, 0), sv.Color.BLACK, 12, rad)
        rad = draw_points_on_pitch(CONFIG, in_bounds(blxy), sv.Color(0, 229, 255), sv.Color.BLACK, 10, rad)
        p1 = header(cv2.resize(ann, (960, 540)), f"BROADCAST TRACKING | PITCH KEYPOINTS: {n_kp}/32", (0, 215, 255))
        p2 = header(cv2.resize(rad, (960, 540)), f"2D TACTICAL RADAR | RED: {spread_txt(t0xy)} | WHITE: {spread_txt(t1xy)}", (80, 220, 100))
        p3 = header(cv2.resize(heatmap(h0), (960, 540)), "TEAM A (RED) - CUMULATIVE POSITIONAL HEATMAP", (45, 45, 255))
        p4 = header(cv2.resize(heatmap(h1), (960, 540)), "TEAM B (WHITE) - CUMULATIVE POSITIONAL HEATMAP", (240, 240, 240))
        sink.write_frame(np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]))
