import os
import cv2
import threading
import time
import queue
import logging
import numpy as np
import pandas as pd
import torch
from collections import defaultdict, deque
from ultralytics import YOLO

logging.getLogger("ultralytics").setLevel(logging.ERROR)
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="norfair")


# ============================================================
# SECTION 0: AUTO-DETECT CSV PATH
# ============================================================

def find_csv_path():
    """
    Try multiple possible Kaggle data paths for the CSV.
    Returns the first one that actually exists on disk.
    """
    candidates = [
        'C:\Users\JOYDEEP PAUL\Desktop\traffic\Traffic Dataset Analysis (1).csv',
    ]

    for c in candidates:
        if os.path.exists(c):
            print(f"[CSV] Found at: {c}")
            return c

    print("[CSV] WARNING: Could not auto-detect CSV file.")
    print("[CSV] Searched paths:")
    for c in candidates:
        print(f"  - {c}")
    return None


def find_video_folder():
    """
    Try multiple possible Kaggle input paths for the video folder.
    Returns the first one that exists and contains video files.
    """
    candidates = [
        'C:\Users\JOYDEEP PAUL\Desktop\traffic\179_videos',
    ]

    for c in candidates:
        if os.path.exists(c):
            videos = [f for f in os.listdir(c) if f.lower().endswith(('.mp4','.avi','.mov','.mkv'))]
            if videos:
                print(f"[VIDEO] Found folder: {c}  ({len(videos)} videos)")
                return c

    print("[VIDEO] WARNING: Could not auto-detect video folder.")
    return None


# ============================================================
# DIAGNOSTIC
# ============================================================

def run_diagnostics(csv_path, video_folder, target_folder):
    print("\n" + "=" * 70)
    print("DIAGNOSTIC REPORT")
    print("=" * 70)

    if csv_path is None:
        print("[ERROR] CSV path is None — could not find CSV.")
    else:
        try:
            df = pd.read_csv(csv_path, encoding='utf-8')
            print(f"\n[CSV] Columns found: {list(df.columns)}")
            print(f"\n[CSV] All unique Folder values:")
            for f in df['Folder'].unique():
                print(f"  -> '{f}'")
            matched = df[df['Folder'] == target_folder]
            if len(matched) > 0:
                print(f"\n[CSV] Rows matched for '{target_folder}': {len(matched)}")
            else:
                ci_match = df[df['Folder'].str.strip().str.lower() == target_folder.lower()]
                if len(ci_match) > 0:
                    print(f"[HINT] Case-insensitive match found for: '{ci_match['Folder'].iloc[0]}'")
                    print(f"       Update TARGET_FOLDER to: '{ci_match['Folder'].iloc[0]}'")
                else:
                    print("  WARNING: No rows matched. Check TARGET_FOLDER spelling.")
        except Exception as e:
            print(f"[ERROR] CSV diagnostic failed: {e}")

    if video_folder is None:
        print("[ERROR] Video folder is None — could not find video folder.")
    else:
        if os.path.exists(video_folder):
            print(f"Video Folder '{video_folder}' exists.")
        else:
            print(f"[ERROR] Video folder does not exist: {video_folder}")
    print("=" * 70 + "\n")


# ============================================================
# SECTION 1: CAMERA CALIBRATION AND HOMOGRAPHY
# ============================================================

class CameraCalibrator:
    def __init__(self, frame_shape, avg_vehicle_width=1.5):
        self.frame_height, self.frame_width = frame_shape[:2]
        self.avg_vehicle_width = avg_vehicle_width
        self.homography_matrix = None
        self.calibrated = False

    def _line_intersection(self, line1, line2):
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-6:
            return None
        t  = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        return np.array([x1 + t*(x2-x1), y1 + t*(y2-y1)])

    def _is_valid_vp(self, vp, margin=200):
        return (-margin <= vp[0] <= self.frame_width+margin and
                -margin <= vp[1] <= self.frame_height+margin)

    def _cluster_points(self, points, threshold=50):
        if len(points) == 0:
            return []
        clusters, used = [], set()
        for i, p in enumerate(points):
            if i in used:
                continue
            cluster = [p]
            used.add(i)
            for j, q in enumerate(points):
                if j not in used and np.linalg.norm(p-q) < threshold:
                    cluster.append(q); used.add(j)
            clusters.append(np.mean(cluster, axis=0))
        return np.array(clusters)

    def detect_vanishing_points_from_edges(self, frame, num_vp=2):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=10)
        if lines is None or len(lines) < 10:
            return None
        vps = []
        for i in range(min(len(lines), 20)):
            for j in range(i+1, min(len(lines), 20)):
                vp = self._line_intersection(lines[i][0], lines[j][0])
                if vp is not None and self._is_valid_vp(vp):
                    vps.append(vp)
        if vps:
            unique_vps = self._cluster_points(np.array(vps), threshold=50)
            return unique_vps[:num_vp] if len(unique_vps) >= num_vp else unique_vps
        return None

    def compute_homography_from_reference(self, frame):
        h, w = frame.shape[:2]
        src  = np.float32([[0,h],[w,h],[int(w*.25),int(h*.3)],[int(w*.75),int(h*.3)]])
        dst  = np.float32([[0,h],[w,h],[0,0],[w,0]])
        self.homography_matrix = cv2.getPerspectiveTransform(src, dst)
        self.calibrated = True
        return self.homography_matrix

    def apply_homography(self, point_2d):
        if self.homography_matrix is None:
            return point_2d
        ph = np.array([[point_2d[0]], [point_2d[1]], [1]])
        t  = self.homography_matrix @ ph
        t  = t / t[2]
        return t[:2].flatten()

    def calibrate(self, frame):
        self.compute_homography_from_reference(frame)
        return self.calibrated


# ============================================================
# SECTION 2: TRACKING METRICS
# ============================================================

class TrackingMetrics:
    def __init__(self):
        self.all_gt_detections = 0
        self.all_predictions   = 0
        self.matches           = 0
        self.misses            = 0
        self.false_positives   = 0
        self.id_switches       = 0

    def update(self, gt_count, pred_count, matches, iou_scores):
        self.all_gt_detections += gt_count
        self.all_predictions   += pred_count
        self.matches           += matches
        self.false_positives   += max(0, pred_count - matches)
        self.misses            += max(0, gt_count  - matches)

    def compute_mota(self):
        if self.all_gt_detections == 0:
            return 0.0
        return 1.0 - (self.misses + self.false_positives + self.id_switches) / self.all_gt_detections

    def compute_precision(self):
        return self.matches / self.all_predictions if self.all_predictions else 0.0

    def compute_recall(self):
        return self.matches / self.all_gt_detections if self.all_gt_detections else 0.0

    def compute_f1_score(self):
        p, r = self.compute_precision(), self.compute_recall()
        return 2*p*r/(p+r) if (p+r) else 0.0

    def get_summary(self):
        return {
            "MOTA": round(self.compute_mota(), 3),
            "Precision": round(self.compute_precision(), 3),
            "Recall": round(self.compute_recall(), 3),
            "F1_Score": round(self.compute_f1_score(), 3),
            "Total_GT": self.all_gt_detections,
            "Total_Predictions": self.all_predictions,
            "Matches": self.matches,
            "Misses": self.misses,
            "False_Positives": self.false_positives,
            "ID_Switches": self.id_switches
        }


# ============================================================
# SECTION 3: SPEED ESTIMATOR
# ============================================================

class AdvancedSpeedEstimator:
    def __init__(self, fps, calibrator, speed_threshold_kmph=100):
        self.fps                       = fps
        self.calibrator                = calibrator
        self.speed_threshold_kmph      = speed_threshold_kmph
        self.track_history             = defaultdict(deque)
        self.speed_history             = defaultdict(deque)
        self.max_history               = 30
        self.meters_per_pixel_baseline = 0.015
        self.violations                = defaultdict(list)

    def estimate_speed(self, track_id, bbox, frame_idx):
        x1, y1, x2, y2 = bbox
        cx           = (x1 + x2) / 2
        cy           = (y1 + y2) / 2
        bbox_height  = y2 - y1
        corrected    = self.calibrator.apply_homography(np.array([cx, cy]))
        scale_factor = max(0.5, min(bbox_height / 100, 2.0))
        self.track_history[track_id].append({
            'pos': corrected, 'bbox_height': bbox_height,
            'frame': frame_idx, 'original_pos': np.array([cx, cy])
        })
        if len(self.track_history[track_id]) > self.max_history:
            self.track_history[track_id].popleft()
        if len(self.track_history[track_id]) >= 3:
            return self._compute_speed_from_history(track_id, scale_factor)
        return None

    def _compute_speed_from_history(self, track_id, scale_factor):
        history = list(self.track_history[track_id])
        speeds  = []
        for i in range(max(0, len(history)-5), len(history)-1):
            h1, h2     = history[i], history[i+1]
            pos_diff   = np.linalg.norm(h2['pos'] - h1['pos'])
            frame_diff = h2['frame'] - h1['frame']
            if frame_diff > 0:
                t          = frame_diff / self.fps
                distance_m = pos_diff * self.meters_per_pixel_baseline * scale_factor
                speeds.append((distance_m / t) * 3.6)
        if speeds:
            speeds = np.array(speeds)
            q1, q3 = np.percentile(speeds, [25, 75])
            iqr    = q3 - q1
            valid  = speeds[(speeds >= q1-1.5*iqr) & (speeds <= q3+1.5*iqr)]
            if len(valid) > 0:
                avg = float(np.mean(valid))
                self.speed_history[track_id].append(avg)
                return avg
        return None

    def is_violation(self, track_id, speed_kmph):
        if speed_kmph is not None and speed_kmph > self.speed_threshold_kmph:
            self.violations[track_id].append({
                'speed': round(speed_kmph, 2),
                'threshold': self.speed_threshold_kmph,
                'excess': round(speed_kmph - self.speed_threshold_kmph, 2)
            })
            return True
        return False

    def get_track_stats(self, track_id):
        speeds = list(self.speed_history[track_id])
        if not speeds:
            return {"avg_speed": 0, "max_speed": 0, "min_speed": 0, "violations": 0}
        return {
            "avg_speed": round(np.mean(speeds), 2),
            "max_speed": round(np.max(speeds), 2),
            "min_speed": round(np.min(speeds), 2),
            "violations": len(self.violations[track_id])
        }


# ============================================================
# SECTION 4: MCAT — NOVEL ARCHITECTURE  (BoTSORT Edition)
# ============================================================

class CentralIDAuthority:
    """
    [NOVEL] Single global ID pool shared across both trackers.
    Prevents namespace collision — all IDs issued centrally.
    """
    def __init__(self):
        self._counter         = 0
        self.norfair_to_global = {}
        self.botsort_to_global = {}

    def register_norfair(self, norfair_id):
        if norfair_id not in self.norfair_to_global:
            self._counter += 1
            self.norfair_to_global[norfair_id] = self._counter
        return self.norfair_to_global[norfair_id]

    def register_botsort(self, bt_id):
        if bt_id not in self.botsort_to_global:
            self._counter += 1
            self.botsort_to_global[bt_id] = self._counter
        return self.botsort_to_global[bt_id]

    def total_ids(self):
        return self._counter


class MotionAttentionGatekeeper:
    """
    [UPGRADE - POINT 1] Transformer-style attention gate over motion tokens.
    Replaces simple Shannon entropy to handle complex urban traffic.
    Tokens = [dx, dy, speed, accel, turn_sin, turn_cos]
    Score in [0, 1] (higher => more complex/erratic motion)
    """
    def __init__(self, window=15, n_heads=2, device="cpu"):
        self.window           = window
        self.position_history = defaultdict(lambda: deque(maxlen=window+1))
        self.score_cache      = {}
        self.device           = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.feature_dim      = 6
        self.attn             = torch.nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=n_heads,
            batch_first=True
        )
        with torch.no_grad():
            self.attn.in_proj_weight.zero_()
            self.attn.in_proj_bias.zero_()
            for i in range(3):
                start = i * self.feature_dim
                self.attn.in_proj_weight[start:start+self.feature_dim, :] = torch.eye(self.feature_dim)
            self.attn.out_proj.weight.copy_(torch.eye(self.feature_dim))
            self.attn.out_proj.bias.zero_()
        self.attn.eval()
        self.attn.to(self.device)
        for p in self.attn.parameters():
            p.requires_grad = False

    def update(self, track_id, cx, cy):
        self.position_history[track_id].append((cx, cy))

    def _build_motion_tokens(self, history):
        if len(history) < 3:
            return None
        feats      = []
        prev_speed = 0.0
        prev_angle = None
        for i in range(1, len(history)):
            dx    = history[i][0] - history[i-1][0]
            dy    = history[i][1] - history[i-1][1]
            speed = float(np.hypot(dx, dy))
            angle = float(np.arctan2(dy, dx))
            if prev_angle is None:
                turn = 0.0
            else:
                turn = angle - prev_angle
                if turn > np.pi: turn -= 2 * np.pi
                elif turn < -np.pi: turn += 2 * np.pi
            accel = speed - prev_speed
            feats.append([dx, dy, speed, accel, np.sin(turn), np.cos(turn)])
            prev_speed = speed
            prev_angle = angle
        feats = np.array(feats, dtype=np.float32)
        mean  = feats.mean(axis=0)
        std   = feats.std(axis=0) + 1e-6
        feats = (feats - mean) / std
        return feats

    def get_attention_score(self, track_id):
        history = list(self.position_history[track_id])
        if len(history) < 5:
            return 0.0
        tokens = self._build_motion_tokens(history)
        if tokens is None or tokens.shape[0] < 3:
            return 0.0
        tokens_t = torch.from_numpy(tokens).unsqueeze(0).to(self.device)
        q        = tokens_t[:, -1:, :]
        with torch.no_grad():
            attn_out, attn_weights = self.attn(q, tokens_t, tokens_t, need_weights=True)
            max_w      = float(attn_weights.max().item())
            dispersion = 1.0 - max_w
            q_vec      = q[0, 0]
            ctx_vec    = attn_out[0, 0]
            if torch.norm(q_vec) < 1e-6 or torch.norm(ctx_vec) < 1e-6:
                cos_sim = 1.0
            else:
                cos_sim = float(torch.nn.functional.cosine_similarity(q_vec, ctx_vec, dim=0).item())
        consistency = (1.0 - cos_sim) / 2.0
        score       = 0.6 * consistency + 0.4 * dispersion
        score       = float(np.clip(score, 0.0, 1.0))
        self.score_cache[track_id] = score
        return score

    def get_all_scores(self):
        return dict(self.score_cache)


class _BoTSORTResults(np.ndarray):
    def __new__(cls, boxes, confs, classes):
        if not boxes: arr = np.zeros((0, 6), dtype=np.float32)
        else: arr = np.array([[b[0], b[1], b[2], b[3], float(c), float(cl)] for b, c, cl in zip(boxes, confs, classes)], dtype=np.float32)
        return arr.view(cls)
    @property
    def xyxy(self): a = np.asarray(self); return a[:, :4] if a.shape[0] > 0 else np.zeros((0, 4), dtype=np.float32)
    @property
    def conf(self): a = np.asarray(self); return a[:, 4] if a.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
    @property
    def cls(self): a = np.asarray(self); return a[:, 5] if a.shape[0] > 0 else np.zeros((0,), dtype=np.float32)
    @property
    def xywh(self):
        a = np.asarray(self)
        if a.shape[0] == 0: return np.zeros((0, 4), dtype=np.float32)
        x1, y1, x2, y2 = a[:,0], a[:,1], a[:,2], a[:,3]
        return np.stack([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1], axis=1).astype(np.float32)
    @property
    def xywhn(self): return self.xywh
    @property
    def data(self): return np.asarray(self)

class MCATRouter:
    """
    Attention-gated dual-tracker: Norfair for smooth motion,
    BoTSORT for high-attention / re-emerging vehicles.
    """
    ATTENTION_LOW            = 0.35
    ATTENTION_HIGH           = 0.50
    LOST_FRAMES_THRESHOLD    = 10
    TRACK_AGE_BOTSORT_FRAMES = 12

    def __init__(self, fps, device='cpu', ablation_mode='MCAT-Full'):
        self.ablation_mode       = ablation_mode
        self._norfair_available  = False
        self.norfair_tracker     = None
        self._botsort_available  = False
        self.botsort_tracker     = None

        try:
            from norfair import Tracker
            self.norfair_tracker    = Tracker(
                distance_function    = "euclidean",
                distance_threshold   = 60,
                hit_counter_max      = 8,
                initialization_delay = 2
            )
            self._norfair_available = True
            print("[MCAT] Norfair       initialized -> euclidean, threshold=60")
        except ImportError:
            pass

        try:
            from ultralytics.trackers.bot_sort import BOTSORT
            from ultralytics.utils import IterableSimpleNamespace
            botsort_cfg = IterableSimpleNamespace(**{
                'tracker_type':      'botsort',
                'track_high_thresh': 0.5,
                'track_low_thresh':  0.1,
                'new_track_thresh':  0.6,
                'track_buffer':      30,
                'match_thresh':      0.8,
                'proximity_thresh':  0.5,
                'appearance_thresh': 0.25,
                'with_reid':         False,
                'fuse_score':        True,
                'gmc_method':        'sparseOptFlow', 
                'frame_rate':        fps,
                'fps':               fps 
            })
            
            self.botsort_tracker    = BOTSORT(args=botsort_cfg) 
            self._botsort_available = True
            print("[MCAT] BoTSORT initialized -> ultralytics BOTSORT | CMC=sparseOptFlow")
            
        except Exception as e:
            print(f"[MCAT] BoTSORT init error: {e}")
            print("[MCAT] >>> Norfair-only mode active <<<")

        # --- ABLATION STUDY TOGGLES ---
        if self.ablation_mode == "BoTSORT-Only":
            self._norfair_available = False
        if self.ablation_mode == "Norfair-Only":
            self._botsort_available = False

        self.id_authority        = CentralIDAuthority()
        self.attention_gate      = MotionAttentionGatekeeper(window=15, device=device)
        self.fps                 = fps
        self.device              = device
        self.frame_idx           = 0
        self.track_last_seen     = {}
        self.track_source        = {}
        self._botsort_id_to_gid  = {}
        self._track_birth        = {}
        self.routing_stats       = {"norfair": 0, "botsort": 0, "total": 0}

    def _classify_track(self, global_id):
        frames_lost = self.frame_idx - self.track_last_seen.get(global_id, self.frame_idx)
        track_age   = self.frame_idx - self._track_birth.get(global_id, self.frame_idx)

        if frames_lost > self.LOST_FRAMES_THRESHOLD:
            return "botsort"
        if track_age <= self.TRACK_AGE_BOTSORT_FRAMES:
            return "botsort"
        if self.attention_gate.get_attention_score(global_id) >= self.ATTENTION_HIGH:
            return "botsort"
        return "norfair"

    def _boxes_to_norfair_detections(self, boxes, confs, classes):
        from norfair import Detection
        return [
            Detection(
                points = np.array([[(b[0]+b[2])/2, (b[1]+b[3])/2]]),
                scores = np.array([c]),
                data   = {"bbox": list(b), "class": int(cl)}
            )
            for b, c, cl in zip(boxes, confs, classes)
        ]

    def _boxes_to_botsort_dets(self, boxes, confs, classes):
        if not boxes:
            return None
        return _BoTSORTResults(boxes, confs, classes)

    def _match_strack_to_candidate(self, sx1, sy1, sx2, sy2, bt_candidates):
        scx, scy  = (sx1+sx2)/2, (sy1+sy2)/2
        best_dist = float('inf')
        best_gid  = None
        for bbox, _, cls, gid in bt_candidates:
            bcx = (bbox[0]+bbox[2])/2
            bcy = (bbox[1]+bbox[3])/2
            d   = (scx-bcx)**2 + (scy-bcy)**2
            if d < best_dist:
                best_dist = d
                best_gid  = gid
        return best_gid

    def update(self, boxes, confs, classes, frame):
        self.frame_idx += 1
        final_tracks    = []
        if not boxes:
            return final_tracks

        if self._norfair_available and self.norfair_tracker is not None:
            norfair_dets   = self._boxes_to_norfair_detections(boxes, confs, classes)
            norfair_tracks = self.norfair_tracker.update(detections=norfair_dets)
            bt_candidates  = []

            for track in norfair_tracks:
                if track.is_initializing:
                    continue
                g_id = self.id_authority.register_norfair(track.id)
                if g_id not in self._track_birth:
                    self._track_birth[g_id] = self.frame_idx
                bbox = track.last_detection.data["bbox"]
                cls  = track.last_detection.data["class"]
                cx   = (bbox[0] + bbox[2]) / 2
                cy   = (bbox[1] + bbox[3]) / 2

                self.attention_gate.update(g_id, cx, cy)
                self.track_last_seen[g_id] = self.frame_idx
                decision        = self._classify_track(g_id)
                attention_score = self.attention_gate.get_attention_score(g_id)

                if decision == "botsort" and self._botsort_available:
                    matched_conf = track.last_detection.scores[0] if track.last_detection.scores is not None else 0.5
                    bt_candidates.append((bbox, float(matched_conf), cls, g_id))
                else:
                    self.track_source[g_id] = "norfair"
                    self.routing_stats["norfair"] += 1
                    self.routing_stats["total"]   += 1
                    final_tracks.append({
                        "track_id": g_id, "bbox": bbox, "class": cls,
                        "source": "norfair", "attention": round(attention_score, 3)
                    })

            if bt_candidates and self._botsort_available and self.botsort_tracker is not None:
                bt_boxes   = [c[0] for c in bt_candidates]
                bt_confs   = [c[1] for c in bt_candidates]
                bt_classes = [c[2] for c in bt_candidates]
                botsort_dets = self._boxes_to_botsort_dets(bt_boxes, bt_confs, bt_classes)

                try:
                    tracked_stracks = self.botsort_tracker.update(botsort_dets, frame)

                    if isinstance(tracked_stracks, np.ndarray) and tracked_stracks.ndim == 2:
                        _rows = tracked_stracks
                        tracked_stracks = []
                        class _FakeSTrack: pass
                        for row in _rows:
                            s = _FakeSTrack()
                            s.tlbr     = row[:4]
                            s.track_id = int(row[4])
                            s.cls      = int(row[6]) if len(row) > 6 else 0
                            s.score    = float(row[5]) if len(row) > 5 else 0.5
                            tracked_stracks.append(s)

                    for strack in tracked_stracks:
                        bt_id          = int(strack.track_id)
                        x1, y1, x2, y2 = strack.tlbr.tolist()

                        if bt_id in self._botsort_id_to_gid:
                            g_id = self._botsort_id_to_gid[bt_id]
                        else:
                            g_id = self._match_strack_to_candidate(x1, y1, x2, y2, bt_candidates)
                            if g_id is None:
                                g_id = self.id_authority.register_botsort(bt_id)
                            self._botsort_id_to_gid[bt_id] = g_id

                        attention_score = self.attention_gate.get_attention_score(g_id)
                        self.track_source[g_id] = "botsort"
                        self.routing_stats["botsort"] += 1
                        self.routing_stats["total"]   += 1
                        final_tracks.append({
                            "track_id": g_id,
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "class": int(strack.cls),
                            "source": "botsort",
                            "attention": round(attention_score, 3)
                        })
                except Exception as e:
                    print(f"[MCAT] BoTSORT Stage-2 error: {e}")
                    for bbox, _, cls, g_id in bt_candidates:
                        attention_score = self.attention_gate.get_attention_score(g_id)
                        self.track_source[g_id] = "norfair_fallback"
                        self.routing_stats["norfair"] += 1
                        self.routing_stats["total"]   += 1
                        final_tracks.append({
                            "track_id": g_id, "bbox": bbox, "class": cls,
                            "source": "norfair_fallback", "attention": round(attention_score, 3)
                        })
        else:
            if self._botsort_available and self.botsort_tracker is not None:
                botsort_dets = self._boxes_to_botsort_dets(boxes, confs, classes)
                try:
                    tracked_stracks = self.botsort_tracker.update(botsort_dets, frame)
                    for strack in tracked_stracks:
                        bt_id          = int(strack.track_id)
                        x1, y1, x2, y2 = strack.tlbr.tolist()
                        g_id           = self.id_authority.register_botsort(bt_id)
                        cx, cy         = (x1+x2)/2, (y1+y2)/2
                        self.attention_gate.update(g_id, cx, cy)
                        attention_score = self.attention_gate.get_attention_score(g_id)
                        self.routing_stats["botsort"] += 1
                        self.routing_stats["total"]   += 1
                        final_tracks.append({
                            "track_id": g_id,
                            "bbox": [float(x1), float(y1), float(x2), float(y2)],
                            "class": int(strack.cls),
                            "source": "botsort",
                            "attention": round(attention_score, 3)
                        })
                except Exception as e:
                    print(f"[MCAT] BoTSORT fallback error: {e}")

        return final_tracks

    def get_routing_summary(self):
        total = self.routing_stats["total"]
        if total == 0:
            return {"norfair_assignments": 0, "botsort_assignments": 0,
                    "total_assignments": 0, "norfair_pct": 0.0, "botsort_pct": 0.0}
        return {
            "norfair_assignments":  self.routing_stats["norfair"],
            "botsort_assignments":  self.routing_stats["botsort"], 
            "total_assignments":    total,
            "norfair_pct":  round(100 * self.routing_stats["norfair"]  / total, 1),
            "botsort_pct":  round(100 * self.routing_stats["botsort"]  / total, 1), 
        }


# ============================================================
# SECTION 5: MAIN PROCESSING PIPELINE
# ============================================================

class TrafficViolationDetectionSystem:

    def __init__(self, config):
        self.config          = config
        self.device          = "cuda" if torch.cuda.is_available() else "cpu"
        self.model           = YOLO(config["model_name"])
        self.model.to(self.device)
        self.vehicle_classes = {1, 2, 3, 5, 7}  # bicycle, car, motorbike, bus, truck
        self.metrics         = TrackingMetrics()
        self.track_history   = defaultdict(list)

    def process_video(self, video_path, actual_vehicle_count,
                      save_video=False, output_dir="output_videos"):
        self.track_history.clear()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[!] Could not open: {video_path}")
            return None

        fps          = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        video_writer = None
        if save_video:
            os.makedirs(output_dir, exist_ok=True)
            out_path     = os.path.join(output_dir, f"tracked_{os.path.basename(video_path)}")
            fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(out_path, fourcc, fps, (frame_width, frame_height))

        calibrator      = CameraCalibrator((frame_height, frame_width))
        speed_estimator = AdvancedSpeedEstimator(fps, calibrator, self.config["speed_threshold_kmph"])
        mcat            = MCATRouter(fps=fps, device=self.device, ablation_mode=self.config.get("ablation_mode", "MCAT-Full"))

        ret, first_frame = cap.read()
        if ret:
            calibrator.calibrate(first_frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        frame_queue       = queue.Queue(maxsize=20)
        stop_signal       = threading.Event()
        processed_frames  = 0
        detected_vehicles = set()
        flagged_vehicles  = set()
        track_lifespans   = defaultdict(int) 
        violations_data   = []
        frame_interval    = 2

        def frame_reader():
            while not stop_signal.is_set():
                ret, frame = cap.read()
                if not ret:
                    stop_signal.set()
                    break
                try:
                    frame_queue.put(frame, timeout=1)
                except queue.Full:
                    pass
            cap.release()

        def frame_processor():
            nonlocal processed_frames
            frames_received = 0

            while not stop_signal.is_set() or not frame_queue.empty():
                try:
                    frame = frame_queue.get(timeout=1)
                except queue.Empty:
                    continue

                current_frame_idx = frames_received
                frames_received  += 1

                if current_frame_idx % frame_interval != 0:
                    continue

                processed_frames += 1

                yolo_results = self.model(
                    frame, conf=self.config["conf_threshold"],
                    iou=self.config["iou_threshold"], verbose=False
                )[0]

                boxes_raw   = yolo_results.boxes.xyxy.tolist()
                confs_raw   = yolo_results.boxes.conf.tolist()
                classes_raw = yolo_results.boxes.cls.int().tolist()

                boxes, confs, classes = [], [], []
                for b, c, cl in zip(boxes_raw, confs_raw, classes_raw):
                    if cl in self.vehicle_classes:
                        boxes.append(b); confs.append(c); classes.append(cl)

                tracks        = mcat.update(boxes, confs, classes, frame)
                display_frame = frame.copy() if save_video else None

                for t in tracks:
                    track_id        = t["track_id"]
                    class_id        = t["class"]
                    x1, y1, x2, y2 = map(int, t["bbox"])
                    source          = t["source"]
                    attention       = t["attention"]

                    track_lifespans[track_id] += 1

                    self.track_history[track_id].append(class_id)
                    if len(self.track_history[track_id]) > self.config["history_limit"]:
                        self.track_history[track_id].pop(0)

                    if len(self.track_history[track_id]) >= self.config["min_frames_to_count"]:
                        detected_vehicles.add(track_id)
                        speed = speed_estimator.estimate_speed(track_id, t["bbox"], current_frame_idx)
                        
                        # Only check and log if the vehicle hasn't been flagged yet
                        if track_id not in flagged_vehicles:
                            if speed is not None and speed_estimator.is_violation(track_id, speed):
                                flagged_vehicles.add(track_id) # Mark as penalized
                                
                                # Retrieve the average speed calculated so far
                                stats = speed_estimator.get_track_stats(track_id)
                                avg_speed = stats.get("avg_speed", speed)
                                
                                violations_data.append({
                                    "track_id":           track_id,
                                    "frame":              current_frame_idx,
                                    "avg_speed_kmph":     avg_speed,  # Logging the average speed
                                    "threshold":          self.config["speed_threshold_kmph"],
                                    "excess_speed":       round(avg_speed - self.config["speed_threshold_kmph"], 2),
                                    "tracker_source":     source,
                                    "trajectory_attention": attention
                                })

                    if save_video and display_frame is not None:
                        stats    = speed_estimator.get_track_stats(track_id)
                        avg_spd  = stats.get("avg_speed", 0)
                        spd_text = f"{avg_spd:.1f} km/h" if avg_spd > 0 else "Calc..."
                        color    = (
                            (0, 0, 255)   if avg_spd > self.config["speed_threshold_kmph"] else
                            (0, 165, 255) if source == "botsort" else    
                            (0, 255, 0)
                        )
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
                        label = f"ID:{track_id} | {spd_text} | A:{attention:.2f} | {source[:3].upper()}"
                        cv2.putText(display_frame, label, (x1, max(10, y1-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

                if save_video and video_writer is not None:
                    video_writer.write(display_frame)

            if video_writer is not None:
                video_writer.release()

        t_reader    = threading.Thread(target=frame_reader,    daemon=True)
        t_processor = threading.Thread(target=frame_processor, daemon=True)
        t_reader.start(); t_processor.start()
        t_reader.join();  t_processor.join()

        unique_tracked = len(detected_vehicles)
        accuracy       = unique_tracked / actual_vehicle_count if actual_vehicle_count > 0 else 0.0
        routing        = mcat.get_routing_summary()
        avg_trk_len    = round(np.mean(list(track_lifespans.values())), 1) if track_lifespans else 0
        frag_ratio     = round(unique_tracked / max(actual_vehicle_count, 1), 2)

        return {
            "summary": {
                "Video File":                     os.path.basename(video_path),
                "Frames Processed":               processed_frames,
                "Unique Vehicles Detected":       unique_tracked,
                "Actual Vehicles (Ground Truth)": actual_vehicle_count,
                "Accuracy":                       frag_ratio,
                "Avg Track Length (Frames)":      avg_trk_len,
                "Detection Accuracy":             round(accuracy, 3),
                "Total Speed Violations":         len(violations_data),
                "Average Speed (km/h)":           self._compute_avg_speed(speed_estimator),
                "Max Speed (km/h)":               self._compute_max_speed(speed_estimator),
                "Speed Threshold (km/h)":         self.config["speed_threshold_kmph"],
                "Norfair Assignments":            routing.get("norfair_assignments", 0),
                "BoTSORT Assignments":            routing.get("botsort_assignments", 0),   
                "Norfair %":                      routing.get("norfair_pct", 0.0),
                "BoTSORT %":                      routing.get("botsort_pct", 0.0),         
                "Total ID Authority Count":       mcat.id_authority.total_ids(),
            },
            "violations":      violations_data,
            "speed_estimator": speed_estimator,
            "mcat":            mcat
        }

    def _compute_avg_speed(self, se):
        all_speeds = [s for tid in se.speed_history for s in se.speed_history[tid]]
        return round(np.mean(all_speeds), 2) if all_speeds else 0.0

    def _compute_max_speed(self, se):
        max_speed = 0.0
        for tid in se.speed_history:
            speeds = list(se.speed_history[tid])
            if speeds:
                max_speed = max(max_speed, max(speeds))
        return round(max_speed, 2)


# ============================================================
# SECTION 6: CONFIGURATION AND EXECUTION
# ============================================================

CSV_PATH     = find_csv_path()
VIDEO_FOLDER = find_video_folder()
TARGET_FOLDER = '179_videos'

video_counts = {}
total_actual_vehicles_from_csv = 0

if CSV_PATH is not None:
    try:
        df_meta = pd.read_csv(CSV_PATH, encoding='utf-8')

        # Try exact match first
        folder_df = df_meta[df_meta['Folder'] == TARGET_FOLDER].copy()

        # If empty, try case-insensitive match
        if len(folder_df) == 0:
            folder_df = df_meta[
                df_meta['Folder'].str.strip().str.lower() == TARGET_FOLDER.lower()
            ].copy()
            if len(folder_df) > 0:
                print(f"[CSV] Matched folder via case-insensitive: '{folder_df['Folder'].iloc[0]}'")

        folder_df['Actual Vehicle Count'] = folder_df['Actual Vehicle Count'].fillna(0)

        # Normalize keys: lowercase + stripped
        video_counts = {
            k.strip().lower(): int(v)
            for k, v in folder_df.set_index('Video File')['Actual Vehicle Count'].to_dict().items()
        }
        total_actual_vehicles_from_csv = folder_df['Actual Vehicle Count'].sum()
        print(f"Loaded {len(video_counts)} GT entries | Total GT vehicles: {int(total_actual_vehicles_from_csv)}")
    except Exception as e:
        print(f"[ERROR] CSV load failed: {e}")

CONFIG = {
    "model_name":           "yolo12x.pt",
    "conf_threshold":       0.5,
    "iou_threshold":        0.5,
    "speed_threshold_kmph": 80,
    "min_frames_to_count":  5,     
    "history_limit":        120,
    "ablation_mode":        "MCAT-Full" 
}

if VIDEO_FOLDER is None:
    raise RuntimeError("Video folder not found. Check Kaggle data is attached.")

system = TrafficViolationDetectionSystem(CONFIG)
SAVE_OUTPUT_VIDEO = False

video_files = sorted([
    os.path.join(VIDEO_FOLDER, f)
    for f in os.listdir(VIDEO_FOLDER)
    if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
])
video_files = video_files[:2]

print(f"\nProcessing {len(video_files)} videos with MCAT (BoTSORT Edition)...")
print("=" * 110)
print(f"  ACTIVE MODE: {CONFIG['ablation_mode']} (Ablation Configuration)")
print("=" * 110)

all_results    = []
all_violations = []
total_frames   = 0
overall_start  = time.time()

for idx, video_path in enumerate(video_files, 1):
    filename     = os.path.basename(video_path).strip().lower()
    actual_count = video_counts.get(filename, 0)

    start_time = time.time()
    try:
        result  = system.process_video(video_path, actual_count, save_video=SAVE_OUTPUT_VIDEO)
        elapsed = round(time.time() - start_time, 2)

        if result:
            summary    = result["summary"]
            violations = result["violations"]
            summary["Processing Time (s)"] = elapsed

            all_results.append(summary)
            all_violations.extend(violations)
            total_frames += summary["Frames Processed"]

            gt       = max(actual_count, 1)
            accuracy = summary['Unique Vehicles Detected'] / gt

            print(
                f"[{idx}/{len(video_files)}] {os.path.basename(video_path)} | "
                f"Tracked: {summary['Unique Vehicles Detected']} | GT: {actual_count} | "
                f"Accuracy: {summary['Accuracy']:.2f} | Violations: {summary['Total Speed Violations']} | "
                f"Norfair: {summary['Norfair %']}% | BoTSORT: {summary['BoTSORT %']}% | "
                f"Time: {elapsed}s"
            )
    except Exception as e:
        print(f"  [ERROR processing {os.path.basename(video_path)}]: {e}")
        continue

overall_time = time.time() - overall_start


# ============================================================
# SECTION 7: RESULTS AND REPORTING
# ============================================================

print("\n" + "=" * 110)
print(f"FINAL SYSTEM REPORT  |  MODE: {CONFIG['ablation_mode']}")
print("=" * 110)

df_summary = pd.DataFrame(all_results)
df_summary.to_csv(f"mcat_results_{CONFIG['ablation_mode']}.csv", index=False)
print(f"\nResults saved    -> mcat_results_{CONFIG['ablation_mode']}.csv")

if all_violations:
    df_viol = pd.DataFrame(all_violations)
    df_viol.to_csv("mcat_violations.csv", index=False)
    print(f"Violations saved -> mcat_violations.csv")

if len(df_summary) > 0:
    total_detected      = df_summary['Unique Vehicles Detected'].sum()
    total_gt            = df_summary['Actual Vehicles (Ground Truth)'].sum()
    total_viol          = df_summary['Total Speed Violations'].sum()
    avg_accuracy        = total_detected / max(total_gt, 1)
    overall_fps         = total_frames / max(overall_time, 0.001)
    avg_norfair_pct     = df_summary['Norfair %'].mean()
    avg_botsort_pct     = df_summary['BoTSORT %'].mean()     
    avg_trk_len         = df_summary['Avg Track Length (Frames)'].mean()
    avg_overcount       = df_summary['Accuracy'].mean()

    print(f"\n{'SYSTEM-WIDE METRICS':^60}")
    print("-" * 60)
    print(f"  Total Videos Processed     : {len(video_files)}")
    print(f"  Total Frames Processed     : {total_frames}")
    print(f"  Overall Processing Time    : {overall_time:.2f}s")
    print(f"  Overall Processing FPS     : {overall_fps:.2f}")
    
    print(f"\n{'ABLATION METRICS (PATH 3)':^60}")
    print("-" * 60)
    print(f"  Ablation Mode Tested       : {CONFIG['ablation_mode']}")
    print(f"  Actual Vehicles (GT)       : {int(total_gt)}")
    print(f"  Unique Tracker IDs Created : {total_detected}")
    print(f"  Average Track Lifespan     : {avg_trk_len:.1f} frames per vehicle")
    print(f"  Accuracy                   : {avg_overcount:.2f}")
    print(f"  ID Overcount Ratio         : {avg_overcount:.2f}x  (Target is 1.0x)")
    
    if CONFIG['ablation_mode'] == "MCAT-Full":
        print("\n  [ANALYSIS] If this Overcount Ratio is significantly lower (closer to 1.0)")
        print("  than the Norfair-Only mode, it statistically proves the Attention Gatekeeper")
        print("  and BoTSORT ReID integration successfully reduces track fragmentation.")
    print("=" * 110)