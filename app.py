import os
import cv2
import time
import queue
import torch
import logging
import threading
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from collections import defaultdict, deque
from ultralytics import YOLO

# Suppress noisy logs
logging.getLogger("ultralytics").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="norfair")

# Set up Streamlit Page Layout
st.set_page_config(page_title="MCAT Traffic Analytics System", layout="wide")

# ============================================================
# CORE MCAT ENGINE & UTILITIES
# ============================================================

class CameraCalibrator:
    def __init__(self, frame_shape, avg_vehicle_width=1.5):
        self.frame_height, self.frame_width = frame_shape[:2]
        self.avg_vehicle_width = avg_vehicle_width
        self.homography_matrix = None
        self.calibrated = False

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
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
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
            self.violations[track_id].append({'speed': round(speed_kmph, 2)})
            return True
        return False

    def get_track_stats(self, track_id):
        speeds = list(self.speed_history[track_id])
        if not speeds:
            return {"avg_speed": 0, "max_speed": 0}
        return {"avg_speed": round(np.mean(speeds), 2), "max_speed": round(np.max(speeds), 2)}

class CentralIDAuthority:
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
    def __init__(self, window=15, n_heads=2, device="cpu"):
        self.window           = window
        self.position_history = defaultdict(lambda: deque(maxlen=window+1))
        self.score_cache      = {}
        # Make sure this tensor uses GPU if available
        self.device           = device if (str(device).startswith("cuda") and torch.cuda.is_available()) or str(device) == "0" else "cpu"
        self.feature_dim      = 6
        self.attn             = torch.nn.MultiheadAttention(embed_dim=self.feature_dim, num_heads=n_heads, batch_first=True)
        self.attn.eval()
        self.attn.to(self.device)

    def update(self, track_id, cx, cy):
        self.position_history[track_id].append((cx, cy))

    def _build_motion_tokens(self, history):
        if len(history) < 3: return None
        feats = []
        prev_speed, prev_angle = 0.0, None
        for i in range(1, len(history)):
            dx, dy = history[i][0] - history[i-1][0], history[i][1] - history[i-1][1]
            speed  = float(np.hypot(dx, dy))
            angle  = float(np.arctan2(dy, dx))
            turn   = 0.0 if prev_angle is None else (angle - prev_angle)
            accel  = speed - prev_speed
            feats.append([dx, dy, speed, accel, np.sin(turn), np.cos(turn)])
            prev_speed, prev_angle = speed, angle
        feats = np.array(feats, dtype=np.float32)
        return (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)

    def get_attention_score(self, track_id):
        history = list(self.position_history[track_id])
        if len(history) < 5: return 0.0
        tokens = self._build_motion_tokens(history)
        if tokens is None or tokens.shape[0] < 3: return 0.0
        tokens_t = torch.from_numpy(tokens).unsqueeze(0).to(self.device)
        q = tokens_t[:, -1:, :]
        with torch.no_grad():
            attn_out, attn_weights = self.attn(q, tokens_t, tokens_t, need_weights=True)
            max_w = float(attn_weights.max().item())
            dispersion = 1.0 - max_w
            cos_sim = float(torch.nn.functional.cosine_similarity(q[0,0], attn_out[0,0], dim=0).item())
        score = float(np.clip(0.6 * ((1.0 - cos_sim) / 2.0) + 0.4 * dispersion, 0.0, 1.0))
        self.score_cache[track_id] = score
        return score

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

class MCATRouter:
    def __init__(self, fps, device='cpu', ablation_mode='MCAT-Full'):
        self.ablation_mode = ablation_mode
        self._norfair_available = False
        self._botsort_available = False
        self.frame_idx = 0
        self.id_authority = CentralIDAuthority()
        self.attention_gate = MotionAttentionGatekeeper(window=15, device=device)
        self.track_last_seen = {}
        self.track_source = {}
        self._botsort_id_to_gid = {}
        self._track_birth = {}
        self.routing_stats = {"norfair": 0, "botsort": 0, "total": 0}

        try:
            from norfair import Tracker
            self.norfair_tracker = Tracker(distance_function="euclidean", distance_threshold=60, hit_counter_max=8, initialization_delay=2)
            self._norfair_available = True
        except ImportError: pass

        try:
            from ultralytics.trackers.bot_sort import BOTSORT
            from ultralytics.utils import IterableSimpleNamespace
            cfg = IterableSimpleNamespace(**{'tracker_type':'botsort','track_high_thresh':0.5,'track_low_thresh':0.1,'new_track_thresh':0.6,'track_buffer':30,'match_thresh':0.8,'proximity_thresh':0.5,'appearance_thresh':0.25,'with_reid':False,'fuse_score':True,'gmc_method':'sparseOptFlow','frame_rate':fps,'fps':fps})
            self.botsort_tracker = BOTSORT(args=cfg)
            self._botsort_available = True
        except Exception: pass

        if self.ablation_mode == "BoTSORT-Only": self._norfair_available = False
        if self.ablation_mode == "Norfair-Only": self._botsort_available = False

    def update(self, boxes, confs, classes, frame):
        self.frame_idx += 1
        final_tracks = []
        if not boxes: return final_tracks

        if self._norfair_available and self.norfair_tracker is not None:
            from norfair import Detection
            norfair_dets = [Detection(points=np.array([[(b[0]+b[2])/2, (b[1]+b[3])/2]]), scores=np.array([c]), data={"bbox": list(b), "class": int(cl)}) for b, c, cl in zip(boxes, confs, classes)]
            norfair_tracks = self.norfair_tracker.update(detections=norfair_dets)
            bt_candidates = []

            for track in norfair_tracks:
                if track.is_initializing: continue
                g_id = self.id_authority.register_norfair(track.id)
                if g_id not in self._track_birth: self._track_birth[g_id] = self.frame_idx
                bbox, cls = track.last_detection.data["bbox"], track.last_detection.data["class"]
                self.attention_gate.update(g_id, (bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)
                self.track_last_seen[g_id] = self.frame_idx
                
                frames_lost = self.frame_idx - self.track_last_seen.get(g_id, self.frame_idx)
                track_age = self.frame_idx - self._track_birth.get(g_id, self.frame_idx)
                
                decision = "norfair"
                if frames_lost > 10 or track_age <= 12 or self.attention_gate.get_attention_score(g_id) >= 0.50:
                    decision = "botsort"

                if decision == "botsort" and self._botsort_available:
                    bt_candidates.append((bbox, float(track.last_detection.scores[0] or 0.5), cls, g_id))
                else:
                    self.routing_stats["norfair"] += 1; self.routing_stats["total"] += 1
                    final_tracks.append({"track_id": g_id, "bbox": bbox, "class": cls, "source": "norfair", "attention": round(self.attention_gate.get_attention_score(g_id), 3)})

            if bt_candidates and self._botsort_available:
                botsort_dets = _BoTSORTResults([c[0] for c in bt_candidates], [c[1] for c in bt_candidates], [c[2] for c in bt_candidates])
                try:
                    tracked_stracks = self.botsort_tracker.update(botsort_dets, frame)
                    for strack in tracked_stracks:
                        bt_id = int(strack.track_id)
                        x1, y1, x2, y2 = strack.tlbr.tolist()
                        g_id = self._botsort_id_to_gid.get(bt_id)
                        if g_id is None:
                            g_id = self.id_authority.register_botsort(bt_id)
                            self._botsort_id_to_gid[bt_id] = g_id
                        self.routing_stats["botsort"] += 1; self.routing_stats["total"] += 1
                        final_tracks.append({"track_id": g_id, "bbox": [x1,y1,x2,y2], "class": int(strack.cls), "source": "botsort", "attention": round(self.attention_gate.get_attention_score(g_id), 3)})
                except Exception:
                    for bbox, _, cls, g_id in bt_candidates:
                        final_tracks.append({"track_id": g_id, "bbox": bbox, "class": cls, "source": "fallback", "attention": 0.0})
        return final_tracks

    def get_routing_summary(self):
        total = max(self.routing_stats["total"], 1)
        return {"norfair_pct": round(100 * self.routing_stats["norfair"] / total, 1), "botsort_pct": round(100 * self.routing_stats["botsort"] / total, 1)}

# ============================================================
# TRAFFIC VIOLATION SYSTEM PIPELINE
# ============================================================

class TrafficViolationDetectionSystem:
    def __init__(self, config):
        self.config = config
        # Enforce GPU identification explicitly using device '0' instead of 'cuda' sometimes plays nicer with YOLO
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(config["model_name"]).to(self.device)
        self.vehicle_classes = {1, 2, 3, 5, 7}
        self.track_history = defaultdict(list)

    def process_video(self, video_path, actual_vehicle_count):
        self.track_history.clear()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened(): return None

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        calibrator = CameraCalibrator((frame_height, frame_width))
        speed_estimator = AdvancedSpeedEstimator(fps, calibrator, self.config["speed_threshold_kmph"])
        mcat = MCATRouter(fps=fps, device=self.device, ablation_mode=self.config["ablation_mode"])

        ret, first_frame = cap.read()
        if ret: calibrator.calibrate(first_frame)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        frame_queue = queue.Queue(maxsize=30)
        stop_signal = threading.Event()
        processed_frames = 0
        detected_vehicles = set()
        frame_interval = 2
        frames_received = 0

        def frame_reader():
            while not stop_signal.is_set():
                r, f = cap.read()
                if not r:
                    stop_signal.set()
                    break
                try: frame_queue.put(f, timeout=1)
                except queue.Full: pass
            cap.release()

        threading.Thread(target=frame_reader, daemon=True).start()

        while not stop_signal.is_set() or not frame_queue.empty():
            try: frame = frame_queue.get(timeout=1)
            except queue.Empty: continue

            current_frame_idx = frames_received
            frames_received += 1
            if current_frame_idx % frame_interval != 0: continue

            processed_frames += 1
            # EXPLICITLY pass device=self.device to ensure inference runs on GPU
            yolo_results = self.model(
                frame, 
                conf=self.config["conf_threshold"], 
                iou=self.config["iou_threshold"], 
                verbose=False,
                device=self.device
            )[0]

            boxes_raw = yolo_results.boxes.xyxy.tolist()
            confs_raw = yolo_results.boxes.conf.tolist()
            classes_raw = yolo_results.boxes.cls.int().tolist()

            boxes, confs, classes = [], [], []
            for b, c, cl in zip(boxes_raw, confs_raw, classes_raw):
                if cl in self.vehicle_classes:
                    boxes.append(b); confs.append(c); classes.append(cl)

            tracks = mcat.update(boxes, confs, classes, frame)
            for t in tracks:
                track_id, class_id = t["track_id"], t["class"]
                self.track_history[track_id].append(class_id)

                if len(self.track_history[track_id]) >= self.config["min_frames_to_count"]:
                    detected_vehicles.add(track_id)
                    speed_estimator.estimate_speed(track_id, t["bbox"], current_frame_idx)

        unique_tracked = len(detected_vehicles)
        accuracy = unique_tracked / actual_vehicle_count if actual_vehicle_count > 0 else 0.0
        all_speeds = [s for tid in speed_estimator.speed_history for s in speed_estimator.speed_history[tid]]
        avg_speed = round(np.mean(all_speeds), 2) if all_speeds else 0.0
        max_speed = round(np.max(all_speeds), 2) if all_speeds else 0.0

        return {
            "Video File": os.path.basename(video_path),
            "Frames Processed": processed_frames,
            "Detected Count": unique_tracked,
            "Actual Count": actual_vehicle_count,
            "Accuracy Index": round(accuracy, 2),
            "Avg Speed (km/h)": avg_speed,
            "Max Speed (km/h)": max_speed
        }


# ============================================================
# STREAMLIT INTERFACE LAYER
# ============================================================

st.title("🚦 MCAT Deep Traffic & Speed Analytics Dashboard")

# Show user what compute backend is actively processing the stream
if torch.cuda.is_available():
    st.success(f"🚀 GPU Acceleration Enabled: {torch.cuda.get_device_name(0)}")
else:
    st.warning("⚠️ No GPU detected. Execution is relying on CPU, which may result in slow processing.")

st.markdown("Adjust configuration parameters in the left panel to execute the dual-tracker engine dynamically.")

# Sidebar Configuration Layout
st.sidebar.header("🔧 Engine Control Hyperparameters")

model_name = st.sidebar.selectbox("YOLO Architecture Model", ["yolo12x.pt", "yolo12n.pt", "yolov8x.pt"], index=0)
conf_threshold = st.sidebar.slider("Confidence (Conf) Threshold", 0.1, 1.0, 0.5, 0.05)
iou_threshold = st.sidebar.slider("Intersection over Union (IoU)", 0.1, 1.0, 0.5, 0.05)
speed_threshold = st.sidebar.slider("Speed Violation Threshold (km/h)", 30, 160, 80, 5)
ablation_mode = st.sidebar.selectbox("Tracking Architecture Mode", ["MCAT-Full", "Norfair-Only", "BoTSORT-Only"], index=0)

st.sidebar.header("📁 Data Directives")
video_folder_input = st.sidebar.text_input("Local Video Folder Path", value="C:\\Users\\JOYDEEP PAUL\\Desktop\\traffic\\179_videos")
csv_path_input = st.sidebar.text_input("Ground Truth CSV Metadata Path", value="C:\\Users\\JOYDEEP PAUL\\Desktop\\traffic\\Traffic Dataset Analysis (1).csv")

# Slider for number of videos to process
num_videos_to_process = st.sidebar.slider("Number of Videos to Process", min_value=1, max_value=200, value=5, step=1)

# Initialization Switch - Changed use_container_width=True to width="stretch"
if st.sidebar.button("🚀 Execute Pipeline Execution", width="stretch"):
    if not os.path.exists(video_folder_input):
        st.error(f"❌ Video source directory not located at target: {video_folder_input}")
    else:
        # Load Ground Truth Context safely
        video_counts = {}
        if os.path.exists(csv_path_input):
            try:
                df_meta = pd.read_csv(csv_path_input, encoding='utf-8')
                df_meta['Actual Vehicle Count'] = df_meta['Actual Vehicle Count'].fillna(0)
                video_counts = {str(k).strip().lower(): int(v) for k, v in df_meta.set_index('Video File')['Actual Vehicle Count'].to_dict().items()}
                st.success(f"📊 Ground Truth metadata mapping indexed successfully with {len(video_counts)} records.")
            except Exception as e:
                st.warning(f"⚠️ Metadata read bypassed due to format exception: {e}")
        else:
            st.warning("⚠️ Absolute Ground Truth CSV location path invalid or missing. Defaulting baseline denominators to 1.")

        # Gather file targets
        video_files = sorted([os.path.join(video_folder_input, f) for f in os.listdir(video_folder_input) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))])
        
        if not video_files:
            st.error("❌ No supported media assets found within directory context.")
        else:
            # Setup dynamic processing configurations
            CONFIG = {
                "model_name": model_name,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "speed_threshold_kmph": speed_threshold,
                "min_frames_to_count": 5,
                "ablation_mode": ablation_mode
            }

            system = TrafficViolationDetectionSystem(CONFIG)
            
            # Interactive Streamlit progress tracking
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            all_results = []
            overall_start_time = time.time()
            
            video_targets = video_files[:num_videos_to_process] 
            
            for idx, path in enumerate(video_targets, 1):
                filename = os.path.basename(path).strip().lower()
                actual_count = video_counts.get(filename, 15)
                
                status_text.markdown(f"**🔄 Processing Asset ({idx}/{len(video_targets)}):** `{os.path.basename(path)}`")
                
                v_start = time.time()
                try:
                    res = system.process_video(path, actual_count)
                    if res:
                        res["Processing Time (s)"] = round(time.time() - v_start, 2)
                        all_results.append(res)
                except Exception as e:
                    st.error(f"Execution error parsing file {filename}: {e}")
                
                progress_bar.progress(idx / len(video_targets))
            
            total_execution_time = round(time.time() - overall_start_time, 2)
            status_text.success("🎉 Batch execution processing completely executed!")

            # ============================================================
            # VISUALIZATION DATA EXHIBITS
            # ============================================================
            if all_results:
                df_ind = pd.DataFrame(all_results)
                
                # Synthesize Global Meta Evaluation Metrics
                total_detected = df_ind['Detected Count'].sum()
                total_actual = df_ind['Actual Count'].sum()
                mean_speed = round(df_ind['Avg Speed (km/h)'].mean(), 2)
                global_accuracy = round(total_detected / max(total_actual, 1), 2)

                st.markdown("---")
                st.header("📈 System Performance Metrics Summary")
                
                # Summary Metrics Bar
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Videos Analysed", len(video_targets))
                m2.metric("Accumulated Vehicle Count", int(total_detected))
                m3.metric("Baseline Target Context", int(total_actual))
                m4.metric("Tracking Accuracy Index", f"{global_accuracy}x")
                m5.metric("System Cycle Time", f"{total_execution_time}s")

                # Structured Breakdown Section Layout Tabs
                tab1, tab2 = st.tabs(["📝 Detailed Stream Matrix Breakdown", "📊 Aggregated Architecture Baseline Report"])
                
                with tab1:
                    st.subheader("Granular Assessment Stream Matrix")
                    # Changed use_container_width=True to width="stretch"
                    st.dataframe(df_ind, width="stretch")
                    
                with tab2:
                    st.subheader("Global Consolidated Operational Log")
                    
                    # Fix: Ensure all items in the array are strings to prevent PyArrow Mixed Type Error
                    summary_data = {
                        "Metric Parameter Target": [
                            "Ablation Pipeline Variant", 
                            "Accumulated Fleet Detections", 
                            "System Wide Accuracy Target Index",
                            "Average Stream Fleet Velocity"
                        ],
                        "Evaluated System Value Output": [
                            str(ablation_mode),
                            str(int(total_detected)),
                            f"{global_accuracy}x",
                            f"{mean_speed} km/h"
                        ]
                    }
                    st.table(pd.DataFrame(summary_data))
            else:
                st.warning("No results were generated. Ensure the videos are valid and the models are functioning.")