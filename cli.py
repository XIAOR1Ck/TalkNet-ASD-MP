
"""
Lightweight TalkNet-ASD pipeline.

Differences from the original demoTalkNet.py:
  * Frames are read with OpenCV (no JPEG dump to disk, no ffmpeg frame extraction).
    Video is resampled to 25 fps on the fly (TalkNet needs 25 fps video + 100 fps MFCC).
  * Face detection: MediaPipe Tasks API (FaceDetector, BlazeFace) instead of S3FD (CPU friendly).
  * Scene detection: scenedetect removed. A cheap histogram cut check is used only
    to stop face tracks from running across a hard cut (disable with --no-cuts).
  * No intermediate .avi clips: face crops are kept in memory.
  * Weights are downloaded from Hugging Face (taaranath/TalkNet_ASD).
  * No hard-coded .cuda(): runs on GPU or CPU.
  * ffmpeg is only used for one cheap step: extracting 16 kHz mono audio.

Put this file in the root of the cloned TalkNet-ASD repo (it imports model/ and loss.py from it).
"""
import argparse, json, math, os, subprocess, sys, tempfile

import cv2
import numpy as np
import torch
import torch.nn as nn
import python_speech_features
from scipy.io import wavfile
from scipy.ndimage import median_filter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model.talkNetModel import talkNetModel  # from the original repo
from loss import lossAV                      # from the original repo

HF_REPO = "taaranath/TalkNet_ASD"
HF_FILE = "pretrain_TalkSet.model"
FPS = 25
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                  "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")


# ----------------------------------------------------------------------------
# 1. Audio (the only ffmpeg step) and OpenCV frame reader
# ----------------------------------------------------------------------------
def extract_audio(video, wav):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vn",
           "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", wav]
    subprocess.run(cmd, check=True)


def frames_25fps(path):
    """Yield (index, BGR frame) resampled to 25 fps by nearest-frame mapping."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    step = src_fps / FPS          # source frames per output frame
    src_i, out_i = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        while int(round(out_i * step)) <= src_i:
            yield out_i, frame
            out_i += 1
        src_i += 1
    cap.release()


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    return fps, int(n * FPS / fps), w, h


# ----------------------------------------------------------------------------
# 2. Face detection (MediaPipe) + cheap cut detection, single pass over frames
# ----------------------------------------------------------------------------
def get_face_model(path=None):
    """Return a local path to the MediaPipe BlazeFace .tflite, downloading it once if needed."""
    if path:
        return path
    cache = os.path.join(os.path.expanduser("~"), ".cache", "talknet_lite")
    os.makedirs(cache, exist_ok=True)
    local = os.path.join(cache, "blaze_face_short_range.tflite")
    if not os.path.exists(local):
        import urllib.request
        print("downloading MediaPipe face detector model ...")
        urllib.request.urlretrieve(FACE_MODEL_URL, local)
    return local


def detect_pass(video, total, det_stride, det_conf, face_model, use_cuts, cut_thr):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=get_face_model(face_model)),
        running_mode=vision.RunningMode.VIDEO,
        min_detection_confidence=det_conf)
    detector = vision.FaceDetector.create_from_options(options)
    dets, cuts, prev_hist = [], set(), None
    for k, frame in tqdm(frames_25fps(video), total=total, desc="detect"):
        h, w = frame.shape[:2]
        if use_cuts:
            small = cv2.resize(frame, (64, 36))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            if prev_hist is not None and cv2.compareHist(
                    prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > cut_thr:
                cuts.add(k)
            prev_hist = hist
        boxes = []
        if k % det_stride == 0:
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect_for_video(image, int(k * 1000 / FPS))  # timestamps must increase
            for d in res.detections:
                bb = d.bounding_box  # pixel coordinates
                x1, y1 = max(0, bb.origin_x), max(0, bb.origin_y)
                x2, y2 = min(w, bb.origin_x + bb.width), min(h, bb.origin_y + bb.height)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        dets.append(boxes)
    detector.close()
    return dets, cuts


# ----------------------------------------------------------------------------
# 3. Face tracking (IoU, same idea as the original) + smoothing
# ----------------------------------------------------------------------------
def iou(a, b):
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def build_tracks(dets, cuts, max_gap, min_track, min_face, iou_thr):
    active, done = [], []
    for f, boxes in enumerate(dets):
        if f in cuts:                       # never track across a hard cut
            done += active
            active = []
        free = list(boxes)
        for tr in active:
            best, bj = 0.0, None
            for j, b in enumerate(free):
                v = iou(tr[-1][1], b)
                if v > best:
                    best, bj = v, j
            if bj is not None and best > iou_thr:
                tr.append((f, free.pop(bj)))
        active += [[(f, b)] for b in free]
        still = []
        for tr in active:
            (done if f - tr[-1][0] > max_gap else still).append(tr)
        active = still
    done += active

    tracks = []
    for tr in done:
        fr = np.array([t[0] for t in tr])
        if fr[-1] - fr[0] <= min_track:
            continue
        bb = np.array([t[1] for t in tr])
        fi = np.arange(fr[0], fr[-1] + 1)
        bi = np.stack([np.interp(fi, fr, bb[:, c]) for c in range(4)], axis=1)
        if max((bi[:, 2] - bi[:, 0]).mean(), (bi[:, 3] - bi[:, 1]).mean()) <= min_face:
            continue
        s = np.maximum(bi[:, 3] - bi[:, 1], bi[:, 2] - bi[:, 0]) / 2
        x, y = (bi[:, 0] + bi[:, 2]) / 2, (bi[:, 1] + bi[:, 3]) / 2
        k = 13  # same median smoothing as the original
        tracks.append({"frame": fi,
                       "s": median_filter(s, k, mode="nearest"),
                       "x": median_filter(x, k, mode="nearest"),
                       "y": median_filter(y, k, mode="nearest")})
    return tracks


# ----------------------------------------------------------------------------
# 4. Face crop (identical geometry to the original: 0.4 padding -> 224 -> centre 112 gray)
# ----------------------------------------------------------------------------
def crop_face(frame, x, y, s, cs=0.4):
    y0, y1 = int(y - s), int(y + s * (1 + 2 * cs))
    x0, x1 = int(x - s * (1 + cs)), int(x + s * (1 + cs))
    H, W = frame.shape[:2]
    pad = (max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W))
    patch = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if any(pad):
        patch = cv2.copyMakeBorder(patch, *pad, cv2.BORDER_CONSTANT, value=(110, 110, 110))
    g = cv2.cvtColor(cv2.resize(patch, (224, 224)), cv2.COLOR_BGR2GRAY)
    return g[56:168, 56:168]


def crop_pass(video, tracks, total):
    lookup = {}
    for ti, t in enumerate(tracks):
        for k, f in enumerate(t["frame"]):
            lookup.setdefault(int(f), []).append((ti, k))
    crops = [np.zeros((len(t["frame"]), 112, 112), np.uint8) for t in tracks]
    for f, frame in tqdm(frames_25fps(video), total=total, desc="crop"):
        for ti, k in lookup.get(f, []):
            t = tracks[ti]
            crops[ti][k] = crop_face(frame, t["x"][k], t["y"][k], t["s"][k])
    return crops


# ----------------------------------------------------------------------------
# 5. TalkNet scoring
# ----------------------------------------------------------------------------
class Scorer(nn.Module):
    """TalkNet without the hard-coded .cuda() calls of the original talkNet class."""
    def __init__(self):
        super().__init__()
        self.model = talkNetModel()
        self.lossAV = lossAV()

    def load(self, path, device):
        loaded = torch.load(path, map_location=device)
        own, n = self.state_dict(), 0
        for name, p in loaded.items():
            key = name if name in own else name.replace("module.", "")
            if key in own and own[key].shape == p.shape:
                own[key].copy_(p)
                n += 1
        if n == 0:
            raise RuntimeError("No weights matched; wrong checkpoint file?")


@torch.no_grad()
def score_track(net, audio, frames, crops, durations, device):
    start, end = frames[0] / FPS, (frames[-1] + 1) / FPS
    seg = audio[int(start * 16000):int(end * 16000)]
    a_feat = python_speech_features.mfcc(seg, 16000, numcep=13, winlen=0.025, winstep=0.010)
    length = min((a_feat.shape[0] - a_feat.shape[0] % 4) / 100, crops.shape[0] / FPS)
    a_feat = a_feat[:int(round(length * 100)), :]
    v_feat = crops[:int(round(length * FPS))]
    if length <= 0:
        return np.zeros(len(frames))
    all_scores = []
    for d in durations:
        scores = []
        for i in range(int(math.ceil(length / d))):
            a = torch.FloatTensor(a_feat[i * d * 100:(i + 1) * d * 100]).unsqueeze(0).to(device)
            v = torch.FloatTensor(v_feat[i * d * FPS:(i + 1) * d * FPS]).unsqueeze(0).to(device)
            eA = net.model.forward_audio_frontend(a)
            eV = net.model.forward_visual_frontend(v)
            eA, eV = net.model.forward_cross_attention(eA, eV)
            out = net.model.forward_audio_visual_backend(eA, eV)
            scores.extend(net.lossAV.forward(out, labels=None))
        all_scores.append(scores)
    n = min(len(s) for s in all_scores)
    mean = np.mean([s[:n] for s in all_scores], axis=0)
    # pad to track length (the model drops a few trailing frames)
    return np.concatenate([mean, np.full(len(frames) - n, mean[-1])]) if n < len(frames) else mean[:len(frames)]


def smooth(scores, r=2):
    """Same 5-frame averaging the original uses when drawing results."""
    return np.array([scores[max(i - r, 0):min(i + r + 1, len(scores))].mean()
                     for i in range(len(scores))])


def segments(frames, scores):
    out, begin = [], None
    for i, sc in enumerate(scores):
        if sc > 0 and begin is None:
            begin = i
        if (sc <= 0 or i == len(scores) - 1) and begin is not None:
            last = i if sc > 0 else i - 1
            out.append([round(frames[begin] / FPS, 2), round((frames[last] + 1) / FPS, 2)])
            begin = None
    return out


# ----------------------------------------------------------------------------
# 6. Optional visualisation
# ----------------------------------------------------------------------------
def visualize(video, wav, tracks, scores, out_path, w, h, total):
    per_frame = {}
    for ti, t in enumerate(tracks):
        for k, f in enumerate(t["frame"]):
            per_frame.setdefault(int(f), []).append((ti, k))
    tmp = out_path + ".noaudio.mp4"
    vw = None
    for f, frame in tqdm(frames_25fps(video), total=total, desc="render"):
        frame = frame.copy()
        if vw is None:  # size from the real frame, not CAP_PROP (differs for rotated videos)
            fh, fw = frame.shape[:2]
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (fw, fh))
            if not vw.isOpened():
                raise RuntimeError("cv2.VideoWriter could not open (mp4v codec missing?)")
        for ti, k in per_frame.get(f, []):
            t, sc = tracks[ti], scores[ti][k]
            s, x, y = t["s"][k], t["x"][k], t["y"][k]
            col = (0, 255, 0) if sc > 0 else (0, 0, 255)
            cv2.rectangle(frame, (int(x - s), int(y - s)), (int(x + s), int(y + s)), col, 3)
            cv2.putText(frame, f"{sc:.1f}", (int(x - s), int(y - s) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        vw.write(frame)
    if vw is not None:
        vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-i", wav,
                    "-c:v", "copy", "-c:a", "aac", "-shortest", out_path], check=True)
    os.remove(tmp)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="output folder (default: <video>_asd)")
    ap.add_argument("--model", default=None, help="local checkpoint; default: download from Hugging Face")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--wav", default=None, help="pre-extracted 16 kHz mono wav (skips ffmpeg)")
    ap.add_argument("--det-stride", type=int, default=1, help="run face detection every N frames")
    ap.add_argument("--det-conf", type=float, default=0.5)
    ap.add_argument("--face-model", default=None,
                    help="local MediaPipe face detector .tflite (default: auto-download)")
    ap.add_argument("--no-cuts", action="store_true", help="disable histogram cut detection")
    ap.add_argument("--cut-thr", type=float, default=0.5, help="Bhattacharyya distance for a cut")
    ap.add_argument("--min-track", type=int, default=10)
    ap.add_argument("--min-face", type=int, default=1)
    ap.add_argument("--fast", action="store_true", help="fewer scoring window sizes (faster, a bit less stable)")
    ap.add_argument("--visualize", action="store_true", help="write annotated video")
    args = ap.parse_args()

    out = args.out or os.path.splitext(args.video)[0] + "_asd"
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    print("device:", device)

    # audio
    wav = args.wav or os.path.join(out, "audio.wav")
    if not args.wav:
        extract_audio(args.video, wav)
    sr, audio = wavfile.read(wav)
    assert sr == 16000, "audio must be 16 kHz mono"

    # detect + track
    _, total, w, h = video_info(args.video)
    dets, cuts = detect_pass(args.video, total, args.det_stride, args.det_conf,
                             args.face_model, not args.no_cuts, args.cut_thr)
    tracks = build_tracks(dets, cuts, max(10, args.det_stride * 2), args.min_track,
                          args.min_face, 0.5)
    with_faces = sum(1 for d in dets if d)
    print(f"{len(dets)} frames, faces detected in {with_faces}, {len(cuts)} cuts, {len(tracks)} face tracks")
    if not tracks:
        print("No usable face tracks -> no scoring and no annotated video. "
              "Try a lower --det-conf, --det-stride 1, --no-cuts, or a lower --min-track.")
        with open(os.path.join(out, "asd_result.json"), "w") as f:
            json.dump({"fps": FPS, "tracks": []}, f)
        return

    # crop
    crops = crop_pass(args.video, tracks, total)

    # model
    ckpt = args.model
    if ckpt is None:
        from huggingface_hub import hf_hub_download
        ckpt = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    net = Scorer().to(device)
    net.load(ckpt, device)
    net.eval()

    # score
    durations = [2, 4] if args.fast else [1, 2, 3, 4, 5, 6]
    scores = []
    for t, c in tqdm(list(zip(tracks, crops)), desc="score"):
        scores.append(smooth(score_track(net, audio, t["frame"], c, durations, device)))
        del c

    # save
    result = {"fps": FPS, "tracks": [{
        "id": i,
        "start": float(t["frame"][0] / FPS),
        "end": float((t["frame"][-1] + 1) / FPS),
        "frames": t["frame"].tolist(),
        "x": np.round(t["x"], 1).tolist(), "y": np.round(t["y"], 1).tolist(),
        "s": np.round(t["s"], 1).tolist(),
        "scores": np.round(s, 2).tolist(),
        "speaking_segments": segments(t["frame"], s),
    } for i, (t, s) in enumerate(zip(tracks, scores))]}
    with open(os.path.join(out, "asd_result.json"), "w") as f:
        json.dump(result, f)
    for tr in result["tracks"]:
        print(f"track {tr['id']}: speaking {tr['speaking_segments']}")

    if args.visualize:
        visualize(args.video, wav, tracks, scores, os.path.join(out, "annotated.mp4"), w, h, total)
    print("done ->", out)


if __name__ == "__main__":
    main()
