import os
import json
import argparse
import csv
from collections import Counter

import numpy as np
import tensorflow as tf
import cv2
import mediapipe as mp

# =========================
# CONFIG
# =========================
FRAMES = 90
FEATURES = 126  # 2 hands * 21 * 3

DEFAULT_DATASET_ROOT = "kp_dataset"
DEFAULT_MODEL_PATH = "model.h5"
DEFAULT_LABELS_PATH = "label_map.json"


# =========================
# Utils
# =========================
def norm_name(s: str) -> str:
    return str(s).strip().lower()


def fix_len(arr, frames=FRAMES):
    T = arr.shape[0]
    if T > frames:
        return arr[:frames]
    if T < frames:
        pad = np.zeros((frames - T, arr.shape[1]), dtype=arr.dtype)
        return np.vstack([arr, pad])
    return arr


def load_npy_as_tf(path, frames=FRAMES, features=FEATURES):
    """
    Load .npy and return float32 array shape (frames, features) or None.
    Accept:
      - (90,126)
      - (T,126) -> pad/trim to (90,126)
      - (126,T) -> transpose then pad/trim
    """
    try:
        arr = np.load(path)
    except Exception:
        return None

    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return None

    # If (126, T) -> transpose
    if arr.shape[0] == features and arr.shape[1] != features:
        arr = arr.T

    # Expect second dim = 126
    if arr.shape[1] != features:
        return None

    arr = fix_len(arr, frames)

    if arr.shape != (frames, features):
        return None

    return arr.astype(np.float32)


def load_label_map(label_map_path):
    with open(label_map_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # label_map.json format:
    # { "0": "salam", "1": "merci", ... }
    items = sorted(raw.items(), key=lambda x: int(x[0]))
    labels = [norm_name(v) for _, v in items]
    return labels


# =========================
# EVALUATION
# =========================
def eval_model(dataset_root=DEFAULT_DATASET_ROOT,
               model_path=DEFAULT_MODEL_PATH,
               labels_path=DEFAULT_LABELS_PATH,
               max_files_per_class=None,
               save_errors_csv=True,
               errors_csv_path="eval_errors.csv"):

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded ✅")

    labels = load_label_map(labels_path)
    index_to_label = {i: lab for i, lab in enumerate(labels)}

    print("\nSANITY CHECKS")
    print("Model output_shape:", model.output_shape)
    print("Num labels:", len(labels))
    print("Labels:", labels)

    classes_raw = [
        d for d in os.listdir(dataset_root)
        if os.path.isdir(os.path.join(dataset_root, d)) and not d.startswith("_")
    ]
    classes_raw = sorted(classes_raw)
    classes_norm = [norm_name(c) for c in classes_raw]

    print("\nDATASET COUNTS PER CLASS")
    for c_raw in classes_raw:
        p = os.path.join(dataset_root, c_raw)
        n = len([f for f in os.listdir(p) if f.endswith(".npy")])
        print(f"{c_raw:<15} -> {n}")

    overall_total = 0
    overall_correct = 0
    pred_distribution = Counter()
    errors_rows = []

    print("\nPER-CLASS EVALUATION REPORT\n")

    def predict(arr):
        x = np.expand_dims(arr, axis=0)  # (1,90,126)
        p = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(p))
        return index_to_label[idx], float(p[idx])

    for true_raw, true_norm in zip(classes_raw, classes_norm):
        c_dir = os.path.join(dataset_root, true_raw)
        files = sorted([f for f in os.listdir(c_dir) if f.endswith(".npy")])

        if max_files_per_class is not None:
            files = files[:max_files_per_class]

        total_files = len(files)
        used = 0
        correct = 0
        confusions = Counter()

        for fn in files:
            arr = load_npy_as_tf(os.path.join(c_dir, fn))
            if arr is None:
                continue

            pred, conf = predict(arr)
            pred_distribution[pred] += 1
            used += 1
            overall_total += 1

            if pred == true_norm:
                correct += 1
                overall_correct += 1
            else:
                confusions[pred] += 1
                if save_errors_csv:
                    errors_rows.append({
                        "true_label": true_norm,
                        "true_folder": true_raw,
                        "file": fn,
                        "pred_label": pred,
                        "confidence": conf
                    })

        acc = (correct / used * 100) if used else 0.0
        print(f"• {true_raw:<15}  Acc: {acc:6.2f}%  ({correct}/{used})")
        print(f"   Files: {total_files} | Used: {used}")

        if used and confusions:
            top_wrong = confusions.most_common(5)
            msg = ", ".join([f"{lab}({cnt})" for lab, cnt in top_wrong])
            print(f"   Most confused with: {msg}")
        print()

    overall_acc = (overall_correct / overall_total * 100) if overall_total else 0.0
    print("==============================")
    print(f"OVERALL Accuracy: {overall_acc:.2f}%  ({overall_correct}/{overall_total})")
    print("==============================\n")

    print("PREDICTION DISTRIBUTION")
    total_preds = sum(pred_distribution.values())
    for lab, cnt in pred_distribution.most_common():
        pct = (cnt / total_preds * 100) if total_preds else 0.0
        print(f"{lab:<15} -> {cnt:5d} ({pct:6.2f}%)")

    if save_errors_csv:
        with open(errors_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["true_label", "true_folder", "file", "pred_label", "confidence"]
            )
            writer.writeheader()
            writer.writerows(errors_rows)
        print(f"\n✅ Saved errors CSV -> {errors_csv_path}")


# =========================
# REAL-TIME CAM
# =========================
def extract_frame_features(results, features=FEATURES):
    """
    Build 126-dim vector:
    Left hand first (63), Right hand second (63).
    Missing hand -> zeros.
    This matches the recorder logic.
    """
    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            label = handed.classification[0].label  # "Left" / "Right"

            if label == "Left":
                left = pts
            else:
                right = pts

    return np.concatenate([left.flatten(), right.flatten()], axis=0)


def cam_ui(model_path=DEFAULT_MODEL_PATH,
           labels_path=DEFAULT_LABELS_PATH,
           selfie=True,
           confidence_threshold=0.60,
           smooth_window=15,
           camera_index=1):

    print("Loading model/UI assets...")
    model = tf.keras.models.load_model(model_path)
    labels = load_label_map(labels_path)
    idx2lab = {i: lab for i, lab in enumerate(labels)}
    print("Loaded ✅")

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"❌ ماقدرتش نفتح الكاميرا index={camera_index}. "
            f"جرّب --cam_index 0 أو 1."
        )

    WIN = "Sign UI (press q to quit)"

    seq = []
    hist = []
    pred_text = "..."
    pred_conf = 0.0

    def draw_panel(img, text, conf):
        cv2.rectangle(img, (10, 10), (620, 95), (20, 20, 20), -1)
        cv2.putText(img, "Prediction:", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(img, text, (180, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(img, f"Conf: {conf:.2f} | Frames: {len(seq)}/{FRAMES}",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    while True:
        ok, img = cap.read()
        if not ok:
            break

        if selfie:
            img = cv2.flip(img, 1)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        # draw landmarks
        if results.multi_hand_landmarks:
            for hand_lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_lms, mp_hands.HAND_CONNECTIONS)

        # extract features frame-by-frame
        feat = extract_frame_features(results)  # (126,)
        seq.append(feat)
        if len(seq) > FRAMES:
            seq = seq[-FRAMES:]

        # predict once buffer full
        if len(seq) == FRAMES:
            arr = np.array(seq, dtype=np.float32)   # (90,126)
            x = np.expand_dims(arr, axis=0)         # (1,90,126)

            p = model.predict(x, verbose=0)[0]
            idx = int(np.argmax(p))
            conf = float(p[idx])
            lab = idx2lab[idx]

            if conf >= confidence_threshold:
                hist.append(lab)
                if len(hist) > smooth_window:
                    hist = hist[-smooth_window:]

                vote = Counter(hist).most_common(1)[0][0]
                pred_text = vote
                pred_conf = conf
            else:
                pred_conf = conf

        draw_panel(img, pred_text, pred_conf)
        cv2.putText(img, "q: quit | r: reset buffer",
                    (10, img.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(WIN, img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            seq = []
            hist = []
            pred_text = "..."
            pred_conf = 0.0

    cap.release()
    cv2.destroyAllWindows()


# =========================
# CLI
# =========================
def main():
    parser = argparse.ArgumentParser(description="Evaluate + Camera UI for sign recognition.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # eval
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--dataset", default=DEFAULT_DATASET_ROOT)
    p_eval.add_argument("--model", default=DEFAULT_MODEL_PATH)
    p_eval.add_argument("--labels", default=DEFAULT_LABELS_PATH)
    p_eval.add_argument("--max_files", type=int, default=None)
    p_eval.add_argument("--no_csv", action="store_true")

    # cam
    p_cam = sub.add_parser("cam")
    p_cam.add_argument("--model", default=DEFAULT_MODEL_PATH)
    p_cam.add_argument("--labels", default=DEFAULT_LABELS_PATH)
    p_cam.add_argument("--thr", type=float, default=0.60)
    p_cam.add_argument("--smooth", type=int, default=15)
    p_cam.add_argument("--cam_index", type=int, default=1)
    p_cam.add_argument("--no_selfie", action="store_true")

    args = parser.parse_args()

    if args.cmd == "eval":
        eval_model(
            dataset_root=args.dataset,
            model_path=args.model,
            labels_path=args.labels,
            max_files_per_class=args.max_files,
            save_errors_csv=not args.no_csv
        )

    elif args.cmd == "cam":
        cam_ui(
            model_path=args.model,
            labels_path=args.labels,
            confidence_threshold=args.thr,
            smooth_window=args.smooth,
            selfie=not args.no_selfie,
            camera_index=args.cam_index
        )


if __name__ == "__main__":
    main()
