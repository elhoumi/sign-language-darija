import os
import time
import numpy as np
import cv2
import mediapipe as mp

# ====== Settings ======
DATA_DIR = "kp_dataset"   
FPS = 30
SECONDS = 3
MAX_FRAMES = FPS * SECONDS
# ======================

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def extract_frame_keypoints(results):
    """Return (126,) = left(63)+right(63) as float32."""
    left = np.zeros((21, 3), dtype=np.float32)
    right = np.zeros((21, 3), dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for lm, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            label = handed.classification[0].label  # 'Left' / 'Right'
            if label == "Left":
                left = pts
            else:
                right = pts

    return np.concatenate([left.flatten(), right.flatten()], axis=0)  # (126,)


def next_index(folder):
    ensure_dir(folder)
    nums = []
    for f in os.listdir(folder):
        if f.endswith(".npy"):
            try:
                nums.append(int(os.path.splitext(f)[0]))
            except:
                pass
    return (max(nums) + 1) if nums else 0


def get_existing_labels():
    ensure_dir(DATA_DIR)
    labels = []
    for item in os.listdir(DATA_DIR):
        full_path = os.path.join(DATA_DIR, item)
        if os.path.isdir(full_path):
            labels.append(item)
    return sorted(labels)


def count_samples(label):
    folder = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.endswith(".npy")])


def choose_existing_label():
    labels = get_existing_labels()

    if not labels:
        print("\n[INFO] ما كاين حتى label دابا.\n")
        return None

    print("\n=== Labels li kaynin ===")
    for i, lb in enumerate(labels, 1):
        print(f"{i}. {lb} ({count_samples(lb)} samples)")

    choice = input("اختار رقم label: ").strip()

    if not choice.isdigit():
        print("[ERROR] خاصك تدخل رقم صحيح.")
        return None

    idx = int(choice) - 1
    if idx < 0 or idx >= len(labels):
        print("[ERROR] الرقم خارج اللائحة.")
        return None

    return labels[idx]


def create_new_label():
    new_label = input("دخل label جديد: ").strip()
    if not new_label:
        print("[ERROR] label فارغ.")
        return None

    out_dir = os.path.join(DATA_DIR, new_label)
    ensure_dir(out_dir)
    print(f"[OK] تم إنشاء/اختيار label: {new_label}")
    return new_label


def main():
    ensure_dir(DATA_DIR)

    print("=== Keypoints Recorder (Hands only) ===")
    print("Controls:")
    print("  N : new label")
    print("  L : choose existing label")
    print("  V : view labels")
    print("  R : record one sample (3s) and save .npy")
    print("  Q : quit")

    labels = get_existing_labels()
    if labels:
        print("\nLabels li kaynin دابا:")
        for i, lb in enumerate(labels, 1):
            print(f"  {i}. {lb} ({count_samples(lb)} samples)")
        print()

    label = None

    first_choice = input(
        "كتب label جديد أو دخل رقم من اللائحة إلا بغيتي تزيد على كلمة موجودة: "
    ).strip()

    if first_choice.isdigit():
        idx = int(first_choice) - 1
        if 0 <= idx < len(labels):
            label = labels[idx]
        else:
            print("[WARN] الرقم غير صحيح، غادي نخدمو ب unknown.")
            label = "unknown"
    else:
        label = first_choice if first_choice else "unknown"
        ensure_dir(os.path.join(DATA_DIR, label))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("ماقدرتش نفتح الكاميرا. جرّب تبدّل الكاميرا ولا permissions.")

    recording = False
    frames = []
    start_time = 0.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            # رسم النقاط
            if results.multi_hand_landmarks:
                for hand_lm in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            current_samples = count_samples(label) if label else 0
            info = f"Label: {label if label else 'None'} | Samples: {current_samples}"
            cv2.putText(frame, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.putText(frame, "N:new  L:load existing  V:view  R:record  Q:quit",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            if recording:
                elapsed = time.time() - start_time
                kp = extract_frame_keypoints(results)
                frames.append(kp)

                remaining = max(0.0, SECONDS - elapsed)
                cv2.putText(frame, f"REC... {remaining:0.1f}s", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                if len(frames) >= MAX_FRAMES or elapsed >= SECONDS:
                    seq = np.zeros((MAX_FRAMES, 126), dtype=np.float32)
                    for i, v in enumerate(frames[:MAX_FRAMES]):
                        seq[i] = v

                    out_dir = os.path.join(DATA_DIR, label)
                    ensure_dir(out_dir)
                    idx = next_index(out_dir)
                    out_path = os.path.join(out_dir, f"{idx}.npy")
                    np.save(out_path, seq)

                    print(f"[SAVED] {out_path}  shape={seq.shape}")
                    recording = False
                    frames = []

            cv2.imshow("Keypoints Recorder", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q')):
                break

            elif key in (ord('v'), ord('V')):
                labels = get_existing_labels()
                print("\n=== Labels li kaynin ===")
                if not labels:
                    print("ما كاين حتى label.")
                else:
                    for i, lb in enumerate(labels, 1):
                        print(f"{i}. {lb} ({count_samples(lb)} samples)")
                print()

            elif key in (ord('n'), ord('N')):
                new_label = create_new_label()
                if new_label:
                    label = new_label

            elif key in (ord('l'), ord('L')):
                selected = choose_existing_label()
                if selected:
                    label = selected
                    print(f"[OK] اخترتي label: {label}")

            elif key in (ord('r'), ord('R')):
                if not label:
                    print("[ERROR] خاصك تختار أو تنشئ label أولاً.")
                elif not recording:
                    recording = True
                    frames = []
                    start_time = time.time()
                    print(f"[REC] Recording {SECONDS}s for label='{label}' ...")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()