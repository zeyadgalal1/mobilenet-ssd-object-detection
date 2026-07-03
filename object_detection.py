import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog

CONFIDENCE_THRESHOLD = 0.80
PROTOTXT_PATH  = "MobileNetSSD_deploy.prototxt"
MODEL_PATH     = "MobileNetSSD_deploy.caffemodel"
OUTPUT_PATH    = "detection_output.jpg"
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]
 
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
 
PROTOTXT_URL  = "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/MobileNetSSD_deploy.prototxt"
MODEL_URL     = "https://raw.githubusercontent.com/djmv/MobilNet_SSD_opencv/master/MobileNetSSD_deploy.caffemodel"
PROTOTXT_URL2 = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt"
MODEL_URL2    = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"
 
 
def download_file(url, save_path):
    try:
        import urllib.request
        print(f"    → {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        with open(save_path, "wb") as f:
            f.write(data)
        return len(data)
    except Exception as e:
        print(f"    ✘ Failed: {e}")
        return 0
 
 
def is_valid_prototxt(path):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "r", errors="ignore") as f:
            head = f.read(300).lower()
        return "<html" not in head and ("name" in head or "layer" in head or "input" in head)
    except:
        return False
 
 
def is_valid_caffemodel(path):
    return os.path.exists(path) and os.path.getsize(path) > 1_000_000
 
 
def download_model_files():
    proto_ok  = is_valid_prototxt(PROTOTXT_PATH)
    model_ok  = is_valid_caffemodel(MODEL_PATH)
 
    if proto_ok and model_ok:
        print("[INFO] Model files already present and valid.")
        return True
 
    if os.path.exists(PROTOTXT_PATH): os.remove(PROTOTXT_PATH)
    if os.path.exists(MODEL_PATH):    os.remove(MODEL_PATH)
 
    print("\n[INFO] Downloading model files...")
    print("       Source 1: djmv/MobilNet_SSD_opencv")
 
    size_p = download_file(PROTOTXT_URL, PROTOTXT_PATH)
    size_m = download_file(MODEL_URL, MODEL_PATH)
 
    if is_valid_prototxt(PROTOTXT_PATH) and is_valid_caffemodel(MODEL_PATH):
        print("[INFO] ✔ Model downloaded successfully from Source 1.")
        return True
 
    print("\n[INFO] Source 1 failed. Trying Source 2: chuanqi305/MobileNet-SSD")
    if os.path.exists(PROTOTXT_PATH): os.remove(PROTOTXT_PATH)
    if os.path.exists(MODEL_PATH):    os.remove(MODEL_PATH)
 
    download_file(PROTOTXT_URL2, PROTOTXT_PATH)
    download_file(MODEL_URL2, MODEL_PATH)
 
    if is_valid_prototxt(PROTOTXT_PATH) and is_valid_caffemodel(MODEL_PATH):
        print("[INFO] ✔ Model downloaded successfully from Source 2.")
        return True
 
    print("\n" + "=" * 60)
    print("[ERROR] Automatic download failed from all sources.")
    print("        Your network/firewall is likely blocking GitHub.")
    print()
    print("MANUAL FIX — do these steps in your browser:")
    print()
    print("  FILE 1 (prototxt — small text file):")
    print(f"  {PROTOTXT_URL}")
    print(f"  Save as: MobileNetSSD_deploy.prototxt")
    print()
    print("  FILE 2 (caffemodel — ~23MB binary):")
    print(f"  {MODEL_URL}")
    print(f"  Save as: MobileNetSSD_deploy.caffemodel")
    print()
    print(f"  Put both files in:")
    print(f"  {os.path.abspath('.')}")
    print()
    print("  Then run this script again.")
    print("=" * 60)
    return False
 
 
def select_image():
    print("\n[INFO] Opening file browser — select your image...")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Image for Object Detection",
        initialdir=os.path.expanduser("~\\Desktop"),
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All Files", "*.*")
        ]
    )
    root.destroy()
    if not path:
        print("[ERROR] No image selected.")
        exit()
    print(f"[INFO] Selected: {path}")
    return path
 
 
def load_model():
    print("\n[STEP 1] Loading MobileNet-SSD model...")
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
    print("  ✔ Model loaded successfully")
    return net
 
 
def preprocess(image_path):
    print("\n[STEP 2] Loading and pre-processing image...")
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")
    h, w = img.shape[:2]
    print(f"  ✔ Image loaded — {w}x{h} px")
    blob = cv2.dnn.blobFromImage(
        cv2.resize(img, (300, 300)),
        scalefactor=1 / 127.5,
        size=(300, 300),
        mean=(127.5, 127.5, 127.5),
        swapRB=True
    )
    print("  ✔ 4D Blob constructed (300x300, normalized)")
    return img, blob, h, w
 
 
def run_inference(net, blob):
    print("\n[STEP 3] Running MobileNet-SSD inference...")
    net.setInput(blob)
    detections = net.forward()
    print(f"  ✔ Inference complete — {detections.shape[2]} raw detections")
    return detections
 
 
def process_detections(img, detections, h, w):
    print(f"\n[STEP 4] Filtering by {CONFIDENCE_THRESHOLD*100:.0f}% confidence threshold...")
    output = img.copy()
    accepted = []
    rejected = []
 
    for i in range(detections.shape[2]):
        conf     = detections[0, 0, i, 2]
        cls_idx  = int(detections[0, 0, i, 1])
        label    = CLASSES[cls_idx] if cls_idx < len(CLASSES) else "unknown"
 
        if conf > 0.01:
            if conf >= CONFIDENCE_THRESHOLD:
                accepted.append((label, conf))
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                color = COLORS[cls_idx]
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                text  = f"{label}: {conf*100:.1f}%"
                ty    = y1 - 10 if y1 > 20 else y1 + 20
                cv2.putText(output, text, (x1, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                rejected.append((label, conf))
 
    print(f"  ✅ Accepted: {len(accepted)}")
    print(f"  ❌ Rejected: {len(rejected)}")
    return output, accepted, rejected
 
 
def display_results(accepted, rejected, output_img):
    print("\n" + "=" * 55)
    print("          🔍 OBJECT DETECTION RESULTS")
    print("=" * 55)
 
    if accepted:
        print(f"\n✅ DETECTED OBJECTS ({len(accepted)}):")
        for label, conf in accepted:
            bar   = "█" * int(conf * 20)
            print(f"   → {label:<15} {conf*100:5.1f}%  {bar}")
    else:
        print("\n⚠️  No objects detected above the 80% threshold.")
        print("   TIP: Use a clear photo containing people, cars,")
        print("        animals, furniture, or vehicles.")
 
    if rejected:
        print(f"\n❌ LOW CONFIDENCE (rejected — showing top 5):")
        for label, conf in sorted(rejected, key=lambda x: -x[1])[:5]:
            print(f"   → {label:<15} {conf*100:5.1f}%")
 
    if accepted:
        avg = sum(c for _, c in accepted) / len(accepted) * 100
        print(f"\n{'='*55}")
        print(f"  🎯 AVERAGE CONFIDENCE : {avg:.1f}%")
        if avg >= 80:
            print(f"  ✅ PASS — Meets the 80% DecodeLabs requirement!")
        else:
            print(f"  ❌ FAIL — Below 80% threshold.")
        print(f"{'='*55}")
 
    cv2.imwrite(OUTPUT_PATH, output_img)
    print(f"\n💾 Saved → {OUTPUT_PATH}")
    print("   Open that file to see the detection boxes on your image.")
 
    try:
        cv2.imshow("Object Detection — DecodeLabs Project 4", output_img)
        print("\n[INFO] Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception:
        print("[INFO] Window display not available — check detection_output.jpg")
 
 
if __name__ == "__main__":
    print("=" * 55)
    print("   DecodeLabs Batch 2026 — Project 4")
    print("   Path 2: Object Detection with MobileNet-SSD")
    print("=" * 55)
 
    try:
        ok = download_model_files()
        if not ok:
            exit()
 
        IMAGE_PATH = select_image()
        net        = load_model()
        img, blob, h, w = preprocess(IMAGE_PATH)
        detections = run_inference(net, blob)
        output_img, accepted, rejected = process_detections(img, detections, h, w)
        display_results(accepted, rejected, output_img)
 
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("Make sure OpenCV is installed:  pip install opencv-python")
