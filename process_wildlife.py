import numpy as np
import os
import csv
import shutil
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime
from PIL import Image
import cv2
import imageio_ffmpeg
import torch
from PytorchWildlife.models import detection as pw_detection
import supervision as sv

# 1. Paths configuration
BASE_ARCHIVE_DIR = os.path.expanduser("~/BackyardWildlifeArchive")
INCOMING_DIR = os.path.join(BASE_ARCHIVE_DIR, "incoming")
ANNOTATED_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/annotated")
HIGH_CONF_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/high_confidence")
MED_CONF_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/med_confidence")
LOW_CONF_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/low_confidence")
EMPTIES_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/empties")
BIRDSONG_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/birdsong")
# Static/background false positives filtered by repeat-detection elimination.
FALSE_POS_DIR = os.path.join(BASE_ARCHIVE_DIR, "output/false_positives")
OUTPUT_CSV = "backyard_wildlife_log.csv"
CSV_PATH = os.path.join(BASE_ARCHIVE_DIR, OUTPUT_CSV)

# Ensure destination directories exist
os.makedirs(HIGH_CONF_DIR, exist_ok=True)
os.makedirs(MED_CONF_DIR, exist_ok=True)
os.makedirs(LOW_CONF_DIR, exist_ok=True)
os.makedirs(EMPTIES_DIR, exist_ok=True)
os.makedirs(BIRDSONG_DIR, exist_ok=True)
os.makedirs(FALSE_POS_DIR, exist_ok=True)
os.makedirs(ANNOTATED_DIR, exist_ok=True)

# --- Tunable behavior (overridable via environment variables) ---------------

# Which MegaDetector v6 model to load. Larger variants (e.g. MDV6-yolov9-e) are
# slower but sometimes more accurate; note a bigger model does NOT reliably fix
# static-background false positives -- repeat-detection elimination below does.
MODEL_VERSION = os.environ.get("WILDLIFE_MODEL_VERSION", "MDV6-yolov9-c")

# MegaDetector's single_image_detection() defaults to an internal cutoff of 0.2
# and silently drops everything below it. That turns faint / distant / partial
# animals into "empties" before the tiered routing below ever sees them. We pass
# a lower threshold so those low-confidence hits reach the low_confidence tier
# instead of disappearing. Raise this toward 0.2 if you get too many false hits.
DETECTION_CONF_THRESHOLD = float(os.environ.get("WILDLIFE_CONF_THRESHOLD", "0.1"))
BIRDSONG_CONF_THRESHOLD = float(
    os.environ.get("WILDLIFE_BIRD_CONF_THRESHOLD", "0.25")
)
CSV_BATCH_SIZE = max(1, int(os.environ.get("WILDLIFE_CSV_BATCH_SIZE", "50")))

# Repeat-detection elimination (RDE). A fixed trail cam repeatedly flags the same
# static object -- a branch, trunk, or rock -- as an "animal" in nearly the same
# spot across many photos. RDE clusters animal boxes by location across all the
# photos from one camera in this run; any location that recurs in at least
# RDE_MIN_REPEATS distinct photos is treated as background and its boxes are
# removed. A real animal that merely walks through that spot once is kept,
# because it does not recur in the same box across many frames.
RDE_ENABLED = os.environ.get("WILDLIFE_RDE", "1") != "0"
RDE_MIN_REPEATS = int(os.environ.get("WILDLIFE_RDE_MIN_REPEATS", "10"))
# Safety net for animals that use a spot which also produces false positives
# (e.g. a squirrel on the same oak trunk that gets flagged as background). A
# detection at or above this confidence is never removed by RDE, so a strong
# detection is kept for review even if it sits on a recurring background box.
# The static tree boxes here top out well below this, so they still get filtered.
RDE_KEEP_CONF = float(os.environ.get("WILDLIFE_RDE_KEEP_CONF", "0.7"))
# How much two boxes must overlap to count as "the same location". Tuned so it
# absorbs the frame-to-frame wobble of a static object's box (the detector emits
# slightly different boxes for the same branch as light changes) while staying
# above the overlap a one-off real animal has with that region. Combined with
# the RDE_MIN_REPEATS frequency test, this keeps a real animal that walks
# through the spot once (it isn't there in >= RDE_MIN_REPEATS frames).
RDE_IOU_THRESHOLD = float(os.environ.get("WILDLIFE_RDE_IOU", "0.6"))

# PytorchWildlife 1.3.x checks torch.hub/checkpoints/<MODEL_NAME> before downloading.
# For MDV6-yolov9-c the library expects "MDV6b-yolov9-c.pt" (note the "b") but wget
# would otherwise save "MDV6-yolov9-c.pt", causing a ~51 MB re-download every run.
MEGADETECTOR_WEIGHT_SPECS = {
    "MDV6-yolov9-c": (
        "MDV6b-yolov9-c.pt",
        "https://zenodo.org/records/15398270/files/MDV6-yolov9-c.pt?download=1",
        ("MDV6-yolov9-c.pt", "MDV6-yolov9-c (1).pt"),
    ),
    "MDV6-yolov9-e": (
        "MDV6-yolov9-e-1280.pt",
        "https://zenodo.org/records/15398270/files/MDV6-yolov9-e-1280.pt?download=1",
        (),
    ),
    "MDV6-yolov10-c": (
        "MDV6-yolov10-c.pt",
        "https://zenodo.org/records/15398270/files/MDV6-yolov10-c.pt?download=1",
        (),
    ),
    "MDV6-yolov10-e": (
        "MDV6-yolov10-e-1280.pt",
        "https://zenodo.org/records/15398270/files/MDV6-yolov10-e-1280.pt?download=1",
        (),
    ),
    "MDV6-rtdetr-c": (
        "MDV6b-rtdetr-c.pt",
        "https://zenodo.org/records/15398270/files/MDV6-rtdetr-c.pt?download=1",
        (),
    ),
}


def ensure_megadetector_weights(version):
    """Return the on-disk weight path, downloading once if missing."""
    spec = MEGADETECTOR_WEIGHT_SPECS.get(version)
    if not spec:
        return None
    cache_name, url, legacy_names = spec
    ckpt_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    model_path = os.path.join(ckpt_dir, cache_name)
    if os.path.isfile(model_path):
        return model_path
    os.makedirs(ckpt_dir, exist_ok=True)

    # Reuse weights that older PytorchWildlife runs downloaded under the URL's
    # filename. Its cache check expects a different filename, which is why
    # repeated runs can leave both the original and "(1)" copies behind.
    for legacy_name in legacy_names:
        legacy_path = os.path.join(ckpt_dir, legacy_name)
        if os.path.isfile(legacy_path) and os.path.getsize(legacy_path) > 10_000_000:
            temp_path = f"{model_path}.tmp"
            print(f"  Reusing cached weights: {legacy_path}")
            shutil.copy2(legacy_path, temp_path)
            os.replace(temp_path, model_path)
            return model_path

    print(f"  Downloading weights (~51 MB) to {model_path} (one-time)...")
    temp_path = f"{model_path}.tmp"
    urllib.request.urlretrieve(url, temp_path)
    os.replace(temp_path, model_path)
    return model_path


def load_detection_model():
    """Load MegaDetector once in the main process."""
    print(f"Loading MegaDetector v6 model ({MODEL_VERSION})...")
    weights_path = ensure_megadetector_weights(MODEL_VERSION)
    if weights_path:
        print(f"  Weights on disk: {weights_path}")
    load_started = time.time()
    model = pw_detection.MegaDetectorV6(version=MODEL_VERSION)
    print(
        f"  Model ready in {time.time() - load_started:.1f}s "
        "(reloads from disk each run; that pause is normal for a one-shot script)"
    )
    return model


detection_model = None
birdsong_model = None

ANIMAL_CLASS_ID = 0  # MegaDetector: 0=animal, 1=person, 2=vehicle
results_data = []
logged_result_count = 0
CSV_FIELDNAMES = [
    "timestamp",
    "camera",
    "original_filename",
    "archived_filename",
    "annotated_filename",
    "status",
    "max_confidence",
]
photo_extensions = (".jpg", ".jpeg", ".png")
video_extensions = (".mp4", ".avi", ".mov")


def flush_results(force=False):
    """Append pending detection rows in batches and clear them from memory."""
    global logged_result_count

    if not results_data or (not force and len(results_data) < CSV_BATCH_SIZE):
        return 0

    rows = list(results_data)
    file_has_content = os.path.exists(CSV_PATH) and os.path.getsize(CSV_PATH) > 0
    with open(CSV_PATH, mode="a", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        if not file_has_content:
            writer.writeheader()
        writer.writerows(rows)

    results_data.clear()
    logged_result_count += len(rows)
    print(
        f"  [CSV] Flushed {len(rows)} detection row(s) "
        f"({logged_result_count} total) to {CSV_PATH}"
    )
    return len(rows)


def queue_result(result):
    """Queue one CSV result and flush automatically at the batch size."""
    results_data.append(result)
    flush_results()


def collect_media_files(folder_path):
    """Return sorted relative paths to photo/video files under folder_path.

    Trail-cam SD cards are often copied with nested folders (e.g.
    DCIM/100MEDIA/*.jpg). A non-recursive listdir only sees the top-level
    directory names and silently skips every actual photo.
    """
    found = []
    for root, _dirs, files in os.walk(folder_path):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in photo_extensions or ext in video_extensions:
                rel = os.path.relpath(os.path.join(root, name), folder_path)
                found.append(rel)
    return sorted(found)


def summarize_folder_contents(folder_path, limit=8):
    """Short directory listing for logs when no media files are found."""
    try:
        names = sorted(os.listdir(folder_path))
    except OSError:
        return "(unreadable)"
    if not names:
        return "(empty)"
    head = names[:limit]
    suffix = f", ... (+{len(names) - limit} more)" if len(names) > limit else ""
    return ", ".join(head) + suffix


def remove_empty_parents(file_path, stop_at):
    """Remove empty parent directories up to stop_at (stop_at itself is kept)."""
    parent = os.path.dirname(file_path)
    stop_abs = os.path.abspath(stop_at)
    while parent and os.path.abspath(parent) != stop_abs:
        try:
            os.rmdir(parent)
        except OSError:
            break
        parent = os.path.dirname(parent)


def annotate_image_with_detections(img, detections):
    """Draws bounding boxes and labels on a PIL Image using Supervision."""
    img_np = np.array(img)

    if detections is not None and len(detections) > 0:
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        labels = [
            f"animal {conf:.2f}" if cid == ANIMAL_CLASS_ID else f"class_{cid} {conf:.2f}"
            for cid, conf in zip(detections.class_id, detections.confidence)
        ]

        annotated_frame = box_annotator.annotate(scene=img_np.copy(), detections=detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        return Image.fromarray(annotated_frame)

    return img


def get_file_timestamp(file_path):
    """Extracts timestamp and adds microsecond uniqueness to prevent 000000 collisions."""
    try:
        mod_time = os.path.getmtime(file_path)
        dt_obj = datetime.fromtimestamp(mod_time)
        if dt_obj.microsecond == 0:
            dt_obj = dt_obj.replace(microsecond=datetime.now().microsecond)
        return dt_obj, dt_obj.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        dt_obj = datetime.now()
        return dt_obj, dt_obj.strftime("%Y-%m-%d %H:%M:%S")


def max_animal_conf(detections):
    """Highest 'animal' confidence in a Detections object (0.0 if none)."""
    if detections is None or len(detections) == 0:
        return 0.0
    confs = [
        float(conf)
        for cid, conf in zip(detections.class_id, detections.confidence)
        if cid == ANIMAL_CLASS_ID and conf > 0.0
    ]
    return max(confs) if confs else 0.0


def detect_image(image_path):
    """Runs MegaDetector on a single image.

    Returns (detections, normalized_coords) where detections is an
    sv.Detections and normalized_coords is a list of [x1, y1, x2, y2] boxes
    normalized to [0, 1]. Returns (None, []) on error.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img_array = np.array(img)
        result = detection_model.single_image_detection(img_array, det_conf_thres=DETECTION_CONF_THRESHOLD)
        return result.get("detections"), result.get("normalized_coords", [])
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None, []


def process_video(video_path):
    """Samples frames from a video file and runs MegaDetector.

    Returns (max_confidence, annotated_img). Videos are not run through
    repeat-detection elimination (moving scenes rarely produce the same static
    false positive), so their result is finalized here.
    """
    max_conf = 0.0
    annotated_img = None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return 0.0, None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30  # Fallback assumption

    step = int(fps)
    if step < 1:
        step = 1

    current_frame = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if current_frame % step == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            result = detection_model.single_image_detection(np.array(pil_img), det_conf_thres=DETECTION_CONF_THRESHOLD)
            detections = result.get("detections")
            frame_max_conf = max_animal_conf(detections)

            if frame_max_conf > max_conf:
                max_conf = frame_max_conf
                annotated_img = annotate_image_with_detections(pil_img, detections)

        current_frame += 1

    cap.release()
    return max_conf, annotated_img


def get_birdsong_model():
    """Load BirdNET lazily, only when the run contains a video."""
    global birdsong_model
    if birdsong_model is None:
        import birdnet

        print("  Loading BirdNET V3 birdsong model (first video only)...")
        started = time.time()
        birdsong_model = birdnet.load("acoustic", "3.0", "onnx")
        print(f"  BirdNET ready in {time.time() - started:.1f}s")
    return birdsong_model


def detect_birdsong(video_path):
    """Extract a video's audio and return top BirdNET species detections.

    The returned list contains (common_name, confidence) tuples, one per
    species, sorted by confidence. Videos without an audio track return [].
    """
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            temp_path = audio_file.name

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v", "error",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", "48000",
            "-y",
            temp_path,
        ]
        extracted = subprocess.run(command, capture_output=True, text=True)
        if extracted.returncode != 0:
            print("  -> [AUDIO] No usable audio track; skipping birdsong detection.")
            return []

        predictions = get_birdsong_model().predict(
            temp_path,
            top_k=5,
            n_producers=1,
            n_workers=1,
            batch_size=1,
            default_confidence_threshold=BIRDSONG_CONF_THRESHOLD,
            show_stats=None,
        )
        best_by_species = {}
        for row in predictions.to_structured_array():
            label = str(row["species_name"])
            common_name = label.rsplit("_", 1)[-1]
            confidence = float(row["confidence"])
            best_by_species[common_name] = max(
                confidence, best_by_species.get(common_name, 0.0)
            )
        return sorted(
            best_by_species.items(), key=lambda item: item[1], reverse=True
        )[:5]
    except Exception as exc:
        print(f"  -> [AUDIO] Birdsong analysis failed: {exc}")
        return []
    finally:
        if temp_path:
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _iou(a, b):
    """IoU of two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# Cap on representative boxes kept per cluster, so single-linkage clustering
# stays bounded (O(files * clusters * MAX_CLUSTER_REPS)) on large batches.
MAX_CLUSTER_REPS = 32


def find_static_locations(photo_items):
    """Cluster animal boxes across a camera's photos and return the box
    locations that recur in at least RDE_MIN_REPEATS distinct photos.

    Uses single-linkage clustering: a box joins a cluster if it overlaps ANY of
    the cluster's representative boxes (not just the first one). This matters
    because the detector emits slightly different box extents for the same static
    object across frames; single-rep clustering fragments those variants into
    several small clusters that each miss the repeat threshold, whereas
    single-linkage chains them into one cluster that recurs often enough to be
    recognized as background.

    photo_items: list of dicts with keys 'detections' (sv.Detections) and
    'normalized_coords' (list aligned with detections).
    Returns a flat list of representative [x1, y1, x2, y2] normalized boxes from
    every cluster deemed static (pass 2 filters a detection if it overlaps any).
    """
    if not RDE_ENABLED:
        return []

    clusters = []  # each: {"reps": [box, ...], "files": set()}
    for idx, item in enumerate(photo_items):
        detections = item["detections"]
        norm = item["normalized_coords"]
        if detections is None or len(detections) == 0:
            continue
        for i, box in enumerate(norm):
            if int(detections.class_id[i]) != ANIMAL_CLASS_ID:
                continue
            box = list(box)
            hits = [c for c in clusters if any(_iou(r, box) >= RDE_IOU_THRESHOLD for r in c["reps"])]
            if hits:
                base = hits[0]
                for other in hits[1:]:  # a box can bridge several clusters -> merge
                    base["files"] |= other["files"]
                    base["reps"] += other["reps"]
                    clusters.remove(other)
                base["files"].add(idx)
                # Keep a novel box as a new representative, bounded in count.
                if len(base["reps"]) < MAX_CLUSTER_REPS and all(_iou(r, box) < 0.95 for r in base["reps"]):
                    base["reps"].append(box)
                base["reps"] = base["reps"][:MAX_CLUSTER_REPS]
            else:
                clusters.append({"reps": [box], "files": {idx}})

    static = []
    for c in clusters:
        if len(c["files"]) >= RDE_MIN_REPEATS:
            static.extend(c["reps"])
    return static


def apply_rde_filter(detections, normalized_coords, static_locations):
    """Drop animal boxes that overlap a recurring background location."""
    if detections is None or len(detections) == 0 or not static_locations:
        return detections
    mask = np.ones(len(detections), dtype=bool)
    for i in range(len(detections)):
        if int(detections.class_id[i]) != ANIMAL_CLASS_ID:
            continue
        if float(detections.confidence[i]) >= RDE_KEEP_CONF:
            continue
        if any(_iou(loc, normalized_coords[i]) >= RDE_IOU_THRESHOLD for loc in static_locations):
            mask[i] = False
    return detections[mask]


def route_photo(label, dt_obj, ext, max_conf, filtered_by_rde, timestamp_str):
    """Pick archive tier and status string for a photo."""
    if filtered_by_rde:
        print(f"  -> [FALSE POSITIVE / RDE] [{timestamp_str}] recurring background box removed -> false_positives/")
        tier_dir = FALSE_POS_DIR
        status_str = "Repeat Detection (filtered)"
    elif max_conf >= 0.7:
        print(f"  -> [ANIMAL FOUND] [{timestamp_str}] (Conf: {max_conf:.2f}) -> Saved to high_confidence/")
        tier_dir = HIGH_CONF_DIR
        status_str = "Animal Detected"
    elif max_conf >= 0.3:
        print(f"  -> [ANIMAL MAYBE FOUND] [{timestamp_str}] (Conf: {max_conf:.2f}) -> Saved to med_confidence/")
        tier_dir = MED_CONF_DIR
        status_str = "Animal Detected"
    elif max_conf > 0:
        print(f"  -> [LOW CONFIDENCE] [{timestamp_str}] (Conf: {max_conf:.2f}) -> Saved to low_confidence/")
        tier_dir = LOW_CONF_DIR
        status_str = "Low Confidence"
    else:
        print(f"  -> [Empty] Archiving to empties/")
        tier_dir = EMPTIES_DIR
        status_str = "Empty"

    conf_int = int(round(max_conf, 2) * 100)
    conf_prefix = f"conf{conf_int:03d}"
    time_slug = dt_obj.strftime("%Y-%m-%d_%H-%M-%S-%f")
    base_slug = f"{conf_prefix}_{label}_{time_slug}"
    final_dest_name = unique_dest_name(base_slug, ext)
    new_filename = f"{final_dest_name}{ext}"
    dest_path = os.path.join(tier_dir, new_filename)
    return dest_path, new_filename, final_dest_name, status_str


def route_birdsong(label, dt_obj, ext, detections, timestamp_str):
    """Route a video with BirdNET detections to the birdsong archive."""
    species, max_conf = detections[0]
    print(
        f"  -> [BIRDSONG FOUND] [{timestamp_str}] "
        f"{species} (Conf: {max_conf:.2f}) -> Saved to birdsong/"
    )
    conf_int = int(round(max_conf, 2) * 100)
    time_slug = dt_obj.strftime("%Y-%m-%d_%H-%M-%S-%f")
    base_slug = f"birdconf{conf_int:03d}_{label}_{time_slug}"
    final_dest_name = unique_dest_name(base_slug, ext)
    new_filename = f"{final_dest_name}{ext}"
    species_summary = "; ".join(
        f"{name} ({confidence:.2f})" for name, confidence in detections
    )
    return (
        os.path.join(BIRDSONG_DIR, new_filename),
        new_filename,
        final_dest_name,
        f"Birdsong Detected: {species_summary}",
        max_conf,
    )


def unique_dest_name(base_slug, ext):
    """Return a destination base name whose file (base + ext) does not already
    exist in any archive tier, so two captures that share a timestamp can't
    overwrite each other. The extension must be included in the check because
    that is how the files are actually stored.
    """
    counter = 1
    final = base_slug
    while any(
        os.path.exists(os.path.join(d, final + ext))
        for d in (
            HIGH_CONF_DIR,
            MED_CONF_DIR,
            LOW_CONF_DIR,
            EMPTIES_DIR,
            FALSE_POS_DIR,
            BIRDSONG_DIR,
        )
    ):
        final = f"{base_slug}_{counter}"
        counter += 1
    return final


def process_batch(label, folder_path, filenames):
    """Process one fixed-camera batch: detect, route, and move each file as it
    is processed (no waiting for the whole batch). Repeat-detection elimination
    uses only photos already processed in this batch, so early photos route on
    raw detections until enough repeats establish a background location.
    """
    print(f"\n--- Processing batch {label} ({len(filenames)} media file(s); moving each as processed) ---")

    rde_items = []
    rde_announced = False
    total = len(filenames)
    processed_any = False

    for idx, filename in enumerate(filenames, start=1):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in photo_extensions and ext not in video_extensions:
            continue

        src_path = os.path.join(folder_path, filename)
        dt_obj, timestamp_str = get_file_timestamp(src_path)
        processed_any = True

        if ext in photo_extensions:
            print(f"\n\n**Processing photo:** {filename} ({idx}/{total})")
            detections, norm = detect_image(src_path)

            static_locations = find_static_locations(rde_items)
            if static_locations and not rde_announced:
                print(
                    f"  [RDE] Recurring background location(s) detected in >= "
                    f"{RDE_MIN_REPEATS} photos; filtering them out on subsequent files."
                )
                rde_announced = True

            had_animal = max_animal_conf(detections) > 0.0
            kept = apply_rde_filter(detections, norm, static_locations)
            max_conf = max_animal_conf(kept)
            filtered_by_rde = had_animal and max_conf == 0.0

            dest_path, new_filename, final_dest_name, status_str = route_photo(
                label, dt_obj, ext, max_conf, filtered_by_rde, timestamp_str
            )

            annotated_image_path = None
            if max_conf > 0 and kept is not None and len(kept) > 0:
                try:
                    img = Image.open(src_path).convert("RGB")
                    annotated_img = annotate_image_with_detections(img, kept)
                    annotated_image_path = os.path.join(ANNOTATED_DIR, f"{final_dest_name}.jpg")
                    annotated_img.save(annotated_image_path)
                except Exception as e:
                    print(f"  (could not annotate {filename}: {e})")

            shutil.move(src_path, dest_path)
            remove_empty_parents(src_path, folder_path)

            current_result = {
                "timestamp": timestamp_str,
                "camera": label,
                "original_filename": filename,
                "archived_filename": new_filename,
                "annotated_filename": annotated_image_path,
                "status": status_str,
                "max_confidence": round(float(max_conf), 2),
            }
            print(current_result)

            if max_conf > 0 or filtered_by_rde:
                queue_result(current_result)

            rde_items.append({"detections": detections, "normalized_coords": norm})

        else:
            print(f"\n\n**Processing video:** {filename} ({idx}/{total})")
            max_conf, annotated_img = process_video(src_path)
            bird_detections = detect_birdsong(src_path)

            if bird_detections:
                (
                    dest_path,
                    new_filename,
                    final_dest_name,
                    status_str,
                    logged_conf,
                ) = route_birdsong(
                    label, dt_obj, ext, bird_detections, timestamp_str
                )
            else:
                dest_path, new_filename, final_dest_name, status_str = route_photo(
                    label, dt_obj, ext, max_conf, False, timestamp_str
                )
                logged_conf = max_conf

            annotated_image_path = None
            if max_conf > 0 and annotated_img is not None:
                annotated_image_path = os.path.join(ANNOTATED_DIR, f"{final_dest_name}.jpg")
                annotated_img.save(annotated_image_path)

            shutil.move(src_path, dest_path)
            remove_empty_parents(src_path, folder_path)

            current_result = {
                "timestamp": timestamp_str,
                "camera": label,
                "original_filename": filename,
                "archived_filename": new_filename,
                "annotated_filename": annotated_image_path,
                "status": status_str,
                "max_confidence": round(float(logged_conf), 2),
            }
            print(current_result)

            if max_conf > 0 or bird_detections:
                queue_result(current_result)

    if not processed_any:
        print(f"  Warning: no processable media in batch {label}. "
              f"Expected .jpg/.jpeg/.png/.mp4/.avi/.mov under {folder_path}")
        return

    try:
        os.rmdir(folder_path)
    except OSError:
        pass

def main():
    """Load models and process all staged camera folders."""
    global detection_model, logged_result_count

    # main() can be called in tests or an interactive process more than once.
    results_data.clear()
    logged_result_count = 0

    if not os.path.exists(INCOMING_DIR):
        print(f"Incoming directory not found: {INCOMING_DIR}")
        return 1

    subfolders = [
        d for d in os.listdir(INCOMING_DIR)
        if os.path.isdir(os.path.join(INCOMING_DIR, d))
    ]
    if not subfolders:
        print(
            f"No camera subfolders found in {INCOMING_DIR}. "
            "Create cam1, cam2, etc., and drop files there!"
        )
        return 0

    print(f"Found camera staging folders: {subfolders}")
    detection_model = load_detection_model()

    # Discover batches per camera and process each independently.
    for camera_name in subfolders:
        cam_folder_path = os.path.join(INCOMING_DIR, camera_name)
        subdirs = sorted(
            d for d in os.listdir(cam_folder_path)
            if os.path.isdir(os.path.join(cam_folder_path, d))
        )
        loose_files = sorted(
            f for f in os.listdir(cam_folder_path)
            if os.path.isfile(os.path.join(cam_folder_path, f))
        )

        if subdirs:
            for batch in subdirs:
                batch_path = os.path.join(cam_folder_path, batch)
                media_files = collect_media_files(batch_path)
                if media_files:
                    process_batch(f"{camera_name}_{batch}", batch_path, media_files)
                else:
                    contents = summarize_folder_contents(batch_path)
                    print(
                        f"Skipping {camera_name}/{batch} "
                        "(no .jpg/.jpeg/.png/.mp4/.avi/.mov found; "
                        f"contains: {contents})."
                    )
            if loose_files:
                process_batch(camera_name, cam_folder_path, loose_files)
        elif loose_files:
            process_batch(camera_name, cam_folder_path, loose_files)
        else:
            media_files = collect_media_files(cam_folder_path)
            if media_files:
                process_batch(camera_name, cam_folder_path, media_files)
            else:
                contents = summarize_folder_contents(cam_folder_path)
                print(
                    f"Skipping {camera_name} "
                    "(no .jpg/.jpeg/.png/.mp4/.avi/.mov found; "
                    f"contains: {contents})."
                )

    flush_results(force=True)
    if logged_result_count:
        print(
            f"\nDone! Logged {logged_result_count} detection hits to {CSV_PATH}"
        )
    else:
        print("\nDone! No detections found across scanned folders.")

    print("All staged files processed and renamed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
