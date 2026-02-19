
# =======================================
#        Model & Version Settings
# =======================================
# Label used for output folder naming and logging
FACE_RECOGNITION_MODEL_NAME = 'yolo_recognizer_final_augmentations'

# Detection model path
YOLO_DETECTION_MODEL_PATH = 'models/yolo11_detection_model/yolo11_face_detector_model.pt'

# Classification (recognition) model path
YOLO_RECOGNITION_MODEL_PATH = 'models/yolo11_cls_models/main/yolo11l_cls_final/yolo11l_recognizer_final_augmentations.pt'

# ===================================================
#        Folder Processing & Output Settings
# ===================================================
# Parent folder for all run results
TOP_LEVEL_RESULTS_FOLDER = "recognition_runs"

# Suffix appended to each run's output folder
OUTPUT_FOLDER_SUFFIX = "-results"

# Log filename inside each run folder
LOG_FILENAME = "recognition_log.csv"

# Date format used in processed image filenames
FILENAME_DATE_FORMAT = "%d.%m.%Y"

# Supported image extensions when scanning input folders
SUPPORTED_IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif", "*.JPG", "*.JPEG", "*.PNG"]

# =========================================
#        Live Recognition Settings
# =========================================
# Camera index (0 = default webcam). Can also be a file path or stream URL.
VIDEO_SOURCE = 0

# Confidence threshold for displaying a recognition result.
# Override at runtime with the -t argument.
YOLO_RECOGNITION_CONFIDENCE_THRESHOLD = 0.70
