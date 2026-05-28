import tensorflow as tf
import numpy as np
import json
import io
import os
from PIL import Image

# ============================================================
# BIẾN TOÀN CỤC — load 1 lần duy nhất khi server khởi động
# ============================================================
model = None
CLASS_NAMES = []

# Thông tin dinh dưỡng tạm — bạn thay bằng file CSV thật sau
NUTRITION_DATA = {
    "default": {"calories": 0, "protein": 0, "fat": 0, "carbs": 0}
}

def load_nutrition_data():
    """Load dữ liệu dinh dưỡng từ file JSON nếu có."""
    nutrition_path = "nutrition_data.json"
    if os.path.exists(nutrition_path):
        with open(nutrition_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Đã load nutrition data: {len(data)} món")
        return data
    else:
        print("Không tìm thấy nutrition_data.json → dùng giá trị mặc định")
        return {}


def load_model():
    """
    Load model Keras và class names.
    Gọi hàm này 1 lần duy nhất khi server khởi động.
    """
    global model, CLASS_NAMES, NUTRITION_DATA

    # --- Load model ---
    model_path = "best_diet_model_finetuned.keras"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Không tìm thấy file model: {model_path}\n"
            "Hãy copy file best_diet_model.keras vào thư mục này."
        )

    print("Đang load model, vui lòng chờ...")
    model = tf.keras.models.load_model(model_path)
    print(f"  Input shape : {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")

    # --- Load class names ---
    class_path = "class_names.json"
    if not os.path.exists(class_path):
        raise FileNotFoundError(
            f"Không tìm thấy file: {class_path}\n"
            "Hãy chạy script extract_classes.py trước."
        )

    with open(class_path, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)

    # Kiểm tra số class khớp với model output
    num_output = model.output_shape[-1]
    if len(CLASS_NAMES) != num_output:
        raise ValueError(
            f"Số class không khớp: model có {num_output} output "
            f"nhưng class_names.json có {len(CLASS_NAMES)} tên."
        )

    print(f"  Số class: {len(CLASS_NAMES)}")

    # --- Load nutrition data ---
    NUTRITION_DATA = load_nutrition_data()

    print("Model sẵn sàng!")


# ============================================================
# TIỀN XỬ LÝ ẢNH
# ============================================================
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """
    Nhận bytes ảnh, trả về numpy array đã chuẩn hóa.
    Giống hệt pipeline lúc train: resize 224x224, scale về [0,1].
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)  # shape: (1, 224, 224, 3)
    return arr


# ============================================================
# HÀM PREDICT CHÍNH
# ============================================================
def predict_image(image_bytes: bytes, top_k: int = 3) -> list[dict]:
    """
    Nhận bytes ảnh, trả về top_k kết quả dự đoán.

    Trả về list dạng:
    [
        {
            "rank": 1,
            "food_name": "pho",
            "confidence": 92.35,
            "nutrition": {"calories": 350, "protein": 20, "fat": 8, "carbs": 45}
        },
        ...
    ]
    """
    if model is None:
        raise RuntimeError("Model chưa được load. Gọi load_model() trước.")

    arr = preprocess_image(image_bytes)
    preds = model.predict(arr, verbose=0)[0]  # shape: (34,)

    # Lấy top_k indices có xác suất cao nhất
    top_indices = preds.argsort()[-top_k:][::-1]

    results = []
    for rank, idx in enumerate(top_indices, start=1):
        food_name = CLASS_NAMES[idx]
        confidence = round(float(preds[idx]) * 100, 2)

        # Lấy thông tin dinh dưỡng nếu có
        nutrition = NUTRITION_DATA.get(
            food_name,
            NUTRITION_DATA.get("default", {
                "calories": None,
                "protein": None,
                "fat": None,
                "carbs": None
            })
        )

        results.append({
            "rank": rank,
            "food_name": food_name,
            "confidence": confidence,
            "nutrition": nutrition
        })

    return results


# ============================================================
# KIỂM TRA TRẠNG THÁI
# ============================================================
def is_model_loaded() -> bool:
    return model is not None and len(CLASS_NAMES) > 0


def get_model_info() -> dict:
    """Trả về thông tin model để hiển thị ở endpoint /health."""
    if not is_model_loaded():
        return {"status": "not_loaded"}
    return {
        "status": "ready",
        "num_classes": len(CLASS_NAMES),
        "input_shape": str(model.input_shape),
        "class_names": CLASS_NAMES
    }