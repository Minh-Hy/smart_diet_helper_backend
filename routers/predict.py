from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from model_loader import predict_image, is_model_loaded
import time

router = APIRouter(prefix="/api", tags=["predict"])

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/predict")
async def predict_food(file: UploadFile = File(...)):

    # Log xem điện thoại gửi gì
    print(f">>> content_type: '{file.content_type}'")
    print(f">>> filename: '{file.filename}'")

    if not is_model_loaded():
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")

    # Bỏ check MIME type hoàn toàn — nhận tất cả, xử lý bằng PIL
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File ảnh rỗng.")
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File quá lớn. Tối đa 10MB.")

    try:
        start = time.time()
        results = predict_image(image_bytes, top_k=3)
        elapsed = round((time.time() - start) * 1000, 1)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")

    return JSONResponse(content={
        "status": "success",
        "filename": file.filename,
        "inference_time_ms": elapsed,
        "predictions": results
    })


@router.post("/predict/detail")
async def predict_food_detail(file: UploadFile = File(...)):

    if not is_model_loaded():
        raise HTTPException(status_code=503, detail="Model chưa sẵn sàng.")

    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="File ảnh rỗng.")

    try:
        top3 = predict_image(image_bytes, top_k=3)
        all_preds = predict_image(image_bytes, top_k=34)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi xử lý ảnh: {str(e)}")

    return JSONResponse(content={
        "status": "success",
        "filename": file.filename,
        "top3": top3,
        "all_predictions": all_preds
    })