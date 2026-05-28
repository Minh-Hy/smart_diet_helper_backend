from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from routers.predict import router
from model_loader import load_model, get_model_info


# ============================================================
# LIFESPAN — chạy khi server khởi động và tắt
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Khởi động ──
    print("=" * 50)
    print("  SmartDietHelper API đang khởi động...")
    print("=" * 50)
    load_model()
    print("=" * 50)
    yield
    # ── Tắt server ──
    print("Server đang tắt. Bye!")


# ============================================================
# KHỞI TẠO APP
# ============================================================
app = FastAPI(
    title="SmartDietHelper API",
    description="API nhận diện món ăn và tra cứu dinh dưỡng bằng MobileNetV2",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",       # Swagger UI  → http://localhost:8000/docs
    redoc_url="/redoc",     # ReDoc UI    → http://localhost:8000/redoc
)


# ============================================================
# CORS — cho phép Flutter gọi API từ mọi nguồn
# ============================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # production: thay bằng domain thật
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# GẮN ROUTER
# ============================================================
app.include_router(router)


# ============================================================
# ENDPOINT GỐC
# ============================================================
@app.get("/", tags=["root"])
def root():
    return {
        "message": "SmartDietHelper API is running",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", tags=["root"])
def health_check():
    """Kiểm tra trạng thái server và model."""
    info = get_model_info()
    return {
        "status": "ok",
        "model": info
    }