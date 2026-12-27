"""FastAPI cho tra cứu và chấm điểm hồ sơ.

- Nạp mô hình một lần khi khởi động, ưu tiên local rồi đọc R2 vào RAM.
- Tra cứu một hồ sơ tại PostgreSQL, không quét lại Gold ở mỗi yêu cầu.
- Chỉ trả dự đoán thành công sau khi giao dịch lưu log hoàn tất.
"""

import logging
import os
from contextlib import closing, asynccontextmanager
from io import BytesIO


from fastapi import FastAPI, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from api import database as db
from api.schemas import PredictionRequest, PredictionResponse
from ml.src.predict import Predictor
from src.utils.storage import get_r2_client

logger = logging.getLogger("uvicorn.error")


def load_predictor() -> Predictor:
    if os.getenv("DEMO_MODE") == "1":
        from api.demo import demo_predictor
        return demo_predictor()
    model = db.ROOT / os.getenv("MODEL_PATH", "models/best_model.joblib")
    thresholds = db.ROOT / os.getenv("THRESHOLDS_PATH", "ml/configs/thresholds.json")
    if not thresholds.is_file():
        raise FileNotFoundError("Thiếu thresholds.json")
    if model.is_file():
        return Predictor.load(model, thresholds)

    # Dùng đúng object của dự án, không ghi thêm tệp vào models/.
    if not all(os.getenv(k) for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")):
        raise ValueError("Thiếu cấu hình tải mô hình R2.")
    with closing(get_r2_client()) as client:
        obj = client.get_object(
            Bucket=os.getenv("R2_BUCKET_NAME", "home-credit-data"),
            Key="models/best_model.joblib",
        )
        with closing(obj["Body"]) as body:
            return Predictor.load(BytesIO(body.read()), thresholds, source="r2")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    app.state.predictor = None
    try:
        app.state.engine = db.get_engine()
    except (ValueError, SQLAlchemyError, ImportError) as exc:
        logger.error("Kiểm tra DATABASE_URL và driver PostgreSQL (%s).", type(exc).__name__)
    try:
        app.state.predictor = load_predictor()
    except Exception as exc:
        # Lỗi giải tuần tự của thư viện ML có thể chứa dữ liệu nội bộ.
        logger.error("Kiểm tra model, ml.src.preprocess và thresholds.json (%s).",
                     type(exc).__name__)
    try:
        yield
    finally:
        if app.state.engine is not None:
            app.state.engine.dispose()


app = FastAPI(
    title="Home Credit Default Risk" + (" | DEMO" if os.getenv("DEMO_MODE") == "1" else ""),
    description=("**Mô phỏng** trên dữ liệu huấn luyện giả. Không sử dụng để ra quyết định tín dụng."
                 if os.getenv("DEMO_MODE") == "1" else "Tra cứu đặc trưng và phân tầng rủi ro."),
    lifespan=lifespan,
    swagger_ui_parameters={"validatorUrl": None},
)


def resources(request: Request):
    state = request.app.state
    if state.engine is None or state.predictor is None:
        raise HTTPException(503, "Chưa sẵn sàng kết nối PostgreSQL hoặc chạy mô hình.")
    return state.engine, state.predictor


@app.get("/health")
def health(request: Request):
    engine, _ = resources(request)
    try:
        with engine.connect() as conn:
            conn.execute(select(db.prediction_logs).limit(0))
            sample = conn.scalar(select(db.customer_features.c.features).limit(1))
            if sample is None:
                raise HTTPException(503, "Bảng tra cứu chưa có dữ liệu.")
    except SQLAlchemyError:
        raise HTTPException(503, "Không truy cập được các bảng PostgreSQL.") from None
    predictor = request.app.state.predictor
    if not set(predictor.model.feature_names_in_).issubset(sample):
        raise HTTPException(503, "Đặc trưng không khớp mô hình.")
    return {"status": "ok", "model_source": predictor.source}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    engine, predictor = resources(request)
    try:
        with engine.begin() as conn:
            features = db.lookup(conn, payload.SK_ID_CURR)
            if features is None:
                raise HTTPException(404, "Không tìm thấy SK_ID_CURR trong bảng tra cứu.")
            result = PredictionResponse(
                SK_ID_CURR=payload.SK_ID_CURR, **predictor.predict(features)
            )
            db.log_prediction(conn, result.model_dump(), predictor.t1, predictor.t2)
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(503, "Không thể tra cứu hoặc lưu dự đoán.") from None
    except Exception as exc:
        logger.error("Dữ liệu không tương thích mô hình (%s).", type(exc).__name__)
        raise HTTPException(500, "Không thể chấm điểm hồ sơ.") from None
    return result
