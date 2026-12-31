"""Hợp đồng JSON cho POST /predict.

- Nhận đúng một mã khách hàng, không cho gửi nhãn hoặc thay đặc trưng Gold.
- Giới hạn mã theo kiểu BIGINT trong PostgreSQL.
- Trả xác suất, nhóm rủi ro và hành động đề xuất cho cùng mã.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


CustomerId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1, examples=[100001])]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    SK_ID_CURR: CustomerId


class PredictionResponse(BaseModel):
    SK_ID_CURR: CustomerId
    probability: float = Field(ge=0, le=1, description="Xác suất TARGET = 1")
    risk_tier: Literal["LOW_RISK", "MEDIUM_RISK", "HIGH_RISK"]
    action: Literal["AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"]
    model_source: Literal["local", "r2", "demo"] = Field(
        description="demo = dữ liệu mô phỏng, chỉ kiểm tra phần mềm, không quyết định tín dụng."
    )
