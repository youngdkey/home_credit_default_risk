"""Hợp đồng JSON cho dự đoán chuẩn, giải thích SHAP, mô phỏng What-if và hồ sơ mới.

- Giữ nguyên PredictionRequest / PredictionResponse cho POST /predict.
- Ràng buộc chặt kiểu dữ liệu (chặn boolean, NaN/Inf, chuỗi sai kiểu) và phạm vi hợp lệ
  theo miền giá trị thực tế của dữ liệu Home Credit Gold.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, model_validator


def _reject_bool_and_non_numeric(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Không chấp nhận kiểu boolean cho trường số.")
    if not isinstance(value, (int, float)):
        raise ValueError("Giá trị phải là kiểu số (int hoặc float).")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("Giá trị số không được là NaN hoặc vô cực.")
    return num


def _reject_bool_and_require_whole_int(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("Không chấp nhận kiểu boolean cho trường số nguyên.")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError("Giá trị phải là số nguyên hợp lệ.")


def _validate_days_employed(value: float | None) -> float | None:
    if value is None:
        return None
    if abs(value - 365243.0) < 1e-6:
        return 365243.0
    if not (-18_263.0 <= value <= 0.0):
        raise ValueError(
            "DAYS_EMPLOYED phải nằm trong [-18263, 0] (0 đến 50 năm làm việc) hoặc bằng 365243 (chưa có việc làm / nghỉ hưu)."
        )
    return value


StrictFloat = Annotated[float, BeforeValidator(_reject_bool_and_non_numeric)]
StrictInt = Annotated[int, BeforeValidator(_reject_bool_and_require_whole_int)]
StrictBinaryFlag = Annotated[int, BeforeValidator(_reject_bool_and_require_whole_int), Field(ge=0, le=1)]
StrictDaysEmployed = Annotated[StrictFloat, AfterValidator(_validate_days_employed)]

CustomerId = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1, examples=[100001])]
RiskTier = Literal["LOW_RISK", "MEDIUM_RISK", "HIGH_RISK"]
RiskAction = Literal["AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"]

ContractType = Literal["Cash loans", "Revolving loans"]
GenderType = Literal["F", "M"]
IncomeType = Literal[
    "Businessman",
    "Commercial associate",
    "Maternity leave",
    "Pensioner",
    "State servant",
    "Student",
    "Unemployed",
    "Working",
]
EducationType = Literal[
    "Academic degree",
    "Higher education",
    "Incomplete higher",
    "Lower secondary",
    "Secondary / secondary special",
]
FamilyStatusType = Literal[
    "Civil marriage",
    "Married",
    "Separated",
    "Single / not married",
    "Widow",
]
HousingType = Literal[
    "Co-op apartment",
    "House / apartment",
    "Municipal apartment",
    "Office apartment",
    "Rented apartment",
    "With parents",
]

# Ràng buộc theo logic nghiệp vụ cho vay tiêu dùng thực tế (tách khỏi các outlier lỗi dữ liệu gốc).
IncomeAmount = Annotated[StrictFloat, Field(ge=24_000.0, le=10_000_000.0)]
CreditAmount = Annotated[StrictFloat, Field(ge=20_000.0, le=5_000_000.0)]
AnnuityAmount = Annotated[StrictFloat, Field(ge=1_500.0, le=300_000.0)]
GoodsAmount = Annotated[StrictFloat, Field(ge=20_000.0, le=5_000_000.0)]
ChildrenCount = Annotated[StrictInt, Field(ge=0, le=10)]
FamilyMembersCount = Annotated[StrictInt, Field(ge=1, le=12)]
BirthDays = Annotated[StrictInt, Field(ge=-25_568, le=-6_570)]  # Chuẩn độ tuổi vay tiêu dùng: 18 đến 70 tuổi
ExtScore = Annotated[StrictFloat, Field(ge=0.0, le=1.0)]
DebtSumAmount = Annotated[StrictFloat, Field(ge=0.0, le=50_000_000.0)]
LateRatio = Annotated[StrictFloat, Field(ge=0.0, le=1.0)]
ManualRateCap = Annotated[StrictFloat, Field(ge=0.05, le=0.35)]


def _check_financial_and_age_consistency(
    *,
    amt_credit: float | None,
    amt_annuity: float | None,
    amt_goods_price: float | None = None,
    days_birth: float | None,
    days_employed: float | None,
    cnt_children: int | None = None,
    cnt_fam_members: int | None = None,
) -> None:
    if amt_credit is not None and amt_annuity is not None:
        if amt_annuity > amt_credit:
            raise ValueError("Tiền trả góp định kỳ (AMT_ANNUITY) không thể lớn hơn tổng khoản vay (AMT_CREDIT).")
        if amt_annuity * 3.0 > amt_credit:
            raise ValueError("Khoản vay trả góp phải tối thiểu 3 kỳ (AMT_CREDIT >= 3 × AMT_ANNUITY).")
    if amt_credit is not None and amt_goods_price is not None:
        if not (0.5 * amt_credit <= amt_goods_price <= 2.0 * amt_credit):
            raise ValueError("Giá trị hàng hóa/tài sản (AMT_GOODS_PRICE) phải nằm trong 0.5x – 2.0x khoản vay.")
    if cnt_children is not None and cnt_fam_members is not None and cnt_fam_members < cnt_children + 1:
        raise ValueError("Tổng số nhân khẩu (CNT_FAM_MEMBERS) phải >= số con + 1.")
    if (
        days_birth is not None
        and days_employed is not None
        and abs(days_employed - 365243.0) > 1e-6
        and abs(days_employed) > abs(days_birth) - 15 * 365
    ):
        raise ValueError("Thâm niên làm việc không hợp lệ so với độ tuổi lao động (tối thiểu từ 15 tuổi).")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    SK_ID_CURR: CustomerId


class PredictionResponse(BaseModel):
    SK_ID_CURR: CustomerId
    probability: float = Field(ge=0, le=1, description="Xác suất TARGET = 1")
    risk_tier: RiskTier
    action: RiskAction
    model_source: Literal["local", "r2", "demo"] = Field(
        description="demo = dữ liệu mô phỏng, chỉ kiểm tra phần mềm, không quyết định tín dụng."
    )


class ShapDriver(BaseModel):
    feature: str
    label: str
    display_value: str
    shap_log_odds: float
    impact_pct_pts: float


class DetailedPredictionResponse(BaseModel):
    SK_ID_CURR: CustomerId | None = None
    probability: float = Field(ge=0, le=1)
    base_probability: float = Field(ge=0, le=1)
    risk_tier: RiskTier
    action: RiskAction
    t1: float = Field(ge=0, le=1)
    t2: float = Field(ge=0, le=1)
    model_source: Literal["local", "r2", "demo"]
    member_probabilities: dict[str, float] = Field(default_factory=dict)
    top_risk_up: list[ShapDriver] = Field(default_factory=list)
    top_risk_down: list[ShapDriver] = Field(default_factory=list)
    key_inputs: dict[str, Any] = Field(default_factory=dict)


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    SK_ID_CURR: CustomerId
    max_manual_rate: ManualRateCap | None = None


class WhatIfOverrides(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    AMT_INCOME_TOTAL: IncomeAmount | None = None
    AMT_CREDIT: CreditAmount | None = None
    AMT_ANNUITY: AnnuityAmount | None = None
    AMT_GOODS_PRICE: GoodsAmount | None = None
    CNT_FAM_MEMBERS: FamilyMembersCount | None = None
    DAYS_BIRTH: BirthDays | None = None
    DAYS_EMPLOYED: StrictDaysEmployed | None = None
    EXT_SOURCE_1: ExtScore | None = None
    EXT_SOURCE_2: ExtScore | None = None
    EXT_SOURCE_3: ExtScore | None = None
    BUR_AMT_DEBT_SUM: DebtSumAmount | None = None
    INS_LATE_PERIOD_RATIO: LateRatio | None = None

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "WhatIfOverrides":
        _check_financial_and_age_consistency(
            amt_credit=self.AMT_CREDIT,
            amt_annuity=self.AMT_ANNUITY,
            amt_goods_price=self.AMT_GOODS_PRICE,
            days_birth=self.DAYS_BIRTH,
            days_employed=self.DAYS_EMPLOYED,
        )
        return self


class WhatIfRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    SK_ID_CURR: CustomerId
    overrides: WhatIfOverrides
    max_manual_rate: ManualRateCap | None = None


class WhatIfResponse(BaseModel):
    SK_ID_CURR: CustomerId
    before: DetailedPredictionResponse
    after: DetailedPredictionResponse
    delta_probability: float
    delta_pct_pts: float
    tier_changed: bool
    action_changed: bool


class ManualApplicantInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    NAME_CONTRACT_TYPE: ContractType = "Cash loans"
    CODE_GENDER: GenderType = "F"
    NAME_INCOME_TYPE: IncomeType = "Working"
    NAME_EDUCATION_TYPE: EducationType = "Secondary / secondary special"
    NAME_FAMILY_STATUS: FamilyStatusType = "Married"
    NAME_HOUSING_TYPE: HousingType = "House / apartment"
    FLAG_OWN_CAR: StrictBinaryFlag = 0
    FLAG_OWN_REALTY: StrictBinaryFlag = 1
    CNT_CHILDREN: ChildrenCount = 0
    CNT_FAM_MEMBERS: FamilyMembersCount = 2
    AMT_INCOME_TOTAL: IncomeAmount = Field(examples=[180000.0])
    AMT_CREDIT: CreditAmount = Field(examples=[450000.0])
    AMT_ANNUITY: AnnuityAmount = Field(examples=[25000.0])
    AMT_GOODS_PRICE: GoodsAmount | None = None
    DAYS_BIRTH: BirthDays = -12000
    DAYS_EMPLOYED: StrictDaysEmployed | None = -1500.0
    EXT_SOURCE_1: ExtScore | None = None
    EXT_SOURCE_2: ExtScore | None = None
    EXT_SOURCE_3: ExtScore | None = None
    BUR_AMT_DEBT_SUM: DebtSumAmount | None = None
    INS_LATE_PERIOD_RATIO: LateRatio | None = None

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "ManualApplicantInput":
        _check_financial_and_age_consistency(
            amt_credit=self.AMT_CREDIT,
            amt_annuity=self.AMT_ANNUITY,
            amt_goods_price=self.AMT_GOODS_PRICE,
            days_birth=self.DAYS_BIRTH,
            days_employed=self.DAYS_EMPLOYED,
            cnt_children=self.CNT_CHILDREN,
            cnt_fam_members=self.CNT_FAM_MEMBERS,
        )
        return self


class ManualApplicantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    applicant: ManualApplicantInput
    max_manual_rate: ManualRateCap | None = None
