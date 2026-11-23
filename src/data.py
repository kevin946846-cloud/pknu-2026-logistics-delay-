"""데이터 로드, 라벨 생성, 시간 기반 분할."""
import pandas as pd

from . import config


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=config.DATE_COLS)
    return df.sort_values("order_purchase_timestamp").reset_index(drop=True)


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    """배송 지연 라벨: 실제 고객 수령 '날짜'가 배송 예정일보다 늦으면 1.

    예정일은 날짜 단위(시각 없음)이므로 수령 시각을 날짜로 내림해서 비교한다.
    → 예정일 당일 23시 수령은 정시(0)로 처리.
    """
    df = df.copy()
    delivered_date = df["order_delivered_customer_date"].dt.normalize()
    df["is_late"] = (delivered_date > df["order_estimated_delivery_date"]).astype(int)
    df["delay_days"] = (delivered_date - df["order_estimated_delivery_date"]).dt.days
    return df


def time_split(df: pd.DataFrame):
    ts = df["order_purchase_timestamp"]
    train = df[ts < config.VALID_START]
    valid = df[(ts >= config.VALID_START) & (ts < config.TEST_START)]
    test = df[ts >= config.TEST_START]
    return train, valid, test


def data_quality_report(df: pd.DataFrame) -> dict:
    """제출 자료에 근거로 쓸 수 있는 데이터 품질 점검 결과."""
    handover_days = (
        df["order_delivered_carrier_date"] - df["order_approved_at"]
    ).dt.total_seconds() / 86400
    return {
        "n_rows": int(len(df)),
        "late_rate": float(df["is_late"].mean()),
        "late_rate_by_month": df.groupby(df["order_purchase_timestamp"].dt.month)["is_late"]
        .mean().round(4).to_dict(),
        "missing_product_categories": int(df["product_categories"].isna().sum()),
        "carrier_before_approval": int((handover_days < 0).sum()),
        "multi_seller_orders": int((df["seller_count"] > 1).sum()),
    }
