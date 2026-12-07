# 1. 코랩 환경에 Tesseract OCR 및 파이썬 패키지 설치
!apt-get -qq update && apt-get -qq install -y tesseract-ocr tesseract-ocr-kor && pip install -q pytesseract pillow

import os
import re
import numpy as np
import pandas as pd
from google.colab import files
from PIL import Image
import pytesseract
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score


TRAIN_CSV_PATH = "ml_training_screen_time.csv"

BASE_FEATURES = [
    "daily_avg_min",
    "total_usage_min",
    "screen_on_avg_min",
    "screen_off_avg_min",
    "youtube_min",
    "webtoon_min",
    "kakaotalk_min",
    "youtube_ratio",
    "kakaotalk_ratio",
]

EXTRA_FEATURES = [
    "webtoon_ratio",
    "non_youtube_min",
    "screen_on_share",
    "top_app_daily_min",
]

FEATURES = BASE_FEATURES + EXTRA_FEATURES


def classify_risk_level(daily_avg_min):
    """일평균 사용 시간(분) 기준 과사용 위험도 등급 산출 (<350 안정, 350~380 주의, >380 위험)"""
    if daily_avg_min < 350:
        return "안정"
    elif daily_avg_min <= 380:
        return "주의"
    else:
        return "위험"


def build_features(df):
    """기본 변수와 파생 변수를 생성해 모델 입력 피처 구성"""
    out = df.copy()
    for col in BASE_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    out["webtoon_ratio"] = np.where(
        out["total_usage_min"] > 0,
        (out["webtoon_min"] / out["total_usage_min"]) * 100.0,
        0.0,
    )
    out["non_youtube_min"] = out["total_usage_min"] - out["youtube_min"]
    total_screen = out["screen_on_avg_min"] + out["screen_off_avg_min"]
    out["screen_on_share"] = np.where(
        total_screen > 0,
        out["screen_on_avg_min"] / total_screen,
        0.0,
    )
    out["top_app_daily_min"] = (
        out[["youtube_min", "webtoon_min", "kakaotalk_min"]].max(axis=1) / 7.0
    )
    return out[FEATURES]


def load_dataset(csv_path=TRAIN_CSV_PATH):
    """전체 누적 데이터와 정답(next_week_*)이 있는 유효 학습 데이터를 반환"""
    required_cols = ["week_id"] + BASE_FEATURES + ["next_week_daily_avg_min", "next_week_risk_level"]
    if os.path.exists(csv_path):
        full_df = pd.read_csv(csv_path)
        for col in required_cols:
            if col not in full_df.columns:
                full_df[col] = np.nan
    else:
        full_df = pd.DataFrame(columns=required_cols)

    valid_df = full_df.dropna(subset=["next_week_daily_avg_min", "next_week_risk_level"]).copy()
    return full_df, valid_df


def train_best_models(valid_df):
    """교차 검증으로 회귀/분류 후보 모델을 평가하고 최고 성능 모델 학습"""
    X = build_features(valid_df)
    y_reg = pd.to_numeric(valid_df["next_week_daily_avg_min"], errors="coerce").astype(float)
    y_clf = valid_df["next_week_risk_level"].astype(str)

    reg_candidates = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }

    n_splits_reg = max(2, min(5, len(valid_df)))
    kf = KFold(n_splits=n_splits_reg, shuffle=True, random_state=42)

    best_reg_name = None
    best_reg_mae = float("inf")
    best_reg_model = None

    for name, model in reg_candidates.items():
        scores = -cross_val_score(model, X, y_reg, cv=kf, scoring="neg_mean_absolute_error")
        mean_mae = float(scores.mean())
        if mean_mae < best_reg_mae:
            best_reg_mae = mean_mae
            best_reg_name = name
            best_reg_model = model

    best_reg_model.fit(X, y_reg)

    clf_candidates = {
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "ExtraTreesClassifier": ExtraTreesClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
    }

    min_class_count = int(y_clf.value_counts().min())
    n_splits_clf = max(2, min(5, min_class_count))
    skf = StratifiedKFold(n_splits=n_splits_clf, shuffle=True, random_state=42)

    best_clf_name = None
    best_clf_acc = -1.0
    best_clf_model = None

    for name, model in clf_candidates.items():
        scores = cross_val_score(model, X, y_clf, cv=skf, scoring="accuracy")
        mean_acc = float(scores.mean())
        if mean_acc > best_clf_acc:
            best_clf_acc = mean_acc
            best_clf_name = name
            best_clf_model = model

    best_clf_model.fit(X, y_clf)

    metrics = {
        "reg_model": best_reg_name,
        "reg_mae": best_reg_mae,
        "clf_model": best_clf_name,
        "clf_acc": best_clf_acc,
        "train_samples": len(valid_df),
    }
    return best_reg_model, best_clf_model, metrics


def parse_duration_minutes(text, label_pattern):
    """텍스트에서 'X시간 Y분' 또는 'Y분'을 분 단위 정수로 추출"""
    match = re.search(rf"{label_pattern}\s*(?:(\d+)\s*시간)?\s*(?:(\d+)\s*분)?", text, re.IGNORECASE)
    if not match or (match.group(1) is None and match.group(2) is None):
        return None
    hours = int(match.group(1)) if match.group(1) else 0
    mins = int(match.group(2)) if match.group(2) else 0
    return hours * 60 + mins


def parse_week_number(text):
    """리포트 텍스트에서 주차 번호 추출"""
    match = re.search(r"\((\d+)\s*주차\)|(\d+)\s*주", text)
    if match:
        return int(match.group(1) or match.group(2))
    return None


def extract_structured_from_screenshots(image_paths, fallback_df):
    """업로드된 주간 리포트 스크린샷에서 OCR을 통해 정형화된 1주 레코드 생성"""
    extracted = {
        "daily_avg_min": None,
        "total_usage_min": None,
        "screen_on_avg_min": None,
        "screen_off_avg_min": None,
        "youtube_min": None,
        "webtoon_min": None,
        "kakaotalk_min": None,
    }
    detected_week = None

    for path in image_paths:
        img = Image.open(path).convert("RGB")
        ocr_text = pytesseract.image_to_string(img, lang="kor+eng", config="--psm 6")

        if detected_week is None:
            detected_week = parse_week_number(ocr_text)
        if extracted["daily_avg_min"] is None:
            extracted["daily_avg_min"] = parse_duration_minutes(ocr_text, r"하루\s*평균\s*사용시간")
        if extracted["total_usage_min"] is None:
            extracted["total_usage_min"] = parse_duration_minutes(
                ocr_text, r"총\s*실제\s*실행\s*시간|전체\s*사용\s*시간"
            )
        if extracted["screen_on_avg_min"] is None:
            extracted["screen_on_avg_min"] = parse_duration_minutes(ocr_text, r"화면\s*켜짐")
        if extracted["screen_off_avg_min"] is None:
            extracted["screen_off_avg_min"] = parse_duration_minutes(ocr_text, r"화면\s*꺼짐")
        if extracted["youtube_min"] is None:
            extracted["youtube_min"] = parse_duration_minutes(ocr_text, r"YouTube|Youtube|유튜브")
        if extracted["webtoon_min"] is None:
            extracted["webtoon_min"] = parse_duration_minutes(ocr_text, r"네이버\s*웹툰|웹툰")
        if extracted["kakaotalk_min"] is None:
            extracted["kakaotalk_min"] = parse_duration_minutes(ocr_text, r"카카오톡")

    for col in extracted:
        if extracted[col] is None:
            extracted[col] = round(float(fallback_df[col].mean()), 1)

    if extracted["total_usage_min"] <= 0:
        extracted["total_usage_min"] = round(float(extracted["daily_avg_min"]) * 7.0, 1)

    extracted["youtube_ratio"] = round(
        (float(extracted["youtube_min"]) / float(extracted["total_usage_min"])) * 100.0, 1
    )
    extracted["kakaotalk_ratio"] = round(
        (float(extracted["kakaotalk_min"]) / float(extracted["total_usage_min"])) * 100.0, 1
    )

    record = {"week_num": detected_week, **extracted}
    return pd.DataFrame([record])


def append_and_retrain(full_df, new_row_df, csv_path=TRAIN_CSV_PATH):
    """새 주간 데이터를 CSV에 누적하고, 직전 주차 정답 연결 후 모델 재학습"""
    updated_df = full_df.copy()
    new_daily = float(new_row_df["daily_avg_min"].iloc[0])
    new_risk = classify_risk_level(new_daily)

    if len(updated_df) > 0 and pd.isna(updated_df.loc[updated_df.index[-1], "next_week_daily_avg_min"]):
        last_idx = updated_df.index[-1]
        updated_df.loc[last_idx, "next_week_daily_avg_min"] = new_daily
        updated_df.loc[last_idx, "next_week_risk_level"] = new_risk
        print(
            f"[정답 연결] {updated_df.loc[last_idx, 'week_id']}의 다음 주 정답을 "
            f"{new_daily:.0f}분 ({new_risk})으로 반영했습니다."
        )

    week_num = new_row_df["week_num"].iloc[0]
    week_id = f"week_{int(week_num)}" if pd.notna(week_num) else f"week_{len(updated_df) + 1:02d}"

    new_entry = {col: np.nan for col in updated_df.columns}
    new_entry["week_id"] = week_id
    for col in BASE_FEATURES:
        new_entry[col] = float(new_row_df[col].iloc[0])
    new_entry["next_week_daily_avg_min"] = np.nan
    new_entry["next_week_risk_level"] = np.nan

    updated_df = pd.concat([updated_df, pd.DataFrame([new_entry])], ignore_index=True)
    updated_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[누적 저장] '{csv_path}'에 저장 완료 (총 {len(updated_df)}주 기록)")

    _, valid_df = load_dataset(csv_path)
    reg_model, clf_model, metrics = train_best_models(valid_df)
    print(
        f"[재학습 완료] 유효 학습 {metrics['train_samples']}건 | "
        f"회귀: {metrics['reg_model']} (MAE {metrics['reg_mae']:.2f}분) | "
        f"분류: {metrics['clf_model']} (정확도 {metrics['clf_acc'] * 100:.1f}%)"
    )
    return updated_df, reg_model, clf_model


def recommend_timer(structured_row, pred_minutes, pred_risk):
    """예측 위험도와 상위 1·2위 사용 앱 기준으로 맞춤형 앱 타이머 추천"""
    app_daily = {
        "YouTube": float(structured_row["youtube_min"].iloc[0]) / 7.0,
        "네이버 웹툰": float(structured_row["webtoon_min"].iloc[0]) / 7.0,
        "카카오톡": float(structured_row["kakaotalk_min"].iloc[0]) / 7.0,
    }
    ranked_apps = sorted(app_daily.items(), key=lambda item: item[1], reverse=True)

    top1_app, top1_daily_min = ranked_apps[0]
    top2_app, top2_daily_min = ranked_apps[1]

    print("-" * 55)
    print("[맞춤형 앱 타이머 추천]")
    print(f"- 다음 주 예상 하루 평균 사용 시간: {int(pred_minutes // 60)}시간 {int(pred_minutes % 60)}분 ({pred_minutes:.1f}분)")
    print(f"- 다음 주 예상 과사용 위험도: [{pred_risk}]")
    print(f"- 1위 집중 사용 앱: {top1_app} (일평균 약 {top1_daily_min:.0f}분)")
    print(f"- 2위 집중 사용 앱: {top2_app} (일평균 약 {top2_daily_min:.0f}분)")

    if pred_risk == "위험":
        top1_limit = max(10, int(round((top1_daily_min * 0.70) / 10.0) * 10))
        top2_limit = max(10, int(round((top2_daily_min * 0.85) / 10.0) * 10))
        print(f"- 1위 앱 권장 타이머: '{top1_app}' 하루 [{top1_limit}분] 제한 (약 30% 감축)")
        print(f"- 2위 앱 권장 타이머: '{top2_app}' 하루 [{top2_limit}분] 제한 (약 15% 감축)")
    elif pred_risk == "주의":
        top1_limit = max(10, int(round((top1_daily_min * 0.85) / 10.0) * 10))
        top2_limit = max(10, int(round((top2_daily_min * 0.90) / 10.0) * 10))
        print(f"- 1위 앱 권장 타이머: '{top1_app}' 하루 [{top1_limit}분] 제한 (약 15% 감축)")
        print(f"- 2위 앱 권장 타이머: '{top2_app}' 하루 [{top2_limit}분] 제한 (약 10% 감축)")
    else:
        print(f"- 권장 타이머: '{top1_app}', '{top2_app}' 현재 사용 패턴 유지 및 취침 전 1시간 사용 자제 권장")
    print("-" * 55)


# --- 실행 파이프라인 ---
full_df, valid_df = load_dataset(TRAIN_CSV_PATH)
reg_model, clf_model, metrics = train_best_models(valid_df)
print(
    f"[초기 학습 완료] 유효 학습 {metrics['train_samples']}건 | "
    f"회귀: {metrics['reg_model']} (MAE {metrics['reg_mae']:.2f}분) | "
    f"분류: {metrics['clf_model']} (정확도 {metrics['clf_acc'] * 100:.1f}%)"
)

print("\n주간 리포트 스크린샷을 업로드하세요.")
uploaded = files.upload()
image_paths = list(uploaded.keys())

new_structured_df = extract_structured_from_screenshots(image_paths, valid_df)
print("\n[추출 및 정형화된 주간 데이터]")
print(new_structured_df.T.rename(columns={0: "값"}))

full_df, reg_model, clf_model = append_and_retrain(full_df, new_structured_df, TRAIN_CSV_PATH)

input_features = build_features(new_structured_df)
pred_minutes = float(reg_model.predict(input_features)[0])
pred_risk = str(clf_model.predict(input_features)[0])

recommend_timer(new_structured_df, pred_minutes, pred_risk)