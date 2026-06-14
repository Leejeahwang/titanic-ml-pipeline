# Titanic Machine Learning Pipeline & Feature Engineering

본 저장소는 타이타닉 데이터셋을 활용하여 머신러닝 성능 향상을 위한 특성 공학(Feature Engineering) 파이프라인을 설계하고, 전처리 및 변수 선택 전략에 따른 성능 차이를 비교·분석한 연구 과제물입니다.

- **학번/이름:** 2143377 이재황

---

## 1. 프로젝트 구조 (File Structure)

```text
├── titanic_ml_pipeline.py  # 특성 공학 파이프라인 및 모델 학습 메인 스크립트
├── requirements.txt         # 필수 라이브러리 목록
├── report.pdf               # 최종 PDF 보고서 (차트 및 성능 비교 표 수록)
├── report.html              # 보고서 컴파일용 중간 HTML 파일
├── .gitignore               # 불필요한 캐시 파일 배제 설정
└── outputs/                 # 자동 생성된 시각화 이미지 7종
    ├── eda_missing_ratio.png
    ├── eda_target_distribution.png
    ├── eda_distributions.png
    ├── eda_boxplot_age_class.png
    ├── eda_correlation_heatmap.png
    ├── feature_importance.png
    └── shap_summary.png
```

---

## 2. 주요 수행 내용

1. **자동 EDA 및 시각화**: 결측치 현황, 타겟 변수 불균형, 데이터 분포(Histogram, Boxplot), 상관관계 Heatmap을 분석하여 `outputs/` 폴더에 자동으로 저장함.
2. **특성 공학 및 파생 변수**: 동반 가족 수(`family_size`), 나이대별 구분(`age_group`), 인당 운임(`fare_per_person`) 파생 변수를 설계함.
3. **다양한 전처리 조합 비교 (STEP 03)**:
   - **Base**: 결측치 행 제거, 스케일링 없음, 원핫 더미 코딩
   - **Exp-1**: 평균 대체 + 원핫 인코딩 + StandardScaler + passthrough
   - **Exp-2**: 중앙값 대체 + 순서형 인코딩 + MinMaxScaler + SelectKBest (k=5)
   - **Exp-3**: 최빈값 대체 + 원핫 인코딩 + RobustScaler + SelectKBest (k=5)
4. **변수 선택(Feature Selection)**: `SelectKBest(f_classif)` 적용 전/후 모델 성능 편차를 실증 분석함.
5. **모델 비교 및 평가지표**: Logistic Regression, Random Forest, XGBoost, LightGBM 모델의 5대 분류 평가지표(Accuracy, Precision, Recall, F1-Score, ROC-AUC)를 공통의 클린 테스트셋에서 공정하게 평가함.
6. **가산점 획득 설계**: `Pipeline` 및 `ColumnTransformer` 활용, `GridSearchCV` 최적 튜닝, Random Forest 변수 중요도 및 **SHAP 분석 시각화** 구현함.

---

## 3. 실행 방법 (How to Run)

필수 패키지 설치:
```bash
pip install -r requirements.txt
```

파이프라인 실행 및 결과물 생성:
```bash
python titanic_ml_pipeline.py
```

PDF 보고서 생성:
```bash
python convert_to_pdf.py
```

---

## 4. 최종 모델 비교 성능 요약 (공통 클린 테스트 세트 기준)

| Experiment | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Base** | LogisticRegression | 0.830986 | 0.803571 | 0.775862 | 0.789474 | 0.882594 |
| **Base** | RandomForest | 0.823944 | 0.811321 | 0.741379 | 0.774775 | 0.887828 |
| **Exp-1** | LightGBM (최적) | **0.830986** | **0.793103** | **0.793103** | **0.793103** | **0.891626** |
| **Exp-3** | RandomForest | 0.823944 | 0.789474 | 0.775862 | 0.782609 | 0.864635 |
