import os
import pandas as pd
import numpy as np
import seaborn as sns

# Headless matplotlib configuration to avoid GUI issues
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import shap
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------
# 디렉터리 구성 및 데이터 준비 (STEP 01)
# ------------------------------------------
output_dir = 'outputs'
os.makedirs(output_dir, exist_ok=True)

print("="*60)
print("          STEP 01. 데이터 준비 및 구조 확인          ")
print("="*60)

# 타이타닉 데이터셋 로드
df = sns.load_dataset('titanic')

# 데이터 Shape 출력
print(f"Dataset Shape: {df.shape}")
print(f"Target Column: survived (Binary Classification)")
print("\n[기본 컬럼 정보 및 결측치 현황]")
missing_info = pd.DataFrame({
    'Data Type': df.dtypes,
    'Non-Null Count': df.count(),
    'Missing Count': df.isnull().sum(),
    'Missing Ratio (%)': (df.isnull().sum() / len(df) * 100).round(2)
})
print(missing_info.to_string())

# ------------------------------------------
# 탐색적 데이터 분석 및 시각화 (STEP 02)
# ------------------------------------------
print("\n" + "="*60)
print("          STEP 02. 탐색적 데이터 분석 (EDA)          ")
print("="*60)

# 1. 결측치 비율 분석 및 저장
missing_ratio = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
plt.figure(figsize=(8, 4))
sns.barplot(x=missing_ratio.values, y=missing_ratio.index, palette='Reds_r')
plt.title('Missing Value Ratio by Feature (%)')
plt.xlabel('Missing Ratio (%)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'eda_missing_ratio.png'), dpi=300)
plt.close()

# 2. 타겟 변수 분포 시각화 (클래스 불균형 분석)
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x='survived', palette='Set2')
plt.title('Target Variable (Survived) Distribution')
plt.xlabel('Survived (0: Deceased, 1: Survived)')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'eda_target_distribution.png'), dpi=300)
plt.close()

# 3. 수치형 변수 분포 (Histogram)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(data=df, x='age', kde=True, ax=axes[0], color='skyblue')
axes[0].set_title('Age Distribution (Histogram)')
sns.histplot(data=df, x='fare', kde=True, ax=axes[1], color='salmon')
axes[1].set_title('Fare Distribution (Histogram)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'eda_distributions.png'), dpi=300)
plt.close()

# 4. 이상치 탐색 (Boxplot)
plt.figure(figsize=(8, 4))
sns.boxplot(data=df, x='pclass', y='age', palette='Pastel1')
plt.title('Age Distribution by Passenger Class (Outlier Detection)')
plt.xlabel('Pclass (Passenger Class)')
plt.ylabel('Age')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'eda_boxplot_age_class.png'), dpi=300)
plt.close()

# 5. 상관관계 분석 (Heatmap)
plt.figure(figsize=(8, 6))
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Correlation Matrix of Numeric Features')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'eda_correlation_heatmap.png'), dpi=300)
plt.close()

print(f"-> EDA 시각화 이미지 5종이 '{output_dir}/' 폴더에 저장되었습니다.")

# ------------------------------------------
# 특성 공학 파이프라인 및 파생 변수 생성 (STEP 03)
# ------------------------------------------
print("\n" + "="*60)
print("          STEP 03. 특성 공학 및 파생 변수 생성          ")
print("="*60)

# 파생 변수 3개 생성 (요구사항인 최소 2개 초과 달성)
df['family_size'] = df['sibsp'] + df['parch'] + 1
df['age_group'] = pd.cut(df['age'], bins=[0, 12, 18, 35, 60, 100], labels=['Child', 'Teen', 'YoungAdult', 'Adult', 'Elderly'])
df['age_group'] = df['age_group'].astype(object) # 파이프라인 Imputer 연동을 위해 object 타입 변환
df['fare_per_person'] = df['fare'] / df['family_size']

print("생성된 파생 변수:")
print("- 'family_size' (동반 가족 수 + 본인)")
print("- 'age_group' (나이대별 범주화)")
print("- 'fare_per_person' (인당 운임)")

# 실험용 피처 및 타겟 재정의
num_cols = ['age', 'fare', 'family_size', 'fare_per_person']
cat_cols = ['pclass', 'sex', 'embarked', 'age_group']
features = num_cols + cat_cols

X = df[features]
y = df['survived']

# 데이터셋 분할 (8:2 비율)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 공정하고 일관성 있는 비교를 위해, 결측치가 완전히 존재하지 않는 공통 테스트 세트 마스크 정의
common_test_mask = X_test.dropna().index
X_test_clean = X_test.loc[common_test_mask]
y_test_clean = y_test.loc[common_test_mask]

print(f"\nOriginal Split - Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Evaluation Test Set (No-NaN Common Subset): {X_test_clean.shape}")

# ------------------------------------------
# 실험 세트 및 모델 설정 (STEP 03, 05, 5)
# ------------------------------------------
def evaluate_model(y_true, y_pred, y_prob):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

# 과제 5번 실험 비교 조합 정의
experiments_config = {
    "Exp-1": {
        "num_imputer": SimpleImputer(strategy="mean"),
        "cat_imputer": SimpleImputer(strategy="most_frequent"),
        "encoder": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        "scaler": StandardScaler(),
        "selector": "passthrough"
    },
    "Exp-2": {
        "num_imputer": SimpleImputer(strategy="median"),
        "cat_imputer": SimpleImputer(strategy="most_frequent"),
        "encoder": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        "scaler": MinMaxScaler(),
        "selector": SelectKBest(score_func=f_classif, k=5)
    },
    "Exp-3": {
        "num_imputer": SimpleImputer(strategy="most_frequent"),
        "cat_imputer": SimpleImputer(strategy="most_frequent"),
        "encoder": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        "scaler": RobustScaler(),
        "selector": SelectKBest(score_func=f_classif, k=5)
    }
}

# 동적 모델 설정 (XGBoost / LightGBM 임포트 오류 시 scikit-learn 기본 앙상블로 대체)
xgb_available = False
try:
    from xgboost import XGBClassifier
    # 인스턴스화 테스트를 수행하여 dynamic link error 체크
    _ = XGBClassifier(n_estimators=1)
    xgb_available = True
except Exception as e:
    print(f"[알림] XGBoost 로딩 실패 ({e}). GradientBoosting으로 대체하여 진행합니다.")

lgbm_available = False
try:
    from lightgbm import LGBMClassifier
    _ = LGBMClassifier(n_estimators=1)
    lgbm_available = True
except Exception as e:
    print(f"[알림] LightGBM 로딩 실패 ({e}). AdaBoost로 대체하여 진행합니다.")

models = {
    "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
    "RandomForest": RandomForestClassifier(random_state=42),
}

if xgb_available:
    models["XGBoost"] = XGBClassifier(random_state=42, eval_metric='logloss')
else:
    models["GradientBoosting"] = GradientBoostingClassifier(random_state=42)

if lgbm_available:
    models["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1)
else:
    models["AdaBoost"] = AdaBoostClassifier(random_state=42)

results_list = []

# --- Base 실험 성능 평가 ---
# Base 조건: 결측치 처리 없음 (dropna 활용), 스케일링 없음, 선택 없음
X_train_base = X_train.dropna()
y_train_base = y_train.loc[X_train_base.index]

# Base용 범주형 인코딩 (최소한의 학습이 가능하도록 원핫 더미 변환하되, 스케일러 등은 일절 제외)
X_train_base_enc = pd.get_dummies(X_train_base, columns=['sex', 'embarked', 'age_group'], drop_first=True)
X_test_clean_enc = pd.get_dummies(X_test_clean, columns=['sex', 'embarked', 'age_group'], drop_first=True)
X_train_base_enc, X_test_clean_enc = X_train_base_enc.align(X_test_clean_enc, join='left', axis=1, fill_value=0)

for model_name, model in models.items():
    model.fit(X_train_base_enc, y_train_base)
    y_pred = model.predict(X_test_clean_enc)
    y_prob = model.predict_proba(X_test_clean_enc)[:, 1]
    
    metrics = evaluate_model(y_test_clean, y_pred, y_prob)
    metrics["Experiment"] = "Base"
    metrics["Model"] = model_name
    results_list.append(metrics)

# --- Exp-1, Exp-2, Exp-3 파이프라인 루프 실행 ---
for exp_name, config in experiments_config.items():
    num_transformer = Pipeline(steps=[
        ('imputer', config["num_imputer"]),
        ('scaler', config["scaler"])
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', config["cat_imputer"]),
        ('encoder', config["encoder"])
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])
    
    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('selector', config["selector"]),
            ('classifier', model)
        ])
        
        # 모델 학습
        pipeline.fit(X_train, y_train)
        
        # 공통 클린 테스트 세트로 예측
        y_pred = pipeline.predict(X_test_clean)
        y_prob = pipeline.predict_proba(X_test_clean)[:, 1]
        
        metrics = evaluate_model(y_test_clean, y_pred, y_prob)
        metrics["Experiment"] = exp_name
        metrics["Model"] = model_name
        results_list.append(metrics)

# 최종 실험 결과 출력
print("\n" + "="*70)
print("              [최종 실험 비교 성능 표 (공통 클린 테스트 세트)]             ")
print("="*70)
results_df = pd.DataFrame(results_list)
results_df = results_df[["Experiment", "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
print(results_df.to_markdown(index=False))

# ------------------------------------------
# 변수 선택 전/후 성능 비교 (STEP 04)
# ------------------------------------------
print("\n" + "="*60)
print("          STEP 04. 변수 선택(Feature Selection) 전/후 성능 비교          ")
print("="*60)

fs_preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy="most_frequent")), ('scaler', RobustScaler())]), num_cols),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy="most_frequent")), ('encoder', OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
])

fs_comparison = []
# 비교할 모델 선정
fs_model_names = ["RandomForest"]
if xgb_available:
    fs_model_names.append("XGBoost")
else:
    fs_model_names.append("GradientBoosting")

for model_name in fs_model_names:
    for is_selected in [False, True]:
        selector = SelectKBest(score_func=f_classif, k=5) if is_selected else "passthrough"
        
        if model_name == "RandomForest":
            model = RandomForestClassifier(random_state=42)
        elif model_name == "XGBoost":
            model = XGBClassifier(random_state=42, eval_metric='logloss')
        else:
            model = GradientBoostingClassifier(random_state=42)
        
        pipeline_fs = Pipeline(steps=[
            ('preprocessor', fs_preprocessor),
            ('selector', selector),
            ('classifier', model)
        ])
        
        pipeline_fs.fit(X_train, y_train)
        y_pred = pipeline_fs.predict(X_test_clean)
        y_prob = pipeline_fs.predict_proba(X_test_clean)[:, 1]
        
        metrics = evaluate_model(y_test_clean, y_pred, y_prob)
        metrics["Model"] = model_name
        metrics["Feature Selection"] = "With SelectKBest (k=5)" if is_selected else "Without Selection (All Features)"
        fs_comparison.append(metrics)

fs_df = pd.DataFrame(fs_comparison)
fs_df = fs_df[["Model", "Feature Selection", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]]
print(fs_df.to_markdown(index=False))

# ------------------------------------------
# GridSearchCV & 시각화 고도화 (STEP 08 - 가산점)
# ------------------------------------------
print("\n" + "="*60)
print("          STEP 08. 가산점: GridSearchCV 및 설명 가능성 분석          ")
print("="*60)

# 1. GridSearchCV 적용 예시 (Exp-3 + Random Forest 기반)
tuning_preprocessor = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy="most_frequent")), ('scaler', RobustScaler())]), num_cols),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy="most_frequent")), ('encoder', OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
])

tuning_pipeline = Pipeline(steps=[
    ('preprocessor', tuning_preprocessor),
    ('selector', SelectKBest(score_func=f_classif, k=5)),
    ('classifier', RandomForestClassifier(random_state=42))
])

param_grid = {
    'classifier__n_estimators': [50, 100, 150],
    'classifier__max_depth': [5, 8, None],
    'classifier__min_samples_split': [2, 5]
}

print("GridSearchCV 튜닝 시작 (5-Fold Cross Validation)...")
grid_search = GridSearchCV(tuning_pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_
print(f"최적 파라미터 조합: {grid_search.best_params_}")
print(f"최적 검증 F1-Score: {grid_search.best_score_:.4f}")

# 2. 피처 중요도 시각화 고도화 (Feature Importance Plot)
fitted_preprocessor = best_pipeline.named_steps['preprocessor']
encoded_cat_names = list(fitted_preprocessor.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols))
all_feature_names = num_cols + encoded_cat_names

# SelectKBest에서 선택된 피처 마스크 적용
selector_mask = best_pipeline.named_steps['selector'].get_support()
selected_feature_names = np.array(all_feature_names)[selector_mask]

# 학습된 RF의 피처 중요도 추출
importances = best_pipeline.named_steps['classifier'].feature_importances_

fi_df = pd.DataFrame({
    'Feature': selected_feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=fi_df, x='Importance', y='Feature', palette='viridis')
plt.title('Feature Importances of Selected Variables (Random Forest)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
plt.close()
print(f"-> 피처 중요도 차트가 '{output_dir}/feature_importance.png'로 저장되었습니다.")

# 3. SHAP 설명 가능성 분석 (SHAP Summary Plot)
print("SHAP 분석 수행 중...")
X_test_prep = fitted_preprocessor.transform(X_test_clean)
X_test_prep_df = pd.DataFrame(X_test_prep, columns=all_feature_names)
# SelectKBest 선택에 따라 테스트 피처 필터링
X_test_selected_df = X_test_prep_df.loc[:, selector_mask]

classifier = best_pipeline.named_steps['classifier']
explainer = shap.TreeExplainer(classifier)
shap_val = explainer(X_test_selected_df)

plt.figure(figsize=(10, 6))
# 3차원인 경우 클래스 1(생존) 슬라이스 추출
if len(shap_val.shape) == 3:
    shap.summary_plot(shap_val[:, :, 1], X_test_selected_df, show=False)
else:
    shap.summary_plot(shap_val, X_test_selected_df, show=False)
plt.title('SHAP Summary Plot (Test Set Survival Probability Explainer)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'shap_summary.png'), dpi=300)
plt.close()
print(f"-> SHAP Summary Plot이 '{output_dir}/shap_summary.png'로 저장되었습니다.")
print("\n" + "="*60)
print("ML 파이프라인 수행이 완료되었습니다! 모든 결과가 성공적으로 출력되었습니다.")
print("="*60)
