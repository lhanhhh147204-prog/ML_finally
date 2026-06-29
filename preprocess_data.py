import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

# Thư mục gốc và thư mục chứa dữ liệu sạch
DATA_DIR = r"c:\Users\lehoa\ML\dataset"
CLEAN_DIR = r"c:\Users\lehoa\ML\dataset_clean"

if not os.path.exists(CLEAN_DIR):
    os.makedirs(CLEAN_DIR)

# Cấu hình cho 6 bộ dữ liệu
# Format: Tên file -> (Cột Target, Hàm chuẩn hóa Target (nếu có), Các cột rác/bị rò rỉ cần bỏ)
datasets_config = {
    "Student_Performance_Math.csv": (
        "G3", 
        lambda y: np.where(y >= 10, 1, 0), # Quy chuẩn điểm >= 10 là Pass (1), < 10 là Fail (0)
        ["G1", "G2"] # Bỏ G1, G2 vì gây rò rỉ dữ liệu (data leakage) khi đoán điểm cuối kỳ
    ),
    "Predict_Students_Dropout.csv": (
        "Target",
        None, # Dùng LabelEncoder
        [] # Không bỏ cột nào
    ),
    "Educational_Process_Mining_xAPI.csv": (
        "Class",
        None,
        [] 
    ),
    "Higher_Education_Students_Performance.csv": (
        "GRADE",
        None,
        ["STUDENT ID"] # Bỏ cột định danh
    ),
    "Factors_Affecting_Campus_Placement.csv": (
        "status",
        None,
        []
    ),
    "Students_Adaptability_Level_Online.csv": (
        "Adaptivity Level",
        None,
        []
    )
}

print("=== BẮT ĐẦU TIỀN XỬ LÝ (PREPROCESSING) ===")

for filename, config in datasets_config.items():
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        print(f"[Cảnh báo] Không tìm thấy file {filename}, bỏ qua.")
        continue
    
    print(f"\nĐang xử lý: {filename}...")
    target_col, target_transform, drop_cols = config
    
    # Đọc dữ liệu
    df = pd.read_csv(filepath)
    
    # Bỏ các cột rác
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        
    # Tách X và Y
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    
    # Xử lý biến mục tiêu (Y)
    if target_transform:
        y = target_transform(y)
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Xử lý biến đầu vào (X)
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object', 'bool']).columns
    
    # Tạo Pipeline xử lý số: Điền missing values (trung bình) -> Chuẩn hóa (Scale)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])
    
    # Tạo Pipeline xử lý chữ: Điền missing values (xuất hiện nhiều nhất) -> Mã hóa One-Hot
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Gộp 2 luồng xử lý lại
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Áp dụng lên dữ liệu
    X_processed = preprocessor.fit_transform(X)
    
    # Lấy tên cột mới sau khi One-Hot Encoding
    try:
        cat_feature_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)
        feature_names = list(numeric_features) + list(cat_feature_names)
    except:
        feature_names = [f"Feature_{i}" for i in range(X_processed.shape[1])]
        
    # Đóng gói lại thành DataFrame sạch
    X_clean = pd.DataFrame(X_processed, columns=feature_names)
    y_clean = pd.DataFrame(y_encoded, columns=['Target_Cleaned'])
    
    # Gộp X và Y lại thành 1 file duy nhất cho gọn gàng
    df_clean = pd.concat([X_clean, y_clean], axis=1)
    
    # Lưu ra file CSV mới
    base_name = filename.replace('.csv', '')
    df_clean.to_csv(os.path.join(CLEAN_DIR, f"{base_name}_clean.csv"), index=False)
    
    print(f"-> Đã tiền xử lý xong! Dữ liệu được gộp lại thành 1 file duy nhất.")
    print(f"-> Kết quả lưu tại: dataset_clean/{base_name}_clean.csv")

print("\n=== HOÀN TẤT TOÀN BỘ BƯỚC TIỀN XỬ LÝ DỮ LIỆU ===")
