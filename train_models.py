import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import warnings
warnings.filterwarnings('ignore')

CLEAN_DIR = r"c:\Users\lehoa\ML\dataset_clean"
RESULTS_DIR = r"c:\Users\lehoa\ML\results"

if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# Khai báo 6 mô hình AI chuẩn xác như trong thiết kế hệ thống
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(n_jobs=-1),
    "Gradient Boosting (XGBoost)": GradientBoostingClassifier(random_state=42)
}

clean_files = [f for f in os.listdir(CLEAN_DIR) if f.endswith("_clean.csv")]

print("=== HỆ THỐNG HUẤN LUYỆN 6 MÔ HÌNH AI ===")

for file in clean_files:
    dataset_name = file.replace("_clean.csv", "")
    dataset_out_dir = os.path.join(RESULTS_DIR, dataset_name)
    os.makedirs(dataset_out_dir, exist_ok=True)
    
    print(f"\n[+] Đang xử lý: {dataset_name}...")
    df = pd.read_csv(os.path.join(CLEAN_DIR, file))
    
    if 'Target_Cleaned' not in df.columns:
        print(f"  [!] LỖI: Không tìm thấy cột 'Target_Cleaned' trong {file}.")
        continue
        
    X = df.drop(columns=['Target_Cleaned'])
    y = df['Target_Cleaned']
    
    # Chia dữ liệu 80% Train, 20% Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    results = []
    
    for model_name, model in models.items():
        print(f"    - Đang chạy {model_name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        
        # Nhận diện bài toán nhị phân hay nhiều lớp để tính trung bình
        avg_method = 'binary' if len(np.unique(y)) <= 2 else 'weighted'
        
        prec = precision_score(y_test, y_pred, average=avg_method, zero_division=0)
        rec = recall_score(y_test, y_pred, average=avg_method, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=avg_method, zero_division=0)
            
        results.append({
            "Mô hình": model_name,
            "Độ chính xác (Accuracy)": round(acc, 4),
            "Độ nhạy (Recall)": round(rec, 4),
            "Độ chuẩn (Precision)": round(prec, 4),
            "F1-Score": round(f1, 4)
        })
        
        # 1. Vẽ Ma trận nhầm lẫn (Confusion Matrix)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix\nDataset: {dataset_name}\nModel: {model_name}')
        plt.ylabel('Thực tế')
        plt.xlabel('Mô hình Dự đoán')
        plt.tight_layout()
        plt.savefig(os.path.join(dataset_out_dir, f"{model_name.replace(' ', '_')}_Confusion_Matrix.png"))
        plt.close()
        
        # 2. Vẽ Độ quan trọng của các thuộc tính (Feature Importances) nếu là cây
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[-10:] # Lấy top 10 đặc trưng mạnh nhất
            
            plt.figure(figsize=(10,6))
            plt.title(f'Top 10 Đặc Trưng Quan Trọng Nhất\nDataset: {dataset_name}\nModel: {model_name}')
            plt.barh(range(len(indices)), importances[indices], color='darkorange', align='center')
            
            # Chỉ lấy các phần sau của OneHotEncoder nếu tên cột dài
            feature_names = [X.columns[i].split('__')[-1] if '__' in X.columns[i] else X.columns[i] for i in indices]
            plt.yticks(range(len(indices)), feature_names)
            plt.xlabel('Mức độ tác động')
            plt.tight_layout()
            plt.savefig(os.path.join(dataset_out_dir, f"{model_name.replace(' ', '_')}_Feature_Importance.png"))
            plt.close()
            
    # Lưu báo cáo thành file Excel/CSV
    results_df = pd.DataFrame(results)
    
    # Sắp xếp theo F1-Score từ cao xuống thấp để tìm ra mô hình vô địch
    results_df = results_df.sort_values(by="F1-Score", ascending=False)
    results_df.to_csv(os.path.join(dataset_out_dir, "00_Bao_Cao_Xep_Hang_Mo_Hinh.csv"), index=False)
    print(f"  => Đã xuất Báo cáo xếp hạng và {len(models)} hình ảnh vào thư mục: results/{dataset_name}/")

print("\n=== HOÀN TẤT! TẤT CẢ DỮ LIỆU ĐÃ NẰM TRONG THƯ MỤC 'results' ===")
