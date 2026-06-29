# Bộ Nhớ Dự Án Machine Learning (Project Context)

## 1. Tổng quan dự án
Dự án tập trung vào việc áp dụng các mô hình Machine Learning để phân tích và dự đoán kết quả học tập của học sinh/sinh viên. Mục tiêu là tìm ra các đặc trưng (features) quan trọng nhất ảnh hưởng đến điểm số và đánh giá khả năng tổng quát hóa của các mô hình trên các tập dữ liệu khác nhau.

## 2. Database Chính
- **File:** `data2.csv` (UCI Student Performance)
- **Đặc điểm:** Dữ liệu học sinh trung học (Toán/Bồ Đào Nha).
- **Biến mục tiêu:** `G1, G2, G3` (Điểm số học kỳ và điểm tổng kết).
- **Đặc trưng cốt lõi:** `age`, `sex`, `studytime`, `absences`, `failures`, `Medu`, `Fedu`.

## 3. Các Mô Hình Machine Learning (6 Mô hình tiêu chuẩn)
Các mô hình này được dùng để train và đánh giá chéo giữa các database:
1. Linear/Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM / SVR)
5. K-Nearest Neighbors (KNN)
6. Gradient Boosting (XGBoost / LightGBM)

## 4. Danh sách 6 Database Chính Thức Của Dự Án
Dự án đã thống nhất sử dụng 6 bộ dữ liệu chuẩn quốc tế (đã làm sạch và nằm trong thư mục `dataset_clean`), phủ sóng toàn bộ vòng đời giáo dục:

1. **Student_Performance_Math.csv:** Đánh giá điểm Toán (Cấp 3) dựa trên nền tảng gia đình.
2. **Predict_Students_Dropout.csv:** Dự đoán nguy cơ sinh viên đại học rớt/bỏ học.
3. **Educational_Process_Mining_xAPI.csv:** Hành vi E-Learning (giơ tay ảo, xem tài liệu).
4. **Higher_Education_Students_Performance.csv:** Đánh giá điểm Đại học qua thói quen đọc sách.
5. **Factors_Affecting_Campus_Placement.csv:** Tuyển dụng (Học bạ có giúp sinh viên trúng tuyển việc làm không).
6. **Students_Adaptability_Level_Online.csv:** Khả năng thích ứng với học online (thiết bị, mạng).

- *Lưu ý (Luật cứng):* Tuyệt đối sử dụng 6 data này làm chuẩn. Không sử dụng thêm các dữ liệu lạc đề (như PE performance) để so sánh.

## 5. Hướng phát triển và Hoàn thiện dự án (Cần bổ sung)
- **Data Preprocessing (Tiền xử lý):** Cần xây dựng module chuẩn hóa dữ liệu (`StandardScaler`, `MinMaxScaler`), xử lý missing values (nếu có), và mã hóa biến phân loại (One-Hot Encoding, Label Encoding).
- **Auto-Pipeline:** Xây dựng pipeline tự động để chạy 6 mô hình cùng lúc trên một dataset bất kỳ.
- **Evaluation (Đánh giá):** Bổ sung các hàm đánh giá (MSE, RMSE, R2 cho Regression; Accuracy, F1-Score, ROC-AUC cho Classification).
- **Feature Importance:** Viết code vẽ biểu đồ thể hiện mức độ quan trọng của các biến để phân tích nguyên nhân tác động đến điểm số.
- **Cross-Validation:** Áp dụng K-Fold Cross Validation để đảm bảo các mô hình không bị overfitting.
