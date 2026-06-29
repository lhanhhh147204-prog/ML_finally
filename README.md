# 🎓 Dự án Machine Learning: Dự Đoán Kết Quả Học Tập (Student Performance Prediction)

## 🎯 Mục Tiêu Dự Án

Dự án này tập trung vào chủ đề cốt lõi là **Student Performance (Dự đoán và Phân tích kết quả học tập của học sinh/sinh viên)**. Tuy nhiên, khác với các đồ án chỉ giải quyết bài toán trên một bộ dữ liệu duy nhất, dự án này hướng tới một mục tiêu vĩ mô hơn: **Xây dựng một hệ thống Pipeline Machine Learning chuẩn mực, có tính tổng quát hóa cao, áp dụng phân tích "Student Performance" xuyên suốt vòng đời của một người học.**

Dự án không chỉ dừng lại ở việc dự đoán "Đậu/Rớt" hay "Điểm số Toán", mà mang mục tiêu "Chuẩn đoán nguyên nhân" – giúp các nhà quản lý giáo dục xác định được đâu là nhóm yếu tố cốt lõi (Gia đình, Hành vi học tập, Kinh tế) tác động mạnh nhất đến **Student Performance** từ lúc học cấp 3, lên đại học, cho đến khi ra trường tìm việc.

---

## 🗂 Hệ Thống 6 Bộ Dữ Liệu (Datasets)

Để chứng minh tính tổng quát của Pipeline thuật toán, dự án áp dụng đánh giá trên **6 bộ dữ liệu chuẩn quốc tế** đại diện cho các giai đoạn giáo dục khác nhau:

1. **Student_Performance_Math:** Đánh giá điểm Toán (Cấp 3) dựa trên nền tảng gia đình.
2. **Predict_Students_Dropout:** Dự đoán nguy cơ sinh viên đại học rớt/bỏ học.
3. **Educational_Process_Mining_xAPI:** Hành vi tương tác E-Learning (giơ tay ảo, xem tài liệu, truy cập LMS).
4. **Higher_Education_Students_Performance:** Đánh giá điểm Đại học qua thói quen cá nhân và đọc sách.
5. **Factors_Affecting_Campus_Placement:** Tuyển dụng (Học bạ và kỹ năng có giúp sinh viên trúng tuyển việc làm không).
6. **Students_Adaptability_Level_Online:** Khả năng thích ứng với việc học online (thiết bị, mạng Internet).

---

## 🛠 Kiến Trúc Hệ Thống (Machine Learning Pipeline)

Toàn bộ dự án được thiết kế chạy tự động với một Pipeline chuẩn công nghiệp:

1. **Tiền xử lý & Chống Rò rỉ Dữ liệu (Data Leakage):**
   - Chủ động **xóa bỏ các biến kết quả trung gian** (như G1, G2 trong tập Math) để ép mô hình phải học từ nguyên nhân gốc rễ thay vì "học vẹt" công thức cộng điểm.
   - Xử lý giá trị khuyết thiếu (Missing Imputation).
   - Mã hóa biến phân loại (One-Hot Encoding) và Chuẩn hóa dữ liệu (Standard Scaler).
2. **Huấn luyện Mô hình (Model Training):**
   - Đào tạo chéo dữ liệu trên 6 thuật toán kinh điển đại diện cho các trường phái khác nhau:
     - `Logistic Regression` (Tuyến tính)
     - `Decision Tree` (Cây quyết định)
     - `Random Forest` & `XGBoost` (Ensemble - Cây kết hợp)
     - `Support Vector Machine - SVM` (Siêu mặt phẳng)
     - `K-Nearest Neighbors - KNN` (Dựa trên khoảng cách)
3. **Đánh giá (Model Evaluation):** Đo lường bằng Accuracy, Precision, Recall, F1-Score; Trích xuất Feature Importances (Mức độ quan trọng của đặc trưng) và vẽ Confusion Matrix.

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Khởi Chạy

### 1. Yêu cầu hệ thống

- Python 3.8+
- Các thư viện cốt lõi: `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `xgboost`

```bash
pip install -r requirements.txt
```

### 2. Cấu trúc Thư mục

- `dataset/`: Chứa 6 file CSV gốc nguyên bản.
- `dataset_clean/`: Thư mục tự động sinh ra chứa dữ liệu sau khi đã được tiền xử lý và làm sạch.
- `results/`: Nơi xuất tự động các biểu đồ và báo cáo xếp hạng mô hình.
- `BAO_CAO_BO_SUNG.md` / `So_Do_Chuc_Nang.html`: Chứa lý luận thực nghiệm, phân tích kết quả và hình ảnh kiến trúc sơ đồ phục vụ cho việc nộp báo cáo đồ án.

### 3. Cách chạy dự án

Để chạy toàn bộ dự án từ A-Z (Bao gồm cả Tiền xử lý dữ liệu và Huấn luyện máy học), bạn chỉ cần chạy **một tệp lệnh duy nhất**:

```bash
python main.py
```

Hệ thống sẽ tự động thực hiện tuần tự:

1. Giao việc cho `preprocess_data.py` làm sạch dữ liệu.
2. Ngay khi xong, chuyển tiếp dữ liệu sạch cho `train_models.py` để huấn luyện 6 mô hình AI.
3. Tự động đổ toàn bộ biểu đồ, file CSV báo cáo xếp hạng vào thư mục `results/`.

---

## 📈 Kết Quả & Insight Chính (Kết luận Dự án)

Sau quá trình chạy thực nghiệm, dự án đúc kết được các phát hiện quan trọng:

- **Về mặt Kỹ thuật:** Các mô hình có khả năng xử lý dữ liệu phi tuyến tính cao như **SVM** và **Random Forest** hoạt động vượt trội nhất trên hầu hết các bộ dữ liệu. Điều này phản ánh tính chất phi tuyến tính phức tạp của hành vi con người trong giáo dục.
- **Về mặt Giáo dục (Feature Importance):** Quyền quyết định thành bại của người học phụ thuộc mạnh nhất vào 3 nhóm yếu tố:
  1. **Thái độ và Tương tác (Behavioral):** Số lần giơ tay, số lượt truy cập tài liệu LMS (xAPI Dataset).
  2. **Quá khứ Học thuật:** Số lần thi rớt trước đó dự đoán cực mạnh nguy cơ bỏ học đại học.
  3. **Hậu thuẫn Gia đình & Kinh tế:** Trình độ học vấn của bố mẹ và việc không nợ học phí đóng vai trò là "bệ phóng" cực kỳ lớn trong việc duy trì việc học cũng như tỷ lệ tìm được việc làm sau này.
