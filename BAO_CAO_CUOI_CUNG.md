# BÁO CÁO TỔNG KẾT DỰ ÁN MACHINE LEARNING: DỰ ĐOÁN VÀ PHÂN TÍCH KẾT QUẢ HỌC TẬP (STUDENT PERFORMANCE)

## I. TỔNG QUAN DỰ ÁN
Dự án này không chỉ giải quyết bài toán dự đoán "Đậu/Rớt" đơn thuần, mà hướng tới một hệ thống **Educational Data Mining (Khai phá dữ liệu giáo dục)** toàn diện. Mục tiêu cốt lõi là **"Chuẩn đoán nguyên nhân"** tác động đến hiệu suất học tập (Student Performance) xuyên suốt toàn bộ vòng đời của người học, từ khi học phổ thông, lên đại học, cho đến khi ra trường tìm việc.

---

## II. CHI TIẾT 7 BƯỚC THỰC HIỆN DỰ ÁN

### Bước 1: Data collecting (Thu thập dữ liệu)
Thay vì sử dụng 1 bộ dữ liệu duy nhất, dự án thu thập **6 bộ dữ liệu học thuật chuẩn quốc tế** nhằm bao quát toàn bộ các giai đoạn giáo dục.
*   **Student_Performance_Math:** Chứa dữ liệu về điểm số môn Toán, thói quen sinh hoạt và thông tin gia đình của học sinh cấp 3. *Mục đích:* Đánh giá sự ảnh hưởng của nền tảng kinh tế - xã hội (Socio-economic) đến điểm số cơ bản.
*   **Predict_Students_Dropout:** Chứa hồ sơ nhập học, điểm số các kỳ và tình trạng nợ học phí của sinh viên đại học. *Mục đích:* Dự đoán sớm nguy cơ bỏ học (Dropout) để nhà trường can thiệp.
*   **Educational_Process_Mining_xAPI:** Chứa các log hành vi tương tác trên hệ thống E-learning (số lần giơ tay, xem tài liệu, trả lời forum). *Mục đích:* Đánh giá tầm quan trọng của sự chủ động và thái độ học tập (Behavioral features).
*   **Higher_Education_Students_Performance:** Chứa dữ liệu điểm số đại học liên quan đến thói quen cá nhân (đọc sách, làm thêm). *Mục đích:* Xem xét thói quen sinh hoạt tác động thế nào đến GPA đại học.
*   **Factors_Affecting_Campus_Placement:** Chứa dữ liệu học bạ và kỹ năng mềm. *Mục đích:* Dự đoán khả năng sinh viên trúng tuyển việc làm ngay sau khi ra trường.
*   **Students_Adaptability_Level_Online:** Chứa thông tin về thiết bị, mạng internet. *Mục đích:* Dự đoán khả năng thích ứng của học sinh với phương pháp học trực tuyến.

### Bước 2: Data preprocessing (Tiền xử lý dữ liệu)
Đây là bước cực kỳ quan trọng để đảm bảo mô hình học đúng bản chất:
*   **Chống rò rỉ dữ liệu (Data Leakage):** Loại bỏ ngay các cột điểm thành phần (như G1, G2) có tương quan gần như tuyệt đối với điểm tổng kết (G3). Điều này ép mô hình không được "học vẹt" công thức cộng điểm, mà phải tìm ra các nguyên nhân gốc rễ thực sự (như thời gian tự học, học vấn cha mẹ).
*   **Xử lý giá trị khuyết (Imputation):** Điền các ô trống bằng giá trị trung bình (mean) cho số, và giá trị xuất hiện nhiều nhất (mode) cho chữ.
*   **Mã hóa & Chuẩn hóa:** Dùng `One-Hot Encoding` để chuyển đổi dữ liệu chữ (Giới tính, Ngành học) thành các vector nhị phân. Dùng `StandardScaler` để đưa các thang đo số lớn về chung một hệ quy chiếu, giúp thuật toán tính toán công bằng.
*   **Cân bằng dữ liệu (SMOTE):** Xử lý hiện tượng mất cân bằng dữ liệu nghiêm trọng (Imbalanced Data) – ví dụ số lượng học sinh Rớt quá ít so với học sinh Đậu. Kỹ thuật SMOTE sinh ra dữ liệu giả lập cho nhóm thiểu số, giúp AI không bị "học lười" (dự đoán toàn Đậu để lấy Accuracy ảo).

### Bước 3: Function diagram (Sơ đồ chức năng)
Kiến trúc hệ thống được thiết kế theo luồng xử lý tự động. 
*(Ghi chú: Xem chi tiết sơ đồ khối trực quan của toàn bộ hệ thống bằng cách mở tệp `So_Do_Chuc_Nang.html` trong thư mục dự án trên trình duyệt web).*

### Bước 4: Pipeline model (Xây dựng đường ống quy trình)
Thiết lập quy trình End-to-End khép kín. Dữ liệu sau khi làm sạch được chia ngẫu nhiên thành 2 tập:
*   **Tập Huấn luyện (Train Set - 80%):** Dùng để dạy cho các mô hình AI nhận diện quy luật.
*   **Tập Kiểm thử (Test Set - 20%):** Hoàn toàn "xa lạ" với AI, dùng để thi sát hạch xem mô hình có thực sự thông minh hay chỉ đang học vẹt dữ liệu cũ.

### Bước 5: Model training (Huấn luyện mô hình)
Dự án chọn 6 thuật toán bao trùm các trường phái Machine Learning kinh điển để đào tạo chéo:
1.  **Logistic Regression:** Mô hình cơ bản đại diện cho trường phái Tuyến tính.
2.  **K-Nearest Neighbors (KNN):** Mô hình học dựa trên Khoảng cách.
3.  **Support Vector Machine (SVM):** Mô hình mạnh mẽ dựa trên việc vẽ Siêu mặt phẳng (Hyperplane) trong không gian nhiều chiều.
4.  **Decision Tree:** Mô hình Cây quyết định, dễ diễn giải logic dạng If-Else.
5.  **Random Forest:** Mô hình Ensemble (Kết hợp nhiều Cây quyết định) giúp chống Overfitting xuất sắc.
6.  **Gradient Boosting (XGBoost):** Mô hình Ensemble tối tân, tự động học từ các sai lầm của cây trước đó.

### Bước 6: Model evaluation (Đánh giá mô hình)
Hệ thống tự động đánh giá các mô hình dựa trên 4 chỉ số cực kỳ khắt khe: **Accuracy** (Độ chính xác tổng thể), **Precision** (Độ chuẩn), **Recall** (Độ nhạy - đặc biệt quan trọng để không bỏ lọt học sinh có nguy cơ Rớt), và **F1-Score**. 
Ngoài ra, hệ thống tự động sinh ra biểu đồ Ma trận nhầm lẫn (Confusion Matrix) và Biểu đồ mức độ quan trọng của đặc trưng (Feature Importances) cho từng mô hình.

### Bước 7: Analyze the result (Phân tích kết quả thực nghiệm)
Từ các kết quả đo lường, dự án rút ra 2 kết luận cốt lõi:
1.  **Về sức mạnh thuật toán:** **Support Vector Machine (SVM)** và **Random Forest / XGBoost** thể hiện sức mạnh vượt trội nhất trên đa số các tập dữ liệu. Điều này chứng minh rằng dữ liệu hành vi giáo dục thường chứa các mối quan hệ "Phi tuyến tính" (Non-linear) rất phức tạp, cần các mô hình phân lượng cao cấp để giải mã thay vì các mô hình tuyến tính đơn giản.
2.  **Về ý nghĩa Giáo dục (Feature Importance):** Thành bại của một sinh viên xuyên suốt vòng đời học tập phụ thuộc mạnh nhất vào 3 nhóm yếu tố:
    *   **Thái độ học tập chủ động:** Số lần giơ tay phát biểu, số lượt xem tài liệu trên E-learning quyết định điểm số mạnh hơn bất kỳ yếu tố nền tảng nào.
    *   **Quá khứ học thuật:** Sinh viên từng thi rớt nhiều môn trong quá khứ có tỷ lệ bỏ học (Dropout) cực cao ở hiện tại.
    *   **Nền tảng Kinh tế - Gia đình:** Tình trạng nợ học phí và trình độ học vấn của cha mẹ đóng vai trò là "bệ phóng" vô hình định đoạt tỷ lệ sinh viên đó có duy trì được việc học và kiếm được việc làm sau này hay không.
