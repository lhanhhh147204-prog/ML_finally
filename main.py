import subprocess
import sys

def main():
    print("="*70)
    print("🚀 BẮT ĐẦU CHẠY TOÀN BỘ PIPELINE DỰ ÁN MACHINE LEARNING 🚀")
    print("="*70)
    
    # Bước 1: Tiền xử lý dữ liệu
    print("\n[BƯỚC 1/2] ĐANG THỰC THI QUÁ TRÌNH TIỀN XỬ LÝ DỮ LIỆU...")
    try:
        subprocess.run([sys.executable, "preprocess_data.py"], check=True)
    except subprocess.CalledProcessError:
        print("\n[LỖI] Quá trình tiền xử lý thất bại. Vui lòng kiểm tra lại lỗi trên Terminal.")
        sys.exit(1)

    # Bước 2: Huấn luyện mô hình
    print("\n" + "="*70)
    print("[BƯỚC 2/2] ĐANG THỰC THI QUÁ TRÌNH HUẤN LUYỆN VÀ ĐÁNH GIÁ MÔ HÌNH...")
    try:
        subprocess.run([sys.executable, "train_models.py"], check=True)
    except subprocess.CalledProcessError:
        print("\n[LỖI] Quá trình huấn luyện mô hình thất bại. Vui lòng kiểm tra lại lỗi trên Terminal.")
        sys.exit(1)

    print("\n" + "="*70)
    print("✅ HOÀN TẤT TOÀN BỘ DỰ ÁN! HÃY KIỂM TRA THƯ MỤC 'results' ĐỂ XEM BÁO CÁO VÀ BIỂU ĐỒ.")
    print("="*70)

if __name__ == "__main__":
    main()
