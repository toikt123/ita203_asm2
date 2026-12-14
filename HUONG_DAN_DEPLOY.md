# Hướng Dẫn Chạy & Triển Khai Online (Vercel + Supabase / Docker) — ITA203 ASM 2

Dự án đã được cấu hình sẵn sàng 100% để chạy trên **Local PostgreSQL**, **Vercel + Supabase (cổng Supavisor 6543)** và **Docker Compose**.

---

## 1. Chạy trên máy Local

Mở Terminal tại thư mục `asm/` và chạy:

```powershell
# (Tùy chọn) Huấn luyện lại file mô hình .pkl nếu cần
.\venv\Scripts\python.exe train_model.py

# Khởi động Web Server FastAPI
.\venv\Scripts\uvicorn.exe main:app --reload --host 127.0.0.1 --port 8000
```

Truy cập:
- **Giao diện Web:** http://127.0.0.1:8000
  - Tài khoản Admin mẫu: `admin` / `admin123` (Email: `admin@ita203.edu.vn`)
  - Tài khoản Staff mẫu: `staff` / `staff123` (Email: `staff@ita203.edu.vn`)
- **Tài liệu Swagger UI:** http://127.0.0.1:8000/docs (Header bảo mật: `X-API-Key: ita203-secret-api-key`)

---

## 2. Đưa Web lên Online với Supabase + Vercel (Đúng chuẩn Module 4 & Slide 8 ITA203)

### Bước 1: Tạo Cơ sở dữ liệu PostgreSQL trên Supabase
1. Truy cập https://supabase.com → Đăng nhập bằng GitHub → Bấm **New Project**.
2. Đặt tên project (VD: `ita203-smartorder`), đặt mật khẩu Database (**lưu lại mật khẩu này**), chọn Region `Southeast Asia (Singapore)` → **Create new project**.
3. Sau khi project khởi tạo xong (~1 phút), bấm nút **Connect** ở thanh trên cùng:
   - Chọn mục **Transaction pooler** (cổng **`6543`** — Supavisor dành cho Serverless Vercel).
   - Copy chuỗi URI có dạng:
     ```text
     postgresql://postgres.[PROJECT-REF]:[YOUR-PASSWORD]@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres
     ```
   - Thay `[YOUR-PASSWORD]` bằng mật khẩu Database bạn vừa đặt.

> **Đặc biệt:** Khi ứng dụng khởi động lần đầu trên Supabase trống, hệ thống sẽ **tự động tạo đủ 6 bảng** (`users`, `products`, `customers`, `orders`, `order_items`, `order_logs`) và **tự động nạp sẵn 350 khách hàng, 15 sản phẩm, 1.000 đơn hàng mẫu** từ các file `.csv` đi kèm! (Hoặc bạn cũng có thể dán `DATABASE_URL` của Supabase vào `.env` ở máy local rồi chạy `python import_csv.py` để đẩy dữ liệu lên trước).

### Bước 2: Đẩy mã nguồn thư mục `asm/` lên GitHub
Khởi tạo Git ngay bên trong thư mục `asm/` (file `.gitignore` đã tự động loại trừ `.env` và `venv/`):

```powershell
cd asm
git init
git add .
git commit -m "Complete ITA203 ASM 2 SmartOrder AI Web"
git branch -M main
git remote add origin https://github.com/<username>/<repo-name>.git
git push -u origin main
```

*(Lưu ý: Nếu bạn push cả thư mục môn học lớn lên GitHub, ở Bước 3 trên Vercel chỉ cần chọn **Root Directory = `asm`** là được).*

### Bước 3: Triển khai lên Vercel
1. Truy cập https://vercel.com → Đăng nhập bằng GitHub → Bấm **Add New... → Project**.
2. Chọn kho lưu trữ GitHub vừa push → Bấm **Import**.
3. Nếu repo chứa nhiều thư mục, tại mục **Root Directory** bấm **Edit** và chọn `asm` (nếu repo chỉ chứa nội dung của `asm` thì giữ nguyên `./`).
4. Mở mục **Environment Variables** và thêm các biến sau:
   - `DATABASE_URL` = *(Chuỗi kết nối Supabase cổng `6543` ở Bước 1)*
   - `OPENAI_API_KEY` = *(API Key OpenAI của bạn — nếu chưa có có thể bỏ trống, app tự chạy chế độ Smart AI Fallback)*
   - `APP_API_KEY` = `ita203-secret-api-key`
   - `SECRET_KEY` = `ita203-vercel-production-secret-2026`
5. Bấm **Deploy**. Chờ khoảng 30–45 giây để Vercel build xong, bạn sẽ nhận được đường dẫn chính thức dạng:
   `https://<ten-du-an>.vercel.app` để nộp bài!

---

## 3. Triển khai bằng Docker Compose (Tùy chọn trên VPS / Máy cá nhân)

Tại thư mục `asm/`, chạy lệnh:

```powershell
docker compose up --build -d
```

Ứng dụng Web sẽ chạy tại `http://localhost:8000` kèm container PostgreSQL 15 tự động khởi tạo dữ liệu và mô hình `.pkl`.
