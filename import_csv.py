import csv
import logging
import os
from datetime import datetime
from sqlalchemy import insert, text

import models
from auth import hash_password
from database import BASE_DIR, SessionLocal, engine
from train_model import PRODUCT_CATALOG

logger = logging.getLogger("ita203_app")


def ensure_schema_and_seed(auto_import_csv_if_empty: bool = True):
    """
    Khởi tạo bảng an toàn và nạp dữ liệu siêu tốc bằng multi-row batch INSERT
    (tương thích cả PostgreSQL Local và Supabase cổng 6543 trên Vercel Serverless).
    """
    models.Base.metadata.create_all(bind=engine)

    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE orders ADD COLUMN IF NOT EXISTS note TEXT"))

    db = SessionLocal()
    try:
        # 1. Seed 15 sản phẩm chuẩn
        if db.query(models.Product).count() == 0:
            prod_rows = [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "category": p["category"],
                    "description": p["description"],
                    "price": p["price"],
                }
                for p in PRODUCT_CATALOG
            ]
            db.execute(insert(models.Product), prod_rows)
            db.commit()
            logger.info("Đã khởi tạo danh mục 15 sản phẩm vào bảng products.")

        # 2. Seed tài khoản quản trị & nhân viên mặc định
        if db.query(models.User).count() == 0:
            now = datetime.now()
            user_rows = [
                {
                    "username": "admin",
                    "email": "admin@ita203.edu.vn",
                    "full_name": "Quản trị viên Hệ thống",
                    "password_hash": hash_password("admin123"),
                    "role": "admin",
                    "created_at": now,
                },
                {
                    "username": "staff",
                    "email": "staff@ita203.edu.vn",
                    "full_name": "Chuyên viên Điều phối Đơn hàng",
                    "password_hash": hash_password("staff123"),
                    "role": "staff",
                    "created_at": now,
                },
            ]
            db.execute(insert(models.User), user_rows)
            db.commit()
            logger.info("Đã tạo tài khoản mặc định: admin/admin123 và staff/staff123.")

        # 3. Nếu DB mới hoàn toàn (như vừa kết nối Supabase mới), nạp nhanh CSV theo lô 500 dòng/lệnh
        if auto_import_csv_if_empty and db.query(models.Customer).count() == 0:
            cust_csv = os.path.join(BASE_DIR, "customers.csv")
            ord_csv = os.path.join(BASE_DIR, "orders.csv")
            item_csv = os.path.join(BASE_DIR, "order_items.csv")
            if os.path.exists(cust_csv) and os.path.exists(ord_csv) and os.path.exists(item_csv):
                _bulk_load_csv_files(db, cust_csv, ord_csv, item_csv)

        # 4. Seed 3 bản ghi OrderLogs mẫu cho đơn High
        if db.query(models.OrderLog).count() == 0:
            high_orders = (
                db.query(models.Order)
                .filter(models.Order.priority == "High")
                .order_by(models.Order.id.desc())
                .limit(3)
                .all()
            )
            for ho in high_orders:
                c_name = ho.customer.name if ho.customer else ho.customer_id
                db.add(
                    models.OrderLog(
                        order_id=ho.id,
                        action_type="AUTO_EMAIL_HIGH",
                        ai_provider="smart_ai_fallback",
                        subject=f"[ITA203 SmartOrder] Xác nhận ưu tiên xử lý đơn hàng #{ho.id} (High Priority)",
                        content=(
                            f"Kính gửi Quý khách {c_name},\n\n"
                            f"Đơn hàng ưu tiên cao #{ho.id} (tổng giá trị {ho.total:,} VNĐ) đã được hệ thống AI phân loại High Priority "
                            f"và chuyển tới kho VIP để đóng gói xuất kho trong vòng 02 giờ.\n\n"
                            f"Trân trọng,\nĐội ngũ CSKH ITA203 SmartOrder AI"
                        ),
                        status="completed",
                    )
                )
            db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Lỗi khi khởi tạo/seed CSDL: {e}")
    finally:
        db.close()


def _exec_chunks(db, model_cls, rows: list, chunk_size: int = 400):
    for i in range(0, len(rows), chunk_size):
        db.execute(insert(model_cls), rows[i : i + chunk_size])
    db.commit()


def _bulk_load_csv_files(db, cust_csv: str, ord_csv: str, item_csv: str):
    with open(cust_csv, mode="r", encoding="utf-8-sig") as f:
        customers = [
            {
                "id": row["id"].strip(),
                "name": row["name"].strip(),
                "mobile": row["mobile"].strip(),
                "address": row["address"].strip(),
            }
            for row in csv.DictReader(f)
        ]
    _exec_chunks(db, models.Customer, customers)
    logger.info(f"Đã import {len(customers)} dòng vào bảng customers.")

    with open(ord_csv, mode="r", encoding="utf-8-sig") as f:
        orders = [
            {
                "id": row["id"].strip(),
                "customer_id": row["customer_id"].strip(),
                "total": int(row["total"]),
                "order_date": datetime.strptime(row["order_date"].strip(), "%Y-%m-%d %H:%M:%S"),
                "status": row["status"].strip(),
                "priority": row["priority"].strip(),
                "note": None,
            }
            for row in csv.DictReader(f)
        ]
    _exec_chunks(db, models.Order, orders)
    logger.info(f"Đã import {len(orders)} dòng vào bảng orders.")

    with open(item_csv, mode="r", encoding="utf-8-sig") as f:
        items = [
            {
                "id": row["id"].strip(),
                "order_id": row["order_id"].strip(),
                "product_id": row["product_id"].strip(),
                "quantity": int(row["quantity"]),
                "price": int(row["price"]),
            }
            for row in csv.DictReader(f)
        ]
    _exec_chunks(db, models.OrderItem, items)
    logger.info(f"Đã import {len(items)} dòng vào bảng order_items.")


def import_all():
    models.Base.metadata.drop_all(bind=engine)
    models.Base.metadata.create_all(bind=engine)
    ensure_schema_and_seed(auto_import_csv_if_empty=True)
    print("Hoàn tất khởi tạo và import toàn bộ bảng (users, products, customers, orders, order_items, order_logs)!")


if __name__ == "__main__":
    import_all()
