import csv
import logging
import os
from datetime import datetime
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

import models
from auth import hash_password
from database import BASE_DIR, SessionLocal, engine
from train_model import PRODUCT_CATALOG

logger = logging.getLogger("ita203_app")


def _exec_multi_values_chunks(db, model_cls, rows: list, chunk_size: int = 200):
    """
    Gộp 200 dòng vào CÙNG 1 câu lệnh SQL INSERT ... VALUES (...), (...) ON CONFLICT DO NOTHING
    giúp nạp 2.700 dòng lên Supabase qua mạng chỉ mất ~0.5 giây thay vì 2.700 vòng lặp.
    """
    if not rows:
        return
    for i in range(0, len(rows), chunk_size):
        chunk = rows[i : i + chunk_size]
        stmt = pg_insert(model_cls).values(chunk).on_conflict_do_nothing()
        db.execute(stmt)
    db.commit()


def ensure_schema_and_seed(auto_import_csv_if_empty: bool = True) -> bool:
    """
    Khởi tạo bảng an toàn và nạp đầy đủ dữ liệu mẫu nếu bất kỳ bảng nào (customers, orders, order_items) đang trống.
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
            _exec_multi_values_chunks(db, models.Product, prod_rows)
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
            _exec_multi_values_chunks(db, models.User, user_rows)
            logger.info("Đã tạo tài khoản mặc định: admin/admin123 và staff/staff123.")

        # 3. Kiểm tra nếu số lượng đơn mẫu chưa nạp đủ (< 500 đơn) thì tự động đồng bộ toàn bộ 1.000+ đơn mẫu lên DB
        if auto_import_csv_if_empty:
            cust_count = db.query(models.Customer).count()
            ord_count = db.query(models.Order).count()
            item_count = db.query(models.OrderItem).count()

            if cust_count < 300 or ord_count < 500 or item_count < 500:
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
        return True
    except Exception as e:
        db.rollback()
        logger.error(f"Lỗi khi khởi tạo/seed CSDL: {e}")
        return False
    finally:
        db.close()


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
    _exec_multi_values_chunks(db, models.Customer, customers, chunk_size=200)
    logger.info(f"Đã đồng bộ {len(customers)} khách hàng vào bảng customers.")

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
    _exec_multi_values_chunks(db, models.Order, orders, chunk_size=200)
    logger.info(f"Đã đồng bộ {len(orders)} đơn hàng vào bảng orders.")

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
    _exec_multi_values_chunks(db, models.OrderItem, items, chunk_size=200)
    logger.info(f"Đã đồng bộ {len(items)} chi tiết sản phẩm vào bảng order_items.")


def import_all():
    models.Base.metadata.drop_all(bind=engine)
    models.Base.metadata.create_all(bind=engine)
    ensure_schema_and_seed(auto_import_csv_if_empty=True)
    print("Hoàn tất khởi tạo và import toàn bộ bảng (users, products, customers, orders, order_items, order_logs)!")


if __name__ == "__main__":
    import_all()
