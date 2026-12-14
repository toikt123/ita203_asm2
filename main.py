import csv
import io
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional
from urllib.parse import urlencode

from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session, joinedload

import models
import schemas
from ai_service import (
    background_draft_email_for_order,
    ensure_models_loaded,
    evaluate_order_intelligence,
    get_model_evaluation_metrics,
    predict_across_all_models,
    predict_order_priority,
    recommend_products,
    retrain_all_models,
)
from auth import (
    APP_API_KEY,
    COOKIE_NAME,
    TOKEN_TTL_SECONDS,
    create_session_token,
    generate_password_reset_otp,
    get_current_user_optional,
    hash_password,
    require_api_key_or_user,
    reset_password_with_otp,
    verify_password,
    verify_strict_api_key,
)
from database import BASE_DIR, SessionLocal, engine, get_db
from import_csv import ensure_schema_and_seed

# ==========================================
# CẤU HÌNH LOGGING AN TOÀN CHO CẢ LOCAL / DOCKER / VERCEL SERVERLESS
# ==========================================
log_handlers = [logging.StreamHandler()]
try:
    log_file_path = "/tmp/app.log" if os.getenv("VERCEL") else os.path.join(BASE_DIR, "app.log")
    log_handlers.append(logging.FileHandler(log_file_path, encoding="utf-8"))
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=log_handlers,
)
logger = logging.getLogger("ita203_app")


_system_ready = False


def ensure_system_initialized():
    global _system_ready
    if _system_ready:
        return
    try:
        db_ok = ensure_schema_and_seed(auto_import_csv_if_empty=True)
        ensure_models_loaded()
        _system_ready = bool(db_ok)
    except Exception as e:
        logger.error(f"Lỗi khởi tạo hệ thống ban đầu: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Ứng dụng ITA203 SmartOrder AI đang khởi động...")
    ensure_system_initialized()
    logger.info("Khởi tạo CSDL & nạp mô hình ML (.pkl) hoàn tất.")
    yield
    logger.info("Ứng dụng ITA203 SmartOrder AI ngừng hoạt động.")


app = FastAPI(
    title="ITA203 ASM 2 - Hệ thống Quản lý, Thống kê & Phân loại Đơn hàng Thông minh AI",
    description="FastAPI + SQLAlchemy PostgreSQL + Scikit-learn (.pkl) + LLM BackgroundTasks + Chart.js",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def init_on_first_request_middleware(request: Request, call_next):
    if not _system_ready:
        ensure_system_initialized()
    return await call_next(request)

templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


# ==========================================
# HÀM TIỆN ÍCH DÙNG CHUNG
# ==========================================
def generate_next_id(db: Session, model, prefix: str, width: int) -> str:
    last_record = db.query(model).order_by(model.id.desc()).first()
    if not last_record:
        return f"{prefix}-{1:0{width}d}"
    try:
        last_num = int(last_record.id.split("-")[-1])
    except ValueError:
        last_num = db.query(model).count()
    return f"{prefix}-{last_num + 1:0{width}d}"


def get_product_lookup(db: Session) -> dict:
    return {p.id: p for p in db.query(models.Product).order_by(models.Product.id.asc()).all()}


def sync_db_to_local_csv(db: Session):
    """
    Đồng bộ dữ liệu mới nhất từ PostgreSQL ra 3 file CSV local (customers.csv, orders.csv, order_items.csv)
    để khi mở file CSV trên máy tính vẫn thấy ngay các đơn vừa thêm/sửa/xóa.
    Tự động bỏ qua trên môi trường Serverless (Vercel read-only filesystem).
    """
    if os.getenv("VERCEL"):
        return
    try:
        cust_path = os.path.join(BASE_DIR, "customers.csv")
        with open(cust_path, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "name", "mobile", "address"])
            for c in db.query(models.Customer).order_by(models.Customer.id.asc()).all():
                w.writerow([c.id, c.name, c.mobile, c.address])

        ord_path = os.path.join(BASE_DIR, "orders.csv")
        with open(ord_path, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "customer_id", "total", "order_date", "status", "priority"])
            for o in db.query(models.Order).order_by(models.Order.id.asc()).all():
                w.writerow([
                    o.id,
                    o.customer_id,
                    o.total,
                    o.order_date.strftime("%Y-%m-%d %H:%M:%S"),
                    o.status,
                    o.priority,
                ])

        item_path = os.path.join(BASE_DIR, "order_items.csv")
        with open(item_path, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "order_id", "product_id", "quantity", "price"])
            for it in db.query(models.OrderItem).order_by(models.OrderItem.id.asc()).all():
                w.writerow([it.id, it.order_id, it.product_id, it.quantity, it.price])
    except Exception as e:
        logger.warning(f"Không thể đồng bộ ra file CSV local: {e}")


def compose_order_description(order: models.Order, prod_map: dict) -> str:
    parts = []
    for item in order.items:
        p = prod_map.get(item.product_id)
        if p:
            parts.append(f"{p.name} - {p.description}")
        else:
            parts.append(item.product_id)
    if order.note:
        parts.append(order.note)
    return "; ".join(parts) if parts else "Đơn hàng tiêu chuẩn"


def parse_optional_int(val: Optional[str]) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(str(val).strip())
    except ValueError:
        return None


def apply_order_filters(
    query,
    db: Session,
    q: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    customer_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_total: Optional[int] = None,
    max_total: Optional[int] = None,
):
    if priority and priority in ("High", "Medium", "Low"):
        query = query.filter(models.Order.priority == priority)

    if status and status in ("Pending", "Processing", "Shipped", "Completed", "Cancelled"):
        query = query.filter(models.Order.status == status)

    if customer_id and customer_id.strip():
        query = query.filter(models.Order.customer_id == customer_id.strip())

    if date_from and date_from.strip():
        try:
            dt_from = datetime.strptime(date_from.strip(), "%Y-%m-%d")
            query = query.filter(models.Order.order_date >= dt_from)
        except ValueError:
            pass

    if date_to and date_to.strip():
        try:
            dt_to = datetime.strptime(date_to.strip() + " 23:59:59", "%Y-%m-%d %H:%M:%S")
            query = query.filter(models.Order.order_date <= dt_to)
        except ValueError:
            pass

    if min_total is not None:
        query = query.filter(models.Order.total >= min_total)

    if max_total is not None:
        query = query.filter(models.Order.total <= max_total)

    if q and q.strip():
        kw = f"%{q.strip()}%"
        matching_prod_ids = [
            p.id
            for p in db.query(models.Product)
            .filter(or_(models.Product.name.ilike(kw), models.Product.id.ilike(kw)))
            .all()
        ]
        matching_order_ids_by_item = db.query(models.OrderItem.order_id).filter(
            or_(
                models.OrderItem.product_id.ilike(kw),
                models.OrderItem.product_id.in_(matching_prod_ids) if matching_prod_ids else False,
            )
        )
        matching_cust_ids = db.query(models.Customer.id).filter(
            or_(
                models.Customer.name.ilike(kw),
                models.Customer.mobile.ilike(kw),
                models.Customer.address.ilike(kw),
                models.Customer.id.ilike(kw),
            )
        )
        query = query.filter(
            or_(
                models.Order.id.ilike(kw),
                models.Order.note.ilike(kw),
                models.Order.customer_id.in_(matching_cust_ids),
                models.Order.id.in_(matching_order_ids_by_item),
            )
        )

    return query


def compute_dashboard_statistics(db: Session, year: Optional[str] = None) -> dict:
    base_q = db.query(models.Order)
    if year and year.isdigit():
        y_int = int(year)
        base_q = base_q.filter(
            models.Order.order_date >= datetime(y_int, 1, 1),
            models.Order.order_date <= datetime(y_int, 12, 31, 23, 59, 59),
        )

    orders = base_q.options(joinedload(models.Order.items), joinedload(models.Order.customer)).all()
    prod_map = get_product_lookup(db)

    total_orders = len(orders)
    active_orders = [o for o in orders if o.status != "Cancelled"]
    total_revenue = sum(o.total for o in active_orders)
    completed_orders = [o for o in orders if o.status == "Completed"]
    high_orders = [o for o in orders if o.priority == "High"]
    avg_order_value = int(total_revenue / len(active_orders)) if active_orders else 0
    completion_rate = round((len(completed_orders) / total_orders) * 100, 1) if total_orders else 0.0

    # 1. Thống kê theo tháng
    monthly_rev = {}
    monthly_cnt = {}
    for o in orders:
        ym = o.order_date.strftime("%Y-%m")
        monthly_cnt[ym] = monthly_cnt.get(ym, 0) + 1
        if o.status != "Cancelled":
            monthly_rev[ym] = monthly_rev.get(ym, 0) + o.total
        else:
            monthly_rev.setdefault(ym, 0)

    sorted_months = sorted(monthly_cnt.keys())

    # 2. Thống kê theo Priority
    prio_labels = ["High", "Medium", "Low"]
    prio_counts = {k: 0 for k in prio_labels}
    prio_revenue = {k: 0 for k in prio_labels}
    for o in orders:
        if o.priority in prio_counts:
            prio_counts[o.priority] += 1
            if o.status != "Cancelled":
                prio_revenue[o.priority] += o.total

    # 3. Thống kê theo Status
    status_labels = ["Completed", "Processing", "Shipped", "Pending", "Cancelled"]
    status_counts = {k: 0 for k in status_labels}
    for o in orders:
        status_counts[o.status] = status_counts.get(o.status, 0) + 1

    # 4. Top sản phẩm theo doanh thu & số lượng
    prod_stats = {}
    total_items_sold = 0
    for o in active_orders:
        for item in o.items:
            total_items_sold += item.quantity
            p_obj = prod_map.get(item.product_id)
            p_name = p_obj.name if p_obj else item.product_id
            entry = prod_stats.setdefault(
                item.product_id, {"id": item.product_id, "name": p_name, "qty": 0, "revenue": 0}
            )
            entry["qty"] += item.quantity
            entry["revenue"] += item.quantity * item.price

    top_products = sorted(prod_stats.values(), key=lambda x: x["revenue"], reverse=True)[:10]

    # 5. Top khách hàng VIP
    cust_stats = {}
    for o in active_orders:
        c_name = o.customer.name if o.customer else o.customer_id
        c_mobile = o.customer.mobile if o.customer else ""
        entry = cust_stats.setdefault(
            o.customer_id,
            {"id": o.customer_id, "name": c_name, "mobile": c_mobile, "orders": 0, "spent": 0},
        )
        entry["orders"] += 1
        entry["spent"] += o.total

    top_customers = sorted(cust_stats.values(), key=lambda x: x["spent"], reverse=True)[:6]

    return {
        "year_filter": year or "all",
        "kpis": {
            "total_orders": total_orders,
            "total_revenue": total_revenue,
            "avg_order_value": avg_order_value,
            "completed_count": len(completed_orders),
            "completion_rate": completion_rate,
            "high_priority_count": len(high_orders),
            "total_customers": db.query(models.Customer).count(),
            "total_items_sold": total_items_sold,
            "total_ai_logs": db.query(models.OrderLog).count(),
        },
        "charts": {
            "monthly_labels": sorted_months,
            "monthly_revenues": [monthly_rev[m] for m in sorted_months],
            "monthly_orders": [monthly_cnt[m] for m in sorted_months],
            "priority_labels": prio_labels,
            "priority_counts": [prio_counts[k] for k in prio_labels],
            "priority_revenues": [prio_revenue[k] for k in prio_labels],
            "status_labels": list(status_counts.keys()),
            "status_counts": list(status_counts.values()),
            "top_product_labels": [p["name"] for p in top_products],
            "top_product_revenues": [p["revenue"] for p in top_products],
            "top_product_quantities": [p["qty"] for p in top_products],
        },
        "top_products": top_products,
        "top_customers": top_customers,
    }


# ==========================================
# PHẦN 1: XÁC THỰC WEB (ĐĂNG NHẬP, ĐĂNG KÝ, QUÊN MẬT KHẨU)
# ==========================================
@app.get("/login", response_class=HTMLResponse, tags=["Web Auth"])
def login_page(request: Request, msg: Optional[str] = None, error: Optional[str] = None, db: Session = Depends(get_db)):
    user = get_current_user_optional(request, db)
    if user:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"msg": msg, "error": error},
    )


@app.post("/login", response_class=HTMLResponse, tags=["Web Auth"])
def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    ident = username.strip()
    user = (
        db.query(models.User)
        .filter((models.User.username == ident) | (models.User.email == ident))
        .first()
    )
    if not user or not verify_password(password, user.password_hash):
        logger.warning(f"Đăng nhập thất bại cho tài khoản: {ident}")
        return templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"error": "Tên đăng nhập/Email hoặc mật khẩu không chính xác.", "msg": None},
            status_code=401,
        )

    token = create_session_token(user)
    logger.info(f"Người dùng '{user.username}' đăng nhập thành công.")
    response = RedirectResponse(url="/", status_code=303)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return response


@app.get("/register", response_class=HTMLResponse, tags=["Web Auth"])
def register_page(request: Request, db: Session = Depends(get_db)):
    if get_current_user_optional(request, db):
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(request=request, name="register.html", context={"error": None})


@app.post("/register", response_class=HTMLResponse, tags=["Web Auth"])
def register_submit(
    request: Request,
    full_name: str = Form(...),
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    uname = username.strip()
    em = email.strip().lower()
    if len(password) < 6:
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Mật khẩu phải có ít nhất 6 ký tự."},
        )
    if password != confirm_password:
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Mật khẩu xác nhận không khớp."},
        )
    exists = (
        db.query(models.User)
        .filter((models.User.username == uname) | (models.User.email == em))
        .first()
    )
    if exists:
        return templates.TemplateResponse(
            request=request,
            name="register.html",
            context={"error": "Tên đăng nhập hoặc Email đã tồn tại trên hệ thống."},
        )

    new_user = models.User(
        username=uname,
        email=em,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role="staff",
    )
    db.add(new_user)
    db.commit()
    logger.info(f"Tài khoản mới đã đăng ký: {uname} ({em})")
    return RedirectResponse(url="/login?msg=Đăng+ký+thành+công!+Vui+lòng+đăng+nhập.", status_code=303)


@app.get("/forgot-password", response_class=HTMLResponse, tags=["Web Auth"])
def forgot_password_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="forgot_password.html",
        context={"step": "request", "error": None, "info": None, "demo_otp": None, "identifier": ""},
    )


@app.post("/forgot-password", response_class=HTMLResponse, tags=["Web Auth"])
def forgot_password_submit(
    request: Request,
    identifier: str = Form(...),
    db: Session = Depends(get_db),
):
    user, otp_code, sent_smtp = generate_password_reset_otp(db, identifier)
    if not user:
        return templates.TemplateResponse(
            request=request,
            name="forgot_password.html",
            context={
                "step": "request",
                "error": "Không tìm thấy tài khoản nào khớp với Email hoặc Tên đăng nhập vừa nhập.",
                "info": None,
                "demo_otp": None,
                "identifier": identifier,
            },
        )

    logger.info(f"Đã tạo mã OTP khôi phục mật khẩu cho tài khoản: {user.username}")
    info_msg = (
        f"Đã gửi mã OTP 6 chữ số tới hộp thư {user.email}. Vui lòng kiểm tra email."
        if sent_smtp
        else f"Hệ thống đã sinh mã OTP khôi phục cho tài khoản {user.username} ({user.email})."
    )
    return templates.TemplateResponse(
        request=request,
        name="forgot_password.html",
        context={
            "step": "reset",
            "error": None,
            "info": info_msg,
            "demo_otp": None if sent_smtp else otp_code,
            "identifier": user.email,
        },
    )


@app.post("/reset-password", response_class=HTMLResponse, tags=["Web Auth"])
def reset_password_submit(
    request: Request,
    identifier: str = Form(...),
    otp_code: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db),
):
    if len(new_password) < 6:
        return templates.TemplateResponse(
            request=request,
            name="forgot_password.html",
            context={
                "step": "reset",
                "error": "Mật khẩu mới phải có tối thiểu 6 ký tự.",
                "info": None,
                "demo_otp": otp_code,
                "identifier": identifier,
            },
        )
    if new_password != confirm_password:
        return templates.TemplateResponse(
            request=request,
            name="forgot_password.html",
            context={
                "step": "reset",
                "error": "Xác nhận mật khẩu mới không khớp.",
                "info": None,
                "demo_otp": otp_code,
                "identifier": identifier,
            },
        )

    ok, message = reset_password_with_otp(db, identifier, otp_code, new_password)
    if not ok:
        return templates.TemplateResponse(
            request=request,
            name="forgot_password.html",
            context={
                "step": "reset",
                "error": message,
                "info": None,
                "demo_otp": None,
                "identifier": identifier,
            },
        )

    logger.info(f"Đặt lại mật khẩu thành công cho: {identifier}")
    return RedirectResponse(url="/login?msg=Đặt+lại+mật+khẩu+thành+công!+Hãy+đăng+nhập.", status_code=303)


@app.get("/logout", tags=["Web Auth"])
def logout():
    response = RedirectResponse(url="/login?msg=Đã+đăng+xuất+khỏi+hệ+thống.", status_code=303)
    response.delete_cookie(COOKIE_NAME)
    return response


# ==========================================
# PHẦN 2: GIAO DIỆN WEB QUẢN LÝ, LỌC, THỐNG KÊ & AI STUDIO
# ==========================================
@app.get("/", response_class=HTMLResponse, tags=["Web Pages"])
@app.get("/orders", response_class=HTMLResponse, tags=["Web Pages"])
def view_orders_page(
    request: Request,
    q: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    customer_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_total: Optional[str] = None,
    max_total: Optional[str] = None,
    sort_by: str = "id_desc",
    page: int = 1,
    limit: int = 15,
    msg: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    min_val = parse_optional_int(min_total)
    max_val = parse_optional_int(max_total)

    if page < 1:
        page = 1

    filtered_q = apply_order_filters(
        db.query(models.Order),
        db=db,
        q=q,
        priority=priority,
        status=status,
        customer_id=customer_id,
        date_from=date_from,
        date_to=date_to,
        min_total=min_val,
        max_total=max_val,
    )

    total_orders = filtered_q.count()
    filtered_sum = filtered_q.with_entities(func.coalesce(func.sum(models.Order.total), 0)).scalar() or 0
    filtered_high = filtered_q.filter(models.Order.priority == "High").count()
    total_pages = max(1, (total_orders + limit - 1) // limit)
    if page > total_pages:
        page = total_pages
    skip = (page - 1) * limit

    sort_map = {
        "id_desc": models.Order.id.desc(),
        "date_desc": models.Order.order_date.desc(),
        "date_asc": models.Order.order_date.asc(),
        "total_desc": models.Order.total.desc(),
        "total_asc": models.Order.total.asc(),
    }
    order_clause = sort_map.get(sort_by, models.Order.id.desc())

    orders = (
        filtered_q.options(
            joinedload(models.Order.customer),
            joinedload(models.Order.items),
            joinedload(models.Order.logs),
        )
        .order_by(order_clause)
        .offset(skip)
        .limit(limit)
        .all()
    )

    customers = db.query(models.Customer).order_by(models.Customer.id.asc()).all()
    products = db.query(models.Product).order_by(models.Product.id.asc()).all()
    prod_map = {p.id: p for p in products}

    filter_params = {
        k: v
        for k, v in {
            "q": q or "",
            "priority": priority or "",
            "status": status or "",
            "customer_id": customer_id or "",
            "date_from": date_from or "",
            "date_to": date_to or "",
            "min_total": min_total or "",
            "max_total": max_total or "",
            "sort_by": sort_by,
        }.items()
        if v != ""
    }
    base_qs = urlencode(filter_params)

    return templates.TemplateResponse(
        request=request,
        name="orders.html",
        context={
            "active_nav": "orders",
            "current_user": current_user,
            "orders": orders,
            "customers": customers,
            "products": products,
            "prod_map": prod_map,
            "page": page,
            "total_pages": total_pages,
            "total_orders": total_orders,
            "filtered_sum": filtered_sum,
            "filtered_high": filtered_high,
            "filters": {
                "q": q or "",
                "priority": priority or "",
                "status": status or "",
                "customer_id": customer_id or "",
                "date_from": date_from or "",
                "date_to": date_to or "",
                "min_total": min_total or "",
                "max_total": max_total or "",
                "sort_by": sort_by,
            },
            "base_qs": base_qs,
            "msg": msg,
        },
    )


@app.get("/orders/new", response_class=HTMLResponse, tags=["Web Pages"])
def view_create_order_page(
    request: Request,
    msg: Optional[str] = None,
    error: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    customers = db.query(models.Customer).order_by(models.Customer.id.asc()).all()
    products = db.query(models.Product).order_by(models.Product.id.asc()).all()
    return templates.TemplateResponse(
        request=request,
        name="order_create.html",
        context={
            "active_nav": "order_new",
            "current_user": current_user,
            "customers": customers,
            "products": products,
            "msg": msg,
            "error": error,
        },
    )


@app.post("/web/orders", tags=["Web Pages"])
def create_order_from_web(
    background_tasks: BackgroundTasks,
    request: Request,
    customer_mode: str = Form("existing"),
    customer_id: Optional[str] = Form(None),
    new_customer_name: Optional[str] = Form(None),
    new_customer_mobile: Optional[str] = Form(None),
    new_customer_address: Optional[str] = Form(None),
    product_id: Optional[str] = Form(None),
    quantity: int = Form(1),
    price: int = Form(0),
    extra_product_id: Optional[str] = Form(None),
    extra_quantity: int = Form(1),
    product_ids: Optional[List[str]] = Form(None),
    quantities: Optional[List[int]] = Form(None),
    prices: Optional[List[int]] = Form(None),
    priority: str = Form("Auto"),
    status: str = Form("Pending"),
    note: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    # 1. Xử lý khách hàng (Chọn KH cũ hoặc Tạo nhanh KH mới ngay trên form)
    if customer_mode == "new":
        if not (new_customer_name and new_customer_name.strip()):
            raise HTTPException(status_code=400, detail="Vui lòng nhập họ tên khách hàng mới")
        cid = generate_next_id(db, models.Customer, "CUST", 4)
        customer = models.Customer(
            id=cid,
            name=new_customer_name.strip(),
            mobile=(new_customer_mobile or "0900000000").strip(),
            address=(new_customer_address or "Việt Nam").strip(),
        )
        db.add(customer)
        db.flush()
        resolved_customer_id = cid
    else:
        if not customer_id:
            raise HTTPException(status_code=400, detail="Vui lòng chọn khách hàng")
        customer = db.query(models.Customer).filter(models.Customer.id == customer_id).first()
        if customer is None:
            raise HTTPException(status_code=404, detail="Customer not found")
        resolved_customer_id = customer.id

    prod_map = get_product_lookup(db)
    items_to_create = []

    # 2. Hỗ trợ cả danh sách nhiều dòng sản phẩm (từ /orders/new) và form tạo nhanh (từ /orders)
    if product_ids:
        q_list = quantities or []
        p_list = prices or []
        for idx, pid in enumerate(product_ids):
            if not pid or not pid.strip():
                continue
            clean_pid = pid.strip()
            row_qty = max(1, int(q_list[idx])) if idx < len(q_list) else 1
            raw_price = int(p_list[idx]) if idx < len(p_list) else 0
            if raw_price <= 0 and clean_pid in prod_map:
                raw_price = prod_map[clean_pid].price
            items_to_create.append((clean_pid, row_qty, max(0, raw_price)))
    elif product_id:
        main_prod = prod_map.get(product_id)
        unit_price = main_prod.price if (main_prod and price <= 0) else price
        items_to_create.append((product_id, max(1, quantity), max(0, unit_price)))
        if extra_product_id and extra_product_id.strip() and extra_product_id in prod_map:
            ep = prod_map[extra_product_id]
            items_to_create.append((ep.id, max(1, extra_quantity), ep.price))

    if not items_to_create:
        raise HTTPException(status_code=400, detail="Đơn hàng cần có ít nhất 1 sản phẩm")

    total = sum(qty * pr for _, qty, pr in items_to_create)
    total_qty = sum(qty for _, qty, _ in items_to_create)

    # Ghép mô tả sản phẩm + ghi chú để AI phân loại tự động nếu chọn "Auto"
    desc_parts = []
    for pid, _, _ in items_to_create:
        if pid in prod_map:
            desc_parts.append(f"{prod_map[pid].name} - {prod_map[pid].description}")
        else:
            desc_parts.append(pid)
    if note and note.strip():
        desc_parts.append(note.strip())
    full_desc = ". ".join(desc_parts)

    final_priority = priority
    if priority == "Auto" or priority not in ("High", "Medium", "Low"):
        pred = predict_order_priority(full_desc, total=total, quantity=total_qty)
        final_priority = pred["predicted_priority"]

    final_status = status if status in ("Pending", "Processing", "Shipped", "Completed", "Cancelled") else "Pending"
    order_id = generate_next_id(db, models.Order, "ORD", 5)
    next_item_num = int(generate_next_id(db, models.OrderItem, "ITEM", 5).split("-")[-1])

    new_order = models.Order(
        id=order_id,
        customer_id=resolved_customer_id,
        total=total,
        order_date=datetime.now(),
        priority=final_priority,
        status=final_status,
        note=note.strip() if note and note.strip() else None,
    )
    db.add(new_order)
    db.flush()

    for idx, (pid, qty, pr) in enumerate(items_to_create):
        db.add(
            models.OrderItem(
                id=f"ITEM-{next_item_num + idx:05d}",
                order_id=order_id,
                product_id=pid,
                quantity=qty,
                price=pr,
            )
        )

    db.commit()
    sync_db_to_local_csv(db)
    logger.info(f"Tạo đơn hàng mới {order_id} | Customer={resolved_customer_id} | Priority={final_priority} | Total={total:,}đ")

    # Module 3: Tự động kích hoạt BackgroundTasks soạn thảo email cho đơn hàng High Priority
    if final_priority == "High":
        background_tasks.add_task(background_draft_email_for_order, order_id)
        msg = f"Đã tạo đơn {order_id} (AI phân loại: High) & kích hoạt BackgroundTask soạn email VIP!"
    else:
        msg = f"Đã tạo đơn hàng {order_id} thành công (Mức ưu tiên: {final_priority})."

    return RedirectResponse(url=f"/orders/{order_id}?msg={urlencode({'m': msg})[2:]}", status_code=303)


@app.get("/orders/{order_id}", response_class=HTMLResponse, tags=["Web Pages"])
def view_order_detail_page(
    order_id: str,
    request: Request,
    msg: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    order = (
        db.query(models.Order)
        .options(
            joinedload(models.Order.customer),
            joinedload(models.Order.items),
            joinedload(models.Order.logs),
        )
        .filter(models.Order.id == order_id)
        .first()
    )
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng")

    prod_map = get_product_lookup(db)
    full_desc = compose_order_description(order, prod_map)
    total_qty = sum(i.quantity for i in order.items) or 1

    # Thống kê lịch sử mua của khách hàng này để AI đánh giá chính xác hơn
    cust_orders = db.query(models.Order).filter(models.Order.customer_id == order.customer_id).all()
    cust_order_count = len(cust_orders)
    cust_spent = sum(o.total for o in cust_orders if o.status != "Cancelled")

    evaluation = evaluate_order_intelligence(
        product_description=full_desc,
        total=order.total,
        quantity=total_qty,
        customer_order_count=cust_order_count,
        customer_total_spent=cust_spent,
    )

    order_pids = [i.product_id for i in order.items]
    recommendations = recommend_products(purchased_product_ids=order_pids, top_k=4)

    return templates.TemplateResponse(
        request=request,
        name="order_detail.html",
        context={
            "active_nav": "orders",
            "current_user": current_user,
            "order": order,
            "prod_map": prod_map,
            "full_desc": full_desc,
            "cust_order_count": cust_order_count,
            "cust_spent": cust_spent,
            "evaluation": evaluation,
            "recommendations": recommendations,
            "msg": msg,
        },
    )


@app.post("/web/orders/{order_id}/update", tags=["Web Pages"])
def update_order_from_web(
    order_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    status: str = Form(...),
    priority: str = Form(...),
    note: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    if not get_current_user_optional(request, db):
        return RedirectResponse(url="/login", status_code=303)

    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    prev_priority = order.priority
    order.status = status
    order.priority = priority
    order.note = note.strip() if note and note.strip() else None
    db.commit()
    sync_db_to_local_csv(db)

    if priority == "High" and prev_priority != "High":
        background_tasks.add_task(background_draft_email_for_order, order.id)

    return RedirectResponse(
        url=f"/orders/{order_id}?msg=Đã+cập+nhật+trạng+thái+và+độ+ưu+tiên+đơn+hàng.",
        status_code=303,
    )


@app.post("/web/orders/{order_id}/draft-email", tags=["Web Pages"])
def trigger_ai_email_from_web(
    order_id: str,
    background_tasks: BackgroundTasks,
    request: Request,
    db: Session = Depends(get_db),
):
    if not get_current_user_optional(request, db):
        return RedirectResponse(url="/login", status_code=303)

    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")

    background_tasks.add_task(background_draft_email_for_order, order_id)
    return RedirectResponse(
        url=f"/orders/{order_id}?msg=Đã+chạy+BackgroundTask+soạn+thảo+Email+phản+hồi+vào+OrderLogs!",
        status_code=303,
    )


@app.post("/web/orders/{order_id}/delete", tags=["Web Pages"])
def delete_order_from_web(order_id: str, request: Request, db: Session = Depends(get_db)):
    if not get_current_user_optional(request, db):
        return RedirectResponse(url="/login", status_code=303)

    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if order:
        db.delete(order)
        db.commit()
        sync_db_to_local_csv(db)
        logger.info(f"Đã xóa đơn hàng {order_id}")
    return RedirectResponse(url="/orders?msg=Đã+xóa+đơn+hàng+thành+công.", status_code=303)


@app.get("/dashboard", response_class=HTMLResponse, tags=["Web Pages"])
def view_dashboard_page(
    request: Request,
    year: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    stats = compute_dashboard_statistics(db, year=year)
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "active_nav": "dashboard",
            "current_user": current_user,
            "stats": stats,
            "selected_year": year or "all",
        },
    )


@app.get("/customers", response_class=HTMLResponse, tags=["Web Pages"])
def view_customers_page(
    request: Request,
    q: Optional[str] = None,
    page: int = 1,
    limit: int = 20,
    msg: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    cust_q = db.query(models.Customer)
    if q and q.strip():
        kw = f"%{q.strip()}%"
        cust_q = cust_q.filter(
            or_(
                models.Customer.id.ilike(kw),
                models.Customer.name.ilike(kw),
                models.Customer.mobile.ilike(kw),
                models.Customer.address.ilike(kw),
            )
        )

    total_customers = cust_q.count()
    total_pages = max(1, (total_customers + limit - 1) // limit)
    page = max(1, min(page, total_pages))
    customers = (
        cust_q.options(joinedload(models.Customer.orders))
        .order_by(models.Customer.id.desc())
        .offset((page - 1) * limit)
        .limit(limit)
        .all()
    )
    products = db.query(models.Product).order_by(models.Product.id.asc()).all()

    return templates.TemplateResponse(
        request=request,
        name="customers.html",
        context={
            "active_nav": "customers",
            "current_user": current_user,
            "customers": customers,
            "products": products,
            "q": q or "",
            "page": page,
            "total_pages": total_pages,
            "total_customers": total_customers,
            "msg": msg,
        },
    )


@app.post("/web/customers", tags=["Web Pages"])
def create_customer_from_web(
    request: Request,
    name: str = Form(...),
    mobile: str = Form(...),
    address: str = Form(...),
    db: Session = Depends(get_db),
):
    if not get_current_user_optional(request, db):
        return RedirectResponse(url="/login", status_code=303)

    cid = generate_next_id(db, models.Customer, "CUST", 4)
    new_cust = models.Customer(
        id=cid,
        name=name.strip(),
        mobile=mobile.strip(),
        address=address.strip(),
    )
    db.add(new_cust)
    db.commit()
    sync_db_to_local_csv(db)
    return RedirectResponse(url=f"/customers?msg=Đã+thêm+khách+hàng+{cid}+thành+công!", status_code=303)


@app.get("/export/orders.csv", tags=["Web Pages"])
def export_orders_csv(
    request: Request,
    q: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    customer_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_total: Optional[str] = None,
    max_total: Optional[str] = None,
    db: Session = Depends(get_db),
):
    if not get_current_user_optional(request, db):
        return RedirectResponse(url="/login", status_code=303)

    query = apply_order_filters(
        db.query(models.Order),
        db=db,
        q=q,
        priority=priority,
        status=status,
        customer_id=customer_id,
        date_from=date_from,
        date_to=date_to,
        min_total=parse_optional_int(min_total),
        max_total=parse_optional_int(max_total),
    )
    orders = (
        query.options(joinedload(models.Order.customer), joinedload(models.Order.items))
        .order_by(models.Order.id.desc())
        .all()
    )
    prod_map = get_product_lookup(db)

    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM để mở trực tiếp bằng Microsoft Excel không lỗi tiếng Việt
    writer = csv.writer(buf)
    writer.writerow([
        "order_id",
        "customer_id",
        "customer_name",
        "mobile",
        "products",
        "total",
        "order_date",
        "priority",
        "status",
        "note",
    ])
    for o in orders:
        prods_str = "; ".join(
            f"{prod_map[i.product_id].name if i.product_id in prod_map else i.product_id} (x{i.quantity})"
            for i in o.items
        )
        writer.writerow([
            o.id,
            o.customer_id,
            o.customer.name if o.customer else "",
            o.customer.mobile if o.customer else "",
            prods_str,
            o.total,
            o.order_date.strftime("%Y-%m-%d %H:%M:%S"),
            o.priority,
            o.status,
            o.note or "",
        ])

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=ita203_orders_export.csv"},
    )


@app.get("/ai-studio", response_class=HTMLResponse, tags=["Web Pages"])
def view_ai_studio_page(
    request: Request,
    msg: Optional[str] = None,
    db: Session = Depends(get_db),
):
    current_user = get_current_user_optional(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=303)

    metrics = get_model_evaluation_metrics()
    products = db.query(models.Product).order_by(models.Product.id.asc()).all()
    customers = db.query(models.Customer).order_by(models.Customer.id.asc()).limit(100).all()
    recent_logs = (
        db.query(models.OrderLog)
        .order_by(models.OrderLog.id.desc())
        .limit(12)
        .all()
    )

    return templates.TemplateResponse(
        request=request,
        name="ai_studio.html",
        context={
            "active_nav": "ai_studio",
            "current_user": current_user,
            "metrics": metrics,
            "products": products,
            "customers": customers,
            "recent_logs": recent_logs,
            "api_key_demo": APP_API_KEY,
            "msg": msg,
        },
    )


# ==========================================
# PHẦN 3: REST API — THỐNG KÊ, AI DỰ ĐOÁN, ĐÁNH GIÁ, GỢI Ý (CÓ XÁC THỰC API KEY / SESSION)
# ==========================================
@app.get("/health", tags=["System"])
def health_check():
    ensure_system_initialized()
    try:
        db = SessionLocal()
        try:
            counts = {
                "products": db.query(models.Product).count(),
                "customers": db.query(models.Customer).count(),
                "orders": db.query(models.Order).count(),
                "order_items": db.query(models.OrderItem).count(),
            }
        finally:
            db.close()
        return {
            "status": "ok",
            "database": "connected",
            "counts": counts,
            "service": "ITA203 SmartOrder AI v2.0",
        }
    except Exception as e:
        return {"status": "degraded", "database_error": str(e), "service": "ITA203 SmartOrder AI v2.0"}


@app.get("/api/stats", tags=["Statistics & Charts"])
def api_get_statistics(year: Optional[str] = None, db: Session = Depends(get_db)):
    return compute_dashboard_statistics(db, year=year)


@app.post("/api/ai/predict", tags=["AI Models (Predict / Evaluate / Recommend)"])
def api_predict_priority(
    body: schemas.PriorityPredictRequest,
    auth: dict = Depends(require_api_key_or_user),
):
    logger.info(f"Gọi API /api/ai/predict bởi {auth['actor']}")
    primary = predict_order_priority(
        body.product_description,
        total=body.total or 0,
        quantity=body.quantity or 1,
    )
    all_models = predict_across_all_models(
        body.product_description,
        total=body.total or 0,
        quantity=body.quantity or 1,
    )
    return {"primary": primary, "model_comparison": all_models}


@app.post("/api/ai/evaluate", tags=["AI Models (Predict / Evaluate / Recommend)"])
def api_evaluate_order(
    body: schemas.OrderEvaluateRequest,
    auth: dict = Depends(require_api_key_or_user),
):
    logger.info(f"Gọi API /api/ai/evaluate bởi {auth['actor']}")
    return evaluate_order_intelligence(
        product_description=body.product_description,
        total=body.total,
        quantity=body.quantity,
        customer_order_count=body.customer_order_count,
    )


@app.get("/api/ai/metrics", tags=["AI Models (Predict / Evaluate / Recommend)"])
def api_get_ml_metrics():
    return get_model_evaluation_metrics()


@app.post("/api/ai/retrain", tags=["AI Models (Predict / Evaluate / Recommend)"])
def api_retrain_models(auth: dict = Depends(require_api_key_or_user)):
    logger.info(f"Kích hoạt huấn luyện lại mô hình ML (.pkl) bởi {auth['actor']}")
    metrics = retrain_all_models()
    return {"message": "Đã huấn luyện và cập nhật file .pkl thành công!", "metrics": metrics}


@app.post("/api/ai/recommend", tags=["AI Models (Predict / Evaluate / Recommend)"])
def api_recommend_products(
    body: schemas.RecommendRequest,
    db: Session = Depends(get_db),
):
    purchased_ids = []
    customer_info = None
    if body.customer_id:
        cust = db.query(models.Customer).filter(models.Customer.id == body.customer_id).first()
        if cust:
            customer_info = {"id": cust.id, "name": cust.name}
            rows = (
                db.query(models.OrderItem.product_id)
                .join(models.Order, models.Order.id == models.OrderItem.order_id)
                .filter(models.Order.customer_id == body.customer_id)
                .distinct()
                .all()
            )
            purchased_ids = [r[0] for r in rows]

    recs = recommend_products(
        product_id=body.product_id,
        purchased_product_ids=purchased_ids,
        query_text=body.query_text,
        top_k=body.top_k,
    )
    return {
        "customer": customer_info,
        "purchased_history": purchased_ids,
        "recommendations": recs,
    }


@app.get("/api/logs", response_model=List[schemas.OrderLogResponse], tags=["Order Logs & Security"])
def api_get_order_logs(
    limit: int = 20,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    return db.query(models.OrderLog).order_by(models.OrderLog.id.desc()).limit(limit).all()


@app.get("/api/secure/verify-key", tags=["Order Logs & Security"])
def api_verify_strict_key(api_key: str = Depends(verify_strict_api_key)):
    """Endpoint kiểm tra xác thực bắt buộc bằng header X-API-Key (chuẩn tiêu chí Y4)."""
    return {"status": "authorized", "message": "Xác thực X-API-Key hợp lệ!"}


@app.post("/api/secure/seed-sample-orders", tags=["Order Logs & Security"])
def api_seed_sample_orders(api_key: str = Depends(verify_strict_api_key)):
    """Đồng bộ toàn bộ 1.000+ đơn hàng mẫu từ CSV vào Database (yêu cầu X-API-Key)."""
    ok = ensure_schema_and_seed(auto_import_csv_if_empty=True)
    db = SessionLocal()
    try:
        counts = {
            "customers": db.query(models.Customer).count(),
            "orders": db.query(models.Order).count(),
            "order_items": db.query(models.OrderItem).count(),
        }
    finally:
        db.close()
    return {"seeded": ok, "counts": counts}


# ==========================================
# PHẦN 4: REST API CRUD — PRODUCTS, CUSTOMERS, ORDERS
# ==========================================
@app.get("/api/products", response_model=List[schemas.ProductResponse], tags=["Products"])
def get_products(db: Session = Depends(get_db)):
    return db.query(models.Product).order_by(models.Product.id.asc()).all()


@app.get("/api/customers", response_model=List[schemas.CustomerResponse], tags=["Customers"])
def get_customers(q: Optional[str] = None, skip: int = 0, limit: int = 20, db: Session = Depends(get_db)):
    query = db.query(models.Customer)
    if q and q.strip():
        kw = f"%{q.strip()}%"
        query = query.filter(
            or_(
                models.Customer.name.ilike(kw),
                models.Customer.mobile.ilike(kw),
                models.Customer.address.ilike(kw),
            )
        )
    return query.order_by(models.Customer.id.asc()).offset(skip).limit(limit).all()


@app.get("/api/customers/{customer_id}", response_model=schemas.CustomerResponse, tags=["Customers"])
def get_customer_by_id(customer_id: str, db: Session = Depends(get_db)):
    customer = db.query(models.Customer).filter(models.Customer.id == customer_id).first()
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found")
    return customer


@app.post("/api/customers", response_model=schemas.CustomerResponse, status_code=201, tags=["Customers"])
def create_customer(
    customer_in: schemas.CustomerCreate,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    new_customer = models.Customer(
        id=generate_next_id(db, models.Customer, "CUST", 4),
        **customer_in.model_dump(),
    )
    db.add(new_customer)
    db.commit()
    sync_db_to_local_csv(db)
    db.refresh(new_customer)
    return new_customer


@app.get("/api/orders", response_model=List[schemas.OrderResponse], tags=["Orders"])
def get_orders(
    q: Optional[str] = None,
    priority: Optional[str] = None,
    status: Optional[str] = None,
    customer_id: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    min_total: Optional[int] = None,
    max_total: Optional[int] = None,
    skip: int = 0,
    limit: int = Query(15, le=100),
    db: Session = Depends(get_db),
):
    query = apply_order_filters(
        db.query(models.Order),
        db=db,
        q=q,
        priority=priority,
        status=status,
        customer_id=customer_id,
        date_from=date_from,
        date_to=date_to,
        min_total=min_total,
        max_total=max_total,
    )
    return (
        query.options(
            joinedload(models.Order.customer),
            joinedload(models.Order.items),
            joinedload(models.Order.logs),
        )
        .order_by(models.Order.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


@app.get("/api/orders/{order_id}", response_model=schemas.OrderResponse, tags=["Orders"])
def get_order_by_id(order_id: str, db: Session = Depends(get_db)):
    order = (
        db.query(models.Order)
        .options(
            joinedload(models.Order.customer),
            joinedload(models.Order.items),
            joinedload(models.Order.logs),
        )
        .filter(models.Order.id == order_id)
        .first()
    )
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return order


@app.get("/api/orders/{order_id}/items", response_model=List[schemas.OrderItemResponse], tags=["Order Items"])
def get_order_items(order_id: str, db: Session = Depends(get_db)):
    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return db.query(models.OrderItem).filter(models.OrderItem.order_id == order_id).all()


@app.post("/api/orders", response_model=schemas.OrderResponse, status_code=201, tags=["Orders"])
def create_order(
    order_in: schemas.OrderCreate,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    customer = db.query(models.Customer).filter(models.Customer.id == order_in.customer_id).first()
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found")

    prod_map = get_product_lookup(db)
    order_id = generate_next_id(db, models.Order, "ORD", 5)

    resolved_items = []
    for item in order_in.items:
        unit_price = item.price
        if unit_price <= 0 and item.product_id in prod_map:
            unit_price = prod_map[item.product_id].price
        resolved_items.append((item.product_id, item.quantity, unit_price))

    computed_total = (
        sum(q * p for _, q, p in resolved_items)
        if resolved_items
        else (order_in.total or 0)
    )
    total_qty = sum(q for _, q, _ in resolved_items) or 1

    final_priority = order_in.priority
    if final_priority == "Auto" or final_priority not in ("High", "Medium", "Low"):
        desc_parts = [
            f"{prod_map[pid].name} - {prod_map[pid].description}" if pid in prod_map else pid
            for pid, _, _ in resolved_items
        ]
        if order_in.note:
            desc_parts.append(order_in.note)
        pred = predict_order_priority(". ".join(desc_parts), total=computed_total, quantity=total_qty)
        final_priority = pred["predicted_priority"]

    new_order = models.Order(
        id=order_id,
        customer_id=order_in.customer_id,
        total=computed_total,
        order_date=datetime.now(),
        priority=final_priority,
        status=order_in.status,
        note=order_in.note,
    )
    db.add(new_order)
    db.flush()

    next_item_num = int(generate_next_id(db, models.OrderItem, "ITEM", 5).split("-")[-1])
    for idx, (pid, qty, pr) in enumerate(resolved_items):
        db.add(
            models.OrderItem(
                id=f"ITEM-{next_item_num + idx:05d}",
                order_id=order_id,
                product_id=pid,
                quantity=qty,
                price=pr,
            )
        )

    db.commit()
    sync_db_to_local_csv(db)
    db.refresh(new_order)

    if final_priority == "High":
        background_tasks.add_task(background_draft_email_for_order, order_id)

    return new_order


@app.post("/api/orders/{order_id}/draft-email", tags=["Orders"])
def api_trigger_order_email(
    order_id: str,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    background_tasks.add_task(background_draft_email_for_order, order_id)
    return {"message": f"Đã đưa tác vụ soạn thảo email cho đơn {order_id} vào BackgroundTasks."}


@app.put("/api/orders/{order_id}", response_model=schemas.OrderResponse, tags=["Orders"])
def update_order(
    order_id: str,
    order_in: schemas.OrderUpdate,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")

    prev_priority = order.priority
    if order_in.customer_id is not None:
        customer = db.query(models.Customer).filter(models.Customer.id == order_in.customer_id).first()
        if customer is None:
            raise HTTPException(status_code=404, detail="Customer not found")
        order.customer_id = order_in.customer_id
    if order_in.total is not None:
        order.total = order_in.total
    if order_in.priority is not None:
        order.priority = order_in.priority
    if order_in.status is not None:
        order.status = order_in.status
    if order_in.note is not None:
        order.note = order_in.note

    db.commit()
    sync_db_to_local_csv(db)
    db.refresh(order)

    if order.priority == "High" and prev_priority != "High":
        background_tasks.add_task(background_draft_email_for_order, order_id)

    return order


@app.delete("/api/orders/{order_id}", tags=["Orders"])
def delete_order(
    order_id: str,
    auth: dict = Depends(require_api_key_or_user),
    db: Session = Depends(get_db),
):
    order = db.query(models.Order).filter(models.Order.id == order_id).first()
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")

    db.delete(order)
    db.commit()
    sync_db_to_local_csv(db)
    return {"message": f"Đã xóa đơn hàng {order_id} và dữ liệu liên quan thành công"}
