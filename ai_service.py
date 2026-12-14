import json
import logging
import os
import pickle
from typing import List, Optional

import httpx
from sklearn.metrics.pairwise import cosine_similarity

import models
from database import BASE_DIR, SessionLocal
from train_model import (
    PRODUCT_CATALOG,
    get_writable_ml_dir,
    train_and_evaluate_priority_models,
    train_recommender_model,
)

logger = logging.getLogger("ita203_app")

BUNDLED_ML_DIR = os.path.join(BASE_DIR, "ml_models")

_priority_bundle = None
_eval_metrics = None
_recommender_bundle = None


def _resolve_model_file(filename: str) -> Optional[str]:
    writable_path = os.path.join(get_writable_ml_dir(), filename)
    if os.path.exists(writable_path):
        return writable_path
    bundled_path = os.path.join(BUNDLED_ML_DIR, filename)
    if os.path.exists(bundled_path):
        return bundled_path
    return None


def ensure_models_loaded(force_reload: bool = False):
    """Đảm bảo các file .pkl tương thích với hệ điều hành/Python hiện tại và được nạp sẵn vào bộ nhớ."""
    global _priority_bundle, _eval_metrics, _recommender_bundle

    writable_dir = get_writable_ml_dir()

    if force_reload or _priority_bundle is None or _eval_metrics is None:
        p_path = _resolve_model_file("priority_model.pkl")
        m_path = _resolve_model_file("evaluation_metrics.json")
        loaded_ok = False
        if p_path and m_path:
            try:
                with open(p_path, "rb") as f:
                    bundle = pickle.load(f)
                # Kiểm tra chạy thử 1 câu để chắc chắn ABI Cython tương thích giữa Windows/Linux
                bundle["pipeline"].predict(["Kiểm tra tương thích model"])
                with open(m_path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                _priority_bundle = bundle
                _eval_metrics = metrics
                loaded_ok = True
                logger.info(f"Đã load ML model từ {p_path} ({_priority_bundle['best_model_name']})")
            except Exception as e:
                logger.warning(f"Model .pkl cần đồng bộ lại với môi trường Python hiện tại ({e}), đang huấn luyện lại...")

        if not loaded_ok:
            train_and_evaluate_priority_models(target_dir=writable_dir)
            with open(os.path.join(writable_dir, "priority_model.pkl"), "rb") as f:
                _priority_bundle = pickle.load(f)
            with open(os.path.join(writable_dir, "evaluation_metrics.json"), "r", encoding="utf-8") as f:
                _eval_metrics = json.load(f)
            logger.info(f"Đã huấn luyện & load ML model mới tại {writable_dir}")

    if force_reload or _recommender_bundle is None:
        r_path = _resolve_model_file("recommender.pkl")
        rec_ok = False
        if r_path:
            try:
                with open(r_path, "rb") as f:
                    rec_bundle = pickle.load(f)
                rec_bundle["tfidf_vectorizer"].transform(["laptop"])
                _recommender_bundle = rec_bundle
                rec_ok = True
                logger.info(f"Đã load Recommender model từ {r_path}")
            except Exception as e:
                logger.warning(f"Recommender .pkl cần đồng bộ lại ({e}), đang huấn luyện lại...")

        if not rec_ok:
            train_recommender_model(target_dir=writable_dir)
            with open(os.path.join(writable_dir, "recommender.pkl"), "rb") as f:
                _recommender_bundle = pickle.load(f)
            logger.info(f"Đã huấn luyện & load Recommender model mới tại {writable_dir}")


def retrain_all_models() -> dict:
    writable_dir = get_writable_ml_dir()
    train_and_evaluate_priority_models(target_dir=writable_dir)
    train_recommender_model(target_dir=writable_dir)
    ensure_models_loaded(force_reload=True)
    return _eval_metrics


# ==========================================
# 1. MÔ HÌNH DỰ ĐOÁN (PREDICTION)
# ==========================================
def predict_order_priority(
    product_description: str,
    total: int = 0,
    quantity: int = 1,
    model_choice: Optional[str] = None,
) -> dict:
    ensure_models_loaded()
    clean_text = (product_description or "").strip()
    if not clean_text:
        clean_text = "Đơn hàng tiêu chuẩn"

    all_pipes = _priority_bundle.get("all_pipelines", {})
    if model_choice and model_choice in all_pipes:
        chosen_name = model_choice
        pipe = all_pipes[model_choice]
    else:
        chosen_name = _priority_bundle["best_model_name"]
        pipe = _priority_bundle["pipeline"]

    pred_label = str(pipe.predict([clean_text])[0])
    classes = list(pipe.classes_)
    raw_probs = pipe.predict_proba([clean_text])[0]
    prob_map = {str(cls): round(float(p) * 100, 2) for cls, p in zip(classes, raw_probs)}

    # Kết hợp tín hiệu giá trị đơn hàng nếu đơn có giá trị đột biến (>= 50 triệu VNĐ hoặc SL >= 5)
    adjustment_note = ""
    if total >= 50_000_000 and pred_label != "High":
        pred_label = "High"
        prob_map["High"] = max(prob_map.get("High", 0.0), 82.5)
        adjustment_note = " (Được nâng lên High do giá trị đơn hàng >= 50.000.000đ)"
    elif quantity >= 6 and total >= 25_000_000 and pred_label == "Low":
        pred_label = "Medium"
        adjustment_note = " (Điều chỉnh lên Medium do số lượng sản phẩm lớn)"

    confidence = prob_map.get(pred_label, round(float(max(raw_probs)) * 100, 2))

    reason_map = {
        "High": "Mô tả chứa đặc trưng sản phẩm cao cấp hoặc yêu cầu xử lý khẩn/VIP, cần ưu tiên kho & CSKH.",
        "Medium": "Đơn hàng thuộc nhóm thiết bị tiêu chuẩn và lịch giao vận thông thường.",
        "Low": "Đơn hàng phụ kiện nhỏ lẻ hoặc khách không yêu cầu giao gấp, có thể tối ưu ghép tuyến.",
    }

    return {
        "predicted_priority": pred_label,
        "confidence": confidence,
        "probabilities": {
            "High": prob_map.get("High", 0.0),
            "Medium": prob_map.get("Medium", 0.0),
            "Low": prob_map.get("Low", 0.0),
        },
        "model_name": chosen_name,
        "explanation": reason_map.get(pred_label, "") + adjustment_note,
    }


def predict_across_all_models(product_description: str, total: int = 0, quantity: int = 1) -> List[dict]:
    """Chạy dự đoán trên cả 3 mô hình (Random Forest, Logistic Regression, Decision Tree) để đối chiếu."""
    ensure_models_loaded()
    results = []
    for m_name in _priority_bundle.get("all_pipelines", {}).keys():
        results.append(predict_order_priority(product_description, total, quantity, model_choice=m_name))
    return results


# ==========================================
# 2. MÔ HÌNH ĐÁNH GIÁ (MODEL & ORDER EVALUATION)
# ==========================================
def get_model_evaluation_metrics() -> dict:
    ensure_models_loaded()
    return _eval_metrics


def evaluate_order_intelligence(
    product_description: str,
    total: int = 0,
    quantity: int = 1,
    customer_order_count: int = 0,
    customer_total_spent: int = 0,
) -> dict:
    """Đánh giá toàn diện đơn hàng bằng AI: Điểm ưu tiên (0-100), Phân khúc, Rủi ro & SLA khuyến nghị."""
    pred = predict_order_priority(product_description, total=total, quantity=quantity)
    probs = pred["probabilities"]

    # Tính điểm đánh giá tổng hợp (0 - 100)
    ml_component = probs.get("High", 0) * 0.55 + probs.get("Medium", 0) * 0.25
    value_component = min(30.0, (total / 40_000_000) * 30.0)
    loyalty_component = min(15.0, customer_order_count * 3.0 + (customer_total_spent / 100_000_000) * 8.0)
    score = round(min(100.0, max(12.0, ml_component + value_component + loyalty_component)), 1)

    if total >= 35_000_000:
        value_tier = "VIP / Giá trị rất cao"
    elif total >= 15_000_000:
        value_tier = "Giá trị cao"
    elif total >= 4_000_000:
        value_tier = "Tiêu chuẩn"
    else:
        value_tier = "Phổ thông / Phụ kiện"

    if score >= 70 or pred["predicted_priority"] == "High":
        sla = "Xử lý trong 2 giờ - Giao hỏa tốc / ưu tiên"
        risk_note = "Rủi ro trễ cam kết VIP hoặc hư hỏng hàng giá trị cao nếu không đóng gói chống sốc."
        actions = [
            "Gửi email xác nhận ưu tiên cho khách hàng ngay lập tức (BackgroundTasks AI).",
            "Ưu tiên xuất kho trước và dán tem hàng giá trị cao / dễ vỡ.",
            "Gọi điện xác nhận khung giờ nhận hàng trực tiếp với khách.",
        ]
    elif score >= 40 or pred["predicted_priority"] == "Medium":
        sla = "Xử lý trong 12-24 giờ - Giao tiêu chuẩn"
        risk_note = "Mức rủi ro thấp, kiểm tra kỹ số lượng & tem bảo hành trước khi bàn giao vận chuyển."
        actions = [
            "Đóng gói theo quy chuẩn tiêu chuẩn của kho.",
            "Bàn giao cho đối tác giao vận trong ca làm việc kế tiếp.",
            "Gợi ý sản phẩm phụ kiện mua kèm trong thông báo đơn hàng.",
        ]
    else:
        sla = "Xử lý trong 24-48 giờ - Giao tiết kiệm / ghép tuyến"
        risk_note = "Rủi ro vận hành thấp, phù hợp tối ưu chi phí vận chuyển theo lô."
        actions = [
            "Gom đơn theo tuyến giao hàng để tối ưu chi phí logistics.",
            "Gửi thông báo mã vận đơn tự động khi xuất kho.",
        ]

    return {
        "score": score,
        "grade": "A+ (Ưu tiên đặc biệt)" if score >= 75 else ("B (Tiêu chuẩn)" if score >= 45 else "C (Cơ bản)"),
        "predicted_priority": pred["predicted_priority"],
        "confidence": pred["confidence"],
        "value_tier": value_tier,
        "sla_recommendation": sla,
        "risk_assessment": risk_note,
        "recommended_actions": actions,
        "prediction_detail": pred,
    }


# ==========================================
# 3. MÔ HÌNH GỢI Ý SẢN PHẨM (HYBRID RECOMMENDER)
# ==========================================
def recommend_products(
    product_id: Optional[str] = None,
    purchased_product_ids: Optional[List[str]] = None,
    query_text: Optional[str] = None,
    top_k: int = 4,
) -> List[dict]:
    ensure_models_loaded()
    products = _recommender_bundle["products"]
    co_matrix = _recommender_bundle["co_matrix"]
    content_sim = _recommender_bundle["content_sim"]
    sales_qty = _recommender_bundle["product_sales_qty"]
    max_sales = max(sales_qty.values()) if sales_qty else 1

    # Trường hợp 1: Gợi ý theo nhu cầu văn bản tự nhiên (TF-IDF Cosine Similarity)
    if query_text and query_text.strip():
        tfidf = _recommender_bundle["tfidf_vectorizer"]
        tfidf_matrix = _recommender_bundle["tfidf_matrix"]
        pid_list = _recommender_bundle["pid_list"]
        q_vec = tfidf.transform([query_text.strip()])
        sims = cosine_similarity(q_vec, tfidf_matrix)[0]

        scored = []
        for idx, pid in enumerate(pid_list):
            sim_val = float(sims[idx])
            pop_val = sales_qty.get(pid, 0) / max_sales
            final_score = sim_val * 0.8 + pop_val * 0.2
            p = products[pid]
            reason = (
                f"Độ khớp nội dung TF-IDF cao ({sim_val*100:.1f}%) với nhu cầu tìm kiếm"
                if sim_val > 0.05
                else f"Sản phẩm bán chạy ({sales_qty.get(pid, 0)} chiếc đã bán)"
            )
            scored.append((final_score, sim_val, pid, p, reason, 0))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": pid,
                "name": p["name"],
                "category": p["category"],
                "description": p["description"],
                "price": p["price"],
                "match_score": round(min(99.0, max(55.0, f_score * 100 + 35)), 1),
                "co_purchase_count": co_cnt,
                "reason": reason,
            }
            for f_score, _, pid, p, reason, co_cnt in scored[:top_k]
        ]

    # Trường hợp 2: Gợi ý mua kèm theo 1 sản phẩm hoặc danh sách lịch sử mua của Khách hàng
    seed_pids = []
    if product_id and product_id in products:
        seed_pids.append(product_id)
    if purchased_product_ids:
        for pid in purchased_product_ids:
            if pid in products and pid not in seed_pids:
                seed_pids.append(pid)

    exclude_set = set(seed_pids)
    candidates = []

    for cand_id, p in products.items():
        if cand_id in exclude_set:
            continue

        if seed_pids:
            total_co = sum(co_matrix.get(s_id, {}).get(cand_id, 0) for s_id in seed_pids)
            max_co_for_seeds = max(
                1,
                max(
                    (sum(co_matrix.get(s_id, {}).get(other_id, 0) for s_id in seed_pids) for other_id in products if other_id not in exclude_set),
                    default=1,
                ),
            )
            co_norm = total_co / max_co_for_seeds
            sim_norm = max((content_sim.get(s_id, {}).get(cand_id, 0.0) for s_id in seed_pids), default=0.0)
            pop_norm = sales_qty.get(cand_id, 0) / max_sales

            hybrid_score = co_norm * 0.55 + sim_norm * 0.30 + pop_norm * 0.15
            match_pct = round(min(98.5, 62.0 + hybrid_score * 36.0), 1)

            if total_co > 0 and sim_norm > 0.08:
                reason = f"Mua chung {total_co} lần trong giỏ hàng thực tế & cùng hệ sinh thái sản phẩm"
            elif total_co > 0:
                reason = f"Thường được khách mua kèm ({total_co} đơn hàng kết hợp thực tế)"
            else:
                reason = f"Sản phẩm bổ trợ phù hợp trong danh mục {p['category']}"
        else:
            total_co = 0
            pop_norm = sales_qty.get(cand_id, 0) / max_sales
            hybrid_score = pop_norm
            match_pct = round(70.0 + pop_norm * 25.0, 1)
            reason = f"Top sản phẩm ưa chuộng ({sales_qty.get(cand_id, 0)} sản phẩm đã bán)"

        candidates.append((hybrid_score, match_pct, total_co, cand_id, p, reason))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": cand_id,
            "name": p["name"],
            "category": p["category"],
            "description": p["description"],
            "price": p["price"],
            "match_score": match_pct,
            "co_purchase_count": total_co,
            "reason": reason,
        }
        for _, match_pct, total_co, cand_id, p, reason in candidates[:top_k]
    ]


# ==========================================
# 4. LLM SOẠN THẢO EMAIL PHẢN HỒI TỰ ĐỘNG (MODULE 3 - BACKGROUND TASKS)
# ==========================================
def generate_priority_email_content(
    order_id: str,
    customer_name: str,
    items_summary: str,
    total_vnd: int,
    priority: str,
    note: Optional[str] = None,
) -> tuple[str, str, str]:
    """
    Trả về (ai_provider, subject, email_body).
    Ưu tiên gọi OpenAI API -> Gemini API -> Smart Fallback thông minh.
    """
    subject = f"[ITA203 SmartOrder] Xác nhận ưu tiên xử lý đơn hàng #{order_id} ({priority} Priority)"
    prompt = (
        f"Bạn là chuyên viên Chăm sóc Khách hàng VIP của hệ thống thương mại điện tử công nghệ ITA203.\n"
        f"Hãy soạn một email tiếng Việt lịch sự, chuyên nghiệp, ấm áp xác nhận xử lý ưu tiên cho đơn hàng sau:\n"
        f"- Mã đơn hàng: {order_id}\n"
        f"- Tên khách hàng: {customer_name}\n"
        f"- Sản phẩm đặt mua: {items_summary}\n"
        f"- Tổng thanh toán: {total_vnd:,} VNĐ\n"
        f"- Mức độ ưu tiên: {priority}\n"
        f"- Ghi chú đơn hàng: {note or 'Không có'}\n"
        f"Yêu cầu: Nêu rõ cam kết bàn giao vận chuyển ưu tiên trong 2 giờ, chính sách bảo hành chính hãng và hotline hỗ trợ 1900-2030. Không dài quá 180 từ."
    )

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key and not openai_key.startswith("sk-your-"):
        try:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {"role": "system", "content": "Bạn là trợ lý CSKH chuyên nghiệp của ITA203 SmartOrder."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.6,
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            body = resp.json()["choices"][0]["message"]["content"].strip()
            logger.info(f"Đã soạn email tự động bằng OpenAI API cho đơn {order_id}")
            return "openai", subject, body
        except Exception as e:
            logger.error(f"Lỗi gọi OpenAI API cho đơn {order_id}: {e}")

    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    if gemini_key and not gemini_key.startswith("your-"):
        try:
            model_name = os.getenv("LLM_MODEL", "gemini-2.0-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
            resp = httpx.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            body = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            logger.info(f"Đã soạn email tự động bằng Gemini API cho đơn {order_id}")
            return "gemini", subject, body
        except Exception as e:
            logger.error(f"Lỗi gọi Gemini API cho đơn {order_id}: {e}")

    # Chế độ Smart Fallback thông minh khi chưa cấu hình API Key trả phí
    note_line = f"\n• Ghi chú yêu cầu riêng: {note}" if note else ""
    fallback_body = (
        f"Kính gửi Quý khách {customer_name},\n\n"
        f"Hệ thống ITA203 SmartOrder trân trọng cảm ơn Quý khách đã tin tưởng đặt hàng! "
        f"Hệ thống AI của chúng tôi đã phân loại đơn hàng #{order_id} vào nhóm ƯU TIÊN CAO ({priority} Priority) "
        f"và chuyển thẳng tới bộ phận điều phối kho VIP.\n\n"
        f"Thông tin chi tiết đơn hàng:\n"
        f"• Mã đơn hàng: {order_id}\n"
        f"• Sản phẩm: {items_summary}\n"
        f"• Tổng giá trị: {total_vnd:,} VNĐ{note_line}\n\n"
        f"Cam kết dịch vụ ưu tiên:\n"
        f"1. Đơn hàng được kiểm định kỹ thuật, đóng gói chống sốc chuyên dụng và xuất kho trong vòng 02 giờ.\n"
        f"2. Bảo hành chính hãng 100%, hỗ trợ kỹ thuật tận nơi.\n"
        f"3. Chuyên viên giao nhận sẽ liên hệ trực tiếp trước 30 phút khi giao tới địa chỉ của Quý khách.\n\n"
        f"Nếu cần hỗ trợ khẩn, Quý khách vui lòng liên hệ Hotline VIP 1900-2030.\n\n"
        f"Trân trọng,\n"
        f"Đội ngũ Chăm sóc Khách hàng VIP - ITA203 SmartOrder AI"
    )
    return "smart_ai_fallback", subject, fallback_body


def background_draft_email_for_order(order_id: str):
    """Hàm thực thi trong FastAPI BackgroundTasks, lưu kết quả vào bảng OrderLogs."""
    db = SessionLocal()
    try:
        order = db.query(models.Order).filter(models.Order.id == order_id).first()
        if not order:
            logger.warning(f"BackgroundTask: Không tìm thấy đơn hàng {order_id}")
            return

        customer_name = order.customer.name if order.customer else order.customer_id
        prod_Lookup = {
            p.id: p.name for p in db.query(models.Product).all()
        } or {p["id"]: p["name"] for p in PRODUCT_CATALOG}

        item_parts = []
        for item in order.items:
            p_name = prod_Lookup.get(item.product_id, item.product_id)
            item_parts.append(f"{p_name} ({item.product_id}) x{item.quantity}")
        items_summary = ", ".join(item_parts) if item_parts else "Sản phẩm công nghệ"

        provider, subject, content = generate_priority_email_content(
            order_id=order.id,
            customer_name=customer_name,
            items_summary=items_summary,
            total_vnd=order.total,
            priority=order.priority,
            note=order.note,
        )

        log_entry = models.OrderLog(
            order_id=order.id,
            action_type="AUTO_EMAIL_HIGH" if order.priority == "High" else "MANUAL_AI_EMAIL",
            ai_provider=provider,
            subject=subject,
            content=content,
            status="completed",
        )
        db.add(log_entry)
        db.commit()
        logger.info(f"BackgroundTask hoàn tất: Đã lưu email phản hồi vào OrderLogs cho đơn {order.id} ({provider})")
    except Exception as e:
        db.rollback()
        logger.error(f"BackgroundTask lỗi khi soạn email đơn {order_id}: {e}")
    finally:
        db.close()
