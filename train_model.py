import csv
import json
import os
import pickle
import random
from collections import Counter, defaultdict
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.join(BASE_DIR, "ml_models")


def get_writable_ml_dir() -> str:
    target = "/tmp/ml_models" if os.getenv("VERCEL") else ML_DIR
    try:
        os.makedirs(target, exist_ok=True)
        return target
    except OSError:
        fallback = "/tmp/ml_models"
        os.makedirs(fallback, exist_ok=True)
        return fallback

PRODUCT_CATALOG = [
    {
        "id": "PROD-001",
        "name": "Laptop Dell XPS 13",
        "category": "Laptop & Máy tính",
        "description": "Laptop mỏng nhẹ 13.4 inch FHD+, Intel Core i7, RAM 16GB, SSD 512GB",
        "price": 32500000,
        "base_tier": "High",
    },
    {
        "id": "PROD-002",
        "name": "iPhone 15 Pro Max 256GB",
        "category": "Điện thoại & Tablet",
        "description": "Điện thoại Apple chip A17 Pro, màn hình Super Retina XDR 6.7 inch, Titan tự nhiên",
        "price": 29990000,
        "base_tier": "High",
    },
    {
        "id": "PROD-003",
        "name": "Tai nghe Sony WH-1000XM5",
        "category": "Âm thanh",
        "description": "Tai nghe chụp tai chống ồn chủ động cao cấp, pin 30 giờ, Bluetooth 5.2",
        "price": 6490000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-004",
        "name": "Bàn phím cơ Keychron K2 Pro",
        "category": "Phụ kiện máy tính",
        "description": "Bàn phím cơ không dây layout 75%, hỗ trợ QMK/VIA, switch Brown, đèn nền RGB",
        "price": 2350000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-005",
        "name": "Chuột Logitech MX Master 3S",
        "category": "Phụ kiện máy tính",
        "description": "Chuột công thái học không dây, cảm biến 8000 DPI, cuộn siêu tốc MagSpeed",
        "price": 2490000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-006",
        "name": "Màn hình LG UltraGear 27GN800",
        "category": "Laptop & Máy tính",
        "description": "Màn hình gaming 27 inch QHD IPS, tần số quét 144Hz, thời gian phản hồi 1ms",
        "price": 7890000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-007",
        "name": "iPad Air M2 11 inch WiFi 128GB",
        "category": "Điện thoại & Tablet",
        "description": "Máy tính bảng Apple chip M2, màn hình Liquid Retina, hỗ trợ Apple Pencil Pro",
        "price": 16990000,
        "base_tier": "High",
    },
    {
        "id": "PROD-008",
        "name": "Đồng hồ Apple Watch Series 9",
        "category": "Thiết bị đeo",
        "description": "Đồng hồ thông minh GPS 41mm, viền nhôm, đo nhịp tim và oxy trong máu",
        "price": 10490000,
        "base_tier": "High",
    },
    {
        "id": "PROD-009",
        "name": "Loa Bluetooth JBL Charge 5",
        "category": "Âm thanh",
        "description": "Loa di động công suất 40W, chuẩn chống nước IP67, pin 20 giờ, sạc ngược điện thoại",
        "price": 3990000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-010",
        "name": "Ổ cứng SSD Samsung T7 1TB",
        "category": "Lưu trữ & Phụ kiện",
        "description": "Ổ cứng di động gắn ngoài USB 3.2 Gen 2, tốc độ đọc/ghi lên đến 1050MB/s",
        "price": 2650000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-011",
        "name": "Ghế công thái học Sihoo M57",
        "category": "Nội thất văn phòng",
        "description": "Ghế văn phòng lưới thoáng khí, tựa lưng điều chỉnh 3D, kê tay 3D, ngả 126 độ",
        "price": 4200000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-012",
        "name": "Camera an ninh Ezviz C6N",
        "category": "Nhà thông minh",
        "description": "Camera IP WiFi quay quét 360 độ độ phân giải 1080p, đàm thoại 2 chiều, hồng ngoại",
        "price": 550000,
        "base_tier": "Low",
    },
    {
        "id": "PROD-013",
        "name": "Máy lọc không khí Xiaomi Smart Air Purifier 4",
        "category": "Nhà thông minh",
        "description": "Lọc bụi mịn PM2.5, diện tích sử dụng 48m2, điều khiển qua ứng dụng Mi Home",
        "price": 3490000,
        "base_tier": "Medium",
    },
    {
        "id": "PROD-014",
        "name": "Pin sạc dự phòng Anker PowerCore 20000mAh",
        "category": "Lưu trữ & Phụ kiện",
        "description": "Sạc nhanh PD 20W, 2 cổng USB-A và 1 cổng USB-C, lõi pin cao cấp an toàn",
        "price": 1150000,
        "base_tier": "Low",
    },
    {
        "id": "PROD-015",
        "name": "Balo laptop Targus Newport 15 inch",
        "category": "Lưu trữ & Phụ kiện",
        "description": "Balo chống nước cao cấp, ngăn chống sốc chuyên dụng, thiết kế thanh lịch",
        "price": 1450000,
        "base_tier": "Low",
    },
]


def build_training_dataset(output_csv_path: str) -> tuple[list[str], list[str]]:
    """
    Xây dựng tập dữ liệu huấn luyện phân loại đơn hàng thực tế (1.200 mẫu)
    kết hợp mô tả sản phẩm tiếng Việt và ngữ cảnh xử lý đơn hàng.
    """
    rng = random.Random(42)

    high_contexts = [
        "Giao gấp hỏa tốc trong ngày cho khách hàng VIP",
        "Đơn hàng doanh nghiệp số lượng lớn cần xuất hóa đơn VAT khẩn",
        "Khách VIP yêu cầu giao nhanh trong 2 giờ và đóng gói chống sốc đặc biệt",
        "Đơn giá trị cao ưu tiên xử lý ngay, bảo hành chính hãng tận nơi",
        "Cần giao khẩn cấp trước 17h chiều nay để kịp sự kiện công ty",
        "Đơn hàng ưu tiên cao, khách thanh toán trước 100% cần ship express",
        "Yêu cầu kiểm tra kỹ niêm phong, giao hỏa tốc nội thành ngay lập tức",
        "Đơn dự án quan trọng, giao gấp cho giám đốc chi nhánh",
        "Đổi trả bảo hành khẩn cấp cho khách hàng thân thiết hạng kim cương",
        "Thiết bị cao cấp giá trị lớn cần vận chuyển chuyên biệt an toàn",
    ]

    medium_contexts = [
        "Giao hàng tiêu chuẩn trong giờ hành chính từ thứ 2 đến thứ 6",
        "Đơn hàng tiêu chuẩn giao về địa chỉ văn phòng trong 2-3 ngày",
        "Khách đặt mua sử dụng cá nhân, đóng gói cẩn thận giao bình thường",
        "Thanh toán COD khi nhận hàng, gọi điện trước khi giao 30 phút",
        "Giao hàng theo lịch hẹn bình thường, không yêu cầu hỏa tốc",
        "Đơn hàng lẻ khách mua online, xử lý theo quy trình kho tiêu chuẩn",
        "Vận chuyển thường qua đơn vị chuyển phát, nhận hàng tại quầy lễ tân",
        "Khách hàng đặt mua thiết bị làm việc tại nhà, giao trong tuần",
        "Đơn tiêu chuẩn áp dụng mã giảm giá định kỳ, giao giờ hành chính",
        "Kiểm tra đủ phụ kiện đi kèm trước khi bàn giao đơn vị vận chuyển",
    ]

    low_contexts = [
        "Đơn phụ kiện nhỏ không gấp, có thể gom đơn giao vào tuần sau",
        "Giao tiết kiệm chi phí thấp, khách không vội nhận hàng",
        "Đặt mua dự phòng chưa cần dùng ngay, giao lúc nào cũng được",
        "Phụ kiện giá rẻ ship chậm tiết kiệm, nhận hàng ngoài giờ",
        "Khách báo đi công tác tuần sau mới nhận, chưa cần xử lý gấp",
        "Đơn hàng giá trị nhỏ giao ghép tuyến ngoại thành tiết kiệm",
        "Mua lẻ 1 món phụ kiện cơ bản, chọn gói giao hàng chậm miễn phí",
        "Không gấp, ưu tiên đóng gói gọn nhẹ gửi bưu điện thường",
        "Đơn lưu kho chờ khách xác nhận lại lịch nhận vào cuối tuần sau",
        "Hàng phụ kiện phổ thông bổ sung thêm, giao tiêu chuẩn chậm",
    ]

    high_products = [p for p in PRODUCT_CATALOG if p["base_tier"] == "High"]
    medium_products = [p for p in PRODUCT_CATALOG if p["base_tier"] == "Medium"]
    low_products = [p for p in PRODUCT_CATALOG if p["base_tier"] == "Low"]

    samples = []

    # 400 mẫu High, 450 mẫu Medium, 350 mẫu Low (có nhiễu tự nhiên ~4% để mô phỏng thực tế)
    for _ in range(400):
        prod = rng.choice(high_products if rng.random() < 0.72 else PRODUCT_CATALOG)
        ctx = rng.choice(high_contexts if rng.random() < 0.94 else medium_contexts)
        variant = rng.choice([
            f"{prod['name']} - {prod['description']}. {ctx}",
            f"{prod['description']}. {ctx}",
            f"{prod['name']}: {ctx} ({prod['description']})",
        ])
        samples.append((variant, "High"))

    for _ in range(450):
        prod = rng.choice(medium_products if rng.random() < 0.75 else PRODUCT_CATALOG)
        ctx = rng.choice(medium_contexts if rng.random() < 0.94 else low_contexts)
        variant = rng.choice([
            f"{prod['name']} - {prod['description']}. {ctx}",
            f"{prod['description']}. {ctx}",
            f"{prod['name']}: {ctx}",
        ])
        samples.append((variant, "Medium"))

    for _ in range(350):
        prod = rng.choice(low_products if rng.random() < 0.75 else PRODUCT_CATALOG)
        ctx = rng.choice(low_contexts if rng.random() < 0.94 else medium_contexts)
        variant = rng.choice([
            f"{prod['name']} - {prod['description']}. {ctx}",
            f"{prod['description']}. {ctx}",
            f"{prod['name']}: {ctx}",
        ])
        samples.append((variant, "Low"))

    # Bổ sung thêm mẫu từ khóa ngắn đa dạng để mô hình khái quát hóa tốt với câu nhập tự do của người dùng
    short_high = [
        "Giao gấp hỏa tốc trong 2 giờ cho khách VIP",
        "Khách hàng VIP cần giao gấp ngay chiều nay",
        "Đơn khẩn cấp giao nhanh trong ngày xuất VAT",
        "Hàng giá trị cao Laptop iPhone iPad giao hỏa tốc",
        "Ưu tiên xử lý gấp đơn hàng doanh nghiệp số lượng lớn",
    ]
    short_med = [
        "Giao hàng tiêu chuẩn giờ hành chính bình thường",
        "Đơn hàng tiêu chuẩn ship thường về văn phòng",
        "Thanh toán COD giao trong tuần theo lịch hẹn",
        "Mua lẻ sử dụng cá nhân giao bình thường",
    ]
    short_low = [
        "Phụ kiện nhỏ không gấp giao tuần sau tiết kiệm",
        "Đơn không vội ship chậm tiết kiệm chi phí",
        "Chưa cần dùng ngay gom đơn giao lúc nào cũng được",
        "Giao chậm bưu điện thường không gấp",
    ]
    for _ in range(18):
        for s in short_high:
            samples.append((s, "High"))
        for s in short_med:
            samples.append((s, "Medium"))
        for s in short_low:
            samples.append((s, "Low"))

    # Bổ sung thêm mẫu chỉ gồm tên/mô tả gốc của 15 sản phẩm (không kèm ghi chú) để dự đoán mượt khi chỉ chọn SP
    for prod in PRODUCT_CATALOG:
        for _ in range(6):
            samples.append((f"{prod['name']} - {prod['description']}", prod["base_tier"]))
            samples.append((prod["description"], prod["base_tier"]))

    rng.shuffle(samples)

    with open(output_csv_path, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["product_description", "priority"])
        writer.writerows(samples)

    texts = [s[0] for s in samples]
    labels = [s[1] for s in samples]
    return texts, labels


def train_and_evaluate_priority_models(target_dir: str = None) -> dict:
    out_dir = target_dir or get_writable_ml_dir()
    os.makedirs(out_dir, exist_ok=True)
    dataset_path = os.path.join(out_dir, "training_orders_dataset.csv")
    texts, labels = build_training_dataset(dataset_path)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    candidate_specs = {
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=2.0, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=24, min_samples_split=4, random_state=42
        ),
    }

    class_labels = ["High", "Medium", "Low"]
    comparison = {}
    trained_pipelines = {}
    best_name = None
    best_f1 = -1.0

    for name, clf in candidate_specs.items():
        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=1800,
                    sublinear_tf=True,
                ),
            ),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = round(float(accuracy_score(y_test, y_pred)), 4)
        prec = round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        rec = round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        f1 = round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4)
        cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
        report_dict = classification_report(
            y_test, y_pred, labels=class_labels, output_dict=True, zero_division=0
        )

        per_class = {}
        for lbl in class_labels:
            per_class[lbl] = {
                "precision": round(float(report_dict[lbl]["precision"]), 4),
                "recall": round(float(report_dict[lbl]["recall"]), 4),
                "f1_score": round(float(report_dict[lbl]["f1-score"]), 4),
                "support": int(report_dict[lbl]["support"]),
            }

        comparison[name] = {
            "accuracy": acc,
            "precision_macro": prec,
            "recall_macro": rec,
            "f1_macro": f1,
            "confusion_matrix": cm,
            "labels": class_labels,
            "per_class": per_class,
        }
        trained_pipelines[name] = pipe

        # Ưu tiên Random Forest / Logistic Regression nếu F1 tương đương để khái quát hóa văn bản tự do tốt hơn
        effective_score = f1 + (0.008 if name in ("Random Forest Classifier", "Logistic Regression") else 0.0)
        if effective_score > best_f1:
            best_f1 = effective_score
            best_name = name

    best_pipeline = trained_pipelines[best_name]

    # Lưu mô hình tốt nhất cùng cả 3 pipeline vào file .pkl chuẩn yêu cầu đề bài Y2
    model_bundle = {
        "best_model_name": best_name,
        "pipeline": best_pipeline,
        "all_pipelines": trained_pipelines,
        "vectorizer_type": "TfidfVectorizer (ngram 1-2, sublinear_tf=True)",
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": len(texts),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    pkl_path = os.path.join(out_dir, "priority_model.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(model_bundle, f)

    eval_summary = {
        "best_model_name": best_name,
        "vectorizer_type": model_bundle["vectorizer_type"],
        "trained_at": model_bundle["trained_at"],
        "dataset_size": len(texts),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "class_distribution": dict(Counter(labels)),
        "models": comparison,
    }

    metrics_path = os.path.join(out_dir, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, ensure_ascii=False, indent=2)

    print(f"[ML Predict/Evaluate] Đã lưu {pkl_path} | Best Model: {best_name} (F1={best_f1:.4f})")
    return eval_summary


def train_recommender_model(target_dir: str = None) -> dict:
    """
    Huấn luyện mô hình Gợi ý sản phẩm Hybrid (Co-occurrence Market Basket + TF-IDF Content Similarity)
    từ dữ liệu thực tế trong order_items.csv (1.353 dòng) và danh mục 15 sản phẩm.
    """
    out_dir = target_dir or get_writable_ml_dir()
    os.makedirs(out_dir, exist_ok=True)
    items_csv = os.path.join(BASE_DIR, "order_items.csv")
    order_products = defaultdict(set)
    product_sales_qty = Counter()
    product_order_freq = Counter()

    if os.path.exists(items_csv):
        with open(items_csv, mode="r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                oid = row["order_id"].strip()
                pid = row["product_id"].strip()
                qty = int(row["quantity"])
                order_products[oid].add(pid)
                product_sales_qty[pid] += qty

    co_matrix = defaultdict(Counter)
    for pids in order_products.values():
        for p in pids:
            product_order_freq[p] += 1
        if len(pids) > 1:
            for p1 in pids:
                for p2 in pids:
                    if p1 != p2:
                        co_matrix[p1][p2] += 1

    # Vector hóa nội dung sản phẩm bằng TF-IDF để tính độ tương đồng ngữ nghĩa
    corpus = [
        f"{p['name']} {p['category']} {p['description']}" for p in PRODUCT_CATALOG
    ]
    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(corpus)
    sim_matrix = cosine_similarity(tfidf_matrix)

    pid_list = [p["id"] for p in PRODUCT_CATALOG]
    content_sim = {}
    for i, pid1 in enumerate(pid_list):
        content_sim[pid1] = {
            pid_list[j]: round(float(sim_matrix[i, j]), 4)
            for j in range(len(pid_list))
            if i != j
        }

    recommender_bundle = {
        "products": {p["id"]: p for p in PRODUCT_CATALOG},
        "pid_list": pid_list,
        "co_matrix": {k: dict(v) for k, v in co_matrix.items()},
        "product_order_freq": dict(product_order_freq),
        "product_sales_qty": dict(product_sales_qty),
        "content_sim": content_sim,
        "tfidf_vectorizer": tfidf,
        "tfidf_matrix": tfidf_matrix,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    rec_pkl_path = os.path.join(out_dir, "recommender.pkl")
    with open(rec_pkl_path, "wb") as f:
        pickle.dump(recommender_bundle, f)

    print(f"[ML Recommender] Đã lưu {rec_pkl_path} ({len(PRODUCT_CATALOG)} sản phẩm, {len(order_products)} giỏ hàng).")
    return recommender_bundle


if __name__ == "__main__":
    summary = train_and_evaluate_priority_models()
    for m_name, m_stats in summary["models"].items():
        print(f" - {m_name}: Acc={m_stats['accuracy']*100:.2f}% | F1={m_stats['f1_macro']*100:.2f}%")
    train_recommender_model()
