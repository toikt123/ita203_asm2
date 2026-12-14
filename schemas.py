from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict


# ==========================================
# AUTH & USER SCHEMAS
# ==========================================
class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    full_name: str
    role: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# PRODUCT SCHEMAS
# ==========================================
class ProductBase(BaseModel):
    name: str
    category: str = "Thiết bị công nghệ"
    description: str
    price: int = 0


class ProductCreate(ProductBase):
    id: Optional[str] = None


class ProductResponse(ProductBase):
    id: str

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# CUSTOMER SCHEMAS
# ==========================================
class CustomerBase(BaseModel):
    name: str
    mobile: str
    address: str


class CustomerCreate(CustomerBase):
    pass


class CustomerResponse(CustomerBase):
    id: str

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# ORDER ITEM & LOG SCHEMAS
# ==========================================
class OrderItemBase(BaseModel):
    product_id: str
    quantity: int = 1
    price: int = 0


class OrderItemCreate(OrderItemBase):
    pass


class OrderItemResponse(OrderItemBase):
    id: str
    order_id: str

    model_config = ConfigDict(from_attributes=True)


class OrderLogResponse(BaseModel):
    id: int
    order_id: str
    action_type: str
    ai_provider: str
    subject: Optional[str] = None
    content: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# ORDER SCHEMAS
# ==========================================
class OrderBase(BaseModel):
    customer_id: str
    total: int = 0
    status: str = "Pending"
    priority: str = "Medium"
    note: Optional[str] = None


class OrderCreate(BaseModel):
    customer_id: str
    priority: str = "Auto"  # "Auto", "High", "Medium", "Low"
    status: str = "Pending"
    note: Optional[str] = None
    total: Optional[int] = None
    items: List[OrderItemCreate] = []


class OrderUpdate(BaseModel):
    customer_id: Optional[str] = None
    total: Optional[int] = None
    status: Optional[str] = None
    priority: Optional[str] = None
    note: Optional[str] = None


class OrderResponse(OrderBase):
    id: str
    order_date: datetime
    customer: Optional[CustomerResponse] = None
    items: List[OrderItemResponse] = []
    logs: List[OrderLogResponse] = []

    model_config = ConfigDict(from_attributes=True)


# ==========================================
# AI SCHEMAS (PREDICT, EVALUATE, RECOMMEND)
# ==========================================
class PriorityPredictRequest(BaseModel):
    product_description: str
    total: Optional[int] = 0
    quantity: Optional[int] = 1


class PriorityPredictResponse(BaseModel):
    predicted_priority: str
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    explanation: str


class OrderEvaluateRequest(BaseModel):
    product_description: str
    total: int = 0
    quantity: int = 1
    customer_order_count: int = 0


class RecommendRequest(BaseModel):
    product_id: Optional[str] = None
    customer_id: Optional[str] = None
    query_text: Optional[str] = None
    top_k: int = 4
