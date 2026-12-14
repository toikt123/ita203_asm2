import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEFAULT_DB_URL = "postgresql://postgres:123@localhost:5432/ita203_orders"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL).strip()

# Chuẩn hóa prefix cho SQLAlchemy 2.0 khi copy chuỗi từ Supabase / Render / Heroku
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

# Trên môi trường Serverless (Vercel) hoặc cổng Supavisor 6543, dùng NullPool để tránh nghẽn kết nối
is_serverless = bool(os.getenv("VERCEL")) or ":6543" in DATABASE_URL

engine_kwargs = {"pool_pre_ping": True}
if is_serverless:
    engine_kwargs["poolclass"] = NullPool

engine = create_engine(DATABASE_URL, **engine_kwargs)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
