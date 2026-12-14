import os
import ssl
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import NullPool

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DEFAULT_DB_URL = "postgresql://postgres:123@localhost:5432/ita203_orders"
raw_url = os.getenv("DATABASE_URL", DEFAULT_DB_URL).strip().strip('"').strip("'")
if raw_url.startswith("DATABASE_URL="):
    raw_url = raw_url.split("DATABASE_URL=", 1)[1].strip().strip('"').strip("'")

if raw_url.startswith("postgres://"):
    raw_url = raw_url.replace("postgres://", "postgresql://", 1)

is_vercel = bool(os.getenv("VERCEL"))
use_pg8000 = is_vercel

if not use_pg8000:
    try:
        import psycopg2  # noqa: F401
    except ImportError:
        use_pg8000 = True

connect_args = {}

if use_pg8000:
    # Chuyển sang driver thuần Python pg8000 (tránh lỗi thư viện C libpq.so trên Vercel Python 3.12)
    parts = urlsplit(raw_url)
    scheme = "postgresql+pg8000"
    # Loại bỏ các query param của libpq mà pg8000 không nhận trực tiếp
    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parts.query)
        if k.lower() not in ("sslmode", "pgbouncer", "options", "connect_timeout", "channel_binding")
    ]
    DATABASE_URL = urlunsplit((scheme, parts.netloc, parts.path, urlencode(filtered_qs), parts.fragment))

    hostname = (parts.hostname or "").lower()
    if hostname not in ("localhost", "127.0.0.1", "db", ""):
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl_context"] = ssl_ctx
    connect_args["timeout"] = 20
else:
    DATABASE_URL = raw_url

is_serverless = is_vercel or ":6543" in DATABASE_URL or use_pg8000

engine_kwargs = {"pool_pre_ping": True}
if is_serverless:
    engine_kwargs["poolclass"] = NullPool
if connect_args:
    engine_kwargs["connect_args"] = connect_args

engine = create_engine(DATABASE_URL, **engine_kwargs)

if use_pg8000:
    # Xóa cache prepared statement của pg8000 sau mỗi transaction để tương thích 100% với Supavisor cổng 6543
    @event.listens_for(engine, "commit")
    @event.listens_for(engine, "rollback")
    def _clear_pg8000_prepared_cache(conn):
        try:
            dbapi_conn = conn.connection.dbapi_connection
            if hasattr(dbapi_conn, "_caches"):
                dbapi_conn._caches.clear()
        except Exception:
            pass

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
