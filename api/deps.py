from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import jwt, JWTError
import psycopg
from psycopg.rows import dict_row

from core.config import settings
from schemas.user import UserResponse

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_STR}/auth/login")

def get_db_conn():
    """Yields a PostgreSQL connection."""
    conn = psycopg.connect(settings.DATABASE_URL)
    try:
        yield conn
    finally:
        conn.close()

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    conn = Depends(get_db_conn)
) -> UserResponse:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        
    if user is None:
        raise credentials_exception
    
    if not user.get("is_active", True):
         raise HTTPException(status_code=400, detail="Inactive user")

    return UserResponse(**user)