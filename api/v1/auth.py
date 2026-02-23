from fastapi import APIRouter, Depends, HTTPException, status
from schemas import UserCreate, UserLogin, TokenSchema, RefreshTokenRequest, UserResponse, MessageResponse
from api.deps import get_db_conn, get_current_user
from core.security import verify_password, get_password_hash, create_access_token, create_refresh_token, settings
from psycopg.rows import dict_row
from jose import jwt, JWTError

router = APIRouter()

@router.post("/register", response_model=UserResponse, status_code=201)
def register(user_in: UserCreate, conn = Depends(get_db_conn)):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT id FROM users WHERE email = %s", (user_in.email,))
        if cur.fetchone():
            raise HTTPException(status_code=400, detail="Email already registered")
        
        hashed_pw = get_password_hash(user_in.password)
        cur.execute(
            """
            INSERT INTO users (email, password_hash, full_name)
            VALUES (%s, %s, %s)
            RETURNING *
            """,
            (user_in.email, hashed_pw, user_in.full_name)
        )
        new_user = cur.fetchone()
        conn.commit()
        return new_user

@router.post("/login", response_model=TokenSchema)
def login(login_data: UserLogin, conn = Depends(get_db_conn)):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM users WHERE email = %s", (login_data.email,))
        user = cur.fetchone()

    if not user or not verify_password(login_data.password, user['password_hash']):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(subject=user['email'])
    refresh_token = create_refresh_token(subject=user['email'])

    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "user": UserResponse(**user)
    }

@router.post("/refresh", response_model=TokenSchema)
def refresh_token(request: RefreshTokenRequest, conn = Depends(get_db_conn)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(request.refresh_token, settings.JWT_SECRET_KEY, algorithms=[settings.ALGORITHM])
        email: str = payload.get("sub")
        if email is None or payload.get("type") != "refresh":
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        if not user:
            raise credentials_exception

    new_access_token = create_access_token(subject=email)
    
    return {
        "access_token": new_access_token,
        "refresh_token": request.refresh_token,
        "token_type": "bearer",
        "expires_in": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "user": UserResponse(**user)
    }

@router.post("/logout", response_model=MessageResponse)
def logout(current_user: UserResponse = Depends(get_current_user)):
    return {"message": "Successfully logged out"}