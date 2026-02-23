from fastapi import APIRouter, Depends, HTTPException
from schemas import UserResponse, UserUpdate, PasswordChange, MessageResponse
from api.deps import get_current_user, get_db_conn
from core.security import verify_password, get_password_hash
from psycopg.rows import dict_row
import json

router = APIRouter()

@router.get("/me", response_model=UserResponse)
def get_me(current_user: UserResponse = Depends(get_current_user)):
    return current_user

@router.patch("/me", response_model=UserResponse)
def update_me(
    user_in: UserUpdate,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    with conn.cursor(row_factory=dict_row) as cur:
        fields = []
        values = []
        
        if user_in.full_name is not None:
            fields.append("full_name = %s")
            values.append(user_in.full_name)
            
        if user_in.preferences is not None:
            fields.append("preferences = %s")
            values.append(json.dumps(user_in.preferences))
        
        if not fields:
            return current_user
            
        values.append(str(current_user.id))
        query = f"UPDATE users SET {', '.join(fields)} WHERE id = %s RETURNING *"
        
        cur.execute(query, tuple(values))
        updated_user = cur.fetchone()
        conn.commit()
        return updated_user

@router.post("/me/change-password", response_model=MessageResponse)
def change_password(
    pw_in: PasswordChange,
    current_user: UserResponse = Depends(get_current_user),
    conn = Depends(get_db_conn)
):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT password_hash FROM users WHERE id = %s", (str(current_user.id),))
        db_pw = cur.fetchone()['password_hash']
        
    if not verify_password(pw_in.current_password, db_pw):
        raise HTTPException(status_code=400, detail="Incorrect current password")
        
    new_hash = get_password_hash(pw_in.new_password)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE users SET password_hash = %s WHERE id = %s",
            (new_hash, str(current_user.id))
        )
        conn.commit()
        
    return {"message": "Password changed successfully"}