import sqlite3
from collections import defaultdict

import numpy as np

path = "database.db"

FACE_COLUMNS = ("face_1", "face_2", "face_3", "face_4", "face_5")


def create_connection():
    return sqlite3.connect(path)


def create_table():
    conn = create_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
    CREATE TABLE IF NOT EXISTS users (
        name TEXT,
        face_1 BLOB,
        face_2 BLOB,
        face_3 BLOB,
        face_4 BLOB,
        face_5 BLOB
    )
    """
    )

    conn.commit()
    conn.close()


def _to_blob(enc):
    if enc is None:
        return None
    return np.asarray(enc, dtype=np.float64).tobytes()


def add_user(name, face_1, face_2=None, face_3=None, face_4=None, face_5=None):
    """Tek seferde en fazla 5 açı; kullanılmayan slotlar NULL."""
    conn = create_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO users (name, face_1, face_2, face_3, face_4, face_5)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            name,
            _to_blob(face_1),
            _to_blob(face_2),
            _to_blob(face_3),
            _to_blob(face_4),
            _to_blob(face_5),
        ),
    )

    conn.commit()
    conn.close()


def list_users():
 
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute(
        f"SELECT name, {', '.join(FACE_COLUMNS)} FROM users"
    )
    rows = cursor.fetchall()
    conn.close()

    gruplar = defaultdict(list)
    for row in rows:
        isim = row[0]
        for blob in row[1:]:
            if blob is not None and len(blob) > 0:
                gruplar[isim].append(np.frombuffer(blob, dtype=np.float64))

    return list(gruplar.items())


def get_user(name):
    conn = create_connection()
    cursor = conn.cursor()
    cursor.execute(
        f"SELECT {', '.join(FACE_COLUMNS)} FROM users WHERE name = ?",
        (name,),
    )
    satirlar = cursor.fetchall()
    conn.close()

    encs = []
    for row in satirlar:
        for blob in row:
            if blob is not None and len(blob) > 0:
                encs.append(np.frombuffer(blob, dtype=np.float64))

    if not encs:
        return None
    return name, encs
