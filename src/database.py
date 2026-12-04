
import sqlite3
from datetime import datetime

DATABASE_PATH = "src/sociallyze.db"


def get_connection():
    return sqlite3.connect(DATABASE_PATH)


def initialize_database():
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            post_name TEXT NOT NULL,
            predicted_reach INTEGER NOT NULL,
            actual_reach INTEGER,
            prediction_date TEXT NOT NULL,
            actual_reach_date TEXT,
            difference INTEGER
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(post_name, predicted_reach):
    post_name = " ".join((post_name or "").split())

    if not post_name:
        raise ValueError("Post name cannot be empty.")

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT id
            FROM performance
            WHERE LOWER(TRIM(post_name)) = LOWER(?)
            LIMIT 1
        """, (post_name.lower(),))

        if cursor.fetchone():
            raise ValueError(
                "A post with this name already exists. Please use a different name."
            )

        cursor.execute("""
            INSERT INTO performance (
                post_name,
                predicted_reach,
                prediction_date
            )
            VALUES (?, ?, ?)
        """, (
            post_name,
            predicted_reach,
            datetime.now().isoformat(timespec="seconds")
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


def update_actual_reach(post_id, actual_reach):
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            UPDATE performance
            SET actual_reach = ?,
                actual_reach_date = ?,
                difference = ? - predicted_reach
            WHERE id = ?
        """, (
            actual_reach,
            datetime.now().isoformat(timespec="seconds"),
            actual_reach,
            post_id
        ))

        updated = cursor.rowcount

        connection.commit()

        return updated > 0

    finally:
        connection.close()


def get_performance_history():
    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                id,
                post_name,
                predicted_reach,
                actual_reach,
                prediction_date,
                actual_reach_date,
                difference
            FROM performance
            ORDER BY id DESC
        """)

        return cursor.fetchall()

    finally:
        connection.close()


if __name__ == "__main__":
    initialize_database()

    print("Database initialized successfully.")
    print("\nPERFORMANCE HISTORY")

    for record in get_performance_history():
        print(record)
