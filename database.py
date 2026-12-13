
import os
import psycopg2

from dotenv import load_dotenv
from psycopg2.extras import RealDictCursor

load_dotenv()

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "database": os.getenv("DB_NAME", "rag_document_db"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "port": os.getenv("DB_PORT", "5432")
}


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def create_tables():

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    filename VARCHAR(255) NOT NULL,
                    file_path TEXT NOT NULL,
                    total_pages INTEGER DEFAULT 0,
                    total_chunks INTEGER DEFAULT 0,
                    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    status VARCHAR(50) DEFAULT 'processed'
                );
            """)


def add_document(filename, file_path, total_pages, total_chunks):

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                INSERT INTO documents
                (filename, file_path, total_pages, total_chunks, status)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id;
            """, (
                filename,
                file_path,
                total_pages,
                total_chunks,
                "processed"
            ))

            return cursor.fetchone()[0]


def get_all_documents():

    with get_connection() as conn:
        with conn.cursor(
            cursor_factory=RealDictCursor
        ) as cursor:

            cursor.execute("""
                SELECT * FROM documents
                ORDER BY upload_date DESC;
            """)

            return cursor.fetchall()


def delete_document(document_id):

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                "DELETE FROM documents WHERE id = %s;",
                (document_id,)
            )

            return cursor.rowcount > 0
