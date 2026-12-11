"""SQLite storage and transaction helpers for FinAI."""

import csv
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import date as date_type
from pathlib import Path
from typing import Any, Iterator


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("FINAI_DB_PATH", PROJECT_DIR / "data" / "finai.db"))
SAMPLE_DATA_PATH = PROJECT_DIR / "sample_data.csv"


def get_connection(db_path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and create its parent folder if needed."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _managed_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    connection = get_connection(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db(db_path: str | Path = DATABASE_PATH) -> None:
    """Create the transactions table and load demo rows into an empty database."""
    with _managed_connection(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                type TEXT NOT NULL CHECK (type IN ('Income', 'Expense')),
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount > 0),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        count = connection.execute(
            "SELECT COUNT(*) AS row_count FROM transactions"
        ).fetchone()["row_count"]
        if count == 0:
            seed_sample_data(connection)


def seed_sample_data(connection: sqlite3.Connection) -> int:
    """Import the bundled CSV into an empty database; return rows inserted."""
    with SAMPLE_DATA_PATH.open("r", encoding="utf-8", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    connection.executemany(
        """
        INSERT INTO transactions (date, type, category, description, amount)
        VALUES (:date, :type, :category, :description, :amount)
        """,
        [
            {
                **row,
                "amount": float(row["amount"]),
            }
            for row in rows
        ],
    )
    return len(rows)


def list_transactions(db_path: str | Path = DATABASE_PATH) -> list[dict[str, Any]]:
    """Return all transactions, newest first."""
    with _managed_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT id, date, type, category, description, amount
            FROM transactions
            ORDER BY date DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def add_transaction(
    date: str,
    transaction_type: str,
    category: str,
    description: str,
    amount: float,
    db_path: str | Path = DATABASE_PATH,
) -> int:
    """Add a validated transaction and return its database ID."""
    _validate_transaction(date, transaction_type, category, description, amount)
    with _managed_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO transactions (date, type, category, description, amount)
            VALUES (?, ?, ?, ?, ?)
            """,
            (date, transaction_type, category.strip(), description.strip(), amount),
        )
        return int(cursor.lastrowid)


def update_transaction(
    transaction_id: int,
    date: str,
    transaction_type: str,
    category: str,
    description: str,
    amount: float,
    db_path: str | Path = DATABASE_PATH,
) -> bool:
    """Update an existing row; return False if its ID was not found."""
    _validate_transaction(date, transaction_type, category, description, amount)
    with _managed_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE transactions
            SET date = ?, type = ?, category = ?, description = ?, amount = ?
            WHERE id = ?
            """,
            (
                date,
                transaction_type,
                category.strip(),
                description.strip(),
                amount,
                transaction_id,
            ),
        )
        return cursor.rowcount > 0


def delete_transaction(
    transaction_id: int, db_path: str | Path = DATABASE_PATH
) -> bool:
    """Delete an existing row; return False if its ID was not found."""
    with _managed_connection(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM transactions WHERE id = ?", (transaction_id,)
        )
        return cursor.rowcount > 0


def _validate_transaction(
    date: str,
    transaction_type: str,
    category: str,
    description: str,
    amount: float,
) -> None:
    if transaction_type not in {"Income", "Expense"}:
        raise ValueError("Transaction type must be Income or Expense.")
    if not category.strip():
        raise ValueError("Category cannot be empty.")
    if not description.strip():
        raise ValueError("Description cannot be empty.")
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError("Amount must be greater than zero.")
    try:
        date_type.fromisoformat(date)
    except (TypeError, ValueError) as error:
        raise ValueError("Date must be a valid ISO date (YYYY-MM-DD).") from error
