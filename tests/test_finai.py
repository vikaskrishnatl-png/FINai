"""Focused tests for FinAI's storage, ML, and spending calculations."""

import tempfile
import unittest
from pathlib import Path

from analytics import (
    all_time_summary,
    category_spending,
    spending_recommendations,
    summary_for_month,
    transactions_frame,
)
from database import (
    add_transaction,
    delete_transaction,
    init_db,
    list_transactions,
    update_transaction,
)
from ml_model import predict_category


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_empty_database_is_seeded_and_crud_persists(self) -> None:
        initial = list_transactions(self.db_path)
        self.assertGreater(len(initial), 0)
        self.assertEqual(len(initial), len(list_transactions(self.db_path)))

        transaction_id = add_transaction(
            "2026-12-10", "Expense", "Dining", "Cafe lunch", 450, self.db_path
        )
        self.assertTrue(
            update_transaction(
                transaction_id,
                "2026-12-11",
                "Expense",
                "Dining",
                "Updated cafe lunch",
                500,
                self.db_path,
            )
        )
        edited = next(
            row for row in list_transactions(self.db_path) if row["id"] == transaction_id
        )
        self.assertEqual(edited["description"], "Updated cafe lunch")
        self.assertEqual(edited["amount"], 500)
        self.assertTrue(delete_transaction(transaction_id, self.db_path))
        self.assertFalse(delete_transaction(transaction_id, self.db_path))

    def test_invalid_transactions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            add_transaction(
                "2026-12-10", "Expense", "Dining", "Zero amount", 0, self.db_path
            )


class MachineLearningTests(unittest.TestCase):
    def test_prediction_includes_confidence_and_explanation(self) -> None:
        prediction = predict_category("Monthly metro card recharge")
        self.assertEqual(prediction["category"], "Transport")
        self.assertGreater(float(prediction["confidence"]), 0)
        self.assertTrue(str(prediction["explanation"]))

    def test_empty_description_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            predict_category("  ")


class AnalyticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = transactions_frame(
            [
                {
                    "id": 1,
                    "date": "2026-11-01",
                    "type": "Income",
                    "category": "Salary",
                    "description": "Pay",
                    "amount": 50000,
                },
                {
                    "id": 2,
                    "date": "2026-11-03",
                    "type": "Expense",
                    "category": "Groceries",
                    "description": "Food",
                    "amount": 10000,
                },
                {
                    "id": 3,
                    "date": "2026-11-04",
                    "type": "Expense",
                    "category": "Rent",
                    "description": "Home",
                    "amount": 15000,
                },
            ]
        )

    def test_summary_and_category_totals_use_real_rows(self) -> None:
        self.assertEqual(summary_for_month(self.frame, "2026-11")["savings"], 25000)
        self.assertEqual(all_time_summary(self.frame)["balance"], 25000)
        self.assertEqual(category_spending(self.frame).iloc[0]["category"], "Rent")

    def test_recommendations_reference_observed_spending(self) -> None:
        recommendations = spending_recommendations(self.frame)
        self.assertIn("rent", recommendations[0]["title"].lower())
        self.assertIn("15,000", recommendations[0]["detail"])


if __name__ == "__main__":
    unittest.main()
