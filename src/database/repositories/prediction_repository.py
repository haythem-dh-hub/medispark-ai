"""Repository for prediction records."""

import json
import logging
from typing import Any

from src.database.connection import get_connection

logger = logging.getLogger(__name__)


class PredictionRepository:
    """Persist patient prediction results."""

    def create(self, patient_data: dict[str, Any], risk_score: float) -> None:
        """Insert one prediction."""

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO predictions (patient_data, risk_score)
                        VALUES (%s, %s)
                        """,
                        (json.dumps(patient_data), risk_score),
                    )
        except Exception as exc:
            logger.warning("Unable to persist prediction: %s", exc)

