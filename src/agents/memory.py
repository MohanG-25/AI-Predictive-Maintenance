
import sqlite3
import json

from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone

from google.genai import types


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "agent_memory.db"


class ConversationMemory:

    def __init__(self, max_turns=10):

        self.max_turns = max_turns

        DB_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Initialize database tables.
        with self._get_connection() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_message TEXT NOT NULL,
                    assistant_response TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS investigations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    machine_id TEXT NOT NULL,
                    user_request TEXT NOT NULL,
                    report TEXT NOT NULL,
                    execution_results TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    # --------------------------------
    # Thread-safe connection handling
    # --------------------------------

    @contextmanager
    def _get_connection(self):

        connection = sqlite3.connect(
            DB_PATH,
            timeout=30
        )

        try:

            connection.execute("PRAGMA busy_timeout = 30000")
            connection.execute("PRAGMA journal_mode = WAL")

            yield connection

            connection.commit()

        except Exception:

            connection.rollback()
            raise

        finally:

            connection.close()

    # --------------------------------
    # Conversation Memory
    # --------------------------------

    def add_turn(self, user_message, assistant_response):

        created_at = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as connection:

            connection.execute(
                """
                INSERT INTO conversation_history
                (user_message, assistant_response, created_at)
                VALUES (?, ?, ?)
                """,
                (user_message, assistant_response, created_at)
            )

    def get_history(self):

        with self._get_connection() as connection:

            cursor = connection.execute(
                """
                SELECT user_message, assistant_response
                FROM conversation_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.max_turns,)
            )

            rows = cursor.fetchall()

        rows.reverse()

        conversation = []

        for user_message, assistant_response in rows:

            conversation.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_message)]
                )
            )

            conversation.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=assistant_response)]
                )
            )

        return conversation

    def get_turn_count(self):

        with self._get_connection() as connection:

            cursor = connection.execute(
                "SELECT COUNT(*) FROM conversation_history"
            )

            return cursor.fetchone()[0]

    def clear(self):

        with self._get_connection() as connection:

            connection.execute(
                "DELETE FROM conversation_history"
            )

    # --------------------------------
    # Investigation Memory
    # --------------------------------

    def add_investigation(
        self,
        machine_id,
        user_request,
        report,
        execution_results
    ):

        created_at = datetime.now(timezone.utc).isoformat()

        results_json = json.dumps(
            execution_results,
            default=str
        )

        with self._get_connection() as connection:

            connection.execute(
                """
                INSERT INTO investigations
                (
                    machine_id,
                    user_request,
                    report,
                    execution_results,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(machine_id),
                    user_request,
                    report,
                    results_json,
                    created_at
                )
            )

    def get_machine_investigations(self, machine_id, limit=5):

        with self._get_connection() as connection:

            cursor = connection.execute(
                """
                SELECT id, user_request, report,
                       execution_results, created_at
                FROM investigations
                WHERE machine_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(machine_id), limit)
            )

            rows = cursor.fetchall()

        investigations = []

        for row in rows:

            investigations.append({
                "id": row[0],
                "user_request": row[1],
                "report": row[2],
                "execution_results": json.loads(row[3]),
                "created_at": row[4]
            })

        return investigations

    def get_investigation_count(self):

        with self._get_connection() as connection:

            cursor = connection.execute(
                "SELECT COUNT(*) FROM investigations"
            )

            return cursor.fetchone()[0]

    def close(self):
        # Connections are closed automatically after every operation.
        pass


memory = ConversationMemory(max_turns=10)


if __name__ == "__main__":

    print("PERSISTENT INVESTIGATION MEMORY")
    print("=" * 45)

    memory.add_investigation(
        machine_id="1",
        user_request="Test investigation for UDI 1",
        report="No failure predicted. Probability: 0.04%.",
        execution_results=[
            {
                "tool": "predict_machine_health",
                "status": "success"
            }
        ]
    )

    print(
        "Total investigations:",
        memory.get_investigation_count()
    )

    print("\nPrevious investigations for UDI 1:")

    records = memory.get_machine_investigations("1")

    for record in records:
        print(json.dumps(record, indent=4))
