import opentelemetry.trace.span as otel_span
if not hasattr(otel_span, "_TRACECONTEXT_MAXIMUM_TRACESTATE_LENGTH"):
    otel_span._TRACECONTEXT_MAXIMUM_TRACESTATE_LENGTH = 512

import sqlite3
from datetime import datetime
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("MaintiDoc-GMAO-Server")
DB_PATH = "step3_mcp/maintenance_db.sqlite"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS interventions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            equipment_id TEXT,
            date TEXT,
            description TEXT,
            technician TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            equipment_id TEXT,
            title TEXT,
            priority TEXT,
            status TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("SELECT COUNT(*) FROM interventions")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            "INSERT INTO interventions (equipment_id, date, description, technician) VALUES (?, ?, ?, ?)",
            [
                ("TRANSFORMER-01", "2026-10-12", "Contrôle des couches d'attention et recalibrage des poids.", "A. Benali"),
                ("TRANSFORMER-01", "2026-11-04", "Alerte latence sur le bloc Multi-Head Attention, nettoyage cache effectué.", "S. Mansouri"),
            ]
        )
    conn.commit()
    conn.close()

init_db()

@mcp.tool()
def get_maintenance_history(equipment_id: str) -> str:
    """Consulte l'historique des interventions passées pour un équipement donné."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT date, description, technician FROM interventions WHERE equipment_id = ? ORDER BY date DESC",
        (equipment_id.upper(),)
    )
    rows = cursor.fetchall()
    conn.close()
    if not rows:
        return f"Aucune intervention passée trouvée pour {equipment_id}."
    return "\n".join([f"- [{r[0]}] {r[1]} (Tech: {r[2]})" for r in rows])

@mcp.tool()
def create_maintenance_ticket(equipment_id: str, title: str, priority: str) -> str:
    """Crée effectivement un ticket de maintenance dans la base GMAO (UNIQUEMENT après validation humaine)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor.execute(
        "INSERT INTO tickets (equipment_id, title, priority, status, created_at) VALUES (?, ?, ?, ?, ?)",
        (equipment_id.upper(), title, priority, "OUVERT", now)
    )
    ticket_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return f"Ticket #{ticket_id} créé avec succès pour {equipment_id} (Priorité : {priority})."

if __name__ == "__main__":
    mcp.run()
