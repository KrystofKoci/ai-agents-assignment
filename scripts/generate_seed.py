"""Generate the demo "companies & leads" dataset for PostgreSQL (task 2) and SQLite (task 3).

Both databases are built from the single dataset below, so the n8n agent and the
LangGraph agent answer questions over identical data. All companies, people and
e-mail addresses are fictional (example.com / example.co.uk ... domains).

Usage (from the repository root):
    python scripts/generate_seed.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POSTGRES_OUT = ROOT / "02-n8n-lead-agent" / "db" / "init" / "01_schema_and_seed.sql"
SQLITE_OUT = ROOT / "03-langgraph-mcp-agent" / "data" / "seed.sql"

LEAD_STATUSES = ("new", "contacted", "replied", "meeting", "won", "lost")
LEAD_SOURCES = ("cold_email", "referral", "website", "google_maps", "linkedin")
ACTIVITY_TYPES = ("email", "call", "meeting", "note")

# (name, industry, city, country, website, google_rating, review_count)
COMPANIES = [
    ("Harbour Lane Plumbing", "plumbing", "Bristol", "UK", "harbourlane.example.co.uk", 4.6, 87),
    ("Maple Ridge Dental", "dental clinic", "Vancouver", "Canada", "mapleridgedental.example.ca", 4.8, 214),
    ("Sunnyside Auto Repair", "auto repair", "Austin", "USA", "sunnysideauto.example.com", 4.2, 156),
    ("Bondi Breeze Cafe", "cafe", "Sydney", "Australia", "bondibreeze.example.com.au", 4.4, 302),
    ("Liffey Roofing Co", "roofing", "Dublin", "Ireland", "liffeyroofing.example.ie", 3.9, 41),
    ("Kavarna U Dvou Kocek", "cafe", "Brno", "Czech Republic", "udvoukocek.example.cz", 4.7, 128),
    ("Northgate Physiotherapy", "physiotherapy", "Leeds", "UK", "northgatephysio.example.co.uk", 4.9, 63),
    ("Prairie Sky Landscaping", "landscaping", "Calgary", "Canada", "prairiesky.example.ca", 4.1, 29),
    ("Lone Star Locksmiths", "locksmith", "Dallas", "USA", "lonestarlocks.example.com", 3.6, 18),
    ("Yarra Valley Veterinary", "veterinary clinic", "Melbourne", "Australia", "yarravet.example.com.au", 4.5, 175),
    ("Galway Bay Bakery", "bakery", "Galway", "Ireland", "galwaybaybakery.example.ie", 4.3, 96),
    ("Truhlarstvi Novotny", "carpentry", "Olomouc", "Czech Republic", "truhlarstvi-novotny.example.cz", 4.0, 12),
]

# (company index (1-based), contact_name, contact_email, status, source,
#  service_interest, last_contacted_at, notes, created_at)
LEADS = [
    (1, "Oliver Hartley", "oliver@harbourlane.example.co.uk", "meeting", "cold_email",
     "Google Business Profile management", "2026-11-12", "Wants more emergency call-outs from Maps.", "2026-10-05"),
    (2, "Dr. Priya Nair", "priya@mapleridgedental.example.ca", "won", "referral",
     "Local SEO retainer", "2026-11-03", "Signed a 6-month retainer.", "2026-09-18"),
    (3, "Miguel Santos", "miguel@sunnysideauto.example.com", "contacted", "cold_email",
     "Visibility audit", "2026-11-10", "No reply to first e-mail yet.", "2026-11-02"),
    (4, "Chloe Bennett", "chloe@bondibreeze.example.com.au", "replied", "google_maps",
     "Review management", "2026-11-14", "Asked for pricing and examples.", "2026-10-21"),
    (5, "Sean Gallagher", "sean@liffeyroofing.example.ie", "new", "google_maps",
     "Visibility audit", None, "Low rating and few reviews; good audit candidate.", "2026-11-15"),
    (6, "Jana Kralova", "jana@udvoukocek.example.cz", "meeting", "referral",
     "Website redesign", "2026-11-13", "Meeting booked to review the current website.", "2026-10-28"),
    (7, "Emma Whitfield", "emma@northgatephysio.example.co.uk", "replied", "linkedin",
     "SEO articles", "2026-11-09", "Interested in two articles per month.", "2026-10-30"),
    (8, "Tyler Brooks", "tyler@prairiesky.example.ca", "lost", "cold_email",
     "Visibility audit", "2026-10-20", "Already works with another agency.", "2026-09-29"),
    (9, "Dana Whitaker", "dana@lonestarlocks.example.com", "new", "google_maps",
     "Google Business Profile management", None, "Profile is unclaimed.", "2026-11-17"),
    (10, "Dr. Hannah Lee", "hannah@yarravet.example.com.au", "contacted", "website",
     "Local SEO retainer", "2026-11-11", "Filled in the contact form.", "2026-11-08"),
    (11, "Aoife Byrne", "aoife@galwaybaybakery.example.ie", "won", "referral",
     "Photo shoot and editing", "2026-10-27", "Product photos delivered.", "2026-10-01"),
    (12, "Petr Novotny", "petr@truhlarstvi-novotny.example.cz", "contacted", "cold_email",
     "Website redesign", "2026-11-06", "Follow-up scheduled for next week.", "2026-10-25"),
    (4, "Liam Carter", "liam@bondibreeze.example.com.au", "new", "linkedin",
     "SEO articles", None, "Second contact at the same cafe (marketing).", "2026-11-16"),
    (1, "Sophie Marsh", "sophie@harbourlane.example.co.uk", "lost", "website",
     "Website redesign", "2026-10-15", "Budget postponed to next year.", "2026-09-22"),
]

# (lead index (1-based), activity_type, summary, activity_date)
ACTIVITIES = [
    (1, "email", "Sent cold e-mail with a short visibility audit.", "2026-10-05"),
    (1, "email", "Oliver replied and asked for a call.", "2026-10-09"),
    (1, "call", "Intro call, 20 minutes. Main goal: more Maps calls.", "2026-10-16"),
    (1, "meeting", "Online meeting, walked through the audit.", "2026-11-12"),
    (2, "call", "Referral call arranged by an existing client.", "2026-09-18"),
    (2, "meeting", "Proposal presented and accepted.", "2026-10-02"),
    (2, "note", "Retainer signed, onboarding started.", "2026-11-03"),
    (3, "email", "Sent cold e-mail with audit summary.", "2026-11-02"),
    (3, "email", "Sent first follow-up.", "2026-11-10"),
    (4, "email", "Reached out after reviewing their Maps profile.", "2026-10-21"),
    (4, "email", "Chloe replied asking for pricing.", "2026-11-14"),
    (6, "call", "Intro call with Jana about the website.", "2026-11-04"),
    (6, "meeting", "Meeting booked for a website review.", "2026-11-13"),
    (7, "email", "LinkedIn message, then e-mail with article samples.", "2026-10-30"),
    (7, "email", "Emma replied: interested in two articles per month.", "2026-11-09"),
    (8, "email", "Sent cold e-mail.", "2026-09-29"),
    (8, "email", "Tyler declined: works with another agency.", "2026-10-20"),
    (10, "email", "Answered the contact form inquiry.", "2026-11-11"),
    (11, "meeting", "On-site photo shoot.", "2026-10-13"),
    (11, "note", "Edited photos delivered.", "2026-10-27"),
    (12, "email", "Sent cold e-mail with redesign ideas.", "2026-10-25"),
    (12, "call", "Short call, asked to follow up later.", "2026-11-06"),
    (14, "email", "Sophie postponed the project.", "2026-10-15"),
]


def sql_literal(value: object) -> str:
    """Render a Python value as a SQL literal valid in both PostgreSQL and SQLite."""
    if value is None:
        return "NULL"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def check_in(column: str, allowed: tuple[str, ...]) -> str:
    return f"CHECK ({column} IN ({', '.join(sql_literal(v) for v in allowed)}))"


def schema(dialect: str) -> str:
    if dialect == "postgres":
        pk = "INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY"
        now = "TIMESTAMPTZ NOT NULL DEFAULT now()"
        today = "DATE NOT NULL DEFAULT CURRENT_DATE"
        rating = "NUMERIC(2,1)"
    else:
        pk = "INTEGER PRIMARY KEY AUTOINCREMENT"
        now = "TEXT NOT NULL DEFAULT (datetime('now'))"
        today = "TEXT NOT NULL DEFAULT (date('now'))"
        rating = "REAL"
    date = "DATE" if dialect == "postgres" else "TEXT"
    return f"""CREATE TABLE companies (
    id            {pk},
    name          TEXT NOT NULL UNIQUE,
    industry      TEXT NOT NULL,
    city          TEXT NOT NULL,
    country       TEXT NOT NULL,
    website       TEXT,
    google_rating {rating},
    review_count  INTEGER NOT NULL DEFAULT 0,
    created_at    {now}
);

CREATE TABLE leads (
    id                {pk},
    company_id        INTEGER NOT NULL REFERENCES companies(id),
    contact_name      TEXT NOT NULL,
    contact_email     TEXT,
    status            TEXT NOT NULL DEFAULT 'new' {check_in('status', LEAD_STATUSES)},
    source            TEXT NOT NULL {check_in('source', LEAD_SOURCES)},
    service_interest  TEXT,
    last_contacted_at {date},
    notes             TEXT,
    created_at        {today},
    updated_at        {now}
);

CREATE TABLE activities (
    id            {pk},
    lead_id       INTEGER NOT NULL REFERENCES leads(id),
    activity_type TEXT NOT NULL {check_in('activity_type', ACTIVITY_TYPES)},
    summary       TEXT NOT NULL,
    activity_date {today}
);
"""


def inserts() -> str:
    lines: list[str] = []

    def block(table: str, columns: str, rows: list[tuple]) -> None:
        lines.append(f"INSERT INTO {table} ({columns}) VALUES")
        rendered = ["    (" + ", ".join(sql_literal(v) for v in row) + ")" for row in rows]
        lines.append(",\n".join(rendered) + ";")
        lines.append("")

    block("companies", "name, industry, city, country, website, google_rating, review_count", COMPANIES)
    block(
        "leads",
        "company_id, contact_name, contact_email, status, source, service_interest, "
        "last_contacted_at, notes, created_at",
        LEADS,
    )
    block("activities", "lead_id, activity_type, summary, activity_date", ACTIVITIES)
    return "\n".join(lines)


def render(dialect: str) -> str:
    header = (
        f"-- Demo dataset: fictional companies and sales leads ({dialect}).\n"
        "-- GENERATED by scripts/generate_seed.py - edit the script, not this file.\n\n"
    )
    return header + schema(dialect) + "\n" + inserts()


def main() -> None:
    for dialect, path in (("postgres", POSTGRES_OUT), ("sqlite", SQLITE_OUT)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render(dialect), encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
