"""Generate the synthetic sales database for the fictional retailer "Quokka Gadgets".

Everything here is made up: names are drawn at random from small lists of common
first names and surnames, cities are Spanish cities, and the numbers are random.
The generator is deterministic (fixed seed) so evaluation gold answers are stable.

Usage:  sqlrag seed            (or)   python -m sql_rag_router.seed --db data/sales.db
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    city          TEXT NOT NULL,
    segment       TEXT NOT NULL CHECK (segment IN ('consumer', 'business')),
    signup_date   DATE NOT NULL
);
CREATE TABLE sales_reps (
    rep_id        INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    region        TEXT NOT NULL
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    sku           TEXT NOT NULL UNIQUE,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,
    unit_price    REAL NOT NULL
);
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    rep_id        INTEGER NOT NULL REFERENCES sales_reps(rep_id),
    order_date    DATE NOT NULL,
    status        TEXT NOT NULL
                  CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled'))
);
CREATE TABLE order_items (
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,
    discount      REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (order_id, product_id)
);
-- Operational tables owned by the support agent (not exposed to the SQL analyst).
CREATE TABLE support_tickets (
    ticket_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id      INTEGER REFERENCES orders(order_id),
    subject       TEXT NOT NULL,
    description   TEXT NOT NULL,
    priority      TEXT NOT NULL CHECK (priority IN ('low', 'normal', 'high')),
    status        TEXT NOT NULL DEFAULT 'open',
    created_at    TEXT NOT NULL
);
CREATE TABLE refunds (
    refund_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    amount_eur    REAL NOT NULL,
    reason        TEXT NOT NULL,
    approved_by   TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
"""

FIRST_NAMES = [
    "Alba", "Bruno", "Carla", "Diego", "Elena", "Fabio", "Gala", "Hugo", "Irene", "Jorge",
    "Lucas", "Mario", "Nora", "Óscar", "Paula", "Rubén", "Sara", "Tomás", "Vera", "Iker",
]  # fmt: skip
SURNAMES = [
    "García", "Martín", "Ruiz", "Navarro", "Torres", "Molina", "Ortega", "Delgado",
    "Castro", "Ramos", "Gil", "Serrano", "Blanco", "Suárez", "Vidal", "Prieto",
]  # fmt: skip
CITIES = ["Madrid", "Barcelona", "Valencia", "Sevilla", "Bilbao", "Zaragoza", "Málaga"]

SALES_REPS = [
    (1, "Marta Iglesias", "Centro"),
    (2, "Pablo Ferrer", "Este"),
    (3, "Lucía Romero", "Sur"),
    (4, "Andrés Varela", "Norte"),
    (5, "Nerea Campos", "Este"),
    (6, "Sergio Luque", "Centro"),
]

# (sku, name, category, unit_price). Three of these have product sheets in data/docs.
PRODUCTS = [
    ("QG-LAP-X1", "Aurora X1 Laptop", "laptops", 1149.0),
    ("QG-LAP-A5", "Aurora Air 5 Laptop", "laptops", 849.0),
    ("QG-MON-T4", "Terra 4K Monitor", "monitors", 389.0),
    ("QG-MON-T2", "Terra 27 QHD Monitor", "monitors", 259.0),
    ("QG-AUD-NB", "Nimbus Earbuds", "audio", 129.0),
    ("QG-AUD-NH", "Nimbus Over-Ear Headphones", "audio", 219.0),
    ("QG-WEA-PS", "Pulse Smartwatch", "wearables", 199.0),
    ("QG-WEA-PB", "Pulse Band", "wearables", 69.0),
    ("QG-ACC-BK", "Breeze Mechanical Keyboard", "accessories", 99.0),
    ("QG-ACC-GM", "Glide Wireless Mouse", "accessories", 39.0),
    ("QG-ACC-DK", "Dock-9 USB-C Hub", "accessories", 79.0),
    ("QG-ACC-PC", "Volt 65W Charger", "accessories", 45.0),
]

STATUS_WEIGHTS = {"delivered": 0.78, "shipped": 0.08, "processing": 0.04, "cancelled": 0.10}


def build_database(
    db_path: str | Path,
    *,
    seed: int = 42,
    n_customers: int = 80,
    n_orders: int = 600,
    overwrite: bool = True,
) -> Path:
    """Create (or recreate) the synthetic sales database and return its path."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        if not overwrite:
            return db_path
        db_path.unlink()

    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)

        customers = []
        for cid in range(1, n_customers + 1):
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(SURNAMES)}"
            segment = "business" if rng.random() < 0.25 else "consumer"
            signup = date(2023, 1, 1) + timedelta(days=rng.randint(0, 700))
            customers.append((cid, name, rng.choice(CITIES), segment, signup.isoformat()))
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
        conn.executemany("INSERT INTO sales_reps VALUES (?, ?, ?)", SALES_REPS)
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?)",
            [(i, *p) for i, p in enumerate(PRODUCTS, start=1)],
        )

        statuses, weights = zip(*STATUS_WEIGHTS.items())
        orders, items = [], []
        for oid in range(1, n_orders + 1):
            cust = rng.choice(customers)
            day = date(2025, 1, 1) + timedelta(days=rng.randint(0, 364))
            orders.append(
                (
                    oid,
                    cust[0],
                    rng.randint(1, len(SALES_REPS)),
                    day.isoformat(),
                    rng.choices(statuses, weights)[0],
                )
            )
            business = cust[3] == "business"
            for pid in rng.sample(range(1, len(PRODUCTS) + 1), k=rng.randint(1, 3)):
                qty = rng.randint(2, 10) if business else rng.randint(1, 2)
                discount = rng.choice([0.0, 0.05, 0.10]) if business else 0.0
                items.append((oid, pid, qty, PRODUCTS[pid - 1][3], discount))
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
        conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
        conn.commit()
    finally:
        conn.close()
    return db_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create the synthetic Quokka Gadgets sales DB.")
    parser.add_argument("--db", default="data/sales.db")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    path = build_database(args.db, seed=args.seed)
    print(f"Synthetic sales database written to {path}")


if __name__ == "__main__":
    main()
