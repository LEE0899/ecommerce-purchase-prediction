import argparse
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_EVENTS_PATH = Path(
    os.environ.get("DUMMY_EVENTS_PATH", str(DATA_DIR / "dummy_events.csv"))
)
DEFAULT_FEATURES_PATH = Path(
    os.environ.get("DUMMY_FEATURES_PATH", str(DATA_DIR / "dummy_features.csv"))
)

EVENT_COLUMNS = [
    "session_id",
    "event_time",
    "event_type",
    "product_id",
    "brand",
    "price",
]
FEATURE_COLUMNS = [
    "view_count",
    "cart_count",
    "remove_count",
    "session_duration",
    "avg_price",
    "unique_products",
    "unique_brands",
    "hour_of_day",
    "day_of_week",
    "purchase",
]
BRANDS = [
    "Avene",
    "Clinique",
    "Dior",
    "Estee Lauder",
    "Innisfree",
    "Kiehls",
    "Laneige",
    "MAC",
    "NARS",
    "Sulwhasoo",
]
PRODUCT_TYPES = [
    "ampoule",
    "cleanser",
    "cream",
    "cushion",
    "essence",
    "foundation",
    "lipstick",
    "mask",
    "serum",
    "toner",
]


def build_product_catalog(rng: random.Random, size: int = 240) -> list[dict[str, object]]:
    catalog: list[dict[str, object]] = []
    for index in range(size):
        brand = rng.choice(BRANDS)
        product_type = rng.choice(PRODUCT_TYPES)
        base_price = round(rng.uniform(8.0, 180.0), 2)
        catalog.append(
            {
                "product_id": f"P{1000 + index}",
                "brand": brand,
                "product_type": product_type,
                "base_price": base_price,
            }
        )

    return catalog


def append_event(
    records: list[dict[str, object]],
    session_id: str,
    event_time: datetime,
    event_type: str,
    product: dict[str, object],
    price_multiplier: float,
) -> None:
    price = round(float(product["base_price"]) * price_multiplier, 2)
    records.append(
        {
            "session_id": session_id,
            "event_time": event_time.strftime("%Y-%m-%d %H:%M:%S"),
            "event_type": event_type,
            "product_id": product["product_id"],
            "brand": product["brand"],
            "price": price,
        }
    )


def generate_dummy_events(num_sessions: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    catalog = build_product_catalog(rng)
    base_time = datetime(2025, 1, 1, 9, 0, 0)
    records: list[dict[str, object]] = []

    for session_number in range(num_sessions):
        session_id = f"S{session_number + 1:05d}"
        session_start = base_time + timedelta(minutes=rng.randint(0, 60 * 24 * 90))
        current_time = session_start
        engagement = rng.betavariate(2.4, 2.1)
        candidate_count = rng.randint(2, 7)
        session_products = rng.sample(catalog, k=candidate_count)
        event_total = max(2, int(rng.gauss(4 + engagement * 8, 1.8)))
        active_cart: list[dict[str, object]] = []
        price_multiplier = rng.uniform(0.92, 1.08)

        for _ in range(event_total):
            product = rng.choice(session_products)
            append_event(records, session_id, current_time, "view", product, price_multiplier)
            current_time += timedelta(seconds=rng.randint(20, 180))

            cart_probability = min(0.82, 0.08 + engagement * 0.62)
            if rng.random() < cart_probability:
                append_event(records, session_id, current_time, "cart", product, price_multiplier)
                active_cart.append(product)
                current_time += timedelta(seconds=rng.randint(15, 90))

        remove_probability = max(0.06, 0.32 - engagement * 0.18)
        removable_items = list(active_cart)
        for product in removable_items:
            if rng.random() < remove_probability:
                append_event(
                    records,
                    session_id,
                    current_time,
                    "remove_from_cart",
                    product,
                    price_multiplier,
                )
                active_cart.remove(product)
                current_time += timedelta(seconds=rng.randint(20, 120))

        purchase_probability = min(
            0.92,
            0.03 + engagement * 0.55 + min(len(active_cart), 3) * 0.1,
        )
        if active_cart and rng.random() < purchase_probability:
            purchased_product = rng.choice(active_cart)
            append_event(
                records,
                session_id,
                current_time,
                "purchase",
                purchased_product,
                price_multiplier,
            )

    events = pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)
    return events.sort_values(["session_id", "event_time"]).reset_index(drop=True)


def build_session_features(events: pd.DataFrame) -> pd.DataFrame:
    required_columns = set(EVENT_COLUMNS)
    missing_columns = required_columns.difference(events.columns)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"Event data is missing required columns: {missing_text}")

    working = events.copy()
    working["event_time"] = pd.to_datetime(working["event_time"])

    event_counts = pd.crosstab(working["session_id"], working["event_type"]).reindex(
        columns=["view", "cart", "remove_from_cart", "purchase"],
        fill_value=0,
    )
    event_counts = event_counts.rename(
        columns={
            "view": "view_count",
            "cart": "cart_count",
            "remove_from_cart": "remove_count",
        }
    )

    grouped = working.groupby("session_id", sort=True)
    session_start = grouped["event_time"].min()
    session_end = grouped["event_time"].max()
    day_of_week = ((session_start.dt.dayofweek + 1) % 7) + 1

    features = pd.DataFrame(
        {
            "view_count": event_counts["view_count"],
            "cart_count": event_counts["cart_count"],
            "remove_count": event_counts["remove_count"],
            "session_duration": (
                (session_end - session_start).dt.total_seconds() / 60
            ).round(2),
            "avg_price": grouped["price"].mean().round(2),
            "unique_products": grouped["product_id"].nunique(),
            "unique_brands": grouped["brand"].nunique(),
            "hour_of_day": session_start.dt.hour,
            "day_of_week": day_of_week,
            "purchase": event_counts["purchase"].gt(0).astype(int),
        }
    )

    return features.reset_index(drop=True)[FEATURE_COLUMNS]


def save_dummy_datasets(
    events: pd.DataFrame,
    features: pd.DataFrame,
    events_path: Path = DEFAULT_EVENTS_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
) -> tuple[Path, Path]:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(events_path, index=False)
    features.to_csv(features_path, index=False)
    return events_path, features_path


def ensure_dummy_feature_data(
    num_sessions: int = 1000,
    seed: int = 42,
    events_path: Path = DEFAULT_EVENTS_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
) -> Path:
    if features_path.exists():
        return features_path

    if events_path.exists():
        events = pd.read_csv(events_path)
    else:
        events = generate_dummy_events(num_sessions=num_sessions, seed=seed)
        events_path.parent.mkdir(parents=True, exist_ok=True)
        events.to_csv(events_path, index=False)

    features = build_session_features(events)
    features_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(features_path, index=False)
    return features_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dummy event data and session-level training features."
    )
    parser.add_argument("--sessions", type=int, default=1000, help="Number of sessions")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--events-path",
        type=Path,
        default=DEFAULT_EVENTS_PATH,
        help="Output path for raw event data",
    )
    parser.add_argument(
        "--features-path",
        type=Path,
        default=DEFAULT_FEATURES_PATH,
        help="Output path for session features",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = generate_dummy_events(num_sessions=args.sessions, seed=args.seed)
    features = build_session_features(events)
    events_path, features_path = save_dummy_datasets(
        events=events,
        features=features,
        events_path=args.events_path,
        features_path=args.features_path,
    )

    purchase_rate = round(features["purchase"].mean(), 4)
    print(f"Generated {len(events)} event rows -> {len(features)} sessions")
    print(f"Saved raw events to {events_path}")
    print(f"Saved session features to {features_path}")
    print(f"Purchase rate: {purchase_rate}")


if __name__ == "__main__":
    main()
