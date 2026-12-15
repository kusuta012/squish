import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Item:
    name: str
    quantity: int
    price: float

    @property
    def total(self) -> float:
        return self.quantity * self.price


def load(path: Path) -> list[Item]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return [Item(row["name"], int(row["quantity"]), float(row["price"])) for row in reader]


def report(items: list[Item]) -> str:
    lines = [f"{item.name:<20}{item.quantity:>6}{item.total:>10.2f}" for item in items]
    lines.append(f"{'Total':<20}{'':>6}{sum(i.total for i in items):>10.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(load(Path("stock.csv"))))
