"""Orquestador inicial; todavía no ejecuta los métodos pendientes."""
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent
    for name in ("alternatives.csv", "criteria.csv", "metadata.json", "p1.csv"):
        if not (root / "data" / name).is_file():
            raise FileNotFoundError(name)
    print("Entradas presentes. Implementación matemática pendiente.")

if __name__ == "__main__":
    main()
