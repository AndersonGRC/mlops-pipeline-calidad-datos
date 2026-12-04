"""Imprime los objetivos del Makefile documentados con '## ' (multiplataforma)."""
import re
import sys
from pathlib import Path

PATTERN = re.compile(r"^([a-zA-Z0-9_-]+):.*?## (.*)$")


def main(makefile: str = "Makefile") -> None:
    print("Uso: make <objetivo> [PYTHON=ruta/al/python]\n")
    for line in Path(makefile).read_text(encoding="utf-8").splitlines():
        match = PATTERN.match(line)
        if match:
            print(f"  {match.group(1):<11} {match.group(2)}")
    print("\nComando principal: make all")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    main(sys.argv[1] if len(sys.argv) > 1 else "Makefile")
