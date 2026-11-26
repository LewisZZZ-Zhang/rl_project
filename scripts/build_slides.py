"""Render the maintained eight-dimensional research presentation."""
from pathlib import Path


def main():
    """Copy the reviewed template without injecting removed experiments."""
    root = Path(__file__).resolve().parents[1]
    source = root / "doc/SLIDES.template.html"
    target = root / "doc/SLIDES.html"
    target.write_text(source.read_text())
    print(target)


if __name__ == "__main__":
    main()
