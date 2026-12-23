from pathlib import Path
from urllib.parse import unquote
import re


ROOT = Path(__file__).resolve().parents[1]

documents = [
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]

pattern = re.compile(r"\[[^\]]+\]\(([^)]+)\)")

missing = []
checked = 0

for document in documents:
    content = document.read_text(encoding="utf-8-sig")

    for match in pattern.finditer(content):
        target = match.group(1).strip()

        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue

        target = unquote(target.split("#", 1)[0])

        if not target:
            continue

        checked += 1
        path = (document.parent / target).resolve()

        if not path.exists():
            missing.append(
                (str(document.relative_to(ROOT)), target)
            )

print(f"Проверено документов: {len(documents)}")
print(f"Проверено локальных ссылок: {checked}")

if missing:
    for document, target in missing:
        print(f"Отсутствует: {document} -> {target}")

    raise SystemExit(1)

print("Все локальные ссылки существуют.")