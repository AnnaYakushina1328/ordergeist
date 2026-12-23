from pathlib import Path
import shutil

output = Path("reports/benchmark")
archive = output / "initial"

archive.mkdir(exist_ok=True)

for path in output.iterdir():
    if path.is_file():
        shutil.copy2(path, archive / path.name)

path = Path("src/benchmark.py")
text = path.read_text(encoding="utf-8-sig")

old = """200, workload, SEED"""

new = """200, workload,
            SEED + 1 if workload == "unique" else SEED"""

assert text.count(old) == 1

text = text.replace(old, new, 1)

path.write_text(text, encoding="utf-8")

print("Первоначальные результаты сохранены")
print("Прогрев исправлен")
