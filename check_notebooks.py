import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

paths = sorted(Path("notebooks").glob("*.ipynb"))

assert len(paths) == 3, "Expected three notebooks"

for path in paths:

    print("\nChecking:", path.name)

    notebook = json.loads(
        path.read_text(encoding="utf-8-sig")
    )

    namespace = {
        "__name__": "__main__",
        "display": print
    }

    for index, cell in enumerate(notebook["cells"]):

        if cell["cell_type"] == "code":

            source = "".join(cell["source"])

            exec(
                compile(source, str(path) + f":{index}", "exec"),
                namespace
            )

    print("PASSED:", path.name)

print("\nAll notebooks passed successfully!")