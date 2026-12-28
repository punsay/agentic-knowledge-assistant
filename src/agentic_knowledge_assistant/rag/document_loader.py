
from pathlib import Path


def load_documents(directory: str) -> list[dict]:
    folder = Path(directory)

    if not folder.is_dir():
        raise FileNotFoundError(
            f"Knowledge directory not found: {directory}"
        )

    documents = []

    supported_extensions = {".txt", ".md"}

    for file_path in sorted(folder.rglob("*")):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        text = file_path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            continue

        documents.append({
            "text": text,
            "metadata": {
                "source": file_path.relative_to(folder).as_posix(),
            },
        })

    return documents


def main():
    documents = load_documents("knowledge")

    print(f"Total documents loaded: {len(documents)}")

    for document in documents:
        print("\n--- Document ---")
        print("Source:", document["metadata"]["source"])
        print("Characters:", len(document["text"]))
        print("Preview:", document["text"][:100])


if __name__ == "__main__":
    main()
