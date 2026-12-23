import json
def split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks = []
    for start in range(0, len(words), size-overlap):
        piece = words[start : start+size]
        chunks.append(" ".join(piece))
        if (size+start) >= len(words) :
            break
    return chunks
def chunk_fixed(pages: list[dict], size: int = 150, overlap: int = 30) -> list[dict]:
    chunks = []
    for p in pages:
        for piece in split_words(p['text'], size, overlap):  
            chunks.append({
                "company": p['company'],
                "page": p['page'],
                "text": piece,
            })
    return chunks
def split_paragraphs(text: str, max_words: int) -> list[str]:
    chunks = []
    current = []
    for para in text.split("\n\n"):
        words = para.split()
        if len(words) > max_words:
            if current:                     
                chunks.append(" ".join(current))
                current = []
            chunks.extend(split_words(para, max_words, 0))
            continue                        
        if current and len(current) + len(words) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.extend(words)
        
    if current:
        chunks.append(" ".join(current))
    return chunks
def chunk_paragraph(pages: list[dict], max_words: int = 150) -> list[dict]:
    chunks = []
    for p in pages:
        for piece in split_paragraphs(p['text'], max_words):  
            chunks.append({
                "company": p['company'],
                "page": p['page'],
                "text": piece,
            })
    return chunks
if __name__ == "__main__":
    with open("data/processed/pages.json") as f:
        pages = json.load(f)

    for name, chunks in [("fixed", chunk_fixed(pages)), ("para", chunk_paragraph(pages))]:
        with open(f"data/processed/chunks_{name}.json", "w") as f:
            json.dump(chunks, f)
        print(name, len(chunks))
