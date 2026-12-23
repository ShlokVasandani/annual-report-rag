#!/usr/bin/env python
# coding: utf-8

# In[4]:


import json
import re
from pathlib import Path
import pymupdf

def clean_block(text: str) -> str:
    text = text.replace("-\n","")  
    text = re.sub(r"\s+"," ",text)  
    return text.strip()

clean_block("Our reve-\nnue grew\n12%   this year.")

def extract_pages(pdf_path: str, company: str) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks", flags=pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_INHIBIT_SPACES)
        kept = []
        for b in blocks:
            text = clean_block(b[4])
            kind = b[6]                    
            if kind == 0 and text != "":
                kept.append(text)           
        page_text = "\n\n".join(kept)
        if(len(page_text)>=100):
            pages.append({
                "company": company,
                "page": page_num,
                "text": page_text
            })
    return pages

if __name__ == "__main__":
    all_pages = []
    for pdf_path in Path("data/raw").glob("*.pdf"):
        company = pdf_path.stem
        pages = extract_pages(pdf_path, company)               
        all_pages.extend(pages)         
        print(company, len(pages))

    with open("data/processed/pages.json", "w") as f:
        json.dump(all_pages, f)
    print("total", len(all_pages))


# In[ ]:





# In[ ]:




