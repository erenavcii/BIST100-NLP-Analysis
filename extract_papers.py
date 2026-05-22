import pdfplumber
import os

folder = r'c:/Users/EREN/Desktop/npl slayts'
output_dir = r'c:/Users/EREN/Desktop/NLP/paper_texts'
os.makedirs(output_dir, exist_ok=True)

files = sorted([x for x in os.listdir(folder) if x.endswith('.pdf')])
print(f"Found {len(files)} files: {files}")

for fname in files:
    path = os.path.join(folder, fname)
    out_name = fname.replace('.pdf', '.txt')
    out_path = os.path.join(output_dir, out_name)
    
    print(f"Extracting: {fname}")
    with pdfplumber.open(path) as pdf:
        text = ''
        for i, page in enumerate(pdf.pages[:8]):  # first 8 pages
            t = page.extract_text()
            if t:
                text += f"\n--- Page {i+1} ---\n" + t
    
    with open(out_path, 'w', encoding='utf-8', errors='replace') as f:
        f.write(text)
    print(f"  -> Saved to {out_path} ({len(text)} chars)")

print("\nAll done!")
