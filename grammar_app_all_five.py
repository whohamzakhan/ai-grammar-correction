# All five features  (paste this whole file into ONE Colab cell)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspellchecker", "python-docx"])

from google.colab import drive
drive.mount('/content/drive')

import os, tempfile, re, html, difflib, torch, gradio as gr
from docx import Document
from spellchecker import SpellChecker
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

path = "/content/drive/MyDrive/Grammar_Model_v4"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
spell = SpellChecker()

def correct_sentence(s):
    x = tokenizer("Correct the grammar: " + s, return_tensors="pt",
                  truncation=True, max_length=128).to(device)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=128, num_beams=4)
    return tokenizer.decode(out[0], skip_special_tokens=True)

def fix_word(m):
    w = m.group()
    return w if w in spell else (spell.correction(w) or w)

def correct_text(text):
    text = re.sub(r"(?<![\w'’])[a-z]{3,}(?![\w'’])", fix_word, text)
    result = []
    for para in text.split("\n"):
        sentences = re.split(r"(?<=[.!?])\s+", para.strip())
        result.append(" ".join(correct_sentence(s) for s in sentences if s))
    return "\n".join(result)

# ---------- Find the changes ----------
def split_tokens(text):
    # each word or punctuation mark keeps the space before it
    return re.findall(r"\s*(?:\w+(?:['’]\w+)*|[^\w\s])", text)

def find_changes(original, fixed):
    a, b = split_tokens(original), split_tokens(fixed)
    matcher = difflib.SequenceMatcher(None, [t.strip() for t in a],
                                      [t.strip() for t in b], autojunk=False)
    parts = []   # (old text, new text, is it a change?)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            parts.append(("".join(a[i1:i2]), "".join(a[i1:i2]), False))
        elif op == "replace" and i2 - i1 == j2 - j1:
            # separate checkbox for each word
            parts += [(x, y, True) for x, y in zip(a[i1:i2], b[j1:j2])]
        else:
            parts.append(("".join(a[i1:i2]), "".join(b[j1:j2]), True))
    return parts

# ---------- Explain each change ----------
def explain(old, new):
    o, n = old.strip().lower(), new.strip().lower()
    groups = [{"is", "are", "am"}, {"was", "were"}, {"has", "have"},
              {"do", "does"}, {"don't", "doesn't"}]
    past = {("go","went"), ("see","saw"), ("buy","bought"), ("eat","ate"),
            ("write","wrote"), ("is","was"), ("are","were")}
    if o == n:
        return "Capitalisation: use the correct capital or small letter."
    if not re.search(r"\w", o + n):
        return "Punctuation: fix the punctuation mark."
    if {o, n} <= {"a", "an", "the", ""}:
        return "Article: check a, an or the."
    if (o, n) in past or n in (o + "ed", o + "d"):
        return "Tense: the verb should be in the past."
    if any(o in g and n in g for g in groups) or n in (o + "s", o + "es") or o in (n + "s", n + "es"):
        return "Agreement or plural: the word form must match the sentence."
    if o and o not in spell and n:
        return "Spelling: the word was misspelled."
    return "Grammar or wording: please review this change."

# ---------- File upload and download ----------
MAX_CHARS = 5000

def read_file(file):
    if file is None:
        return ""
    if file.lower().endswith(".docx"):
        text = "\n".join(p.text for p in Document(file).paragraphs)
    else:
        with open(file, encoding="utf-8-sig", errors="replace") as f:
            text = f.read()
    if not text.strip():
        raise gr.Error("This file is empty.")
    if len(text) > MAX_CHARS:
        raise gr.Error(f"File is too long. The limit is {MAX_CHARS} characters.")
    return text

def make_files(text):
    if not text.strip():
        return None
    folder = tempfile.mkdtemp()
    txt = os.path.join(folder, "corrected.txt")
    word = os.path.join(folder, "corrected.docx")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(text)
    doc = Document()
    for line in text.split("\n"):
        doc.add_paragraph(line)
    doc.save(word)
    return [txt, word]

def copy_box(**kw):
    try:
        return gr.Textbox(buttons=["copy"], **kw)   # newer Gradio
    except TypeError:
        return gr.Textbox(show_copy_button=True, **kw)

# ---------- Show colours ----------
def mark(text, colour, extra=""):
    if not text.strip():
        return html.escape(text)
    space = text[:len(text) - len(text.lstrip())]
    return (f"{space}<span style='background:{colour};color:black;{extra}'>"
            f"{html.escape(text.strip())}</span>")

def box(title, body):
    return (f"<h3>{title}</h3><div style='white-space:pre-wrap;line-height:2;"
            f"border:1px solid gray;border-radius:8px;padding:10px'>{body}</div>")

def analyse(text):
    if not text.strip() or len(text) > MAX_CHARS:
        msg = f"<p>Please enter between 1 and {MAX_CHARS} characters.</p>"
        return (msg, "", gr.CheckboxGroup(choices=[], value=[]), "", [], "")
    parts = find_changes(text, correct_text(text))
    left, right, choices, notes = "", "", [], []
    for i, (old, new, changed) in enumerate(parts):
        if changed:
            left += mark(old, "#ffb3b3", "text-decoration:line-through")
            right += mark(new, "#b7f0b1")
            label = f"{len(choices) + 1}. {old.strip() or '(nothing)'} → {new.strip() or '(remove)'}"
            choices.append((label, i))
            notes.append(f"{label}\n    {explain(old, new)}")
        else:
            left += html.escape(old)
            right += html.escape(new)
    ids = [i for _, i in choices]
    return (box("Original", left), box("Suggested", right),
            gr.CheckboxGroup(choices=choices, value=ids),
            apply_changes(ids, parts), parts,
            "\n".join(notes) or "No changes made.")

# ---------- Accept / reject ----------
def apply_changes(accepted, parts):
    return "".join(new if i in accepted else old
                   for i, (old, new, changed) in enumerate(parts))

# ---------- App ----------
gr.close_all()
with gr.Blocks(title="AI Grammar & Text Correction Tool") as app:
    gr.Markdown("# AI Grammar & Text Correction Tool\nIt can make mistakes, so please review each change.")
    upload = gr.File(label="Upload a .txt or .docx file (optional)",
                     file_types=[".txt", ".docx"], type="filepath")
    inp = gr.Textbox(lines=5, label="Your text")
    btn = gr.Button("Check my text", variant="primary")
    with gr.Row():
        before = gr.HTML()
        after = gr.HTML()
    picks = gr.CheckboxGroup(choices=[], label="Untick the changes you want to reject")
    final = copy_box(lines=5, label="Final text")
    downloads = gr.File(label="Download as .txt or .docx", file_count="multiple")
    why = gr.Textbox(lines=5, label="Why each change was suggested")
    parts_state = gr.State([])
    btn.click(analyse, inp, [before, after, picks, final, parts_state, why])
    upload.change(read_file, upload, inp)
    final.change(make_files, final, downloads)
    picks.change(apply_changes, [picks, parts_state], final)

app.launch(share=True)
