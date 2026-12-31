# Dataset report + quality evaluation. Run in ONE Colab cell (T4 GPU).
from google.colab import drive
drive.mount('/content/drive')
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

base = "/content/drive/MyDrive/"
df = pd.read_csv(base + "english_grammar_text_correction_6000.csv")

print("=== DATASET ===")
print("Rows:", len(df), "| Columns:", list(df.columns))
print(df.head(5).to_string())
print("\nMissing values:\n", df.isna().sum())
print("\nSplits:\n", df["split"].value_counts())
print("\nError types:\n", df["error_type"].value_counts())
print("\nRepeated incorrect sentences:", df["incorrect"].duplicated().sum())

device = "cuda" if torch.cuda.is_available() else "cpu"
test = df[df["split"] == "test"].dropna(subset=["incorrect", "correct"])

# (type of test, input, a good answer)
cases = [
 ("already correct", "She goes to school every day.", "She goes to school every day."),
 ("multiple errors", "he dont has no freind", "He doesn't have any friends."),
 ("long paragraph", "Yesterday I go to the market. I buyed two apple. Then I come back home and eats them.",
  "Yesterday I went to the market. I bought two apples. Then I came back home and ate them."),
 ("name and number", "Hamza have 3 book in room 204.", "Hamza has 3 books in room 204."),
 ("technical terms", "PyTorch and FLAN-T5 is used in my project.", "PyTorch and FLAN-T5 are used in my project."),
]

models = {"my model": (base + "Grammar_Model_v4", "Correct the grammar: "),
          "CoEdIT": ("grammarly/coedit-large", "Fix grammatical errors in this sentence: ")}
report = pd.DataFrame(cases, columns=["test", "input", "reference"])

for name, (path, prompt) in models.items():
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()

    def run(sentences):
        out = []
        for i in range(0, len(sentences), 8):
            x = tok([prompt + s for s in sentences[i:i+8]], return_tensors="pt",
                    padding=True, truncation=True, max_length=128).to(device)
            with torch.no_grad():
                y = model.generate(**x, max_new_tokens=128, num_beams=4)
            out += tok.batch_decode(y, skip_special_tokens=True)
        return out

    preds = run(test["incorrect"].tolist())
    right = sum(p.strip() == c.strip() for p, c in zip(preds, test["correct"]))
    print(f"\n{name}: exact match on test split = {right}/{len(test)} ({100*right/len(test):.1f}%)")
    # this file tests each model alone, without the spell checker or website rules
    report[name] = run(report["input"].tolist())
    del model
    torch.cuda.empty_cache()

# Read each answer and score it yourself: 1 (bad) to 5 (very good)
for name in models:
    for item in ["correctness", "meaning kept", "fluency", "no unneeded edits"]:
        report[f"{name} - {item}"] = ""
report.to_csv(base + "evaluation_report.csv", index=False)
print("\n", report[["test", "input"] + list(models)].to_string())
print("\nSaved evaluation_report.csv to Google Drive. Fill in the score columns.")
