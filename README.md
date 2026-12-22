# AI Grammar & Text Correction Tool

**Project No. 4** by Hamza Khan (ID 19079, Section G, BS CS)

This tool corrects mistakes in English text using a fine-tuned FLAN-T5 Small model, a spell checker and Gradio.

## Features
1. Highlights changes
2. Lets you accept or reject each change
3. Uploads .txt and .docx files
4. Copies or downloads the result
5. Explains each change

## How to run
1. Open Google Colab and turn on the T4 GPU.
2. Put the `Grammar_Model_v4` folder in Google Drive (not included here).
3. Run `grammar_app_all_five.py` in a cell.
4. Open the gradio.live link.

## Limitations
- It can miss or wrongly change words.
- Much of the training data is synthetic.
- Explanations are based on simple rules.
