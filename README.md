# AI Grammar & Text Correction Tool (Project No. 4)
Hamza Khan, ID 19079, Section G, BS CS

Finds and corrects English grammar, spelling and punctuation. Users review each change.

## Features
Text, .txt and .docx input; highlighted changes; accept/reject; explanations; protection of numbers and listed words; copy and download; signup/login; history saved with consent; mistake chart; voice typing; read aloud; Urdu meaning.

## Models and services
- FLAN-T5 Small, fine-tuned by me
- grammarly/coedit-large, ready-made (non-commercial license)
- Google Translate (translated text is sent to Google)

## Dataset
english_grammar_text_correction_6000.csv
- Source and license: Original source unknown; license not verified.
- Limitations: mostly synthetic and subject-verb agreement; few spelling and tense examples.

## Run
1. Open Google Colab with a T4 GPU.
2. Put Grammar_Model_v4 and the CSV in Google Drive.
3. Run my_website_v9.py and open the link.
4. Run evaluate_project.py for testing.

## Limitations
It can miss or wrongly change words. Explanations and name protection use simple rules. Security is demo-level.
