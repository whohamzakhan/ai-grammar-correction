# My grammar website. Run this whole file in ONE Colab cell.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspellchecker", "python-docx", "deep-translator"])

from google.colab import drive
from google.colab.output import eval_js
drive.mount('/content/drive')

import io, re, difflib, threading, torch
from docx import Document
from flask import Flask, request, jsonify, send_file
from werkzeug.serving import make_server
from spellchecker import SpellChecker
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ========== PART 1: THE BRAIN (your model) ==========
path = "/content/drive/MyDrive/Grammar_Model_v4"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
spell = SpellChecker()

def fix_spelling(text):
    def fix(m):
        w = m.group()
        return w if w in spell else (spell.correction(w) or w)
    return re.sub(r"(?<![\w'’])[a-z]{3,}(?![\w'’])", fix, text)

def fix_grammar(sentence):
    x = tokenizer("Correct the grammar: " + sentence, return_tensors="pt",
                  truncation=True, max_length=128).to(device)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=128, num_beams=4)
    return tokenizer.decode(out[0], skip_special_tokens=True)

# A much bigger ready-made model by Grammarly (about 3 GB, downloads each new session)
big_name = "grammarly/coedit-large"
big_tok = AutoTokenizer.from_pretrained(big_name)
big_model = AutoModelForSeq2SeqLM.from_pretrained(big_name).to(device).eval()

PROMPTS = {"strong": "Fix grammatical errors in this sentence: ",
           "formal": "Make this text more formal: ",
           "simple": "Make this text simpler: ",
           "rephrase": "Paraphrase this sentence: "}

def use_big(sentence, mode):
    x = big_tok(PROMPTS[mode] + sentence, return_tensors="pt",
                truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out = big_model.generate(**x, max_new_tokens=256, num_beams=4)
    return big_tok.decode(out[0], skip_special_tokens=True)

def correct(text, mode="strong"):
    # remove doubled small words such as "the the"
    text = re.sub(r"(?i)\b(the|a|an|to|is|of|and|in)( +\1\b)+", r"\1", text)
    if mode == "mine":
        text = fix_spelling(text)
    lines = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line.strip())
        lines.append(" ".join(fix_grammar(p) if mode == "mine" else use_big(p, mode)
                              for p in parts if p))
    return "\n".join(lines)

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
    if (n, o) in past:
        return "Verb form: use the base verb here, for example after did or didn't."
    if (o, n) in past or n in (o + "ed", o + "d"):
        return "Tense: the verb should be in the past."
    if any(o in g and n in g for g in groups) or n in (o + "s", o + "es") or o in (n + "s", n + "es"):
        return "Agreement or plural: the word form must match the sentence."
    if o and o not in spell and n:
        return "Spelling: the word was misspelled."
    return "Grammar or wording: please review this change."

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

# ========== PART 2: THE PAGE ==========
PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hamza's Grammar Checker</title>
<style>
  :root { --ink:#0b1f4d; --navy:#0b1f4d; --blue:#1565c0; --red:#8b0000; --cream:#f7f3ea; --teal:#00695c; --gold:#b8860b; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:'Segoe UI', sans-serif; background:#e9edf5; color:var(--ink); }
  header { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap;
           background:linear-gradient(110deg,var(--navy) 60%,var(--red)); color:white; padding:20px 28px; border-bottom:5px solid var(--gold); }
  h1 { margin:0; font-family:Georgia, serif; }
  header p { margin:4px 0 0; }
  main { display:grid; gap:16px; padding:16px; max-width:1300px; margin:auto; grid-template-columns:repeat(12,1fr); }
  section { background:white; border-radius:10px; padding:16px; border-top:6px solid var(--c); box-shadow:0 4px 14px #0b1f4d1f; }
  h2 { margin:0 0 10px; font-size:1.15rem; font-family:Georgia, serif; color:var(--c); }
  #write { grid-column:span 6; --c:var(--navy); }
  #output { grid-column:span 6; --c:var(--red); }
  #score { grid-column:span 4; --c:var(--gold); }
  #actions { grid-column:span 4; --c:var(--teal); }
  #upload { grid-column:span 4; --c:var(--blue); }
  #reasons { grid-column:span 8; --c:var(--red); }
  #past { grid-column:span 4; --c:var(--navy); }
  textarea, #result { width:100%; min-height:190px; padding:14px; border-radius:8px; background:var(--cream);
           border:1px solid #cfc6b0; color:var(--ink); font:1.1rem/2.2 Georgia, serif; }
  #result { white-space:pre-wrap; }
  button, select, input { font:inherit; max-width:100%; }
  button { padding:8px 14px; margin:6px 6px 0 0; border:2px solid var(--navy); border-radius:6px; background:white; color:var(--navy); cursor:pointer; }
  button:hover { background:var(--navy); color:white; }
  button.main, header button { background:var(--red); border-color:white; color:white; font-weight:bold; }
  select { padding:7px; border:2px solid var(--navy); border-radius:6px; }
  #stats { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  #stats b { background:var(--cream); border-left:5px solid var(--gold); padding:12px; }
  .change { border:0; margin:0; padding:2px 6px; background:#d8f3dc; color:#1b6e3c; }
  .change:hover { background:#b7e4c7; color:var(--ink); }
  .change s { color:var(--red); margin-right:6px; }
  .change.rejected { background:#f8dede; color:var(--ink); }
  li { margin-bottom:8px; }
  body.dark { background:#06112b; }
  body.dark section { background:#f7f3ea; filter:brightness(.85); }
  @media (max-width:850px) { main section { grid-column:span 12; } }
  main[hidden] { display:none; }
  #auth { max-width:360px; margin:40px auto; padding:24px; background:var(--cream); border-radius:12px; border-top:6px solid var(--red); }
  #auth input { display:block; width:100%; padding:10px; margin-bottom:10px; border:1px solid #cfc6b0; border-radius:6px; }
  #helper { grid-column:span 12; display:flex; align-items:center; gap:14px; }
  #bubble { background:white; padding:14px 18px; border-radius:18px; border:2px solid var(--blue); font-weight:bold; }
  #sign { font-size:2.6rem; }
  #arm { transform-origin:84px 82px; animation:wave 1.4s ease-in-out infinite; }
  .think .eye { animation:blink .6s infinite; }
  @keyframes wave { 50% { transform:rotate(22deg); } }
  @keyframes blink { 50% { opacity:.2; } }
  @media (prefers-reduced-motion:reduce) { #arm, .eye { animation:none !important; } }
  #urduBox { grid-column:span 6; --c:var(--teal); }
  #chartBox { grid-column:span 6; --c:var(--gold); }
  #urdu { background:var(--cream); color:var(--ink); padding:12px; margin-top:10px; font-size:1.35rem; line-height:2.4; white-space:pre-wrap; }
  .bar { background:linear-gradient(90deg,var(--navy),var(--red)); height:14px; border-radius:7px; margin:2px 0 10px; }
  #speak { border-radius:50%; width:84px; height:84px; padding:0; border-color:var(--red); color:var(--red); }
  #speak:hover, #speak.speaking { background:var(--red); color:white; }
  .speaking path[class] { animation:sound .9s infinite; }
  .speaking .w2 { animation-delay:.2s; } .speaking .w3 { animation-delay:.4s; }
  @keyframes sound { 0%,100% { opacity:.15; } 50% { opacity:1; } }
</style>
</head>
<body>
<header>
  <div><h1>Grammar &amp; Text Correction Tool</h1><p>Developed by Hamza Khan, BS Computer Science</p></div>
  <div><button id="dark">Night mode</button> <button id="out" hidden>Log out</button></div>
</header>
<form id="auth">
  <h2>Welcome</h2>
  <p>Log in, or create an account.</p>
  <input id="name" placeholder="Username" autocomplete="username">
  <input id="pass" type="password" placeholder="Password (8 or more)" autocomplete="current-password">
  <button class="main">Log in</button>
  <button type="button" id="signup">Sign up</button>
  <p id="authmsg" role="alert"></p>
</form>
<main hidden>
  <div id="helper">
    <svg id="bot" viewBox="0 0 120 130" width="110" role="img" aria-label="Robot helper">
      <path d="M60 24V10" stroke="#0b1f4d" stroke-width="4"/><circle cx="60" cy="8" r="6" fill="#d32f2f"/>
      <rect x="28" y="24" width="64" height="46" rx="14" fill="#1565c0"/>
      <rect x="36" y="33" width="48" height="28" rx="10" fill="white"/>
      <circle class="eye" cx="49" cy="45" r="5" fill="#0b1f4d"/><circle class="eye" cx="71" cy="45" r="5" fill="#0b1f4d"/>
      <path d="M50 54q10 6 20 0" fill="none" stroke="#0b1f4d" stroke-width="3"/>
      <rect x="36" y="74" width="48" height="42" rx="10" fill="#0b1f4d"/><circle cx="60" cy="94" r="9" fill="#ffc107"/>
      <path d="M36 82L20 104" stroke="#1565c0" stroke-width="10" stroke-linecap="round"/>
      <g id="arm"><path d="M84 82L102 60" stroke="#1565c0" stroke-width="10" stroke-linecap="round"/><circle cx="104" cy="56" r="8" fill="#d32f2f"/></g>
    </svg>
    <div id="bubble" role="status">Hello! Type or speak, and I will help you.</div>
    <div id="sign">👋</div>
  </div>
  <section id="write"><h2>Your text</h2>
    <textarea id="text" maxlength="5000" placeholder="Type or paste your text here"></textarea>
    <div id="count">0 words</div>
    <select id="mode" aria-label="Choose a task">
      <option value="strong">Fix grammar (strong model)</option>
      <option value="mine">Fix grammar (my own model)</option>
      <option value="formal">Make it formal</option>
      <option value="simple">Make it simpler</option>
      <option value="rephrase">Rephrase it</option>
    </select>
    <p><input id="keep" placeholder="Words to keep, e.g. Hamza, PyTorch" size="34"></p>
    <p><label><input type="checkbox" id="consent"> Save this text and my mistakes in my history</label></p>
    <button class="main" id="check">Correct my text</button>
    <button id="mic">🎤 Speak</button>
    <button id="clear">Clear</button>
    <p id="status" role="status"></p>
  </section>
  <section id="output"><h2>Corrected text</h2>
    <div id="result"></div>
    <button id="speak" aria-label="Read aloud" title="Read aloud">
      <svg viewBox="0 0 64 48" width="56" height="42" aria-hidden="true">
        <path d="M6 17h10L30 6v36L16 31H6z" fill="currentColor"/>
        <g fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round">
          <path class="w1" d="M37 17q6 7 0 14"/><path class="w2" d="M45 11q11 13 0 26"/><path class="w3" d="M53 5q16 19 0 38"/>
        </g></svg></button><br>
    <button id="yes">Accept all</button><button id="no">Reject all</button>
    <p>Click a highlighted change to accept or reject it.</p>
  </section>
  <section id="urduBox"><h2>Urdu meaning</h2><button id="urduBtn">Show Urdu meaning</button>
    <div id="urdu" dir="rtl" lang="ur"></div></section>
  <section id="chartBox"><h2>My common mistakes</h2><div id="chart">No mistakes recorded yet.</div></section>
  <section id="score"><h2>Writing report</h2><div id="stats">Correct a text to see its report.</div></section>
  <section id="actions"><h2>Save and share</h2>
    <button id="copy">Copy</button><button id="txt">Download .txt</button>
    <button id="word">Download .docx</button>
  </section>
  <section id="upload"><h2>Upload a file</h2><p>Choose a .txt or .docx file.</p>
    <input type="file" id="file" accept=".txt,.docx"></section>
  <section id="reasons"><h2>Explanation of changes</h2><ol id="why"></ol></section>
  <section id="past"><h2>Recent texts</h2><div id="history"></div><button id="wipe">Delete my history</button></section>
</main>
<script>
const $ = id => document.getElementById(id);
let parts = [];
let past = [];
let token = "";

function countWords() {
  const t = $("text").value.trim();
  $("count").textContent = (t ? t.split(/\s+/).length : 0) + " words";
}
function finalText() {
  return parts.map(p => p.changed && p.rejected ? p.old : p.new).join("");
}
function showResult() {
  $("result").replaceChildren();
  parts.forEach(p => {
    if (!p.changed) { $("result").append(p.new); return; }
    const b = document.createElement("button");
    b.className = "change" + (p.rejected ? " rejected" : "");
    if (p.rejected) {
      b.textContent = p.old.trim() || "(not added)";
    } else {
      const s = document.createElement("s");
      s.textContent = p.old.trim();
      b.append(s, p.new.trim() || "(removed)");
    }
    b.onclick = () => { p.rejected = !p.rejected; showResult(); };
    const space = (p.new || p.old).match(/^\s*/)[0];
    $("result").append(space, b);
  });
}
function showHistory() {
  $("history").replaceChildren(...past.map(t => {
    const b = document.createElement("button");
    b.textContent = t.slice(0, 40);
    b.onclick = () => { $("text").value = t; countWords(); };
    return b;
  }));
}
async function send(url, options = {}) {
  options.headers = {...options.headers, "X-Token": token};
  const reply = await fetch(url, options);
  if (!reply.ok) throw new Error();
  return reply;
}
const asJson = text => ({method:"POST", headers:{"Content-Type":"application/json"},
                         body:JSON.stringify({text, mode:$("mode").value, keep:$("keep").value, save:$("consent").checked})});
function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
}

$("text").oninput = countWords;
$("check").onclick = async () => {
  const text = $("text").value;
  if (!text.trim()) { $("status").textContent = "Please write something first."; return; }
  $("status").textContent = "Checking...";
  robot("Let me check...", "🤔", true); $("urdu").textContent = "";
  $("check").disabled = true;
  try {
    const data = await (await send("correct", asJson(text))).json();
    parts = data.parts;
    parts.forEach(p => p.rejected = p.keep);
    showResult();
    const notes = parts.filter(p => p.changed);
    const n = text.trim().split(/\s+/).length;
    const stats = ["Words: " + n, "Sentences: " + (text.match(/[^.!?]+[.!?]*/g) || []).length,
                   "Changes: " + notes.length];
    if (["strong", "mine"].includes($("mode").value))
      stats.push("Score: " + Math.max(0, Math.round(100 - 100 * notes.length / n)) + "/100");
    $("stats").replaceChildren(...stats.map(t => {
      const b = document.createElement("b"); b.textContent = t; return b;
    }));
    $("why").replaceChildren(...notes.map(p => {
      const li = document.createElement("li");
      li.textContent = (p.old.trim() || "(nothing)") + " → " + (p.new.trim() || "(removed)") + ": " + p.why;
      return li;
    }));
    $("status").textContent = notes.length + " change(s) suggested.";
    robot(notes.length ? "I found " + notes.length + " change(s)." : "Great! No changes needed.", notes.length ? "✏️" : "👍");
    await loadChart();
    await loadHistory();
  } catch (e) {
    $("status").textContent = "Could not reach the server. Check that Colab is still connected.";
    robot("Something went wrong.", "⚠️");
  }
  $("check").disabled = false;
};
$("clear").onclick = () => {
  $("text").value = ""; $("file").value = ""; parts = [];
  showResult(); $("stats").replaceChildren(); speechSynthesis.cancel(); quiet(); $("why").replaceChildren(); $("status").textContent = ""; $("urdu").textContent = ""; countWords();
};
$("file").onchange = async () => {
  const form = new FormData();
  if (!$("file").files[0]) return;
  form.append("file", $("file").files[0]);
  try {
    const data = await (await send("upload", {method:"POST", body:form})).json();
    $("text").value = data.text.slice(0, 5000);
    countWords();
    $("status").textContent = data.text.length > 5000 ? "Only the first 5000 characters were loaded." : "File loaded.";
  } catch (e) { $("status").textContent = "Could not read that file."; }
};
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(finalText()); $("status").textContent = "Copied."; }
  catch (e) { $("status").textContent = "Copy was blocked. Select the text and press Ctrl+C."; }
};
$("txt").onclick = () => { if (parts.length) save(new Blob([finalText()]), "corrected.txt"); };
$("word").onclick = async () => {
  if (!parts.length) return;
  try { save(await (await send("docx", asJson(finalText()))).blob(), "corrected.docx"); }
  catch (e) { $("status").textContent = "Could not create the Word file."; }
};
const setAll = r => { parts.forEach(p => p.rejected = r); showResult(); };
$("yes").onclick = () => setAll(false);
$("no").onclick = () => setAll(true);
function quiet() { $("speak").classList.remove("speaking"); }
$("speak").onclick = () => {
  const on = $("speak").classList.contains("speaking");
  speechSynthesis.cancel(); quiet();
  if (on) return;                       // second click stops the voice
  if (!finalText()) { robot("Correct a text first.", "☝️"); return; }
  const voice = new SpeechSynthesisUtterance(finalText());
  voice.lang = "en-US";
  voice.onend = voice.onerror = () => { quiet(); robot("Finished reading.", "👍"); };
  $("speak").classList.add("speaking");
  robot("I am reading it aloud.", "🔊");
  speechSynthesis.speak(voice);
};
$("dark").onclick = () => document.body.classList.toggle("dark");
$("text").onkeydown = e => { if (e.ctrlKey && e.key === "Enter") $("check").click(); };
async function loadHistory(method = "GET") {
  past = (await (await send("history", {method})).json()).texts;
  showHistory();
}
async function enter(action) {
  $("authmsg").textContent = "Please wait...";
  try {
    const reply = await fetch(action, {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({name:$("name").value, password:$("pass").value})});
    const data = await reply.json();
    if (!reply.ok) { $("authmsg").textContent = data.error; return; }
    token = data.token;
    $("auth").hidden = true; $("out").hidden = false;
    document.querySelector("main").hidden = false;
    await loadHistory();
    await loadChart();
  } catch (e) { $("authmsg").textContent = "Could not reach the server."; }
}
$("auth").onsubmit = e => { e.preventDefault(); enter("login"); };
$("signup").onclick = () => enter("signup");
$("out").onclick = async () => {
  try { await send("logout", {method:"POST"}); } catch (e) {}
  location.reload();
};
$("wipe").onclick = async () => { await loadHistory("DELETE"); await loadChart(); };
function robot(message, sign, busy) {
  $("bubble").textContent = message;
  $("sign").textContent = sign;
  $("bot").classList.toggle("think", !!busy);
}
async function loadChart() {
  const rows = (await (await send("stats")).json()).rows;
  if (!rows.length) { $("chart").textContent = "No mistakes recorded yet."; return; }
  $("chart").replaceChildren(...rows.map(([kind, count]) => {
    const row = document.createElement("div"), bar = document.createElement("div");
    row.textContent = kind + ": " + count;
    bar.className = "bar";
    bar.style.width = (100 * count / rows[0][1]) + "%";
    row.append(bar);
    return row;
  }));
}
$("urduBtn").onclick = async () => {
  if (!finalText()) { robot("Correct a text first.", "☝️"); return; }
  robot("Translating...", "🤔", true);
  $("urdu").textContent = "";
  try {
    const reply = await fetch("urdu", {...asJson(finalText()),
      headers:{"Content-Type":"application/json", "X-Token":token}});
    const data = await reply.json();
    if (!reply.ok) throw new Error(data.error);
    $("urdu").textContent = data.urdu;
    robot("Here is the Urdu meaning.", "👍");
  } catch (e) { robot("Translation failed. " + e.message, "⚠️"); }
};
const Speech = window.SpeechRecognition || window.webkitSpeechRecognition;
$("mic").onclick = () => {
  if (!Speech) { robot("Voice typing needs Chrome or Edge.", "⚠️"); return; }
  const listener = new Speech();
  listener.lang = "en-US";
  listener.onresult = e => {
    $("text").value = ($("text").value + " " + e.results[0][0].transcript).trim();
    countWords();
    robot("I heard you.", "👍");
  };
  listener.onerror = () => robot("I could not hear you. Allow the microphone.", "⚠️");
  listener.start();
  robot("Listening... speak now.", "👂");
};
</script>
</body>
</html>
"""

# ========== PART 3: THE SERVER ==========
# Urdu meaning using Google Translate (needs internet, no big model to download)
from deep_translator import GoogleTranslator

def to_urdu(text):
    translator = GoogleTranslator(source="en", target="ur")
    return "\n".join(translator.translate(line[:4900]) if line.strip() else ""
                     for line in text.split("\n"))

app = Flask(__name__)
import sqlite3, secrets
from werkzeug.security import generate_password_hash, check_password_hash

# ---------- Accounts and private history ----------
DB = "/content/drive/MyDrive/grammar_users.db"   # never upload this file to GitHub
tokens = {}                                       # who is logged in right now

def query(sql, args=()):
    con = sqlite3.connect(DB)
    with con:
        rows = con.execute(sql, args).fetchall()
    con.close()
    return rows

query("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, password TEXT)")
query("CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, name TEXT, text TEXT)")

def current_user():
    return tokens.get(request.headers.get("X-Token", ""))

@app.before_request
def need_login():
    if request.path in ("/correct", "/upload", "/docx", "/history", "/urdu", "/stats") and not current_user():
        return jsonify(error="Please log in."), 401

@app.route("/<any(signup, login):action>", methods=["POST"])
def account(action):
    data = request.get_json()
    name = data.get("name", "").strip().lower()
    password = data.get("password", "")
    found = query("SELECT password FROM users WHERE name=?", (name,))
    if action == "signup":
        if len(name) < 3 or len(password) < 8:
            return jsonify(error="Use 3+ letters for the name and 8+ for the password."), 400
        if found:
            return jsonify(error="That name is already taken."), 400
        query("INSERT INTO users VALUES (?, ?)", (name, generate_password_hash(password)))
    elif not found or not check_password_hash(found[0][0], password):
        return jsonify(error="Wrong name or password."), 400
    token = secrets.token_hex(24)
    tokens[token] = name
    return jsonify(token=token, name=name)

@app.route("/logout", methods=["POST"])
def logout():
    tokens.pop(request.headers.get("X-Token", ""), None)
    return jsonify(ok=True)

@app.route("/history", methods=["GET", "DELETE"])
def history_route():
    if request.method == "DELETE":
        query("DELETE FROM history WHERE name=?", (current_user(),))
        query("DELETE FROM mistakes WHERE name=?", (current_user(),))
    rows = query("SELECT text FROM history WHERE name=? ORDER BY id DESC LIMIT 5", (current_user(),))
    return jsonify(texts=[r[0] for r in rows])

query("CREATE TABLE IF NOT EXISTS mistakes (name TEXT, kind TEXT)")

@app.route("/urdu", methods=["POST"])
def urdu_route():
    try:
        return jsonify(urdu=to_urdu(request.get_json().get("text", "")[:5000]))
    except Exception as e:                  # show the real reason on the page
        return jsonify(error=f"{type(e).__name__}: {e}"), 500

@app.route("/stats")
def stats_route():
    rows = query("SELECT kind, COUNT(*) FROM mistakes WHERE name=? GROUP BY kind ORDER BY 2 DESC",
                 (current_user(),))
    return jsonify(rows=rows)

# Keep names, numbers and listed technical terms unless the user accepts the change
def protected(i, parts, words):
    old, new, _ = parts[i]
    if re.search(r"\d", old + new):
        return True
    found = set(re.findall(r"\w+", old.lower()))
    if found & words:
        return True
    before = "".join(p[0] for p in parts[:i]).rstrip()
    word = old.strip()
    mid_sentence = bool(before) and before[-1] not in ".!?"
    return mid_sentence and word[:1].isupper() and word != "I" and new.strip().lower() != word.lower()

@app.route("/")
def home():
    return PAGE

@app.route("/correct", methods=["POST"])
def correct_route():
    data = request.get_json()
    text = data.get("text", "")[:5000]
    mode = data.get("mode", "strong")
    if mode != "mine" and mode not in PROMPTS:
        mode = "strong"
    parts = find_changes(text, correct(text, mode))
    save = data.get("save") is True        # save only with consent
    words = set(re.findall(r"\w+", str(data.get("keep", "")).lower()))
    if save and text.strip():
        query("INSERT INTO history (name, text) VALUES (?, ?)", (current_user(), text))
    if save and mode in ("strong", "mine"):      # style changes are not mistakes
        for o, n, changed in parts:
            if changed:
                query("INSERT INTO mistakes VALUES (?, ?)", (current_user(), explain(o, n).split(":")[0]))
    return jsonify(parts=[{"old": o, "new": n, "changed": c,
                           "why": explain(o, n) if c else "",
                           "keep": c and protected(i, parts, words)} for i, (o, n, c) in enumerate(parts)])

@app.route("/upload", methods=["POST"])
def upload_route():
    f = request.files["file"]
    if f.filename.lower().endswith(".docx"):
        text = "\n".join(p.text for p in Document(f.stream).paragraphs)
    else:
        text = f.read().decode("utf-8-sig", errors="replace")
    return jsonify(text=text)

@app.route("/docx", methods=["POST"])
def docx_route():
    doc = Document()
    for line in request.get_json()["text"].split("\n"):
        doc.add_paragraph(line)
    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return send_file(out, as_attachment=True, download_name="corrected.docx")

if "server" in globals():
    server.shutdown()           # stop the old website before starting a new one
server = make_server("127.0.0.1", 0, app, threaded=True)
threading.Thread(target=server.serve_forever, daemon=True).start()

print("Open your website:", eval_js(f"google.colab.kernel.proxyPort({server.port})"))
