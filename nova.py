from llama_cpp import Llama
from rich.console import Console
from rich.syntax import Syntax
import requests
import re
import threading
import time
import itertools
import sys

console = Console()

MODEL_PATH = "models/model.gguf"

SYSTEM_PROMPT = """
You are Nova, a helpful AI.

If the user asks to view a GitHub repo, respond ONLY with:
github-view("owner/repo")

Keep responses simple and friendly.
"""

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=10,
    n_batch=512,
    use_mmap=True,
    verbose=False
)

messages = []

GITHUB_API = "https://api.github.com"

def fetch_repo_contents(repo, path=""):
    url = f"{GITHUB_API}/repos/{repo}/contents/{path}"
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

def get_file_content(url):
    r = requests.get(url)
    if r.status_code == 200:
        return r.text
    return ""

def walk_repo(repo, max_files=8):
    files = []
    stack = [""]
    while stack and len(files) < max_files:
        path = stack.pop()
        contents = fetch_repo_contents(repo, path)
        if not contents:
            continue
        for item in contents:
            if item["type"] == "dir":
                stack.append(item["path"])
            elif item["type"] == "file":
                if item["name"].endswith((".py", ".js", ".ts", ".java", ".cpp", ".c")):
                    code = get_file_content(item["download_url"])
                    files.append((item["path"], code))
                    if len(files) >= max_files:
                        break
    return files

def load_github_repo(repo):
    files = walk_repo(repo)
    if not files:
        return "No code found"
    out = ""
    for path, code in files:
        out += f"\n--- {path} ---\n{code[:2000]}\n"
    return out

def extract_github_view(text):
    m = re.search(r'github-view\(["\'](.*?)["\']\)', text)
    return m.group(1) if m else None

stop_thinking = False

def thinking_animation():
    dots = itertools.cycle([".", "..", "..."])
    start = time.time()
    while not stop_thinking:
        elapsed = int(time.time() - start)
        sys.stdout.write("\r" + " " * 80 + "\r")
        sys.stdout.write(f"Nova Thinking{next(dots)} ({elapsed}s)")
        sys.stdout.flush()
        time.sleep(0.5)
    sys.stdout.write("\r" + " " * 80 + "\r")
    sys.stdout.flush()

def build_prompt():
    chat = ""
    for u, b in messages:
        chat += f"[INST] {u} [/INST]\n{b}\n"
    return f"[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n{chat}"

def render(text):
    pattern = r"```(\w+)?\n(.*?)```"
    last = 0
    for m in re.finditer(pattern, text, re.DOTALL):
        console.print(text[last:m.start()], end="")
        lang = m.group(1) or "text"
        code = m.group(2)
        console.print("\n")
        console.print(Syntax(code, lang))
        console.print("\n")
        last = m.end()
    console.print(text[last:])

def ask_ai(user_text):
    global stop_thinking

    messages.append((user_text, ""))

    repo_match = re.search(r"([\w\-_.]+/[\w\-_.]+)", user_text)
    is_github = "github" in user_text.lower() or "repo" in user_text.lower()

    if repo_match and is_github:
        repo = repo_match.group(1)

        console.print(f"\n📦 Loading GitHub repo: {repo}\n")

        code = load_github_repo(repo)

        prompt = build_prompt() + f"\n[INST] Explain this GitHub repository:\n{code} [/INST]"

        stop_thinking = False
        t = threading.Thread(target=thinking_animation)
        t.start()

        output = llm(
            prompt,
            max_tokens=400,
            temperature=0.6,
            top_p=0.9,
            repeat_penalty=1.1,
            stream=False
        )

        stop_thinking = True
        t.join()

        reply = output["choices"][0]["text"]

        messages[-1] = (user_text, reply)

        console.print("\nNova:\n")
        render(reply)
        return

    prompt = build_prompt()

    stop_thinking = False
    t = threading.Thread(target=thinking_animation)
    t.start()

    output = llm(
        prompt,
        max_tokens=300,
        temperature=0.6,
        top_p=0.9,
        repeat_penalty=1.15,
        stream=False
    )

    stop_thinking = True
    t.join()

    reply = output["choices"][0]["text"]

    messages[-1] = (user_text, reply)

    console.print("\nNova:\n")
    render(reply)

while True:
    user = input("You: ").strip()
    if user.lower() == "quit":
        break
    ask_ai(user)