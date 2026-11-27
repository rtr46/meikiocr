# ./tools/synth/latin.py
"""
Latin-script text as Japanese screens show it: English sentences, URLs, commands, file paths, numbers,
product names inside Japanese sentences. The recognizer students trained on the Japanese corpus alone
read real desktop pages badly (Latin letters as kana, "l" as "1"); these lines teach them Latin.

The characters + - < = > are never produced: the recognizers' vocabulary (the upstream one) has no class
for them.
"""

WORDS = """
the be to of and a in that have it for not on with he as you do at this but his by from they we say her
she or an will my one all would there their what so up out if about who get which go me when make can like
time no just him know take people into year your good some could them see other than then now look only come
its over think also back after use two how our work first well way even new want because any these give day
most us is are was were been has had did said each many may still long little very must through where much
before right too old same tell does set three high small large next early young important few public bad able
last great world here thing home school never under last both life place while found again something why both
open close save file edit view help window search settings account password login logout download upload share
copy paste delete cancel retry continue start stop pause play next previous back forward menu options sound
music volume language display network update version install uninstall error warning loading select confirm
user name email address message chat reply send post comment like follow subscribe channel video stream live
game player level score item quest map story chapter save load new continue exit config controls keyboard mouse
system screen image text code project branch commit merge pull push release build test debug run server client
data base cloud desktop mobile app web page link site blog news tag category archive index main source issue
document folder program tool editor terminal command script function value object string number list table
""".split()
BRANDS = ["Windows", "macOS", "Linux", "Google", "YouTube", "GitHub", "Twitter", "Discord", "Steam", "Chrome",
          "Firefox", "VSCode", "Visual Studio", "Python", "JavaScript", "TypeScript", "Node.js", "Docker", "Zenn",
          "Qiita", "Nintendo Switch", "PlayStation", "Xbox", "iPhone", "Android", "Amazon", "Wikipedia", "Claude",
          "PowerShell", "Excel", "Word", "PDF", "HTML", "CSS", "JSON", "API", "OCR", "AI", "USB", "Wi-Fi", "DLC",
          "RPG", "FPS", "NPC", "HP", "MP", "EXP", "BGM", "SE", "UI", "OK", "NG", "FAQ", "PC", "OS", "CPU", "GPU"]
TLDS = ["com", "jp", "co.jp", "net", "org", "io", "dev", "ne.jp", "or.jp", "app"]
EXTS = ["txt", "md", "png", "jpg", "exe", "zip", "json", "py", "ts", "js", "html", "pdf", "mp4", "csv", "log"]
PUNCT = [",", ".", "!", "?", ":", ";", "'", '"', "(", ")", "/", "&", "#", "@", "%", "*", "_", "|", "~"]
BANNED = set("+-<=>")


def _word(rng):
    w = rng.choice(WORDS)
    r = rng.random()
    return w.upper() if r < 0.12 else w.capitalize() if r < 0.4 else w


def _ident(rng):
    parts = [rng.choice(WORDS) for _ in range(rng.randint(1, 3))]
    style = rng.random()
    if style < 0.35:
        return parts[0] + "".join(p.capitalize() for p in parts[1:])
    if style < 0.7:
        return "_".join(parts)
    return "".join(parts) + (str(rng.randint(0, 999)) if rng.random() < 0.5 else "")


def _sentence(rng):
    words = [_word(rng) for _ in range(rng.randint(2, 9))]
    if rng.random() < 0.6:
        words[0] = words[0].capitalize()
    for i in range(len(words) - 1):
        if rng.random() < 0.12:
            words[i] += rng.choice([",", ";", ":"])
    if rng.random() < 0.15:
        i = rng.randrange(len(words))
        words[i] = rng.choice(["it's", "don't", "can't", "I'm", "you're", "he's", "that's", "won't"])
    return " ".join(words) + rng.choice([".", ".", "!", "?", "", "..."])


def _url(rng):
    host = ".".join(rng.choice(WORDS) for _ in range(rng.randint(1, 2))) + "." + rng.choice(TLDS)
    path = "/".join(_ident(rng) for _ in range(rng.randint(0, 4)))
    tail = rng.choice(["", "", f".{rng.choice(EXTS)}", f"?id={rng.randint(1, 99999)}", f"#{rng.choice(WORDS)}"])
    return rng.choice(["https://", "http://", "", "www."]) + host + ("/" + path if path else "") + tail


def _path(rng):
    if rng.random() < 0.5:
        return "C:\\" + "\\".join(_ident(rng) for _ in range(rng.randint(1, 4))) + f".{rng.choice(EXTS)}"
    return "/".join(_ident(rng) for _ in range(rng.randint(1, 4))) + f".{rng.choice(EXTS)}"


def _command(rng):
    return rng.choice([
        lambda: f"git {rng.choice(['clone', 'pull', 'push', 'commit', 'checkout', 'status'])} {_ident(rng)}",
        lambda: f"npm install {_ident(rng)}",
        lambda: f"pip install {_ident(rng)}",
        lambda: f"cd {_path(rng)}",
        lambda: f"python {_ident(rng)}.py",
        lambda: f"{_ident(rng)}({_ident(rng)}, {rng.randint(0, 99)})",
        lambda: f"{_ident(rng)}.{_ident(rng)}()",
        lambda: f"curl {_url(rng)}",
        lambda: f"const {_ident(rng)} {rng.choice(['', 'new '])}{_ident(rng)};",
    ])()


def _number(rng):
    a = rng.randint(0, 99999)
    return rng.choice([
        f"{a:,}", f"${a:,}", f"¥{a:,}", f"{rng.randint(1, 100)}%", f"{rng.randint(1990, 2030)}/{rng.randint(1, 12):02d}/"
        f"{rng.randint(1, 28):02d}", f"{rng.randint(0, 23)}:{rng.randint(0, 59):02d}", f"v{rng.randint(0, 9)}."
        f"{rng.randint(0, 20)}.{rng.randint(0, 99)}", f"{rng.randint(1, 999)}.{rng.randint(0, 99)}",
        f"#{rng.randint(1, 9999)}", f"No.{rng.randint(1, 999)}", f"{rng.randint(1, 4096)}x{rng.randint(1, 4096)}",
        f"({rng.randint(1, 999)})", f"{rng.randint(1, 99)}/{rng.randint(1, 99)}",
    ])


def _letters(rng):
    """Random letters, digits and punctuation, so rare letters and mixed case get practice too."""
    pool = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" + "".join(PUNCT)
    return "".join(rng.choice(pool) for _ in range(rng.randint(1, 20)))


def latin_text(rng, japanese=None):
    """A line of Latin-script text, or Latin mixed into a `japanese` fragment (str, optional)."""
    kind = rng.random()
    if kind < 0.3:
        t = _sentence(rng)
    elif kind < 0.42:
        t = _url(rng)
    elif kind < 0.5:
        t = _path(rng)
    elif kind < 0.6:
        t = _command(rng)
    elif kind < 0.7:
        t = _number(rng)
    elif kind < 0.8:
        t = _letters(rng)
    else:
        t = rng.choice(BRANDS) if rng.random() < 0.6 else _word(rng)
        if japanese:  # e.g. "VSCodeで記事を編集", "Windows版とmacOS版"
            cut = rng.randint(0, len(japanese))
            t = japanese[:cut] + t + japanese[cut:]
    if japanese and kind < 0.8 and rng.random() < 0.3:
        t = japanese[: rng.randint(1, max(1, len(japanese)))] + rng.choice(["", " ", ":", "："]) + t
    return "".join(c for c in t if c not in BANNED)
