"""OSRS wiki API helpers shared by the wiki fetchers: page revisions, infobox and template argument parsing, bucket queries."""

import json
import re
import time
import urllib.parse
import urllib.request

API = "https://oldschool.runescape.wiki/api.php"
AGENT = "pufferlib-osrs-world-bake/1 (research)"


def query(params: dict[str, str]) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT})) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 502, 503, 504) or attempt == 4:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def embedding_pages(template: str):
    """Yield (title, revid, wikitext) of every main-namespace page that embeds `template`."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "embeddedin",
        "geititle": template,
        "geinamespace": "0",
        "geilimit": "50",
        "prop": "revisions",
        "rvprop": "content|ids",
        "rvslots": "main",
    }
    while True:
        data = query(params)
        for p in data["query"]["pages"]:
            rev = p["revisions"][0]
            yield p["title"], rev["revid"], rev["slots"]["main"]["content"]
        if "continue" not in data:
            return
        params.update(data["continue"])


def page_texts(titles: list[str]) -> dict[str, tuple[int, str]]:
    """title -> (revid, wikitext) for existing pages, following redirects is NOT done: a missing title is absent."""
    out = {}
    for i in range(0, len(titles), 50):
        data = query({
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "titles": "|".join(titles[i : i + 50]),
            "prop": "revisions",
            "rvprop": "content|ids",
            "rvslots": "main",
        })
        for p in data["query"]["pages"]:
            if "revisions" in p:
                rev = p["revisions"][0]
                out[p["title"]] = (rev["revid"], rev["slots"]["main"]["content"])
    return out


def category_members(category: str) -> list[str]:
    params = {"action": "query", "format": "json", "formatversion": "2", "list": "categorymembers", "cmtitle": category, "cmlimit": "500"}
    out = []
    while True:
        data = query(params)
        out += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return out
        params.update(data["continue"])


def bucket(name: str, fields: list[str], where: tuple[str, str] | None = None):
    sel = ",".join(f"'{f}'" for f in fields)
    offset = 0
    while True:
        q = f"bucket('{name}').select({sel})"
        if where:
            q += f".where('{where[0]}','{where[1]}')"
        q += f".limit(500).offset({offset}).run()"
        rows = query({"action": "bucket", "format": "json", "query": q})["bucket"]
        yield from rows
        if len(rows) < 500:
            return
        offset += 500


def templates(text: str, name: str):
    """Yield the argument body of every `{{name|...}}` call in text (balanced braces, name case-insensitive)."""
    for m in re.finditer(r"\{\{\s*" + re.escape(name) + r"\s*\|", text, re.IGNORECASE):
        depth, i = 0, m.start()
        while True:
            if text.startswith("{{", i):
                depth, i = depth + 1, i + 2
            elif text.startswith("}}", i):
                depth, i = depth - 1, i + 2
                if depth == 0:
                    yield text[m.end() : i - 2]
                    break
            else:
                i += 1


def strip_markup(body: str) -> str:
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    return re.sub(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", body, flags=re.DOTALL)


def split_args(body: str) -> list[str]:
    parts, depth, cur, i = [], 0, [], 0
    while i < len(body):
        two = body[i : i + 2]
        if two in ("{{", "[["):
            depth += 1
            cur.append(two)
            i += 2
            continue
        if two in ("}}", "]]"):
            depth -= 1
            cur.append(two)
            i += 2
            continue
        if body[i] == "|" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(body[i])
        i += 1
    parts.append("".join(cur))
    return parts


def params_of(body: str) -> tuple[list[str], dict[str, str]]:
    """Positional and named template arguments, refs and comments removed, names lowercased."""
    positional, named = [], {}
    for p in split_args(strip_markup(body)):
        if "=" in p and re.match(r"\s*[\w ]+\s*=", p):
            k, v = p.split("=", 1)
            named[k.strip().lower()] = v.strip()
        else:
            positional.append(p.strip())
    return positional, named
