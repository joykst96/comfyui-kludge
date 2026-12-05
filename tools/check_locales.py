"""Check locales/<lang>/nodeDefs.json against the node definitions a running ComfyUI serves.

usage: python tools/check_locales.py [server URL, default http://127.0.0.1:8188]

Reports, per language:
  - keys that match no kludge node, input or output (typos, renamed inputs: the frontend would silently fall back);
  - English tooltips and descriptions with no translation (new or renamed since the file was written).
Exits with 1 if anything is reported. Uses only the standard library.
"""

import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188").rstrip("/")
    with urllib.request.urlopen(url + "/object_info") as r:
        defs = {k: v for k, v in json.load(r).items() if k.startswith("Kludge")}
    problems = 0
    locales = os.path.join(ROOT, "locales")
    for lang in sorted(os.listdir(locales)):
        path = os.path.join(locales, lang, "nodeDefs.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            tr = json.load(f)
        out = []
        for node, entry in tr.items():
            if node not in defs:
                out.append(f"unknown node {node}")
                continue
            d = defs[node]
            inputs = {**d["input"].get("required", {}), **d["input"].get("optional", {})}
            for name in entry.get("inputs", {}):
                if name not in inputs:
                    out.append(f"{node}: unknown input {name}")
            for idx in entry.get("outputs", {}):
                if not idx.isdigit() or int(idx) >= len(d.get("output", [])):
                    out.append(f"{node}: unknown output {idx}")
        for node, d in defs.items():
            entry = tr.get(node, {})
            if d.get("description") and not entry.get("description"):
                out.append(f"{node}: description not translated")
            inputs = {**d["input"].get("required", {}), **d["input"].get("optional", {})}
            for name, spec in inputs.items():
                opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                if opts.get("tooltip") and not entry.get("inputs", {}).get(name, {}).get("tooltip"):
                    out.append(f"{node}: tooltip of input {name} not translated")
            for i, tip in enumerate(d.get("output_tooltips") or []):
                if tip and not entry.get("outputs", {}).get(str(i), {}).get("tooltip"):
                    out.append(f"{node}: tooltip of output {i} not translated")
        print(f"{lang}: {len(tr)} nodes, " + ("ok" if not out else f"{len(out)} problem(s)"))
        for line in out:
            print("  " + line)
        problems += len(out)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
