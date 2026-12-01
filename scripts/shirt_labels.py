#!/usr/bin/env python3
"""Make a shirt-color test set from a COCO person dataset.

  shirt_labels.py make --coco <roboflow dir> --out <dir>    # crops + label.html
  (copy label.html to a laptop, open it, label, download labels.json, copy it back)
  shirt_labels.py build --out <dir> --labels labels.json    # <dir>/dataset/test/<color>/*.png

Or label with an online VLM instead of by hand. This uploads the crops to that service:
  shirt_labels.py auto --out <dir> --model <id>             # -> <dir>/labels-auto.json, resumable
  shirt_labels.py agree --out <dir> --labels <dir>/labels-auto.json --old-dir <dir labeled by hand>
auto reads LABEL_API_KEY; --base-url takes any OpenAI-compatible API. Rerun it to
continue after hitting a daily limit.

Crops use the annotated boxes plus padding, standing in for the detector's crops.
"""
import argparse
import base64
import io
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "gray",
          "white", "unclear"]
KEYS = "1234567890-u"

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Shirt labels</title><style>
body{font:16px system-ui;margin:16px auto;max-width:700px;text-align:center;background:#eee;color:#111}
img{height:400px;max-width:100%;object-fit:contain;background:#777}
button{font:16px system-ui;padding:8px 12px;margin:4px;border:2px solid #888;border-radius:6px;background:#fff;color:#111}
button.on{border-color:#06c;background:#cdf}</style>
<h1 style="font-size:20px">What color is the top of the person in the middle?</h1>
<p>Jackets count as tops; teal and turquoise count as blue. Choose "unclear" if you cannot tell.</p>
<img id=im alt="person crop"><p id=n></p><div id=b></div>
<p><button id=prev>&larr; Back</button><button id=next>Skip &rarr;</button><button id=save>Download labels.json</button></p>
<script>
const items=__ITEMS__,colors=__COLORS__,keys=__KEYS__,store='shirt-labels-__TAG__';
let L={};try{L=JSON.parse(localStorage.getItem(store))||{}}catch(e){}
const $=id=>document.getElementById(id);
let i=items.findIndex(x=>!L[x.id]);if(i<0)i=0;
function show(){const x=items[i];$('im').src=x.src;
 $('n').textContent=`${i+1} of ${items.length}, ${Object.keys(L).length} labeled`;
 [...$('b').children].forEach((e,k)=>e.className=L[x.id]===colors[k]?'on':'')}
function go(d){i=Math.min(items.length-1,Math.max(0,i+d));show()}
function pick(k){L[items[i].id]=colors[k];try{localStorage.setItem(store,JSON.stringify(L))}catch(e){}go(1)}
colors.forEach((c,k)=>{const e=document.createElement('button');e.textContent=`${c} (${keys[k]})`;e.onclick=()=>pick(k);$('b').append(e)});
$('prev').onclick=()=>go(-1);$('next').onclick=()=>go(1);
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(L,null,1)],{type:'application/json'}));a.download='labels.json';a.click()};
addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const k=keys.indexOf(e.key);
 if(k>=0)pick(k);else if(e.key==='ArrowLeft')go(-1);else if(e.key==='ArrowRight')go(1)});
show()</script>"""


def make(args):
    out = Path(args.out)
    if (out / "crops.json").exists():
        sys.exit(f"{out}/crops.json exists; labels refer to it, so pick another --out")
    rng = random.Random(args.seed)
    wanted = set(args.classes.split(",")) if args.classes else None
    include = set()  # people in an earlier set, kept so their labels can be compared
    if args.include:
        include = {(m["image"], int(n.split("-")[-1].removesuffix(".png")))
                   for n, m in json.loads(Path(args.include).read_text()).items()}
    anns, paths = [], {}
    for split in args.split.split(","):
        coco = json.loads((Path(args.coco) / split / "_annotations.coco.json").read_text())
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        files = {i["id"]: i["file_name"] for i in coco["images"]}
        for a in sorted(coco["annotations"], key=lambda a: a["id"]):
            if wanted and cats[a["category_id"]] not in wanted:
                continue
            image = files[a["image_id"]]
            anns.append({**a, "source": cats[a["category_id"]], "image": image, "split": split,
                         "old": (image, a["id"]) in include})
            paths[split, image] = Path(args.coco) / split / image
    rng.shuffle(anns)
    anns.sort(key=lambda a: not a["old"])
    # One person per image (outfits repeat within a scene), an equal share per source class.
    sources, seen = {}, set()
    for a in anns:
        if a["image"] not in seen and min(a["bbox"][2:]) > 0:
            seen.add(a["image"])
            sources.setdefault(a["source"], []).append(a)
    chosen, left = [], args.n
    for k, name in enumerate(sorted(sources, key=lambda s: len(sources[s]))):
        take = sources[name][:left // (len(sources) - k)]
        left -= len(take)
        chosen += [(name, a) for a in take]
    rng.shuffle(chosen)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    meta, items = {}, []
    for source, a in chosen:
        x, y, w, h = map(float, a["bbox"])
        pad = args.pad * max(w, h)
        with Image.open(paths[a["split"], a["image"]]) as img:
            box = (max(0, int(x - pad)), max(0, int(y - pad)),
                   min(img.width, int(x + w + pad) + 1), min(img.height, int(y + h + pad) + 1))
            crop = img.convert("RGB").crop(box)
        name = f"{a['split']}-{a['id']}.png"
        crop.save(out / "crops" / name)
        meta[name] = {"source": source, "long_px": round(max(w, h)), "image": a["image"]}
        buf = io.BytesIO()
        crop.save(buf, "PNG")
        items.append({"id": name, "src": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
    (out / "crops.json").write_text(json.dumps(meta, indent=1))
    page = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__COLORS__", json.dumps(COLORS))
    page = page.replace("__KEYS__", json.dumps(list(KEYS))).replace("__TAG__", f"{args.seed}-{len(items)}")
    (out / "label.html").write_text(page)
    print(f"{len(items)} crops {dict(Counter(m['source'] for m in meta.values()))}\nlabel: {out / 'label.html'}")


def build(args):
    out = Path(args.out)
    meta = json.loads((out / "crops.json").read_text())
    labels = json.loads(Path(args.labels).read_text())
    bad = [k for k, v in labels.items() if k not in meta or v not in COLORS]
    if bad or not labels:
        sys.exit(f"labels don't match {out}/crops.json: {bad[:5] or 'no labels'}")
    part = out / "dataset.part"
    shutil.rmtree(part, ignore_errors=True)
    for c in COLORS:  # empty folders too: every color must be an answer choice
        (part / "test" / c).mkdir(parents=True)
    for name, color in labels.items():
        shutil.copy(out / "crops" / name, part / "test" / color / name)
    (part / "meta.json").write_text(json.dumps(meta))
    shutil.rmtree(out / "dataset", ignore_errors=True)
    part.rename(out / "dataset")
    print(f"{len(labels)} of {len(meta)} labeled {dict(Counter(labels.values()))}\ndataset: {out / 'dataset'}")


def auto(args):
    import requests
    key = os.environ.get("LABEL_API_KEY") or sys.exit("set LABEL_API_KEY")
    out = Path(args.out)
    meta = json.loads((out / "crops.json").read_text())
    path = out / "labels-auto.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    info_path = out / "labels-auto-info.json"
    info = {"model": args.model, "base_url": args.base_url}
    if labels and json.loads(info_path.read_text()) != info:
        sys.exit(f"{path} was made by another model or API; move it away first")
    info_path.write_text(json.dumps(info))
    todo = [n for n in meta if n not in labels]
    for i in range(0, len(todo), args.batch):
        batch = todo[i:i + args.batch]
        content = [{"type": "text", "text": (
            f"Here are {len(batch)} separate drone image crops, each preceded by its number. For each, give the "
            "color of the top (shirt or jacket) of the person in the middle, as exactly one of: "
            f"{', '.join(COLORS)}. Count teal and turquoise as blue. Use unclear only if the color cannot be "
            'determined. Answer with JSON only, e.g. {"1": "red", "2": "unclear"}.')}]
        for k, name in enumerate(batch, 1):
            with Image.open(out / "crops" / name) as img:
                img = img.convert("RGB")
                s = 448 / max(img.size)
                img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, "PNG")
            content += [{"type": "text", "text": f"Crop {k}:"}, {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}]
        for attempt in range(5):
            r = None
            try:
                r = requests.post(args.base_url.rstrip("/") + "/chat/completions", timeout=300,
                                  headers={"Authorization": f"Bearer {key}"},
                                  json={"model": args.model, "temperature": 0, "max_tokens": 8000,
                                        "messages": [{"role": "user", "content": content}]})
                if r.ok:
                    break
                print(f"HTTP {r.status_code}: {r.text[:200]}".replace(key, "<key>"), flush=True)
                if r.status_code not in (408, 429) and r.status_code < 500:
                    sys.exit("stopping; fix the request or key")
            except requests.RequestException as e:
                print(type(e).__name__, flush=True)
            time.sleep(min(60, 10 * 2 ** attempt))
        else:
            sys.exit(f"gave up for now with {len(labels)}/{len(meta)} labeled; rerun to continue")
        try:
            answer = r.json()["choices"][0]["message"]["content"].rsplit("</think>", 1)[-1]
            got = json.loads(re.search(r"\{.*\}", answer, re.S).group())
        except (ValueError, KeyError, IndexError, AttributeError, TypeError):
            got = {}
        if not isinstance(got, dict):
            got = {}
        for k, name in enumerate(batch, 1):
            color = str(got.get(str(k), "")).strip().lower().replace("grey", "gray")
            if color in COLORS:
                labels[name] = color
        path.write_text(json.dumps(labels, indent=1))
        print(f"{len(labels)}/{len(meta)} labeled", flush=True)
        time.sleep(args.delay)
    missing = len(meta) - len(labels)
    print(f"{dict(Counter(labels.values()))}\n{path}" + (f"\n{missing} unanswered; rerun to retry" if missing else ""))


def agree(args):
    load = lambda d, f: json.loads((Path(d) / f).read_text())
    ident = lambda n, m: (m["image"], n.split("-")[-1])
    old_labels = load(args.old_dir, "labels.json")
    hand = {ident(n, m): old_labels[n] for n, m in load(args.old_dir, "crops.json").items() if n in old_labels}
    auto_labels = json.loads(Path(args.labels).read_text())
    pairs = [(hand[ident(n, m)], auto_labels[n]) for n, m in load(args.out, "crops.json").items()
             if n in auto_labels and ident(n, m) in hand]
    if not pairs:
        sys.exit("no crops in common")
    clear = [p for p in pairs if p[0] != "unclear"]
    both = [p for p in clear if p[1] != "unclear"]
    for name, ps in (("all", pairs), ("hand label is a color", clear), ("both gave a color", both)):
        print(f"{name}: {sum(a == b for a, b in ps)}/{len(ps)} agree")
    print("hand -> auto:", Counter(p for p in pairs if p[0] != p[1]).most_common(12))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(required=True)
m = sub.add_parser("make")
m.add_argument("--coco", required=True)
m.add_argument("--out", required=True)
m.add_argument("--split", default="test", help="comma-separated")
m.add_argument("--classes", help="comma-separated; default all")
m.add_argument("--include", help="crops.json of an earlier set whose people to keep")
m.add_argument("--n", type=int, default=300)
m.add_argument("--pad", type=float, default=0.1, help="padding, fraction of the box's long side")
m.add_argument("--seed", type=int, default=0)
m.set_defaults(fn=make)
b = sub.add_parser("build")
b.add_argument("--out", required=True)
b.add_argument("--labels", required=True)
b.set_defaults(fn=build)
v = sub.add_parser("auto")
v.add_argument("--out", required=True)
v.add_argument("--model", required=True)
v.add_argument("--base-url", default="https://openrouter.ai/api/v1")
v.add_argument("--batch", type=int, default=8, help="crops per request")
v.add_argument("--delay", type=float, default=5, help="seconds between requests")
v.set_defaults(fn=auto)
g = sub.add_parser("agree")
g.add_argument("--out", required=True)
g.add_argument("--labels", required=True)
g.add_argument("--old-dir", required=True)
g.set_defaults(fn=agree)
args = p.parse_args()
args.fn(args)
