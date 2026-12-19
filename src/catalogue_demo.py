"""Keyring catalogue routing prototype (Python 3.10+, no external dependencies)."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import re
import unicodedata
import html

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
SPACE = re.compile(r"\s+")
STOP = set("a an the and or to of for with in on by is are at from not new non".split())

def clean(s):
    return SPACE.sub(" ", re.sub(r"<[^>]+>", " ", html.unescape(s or ""))).strip()

def words(s):
    return TOKEN.findall(unicodedata.normalize("NFKC", s).casefold())

def contains(seq, expression):
    target = words(expression)
    return bool(target) and any(seq[i:i+len(target)] == target for i in range(len(seq)-len(target)+1))

def features(s):
    w = words(s)
    return set(x for x in w if x not in STOP) | set(x+" "+y for x,y in zip(w,w[1:]) if x not in STOP or y not in STOP)

@dataclass(frozen=True)
class Card:
    id: str
    path: str
    include: tuple = ()
    exclude: tuple = ()

@dataclass(frozen=True)
class Verdict:
    status: str
    leaf: str | None
    reason: str

class Catalogue:
    def __init__(self, nodes, reviewed=None):
        self.nodes = nodes
        if len(set(nodes.values())) != len(nodes):
            raise ValueError("taxonomy must have unique canonical paths")
        parent_paths = {v.rsplit(" > ",1)[0] for v in nodes.values() if " > " in v}
        reviewed = {} if reviewed is None else reviewed
        self.cards = {k: Card(k,v,tuple(reviewed.get(k,{}).get("include", ())),tuple(reviewed.get(k,{}).get("exclude", ())))
                      for k,v in nodes.items() if v not in parent_paths}
        if reviewed.keys() - self.cards.keys():
            raise ValueError("reviewed cards must refer to known leaves")
        self.id_from_path = {v.path:k for k,v in self.cards.items()}
        self.postings = defaultdict(list)
        for k,card in self.cards.items():
            leaf = card.path.rsplit(" > ",1)[-1]
            # A token in a leaf or reviewed include outweighs the same token in a parent.
            weights = {t:0.28 for t in features(card.path.replace(" > "," | "))}
            weights.update({t:1.0 for t in features(leaf)})
            for a in card.include:
                weights.update({t:1.0 for t in features(a)})
            norm = math.sqrt(math.fsum(w*w for w in weights.values())) or 1
            for term, value in weights.items():
                self.postings[term].append((k,value/norm))

    def retrieve(self, text, k):
        if not 1 <= k <= 20:
            raise ValueError("prototype candidate limit is 1..20")
        scores = defaultdict(float)
        q = sorted(features(text))
        qnorm = math.sqrt(len(q)) or 1
        for t in q:
            postings = self.postings.get(t, ())
            idf = math.log((len(self.cards)+1)/(len(postings)+1))+1
            for lid,w in postings:
                scores[lid] += idf*w/qnorm
        return sorted(scores.items(), key=lambda x:(-round(x[1],12),x[0]))[:k]

    def tree_search(self, query, limit=20):
        """Full taxonomy (leaves AND nodes), independent of any product shortlist."""
        query = words(query)
        if not query or not 1 <= limit <= 100:
            raise ValueError("non-empty query and limit 1..100 required")
        return [{"id":k,"path":v,"is_leaf":k in self.cards} for k,v in sorted(self.nodes.items())
                if set(query) <= set(words(v+" "+k))][:limit]

    def manual(self, leaf, note):
        if leaf not in self.cards or not note.strip():
            raise ValueError("review must select a valid leaf and include a note")
        return Verdict("REVIEWED",leaf,note.strip())

    def judge(self, title, detail, candidates, evidence_exhausted=False):
        """Conservative and deliberately simple local judge; no invented confidence."""
        if not candidates:
            return Verdict("NO_MATCH" if evidence_exhausted else "NEED_EVIDENCE",None,"No lexical candidate.")
        t, d = words(title), words(detail)
        matched = []
        for k,_ in candidates:
            card = self.cards[k]
            aliases = card.include or (card.path.rsplit(" > ",1)[-1],)
            if any(contains(t,a) or contains(d,a) for a in card.exclude):
                continue
            # A specific reviewed include in detail can settle a familiar product; absent
            # reviewed rules, the literal label must appear in the title.
            if any(contains(t,a) or (card.include and contains(d,a)) for a in aliases):
                matched.append(k)
        if len(matched) == 1:
            return Verdict("ACCEPT",matched[0],"One compatible leaf phrase matched; no exclusion detected.")
        if len(matched) > 1:
            return Verdict("NEED_EVIDENCE",None,"Multiple compatible leaf phrases; do not force a choice.")
        return Verdict("NO_MATCH" if evidence_exhausted else "NEED_EVIDENCE",None,
                       "None of the shortlisted leaf rules established a match; not an out-of-taxonomy claim.")

    def run(self, title, detail="", shortlist=10):
        detail=clean(detail)[:1000]
        ranked = self.retrieve(title,20)
        first = ranked[:shortlist]
        verdict = self.judge(title,"",first)
        if verdict.status == "ACCEPT":
            card = self.cards[verdict.leaf]
            detail_terms = words(detail)
            if not any(contains(detail_terms, rule) for rule in card.exclude):
                return verdict, ranked, first, "title"
        if not detail:
            return verdict, ranked, first, "title"
        rebuilt = self.retrieve(title + " " + detail,20)[:shortlist]
        return self.judge(title,detail,rebuilt,evidence_exhausted=True), ranked, rebuilt, "detail_retrieve"

def load_tax(path, card_path=None):
    nodes={}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("gid://") and " : " in line:
            raw,v=line.split(" : ",1)
            nodes[raw.strip().split("/")[-1]]=v.strip()
    if not nodes:
        raise ValueError("no taxonomy nodes")
    cards = {} if not card_path else json.loads(Path(card_path).read_text(encoding="utf-8-sig"))
    return Catalogue(nodes,cards)

def demo_catalogue():
    return Catalogue({"root":"Audio","a":"Audio > Protective Covers","b":"Audio > Replacement Chargers","x":"Audio > Headphones"},
                        {"a":{"include":["silicone cover"],"exclude":["includes battery"]},
                         "b":{"include":["replacement charging case"]}})


def self_test():
    catalogue = demo_catalogue()
    assert catalogue.run("Silicone Cover")[0].leaf=="a"
    assert catalogue.run("Silicone Cover includes battery")[0].status=="NEED_EVIDENCE"
    v,_,_,route=catalogue.run("unknown","replacement charging case")
    assert (v.leaf,route)==("b","detail_retrieve")
    assert catalogue.run("unknown","still unknown")[0].status=="NO_MATCH"
    assert catalogue.run("silicone cover replacement charging case")[0].status=="NEED_EVIDENCE"
    assert catalogue.tree_search("headphones")[0]["id"]=="x"
    # Full-tree review may correct a miss outside the original product candidates.
    assert "x" not in dict(catalogue.retrieve("silicone cover",1))
    assert catalogue.manual("x","Verified package contents.").leaf=="x"
    for leaf,note in (("root","parent"),("unrecognized","typo"),("x","")):
        try:
            catalogue.manual(leaf,note)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid manual choice was accepted")
    print("PASS: accept, exclusion, detail reroute, reject, ambiguity, full-tree rescue, invalid overrides")

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--taxonomy")
    p.add_argument("--cards")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--k",type=int,choices=(10,20),default=10)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--demo",action="store_true",help="Run three synthetic examples and a full-tree manual correction.")
    actions.add_argument("--search")
    actions.add_argument("--title")
    actions.add_argument("--review-leaf")
    p.add_argument("--detail",default="")
    p.add_argument("--note",default="")
    a=p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.demo:
        cat = demo_catalogue()
        cases = [
            ("Silicone Cover", ""),
            ("unknown", "replacement charging case"),
            ("unknown", "still unknown"),
        ]
        result = [{"input":title,"detail":detail,"verdict":asdict(v),
                   "route":route,"candidates":[leaf for leaf,_ in shortlist]}
                  for title,detail in cases
                  for v,_,shortlist,route in [cat.run(title,detail,a.k)]]
        result.append({"full_tree":cat.tree_search("headphones"),
                       "review":asdict(cat.manual("x","Verified package contents."))})
        print(json.dumps(result,ensure_ascii=True,indent=2))
        return
    if not a.taxonomy:
        p.error("--taxonomy required for non-demo commands")
    cat = load_tax(a.taxonomy, a.cards)
    if a.search:
        result=cat.tree_search(a.search)
    elif a.review_leaf:
        result=asdict(cat.manual(a.review_leaf,a.note))
    elif a.title:
        v,local,jury,route=cat.run(a.title,a.detail,a.k)
        row=lambda p: {"id":p[0],"path":cat.cards[p[0]].path,"score":round(p[1],4)}
        result={"verdict":asdict(v),"route":route,"local_candidates":[row(x) for x in local],
                "judge_candidates":[row(x) for x in jury]}
    else:
        p.error("choose a command")
    print(json.dumps(result,ensure_ascii=True,indent=2))

if __name__=="__main__":
    main()
