"""只读复查 CH4-STAGE-PAIR 的归档表。不会打开真实逐点数组或运行模型。"""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

BASE = Path(__file__).resolve().parent

def check(v, reason):
    if not v:
        raise ValueError(reason)

def near(a, b):
    check(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12), (a, b))

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def run(root):
    loc = Path(root)
    if not (loc/"metrics.csv").is_file():
        rel = "thesis_diagnostics/ch4_stage_pair/20261229_151946"
        loc = next((p/rel for p in (loc/"outputs",loc/"docs/thesis/evidence")
                    if (p/rel/"metrics.csv").is_file()),loc)
    pin = json.loads((BASE/"archive_hashes.json").read_text("utf-8"))
    missing, changed, matched = [], [], []
    for name, val in pin["tables"].items():
        p = loc/name
        if not p.is_file():
            missing.append(name)
        elif hashlib.sha256(p.read_bytes()).hexdigest() != val:
            changed.append(name)
        else:
            matched.append(name)
    check(not (missing or changed), dict(missing=missing, changed=changed))
    events, stat = defaultdict(dict), {}
    for e in read(loc/"events.csv"):
        k = (e["dataset"], e["method"])
        check(e["event_id"] not in events[k], ("duplicate event", k))
        events[k][e["event_id"]] = e
        n, a, h, b = map(int, (e["endpoints"],e["alarms"],e["second_n"],e["second_alarms"]))
        check(n > 0 and 0 <= b <= h == n - n//2 and 0 <= a-b <= n-h, ("counts", k))
        check(n == int(e["stop_in_kept"])-int(e["start_in_kept"]), ("window",k))
        check(str(10*a>=n) == e["hit"], ("hit", k))
        near(Fraction(a,n),e["coverage"])
        near(Fraction(b,h),e["second_coverage"])
    rows = read(loc/"metrics.csv")+read(loc/"swat_no28.csv")
    summary = []
    for x in rows:
        d,m,v = x["dataset"],x["method"],x["mask"]
        k = d,m,v
        check(k not in stat, ("duplicate",k))
        stat[k] = x
        tp,fp,tn,fn = (int(x[j]) for j in ("TP","FP","TN","FN"))
        check(tp+fn==int(x["positive"]) and tn+fp==int(x["negative"])
              and tp+tn+fp+fn==int(x["n"]), ("confusion", k))
        for nm,val in dict(precision=tp/(tp+fp),recall=tp/(tp+fn),
                           FPR=fp/(fp+tn),F1=2*tp/(2*tp+fp+fn),
                           B_rate=int(x["b_gt"])/int(x["n_b"])).items():
            near(x[nm],val)
        ev = [e for i,e in events[d,m].items() if v!="EXCLUDE_28" or i!="28"]
        check(len(ev)==int(x["events"]), ("event count", k))
        check(sum(e["hit"]=="True" for e in ev)==int(x["hits"]), ("hits",k))
        for field,a,b in (("avg_coverage","alarms","endpoints"),
                          ("second_coverage","second_alarms","second_n")):
            near(x[field],sum(Fraction(int(e[a]),int(e[b])) for e in ev)/len(ev))
        if d=="hai":
            check(sum(e["high19"]=="True" for e in ev)==19, "HIGH19")
            check(sum(e["high19"]==e["hit"]=="True" for e in ev)==int(x["high19_hits"]),"HIGH hits")
        if v=="EXCLUDE_28":
            orig=stat[d,m,"FULL"]
            check(int(orig["n"])-int(x["n"])==int(events[d,m]["28"]["endpoints"])==34209,"mask28")
            check(x["FP"]==orig["FP"] and x["tau"]==orig["tau"], "no28")
        summary.append(dict(dataset=d,method=m,mask=v,TP=tp,FP=fp,F1=round(float(x["F1"]),6),
                            hits=int(x["hits"]),events=len(ev),
                            second_coverage=round(float(x["second_coverage"]),6)))
    pairs = read(loc/"pairs.csv")
    for r in pairs:
        d,m,a,b = (r[x] for x in ("dataset","mask","left","right"))
        for name in ("TP","FP","F1","recall","AP","AUROC","hits","avg_coverage","second_coverage"):
            near(float(stat[d,a,m][name])-float(stat[d,b,m][name]), r["delta_"+name])
        def hits(which):
            return {i for i,e in events[d,which].items() if e["hit"]=="True" and
                    not (m=="EXCLUDE_28" and i=="28")}
        left,right=hits(a),hits(b)
        check(left-right==set(r["new"].split()) and right-left==set(r["lost"].split()), "event exchange")
    sw=events["swat","STAGE"]
    check(int(sw["10"]["stop_second_inclusive"])==int(sw["11"]["start_second"]),"10,11")
    check(int(sw["27"]["stop_second_inclusive"])+1==int(sw["28"]["start_second"]),"27,28")
    check(len(rows)==9 and len(pairs)==6 and sum(map(len,events.values()))==258,"dimensions")
    return dict(scope="ARCHIVE_TABLE_CHECK_ONLY",source=pin["commit"],sha256_matches=matched,
                event_records=258,paired_rows=len(pairs),summary=summary,
                note="AP/AUROC differences only. Raw scores, thresholds and weights were not replayed.")

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()), indent=2))
