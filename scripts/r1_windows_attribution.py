"""Run all components at both immutable revisions on Windows; compare full results."""
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
import json,os,subprocess,sys
root=Path.cwd()
out=root/"evidence"
out.mkdir(exist_ok=True)
suites={"DOR":(".","src"),"M2N":("engines/m2n","src"),"FEC":("engines/fec","."),"ISGN":("engines/isgn","src")}
def read(path):
    d={}
    for x in ET.parse(path).iter("testcase"):
        key=x.attrib.get("classname","")+"::"+x.attrib["name"]
        assert key not in d,key
        state=next((k for k in ("error","failure","skipped") if x.find(k) is not None),"passed")
        d[key]={"state":state}
        if state in ("error","failure"):
            el=x.find(state);d[key].update(type=el.attrib.get("type",""),message=el.attrib.get("message",""))
    return d
all_results={}
for role in ("baseline","candidate"):
    checkout=root/role
    # Every component imported from this exact checkout, no cross-branch installed editable.
    roots=[checkout/"src",checkout/"engines/m2n/src",checkout/"engines/fec",checkout/"engines/isgn/src"]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,roots)),PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    for name,(sub,_) in suites.items():
        # Reuse actual project installation metadata and CLI per exact checkout.
        pass
    with (out/f"{role}-install.log").open("w",encoding="utf-8") as log:
        subprocess.run([sys.executable,"-m","pip","install","--no-deps","-e",str(checkout/"engines/isgn"),"-e",str(checkout/"engines/m2n"),"-e",str(checkout/"engines/fec"),"-e",str(checkout)],stdout=log,stderr=subprocess.STDOUT,check=True)
    all_results[role]={}
    for name,(sub,_) in suites.items():
        path=out/f"{role}-{name}.xml"
        log=out/f"{role}-{name}.log"
        with log.open("w",encoding="utf-8") as fp:
            p=subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider","tests",f"--junitxml={path}"],cwd=checkout/sub,env=env,stdout=fp,stderr=subprocess.STDOUT)
        assert p.returncode in (0,1),(role,name,p.returncode)
        all_results[role][name]={"exit":p.returncode,"tests":read(path)}
        print(role,name,p.returncode,dict(Counter(x["state"] for x in all_results[role][name]["tests"].values())),flush=True)
report={"scope":"Additional Windows legacy full-component attribution. No skipped test changes, no claim of full Windows PASS.","baseline_commit":"604fea653fb9f3f640ac2693496fff24d5dcd097","candidate_commit":(out/"candidate-revision.txt").read_text().strip(),"components":{}}
for name in suites:
    b=all_results["baseline"][name];c=all_results["candidate"][name];bt=b["tests"];ct=c["tests"]
    missing=sorted(set(bt)-set(ct));added=sorted(set(ct)-set(bt))
    changes={k:{"before":bt[k],"after":ct[k]} for k in bt.keys()&ct.keys() if bt[k]["state"]!=ct[k]["state"] or (bt[k]["state"] in ("error","failure") and bt[k].get("type")!=ct[k].get("type"))}
    newbad={k:ct[k] for k in added if ct[k]["state"]!="passed"}
    report["components"][name]={"baseline_exit":b["exit"],"candidate_exit":c["exit"],"baseline_counts":dict(Counter(x["state"] for x in bt.values())),"candidate_counts":dict(Counter(x["state"] for x in ct.values())),"baseline_failures":{k:v for k,v in bt.items() if v["state"] in ("failure","error")},"candidate_failures":{k:v for k,v in ct.items() if v["state"] in ("failure","error")},"missing":missing,"added":added,"changed_status_or_type":changes,"new_nonpassing":newbad,"no_new_regression":not missing and not changes and not newbad and len(added)==(12 if name=="DOR" else 0)}
report["no_new_regression"]=all(x["no_new_regression"] for x in report["components"].values())
(out/"attribution.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps({k:{a:b for a,b in v.items() if a not in ("baseline_failures","candidate_failures")} for k,v in report["components"].items()},indent=2))
assert report["no_new_regression"],"Windows results differ from baseline"
