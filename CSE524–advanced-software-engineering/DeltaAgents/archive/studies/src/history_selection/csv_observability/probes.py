"""Independent Commons CSV functional observations on the pinned selection cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"robustness"))
from experiment import ARCHIVE, CACHE, digest, extract, load, repository, save, sha
from acquire import lock
from java_suite import JavaSuite, export
from cohort import git

PROJECT = "commons-csv-16"
SIDES = ("pre","post")
MODES = {"parse":10,"write":6,"roundtrip":6}
TESTS = [f"{mode}/{fmt}/{i}" for mode,n in MODES.items() for fmt in ("DEFAULT","RFC4180","EXCEL","TDF") for i in range(n)]
WORK = CACHE/"csv-observability"


def signature():
    return digest((sha(HERE/"CsvWorkload.java")+sha(Path(__file__))+load(ARCHIVE/"provenance.json")["evidence_sha256"]).encode())


def clock():
    return datetime.now(timezone.utc).isoformat()


def compile_sources(javac, files, dest, deps):
    dest.mkdir(exist_ok=True)
    cmd=[javac,"-J-XX:ActiveProcessorCount=1","-encoding","UTF-8","-proc:none","-cp",os.pathsep.join(map(str,deps)),"-d",str(dest),*map(str,files)]
    subprocess.run(cmd,check=True,capture_output=True,timeout=90)


def observe(java, deps, cwd):
    outcomes=dict.fromkeys(TESTS)
    problems={}
    for mode in MODES:
        try:
            proc=subprocess.run([java,"-Xmx128m","-XX:ActiveProcessorCount=1","-Dfile.encoding=UTF-8",
                                 "-Duser.language=en","-Duser.country=US","-Duser.timezone=UTC",
                                 "-cp",os.pathsep.join(map(str,deps)),"CsvWorkload",mode],
                                cwd=cwd,capture_output=True,timeout=3)
            data=proc.stdout
            if proc.returncode:
                problems[mode]=f"exit {proc.returncode}: "+proc.stderr.decode(errors="replace")[-400:]
        except subprocess.TimeoutExpired as exc:
            data=exc.stdout or b""
            problems[mode]="timeout"
        seen=set()
        for line in data.decode(errors="replace").splitlines():
            key,value=line.split(" ",1)
            if key not in outcomes or key in seen or not key.startswith(mode+"/"):
                raise ValueError(f"Unexpected probe record {key}")
            seen.add(key)
            if value!="UNKNOWN":
                if not value.startswith(("OK/","EX/")):
                    raise ValueError("Unknown probe status")
                outcomes[key]=value
    return outcomes,problems


def measure(folder, output, side, repo):
    plan=load(folder/"plan.json")
    start=clock()
    t=monotonic()
    home=os.environ.get("JAVA_HOME")
    java,javac=[str(Path(home)/"bin"/tool) if home else tool for tool in ("java","javac")]
    with TemporaryDirectory() as tmp:
        wd=Path(tmp)
        export(repo,plan[side],"src/main/java",wd)
        jars=JavaSuite.dependencies(git(repo,"show",plan["pre"]+":pom.xml"))
        classes=wd/"classes"; probe=wd/"probe"
        compile_sources(javac,sorted((wd/"src/main/java").rglob("*.java")),classes,jars)
        compile_sources(javac,[HERE/"CsvWorkload.java"],probe,[classes,*jars])
        deps=[probe,classes,*jars]
        original,errors=observe(java,deps,wd)
        if errors or any(v is None for v in original.values()):
            raise ValueError(f"Original probe infrastructure failure {plan['case']} {side}: {errors}")
        setup=monotonic()-t
        rows={}
        for r in plan["candidates"]:
            key=r["id"]
            src=(wd/r["file"]).read_bytes()
            off=r["before_byte" if side=="pre" else "after_byte"]
            old=r["original"].encode()
            if src[off:off+len(old)]!=old:
                raise ValueError("Mutation site mismatch")
            with TemporaryDirectory(dir=wd) as mut:
                d=Path(mut)
                f=d/Path(r["file"]).name
                f.write_bytes(src[:off]+r["replacement"].encode()+src[off+len(old):])
                at=monotonic()
                try:
                    compile_sources(javac,[f],d/"classes",deps)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    rows[key]={"outcomes":{},"build_seconds":monotonic()-at, "test_seconds":0,
                               "error":(exc.stderr or b"").decode(errors="replace")[-800:] or str(exc)}
                    continue
                built=monotonic()
                outcomes,issues=observe(java,[d/"classes",*deps],d)
                rows[key]={"outcomes":outcomes,"issues":issues,"build_seconds":built-at,"test_seconds":monotonic()-built}
    save(output,{"project":PROJECT,"post":plan["post"],"side":side,"revision":plan[side],"started":start,
                 "ended":clock(),"seconds":monotonic()-t,"setup_seconds":setup,"original":original,"mutants":rows})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=20)
    args=p.parse_args()
    if args.jobs<1:p.error("Use a positive worker count")
    path=WORK/signature();path.mkdir(parents=True,exist_ok=True)
    with lock(path/"launch.lock"), TemporaryDirectory(dir=path) as tmp:
        root=Path(tmp);extract(root)
        plans=sorted((root/PROJECT).iterdir(),key=lambda f:-load(f/"plan.json")["eligible"])
        if len(plans)!=16 or sum(load(f/"plan.json")["eligible"] for f in plans)!=699:
            raise ValueError("Unexpected CSV population")
        repo=repository(PROJECT)
        start=clock();t=monotonic();failed={}
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs={}
            for folder in plans:
                for rep in ("first","second"):
                    for side in SIDES:
                        out=path/folder.name/rep/(side+".json")
                        if out.exists() and load(out)["post"]==load(folder/"plan.json")["post"]:continue
                        jobs[pool.submit(measure,folder,out,side,repo)]=str(out.relative_to(path))
            for f in as_completed(jobs):
                name=jobs[f]
                try:f.result()
                except Exception as exc:failed[name]=repr(exc)
                print(clock(),name,failed.get(name,"ok"),flush=True)
        save(path/"attempts"/(start.replace(":","-")+".json"),{"started":start,"ended":clock(),"seconds":monotonic()-t,
             "jobs":len(jobs),"workers":args.jobs,"errors":failed,"jdk":subprocess.check_output(
             [str(Path(os.environ["JAVA_HOME"])/"bin/javac") if "JAVA_HOME" in os.environ else "javac","-version"],text=True).strip()})
        if failed:raise SystemExit("Incomplete probe measurements")
        print(path)


if __name__=="__main__":main()
