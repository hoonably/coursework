"""Extract the original Qwen3-8B semantic features for Commons CLI."""
from pathlib import Path

from cohort_data import CACHE, HistoricalSource, cli_repository, read, save
from extract import BATCH, LocalQwen, run_batch

ROOT = CACHE/"commons-cli-expansion"
SEM = ROOT/"qwen-semantic6"
REPO = cli_repository()


def source(case):
    return HistoricalSource(REPO,[case["java_source"]])


def main():
    model=LocalQwen()
    for c in read(ROOT/"cohort.json")["cases"]:
        uid=c["post"]
        path=SEM/"intents"/(uid+".json")
        if not path.exists():
            items,cost=model.batch("commit_intent",[read(Path(c["path"])/"evidence.json")])
            save(path,dict(result=items[0],cost=cost))
        for offset in range(0,c["size"],BATCH):
            path=SEM/"batches"/f"{uid}-{offset:04}.json"
            if not path.exists():
                result=run_batch(model,SEM,c,offset,6,False,source=source(c))
                save(path,result)
            print("Qwen semantic",c["case"],offset,flush=True)


if __name__=="__main__":
    main()
