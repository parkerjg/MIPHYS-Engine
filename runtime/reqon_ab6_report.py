"""Publish small website receipts from the staged AB6 readout, summary and timings."""
import csv
import hashlib
import json
import sys
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def publish(path, record):
    target = Path(path)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(target)


def readout(action, verified=None):
    from matched_readout import read_manifest
    plan = load("execution.json")
    path = Path(plan["matchedReadout"])
    request = load("request.json")
    acquisition = Path(request["acquisition"]).resolve()
    state = {"acq": acquisition, "r": request}
    manifest = read_manifest(path, verified if verified is not None else state, load("scanner-plan.json"))
    publish("reqon-readout.json", {
        "action": action, "readout": str(path),
        "readoutSha256": hashlib.sha256((path/"blocks.json").read_bytes()).hexdigest(),
        "acquisitionSeconds": manifest["seconds"] if action == "generated" else 0,
        "executionPlanSha": hashlib.sha256(Path("execution.json").read_bytes()).hexdigest(),
    })
    return manifest


def results():
    summary = load("summary.json")
    receipt = load("reqon-readout.json")
    fields = ("iteration", "subset", "subsetWallSeconds", "imageSendSeconds", "forwardSeconds",
              "predictionGatherSeconds", "ratioComputeSeconds", "ratioDistributeSeconds",
              "backwardSeconds", "correctionReturnSeconds")
    # AB6 writes all rank-zero subset records first. These are wall times.
    with open("timings.tsv", newline="") as f:
        rows = []
        for row in csv.DictReader(f, delimiter="\t"):
            if row["rank"] != "0":
                break
            rows.append({k: (int(row[k]) if k in ("iteration", "subset") else float(row[k])) for k in fields})
    sha = summary["executionPlanSha"]
    if not summary["complete"] or len(rows) != summary["completedUpdates"] or sha != receipt["executionPlanSha"]:
        raise ValueError("AB6 summary, timings and staged execution plan disagree")
    report = {k: summary[k] for k in ("mode", "nodes", "totalRanks", "ranksPerNode", "threads",
              "completedUpdates", "initialSetupSeconds", "iterationComputeSeconds", "totalWallSeconds", "executionPlanSha")}
    for field in ("scannerReadBytes", "coefficientReadBytes"):
        report[field] = sum(r["warmIO"][field] for r in summary["workerReports"])
    report.update(contract="miphys-reqon-ab6-result-v2", measurements=receipt["action"],
                  acquisitionSeconds=receipt["acquisitionSeconds"], subsets=rows)
    if "nonCollinearity" in summary:
        report["nonCollinearity"] = summary["nonCollinearity"]
    if "positronRange" in summary:
        report["positronRange"] = summary["positronRange"]
    if "crystalNormalization" in summary:
        report["crystalNormalization"] = {**summary["crystalNormalization"], "measuredSha":summary["measuredSha"], "readout":receipt["readout"]}
    if receipt.get('readoutSha256'):
        report['readoutSha256'] = receipt['readoutSha256']
    if summary.get('measuredSha'):
        report['measuredSha'] = summary['measuredSha']
    if summary.get('excludedSignalTotals'):
        report['mcSupportAudit'] = summary['excludedSignalTotals']
    if "timing" in summary:
        report["timing"]={k:v for k,v in summary["timing"].items() if k!="subsets"}
        report["timing"]["decodedTimingPayloadBytes"]=sum(r["warmIO"].get("decodedTimingPayloadBytes",0) for r in summary["workerReports"])
        samples=summary["timing"]["subsets"]
        if len(samples)!=len(rows):raise ValueError("Incomplete TOF resource measurements")
        for row,sample in zip(rows,samples):
            if (row["iteration"],row["subset"])!=(sample["iteration"],sample["subset"]):raise ValueError("TOF subset order differs")
            row.update(sample)
    if "geometricDetector" in summary:report["geometricDetector"]=summary["geometricDetector"]
    if "scatter" in summary:report["scatter"]=summary["scatter"]
    if "rateEffects" in summary:
        report["rateEffects"]=summary["rateEffects"]
    if "randoms" in summary:
        report["randoms"] = summary["randoms"]
    if "physicalCounts" in summary:
        report["physicalCounts"] = summary["physicalCounts"]
    publish("reqon-result.json", report)


if __name__ == "__main__":
    if sys.argv[1] == "result":
        results()
    elif sys.argv[1] in ("generated", "reused"):
        readout(sys.argv[1])
    else:
        raise ValueError("Unknown AB6 report type")
