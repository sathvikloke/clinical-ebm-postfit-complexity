import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results/paper/presentation_v8_2026-12-05"
OLD_PREFIX = "results/paper/"
NEW_PREFIX = "results/paper/presentation_v8_2026-12-05/"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relocated(path):
    if path.startswith(OLD_PREFIX) and not path.startswith(NEW_PREFIX):
        return NEW_PREFIX + path[len(OLD_PREFIX):]
    return path


def checked(record):
    path = (ROOT / relocated(record["path"])).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Missing or out-of-repository file: {record['path']}")
    if digest(path) != record["sha256"]:
        raise ValueError(f"Hash mismatch: {record['path']}")


def main():
    archive = read(ROOT / "results/archive_manifest.json")
    expected = {entry["path"] for entry in archive["files"]}
    actual = {str(p.relative_to(ROOT)) for p in (ROOT / "results/archive").rglob("*") if p.is_file() and p.name != ".DS_Store"}
    if archive.get("generation") != "v12" or len(expected) != len(archive["files"]) or expected != actual:
        raise ValueError("Archive membership differs from the V12 archive manifest")
    for entry in archive["files"]:
        checked(entry)
    for entry in archive["removed_from_active_tree"]:
        if (ROOT / entry["baseline_path"]).exists():
            raise ValueError(f"Removed archive script still present: {entry['baseline_path']}")
        checked({"path": entry["replacement_path"], "sha256": entry["replacement_sha256"]})
    checked(archive["previous_generation"])
    tables = read(PAPER / "tables/provenance.json")
    for entry in [tables["builder"], *tables["sources"].values(), *tables["outputs"]]:
        checked(entry)
    if tables["coverage"] != {
        "dataset_rows": 5, "evaluated_comparisons": 19,
        "not_evaluated_slots": 1, "principal_slots": 20,
        "secondary_arms": 23, "secondary_metric_rows": 92,
    }:
        raise ValueError("Unexpected table coverage")
    method = read(PAPER / "figures/method_diagram_manifest.json")
    for entry in [method["script"], *method["source_files"], *method["outputs"]]:
        checked(entry)
    figure = read(PAPER / "figures/results_overview_manifest.json")
    for entry in [*figure["sources"].values(), *figure["outputs"]]:
        checked(entry)
    checked({"path": figure["script"], "sha256": figure["script_sha256"]})
    if figure["plotted_rows"] != 12 or figure["unique_aggregate_contrasts"] != 9:
        raise ValueError("Unexpected figure coverage")
    overview = read(PAPER / "presentation_manifest.json")
    for group in ["sources", "outputs"]:
        for name, value in overview[group].items():
            checked({"path": NEW_PREFIX + name, "sha256": value})
    checked({"path": "scripts/build_paper_overview.py", "sha256": overview["builder_sha256"]})
    page = (PAPER / "index.html").read_text()
    links = re.findall(r'(?:href|src)="([^"]+)"', page)
    for link in links:
        target = (PAPER / link).resolve()
        if not target.is_relative_to(PAPER) or not target.is_file():
            raise ValueError(f"Broken presentation link: {link}")
    with (PAPER / "tables/principal_results_long.csv").open(newline="") as handle:
        comparisons = list(csv.DictReader(handle))
    if len(comparisons) != 20:
        raise ValueError("Incomplete principal comparison table")
    print(json.dumps({"archive_files_verified": len(expected),
                      "archive_scripts_replaced": len(archive["removed_from_active_tree"]),
                      "historical_presentation": NEW_PREFIX,
                      "principal_comparisons": len(comparisons),
                      "plotted_rows": figure["plotted_rows"],
                      "presentation_links_verified": len(links),
                      "all_source_output_hashes_match": True}))


if __name__ == "__main__":
    main()
