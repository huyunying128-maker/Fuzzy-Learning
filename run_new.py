"""Run the R7 reference, development and repeated test splits from the repository root."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from threadpoolctl import threadpool_limits

from classification.r7_mnist import run_mnist
from core.r7_records import PENALTIES, SERIES
from core.r7_transfer import TREE_SETTINGS, run_transfer
from dataset.r7_data import NAMES, load_pool, make_split, resolve_input
from regression.r7_regression import run_regression
from reviewer_response.r7_reference import run_reference


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Run python run_all.py --download --resume for all R7 results in outputs/r7. "
               "Use xlrd 2.0.1 for Concrete and XGBoost 3.0.4 for the tree comparisons. "
               "Use --stage legacy in run_all.py for the original workflow.",
    )
    parser.add_argument("--dataset", choices=("all", *NAMES.values()), default="all")
    parser.add_argument("--data-dir", "--processed-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing UCI and MNIST source files.")
    parser.add_argument("--series", choices=("all", "R", "B", "C"), default="all",
                        help="R is seed 42, B is regression development and C is the ten-split comparison.")
    parser.add_argument("--seeds", help="Restrict the run to a comma-separated subset such as 42,211.")
    parser.add_argument("--workers", type=int, default=1, help="Number of split processes.")
    parser.add_argument("--skip-external", action="store_true", help="Only fit local models.")
    parser.add_argument("--no-figures", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-check", action="store_true", help="Run small offline numerical tests.")
    action.add_argument("--dry-run", action="store_true", help="List selected panels without training.")
    action.add_argument("--report-only", action="store_true", help="Audit and report the saved run in --output-dir.")
    action.add_argument("--resume", action="store_true", help="Skip completed splits with the same run configuration.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive.")
    return args


def make_plan(args):
    allowed = [s for name, group in SERIES.items() if args.series in ("all", name) for s in group]
    seeds = allowed if not args.seeds else [int(s.strip()) for s in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(allowed):
        raise ValueError(f"Specify unique seeds from {allowed}.")
    jobs = []
    for code, name in NAMES.items():
        if args.dataset not in ("all", name):
            continue
        for seed in seeds:
            if code == "M" and seed in SERIES["B"]:
                continue
            if seed == 42:
                panels = ["N", "H"] if code == "M" else ["H"]
            else:
                panels = ["N"] if code == "M" else ["A4", "A8", "A16", "Q"]
                if not args.skip_external:
                    panels += ["V", "Z", "E"]
            jobs.append(dict(code=code, seed=seed, panels=panels))
    if not jobs:
        raise ValueError("Series B covers only the two regression datasets.")
    return jobs


def run_split(task):
    job, path, folder = task
    code, seed = job["code"], job["seed"]
    with threadpool_limits(limits=1):
        start = perf_counter()
        raw, y = load_pool(code, path)
        split = make_split(code, seed, raw, y)
        preprocessing = perf_counter() - start
        if code == "M":
            run_mnist(split, folder, raw, preprocessing)
        elif seed == 42:
            run_reference(split, folder)
        else:
            run_regression(split, folder)
        if "V" in job["panels"]:
            run_transfer(split, folder, preprocessing)
    (folder / f"{code}_{seed}.done").write_text("complete\n", encoding="utf-8")


def versions():
    answer = {"python": sys.version.split()[0]}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "xlrd", "matplotlib", "xgboost", "xgboost-cpu"):
        try:
            answer[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return answer


def complete(job, folder):
    code, seed = job["code"], job["seed"]
    names = [f"{code}_{seed}.done"]
    names += [f"{tag}_{code}_{seed}.{ext}" for tag in job["panels"] for ext in ("json", "npz")]
    if code == "M" and seed == 42:
        names.append("digit_prototypes.npz")
    return all((folder / name).is_file() for name in names)


def run_experiments(args, root, jobs):
    files = {code: resolve_input(args.data_dir, code, args.download)
             for code in sorted({job["code"] for job in jobs})}
    sources = {code: {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for code, path in files.items()}
    if any("Z" in job["panels"] for job in jobs):
        import xgboost  # Check the optional learner before starting the local fits.

    config = dict(jobs=jobs, sources=sources, versions=versions(), penalties=list(PENALTIES),
                  outer_test=0.20, inner_validation=0.20, tolerance=1e-6, max_iter=300,
                  tree_settings={k: list(v) for k, v in TREE_SETTINGS.items()})
    manifest = root / "run_config.json"
    folder = root / "records"
    folder.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != config:
            raise ValueError("The output folder contains a different run. Use another --output-dir.")
    manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
    tasks = []
    for job in jobs:
        if args.resume and complete(job, folder):
            continue
        (folder / f"{job['code']}_{job['seed']}.done").unlink(missing_ok=True)
        tasks.append((job, files[job["code"]], folder))
    if args.workers == 1:
        for task in tasks:
            run_split(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_split, tasks))


def main(argv=None):
    args = parse_args(argv)
    if args.self_check:
        from reviewer_response.r7_checks import self_check
        self_check()
        return
    default = PROJECT_ROOT / "outputs" / "r7"
    if args.dataset != "all" or args.series != "all" or args.seeds or args.skip_external:
        group = args.seeds or args.series
        suffix = "_local" if args.skip_external else ""
        default = default / f"{args.dataset}_{group}{suffix}"
    root = args.output_dir or default
    if args.report_only:
        jobs = json.loads((root / "run_config.json").read_text(encoding="utf-8"))["jobs"]
    else:
        jobs = make_plan(args)
        if args.dry_run:
            for job in jobs:
                print(NAMES[job["code"]], job["seed"], ", ".join(job["panels"]))
            print(f"{len(jobs)} splits. Output: {root}")
            return
        run_experiments(args, root, jobs)
    if not all(complete(job, root / "records") for job in jobs):
        raise RuntimeError("Incomplete split records. Repeat the training command with --resume.")
    from reviewer_response.r7_checks import audit
    from results_and_figures.r7_tables import export_tables
    records = audit(root / "records", jobs)
    export_tables(root, records)
    if not args.no_figures:
        from results_and_figures.r7_plots import plot_results
        plot_results(root, records)
    print(f"R7 results: {root.resolve()}")


if __name__ == "__main__":
    main()
