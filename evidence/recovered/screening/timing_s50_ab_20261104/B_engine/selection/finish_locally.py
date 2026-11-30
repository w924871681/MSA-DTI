"""Finish an already running Group B screen locally without model/API polling."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime

sys.dont_write_bytecode = True
B = Path(__file__).resolve().parents[1]
PARENT = B.parent
A = PARENT / "A组_真实数据预选参照"
REUSE = PARENT.parent / "MSA_DTI_release_work/MSA-DTI"
OUT = B / "outputs"
LOGS = B / "results/logs"
STATE = PARENT / "B组_后台状态.json"
FINAL = PARENT / "B组_源码包交付核验.json"
ARCHIVE = PARENT / "B组_筛库源码数据与结果_20261103.zip"
A_ZIP = PARENT / "A组_源码数据与结果_20261103.zip"
A_HASH = "c96ce10ee717edf8bcb3bc91afc0026721c4a6d9892ec1a5055f5a8bf2a01ac4"


def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_name(path.name + ".pending")
    tmp.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def status(phase, **fields):
    save(STATE, {"状态": phase, "更新时间": datetime.now().astimezone().isoformat(),
                 "收尾进程": os.getpid(), **fields})


def wait_for_gpu():
    cases = read(B / "cohort/cases.json")["cases"]
    last_n, restart_attempts, last_progress = -1, 0, time.monotonic()
    while True:
        n = sum((B / "results/cases" / c["slug"] / "scores.json").exists() for c in cases)
        if n == len(cases):
            return
        if n != last_n:
            last_progress = time.monotonic()
            last_n = n
        status("GPU运行中", 已完成=n, 总任务=len(cases), 恢复尝试=restart_attempts)
        if time.monotonic() - last_progress > 600:
            if restart_attempts >= 2:
                raise RuntimeError("No further cases completed after two automatic recovery attempts; inspect results/logs.")
            restart_attempts += 1
            last_progress = time.monotonic()
            for index in (0, 1):
                prefix = LOGS / f"auto_recovery_{restart_attempts}_{index}"
                cmd = [sys.executable, "-I", "-B", "-u", str(B / "engine/run_screen.py"),
                       "--a-root", str(A), "--reuse-root", str(REUSE), "--worker-count", "2", "--worker-index", str(index)]
                with prefix.with_suffix(".out.log").open("w", encoding="utf-8") as out, prefix.with_suffix(".err.log").open("w", encoding="utf-8") as err:
                    subprocess.Popen(cmd, cwd=B, stdout=out, stderr=err, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        time.sleep(25)


def execute(script, *args):
    subprocess.run([sys.executable, "-I", "-B", str(script), *map(str, args)], cwd=B, check=True)


def assemble():
    result = read(OUT / "retained_bank.json")
    records = result["members"]
    lines = ["# B 组实际筛库结果", "",
             f"完整 20 台真实历史 VM、80 个任务，以 C1_A22 作固定参照。{result['passing_challenger_count']} 个挑战配置达到计数门槛。计入保留一次的 A22，共 {len(records)} 个配置。",
             "", "入围的挑战者、参照及原始计数如下。两个计数分别判断，任一列达到二次即入围。",
             "", "| 配置 | 可参与任务 | 检查最优且胜参照 | 验证最优且两段胜参照 |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {m['token']}{'（参照）' if m['arch_id']==22 else ''} | {m['eligible_tasks']} | {m['check_wins']} | {m['validation_wins']} |" for m in records]
    lines += ["", "总共 3,728 项真实验证与后段检查比较，其中 896 次适配通过历史等价核验后复用，2,832 次新做。两个阶段的结果均用逐窗口预测重算。这里统计的是此轮筛出的 C1 配置，没有增补第二套初始化；C 组的部署默认模型与 D 组门槛尚未选择。",
              "", "完整 66 行及逐项证据见 outputs/architecture_counts.csv、outputs/case_winners.csv 和 outputs/task_scores.csv。"]
    (B / "筛库结果说明.md").write_bytes(("\n".join(lines)+"\n").encode())
    assert sha(A_ZIP) == A_HASH
    dirs = {"engine", "selection", "cohort", "outputs"}
    keep = {"protocol.json", "README.md", "历史适配可复用核验.json", "independent_validation.json", "筛库结果说明.md"}
    members = {}
    for f in B.rglob("*"):
        if not f.is_file():
            continue
        k = f.relative_to(B)
        if k.suffix in {".pyc", ".pending"} or "__pycache__" in k.parts:
            continue
        if k.parts[0] in dirs or k.as_posix() in keep or k.as_posix() == "results/engine_run.json" or k.parts[:2]==("results","cases"):
            members[k.as_posix()] = f
    assert len([k for k in members if k.endswith("/scores.json")]) == 80
    a_manifest = read(A / "manifest.json")
    with zipfile.ZipFile(A_ZIP) as z:
        assert set(z.namelist()) == set(a_manifest["files"]) | {"manifest.json"}
        for name in z.namelist():
            path = A / name
            if path.read_bytes() != z.read(name):
                raise RuntimeError(f"Stage A dependency changed: {name}")
            members["dependencies/stage_a/" + name] = path
    manifest = {"algorithm":"SHA-256","scope":"Every ZIP member except release_manifest.json. Stage A is bundled as a portable dependency.","source_A_zip_sha256":A_HASH,
                "files":{k:sha(p) for k,p in sorted(members.items())}}
    save(B / "release_manifest.json", manifest)
    members["release_manifest.json"] = B / "release_manifest.json"
    staged = ARCHIVE.with_suffix(".pending.zip")
    with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for k,p in sorted(members.items()):
            z.write(p,k)
    scratch = PARENT / "B组_交付解压核验暂存"
    if scratch.exists():
        raise FileExistsError(scratch)
    scratch.mkdir()
    with zipfile.ZipFile(staged) as z:
        assert z.testzip() is None and len(z.namelist())==len(members) and set(z.namelist())==set(members)
        for k,p in members.items():
            assert (scratch/k).resolve().is_relative_to(scratch.resolve())
            if hashlib.sha256(z.read(k)).hexdigest() != sha(p):
                raise RuntimeError(f"ZIP mismatch: {k}")
        z.extractall(scratch)
    execute(scratch / "selection/verify_release.py")
    # Cross-check a formal task without the historical matched cache using only the portable release.
    smoke = scratch / "clean_gpu_smoke"
    slug = "vm22_H1_K10"
    execute(scratch / "engine/run_screen.py", "--a-root", scratch / "dependencies/stage_a",
            "--output", smoke, "--only-case", slug)
    orig = read(B / "results/cases"/slug/"scores.json")
    fresh = read(smoke/"cases"/slug/"scores.json")
    fields = ("arch_id","source_sha256","state_tensor_sha256","validation_mse","check_mse")
    assert fresh["verified_prior_adaptations"] == 0 and len(orig["rows"]) == len(fresh["rows"]) == 48
    assert all(tuple(x[k] for k in fields)==tuple(y[k] for k in fields) for x,y in zip(orig["rows"],fresh["rows"]))
    if ARCHIVE.exists():
        raise FileExistsError(ARCHIVE)
    os.replace(staged, ARCHIVE)
    file_count, byte_count = 0,0
    for f in scratch.rglob("*"):
        if f.is_symlink() or (hasattr(f,"is_junction") and f.is_junction()):
            raise RuntimeError("Unexpected linked path in owned scratch directory")
        if f.is_file():
            file_count+=1
            byte_count+=f.stat().st_size
    assert scratch.parent.resolve()==PARENT.resolve() and scratch.resolve()==PARENT.resolve()/"B组_交付解压核验暂存"
    shutil.rmtree(scratch)
    assert not scratch.exists()
    clean_locks = 0
    for name in (".locks",".work"):
        d=B/"results"/name
        if not d.exists():
            continue
        entries=list(d.iterdir())
        if name==".locks" and all(f.is_file() and not f.is_symlink() and f.suffix==".guard" for f in entries):
            for f in entries:
                try:
                    byte_size=f.stat().st_size
                    f.unlink()
                    byte_count+=byte_size
                    clean_locks+=1
                except PermissionError:
                    pass
        if not any(d.iterdir()):
            d.rmdir()
    old = {"使用说明.md":"a108598e48a01261eb65e956e3634f7cbf9ccf7d457917d5f31e15bdfab67246",
           "清理回执.json":"9f745e6458eb3457ae20f7e984fd3ebb5aeed48254e3a0ea86d349a6d44d1551"}
    for n,digest in old.items():
        assert sha(PARENT.parent/"MSA_DTI_论文复现包_20261031"/n)==digest
    receipt={"status":"PASS","completed_at":datetime.now().astimezone().isoformat(),
             "zip":ARCHIVE.name,"zip_sha256":sha(ARCHIVE),"zip_bytes":ARCHIVE.stat().st_size,"members":len(members),
             "retained":result["retained_including_comparator"],"passing_challengers":result["passing_challengers"],
             "comparator":"C1_A22","new_adaptations":result["new_adaptations"],"verified_reused":result["verified_prior_adaptations"],
             "integrity":"Original B output verified against independent raw-prediction counts, ZIP and every member verified, clean extracted CPU replay reproduced all outputs byte-for-byte.",
             "fresh_portable_gpu_smoke":{"case":slug,"models":48,"historical_states_used":False,"all_validation_check_mses_and_tensor_digests_exact":True},
             "cleanup":{"files":file_count+clean_locks,"bytes":byte_count,"working_source_and_final_archive_retained":True},
             "protected_originals_sha256":old,"git_root_present":(PARENT.parent/".git").exists()}
    save(FINAL,receipt)
    status("完成",已完成=80,总任务=80,挑战者入围数=len(result["passing_challengers"]),
           含参照保留总数=len(records),保留架构=result["retained_including_comparator"],源码结果包=str(ARCHIVE),核验回执=str(FINAL))


def main():
    if FINAL.exists() and ARCHIVE.exists() and read(FINAL)["zip_sha256"]==sha(ARCHIVE):
        return
    wait_for_gpu()
    status("全部GPU任务已完成，正在复核计数并打包",已完成=80,总任务=80)
    execute(B/"selection/screen.py","--a-root",A,"--results",B/"results","--output",OUT)
    execute(B/"selection/independent_validate.py","--b-root",B)
    assemble()


if __name__=="__main__":
    try:
        main()
    except Exception:
        (B/"后台收尾错误.log").write_text(traceback.format_exc(),encoding="utf8")
        status("失败，需要查看错误日志",错误日志=str(B/"后台收尾错误.log"))
        raise

