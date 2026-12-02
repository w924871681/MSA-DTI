"""Process orchestration only; scientific comparisons keep their own tolerances."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid


REPORTS = {
    'compare_published': ('comparison/published_comparison.json',
        'PASS_WITHIN_REPORTED_TOLERANCE', 'DIFFERENCES_REQUIRE_REVIEW'),
    'review_publication': ('comparison/publication_display_review.json',
        'DISPLAY_AND_RECORDED_COMPARISONS_UNCHANGED', 'PUBLICATION_REVIEW_REQUIRED'),
    'audit_complete': ('complete_run_audit.json',
        'PASS_REQUIRES_VISUAL_AND_PUBLICATION_REVIEW',
        'COVERAGE_COMPLETE_NUMERICAL_DIFFERENCES_REMAIN'),
}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def inspect_report(name, out, started, returncode):
    """Exit 2 is continuable only for a fresh, consistent, known audit report."""
    relative, passed, difference = REPORTS[name]
    path = out / relative
    data = json.loads(path.read_text(encoding='utf-8'))
    if not (started <= data['time'] <= time.time() + 1):
        raise ValueError('Missing or stale report timestamp: ' + relative)
    expected = {0: passed, 2: difference}
    if returncode not in expected or data['status'] != expected[returncode]:
        raise ValueError('Exit code and report status disagree: ' + relative)
    if name == 'compare_published':
        if not (data['relative_tolerance'] == 1e-6 and data['absolute_tolerance'] == 1e-11
                and data['comparison_only'] is True
                and data['reference_outputs_used_as_training_inputs'] is False):
            raise ValueError('Comparison contract changed')
        if not all(isinstance(data[key], list) and data[key]
                   for key in ('csv', 'diagnostic', 'sensitivity')):
            raise ValueError('Incomplete comparison report')
        checks = data['csv'] + data['diagnostic']
        if any(row['status'] not in ('PASS', 'DIFFERENCES') for row in checks):
            raise ValueError('Invalid comparison row status')
        numeric_pass = (all(row['status'] == 'PASS' for row in checks)
                        and all(row['within_tolerance'] is True for row in data['sensitivity']))
        if numeric_pass != (returncode == 0):
            raise ValueError('Comparison summary contradicts individual checks')
    elif name == 'review_publication':
        comparison = json.loads((out / REPORTS['compare_published'][0]).read_text())
        if not (data['strict_numeric_tolerances_changed'] is False
                and data['production_results_modified'] is False
                and data['strict_numeric_comparison_status'] == comparison['status']
                and all(data[key] for key in ('tables', 'figures', 'paired', 'rankings'))):
            raise ValueError('Incomplete or contradictory publication review')
    elif name == 'audit_complete':
        comparison = json.loads((out / REPORTS['compare_published'][0]).read_text())
        if not (data['counts'] and data['checked_files']
                and data['counts']['regenerated_experimental_pdfs'] == 7
                and data['numerical_comparison_status'] == comparison['status']
                and data['strict_numerical_comparison_pass'] is (returncode == 0)
                and data['frozen_reference_results_used_only_for_comparison'] is True):
            raise ValueError('Incomplete or contradictory coverage audit')
    return {'path': relative, 'sha256': digest(path), 'status': data['status']}


def run_stage(root, out, name, commands, cpu, env, gpus, response_workers,
              invocation, poll_seconds=2):
    started = time.time()
    pending = list(enumerate(commands))
    active = []
    runs = []
    error = None
    limit = 4 if cpu else len(gpus) * (response_workers if name == 'responses' else 1)
    try:
        while pending or active:
            while pending and len(active) < limit:
                index, command = pending.pop(0)
                args = [sys.executable, '-u', '-B', *command]
                log = out / 'run_logs' / f'{name}_{index}.log'
                stream = log.open('a', encoding='utf-8')
                stream.write(f'\nINVOCATION {invocation} {time.time()}\n')
                stream.flush()
                occupied = {row['slot'] for row in active}
                slot = next(i for i in range(limit) if i not in occupied)
                child_env = env | ({'MSADTI_DEVICE': 'cpu'} if cpu else {
                    'CUDA_VISIBLE_DEVICES': gpus[slot % len(gpus)], 'MSADTI_DEVICE': 'cuda'})
                try:
                    process = subprocess.Popen(args, cwd=root, env=child_env,
                                               stdout=stream, stderr=subprocess.STDOUT)
                except BaseException:
                    stream.close()
                    raise
                active.append(dict(process=process, stream=stream, slot=slot, index=index,
                    command=args, started=time.time(), log=log.relative_to(root).as_posix()))
            for row in list(active):
                code = row['process'].poll()
                if code is None:
                    continue
                row['stream'].close()
                runs.append({key: row[key] for key in ('index', 'command', 'started', 'log')} |
                            dict(returncode=code, ended=time.time()))
                active.remove(row)
            if any(row['returncode'] != 0 for row in runs):
                break
            if pending or active:
                time.sleep(poll_seconds)
    except (Exception, KeyboardInterrupt) as exc:
        error = repr(exc)
    finally:
        for row in active:
            row['process'].terminate()
        for row in active:
            try:
                row['process'].wait(timeout=10)
            except subprocess.TimeoutExpired:
                row['process'].kill()
                row['process'].wait()
            row['stream'].close()
            runs.append({key: row[key] for key in ('index', 'command', 'started', 'log')} |
                        dict(returncode=row['process'].returncode, ended=time.time(), cancelled=True))
    result = dict(stage=name, status='FAIL', commands=runs, started=started,
                  ended=time.time(), invocation_id=invocation)
    if error:
        result['error'] = error
    elif len(runs) == len(commands) and not any(row.get('cancelled') for row in runs):
        codes = [row['returncode'] for row in runs]
        if name in REPORTS and len(codes) == 1 and codes[0] in (0, 2):
            try:
                result['report'] = inspect_report(name, out, started, codes[0])
                result['status'] = 'PASS' if codes[0] == 0 else 'DIFFERENCES_REQUIRE_REVIEW'
            except Exception as exc:
                result['error'] = 'Report validation failed: ' + repr(exc)
        elif all(code == 0 for code in codes):
            result['status'] = 'PASS'
    return result


def run_plan(root, out, plan, env, gpus, response_workers, context, *, resume=False,
             full_workflow=True, poll_seconds=2):
    """Finish all reports after scientific differences, but exit 2, never PASS."""
    out.mkdir(parents=True, exist_ok=True)
    for name in ('run_logs', 'run_receipts', 'run_invocations'):
        (out / name).mkdir(exist_ok=True)
    context_path = out / 'run_context.json'
    if context_path.exists():
        if not resume or json.loads(context_path.read_text()) != context:
            raise ValueError('Resume requires the identical source, inputs and runtime context')
    else:
        if resume and any((out / 'run_receipts').glob('*.json')):
            raise ValueError('Legacy receipts have no verifiable context; use a clean extraction')
        write(context_path, context)
    invocation = uuid.uuid4().hex
    results = []
    summary = dict(schema=1, invocation_id=invocation, started=time.time(),
                   scope='full_workflow' if full_workflow else 'selected_stage',
                   resume_requested=resume, clean_start=not resume,
                   planned_stages=[name for name, _, _ in plan], stages=results,
                   context_sha256=digest(context_path), status='RUNNING',
                   execution_complete=False, strict_numeric_comparison_pass=None,
                   publication_review_pass=None, exit_code=None)

    def save():
        write(out / 'run_invocations' / (invocation + '.json'), summary)
        write(out / ('workflow_summary.json' if full_workflow else 'selected_stage_summary.json'), summary)

    save()
    for name, commands, cpu in plan:
        summary['current_stage'] = name
        save()
        receipt = out / 'run_receipts' / (name + '.json')
        result = None
        if resume and receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous['status'] in ('PASS', 'DIFFERENCES_REQUIRE_REVIEW'):
                if previous.get('context_sha256') != summary['context_sha256']:
                    raise ValueError('Stage receipt context differs: ' + name)
                if name in REPORTS:
                    reported = previous['report']
                    if digest(out / reported['path']) != reported['sha256']:
                        raise ValueError('Completed report changed: ' + name)
                result = previous | {'resumed': True}
        if result is None:
            result = run_stage(root, out, name, commands, cpu, env, gpus,
                               response_workers, invocation, poll_seconds)
            result['context_sha256'] = summary['context_sha256']
            if receipt.exists():
                old = json.loads(receipt.read_text())
                write(out / 'run_invocations' / f"{name}_{old['invocation_id']}.json", old)
            write(receipt, result)
        results.append(result)
        print(name, result['status'], flush=True)
        if result['status'] == 'FAIL':
            summary.update(status='OPERATIONAL_FAILURE', exit_code=1, ended=time.time(),
                           failed_stage=name)
            save()
            return 1
        save()
    by_name = {row['stage']: row for row in results}
    differences = [row['stage'] for row in results if row['status'] == 'DIFFERENCES_REQUIRE_REVIEW']
    for name, key in [('compare_published', 'strict_numeric_comparison_pass'),
                      ('review_publication', 'publication_review_pass')]:
        if name in by_name:
            summary[key] = by_name[name]['status'] == 'PASS'
    complete = full_workflow and all(name in by_name for name in REPORTS) and 'figures' in by_name
    summary.update(status=('COMPLETED_WITH_DIFFERENCES' if differences else 'COMPLETED_PASS')
                   if full_workflow else 'SELECTED_STAGE_COMPLETED',
                   execution_complete=complete, difference_stages=differences,
                   ended=time.time(), exit_code=2 if differences else 0)
    summary['current_stage'] = None
    save()
    print('Workflow:', summary['status'], 'exit code:', summary['exit_code'], flush=True)
    return summary['exit_code']
