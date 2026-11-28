"""Exercise 10 SDK rounds on the authorized fixed public panel and publish the record."""

from __future__ import annotations
import argparse
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Timer
import time
from datetime import UTC, datetime
from uuid import uuid4

# Keep optional CPU research dependencies available to both this host and child publishers.
_REPLAY_ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(_REPLAY_ROOT/'src'),str(_REPLAY_ROOT/'scripts'),str(_REPLAY_ROOT/'.research-deps')]
from run_c_sdk_rehearsal import ROOT, LocalHost, PROTOCOL, Round, AutoTokenizer, pytrio

from zhixun.contest_next_runtime import load_model, measurements, train
from zhixun.data import digest, load_dataset, verify_inputs, verify_split, write_json


class IndustrialHost(LocalHost):
    """Local contestant host; measure the serialized candidate before returning its receipt."""

    def __init__(self, initial, folder, validation, client, tokenizer, sampling_timeout):
        super().__init__(initial, folder, validation, client, tokenizer)
        self.task = initial["dataset_key"]
        self.sampling_timeout = sampling_timeout

    def model(self, frame):
        call_status = "local_fixture"
        if getattr(self, 'inject_timeout', False):
            call_status = 'timeout_retained_parent'
            reply = json.dumps({'select': 'parent', 'reason': 'Injected sampling timeout; restore confirmed parent.'})
            input_tokens = output_tokens = 0
        elif self.client is None:
            payload = json.loads(frame["messages"][-1]["content"])
            selected = "candidate" if payload["eligible"] and payload["host_vote"] != "reject" else "parent"
            reply = json.dumps({"select": selected, "reason": "Deterministic rehearsal fixture follows the gate."})
            input_tokens = output_tokens = 0
        else:
            messages = frame["messages"]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        enable_thinking=False)
            if isinstance(prompt, Mapping):
                prompt = prompt["input_ids"]
            model_input = pytrio.ModelInput.from_ints(tokens=[int(t) for t in prompt])
            future = self.client.sample(prompt=model_input, num_samples=1, sampling_params=pytrio.SamplingParams(
                max_tokens=frame["max_tokens"], temperature=0, seed=42))
            try:
                result = future.result(timeout=self.sampling_timeout)
            except TimeoutError:
                future.cancel()
                call_status = "timeout_retained_parent"
                reply = json.dumps({"select": "parent", "reason": "PyTRiO sampling did not finish in time."})
                input_tokens = output_tokens = 0
            else:
                call_status = "completed"
                reply = self.tokenizer.decode(result.sequences[0].tokens, skip_special_tokens=True).strip()
                input_tokens, output_tokens = result.input_tokens, result.output_tokens
        call_id = "local-industrial-" + self.folder.name + "-" + str(frame["id"])
        self.calls.append({"local_receipt_id": call_id, "status": call_status, "raw_model_reply": reply,
                           "input_tokens": input_tokens, "output_tokens": output_tokens})
        return {"call_id": call_id, "response": {"choices": [{"message": {"content": reply}}]}}

    def write(self, line):
        frame = json.loads(line)
        if frame["type"] != "candidate_request":
            return super().write(line)
        if self.reply is not None:
            raise RuntimeError("Outstanding local host response")
        if frame["parent_checkpoint_sha256"] != self.parent["files"][0]["sha256"]:
            raise ValueError("Candidate changed the declared parent")
        self.candidate_dir = self.folder / "received"
        files = self.restore_files(frame, self.candidate_dir)
        model = load_model(self.candidate_dir / "checkpoint.npz")
        observed, _ = measurements(self.task, model, self.validation)
        self.candidate = {"artifact_id": "artifact-" + self.folder.name,
                          "artifact_sha256": files[0]["sha256"], "artifact": frame["artifact"], "files": files}
        self.reply = {"type": "candidate_response", "id": frame["id"],
                      "artifact_id": self.candidate["artifact_id"], "summary": {"metrics": observed}}
        return len(line)


def projection(source, dest):
    with source.open(encoding="utf-8") as original, dest.open("w", encoding="utf-8") as target:
        for line in original:
            if line.strip():
                row = json.loads(line)
                target.write(json.dumps({key: row[key] for key in ("id", "inputs", "answer")},
                                        ensure_ascii=False, separators=(",", ":")) + "\n")


def docker_round(image, host, study, descriptor, parent, state):
    frame = host.reply
    frame["state_path"] = "/state" if state else None
    frame["task_contract"]["public_projection"].update(train_path="/data/train.jsonl",
                                                       validation_path="/data/validation.jsonl")
    command = ["docker", "run", "--rm", "-i", "--read-only", "--network", "none", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--tmpfs", "/workspace:rw,uid=65534,gid=65534,mode=0700"]
    mounts = [(study / name, f"/data/{name}") for name in ("train.jsonl", "validation.jsonl")]
    mounts.extend((parent.parent / item["path"], "/previous/" + item["path"]) for item in descriptor["files"])
    if state:
        mounts.append((state, "/state"))
    for local, target in mounts:
        command.extend(["--mount", f"type=bind,source={local},target={target},readonly"])
    command.extend([image, "train"])
    with (host.folder / "docker.stderr").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                   encoding="utf-8")
        timer = Timer(270, process.kill)
        timer.start()
        try:
            process.stdin.write(host.readline())
            process.stdin.flush()
            for line in process.stdout:
                frame = json.loads(line)
                if frame["type"] == "round_failed":
                    raise RuntimeError(f"Docker SDK error {frame['error']}; see {log.name}")
                host.write(line)
                process.stdin.write(host.readline())
                process.stdin.flush()
                if frame["type"] == "round_complete":
                    process.stdin.close()
                    break
            if process.wait(timeout=15) or not host.record:
                raise RuntimeError(f"Missing Docker SDK completion; see {log.name}")
        finally:
            timer.cancel()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
            process.stdin.close()
            process.stdout.close()


def resume_from(previous, registration, parent_file, descriptor):
    previous = previous.resolve()
    if previous.parent.parent != ROOT / "artifacts" or not previous.parent.name[1:].startswith("-study-sdk-"):
        raise ValueError("Resume requires a rehearsal arm under artifacts")
    record = json.loads((previous / "result.json").read_text(encoding="utf-8"))
    prior = record["publish_configuration"]
    keys = ("task", "local_host_mode", "request_rounds", "official_data_hashes", "sdk_entry_sha")
    if any(prior[key] != registration[key] for key in keys):
        raise ValueError("Saved rehearsal and current experiment differ")
    for key in ('stage_policy','runtime_sources','image_id','sampler_checkpoint_path'):
        if prior.get(key) != registration.get(key):
            raise ValueError('Saved rehearsal policy, source, image or Sampler differs')
    reports = record["rounds"]
    status = record.get("status", "completed")
    if status == "completed" and reports and reports[-1]["sampler_call"].get("status") == "timeout_retained_parent":
        reports = reports[:-1]
    elif status != "interrupted":
        raise ValueError("Resume requires interruption or final sampling timeout")
    if [row["round"] for row in reports] != list(range(1, len(reports) + 1)):
        raise ValueError("Saved rehearsal audits are not contiguous")
    history = [{"id": f"round-{row['round']}", "round_index": row["round"],
                "selected_artifact_id": row["selected_artifact_id"]} for row in reports]
    adopted = [row for row in reports if row["select"] == "candidate"]
    if adopted:
        last = adopted[-1]
        directory = previous
        checkpoints = f"r{last['round']:02d}/received/checkpoint.npz"
        visited = set()
        while not (directory / checkpoints).is_file():
            if directory in visited:
                raise ValueError("Loop in saved rehearsal lineage")
            visited.add(directory)
            lineage = json.loads((directory.parent / "registration.json").read_text(encoding="utf-8"))
            ancestor = lineage.get("resumed_from", "")
            if Path(ancestor).name != ancestor or not ancestor[1:].startswith("-study-sdk-"):
                raise ValueError("Resume checkpoint not found in the local rehearsal lineage")
            directory = ROOT / "artifacts" / ancestor / previous.name
        parent_file = directory / checkpoints
        sha = "sha256:" + digest(parent_file)
        if sha != "sha256:" + last["selected_checkpoint_sha256"]:
            raise ValueError("Saved resume checkpoint differs")
        manifest = [{"path": name, "sha256": "sha256:" + digest(parent_file.with_name(name)),
                     "size_bytes": parent_file.with_name(name).stat().st_size}
                    for name in ("checkpoint.npz", "experiment.json")]
        descriptor = {"artifact_id": last["selected_artifact_id"], "artifact_sha256": sha,
                      "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": ["experiment.json"],
                                   "predict_argv": descriptor["artifact"]["predict_argv"]},
                      "files": manifest}
    state, state_sha = None, ""
    if reports:
        state = previous / f"r{reports[-1]['round']:02d}" / "mounted-state"
        files = [{"path": p.relative_to(state).as_posix(), "sha256": "sha256:" + digest(p),
                  "size_bytes": p.stat().st_size} for p in sorted(state.rglob("*")) if p.is_file()]
        if not files:
            raise ValueError("Saved rehearsal state missing")
        state_sha = "sha256:" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if reports[-1].get("confirmed_state_sha256",state_sha) != state_sha:
            raise ValueError("Saved confirmed SDK state differs from its acknowledged digest")
    return reports, history, parent_file, descriptor, state, state_sha


def run(args):
    import lightgbm  # Fail before starting an experiment when the host cannot read trained heads.
    task = args.task
    metadata = verify_inputs(task, ROOT)
    source = ROOT / "data" / task
    parent_file = source / "checkpoint.npz"
    initial_model = load_model(parent_file)
    training, validation = (load_dataset(source / f"{key}.jsonl", initial_model, task) for key in ("train", "validation"))
    verify_split(training, validation)
    client = tokenizer = None
    if args.sampler_run is not None:
        config = json.loads(args.sampler_run.read_text(encoding="utf-8"))
        if config["status"] != "completed" or args.tokenizer is None:
            raise ValueError("Need a completed sampler record and its local tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
        client = pytrio.ServiceClient().create_sampling_client(base_model=config["base_model"],
                                                                  model_path=config["sampler_checkpoint_path"])
    mode = "docker-fixture" if args.image_tag else ("sampler" if client is not None else "fixture")
    name = f"{task.lower()}-study-sdk-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid4().hex[:4]}"
    study = ROOT / "artifacts" / name
    stage = study / f"{task}-{mode}"
    stage.mkdir(parents=True)
    args._study = study
    print("STUDY", study, flush=True)
    for kind in ("train", "validation"):
        projection(source / f"{kind}.jsonl", study / f"{kind}.jsonl")
    task_type = "classification" if task == "A" else "regression"
    main_metric = "macro_f1" if task == "A" else "rmse"
    parent_sha = "sha256:" + digest(parent_file)
    desc = {"artifact_id": "official-parent", "artifact_sha256": parent_sha,
            "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                         "predict_argv": ["python3", "/app/harness.py", "predict"]},
            "files": [{"path": "checkpoint.npz", "sha256": parent_sha, "size_bytes": parent_file.stat().st_size}]}
    registration = {"task": task, "local_host_mode": mode, "request_rounds": args.rounds,
                    "official_data_hashes": {key: value["sha256"] for key, value in metadata["files"].items()},
                    "validation_kind": "authorized public only", "sdk_entry_sha": digest(ROOT/"src/zhixun/contest_next_runtime.py")}
    registration.update(seed=42, code_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                        runtime_sources={name: digest(ROOT/'src/zhixun'/name) for name in
                                         ('contest_next_runtime.py', 'a_gas_runtime.py', 'b_round_model.py', 'c_risk_calibration.py',
                                          'phase2_models.py','stage_calibration.py','c_model.py','c_round_model.py','c_shadow.py','generalization_readout.py','c_generalization_runtime.py','gas_gain_scheme.py','prediction_runtime.py')},
                        adoption_conditions='same-panel task gate, comparable host not reject, fixed Sampler agrees',
                        sampler_checkpoint_path=config['sampler_checkpoint_path'] if client is not None else 'deterministic_fixture_no_model_tokens',
                        new_annotation_rows=0)
    registration['stage_policy'] = {'C_control_risk_envelope':os.environ.get('DRIFTGUARD_C_CONTROL_RISK_ENVELOPE','0'),'C_generalization_readout':os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT','0'),'C_early_bounded': os.environ.get('DRIFTGUARD_C_EARLY_BOUNDED', '0'),
                                    'C_risk_readout': os.environ.get('DRIFTGUARD_C_RISK_READOUT', '0'),
                                    'C_head_aware': os.environ.get('DRIFTGUARD_C_HEAD_AWARE', '0'),
                                    'C_joint_refresh': os.environ.get('DRIFTGUARD_C_JOINT_REFRESH', '0'),
                                    'C_readout_end_only': os.environ.get('DRIFTGUARD_C_READOUT_END_ONLY', '0'),
                                    'C_confirmed_shadow': os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW', '0'),
                                    'A_gain_calibration': os.environ.get('DRIFTGUARD_A_GAIN_CALIBRATION', '0'),
                                    'A_grouped_gain_experimental': os.environ.get('DRIFTGUARD_A_GROUPED_GAIN','0'),
                                    'A_class_risk_veto': os.environ.get('DRIFTGUARD_A_CLASS_RISK_VETO','1'),
                                    'compact_policy_context':os.environ.get('DRIFTGUARD_COMPACT_POLICY_CONTEXT','0'),
                                    'B_failure_safety': os.environ.get('DRIFTGUARD_B_FAILURE_SAFETY', '0')}
    if os.environ.get('DRIFTGUARD_C_GENERALIZATION_READOUT') == '1':
        registration['generalization_contract']={'parent_search':'separately confirmed native trajectory in SDK-hashed state',
            'candidate':'condition-normalized residual readout, share .5 and positive-action ceiling250, legacy tree/risk at round10',
            'deployment_gate':'main improves; MAE, NASA, near risk, worst/mean physical condition and long-life RMSE nonregression; each condition within .5%; host and Sampler required',
            'offline_screen':'selected training folds0/1 plus separate engine confirmation fold2 and frozen public; no public fitting'}
    if os.environ.get('DRIFTGUARD_C_CONTROL_RISK_ENVELOPE') == '1':
        registration['control_risk_contract']={'comparison':'retain strict-parent-risk policy as ablation; change only final-round NASA reference',
            'final_reference':'same-panel original-strategy prediction from same native prefix, bounded residual and train-only risk calibration, excluding new readout',
            'gate':'main/MAE/worst conditions improve or retain vs deployed parent; NASA <= min(control,origin); near/long risks protect both parent and control',
            'tradeoff_reported':'final NASA may rise vs an early point while remaining below validated original-strategy control',
            'adoption':'must pass final four-way public gates vs confirmed phase2 and improve mean/worst trajectory proxies; no official score claim'}
    if os.environ.get('DRIFTGUARD_C_CONFIRMED_SHADOW') == '1':
        registration['shadow_policy_contract'] = {
            'search_state': 'raw CPU continuation, validated separately and saved in SDK-hashed state; never directly deployed',
            'near_risk_limit': 'first Sampler-selected bounded model on the same public panel; reset on panel revision',
            'stage_floor': 'worst and equal-weight mean condition RMSE nonincreasing; each condition within 5% of parent',
            'deployment': 'overall RMSE improves, MAE and NASA do not worsen, risk envelope passes, host receipt and fixed Sampler agree'}
    if args.image_tag:
        registration["image_id"] = subprocess.check_output(
            ["docker", "image", "inspect", "--format", "{{.Id}}", args.image_tag], encoding="utf-8",
        ).strip()
    if client is not None:
        registration["sampling_timeout_seconds"] = args.sampling_timeout
    state, state_sha = None, ""
    reports, points, history = [], [], []
    if args.resume is not None:
        reports, history, parent_file, desc, state, state_sha = resume_from(args.resume, registration, parent_file, desc)
        registration.update(resumed_from=args.resume.parent.name, resumed_at_round=len(reports) + 1)
    write_json(study / "registration.json", registration)
    for i in range(len(reports) + 1, args.rounds + 1):
        dest = stage / f"r{i:02d}"
        dest.mkdir()
        frame = {"protocol": PROTOCOL, "type": "start", "run_id": name, "dataset_key": task,
                 "round_index": i, "stage_id": f"local-fixed-public-{task}", "prompt": "Local host fixture",
                 "prompt_version": "local-rehearsal", "rounds_per_dataset": args.rounds,
                 "parent_checkpoint_sha256": desc["files"][0]["sha256"], "parent_artifact": desc,
                 "artifacts": [desc], "state_path": str(state) if state else None, "state_sha256": state_sha,
                 "task_contract": {"dataset_key": task, "task": task_type, "metric": main_metric,
                                   "metric_direction": "higher" if task == "A" else "lower",
                                   "public_projection": {"train_path": str(study / "train.jsonl"),
                                   "validation_path": str(study / "validation.jsonl"),
                                   "row_fields": ["id", "inputs", "answer"], "source_metadata": False}},
                 "model_name": args.sampler_run.parent.name if args.sampler_run else "local-gate-fixture",
                 "wall_seconds": 240, "current_validation": {}, "max_output_tokens": 160}
        host = IndustrialHost(frame, dest, validation, client, tokenizer, args.sampling_timeout)
        host.inject_timeout = args.fixture_timeout_round == i
        host.history, host.parent = history[:], desc
        start = time.perf_counter()
        if args.image_tag:
            docker_round(args.image_tag, host, study, desc, parent_file, state)
        else:
            sdk = Round.start(host, host)
            sdk.parent.root = parent_file.parent
            os.environ["CONTEST_WORK"] = str(dest / "work")
            train(sdk)
            assert sdk._finished
        assert host.record and len(host.calls) == 1 and host.state
        state, state_sha = host.state, host.state_hash
        audit = json.loads((state / f"next-round-{i:02d}.json").read_text(encoding="utf-8"))
        assert host.record["model_call_ids"] == [host.calls[0]["local_receipt_id"]]
        assert host.record["history_ids"] == [row["id"] for row in history]
        adopted = audit["select"] == "candidate"
        if adopted:
            parent_file, desc = host.candidate_dir / "checkpoint.npz", host.candidate
        audit.update(local_ack=True, confirmed_state_sha256=state_sha, sampler_call=host.calls[0], elapsed_seconds=time.perf_counter()-start,
                     selected_checkpoint_sha256=digest(parent_file), timeout_injected=host.inject_timeout)
        reports.append(audit)
        write_json(dest / "audit.json", audit)
        measured = audit["after"] if adopted else audit["before"]
        metrics = {f"selected/{key}": value for key, value in measured.items()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)}
        metrics.update({f"candidate/{main_metric}": audit["after"][main_metric], "decision/adopted": int(adopted),
                        "round/wall_seconds": audit["elapsed_seconds"], "training/adam_epochs": len(audit["losses"])})
        if 'resources' in audit:
            metrics['round/cpu_seconds'] = audit['resources']['cpu_seconds']
        if client is not None:
            for key in ("input_tokens", "output_tokens"):
                metrics[f"pytrio/{key}"] = host.calls[0][key]
            metrics["pytrio/real_call_completed"] = int(host.calls[0]["status"] == "completed")
        points.append({"step": i, "metrics": metrics})
        history.append({"id": f"round-{i}", "round_index": i, "selected_artifact_id": desc["artifact_id"]})
        print("ROUND", i, audit["select"], f"{measured[main_metric]:.6f}", audit["violations"], flush=True)
    shutil.copyfile(parent_file, stage / "checkpoint.npz")
    final, details = measurements(task, load_model(parent_file), validation)
    summary = {"status": "completed", "publish_configuration": registration, "publish_metrics": points, "rounds": reports,
               "selected_rounds": [audit["round"] for audit in reports if audit["select"] == "candidate"],
               "validation": final, "details": details, "checkpoint_sha256": digest(parent_file)}
    write_json(stage / "result.json", summary)
    print("COMPLETE", stage, final, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT / "scripts/publish_enterprise_runs.py"), str(study)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple("ABC"))
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--sampler-run", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume from an interrupted arm and publish only newly run rounds")
    parser.add_argument("--image-tag", help="Run the SDK entry in a read-only Linux Docker container")
    parser.add_argument("--sampling-timeout", type=int, choices=range(15, 241), metavar="SECONDS", default=75)
    parser.add_argument('--fixture-timeout-round', type=int, choices=range(1, 11), help='Inject a timeout in a local fixture for recovery verification')
    args = parser.parse_args()
    if args.image_tag and args.sampler_run:
        parser.error("Docker fixture runs use the local stand-in host")
    if args.fixture_timeout_round and args.sampler_run:
        parser.error('Timeout injection is restricted to fixtures')
    try:
        run(args)
    except BaseException as exc:
        if getattr(args, '_study', None) is not None:
            from record_sdk_interruption import preserve_interruption
            preserve_interruption(args._study, type(exc).__name__)
        raise


if __name__ == "__main__":
    main()
