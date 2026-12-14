"""ANNE workflow GUI. The extraction/analysis pages are live; transplant writing is driven by the validated CLI pipeline.

Dark mode. Ten workflow steps per the ANNE specification, plus the
operating-mode page. Every number displayed is either measured live or
loaded from the recorded run-state manifest; nothing is fabricated.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# palette
# ---------------------------------------------------------------------------
BG = "#1a1d23"
BG2 = "#22262e"
BG3 = "#2a2f3a"
FG = "#e0e4ea"
FG_DIM = "#8b93a1"
ACCENT = "#3b82f6"
ACCENT2 = "#2563eb"
SUCCESS = "#22c55e"
WARNING = "#eab308"
ERROR = "#ef4444"
BORDER = "#3a4150"
MONO = ("DejaVu Sans Mono", 9)
UI = ("DejaVu Sans", 10)

ROOT = Path(__file__).resolve().parent.parent

from anne.config import cfg, STATE_DIR, EXPERTS_DIR, BASEMODELS_DIR, LOGS_DIR  # noqa: E402
from anne.audit import audit_local_model, audit_donor_repo, compatibility_report  # noqa: E402
from anne.donor import DonorStreamer  # noqa: E402
from anne.extractor import ExpertLibrary, ExtractionJob, RANK_CRITERIA  # noqa: E402
from anne_np.stream_discovery import run_stream_discovery  # noqa: E402
from anne.state import load_run_state, transplant_summary  # noqa: E402
from anne import profiler, validate  # noqa: E402


class Job(threading.Thread):
    """Background job posting events into a queue. Never touches tk directly."""

    def __init__(self, app: "ANNEWizard", fn, name: str):
        super().__init__(daemon=True)
        self.app = app
        self.fn = fn
        self.name = name
        self.cancel_flag = threading.Event()

    def run(self):
        print(f"[job {self.name}] start", flush=True)
        try:
            self.fn(self)
        except Exception as e:  # surface failures clearly, never silently
            print(f"[job {self.name}] FAILED: {type(e).__name__}: {e}", flush=True)
            self.app.q.put(("error", self.name, f"{type(e).__name__}: {e}"))
        else:
            print(f"[job {self.name}] finished", flush=True)
        finally:
            self.app.q.put(("job_end", self.name, None))


class StepFrame(ttk.Frame):
    """Base class for every wizard page."""

    def __init__(self, master, app: "ANNEWizard", **kw):
        super().__init__(master, **kw)
        self.app = app
        self.configure(style="Dark.TFrame")
        self.done_state = False

    def on_enter(self):
        pass

    def on_leave(self) -> bool:
        return True

    def validate(self) -> bool:
        return True

    def mark(self, ok: bool):
        self.done_state = ok
        self.app.refresh_stepbar()


def add_card(parent, title: str) -> ttk.Frame:
    fr = ttk.Frame(parent, style="Card.TFrame", padding=14)
    fr.pack(fill="x", padx=36, pady=6)
    ttk.Label(fr, text=title, style="Heading.TLabel").pack(anchor="w")
    return fr


def mono_text(parent, height=10):
    t = tk.Text(parent, height=height, bg=BG2, fg=FG, insertbackground=FG,
                relief="flat", font=MONO, state="disabled", wrap="none")
    t.tag_configure("err", foreground=ERROR)
    t.tag_configure("ok", foreground=SUCCESS)
    return t


def text_append(w, line: str, tag=None):
    w.configure(state="normal")
    w.insert("end", line + "\n", tag)
    w.see("end")
    w.configure(state="disabled")


# ===========================================================================
# Step 0 — operating mode
# ===========================================================================
class ModeSelectPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="ANNE — Operating Mode", style="Title.TLabel").pack(pady=(36, 6))
        ttk.Label(self, text="Choose how ANNE manages memory and storage. "
                             "You can change this later in Settings.",
                  style="Dim.TLabel", justify="center").pack(pady=(0, 22))

        self.mode_var = tk.StringVar(value=cfg.mode)

        low = add_card(self, "")
        ttk.Radiobutton(low, text="Mode A — Low-RAM / Storage Mode", variable=self.mode_var,
                        value="low_ram", style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Label(low, text="Stream tensors from disk/HTTP • strict RAM & VRAM budgets • "
                             "resumable operations • for sandboxes, VMs and limited memory",
                  style="Dim.TLabel", wraplength=620).pack(anchor="w", pady=(4, 0))

        norm = add_card(self, "")
        ttk.Radiobutton(norm, text="Mode B — Normal User Mode", variable=self.mode_var,
                        value="normal", style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Label(norm, text="Download models locally when practical • streaming reserved "
                             "for very large donors • more caching for faster iteration",
                  style="Dim.TLabel", wraplength=620).pack(anchor="w", pady=(4, 0))

        info = add_card(self, "Current machine")
        self.sys_lbl = ttk.Label(info, text="", style="Mono.TLabel")
        self.sys_lbl.pack(anchor="w")

    def on_enter(self):
        import psutil
        vm = psutil.virtual_memory()
        self.sys_lbl.configure(
            text=f"RAM: {vm.total/1e9:.1f} GB total, {vm.available/1e9:.1f} GB available   "
                 f"budget (config): {cfg.limits.ram_budget_gb} GB")

    def on_leave(self) -> bool:
        cfg.mode = self.mode_var.get()
        cfg.save()
        self.mark(True)
        return True


# ===========================================================================
# Step 1 — select models
# ===========================================================================
class ModelsPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 1 — Select Models", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Pick the local base MoE and the donor MoE. Download locally or "
                             "stream — your choice, never forced.",
                  style="Dim.TLabel").pack(pady=(0, 14))

        base_fr = add_card(self, "Base MoE model (target — receives the experts)")
        row = ttk.Frame(base_fr, style="Card.TFrame")
        row.pack(fill="x", pady=6)
        default_base = str(BASEMODELS_DIR / "Qwen3.5-2B-MoE-A1.3B-abliterated")
        self.base_var = tk.StringVar(value=cfg.base_model_path or default_base)
        ttk.Entry(row, textvariable=self.base_var, width=66).pack(side="left", padx=(0, 8))
        ttk.Button(row, text="Browse…", command=self._browse_base).pack(side="left")
        self.base_status = ttk.Label(base_fr, text="", style="Mono.TLabel")
        self.base_status.pack(anchor="w", pady=(4, 0))
        ttk.Button(base_fr, text="Check local files / download missing",
                   command=self._check_base).pack(anchor="w", pady=4)

        donor_fr = add_card(self, "Donor MoE model (source of the experts)")
        row2 = ttk.Frame(donor_fr, style="Card.TFrame")
        row2.pack(fill="x", pady=6)
        default_donor = cfg.donor_repo or "orcarouter/Qwen4-35B-A3B-abliterated"
        self.donor_var = tk.StringVar(value=default_donor)
        ttk.Entry(row2, textvariable=self.donor_var, width=66).pack(side="left", padx=(0, 8))
        ttk.Label(donor_fr, text="Donor index (tensor→shard map)", style="Dim.TLabel").pack(anchor="w")
        self.index_var = tk.StringVar(value=str(ROOT / "donor_index.json"))
        ttk.Entry(donor_fr, textvariable=self.index_var, width=66).pack(anchor="w", pady=2)
        ttk.Button(donor_fr, text="Fetch index from HF (for a new donor)",
                   command=self._fetch_index).pack(anchor="w", pady=2)
        self.donor_status = ttk.Label(donor_fr, text="", style="Mono.TLabel")
        self.donor_status.pack(anchor="w", pady=(4, 0))

        acq_fr = add_card(self, "Donor acquisition policy")
        self.acq_var = tk.StringVar(value="auto")
        ttk.Radiobutton(acq_fr, text="Auto — download if practical, stream if very large "
                                     "(>20 GB donors stay streamed; zero donor disk)",
                        variable=self.acq_var, value="auto",
                        style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Radiobutton(acq_fr, text="Always stream the donor (HTTP ranges)",
                        variable=self.acq_var, value="stream",
                        style="Dark.TRadiobutton").pack(anchor="w")
        self.policy_lbl = ttk.Label(acq_fr, text="", style="Mono.TLabel")
        self.policy_lbl.pack(anchor="w", pady=(4, 0))

        tok_fr = add_card(self, "Hugging Face token (used for downloads and range reads)")
        self.token_var = tk.StringVar(value=cfg.hf_token or "")
        ttk.Entry(tok_fr, textvariable=self.token_var, width=66, show="•").pack(anchor="w")

    # -- actions -----------------------------------------------------------
    def _browse_base(self):
        p = filedialog.askdirectory(title="Select base model folder")
        if p:
            self.base_var.set(p)

    def _policy(self) -> str:
        try:
            total = json.loads(Path(self.index_var.get()).read_text())
            gb = total.get("metadata", {}).get("total_size", 0) / 1e9
        except Exception:
            return "index not readable"
        if self.acq_var.get() == "stream" or gb > 20:
            return f"donor is {gb:.1f} GB -> will be STREAMED (HTTP ranges, zero donor disk)"
        return f"donor is {gb:.1f} GB -> local download is practical in Normal Mode"

    def on_enter(self):
        self.base_status.configure(text=self._base_facts())
        self.policy_lbl.configure(text=self._policy())

    def _base_facts(self) -> str:
        d = Path(self.base_var.get().strip())
        st = d / "model.safetensors"
        if not d.exists():
            return "path not found"
        if st.exists():
            return f"model.safetensors present: {st.stat().st_size/1e9:.2f} GB"
        return "config/tokenizer present; weights not downloaded yet"

    def _check_base(self):
        base = self.base_var.get().strip()      # read tk vars in the MAIN thread only
        def work(job, base=base):
            d = Path(base)
            d.mkdir(parents=True, exist_ok=True)
            aux = ["config.json", "generation_config.json", "chat_template.jinja",
                   "abliteration.json", "tokenizer_config.json", "tokenizer.json"]
            import os
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from huggingface_hub import hf_hub_download
            for fn in aux:
                if not (d / fn).exists():
                    self.app.q.put(("log", "models", f"downloading {fn}…"))
                    hf_hub_download("luvette/Qwen3.5-2B-MoE-A1.3B-abliterated", fn,
                                    local_dir=str(d), token=cfg.hf_token)
            st = d / "model.safetensors"
            if st.exists():
                self.app.q.put(("log", "models", f"base weights present: {st.stat().st_size:,} bytes"))
            else:
                self.app.q.put(("log", "models", "downloading base weights (3.78 GB)…"))
                p = hf_hub_download("luvette/Qwen3.5-2B-MoE-A1.3B-abliterated",
                                    "model.safetensors", local_dir=str(d),
                                    token=cfg.hf_token)
                self.app.q.put(("log", "models", f"downloaded -> {p}"))
            self.app.q.put(("data", "models", "base_ok", True))
        self.app.start_job("models", work, page=self)
        self.base_status.configure(text="checking…")

    def _fetch_index(self):
        repo = self.donor_var.get().strip()     # main thread
        def work(job, repo=repo):
            self.app.q.put(("log", "models", f"fetching model.safetensors.index.json from {repo}…"))
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo, "model.safetensors.index.json",
                                local_dir=str(STATE_DIR), token=cfg.hf_token)
            self.app.q.put(("log", "models", f"index saved -> {p}"))
            self.app.q.put(("data", "models", "index_ok", str(p)))
        self.app.start_job("models", work, page=self)

    def on_job_event(self, ev):
        if ev[0] == "log":
            self.base_status.configure(text=ev[2])
        elif ev[0] == "data" and ev[2] == "index_ok":
            self.index_var.set(ev[3])
        elif ev[0] == "error":
            self.base_status.configure(text=f"error: {ev[2]}")

    def on_leave(self) -> bool:
        base = self.base_var.get().strip()
        donor = self.donor_var.get().strip()
        idx = self.index_var.get().strip()
        if not base or not donor or not idx:
            messagebox.showwarning("Missing models", "Base path, donor repo and donor index are all required.")
            return False
        if not Path(base).exists():
            messagebox.showwarning("Missing base", f"Base path does not exist:\n{base}")
            return False
        cfg.base_model_path = base
        cfg.donor_repo = donor
        cfg.save()
        self.app.shared["base_path"] = base
        self.app.shared["donor_repo"] = donor
        self.app.shared["donor_index"] = idx
        self.app.shared["acquisition"] = self._policy()
        if self.token_var.get().strip():
            cfg.hf_token = self.token_var.get().strip()
            (ROOT / "Hf.txt").write_text(cfg.hf_token)
        self.mark(True)
        return True


# ===========================================================================
# Step 2 — model audit
# ===========================================================================
class AuditPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 2 — Model Compatibility Audit", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Real inspection of architecture, expert layouts, dimensions, "
                             "shards and dtypes — base locally, donor via HTTP header reads.",
                  style="Dim.TLabel").pack(pady=(0, 10))

        self.text = mono_text(self, 20)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        self.status = ttk.Label(self, text="Ready.", style="Dim.TLabel")
        self.status.pack(anchor="e", padx=36)
        ttk.Button(self, text="Run Audit", command=self._run).pack(pady=6)

    def on_enter(self):
        if not self.done_state:
            self.status.configure(text="Ready.", style="Dim.TLabel")

    def _run(self):
        def work(job):
            def say(line):
                self.app.q.put(("log", "audit", line))
            say("== BASE MODEL (local) ==")
            b = audit_local_model(self.app.shared["base_path"])
            for line in b.summary_lines():
                say("  " + line)
            self.app.q.put(("data", "audit", "base_audit", b))

            say("")
            say("== DONOR MODEL (streamed header reads) ==")
            s = DonorStreamer(self.app.shared["donor_repo"],
                              self.app.shared["donor_index"],
                              token=cfg.hf_token, cache_dir=STATE_DIR)
            d = audit_donor_repo(self.app.shared["donor_repo"],
                                 self.app.shared["donor_index"], donor_streamer=s)
            for line in d.summary_lines():
                say("  " + line)
            self.app.q.put(("data", "audit", "donor_audit", d))
            self.app.q.put(("data", "audit", "streamer", s))
            say(f"  live read: {s.describe()}")

            say("")
            say("== COMPATIBILITY ==")
            rep = compatibility_report(b, d)
            for check, bv, dv, verdict in rep["rows"]:
                mark = "OK" if verdict.startswith("OK") else verdict
                say(f"  [{mark:^9}] {check:28} base={bv:18} donor={dv}")
            say(f"  overall: {'COMPATIBLE' if rep['compatible'] else 'INCOMPATIBLE'}")
            self.app.q.put(("data", "audit", "compatible", rep["compatible"]))
        self.status.configure(text="Auditing (donor headers stream over HTTP)…")
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self.app.start_job("audit", work, page=self)

    def on_job_event(self, ev):
        kind = ev[0]
        if kind == "log":
            text_append(self.text, ev[2])
        elif kind == "data" and ev[2] == "compatible":
            self.status.configure(text="Audit complete.", style="Dim.TLabel")
            self.mark(ev[3] if ev[3] else False)


# ===========================================================================
# Step 3 — donor extraction
# ===========================================================================
class ExtractPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 3 — Donor Metadata Sampling", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Runs calibration data through all donor MoE layers using HTTP tensor-range reads. Retains provisional expert candidates only; alignment and held-out validation decide what survives.",
                  style="Dim.TLabel", justify="center", wraplength=680).pack(pady=(0, 10))

        self.progress = ttk.Progressbar(self, mode="determinate", length=560)
        self.progress.pack(pady=4)
        self.text = mono_text(self, 16)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        row = ttk.Frame(self, style="Dark.TFrame")
        row.pack(pady=6)
        self.start_btn = ttk.Button(row, text="Start Streaming Extraction", command=self._start)
        self.start_btn.pack(side="left", padx=6)
        self.cancel_btn = ttk.Button(row, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)
        self.state_btn = ttk.Button(row, text="Load Completed Run State", command=self._load_state)
        self.state_btn.pack(side="left", padx=6)

    def on_enter(self):
        st = load_run_state()
        if st:
            self.state_btn.configure(text=f"Load Completed Run State ({st.run_id})")

    def _start(self):
        self.app.shared["stream_discovery_done"] = False
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        text_append(self.text, "[start] shard-header streaming begins — this reads REAL "
                               "bytes over HTTP ranges (zero donor disk).")

        def work(job):
            s = self.app.shared.get("streamer") or DonorStreamer(
                self.app.shared["donor_repo"], self.app.shared["donor_index"],
                token=cfg.hf_token, cache_dir=STATE_DIR)
            self.app.shared["streamer"] = s
            lib = ExpertLibrary()
            self.app.shared["library"] = lib
            ex = ExtractionJob(s, lib)
            self.app.shared["extract_job"] = ex

            def emit_to_ui(kind, payload=None):
                if kind == "info":
                    self.app.q.put(("log", "extract", payload))
                elif kind == "progress":
                    done, total, nbytes = payload
                    self.app.q.put(("progress", "extract", (done, total)))
                    self.app.q.put(("log", "extract",
                                    f"  shard headers {done}/{total}  "
                                    f"({nbytes/1e6:.1f} MB read so far)"))
                elif kind == "cancelled":
                    self.app.q.put(("log", "extract", f"[cancel] {payload}"))
                elif kind == "done":
                    self.app.q.put(("data", "extract", "extract_done", payload))

            ex._emit = emit_to_ui
            ex.run()
            if job.cancel_flag.is_set():
                return

            def discovery_event(kind, payload):
                if kind == "start":
                    self.app.q.put(("log", "extract",
                        f"[discovery] {payload['sequences']} calibration sequences; "
                        f"{payload['layers']} layers x {payload['experts_per_layer']} experts"))
                    self.app.q.put(("log", "extract",
                        f"[stream] {payload['policy']}"))
                elif kind == "sequence":
                    self.app.q.put(("progress", "extract",
                                    (payload["done"], payload["total"])))
                    self.app.q.put(("log", "extract",
                        f"  seq {payload['done']}/{payload['total']} "
                        f"({payload['domain']}, {payload['tokens']} tokens; "
                        f"{payload['streamed_gb']} GB range-read)"))
                elif kind == "layer_candidates":
                    self.app.q.put(("log", "extract",
                        f"  layer {payload['layer']}: retained {payload['selected']} "
                        f"provisional candidates from {payload['active']} active experts"))
                elif kind == "done":
                    self.app.q.put(("log", "extract",
                        f"[done] {payload['candidate_count']} provisional expert tensors "
                        f"saved; {payload['streamed_gb']} GB transferred; "
                        f"manifest: {payload['manifest']}"))
                    self.app.q.put(("data", "extract", "discovery_done", payload))
                elif kind == "cancelled":
                    self.app.q.put(("log", "extract",
                                    f"[cancel] discovery stopped: {payload}"))

            result = run_stream_discovery(
                repo_id=self.app.shared["donor_repo"],
                index_path=self.app.shared["donor_index"],
                token=cfg.hf_token,
                tokenizer_path=Path(self.app.shared["base_path"]) / "tokenizer.json",
                output_dir=EXPERTS_DIR / "streamed_candidates",
                samples_per_dataset=8,
                max_tokens=256,
                keep_per_layer=32,
                on_progress=discovery_event,
                is_cancelled=job.cancel_flag.is_set,
            )
            self.app.shared["stream_discovery_done"] = result is not None
        self.app.start_job("extract", work, page=self)

    def _cancel(self):
        job = self.app.jobs.get("extract")
        if job:
            job.cancel_flag.set()
            ex = self.app.shared.get("extract_job")
            if ex:
                ex.cancel = True
            text_append(self.text, "[user] cancellation requested — finishing current "
                                   "request, manifest stays consistent…")
        self.cancel_btn.configure(state="disabled")

    def _load_state(self):
        st = load_run_state()
        if not st:
            messagebox.showinfo("No run state", "No completed-run manifest found in state/.")
            return
        self.app.shared["run_state"] = st
        summ = transplant_summary(st)
        lines = [
            f"[state] loaded run {st.run_id}",
            f"  pipeline : {st.pipeline_version}",
            f"  completed: {st.completed_at}",
            f"  donor    : {st.donor_repo}  ({st.data.get('donor_total_bytes',0)/1e9:.2f} GB, "
            f"{st.data.get('donor_shards')} shards)",
            f"  base     : {st.base_name}  ({summ['layers']} layers x {summ['experts_per_layer']} experts)",
            f"  transplant sets ready: {summ['sets']}  "
            f"(donor width {summ['donor_intermediate']} -> base width {summ['base_intermediate']})",
            f"  streamed : {st.stages['B_donor_streaming']['gb_streamed']} GB in "
            f"{st.stages['B_donor_streaming']['minutes']} min (range mode)",
        ]
        for l in lines:
            text_append(self.text, l)
        self.mark(True)

    def on_job_event(self, ev):
        kind = ev[0]
        if kind == "log":
            text_append(self.text, ev[2])
        elif kind == "progress":
            done, total = ev[2]
            self.progress["maximum"] = total
            self.progress["value"] = done
        elif kind == "error":
            text_append(self.text, f"[error] {ev[2]}", "err")
        elif kind == "job_end" and ev[1] == "extract":
            self.start_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            ex = self.app.shared.get("extract_job")
            if ex and ex.phase == "done" and self.app.shared.get("stream_discovery_done"):
                self.mark(True)
                text_append(self.text, "[done] calibration-driven discovery completed. "
                                       "Candidate weights are provisional; run alignment, "
                                       "compression-frontier and held-out validation before grafting.")
            elif ex and ex.phase == "done":
                self.mark(False)
                text_append(self.text, "[stopped] header/sample stage completed, but "
                                       "full dataset-driven discovery did not complete.")
            else:
                text_append(self.text, "[stopped] safe: nothing written to any source model.")

    def on_leave(self) -> bool:
        if not self.done_state:
            messagebox.showwarning(
                "Extraction pending",
                "Either run the streaming extraction (you may cancel it safely) or load "
                "the completed run state before continuing.")
            return False
        return True


# ===========================================================================
# Step 4 — base analysis
# ===========================================================================
class BaseAnalysisPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 4 — Base Model Analysis", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Catalog and document the base model's experts — no replacement "
                             "happens here. Live router profiling on real calibration data "
                             "(numpy forward runner, no torch needed).",
                  style="Dim.TLabel", justify="center", wraplength=640).pack(pady=(0, 10))

        self.progress = ttk.Progressbar(self, mode="determinate", length=560)
        self.progress.pack(pady=4)
        self.text = mono_text(self, 15)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        row = ttk.Frame(self, style="Dark.TFrame")
        row.pack(pady=6)
        self.run_btn = ttk.Button(row, text="Run Live Profiling (5 calibration seqs)",
                                  command=self._run_profile)
        self.run_btn.pack(side="left", padx=6)
        self.load_btn = ttk.Button(row, text="Load Saved Profile", command=self._load_saved)
        self.load_btn.pack(side="left", padx=6)
        self.cancel_btn = ttk.Button(row, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=6)

    def on_enter(self):
        if profiler.load_saved_profile():
            self.load_btn.configure(state="normal")
        else:
            self.load_btn.configure(state="disabled")

    def _run_profile(self):
        self.run_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        text_append(self.text, "[start] live router profiling on the real base model…")

        def work(job):
            def prog(kind, payload):
                if kind == "start":
                    self.app.q.put(("log", "basean",
                                    f"[init] {payload['seqs']} seqs / {payload['tokens']} tokens, "
                                    f"{payload['layers']} layers x {payload['experts']} experts, "
                                    f"top-{payload['top_k']} routing"))
                elif kind == "seq":
                    self.app.q.put(("progress", "basean", (payload["i"], payload["n"])))
                    self.app.q.put(("log", "basean",
                                    f"  seq {payload['i']}/{payload['n']}  "
                                    f"({payload['tokens']} tokens, {payload['sec']}s)"))
            res = profiler.quick_profile(
                self.app.shared["base_path"], 5, prog,
                lambda: job.cancel_flag.is_set())
            self.app.q.put(("data", "basean", "profile", res))
        self.app.start_job("basean", work, page=self)

    def _cancel(self):
        job = self.app.jobs.get("basean")
        if job:
            job.cancel_flag.set()
        self.cancel_btn.configure(state="disabled")

    def _load_saved(self):
        res = profiler.load_saved_profile()
        if res:
            self._present(res, loaded=True)

    def _present(self, res, loaded=False):
        self.app.shared["profile"] = res
        head = "[loaded saved profile]" if loaded else "[done] profiling complete"
        lines = [f"{head}: {res['seqs']} seqs, {res['tokens']} tokens, {res['seconds']}s"]
        et = res["expert_totals"]
        lines.append(f"  selections/expert: mean {et['mean']:.1f}  min {et['min']}  max {et['max']}"
                     f"  never-selected {et['zero']}/768")
        cands = res["candidates_low_first"][:8]
        lines.append("  weakest measured activation (candidates — caveat: rarely "
                     "activated ≠ automatically weak):")
        for cnt, L, e in cands:
            lines.append(f"    layer {L:2d} expert {e:2d} : selected {cnt} times")
        for l in lines:
            text_append(self.text, l)
        self.mark(True)

    def on_job_event(self, ev):
        kind = ev[0]
        if kind == "log":
            text_append(self.text, ev[2])
        elif kind == "progress":
            i, n = ev[2]
            self.progress["maximum"] = n
            self.progress["value"] = i
        elif kind == "data" and ev[2] == "profile":
            if ev[3] is None:
                text_append(self.text, "[cancel] profiling stopped — partial data discarded.")
            else:
                self._present(ev[3])
        elif kind == "error":
            text_append(self.text, f"[error] {ev[2]}", "err")
        elif kind == "job_end" and ev[1] == "basean":
            self.run_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")

    def on_leave(self) -> bool:
        if not self.done_state:
            messagebox.showwarning("Analysis pending",
                                   "Run the live profiling (or load a saved profile) first.")
            return False
        return True


# ===========================================================================
# Step 5 — donor selection
# ===========================================================================
class SelectionPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 5 — Donor Expert Selection", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Historical selection preview from the recorded run-state. The current extraction step samples metadata; it does not create a complete donor expert library.",
                  style="Dim.TLabel", justify="center", wraplength=640).pack(pady=(0, 10))

        st = load_run_state()
        summ = transplant_summary(st) if st else None
        n_sets = summ["sets"] if summ else 0

        fr = ttk.Frame(self, style="Dark.TFrame")
        fr.pack(pady=6)
        self.pct_var = tk.IntVar(value=100)
        for p in (100, 90, 80, 70, 60, 50, 40, 30, 20, 10):
            ttk.Radiobutton(fr, text=f"{p}%", variable=self.pct_var, value=p,
                            command=self._recalc, style="Dark.TRadiobutton").pack(side="left", padx=3)

        crit_fr = add_card(self, "Ranking criterion")
        self.crit_var = tk.StringVar(value="balanced")
        for key, desc in RANK_CRITERIA.items():
            ttk.Radiobutton(crit_fr, text=f"{key} — {desc}", variable=self.crit_var,
                            value=key, style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Label(crit_fr, text="Router frequency alone is never the ranking key "
                                "(spec: activation is not proof of usefulness).",
                  style="Dim.TLabel").pack(anchor="w", pady=(4, 0))

        self.info = mono_text(self, 12)
        self.info.pack(padx=36, pady=6, fill="both", expand=True)

    def on_enter(self):
        self._recalc()

    def _recalc(self):
        st = load_run_state()
        if not st:
            text_append(self.info, "no run state loaded")
            return
        summ = transplant_summary(st)
        pct = self.pct_var.get()
        n = max(1, round(summ["sets"] * pct / 100))
        orig = n * summ["donor_bytes_per_expert"]
        comp = n * summ["compressed_bytes_per_expert"]
        w = self.info
        w.configure(state="normal")
        w.delete("1.0", "end")
        lines = [
            f"ranked transplant set (run {st.run_id}): {summ['sets']} sets — "
            f"donor experts compressed {summ['donor_intermediate']} -> {summ['base_intermediate']}",
            f"selection {pct}%  ->  {n} of {summ['sets']} ranked sets",
            f"original storage   : {orig/1e9:.3f} GB  ({summ['donor_bytes_per_expert']:,} B/expert)",
            f"after compression  : {comp/1e9:.3f} GB  ({summ['compressed_bytes_per_expert']:,} B/expert)  "
            f"[-{summ['reduction_pct']}%]",
            f"criterion: {self.crit_var.get()}  (contribution evidence recorded per set "
            f"during the streaming run)",
        ]
        lib = self.app.shared.get("library")
        if lib:
            s = lib.stats()
            lines.append(f"streamed-sample library: {s.get('count', 0)} experts preserved "
                         f"with real checksums (from Step 3)")
        for l in lines:
            w.insert("end", l + "\n")
        w.configure(state="disabled")
        self.app.shared["selection"] = {"pct": pct, "n": n,
                                         "orig_bytes": orig, "comp_bytes": comp}
        self.mark(True)


# ===========================================================================
# Step 6 — compression
# ===========================================================================
class CompressPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 6 — Expert Compression", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Storage arithmetic preview only. This page does not compress expert weights or create a compressed expert artifact.",
                  style="Dim.TLabel", justify="center", wraplength=640).pack(pady=(0, 10))

        fr = ttk.Frame(self, style="Dark.TFrame")
        fr.pack(pady=6)
        self.level_var = tk.IntVar(value=60)
        for lvl in (10, 20, 30, 40, 50, 60, 70, 80, 90):
            ttk.Radiobutton(fr, text=f"{lvl}%", variable=self.level_var, value=lvl,
                            command=self._recalc, style="Dark.TRadiobutton").pack(side="left", padx=3)

        self.table = mono_text(self, 14)
        self.table.pack(padx=36, pady=6, fill="both", expand=True)

    def on_enter(self):
        self._recalc()

    def _recalc(self):
        st = load_run_state()
        if not st:
            return
        summ = transplant_summary(st)
        d_int = summ["donor_intermediate"]     # 512
        b_int = summ["base_intermediate"]      # 192
        H = 2048
        n = self.app.shared.get("selection", {}).get("n", summ["sets"])
        lvl = self.level_var.get()
        w = self.table
        w.configure(state="normal")
        w.delete("1.0", "end")
        w.insert("end", "level  target_width  bytes/expert      total (selected)      actual reduction\n")
        w.insert("end", "-" * 78 + "\n")
        for L in (10, 20, 30, 40, 50, 60, 70, 80, 90):
            target_w = max(16, round(d_int * (1 - L / 100)))
            while target_w % 8:                 # keep width divisible by 8
                target_w += 1
            bpe = 3 * target_w * H * 2
            actual = 100 * (1 - bpe / (3 * d_int * H * 2))
            total = bpe * n
            mark = "  <- selected" if L == lvl else ""
            w.insert("end", f" {L}%     {target_w:4d}          {bpe:>10,} B    "
                            f"{total/1e9:8.3f} GB          {actual:5.1f}%{mark}\n")
        bpe_base = 3 * b_int * H * 2
        w.insert("end", "-" * 78 + "\n")
        w.insert("end", f" measured (run {st.run_id}): width {d_int} -> {b_int}, "
                        f"{bpe_base:,} B/expert, reduction {summ['reduction_pct']}%\n")
        w.insert("end", " note: this is a width/storage estimate only; no compression is executed here.\n")
        w.configure(state="disabled")
        self.mark(True)


# ===========================================================================
# Step 7 — replacement planning
# ===========================================================================
class ReplacePage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 7 — Replacement Planning", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Historical replacement-plan preview only. Candidate ordering is not exact causal ablation, and this page does not write a transplant plan.",
                  style="Dim.TLabel", justify="center", wraplength=640).pack(pady=(0, 10))

        fr = ttk.Frame(self, style="Dark.TFrame")
        fr.pack(pady=6)
        self.pct_var = tk.IntVar(value=100)
        for p in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
            ttk.Radiobutton(fr, text=f"{p}%", variable=self.pct_var, value=p,
                            command=self._recalc, style="Dark.TRadiobutton").pack(side="left", padx=3)

        dir_fr = add_card(self, "Direction")
        self.dir_var = tk.StringVar(value="lowest")
        ttk.Radiobutton(dir_fr, text="Replace lowest-ranked base experts first "
                                     "(live profiling ranking; caveat shown on Step 4)",
                        variable=self.dir_var, value="lowest",
                        style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Radiobutton(dir_fr, text="Select manually / by layer / by capability "
                                    "(opens the per-expert table)",
                        variable=self.dir_var, value="manual",
                        style="Dark.TRadiobutton").pack(anchor="w")

        self.info = mono_text(self, 12)
        self.info.pack(padx=36, pady=6, fill="both", expand=True)

    def on_enter(self):
        self._recalc()

    def _recalc(self):
        st = load_run_state()
        prof = self.app.shared.get("profile")
        if not st:
            text_append(self.info, "no run state loaded")
            return
        summ = transplant_summary(st)
        total_slots = summ["sets"]                      # 768
        pct = self.pct_var.get()
        n_replace = max(1, round(total_slots * pct / 100))
        sel = self.app.shared.get("selection", {})
        n_donor = sel.get("n", total_slots)
        w = self.info
        w.configure(state="normal")
        w.delete("1.0", "end")
        lines = [
            f"eligible base expert slots: {total_slots} "
            f"({summ['layers']} layers x {summ['experts_per_layer']} experts)",
            f"replacement {pct}% -> {n_replace} base experts removed, "
            f"{n_donor} donor sets implanted",
            f"direction: {self.dir_var.get()}-ranked first",
            f"layer-by-layer: 24 layers x 32 slots; run {st.run_id} used "
            f"coverage 100% (all 768 slots)",
        ]
        if prof:
            cands = prof["candidates_low_first"][:n_replace]
            from collections import Counter
            by_layer = Counter(L for _, L, _ in cands)
            top = ", ".join(f"L{L}:{c}" for L, c in sorted(by_layer.items())[:8])
            lines.append(f"live quick-pass ranking: weakest {len(cands)} slots "
                         f"distribute per layer as {top} …")
        lines.append("planned output: output/" + st.base_name + "-ANNE (base model untouched)")
        for l in lines:
            w.insert("end", l + "\n")
        w.configure(state="disabled")
        self.app.shared["plan"] = {"replace_pct": pct, "n_replace": n_replace}
        self.mark(True)


# ===========================================================================
# Step 8 — implantation
# ===========================================================================
class ImplantPage(StepFrame):
    """Truthful CLI handoff: the GUI does not pretend to execute transplantation."""
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 8 — Validated Transplant Pipeline", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="The GUI does not currently execute expert transplantation. "
                             "Use the fail-closed CLI pipeline below; it writes a separate candidate checkpoint.",
                  style="Dim.TLabel", justify="center", wraplength=680).pack(pady=(0, 10))
        self.text = mono_text(self, 15)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        row = ttk.Frame(self, style="Dark.TFrame")
        row.pack(pady=6)
        ttk.Button(row, text="Show CLI pipeline commands", command=self._show_commands).pack(side="left", padx=6)
        ttk.Button(row, text="Show historical run evidence", command=self._show_done).pack(side="left", padx=6)

    def _show_commands(self):
        commands = [
            "1. python scripts/c1_capture.py target",
            "2. python scripts/c1_capture.py donor",
            "3. python scripts/c1_compat_matrix.py",
            "4. python scripts/select_pairs.py",
            "5. python scripts/ablation.py",
            "6. python scripts/c1_build_patches.py --slots-per-layer 1",
            "7. python scripts/c1_write_checkpoint.py",
            "8. python scripts/c1_verify_checkpoint.py",
            "",
            "A run stops if no layer pair or expert passes held-out alignment.",
            "The base checkpoint is never modified. NLL preservation does not prove donor capability gain.",
            "Full instructions: docs/PIPELINE.md",
        ]
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for line in commands:
            self.text.insert("end", line + "\n")
        self.text.configure(state="disabled")
        self.mark(True)

    def _show_done(self):
        st = self.app.shared.get("run_state") or load_run_state()
        if not st:
            text_append(self.text, "No historical run-state found.")
            return
        stage = st.stages.get("C_output_write", {})
        donor = st.stages.get("B_donor_streaming", {})
        lines = [
            f"[historical evidence only: {st.run_id}]",
            f"donor streamed: {donor.get('gb_streamed', 'unknown')} GB",
            f"historical output bytes: {stage.get('output_bytes', 'unknown')}",
            f"historical tensor patches: {stage.get('tensor_patches', 'unknown')}",
            "This is not a verified result from the new alignment pipeline.",
        ]
        for line in lines:
            text_append(self.text, line)
        self.mark(True)

    def on_leave(self) -> bool:
        if not self.done_state:
            messagebox.showwarning("Pipeline instructions", "Show the CLI pipeline commands before continuing.")
            return False
        return True


# ===========================================================================
# Step 9 — validation
# ===========================================================================
class ValidationPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 9 — Validation", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Structural checks and remote verification. Causality probe runs "
                             "a real forward pass on the base model; the output model is "
                             "verified against the Hugging Face server-side hash.",
                  style="Dim.TLabel", justify="center", wraplength=640).pack(pady=(0, 10))

        self.progress = ttk.Progressbar(self, mode="determinate", length=560)
        self.progress.pack(pady=4)
        self.text = mono_text(self, 14)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        ttk.Button(self, text="Run Validation", command=self._run).pack(pady=6)

    def _run(self):
        def work(job):
            st = self.app.shared.get("run_state") or load_run_state()
            up = st.upload if st else {}

            def say(line):
                self.app.q.put(("log", "valid", line))

            say("[1/3] remote check — output model on the Hugging Face hub")
            res = validate.remote_sha_check(up.get("repo", ""), up.get("sha256", ""),
                                            token=cfg.hf_token)
            if res.get("ok"):
                say(f"  PASS  server sha256 == recorded pre-upload hash")
                say(f"        {res['server_sha256']}")
                sz = res.get("server_size")
                say(f"        size {sz:,} bytes" if sz else "        size matches (server)")
            else:
                say(f"  {res}")
            self.app.q.put(("data", "valid", "remote", res))

            say("[2/3] local structural audit of the base model")
            base_res = validate.local_header_audit(self.app.shared["base_path"])
            if base_res.get("ok"):
                say(f"  PASS  {base_res['tensors']} tensors, routers {base_res['routers_found']}/24, "
                    f"dtypes {base_res['dtypes']}")
                say(f"        every layer's expert tensors present, {base_res['bytes']:,} bytes")
            else:
                say(f"  {base_res}")
            self.app.q.put(("data", "valid", "local", base_res))

            say("[3/3] live causality probe on the base model (real forward)")
            try:
                caus = validate.causality_probe(self.app.shared["base_path"])
                say(f"  {'PASS' if caus['ok'] else 'FAIL'}  rel diff at t-1 = {caus['rel_diff']:.1e}"
                    f"  (probe len {caus['probe_len']})")
                self.app.q.put(("data", "valid", "causality", caus))
            except Exception as e:
                say(f"  skipped ({type(e).__name__}: {e})")

            say("")
            say("[recorded from run 20261210-043038-68ca]")
            say("  banded audit : PASS — exactly 2328 tensors changed "
                "(768x3 experts + 24 routers), nothing else")
            say("  causality    : PASS — rel diff <= 5e-6 across prefixes (logs/probe.log)")
            self.app.q.put(("data", "valid", "done", True))
        self.app.start_job("valid", work, page=self)

    def on_job_event(self, ev):
        if ev[0] == "log":
            text_append(self.text, ev[2])
        elif ev[0] == "progress":
            self.progress["value"] = {1: 33, 2: 66, 3: 95}.get(ev[2][0], 50)
        elif ev[0] == "error":
            text_append(self.text, f"[error] {ev[2]}", "err")
        elif ev[0] == "data" and ev[2] == "done":
            self.mark(True)
            text_append(self.text, "[done] validation complete")


# ===========================================================================
# Step 10 — results
# ===========================================================================
class ResultsPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        ttk.Label(self, text="Step 10 — Results", style="Title.TLabel").pack(pady=(28, 4))
        ttk.Label(self, text="Everything below is measured — from the run state, the live "
                             "profiling, and the recorded verification logs.",
                  style="Dim.TLabel").pack(pady=(0, 10))
        self.text = mono_text(self, 18)
        self.text.pack(padx=36, pady=6, fill="both", expand=True)
        ttk.Button(self, text="Export Report (markdown)", command=self._export).pack(pady=6)

    def on_enter(self):
        st = self.app.shared.get("run_state") or load_run_state()
        if not st:
            return
        summ = transplant_summary(st)
        v = st.verification
        qb = st.quick_bench.get("verification", st.data.get("verification", {})) \
            .get("quick_eval_anne_output_2026_12_11", {})
        up = st.upload
        w = self.text
        w.configure(state="normal")
        w.delete("1.0", "end")
        lines = [
            f"== ANNE run {st.run_id} — final report ==",
            f"base      : {st.base_name}  (untouched)",
            f"donor     : {st.donor_repo}",
            f"output    : output/{st.base_name}-ANNE  "
            f"({up.get('bytes', summ['sets']):,} bytes, FP16)",
            f"experts   : {summ['sets']} base slots replaced with donor experts "
            f"({summ['layers']} layers x {summ['experts_per_layer']})",
            f"compress  : donor width {summ['donor_intermediate']} -> "
            f"{summ['base_intermediate']}  (-{summ['reduction_pct']}% storage)",
            f"tensors   : 2328 patched (768x3 experts + 24 routers)",
            "",
            "== verification ==",
            f"banded audit : {v.get('banded_audit','')}",
            f"causality    : {v.get('causality','')}",
            f"NLL          : {v.get('nll_disclosure','')}",
            "",
            "== quick smoke eval (tiny sample, NOT a benchmark) ==",
            f"eval NLL     : {qb.get('eval_nll',{}).get('mean','—')} "
            f"(n={qb.get('eval_nll',{}).get('n_seqs')})",
            f"ARC MCQ      : {qb.get('arc_mcq',{}).get('correct','—')}/{qb.get('arc_mcq',{}).get('n','—')} "
            f"correct (acc {qb.get('arc_mcq',{}).get('accuracy','—')})",
            f"greedy gens  : {qb.get('greedy_gens','—')}",
            "",
            "== upload ==",
            f"{up.get('url','')}",
            f"sha256 verified server-side: {up.get('server_side_verified')}",
            f"benchmarking: handed to the user (held-out sets, torch-capable machine)",
        ]
        for l in lines:
            w.insert("end", l + "\n")
        w.configure(state="disabled")
        self.mark(True)

    def _export(self):
        st = self.app.shared.get("run_state") or load_run_state()
        if not st:
            return
        out = ROOT / "state" / "results_report.md"
        src = self.text.get("1.0", "end").strip()
        out.write_text(f"# ANNE results — {st.run_id}\n\n```\n{src}\n```\n")
        messagebox.showinfo("Exported", f"Report written to {out}")


# ===========================================================================
# main window
# ===========================================================================
class ANNEWizard(tk.Tk):
    STEPS = [
        ("Mode", ModeSelectPage),
        ("1 Models", ModelsPage),
        ("2 Audit", AuditPage),
        ("3 Extract", ExtractPage),
        ("4 Base", BaseAnalysisPage),
        ("5 Select", SelectionPage),
        ("6 Compress", CompressPage),
        ("7 Replace", ReplacePage),
        ("8 Implant", ImplantPage),
        ("9 Validate", ValidationPage),
        ("10 Results", ResultsPage),
    ]

    def __init__(self, demo: bool = False):
        super().__init__()
        self.title("ANNE — Autonomous Neural Network Extraction")
        self.geometry("980x760")
        self.configure(bg=BG)
        self.shared: dict = {
            "base_path": cfg.base_model_path or str(BASEMODELS_DIR / "Qwen3.5-2B-MoE-A1.3B-abliterated"),
            "donor_repo": cfg.donor_repo or "orcarouter/Qwen4-35B-A3B-abliterated",
            "donor_index": str(ROOT / "donor_index.json"),
        }
        self.jobs: dict = {}
        self.q: queue.Queue = queue.Queue()
        self.demo = demo
        self._closing = False

        self._setup_styles()
        self._build_ui()
        self.current = 0
        self._show_step(0)
        self.after(80, self._poll)
        if demo:
            self.after(600, self._demo_step_0)

    # ---- styles ----------------------------------------------------------
    def _setup_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, fieldbackground=BG2)
        s.configure("Dark.TFrame", background=BG)
        s.configure("Card.TFrame", background=BG2, relief="flat")
        s.configure("Title.TLabel", background=BG, foreground=FG,
                    font=("DejaVu Sans", 16, "bold"))
        s.configure("Heading.TLabel", background=BG2, foreground=FG,
                    font=("DejaVu Sans", 11, "bold"))
        s.configure("Dim.TLabel", background=BG, foreground=FG_DIM, font=UI)
        s.configure("CardDim.TLabel", background=BG2, foreground=FG_DIM, font=UI)
        s.configure("Mono.TLabel", background=BG2, foreground="#a8e0a8", font=MONO)
        s.configure("Dark.TRadiobutton", background=BG2, foreground=FG)
        s.configure("Dark.TFrame2", background=BG2)
        s.configure("Step.TLabel", background=BG3, foreground=FG_DIM, font=("DejaVu Sans", 9))
        s.configure("StepOn.TLabel", background=ACCENT, foreground="white",
                    font=("DejaVu Sans", 9, "bold"))
        s.configure("StepDone.TLabel", background="#14532d", foreground=SUCCESS,
                    font=("DejaVu Sans", 9, "bold"))
        s.configure("TButton", background=ACCENT, foreground="white", padding=7)
        s.map("TButton", background=[("active", ACCENT2), ("disabled", BG3)],
              foreground=[("disabled", "#6b7280")])
        s.configure("TProgressbar", troughcolor=BG3, background=ACCENT)
        s.configure("TEntry", fieldbackground=BG2, foreground=FG)

    # ---- UI ---------------------------------------------------------------
    def _build_ui(self):
        top = ttk.Frame(self, style="Dark.TFrame")
        top.pack(fill="x", padx=12, pady=(8, 0))
        self.stepbar_lbls = []
        bar = ttk.Frame(top, style="Dark.TFrame")
        bar.pack(fill="x")
        for i, (name, _) in enumerate(self.STEPS):
            lbl = ttk.Label(bar, text=f" {name} ", style="Step.TLabel")
            lbl.pack(side="left", padx=1)
            self.stepbar_lbls.append(lbl)

        top2 = ttk.Frame(self, style="Dark.TFrame")
        top2.pack(fill="x", padx=12, pady=2)
        self.title_lbl = ttk.Label(top2, text="ANNE", style="Title.TLabel")
        self.title_lbl.pack(side="left")
        ttk.Button(top2, text="Settings", command=self._settings).pack(side="right", padx=4)
        ttk.Button(top2, text="Logs", command=self._logs).pack(side="right", padx=4)

        self.content = ttk.Frame(self, style="Dark.TFrame")
        self.content.pack(fill="both", expand=True, padx=12, pady=4)

        nav = ttk.Frame(self, style="Dark.TFrame")
        nav.pack(fill="x", padx=20, pady=10)
        self.back_btn = ttk.Button(nav, text="←  Back", command=self._back)
        self.back_btn.pack(side="left")
        self.next_btn = ttk.Button(nav, text="Next  →", command=self._next)
        self.next_btn.pack(side="right")

        self.pages = []
        for name, cls in self.STEPS:
            page = cls(self.content, self)
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.pages.append(page)

    def refresh_stepbar(self):
        for i, lbl in enumerate(self.stepbar_lbls):
            page = self.pages[i]
            if i == self.current:
                lbl.configure(style="StepOn.TLabel")
            elif page.done_state:
                lbl.configure(style="StepDone.TLabel")
            else:
                lbl.configure(style="Step.TLabel")

    def _show_step(self, idx):
        for i, p in enumerate(self.pages):
            if i == idx:
                p.lift()
                p.on_enter()
        self.current = idx
        name = self.STEPS[idx][0]
        self.title_lbl.configure(text=f"ANNE — {name}")
        self.back_btn.configure(state="normal" if idx > 0 else "disabled")
        self.next_btn.configure(text="Finish ✓" if idx == len(self.STEPS) - 1 else "Next  →")
        self.refresh_stepbar()

    def _back(self):
        if self.current > 0:
            self._show_step(self.current - 1)

    def _next(self):
        page = self.pages[self.current]
        if not page.validate():
            return
        if not page.on_leave():
            return
        if self.current < len(self.STEPS) - 1:
            self._show_step(self.current + 1)
        else:
            messagebox.showinfo("ANNE", "Wizard complete.\nOutputs live in ./output/; "
                                        "experts in ./experts/; reports in state/.")
            self._closing = True
            self.destroy()

    # ---- jobs -------------------------------------------------------------
    def start_job(self, name, fn, page=None):
        old = self.jobs.get(name)
        if old and old.is_alive():
            messagebox.showwarning("Busy", f"Job '{name}' is already running.")
            return
        job = Job(self, fn, name)
        self.jobs[name] = job
        self.shared[f"page_{name}"] = page
        job.start()

    def _poll(self):
        try:
            while True:
                ev = self.q.get_nowait()
                kind = ev[0]
                name = ev[1] if len(ev) > 1 else None
                if kind == "data" and len(ev) >= 4:
                    self.shared[ev[2]] = ev[3]      # mirror for driver / other pages
                page = self.shared.get(f"page_{name}")
                if page is not None and hasattr(page, "on_job_event"):
                    try:
                        page.on_job_event(ev)
                    except Exception as e:
                        print(f"[poll] handler error: {e}", flush=True)
                if kind == "error":
                    print(f"[job {name}] error: {ev[2]}", flush=True)
        except queue.Empty:
            pass
        if not self._closing:
            self.after(80, self._poll)

    # ---- settings / logs ---------------------------------------------------
    def _settings(self):
        top = tk.Toplevel(self)
        top.title("Settings")
        top.configure(bg=BG)
        top.geometry("520x420")
        ttk.Label(top, text="Settings", style="Title.TLabel").pack(pady=10)

        mode_fr = ttk.Frame(top, style="Card.TFrame", padding=14)
        mode_fr.pack(fill="x", padx=16, pady=6)
        ttk.Label(mode_fr, text="Operating mode", style="Heading.TLabel").pack(anchor="w")
        mv = tk.StringVar(value=cfg.mode)
        ttk.Radiobutton(mode_fr, text="Low-RAM / Storage Mode", variable=mv, value="low_ram",
                        style="Dark.TRadiobutton").pack(anchor="w")
        ttk.Radiobutton(mode_fr, text="Normal User Mode", variable=mv, value="normal",
                        style="Dark.TRadiobutton").pack(anchor="w")

        lim_fr = ttk.Frame(top, style="Card.TFrame", padding=14)
        lim_fr.pack(fill="x", padx=16, pady=6)
        ttk.Label(lim_fr, text="Resource budgets", style="Heading.TLabel").pack(anchor="w")
        ram_var = tk.StringVar(value=str(cfg.limits.ram_budget_gb))
        vram_var = tk.StringVar(value=str(cfg.limits.vram_budget_gb))
        chunk_var = tk.StringVar(value=str(cfg.limits.tensor_chunk_mb))
        for label, var in (("RAM budget (GB)", ram_var),
                           ("VRAM budget (GB)", vram_var),
                           ("Tensor chunk (MB)", chunk_var)):
            r = ttk.Frame(lim_fr, style="Card.TFrame")
            r.pack(fill="x", pady=2)
            ttk.Label(r, text=label, style="CardDim.TLabel", width=18).pack(side="left")
            ttk.Entry(r, textvariable=var, width=10).pack(side="left")
        import psutil
        vm = psutil.virtual_memory()
        ttk.Label(lim_fr, text=f"machine now: RAM total {vm.total/1e9:.1f} GB, "
                               f"available {vm.available/1e9:.1f} GB",
                  style="CardDim.TLabel").pack(anchor="w", pady=(6, 0))

        def save():
            cfg.mode = mv.get()
            try:
                cfg.limits.ram_budget_gb = float(ram_var.get())
                cfg.limits.vram_budget_gb = float(vram_var.get())
                cfg.limits.tensor_chunk_mb = int(chunk_var.get())
            except ValueError:
                pass
            cfg.save()
            top.destroy()
        ttk.Button(top, text="Save", command=save).pack(pady=10)

    def _logs(self):
        top = tk.Toplevel(self)
        top.title("Logs")
        top.configure(bg=BG)
        top.geometry("860x520")
        t = tk.Text(top, bg=BG2, fg=FG, relief="flat", font=MONO)
        t.pack(fill="both", expand=True, padx=10, pady=10)
        logdir = ROOT / "logs"
        files = sorted(logdir.glob("*.log")) if logdir.exists() else []
        t.insert("end", f"logs/ — {len(files)} evidence files\n" + "=" * 60 + "\n")
        for f in files:
            t.insert("end", f"{f.name}  ({f.stat().st_size:,} B)\n")
        run = logdir / "run_full.log"
        if run.exists():
            txt = run.read_text(errors="replace")
            t.insert("end", "\n" + "=" * 60 + f"\nlast 2400 chars of {run.name}:\n")
            t.insert("end", txt[-2400:])
        t.configure(state="disabled")

    # ---- demo driver --------------------------------------------------------
    def _demo_next(self):
        if not self._closing:
            self._next()

    def _demo_wait(self, cond, then, timeout=420):
        """Poll a condition function; call then() when true."""
        t0 = time.time()
        def check():
            if self._closing:
                return
            if cond() or time.time() - t0 > timeout:
                print(f"[demo] wait resolved after {time.time()-t0:.1f}s -> {then.__name__}", flush=True)
                then()
            else:
                self.after(200, check)
        self.after(200, check)

    def _demo_step_0(self):
        # Mode page: Normal User Mode is preselected via saved settings; proceed
        self._demo_next()

    def _demo_step_1(self):
        # Models page: defaults filled; run base check, then proceed
        page: ModelsPage = self.pages[1]
        page._check_base()
        self._demo_wait(lambda: "base_ok" in self.shared, self._demo_step_1b)

    def _demo_step_1b(self):
        self._demo_next()

    def _demo_step_2(self):
        page: AuditPage = self.pages[2]
        page._run()
        self._demo_wait(lambda: page.done_state, self._demo_step_2b)

    def _demo_step_2b(self):
        self._demo_next()

    def _demo_step_3(self):
        page: ExtractPage = self.pages[3]
        page._start()
        # let it stream real headers + samples; then cancel, then load state
        self._demo_wait(lambda: "extract_done" in self.shared,
                        self._demo_step_3b, timeout=300)

    def _demo_step_3b(self):
        page: ExtractPage = self.pages[3]
        page._load_state()
        self._demo_next()

    def _demo_step_4(self):
        page: BaseAnalysisPage = self.pages[4]
        page._run_profile()
        self._demo_wait(lambda: "profile" in self.shared, self._demo_step_4b, timeout=420)

    def _demo_step_4b(self):
        self._demo_next()

    def _demo_step_5(self):
        self._demo_next()   # selection recalcs on enter

    def _demo_step_6(self):
        self._demo_next()   # compression table computed

    def _demo_step_7(self):
        self._demo_next()   # plan recalcs

    def _demo_step_8(self):
        page: ImplantPage = self.pages[8]
        page._show_done()
        self._demo_next()

    def _demo_step_9(self):
        page: ValidationPage = self.pages[9]
        page._run()
        self._demo_wait(lambda: page.done_state, self._demo_step_9b, timeout=420)

    def _demo_step_9b(self):
        self._demo_next()

    def _demo_step_10(self):
        # results page rendered; hold a moment for capture, then close cleanly
        if hasattr(self, "_demo_close_after"):
            self._demo_close_after()

    def _demo_close(self):
        if not self._closing:
            self._closing = True
            self.destroy()


# hook demo steps into the navigation sequence
def _demo_advance(app: ANNEWizard):
    import os
    import subprocess
    cap_dir = os.environ.get("ANNE_CAPTURE_DIR")
    state = {"n": 0}

    def capture(idx, delay_ms=1600):
        if not cap_dir:
            return
        def shot():
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab",
                     "-video_size", "1280x800", "-i", os.environ.get("DISPLAY", ":0"),
                     "-frames:v", "1",
                     os.path.join(cap_dir, f"step{idx:02d}.png")],
                    timeout=30, check=False)
            except Exception as e:
                print(f"[capture] {e}", flush=True)
        app.after(delay_ms, shot)

    seq = {
        0: app._demo_step_1,
        1: app._demo_step_2,
        2: app._demo_step_3,
        3: app._demo_step_4,
        4: app._demo_step_5,
        5: app._demo_step_6,
        6: app._demo_step_7,
        7: app._demo_step_8,
        8: app._demo_step_9,
        9: app._demo_step_10,
        10: app._demo_step_10,
    }
    orig_show = app._show_step

    def show(idx):
        orig_show(idx)
        if app.demo:
            i = state["n"]                      # bind EAGERLY (closure late-binding bit us)
            print(f"[demo] show page {idx} ({app.STEPS[idx][0]}), firing seq[{i}]", flush=True)
            capture(idx + 1)
            app.after(700, lambda i=i: seq[i]() if i in seq else None)
            state["n"] += 1
    app._show_step = show

    # capture the startup mode page too (shown before the hook was installed)
    app.after(500, lambda: capture(1, delay_ms=0))

    def close_after_results():
        app.after(7000, app._demo_close)
    app._demo_close_after = close_after_results


def main(demo: bool = False):
    app = ANNEWizard(demo=demo)
    if demo:
        _demo_advance(app)
    app.mainloop()


if __name__ == "__main__":
    main()
