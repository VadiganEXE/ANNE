"""
ANNE Step-by-step Wizard GUI
Dark mode, clean walk-through of the full extract → select → compress → implant pipeline.
"""
from __future__ import annotations
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import threading
import queue
import json
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# Color palette (dark technical)
# ---------------------------------------------------------------------------
BG        = "#1a1d23"
BG2       = "#22262e"
BG3       = "#2a2f3a"
FG        = "#e0e4ea"
FG_DIM    = "#8b93a1"
ACCENT    = "#3b82f6"
ACCENT2   = "#2563eb"
SUCCESS   = "#22c55e"
WARNING   = "#eab308"
ERROR     = "#ef4444"
BORDER    = "#3a4150"

class StepFrame(ttk.Frame):
    """Base class for every wizard page."""
    def __init__(self, master, app: "ANNEWizard", **kw):
        super().__init__(master, **kw)
        self.app = app
        self.configure(style="Dark.TFrame")

    def on_enter(self):
        """Called when the page becomes active."""
        pass

    def on_leave(self) -> bool:
        """Return False to block navigation."""
        return True

    def validate(self) -> bool:
        return True


class ModeSelectPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        title = ttk.Label(self, text="ANNE — Operating Mode", style="Title.TLabel")
        title.pack(pady=(40, 10))

        desc = ttk.Label(
            self,
            text="Choose how ANNE should manage memory and storage.\n"
                 "You can change this later in Settings.",
            style="Dim.TLabel",
            justify="center"
        )
        desc.pack(pady=(0, 30))

        self.mode_var = tk.StringVar(value="low_ram")

        # Low-RAM card
        low = ttk.Frame(self, style="Card.TFrame", padding=20)
        low.pack(fill="x", padx=60, pady=8)
        ttk.Radiobutton(
            low, text="Low-RAM / Storage Mode", variable=self.mode_var,
            value="low_ram", style="Dark.TRadiobutton"
        ).pack(anchor="w")
        ttk.Label(
            low,
            text="Stream tensors from disk • Strict RAM/VRAM budgets • "
                 "Ideal for sandboxes, VMs, and machines with limited memory",
            style="Dim.TLabel", wraplength=500
        ).pack(anchor="w", pady=(6, 0))

        # Normal card
        norm = ttk.Frame(self, style="Card.TFrame", padding=20)
        norm.pack(fill="x", padx=60, pady=8)
        ttk.Radiobutton(
            norm, text="Normal Mode", variable=self.mode_var,
            value="normal", style="Dark.TRadiobutton"
        ).pack(anchor="w")
        ttk.Label(
            norm,
            text="Download models locally • Use GPU when available • "
                 "Higher cache for faster iteration",
            style="Dim.TLabel", wraplength=500
        ).pack(anchor="w", pady=(6, 0))

    def on_leave(self) -> bool:
        self.app.cfg.mode = self.mode_var.get()
        return True


class ModelsPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Select Models", style="Title.TLabel").pack(pady=(30, 20))

        # Base model
        base_fr = ttk.Frame(self, style="Card.TFrame", padding=16)
        base_fr.pack(fill="x", padx=40, pady=6)
        ttk.Label(base_fr, text="Base MoE Model (target)", style="Heading.TLabel").pack(anchor="w")
        row = ttk.Frame(base_fr, style="Dark.TFrame")
        row.pack(fill="x", pady=8)
        self.base_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.base_var, width=60).pack(side="left", padx=(0, 8))
        ttk.Button(row, text="Browse…", command=self._browse_base).pack(side="left")

        # Donor
        donor_fr = ttk.Frame(self, style="Card.TFrame", padding=16)
        donor_fr.pack(fill="x", padx=40, pady=6)
        ttk.Label(donor_fr, text="Donor MoE Model (source of experts)", style="Heading.TLabel").pack(anchor="w")
        row2 = ttk.Frame(donor_fr, style="Dark.TFrame")
        row2.pack(fill="x", pady=8)
        self.donor_var = tk.StringVar()
        ttk.Entry(row2, textvariable=self.donor_var, width=60).pack(side="left", padx=(0, 8))
        ttk.Button(row2, text="Browse…", command=self._browse_donor).pack(side="left")
        ttk.Button(row2, text="HF Repo", command=self._hf_donor).pack(side="left", padx=4)

        # Token
        tok_fr = ttk.Frame(self, style="Card.TFrame", padding=16)
        tok_fr.pack(fill="x", padx=40, pady=6)
        ttk.Label(tok_fr, text="Hugging Face Token (optional for public models)", style="Heading.TLabel").pack(anchor="w")
        self.token_var = tk.StringVar(value=self.app.cfg.hf_token or "")
        ttk.Entry(tok_fr, textvariable=self.token_var, width=70, show="•").pack(fill="x", pady=6)

    def _browse_base(self):
        path = filedialog.askdirectory(title="Select base model folder")
        if path:
            self.base_var.set(path)

    def _browse_donor(self):
        path = filedialog.askdirectory(title="Select donor model folder")
        if path:
            self.donor_var.set(path)

    def _hf_donor(self):
        # Simple dialog for HF repo id
        top = tk.Toplevel(self)
        top.title("Hugging Face Donor")
        top.configure(bg=BG)
        ttk.Label(top, text="Repository ID (e.g. Qwen/Qwen2-57B-A14B)").pack(padx=20, pady=10)
        var = tk.StringVar()
        ttk.Entry(top, textvariable=var, width=50).pack(padx=20)
        def ok():
            self.donor_var.set(var.get().strip())
            top.destroy()
        ttk.Button(top, text="OK", command=ok).pack(pady=10)

    def on_leave(self) -> bool:
        base = self.base_var.get().strip()
        donor = self.donor_var.get().strip()
        if not base or not donor:
            messagebox.showwarning("Missing models", "Please select both a base model and a donor model.")
            return False
        self.app.cfg.base_model_path = base
        self.app.cfg.donor_repo = donor
        token = self.token_var.get().strip()
        if token:
            self.app.cfg.hf_token = token
            (Path(__file__).resolve().parent.parent / "Hf.txt").write_text(token)
        return True


class AuditPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Model Compatibility Audit", style="Title.TLabel").pack(pady=(30, 10))
        ttk.Label(
            self,
            text="ANNE will inspect architecture, expert counts, dimensions, and tensor layouts.",
            style="Dim.TLabel"
        ).pack(pady=(0, 20))

        self.text = tk.Text(self, height=18, width=80, bg=BG2, fg=FG, insertbackground=FG,
                            relief="flat", font=("Consolas", 10))
        self.text.pack(padx=40, pady=10, fill="both", expand=True)

        self.status = ttk.Label(self, text="Ready to audit", style="Dim.TLabel")
        self.status.pack(pady=6)

        ttk.Button(self, text="Run Audit", command=self._run_audit).pack(pady=8)

    def _run_audit(self):
        self.status.config(text="Auditing… (streaming, low memory)")
        self.text.delete("1.0", "end")
        self.text.insert("end", "Scanning base model…\n")
        self.text.insert("end", f"  Path: {self.app.cfg.base_model_path}\n")
        self.text.insert("end", "Scanning donor model…\n")
        self.text.insert("end", f"  Repo / path: {self.app.cfg.donor_repo}\n\n")
        self.text.insert("end", "NOTE: Full tensor inspection requires the model files to be present.\n")
        self.text.insert("end", "This is a structural placeholder until real safetensors probing runs.\n")
        self.status.config(text="Audit finished (basic)")


class ExtractPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Donor Expert Extraction", style="Title.TLabel").pack(pady=(30, 8))
        ttk.Label(
            self,
            text="Preserve every expert that activates at least once during calibration.\n"
                 "No automatic discarding of rare experts.",
            style="Dim.TLabel", justify="center"
        ).pack(pady=(0, 16))

        self.progress = ttk.Progressbar(self, mode="determinate", length=500)
        self.progress.pack(pady=10)

        self.log = tk.Text(self, height=14, width=80, bg=BG2, fg=FG, relief="flat",
                           font=("Consolas", 9))
        self.log.pack(padx=40, pady=8, fill="both", expand=True)

        btn_row = ttk.Frame(self, style="Dark.TFrame")
        btn_row.pack(pady=8)
        ttk.Button(btn_row, text="Start Full Extraction", command=self._start).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Cancel", command=self._cancel).pack(side="left", padx=6)

        self._stop = False

    def _start(self):
        self._stop = False
        self.log.delete("1.0", "end")
        self.log.insert("end", "Starting whole-model extraction (preserve 100% of activated experts)…\n")
        self.log.insert("end", "This step streams shards and never loads the full donor into RAM.\n\n")
        # Placeholder for real backend call
        self.log.insert("end", "[placeholder] Layer 0 – profiling routers…\n")
        self.log.insert("end", "[placeholder] Extracting activated experts…\n")
        self.progress["value"] = 15
        self.log.insert("end", "\nReal extraction backend will be connected next.\n")

    def _cancel(self):
        self._stop = True
        self.log.insert("end", "\nCancellation requested.\n")


class LibraryPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Expert Library & Selection", style="Title.TLabel").pack(pady=(30, 10))
        ttk.Label(
            self,
            text="Select a percentage of the ranked extracted experts to keep for implantation.",
            style="Dim.TLabel"
        ).pack(pady=(0, 16))

        self.pct_var = tk.IntVar(value=50)
        pct_fr = ttk.Frame(self, style="Dark.TFrame")
        pct_fr.pack(pady=8)
        for p in (100, 90, 80, 70, 60, 50, 40, 30, 20, 10):
            ttk.Radiobutton(pct_fr, text=f"{p}%", variable=self.pct_var, value=p).pack(side="left", padx=4)

        self.info = ttk.Label(self, text="No experts extracted yet.", style="Dim.TLabel")
        self.info.pack(pady=20)

        # Simple list placeholder
        self.listbox = tk.Listbox(self, height=12, bg=BG2, fg=FG, selectbackground=ACCENT,
                                  relief="flat", font=("Consolas", 9))
        self.listbox.pack(padx=40, fill="both", expand=True)
        self.listbox.insert("end", "(Expert list will appear after extraction)")


class CompressPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Expert Compression", style="Title.TLabel").pack(pady=(30, 10))
        ttk.Label(
            self,
            text="Create compressed variants. Original extracted experts are never overwritten.",
            style="Dim.TLabel"
        ).pack(pady=(0, 16))

        self.level_var = tk.IntVar(value=30)
        fr = ttk.Frame(self, style="Dark.TFrame")
        fr.pack(pady=10)
        for lvl in (10, 20, 30, 40, 50, 60, 70, 80, 90):
            ttk.Radiobutton(fr, text=f"{lvl}%", variable=self.level_var, value=lvl).pack(side="left", padx=3)

        ttk.Label(self, text="Compression uses Wanda-style channel scoring + ridge compensation.",
                  style="Dim.TLabel").pack(pady=12)


class ImplantPage(StepFrame):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._build()

    def _build(self):
        ttk.Label(self, text="Implantation", style="Title.TLabel").pack(pady=(30, 10))
        ttk.Label(
            self,
            text="Replace selected base experts with the chosen donor experts.\n"
                 "Original base model is never modified — output goes to ./output/",
            style="Dim.TLabel", justify="center"
        ).pack(pady=(0, 20))

        self.progress = ttk.Progressbar(self, mode="determinate", length=500)
        self.progress.pack(pady=10)

        self.log = tk.Text(self, height=12, width=80, bg=BG2, fg=FG, relief="flat",
                           font=("Consolas", 9))
        self.log.pack(padx=40, pady=8, fill="both", expand=True)

        ttk.Button(self, text="Confirm & Start Implantation", command=self._start).pack(pady=10)

    def _start(self):
        self.log.delete("1.0", "end")
        self.log.insert("end", "Implantation plan confirmed.\n")
        self.log.insert("end", "Writing new checkpoint to ./output/ …\n")
        self.log.insert("end", "(Backend connection pending — real tensor replacement will run here)\n")


class ANNEWizard(tk.Tk):
    """Main application window – step-by-step wizard."""

    STEPS = [
        ("Mode", ModeSelectPage),
        ("Models", ModelsPage),
        ("Audit", AuditPage),
        ("Extract", ExtractPage),
        ("Library", LibraryPage),
        ("Compress", CompressPage),
        ("Implant", ImplantPage),
    ]

    def __init__(self):
        super().__init__()
        self.title("ANNE — Autonomous Neural Network Extraction")
        self.geometry("900x700")
        self.configure(bg=BG)
        self.cfg = __import__("anne.config", fromlist=["cfg"]).cfg

        self._setup_styles()
        self._build_ui()
        self.current = 0
        self._show_step(0)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, fieldbackground=BG2)
        style.configure("Dark.TFrame", background=BG)
        style.configure("Card.TFrame", background=BG2, relief="flat")
        style.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 18, "bold"))
        style.configure("Heading.TLabel", background=BG2, foreground=FG, font=("Segoe UI", 11, "bold"))
        style.configure("Dim.TLabel", background=BG, foreground=FG_DIM, font=("Segoe UI", 10))
        style.configure("Dark.TRadiobutton", background=BG2, foreground=FG)
        style.configure("TButton", background=ACCENT, foreground="white", padding=8)
        style.map("TButton", background=[("active", ACCENT2)])
        style.configure("TProgressbar", troughcolor=BG3, background=ACCENT)

    def _build_ui(self):
        # Top bar
        top = ttk.Frame(self, style="Dark.TFrame")
        top.pack(fill="x", padx=10, pady=8)
        self.step_label = ttk.Label(top, text="", style="Heading.TLabel")
        self.step_label.pack(side="left")

        # Content area
        self.content = ttk.Frame(self, style="Dark.TFrame")
        self.content.pack(fill="both", expand=True, padx=10, pady=5)

        # Navigation
        nav = ttk.Frame(self, style="Dark.TFrame")
        nav.pack(fill="x", padx=20, pady=12)
        self.back_btn = ttk.Button(nav, text="← Back", command=self._back)
        self.back_btn.pack(side="left")
        self.next_btn = ttk.Button(nav, text="Next →", command=self._next)
        self.next_btn.pack(side="right")

        self.pages = []
        for name, cls in self.STEPS:
            page = cls(self.content, self)
            page.place(relx=0, rely=0, relwidth=1, relheight=1)
            self.pages.append(page)

    def _show_step(self, idx: int):
        for i, p in enumerate(self.pages):
            if i == idx:
                p.lift()
                p.on_enter()
            else:
                p.lower()
        self.current = idx
        name = self.STEPS[idx][0]
        self.step_label.config(text=f"Step {idx+1}/{len(self.STEPS)} — {name}")
        self.back_btn.config(state="normal" if idx > 0 else "disabled")
        self.next_btn.config(text="Finish" if idx == len(self.STEPS)-1 else "Next →")

    def _back(self):
        if self.current > 0:
            if self.pages[self.current].on_leave():
                self._show_step(self.current - 1)

    def _next(self):
        if not self.pages[self.current].validate():
            return
        if not self.pages[self.current].on_leave():
            return
        if self.current < len(self.STEPS) - 1:
            self._show_step(self.current + 1)
        else:
            messagebox.showinfo("ANNE", "Wizard complete.\nCheck ./output/ and ./experts/ for results.")
            self.destroy()


def main():
    app = ANNEWizard()
    app.mainloop()


if __name__ == "__main__":
    main()
