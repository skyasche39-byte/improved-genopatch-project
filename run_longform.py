"""Launcher with training/search settings and selectable temporal modes."""

from __future__ import annotations

import sys

import longform_genopatch as mode

engine = mode.engine

# Keep ordinary startup training quick unless the user supplies explicit values.
_original_parse_args = engine.parse_args


def _parse_args(argv=None):
    args = _original_parse_args(argv)
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--train-size" not in raw:
        args.train_size = 16
    if "--train-epochs" not in raw:
        args.train_epochs = 2
    return args


engine.parse_args = _parse_args
mode.advanced_genopatch.EnsembleGeneticOptimizer.ensemble_size = 1
mode.advanced_genopatch.EnsembleGeneticOptimizer.synthetic_examples = 16
mode.advanced_genopatch.EnsembleGeneticOptimizer.neural_epochs = 2


def _settings_dialog(args):
    """Show editable settings; return args unchanged if Tk is unavailable."""
    try:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        root.title("Genopatch settings")
        root.resizable(False, False)
        values = {
            "Islands": ("branches", args.branches, 1, 8),
            "Population per island": ("population", args.population, 2, 32),
            "Genetic generations": ("generations", args.generations, 1, 60),
            "Synthetic training examples": ("train_size", args.train_size, 8, 96),
            "Training epochs": ("train_epochs", args.train_epochs, 1, 12),
        }
        variables = {}
        ttk.Label(root, text="More search/training can improve results but takes longer.", wraplength=480).grid(
            row=0, column=0, columnspan=3, padx=14, pady=(12, 8), sticky="w"
        )
        for row, (label, (attribute, initial, low, high)) in enumerate(values.items(), start=1):
            ttk.Label(root, text=label).grid(row=row, column=0, padx=14, pady=5, sticky="w")
            variable = tk.IntVar(value=max(low, min(high, int(initial))))
            variables[attribute] = variable
            ttk.Scale(root, from_=low, to=high, variable=variable, orient="horizontal", length=230).grid(
                row=row, column=1, padx=8, pady=5, sticky="ew"
            )
            ttk.Label(root, textvariable=variable, width=4).grid(row=row, column=2, padx=(0, 14), pady=5)

        mode_row = len(values) + 1
        ttk.Label(root, text="Audio recreation mode").grid(row=mode_row, column=0, padx=14, pady=(12, 4), sticky="w")
        selected_mode = tk.StringVar(value="standard")
        choices = ttk.Frame(root)
        choices.grid(row=mode_row, column=1, columnspan=2, padx=8, pady=(12, 4), sticky="w")
        ttk.Radiobutton(choices, text="Standard (one patch)", variable=selected_mode, value="standard").pack(anchor="w")
        ttk.Radiobutton(choices, text="1 — Split patches", variable=selected_mode, value="split").pack(anchor="w")
        ttk.Radiobutton(choices, text="2 — Evolving crossfade", variable=selected_mode, value="evolving").pack(anchor="w")
        ttk.Radiobutton(choices, text="3 — PyTorch + genetic hybrid", variable=selected_mode, value="hybrid").pack(anchor="w")

        accepted = {"value": False}

        def start():
            for attribute, variable in variables.items():
                setattr(args, attribute, int(variable.get()))
            args.temporal_mode = selected_mode.get()
            accepted["value"] = True
            root.destroy()

        def cancel():
            root.destroy()

        buttons = ttk.Frame(root)
        buttons.grid(row=mode_row + 1, column=0, columnspan=3, padx=14, pady=12, sticky="e")
        ttk.Button(buttons, text="Use settings", command=start).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Cancel", command=cancel).pack(side="right")
        root.protocol("WM_DELETE_WINDOW", cancel)
        root.mainloop()
        if not accepted["value"]:
            raise SystemExit(0)
        return args
    except ImportError:
        print("Tkinter unavailable; using standard mode and fast defaults.", flush=True)
        args.temporal_mode = "standard"
        return args


def main():
    args = engine.parse_args()
    use_gui = not args.cli or args.gui
    if use_gui:
        args = _settings_dialog(args)
        if args.temporal_mode in {"split", "evolving", "hybrid"}:
            from temporal_genopatch import launch_temporal_gui

            return launch_temporal_gui(args.temporal_mode)
        return engine.run_gui(initial_path=args.input, self_test=args.self_test, args=args)
    return engine.main()


if __name__ == "__main__":
    raise SystemExit(main())
