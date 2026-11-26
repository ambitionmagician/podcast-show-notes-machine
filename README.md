# podcast-show-notes-machine — episode audio to show notes (Python)

A complete Python 3 CLI (single .py file, argparse, stdlib plus optional faster-whisper import guarded with a clear error if absent) that takes an audio file, transcribes it locally with faster-whisper, detects chapter breaks from silence gaps and topic pauses, extracts the 5 most quotable lines (heuristic scoring), and writes a Markdown show-notes file: title suggestion, summary paragraph built from the opening segment, chapters with timestamps, quotes section, and full transcript appendix. Flags: --model, --out, --max-chapters. --help required. The deliverable is the single .py file.

Produced by the Azure Foundry bench (draft gpt-6.2-astra-1, perfected by Kimi-K2.7-Code, QC by DeepSeek-V4-Pro) under Dr. Brent Allen Jensen's production order of Nov 25, 2026. Local gates: files: podcast-show-notes-machine.py 10545 B.
