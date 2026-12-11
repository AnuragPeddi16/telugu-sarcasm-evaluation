# -*- coding: utf-8 -*-
"""Watchdog HF snapshot downloader (rerun to resume). Usage: python dl_model.py <model_id>"""
import os
import sys
import threading
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
WATCHDOG_SEC = 230


def watchdog():
    time.sleep(WATCHDOG_SEC)
    print("WATCHDOG EXIT (rerun to resume)", flush=True)
    sys.stdout.flush()
    os._exit(0)


threading.Thread(target=watchdog, daemon=True).start()

from huggingface_hub import snapshot_download  # noqa: E402

model_id = sys.argv[1] if len(sys.argv) > 1 else "anuragshas/wav2vec2-large-xlsr-53-telugu"
t0 = time.time()
p = snapshot_download(model_id)
print(f"DOWNLOAD DONE in {time.time()-t0:.0f}s -> {p}", flush=True)

pass
