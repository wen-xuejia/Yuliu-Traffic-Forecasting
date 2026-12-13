from pathlib import Path
import sys
import json
import webbrowser
from urllib.request import ProxyHandler, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 现场实验.server import main

if __name__ == "__main__":
    existing = False
    if sys.argv[1:] == ["--open"]:
        try:
            local = build_opener(ProxyHandler({}))
            with local.open("http://127.0.0.1:8766/api/system", timeout=1) as response:
                existing = json.load(response).get("service") == "yuliu-live-v2"
        except (OSError, ValueError):
            pass
    if existing:
        webbrowser.open("http://127.0.0.1:8766/")
    else:
        main()
