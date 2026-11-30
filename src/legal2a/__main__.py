"""One entry point: python -m legal2a <command> [options]. Add --help after a command to see its options."""

import importlib
import subprocess
import sys

from legal2a import config

# command -> (module with a main(argv) function, what it does)
COMMANDS = {
    "classify": ("classify", "train the classifier, write outputs/classifier.joblib and predictions.csv"),
    "run": ("batch", "classify and extract a whole split, one CSV row per page"),
    "extract": ("extract", "classify one image and extract its fields"),
    "app": (None, "start the web app"),
    "build-schemas": ("schemas", "build one extraction schema per class"),
    "test-extraction": ("evaluate", "score extraction on a few pages per class"),
    "inspect": ("inspect_doc", "compare one page's answer key with the model's answer"),
    "embed": ("embed", "check that live embeddings match the cached ones"),
    "predict-check": ("pipeline", "check that live predictions match predictions.csv"),
    "export-pages": ("export_pages", "save sample pages for trying the app"),
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(__doc__, "\n")
        for name, (_, text) in COMMANDS.items():
            print(f"  {name:16s} {text}")
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    name, rest = argv[0], argv[1:]
    try:
        module = COMMANDS[name][0]
        if module is None:
            config.require(config.APP, "Run this from a full copy of the repository.")
            # the file watcher walks every transformers module and prints thousands of harmless import errors
            # this computer only: others on the network must not reach your uploads or spend your API quota
            options = ["--server.address=127.0.0.1", "--server.fileWatcherType=none", *rest]
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(config.APP), *options])
        importlib.import_module(f"legal2a.{module}").main(
            rest
        )  # imported here so each command loads only what it needs
    except config.SetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
