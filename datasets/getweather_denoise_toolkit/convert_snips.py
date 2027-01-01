import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile


TOOLS = Path(__file__).resolve().parent
DATASETS = TOOLS.parent
GETWEATHER = DATASETS / "snips_experiment" / "GetWeather_original"
SNIPS = DATASETS / "snips"
BENCHMARK = "2017-06-custom-intent-engines"


def converted_path(name):
    if Path(name).parent.name == "GetWeather":
        return GETWEATHER / Path(name).name
    return SNIPS / name


def filenames(all_tasks=False):
    if all_tasks:
        return tuple(json.loads((TOOLS / "corrections.json").read_text(encoding="utf-8")))
    return "GetWeather/train_GetWeather_full.json", "GetWeather/validate_GetWeather.json"


def encode(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def publish(outputs, check=False):
    pending = []
    for path, payload, replaceable in outputs:
        if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
            raise ValueError(f"Refusing to write through a symbolic link: {path}")
        if path.exists():
            current = path.read_bytes()
            if current == payload:
                continue
            if current != replaceable:
                raise ValueError(f"Different output already exists: {path}")
        pending.append((path, payload))
    if not check:
        for path, payload in pending:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = NamedTemporaryFile(dir=path.parent, delete=False)
            temporary = Path(stream.name)
            try:
                with stream:
                    stream.write(payload)
                if path.exists():
                    temporary.chmod(path.stat().st_mode & 0o777)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    print(f"Verified {len(outputs)} files; wrote {0 if check else len(pending)}.")


def read_inputs(files, *, all_tasks=False):
    directory = GETWEATHER
    archives = list(directory.glob("*.zip"))
    if all_tasks and not archives:
        directory = SNIPS
        archives = list(directory.glob("*.zip"))
    if len(archives) > 1:
        raise ValueError(f"Keep only one SNIPS archive in {directory}.")
    if archives:
        with ZipFile(archives[0]) as archive:
            for name in files:
                suffix = f"{BENCHMARK}/{name}"
                entries = [item for item in archive.infolist()
                           if item.filename == suffix or item.filename.endswith("/" + suffix)]
                if len(entries) != 1 or entries[0].file_size > 8_000_000:
                    raise ValueError(f"Missing, duplicate or oversized archive entry: {name}")
                yield name, archive.read(entries[0])
        return
    roots = [p for p in [directory / BENCHMARK, *directory.glob("*/" + BENCHMARK)] if p.is_dir()]
    if len(roots) > 1:
        raise ValueError("Multiple extracted SNIPS datasets found.")
    root = roots[0] if roots else directory
    for name in files:
        source = root / name
        if root == GETWEATHER or (root == SNIPS and not source.exists()):
            source = converted_path(name)
        yield name, source.read_bytes()


def convert(raw, name):
    task = Path(name).parent.name
    source = json.loads(raw.decode("utf-8-sig", errors="surrogatepass"))
    if isinstance(source, dict) and "rasa_nlu_data" in source:
        rows = source["rasa_nlu_data"]["common_examples"]
        if not isinstance(rows, list) or not rows or any(
            row.get("intent") != task or not isinstance(row.get("text"), str)
            or not isinstance(row.get("entities"), list) for row in rows
        ):
            raise ValueError(f"Unexpected converted data: {name}")
        return raw
    if not isinstance(source, dict) or set(source) != {task} or not isinstance(source[task], list) or not source[task]:
        raise ValueError(f"Unexpected source data: {name}")
    rows = []
    for row in source[task]:
        text = ""
        entities = []
        for part in row["data"]:
            value = part["text"].encode("utf-16-le", errors="surrogatepass").decode("utf-16-le")
            start = len(text)
            text += value
            if "entity" in part:
                entities.append(dict(start=start, end=len(text), value=value, entity=part["entity"]))
        rows.append(dict(text=text, intent=task, entities=entities))
    return encode({"rasa_nlu_data": {"common_examples": rows}})


def main():
    parser = argparse.ArgumentParser(description="Convert the GetWeather training and validation files to Rasa NLU JSON.")
    parser.add_argument("--all-tasks", action="store_true", help="Process all SNIPS tasks in corrections.json.")
    parser.add_argument("--check", action="store_true", help="Verify all inputs without writing.")
    args = parser.parse_args()
    try:
        files = filenames(args.all_tasks)
        outputs = []
        for name, raw in read_inputs(files, all_tasks=args.all_tasks):
            outputs.append((converted_path(name), convert(raw, name), raw))
        publish(outputs, args.check)
    except (OSError, BadZipFile, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
