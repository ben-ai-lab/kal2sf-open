import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


TOOLS = Path(__file__).resolve().parent
DATASETS = TOOLS.parent
ORIGINAL = DATASETS / "snips"
DENOISED = DATASETS / "snips_denoised"


def manifest(all_tasks=False):
    files = json.loads((TOOLS / "corrections.json").read_text(encoding="utf-8"))
    if all_tasks:
        return files
    return {name: files[name] for name in (
        "GetWeather/train_GetWeather_full.json", "GetWeather/validate_GetWeather.json"
    )}


def examples(data):
    return data["rasa_nlu_data"]["common_examples"]


def encode(data, compact=False):
    if compact:
        lines = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in examples(data))
        return ('{\n  "rasa_nlu_data": {\n    "common_examples": [\n      '
                + ",\n      ".join(lines) + "\n    ]\n  }\n}\n").encode("utf-8")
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


def adjusted_slots(entities, edits):
    for e in entities:
        a, b = e["start"], e["end"]
        shift = 0
        for start, end, replacement in edits:
            if end <= a:
                shift += len(replacement) - (end - start)
            elif start < b:
                raise ValueError("A text edit inside a slot needs explicit boundaries.")
        yield a + shift, b + shift, e["entity"]


def apply_edits(row, edits, slots):
    source = row["text"]
    parts = []
    previous = 0
    for start, end, replacement in edits:
        if not previous <= start <= end <= len(source):
            raise ValueError("Invalid text edit.")
        parts.extend((source[previous:start], replacement))
        previous = end
    text = "".join(parts) + source[previous:]
    if slots is None:
        slots = adjusted_slots(row["entities"], edits)
    entities = []
    previous = 0
    for start, end, label in slots:
        if not previous <= start < end <= len(text):
            raise ValueError("Invalid slot boundaries.")
        entities.append(dict(start=start, end=end, value=text[start:end], entity=label))
        previous = end
    return dict(text=text, intent=row["intent"], entities=entities)


def denoise(name, corrections):
    source, target = ORIGINAL / name, DENOISED / name
    task = Path(name).parent.name
    getweather = task == "GetWeather"
    if getweather:
        root = DATASETS / "snips_experiment"
        source = root / "GetWeather_original" / Path(name).name
        target = root / "Getweather_denoised" / Path(name).name
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if "rasa_nlu_data" not in data:
        raise ValueError(f"Unexpected converted data: {name}. Run convert_snips.py first.")
    original = examples(data)
    if not isinstance(original, list) or not original or any(row["intent"] != task for row in original):
        raise ValueError(f"Unexpected examples for {name}.")
    if not corrections.keys() <= {str(i) for i in range(len(original))}:
        raise ValueError(f"Invalid sample index in corrections for {name}.")
    rows = []
    for index, row in enumerate(original):
        change = corrections.get(str(index), ((), None))
        if change is None:
            if getweather:
                raise ValueError(f"GetWeather corrections must retain every example: {name} #{index}")
            continue
        row = apply_edits(row, *change)
        if name == "GetWeather/validate_GetWeather.json":
            row["dataset_index"] = index
        rows.append(row)
    payload = encode({"rasa_nlu_data": {"common_examples": rows}}, compact=getweather)
    return target, payload, None


def main():
    parser = argparse.ArgumentParser(description="Denoise the converted GetWeather training and validation files.")
    parser.add_argument("--all-tasks", action="store_true", help="Process all SNIPS tasks in corrections.json.")
    parser.add_argument("--check", action="store_true", help="Verify all inputs without writing.")
    args = parser.parse_args()
    try:
        files = manifest(args.all_tasks)
        outputs = [denoise(name, corrections) for name, corrections in files.items()]
        publish(outputs, args.check)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
