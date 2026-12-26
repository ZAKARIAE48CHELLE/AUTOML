"""CSV ingestion, type inference, profiling and split helpers for E1.

The uploaded file is kept on disk (see main.store_upload). Parsing streams it once: row count,
checksum and the numeric/bool/missing checks cover every row; a seeded random sample
(PREVIEW_MAX_ROWS) is kept in the database for preview and profiling.
"""
import csv
import datetime
import re
import hashlib
import io
import math
import random
import statistics
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from openpyxl import load_workbook

PREVIEW_MAX_ROWS = 1000
NA_TOKENS = {"", "na", "n/a", "nan", "null", "none"}
CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]
NUMERIC = ("int", "float")


class CsvError(ValueError):
    pass


def _is_na(v: Optional[str]) -> bool:
    return v is None or v.strip().lower() in NA_TOKENS


def _parses(v: str, fn) -> bool:
    try:
        x = fn(v)
    except (ValueError, OverflowError):
        return False
    return not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _clean_header(raw: List[str]) -> List[str]:
    out, seen = [], Counter()
    for i, h in enumerate(raw):
        name = h.strip() or f"col_{i + 1}"
        seen[name] += 1
        out.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return out


def _pick_delimiter(first_line: str) -> str:
    counts = {d: first_line.count(d) for d in CANDIDATE_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


_IMAGE_RE = re.compile(r"\.(jpe?g|png|bmp|gif|webp|tiff?)$", re.I)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?")


def infer_dtype(values: List[Optional[str]], numeric: bool = True) -> Tuple[str, bool]:
    """numeric=False: the whole file already ruled out int/float/bool, only the text kinds are left."""
    present = [v.strip() for v in values if not _is_na(v)]
    nullable = len(present) < len(values)
    if not present:
        return "string", True
    if numeric and all(_parses(v, int) for v in present):
        return "int", nullable
    if numeric and all(_parses(v, float) for v in present):
        return "float", nullable
    if numeric and all(v.lower() in ("true", "false") for v in present):
        return "bool", nullable
    sample = present[:200]
    if all(_IMAGE_RE.search(v) for v in sample):
        return "image_path", nullable
    if all(_DATE_RE.match(v) for v in sample):
        return "datetime", nullable
    if sum(len(v) for v in sample) / len(sample) > 40 and sum(" " in v for v in sample) > 0.8 * len(sample):
        return "text", nullable
    uniq = len(set(present))
    if uniq <= 20 and uniq <= 0.5 * len(present):
        return "category", nullable
    return "string", nullable


def convert(v: Optional[str], dtype: str) -> Any:
    if _is_na(v):
        return None
    v = v.strip()
    if dtype == "int":
        return int(v)
    if dtype == "float":
        return float(v)
    if dtype == "bool":
        return v.lower() == "true"
    return v


class _HashingReader(io.RawIOBase):
    """Raw reader that feeds every byte read through sha256 (closing it leaves `f` open)."""

    def __init__(self, f: BinaryIO, hasher):
        self._f, self._h = f, hasher

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self._f.read(len(b))
        self._h.update(data)
        b[:len(data)] = data
        return len(data)


class _ColumnScan:
    """Per-column facts over the whole file (the sample alone can miss a text value at row 10 000)."""
    __slots__ = ("present", "na", "all_int", "all_float", "all_bool")

    def __init__(self):
        self.present, self.na, self.all_int, self.all_float, self.all_bool = 0, False, True, True, True

    def add(self, v: Optional[str]) -> None:
        if _is_na(v):
            self.na = True
            return
        v = v.strip()
        self.present += 1
        if self.all_int and not _parses(v, int):
            self.all_int = False
        if self.all_float and not self.all_int and not _parses(v, float):
            self.all_float = False
        if self.all_bool and v.lower() not in ("true", "false"):
            self.all_bool = False

    def dtype(self, sample: List[Optional[str]]) -> Tuple[str, bool]:
        if self.present:
            if self.all_int:
                return "int", self.na
            if self.all_float:
                return "float", self.na
            if self.all_bool:
                return "bool", self.na
        dtype, _ = infer_dtype(sample, numeric=False)
        return dtype, self.na


def _reader(f: BinaryIO, hasher=None):
    """(header, csv rows iterator) of a CSV byte stream; blank leading lines and blank rows skipped."""
    raw = _HashingReader(f, hasher) if hasher is not None else f
    text = io.TextIOWrapper(io.BufferedReader(raw) if hasher is not None else raw,
                            encoding="utf-8-sig", errors="replace", newline="")
    first = text.readline()
    while first and not first.strip():
        first = text.readline()
    if not first:
        raise CsvError("Le fichier est vide.")
    delimiter = _pick_delimiter(first)

    def all_lines():
        yield first
        yield from text

    reader = csv.reader(all_lines(), delimiter=delimiter)
    header = _clean_header(next(reader))

    def records():
        for rec in reader:
            if any(c.strip() for c in rec):
                yield rec[:len(header)] + [None] * (len(header) - len(rec))
        text.read()  # drain so a checksum covers the whole file

    return header, records(), delimiter


def parse_csv(f: BinaryIO, max_rows: int = PREVIEW_MAX_ROWS, seed: int = 0) -> Dict[str, Any]:
    """Stream a CSV file once. Returns schema (checked on every row), a seeded random sample of typed rows
    (in file order), the total row count and the sha256 of the whole file."""
    hasher = hashlib.sha256()
    header, records, delimiter = _reader(f, hasher)
    scans = [_ColumnScan() for _ in header]
    rng = random.Random(seed)
    sample: List[Tuple[int, List[Optional[str]]]] = []
    total = 0
    for rec in records:
        for scan, v in zip(scans, rec):
            scan.add(v)
        if len(sample) < max_rows:
            sample.append((total, rec))
        else:  # reservoir sampling: every row has the same chance to be kept
            k = rng.randint(0, total)
            if k < max_rows:
                sample[k] = (total, rec)
        total += 1
    if total == 0:
        raise CsvError("Le fichier ne contient aucune ligne de données.")
    raw_rows = [r for _, r in sorted(sample, key=lambda x: x[0])]

    schema: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = [dict() for _ in raw_rows]
    for i, name in enumerate(header):
        col = [r[i] for r in raw_rows]
        dtype, nullable = scans[i].dtype(col)
        schema.append({"name": name, "dtype": dtype, "nullable": nullable})
        for row, v in zip(rows, col):
            row[name] = convert(v, dtype)

    return {
        "schema": schema,
        "rows": rows,
        "total_rows": total,
        "checksum": f"sha256:{hasher.hexdigest()}",
        "delimiter": delimiter,
    }


def excel_kind(path: Path) -> Optional[str]:
    """"xlsx", "xls" (old binary Excel, or a password-protected .xlsx) or None, from the first bytes: a renamed file is still recognised."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"PK\x03\x04"):
        return "xlsx"
    return "xls" if head == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" else None


def _cell(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, datetime.datetime):  # Excel has no plain date: midnight means a date
        return v.date().isoformat() if v.time() == datetime.time() else v.isoformat(sep=" ", timespec="seconds")
    return str(v)


def xlsx_to_csv(src: Path, dst: Path, max_bytes: int) -> None:
    """Writes the first sheet of an .xlsx as CSV (formulas: the value Excel saved), so that everything after the
    import, E2 included, reads the same format. max_bytes bounds the unzipped size (a small file can hide a huge one)."""
    try:
        with zipfile.ZipFile(src) as z:
            size = sum(i.file_size for i in z.infolist())
        if size > max_bytes:
            raise CsvError("Fichier Excel trop volumineux une fois décompressé.")
        with open(src, "rb") as f, open(dst, "w", encoding="utf-8", newline="") as out:
            book = load_workbook(f, read_only=True, data_only=True)
            w, width = csv.writer(out), 0
            for row in book.worksheets[0].iter_rows(values_only=True):
                rec = [_cell(v) for v in row]
                if not any(c.strip() for c in rec):
                    continue
                if not width:  # the header sets the width: formatted but empty columns on the right are left out
                    width = max(i for i, c in enumerate(rec) if c.strip()) + 1
                w.writerow(rec[:width])
            book.close()
    except CsvError:
        raise
    except Exception as e:  # not a workbook, damaged, ...
        raise CsvError(f"Fichier Excel illisible : {e}")


def read_records(f: BinaryIO):
    """(header, raw string records) of a stored CSV file, in file order."""
    header, records, _ = _reader(f)
    return header, records


def iter_rows(f: BinaryIO, schema: List[Dict[str, Any]]):
    """Typed rows of a stored CSV file, in file order."""
    header, records, _ = _reader(f)
    dtypes = {c["name"]: c["dtype"] for c in schema}
    for rec in records:
        yield {n: convert(v, dtypes.get(n, "string")) for n, v in zip(header, rec)}


def build_profile(schema: List[Dict[str, Any]], rows: List[Dict[str, Any]], total_rows: int) -> Dict[str, Any]:
    n = len(rows) or 1
    scale = (total_rows / len(rows)) if rows else 1.0
    columns, alerts = [], []
    for c in schema:
        name, dtype = c["name"], c["dtype"]
        vals = [r.get(name) for r in rows]
        present = [v for v in vals if v is not None and v != ""]
        missing_pct = round((len(vals) - len(present)) / n * 100, 1)
        unique = len(set(present))
        col: Dict[str, Any] = {"name": name, "dtype": dtype, "missing_pct": missing_pct, "unique": unique}
        if dtype in NUMERIC and present:
            nums = [float(v) for v in present]
            lo, hi = min(nums), max(nums)
            bins = 8
            width = (hi - lo) / bins or 1.0
            hist = [{"bin": f"{round(lo + i * width, 2):g}", "count": 0} for i in range(bins)]
            for v in nums:
                hist[min(bins - 1, int((v - lo) / width))]["count"] += 1
            if scale != 1.0:
                for h in hist:
                    h["count"] = round(h["count"] * scale)
            col.update(mean=round(statistics.fmean(nums), 4), std=round(statistics.pstdev(nums), 4),
                       min=lo, max=hi, histogram=hist)
        elif present:
            top = Counter(str(v) for v in present).most_common(6)
            col["top"] = [{"value": v, "count": round(k * scale)} for v, k in top]
        columns.append(col)

        if dtype in ("string", "category") and len(present) > 1 and unique == len(present):
            alerts.append({"code": "HIGH_CARDINALITY", "severity": "warning", "column": name,
                           "message": "Colonne identifiant (valeurs uniques) : à exclure des variables explicatives."})
        if present and unique == 1 and len(present) > 1:
            alerts.append({"code": "CONSTANT", "severity": "warning", "column": name,
                           "message": "Colonne constante : aucune information pour le modèle."})
        if missing_pct > 0:
            alerts.append({"code": "MISSING", "severity": "warning" if missing_pct > 10 else "info", "column": name,
                           "message": f"{missing_pct} % de valeurs manquantes."})
    return {"columns": columns, "alerts": alerts, "sampled": len(rows) < total_rows}


def split_counts(total: int, test_ratio: float, cv_folds: int, val_ratio: Optional[float]) -> Dict[str, int]:
    test = round(total * test_ratio)
    rest = total - test
    val = round(rest / cv_folds) if cv_folds > 1 else round(rest * (val_ratio or 0.0))
    return {"train": rest - val, "validation": val, "test": test}


def target_distribution(rows: List[Dict[str, Any]], target: str, test_ratio: float, seed: int,
                        stratified: bool) -> List[Dict[str, Any]]:
    """Label shares in train/test for a seeded split of the stored sample."""
    labelled = [r for r in rows if r.get(target) is not None]
    if not labelled:
        return []
    rng = random.Random(seed)
    train: List[Dict[str, Any]] = []
    test: List[Dict[str, Any]] = []
    if stratified:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in labelled:
            groups.setdefault(str(r[target]), []).append(r)
        for key in sorted(groups):
            g = groups[key][:]
            rng.shuffle(g)
            k = round(len(g) * test_ratio)
            test += g[:k]
            train += g[k:]
    else:
        shuffled = labelled[:]
        rng.shuffle(shuffled)
        k = round(len(shuffled) * test_ratio)
        test, train = shuffled[:k], shuffled[k:]
    tr, te = Counter(str(r[target]) for r in train), Counter(str(r[target]) for r in test)
    labels = sorted(set(tr) | set(te))
    return [{"label": lab,
             "train": round(tr[lab] / len(train), 3) if train else 0.0,
             "test": round(te[lab] / len(test), 3) if test else 0.0} for lab in labels]


PARTS = ("train", "validation", "test")


def assign_partitions(rows: List[Dict[str, Any]], spec: Dict[str, Any]) -> List[str]:
    """Partition ("train" | "validation" | "test") of every row, deterministic for a file + split spec.
    With cv_folds > 1 there is no fixed validation partition: CV folds are cut from train."""
    n = len(rows)
    rng = random.Random(spec.get("seed", 42))
    test_ratio = spec.get("test_ratio", 0.2)
    val_ratio = (spec.get("val_ratio") or 0.0) if spec.get("cv_folds", 5) <= 1 else 0.0
    strategy = spec.get("strategy", "stratified")
    target = spec.get("target")
    order: List[int]
    if strategy == "time" and spec.get("time_column"):
        col = spec["time_column"]
        # oldest first: test is the most recent slice, validation the slice before it
        order = sorted(range(n), key=lambda i: (rows[i].get(col) is None, str(rows[i].get(col))))
        return _cut(order, test_ratio, val_ratio, from_end=True)
    if strategy == "group" and spec.get("group_column"):
        col = spec["group_column"]
        groups: Dict[str, List[int]] = {}
        for i, r in enumerate(rows):
            groups.setdefault(str(r.get(col)), []).append(i)
        keys = sorted(groups)
        rng.shuffle(keys)
        labels = [""] * n
        done = 0
        for k in keys:  # whole groups go to one partition (no leakage between them)
            part = "test" if done < round(n * test_ratio) else (
                "validation" if done < round(n * test_ratio) + round((n - round(n * test_ratio)) * val_ratio) else "train")
            for i in groups[k]:
                labels[i] = part
            done += len(groups[k])
        return labels
    if strategy == "stratified" and target:
        by_label: Dict[str, List[int]] = {}
        for i, r in enumerate(rows):
            by_label.setdefault(str(r.get(target)), []).append(i)
        labels = [""] * n
        for key in sorted(by_label):
            idx = by_label[key][:]
            rng.shuffle(idx)
            for i, part in zip(idx, _cut(idx, test_ratio, val_ratio)):
                labels[i] = part
        return labels
    order = list(range(n))
    rng.shuffle(order)
    labels = [""] * n
    for i, part in zip(order, _cut(order, test_ratio, val_ratio)):
        labels[i] = part
    return labels


def _cut(order: List[int], test_ratio: float, val_ratio: float, from_end: bool = False) -> List[str]:
    """Labels for `order` (positions, not row ids unless from_end): test first (or last), then validation."""
    n = len(order)
    t = round(n * test_ratio)
    v = round((n - t) * val_ratio)
    seq = ["test"] * t + ["validation"] * v + ["train"] * (n - t - v)
    if not from_end:
        return seq
    labels = [""] * n
    for pos, i in enumerate(order):  # oldest rows train, then validation, newest test
        labels[i] = seq[n - 1 - pos]
    return labels


def distribution(rows: List[Dict[str, Any]], labels: List[str], target: str) -> List[Dict[str, Any]]:
    """Label shares of the target in the real train and test partitions."""
    tr = Counter(str(r.get(target)) for r, p in zip(rows, labels) if p == "train" and r.get(target) is not None)
    te = Counter(str(r.get(target)) for r, p in zip(rows, labels) if p == "test" and r.get(target) is not None)
    ntr, nte = sum(tr.values()), sum(te.values())
    return [{"label": lab, "train": round(tr[lab] / ntr, 3) if ntr else 0.0, "test": round(te[lab] / nte, 3) if nte else 0.0}
            for lab in sorted(set(tr) | set(te))]
