"""Fill a teacher-designed schema with synthetic rows (Faker + numpy), proposal section 3."""
import numpy as np
import pandas as pd
from faker import Faker

_fk_en = Faker("en_US")
try:
    _fk_bn = Faker("bn_BD")
except Exception:  # very old Faker
    _fk_bn = _fk_en

BN_CITIES = ["ঢাকা", "চট্টগ্রাম", "খুলনা", "রাজশাহী", "সিলেট", "বরিশাল", "রংপুর", "ময়মনসিংহ", "কুমিল্লা", "গাজীপুর"]
EN_CITIES = ["Dhaka", "Chattogram", "Khulna", "Rajshahi", "Sylhet", "Barishal", "Rangpur", "Mymensingh", "Cumilla", "Gazipur"]


def _text(kind, n, rng):
    if kind == "name_bn":
        return [_fk_bn.name() for _ in range(n)]
    if kind == "city_en":
        return list(rng.choice(EN_CITIES, n))
    if kind == "city_bn":
        return list(rng.choice(BN_CITIES, n))
    if kind == "company":
        return [_fk_en.company() for _ in range(n)]
    if kind == "phone":
        return ["01" + "".join(str(d) for d in rng.integers(0, 10, 9)) for _ in range(n)]
    if kind == "email":
        return [_fk_en.email() for _ in range(n)]
    if kind == "sentence":
        return [_fk_en.sentence(nb_words=6) for _ in range(n)]
    return [_fk_en.name() for _ in range(n)]


def fill_table(schema: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    Faker.seed(seed)
    n = int(min(max(int(schema.get("n_rows", 150)), 60), 400))
    data, seen = {}, set()
    for col in schema["columns"]:
        name = str(col["name"]).strip()
        if not name or name in seen:
            continue
        seen.add(name)
        t = col.get("type", "text")
        if t == "int":
            lo, hi = int(col.get("min", 0)), int(col.get("max", 100))
            data[name] = rng.integers(min(lo, hi), max(lo, hi) + 1, n)
        elif t == "float":
            lo, hi = float(col.get("min", 0)), float(col.get("max", 1))
            data[name] = np.round(rng.uniform(min(lo, hi), max(lo, hi), n), 2)
        elif t == "category":
            vals = [str(v) for v in col.get("values", [])] or ["A", "B", "C"]
            w = rng.dirichlet(np.ones(len(vals)) * 2)
            data[name] = rng.choice(vals, n, p=w)
        elif t == "date":
            s = pd.Timestamp(col.get("start", "2023-01-01"))
            e = pd.Timestamp(col.get("end", "2025-12-31"))
            if e <= s:
                e = s + pd.Timedelta(days=365)
            days = rng.integers(0, (e - s).days + 1, n)
            data[name] = (s + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
        elif t == "bool":
            data[name] = rng.random(n) < float(col.get("p_true", 0.5))
        elif t == "id":
            data[name] = [f"{col.get('prefix', 'ID')}{i:05d}" for i in range(1, n + 1)]
        else:
            data[name] = _text(col.get("faker", "name_en"), n, rng)
    df = pd.DataFrame(data)
    # a few missing values in up to two non-id columns (realism)
    cand = [c["name"] for c in schema["columns"] if c.get("type") in ("int", "float", "category") and c["name"] in df]
    for c in list(rng.choice(cand, min(2, len(cand)), replace=False)) if cand else []:
        mask = rng.random(n) < 0.03
        df[c] = df[c].astype(object).where(~mask, None)
        if schema_type(schema, c) in ("int", "float"):
            df[c] = pd.to_numeric(df[c])
    return df


def schema_type(schema, name):
    for c in schema["columns"]:
        if c["name"] == name:
            return c.get("type")
    return None


def valid_schema(s) -> bool:
    return (isinstance(s, dict) and isinstance(s.get("columns"), list) and 4 <= len(s["columns"]) <= 14
            and all(isinstance(c, dict) and "name" in c for c in s["columns"]))
