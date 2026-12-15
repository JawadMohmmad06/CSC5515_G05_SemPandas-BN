"""Build the candidate table library for the human test set (SemPandas-BN-Human).

Two kinds of tables, all from topics that are NOT among the 30 synthetic training domains,
and none containing real personal data:
  * REAL public tables: Wikipedia (CC BY-SA 4.0) and World Bank Open Data (CC BY 4.0)
  * SYNTHETIC tables: hand-written column designs (no language model), filled by Faker/numpy
    with the same generator as the training data (tables.py); all names/numbers are fake.

No question is created here. Questions are written by the author in annotate.py.
Output: human_set_library/<id>.csv + human_set_library/library.json (title, topic, source, licence)
Run:    python build_library.py
"""
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "human_set_library"
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "SemPandasBN-research/0.1 (academic NLP course project)"}
CATALOG = []


def save(tid, df, title, topic, source, licence, kind):
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    df.to_csv(OUT / f"{tid}.csv", index=False)
    CATALOG.append({"id": tid, "title": title, "topic": topic, "kind": kind, "source": source, "licence": licence,
                    "rows": len(df), "columns": [str(c) for c in df.columns]})
    print(f"  {tid:32} {len(df):4} rows  {df.shape[1]} cols  ({kind})")


# ---------------------------------------------------------------- Wikipedia

def wiki_tables(title):
    url = "https://en.wikipedia.org/w/index.php?title=" + urllib.parse.quote(title) + "&action=render"
    html = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read().decode()
    return pd.read_html(io.StringIO(html)), "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


def clean(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(dict.fromkeys(str(x) for x in c if not str(x).startswith("Unnamed"))) for c in df.columns]
    df.columns = [re.sub(r"\[.*?\]", "", str(c)).replace("\xa0", " ").strip() for c in df.columns]
    drop = [c for c in df.columns if re.search(r"^(image|map|coordinates|ref|refs|ref\.|reference\(s\)|references?|notes?|photo|flag|website)$", c, re.I)]
    df = df.drop(columns=drop)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.replace("\xa0", " ").str.strip()
            df[c] = s.where(~s.isin(["nan", "—", "-", "–", ""]), None)
            months = df[c].str.contains(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", regex=True, na=False)
            if df[c].notna().sum() and months.sum() >= 0.8 * df[c].notna().sum():
                d = pd.to_datetime(df[c], errors="coerce", format="mixed", dayfirst=True)
                if d.notna().sum() >= 0.8 * df[c].notna().sum():
                    df[c] = d.dt.strftime("%Y-%m-%d")
                    continue
            num = pd.to_numeric(df[c].str.replace(",", "", regex=False).str.replace(r"^(\d+(\.\d+)?)\s.*$", r"\1", regex=True),
                                errors="coerce")
            if df[c].notna().sum() and num.notna().sum() >= 0.9 * df[c].notna().sum():
                df[c] = num
    return df.loc[:, ~df.columns.duplicated()]


def pick(tables, must):
    cands = [t for t in tables if all(any(m.lower() in str(c).lower() for c in t.columns) for m in must)]
    if not cands:
        raise ValueError(f"no table with columns {must}")
    return cands


WIKI = [
    ("wiki_districts", "Districts of Bangladesh", "List of districts of Bangladesh", ["District", "Area"], "geography / district statistics"),
    ("wiki_universities", "Universities in Bangladesh", "List of universities in Bangladesh", ["University", "Established"], "higher education institutions"),
    ("wiki_rivers", "Rivers of Bangladesh", "List of rivers of Bangladesh", ["River", "length"], "rivers and geography"),
    ("wiki_national_parks", "National parks of Bangladesh", "List of national parks of Bangladesh", ["Name", "Area"], "protected areas / environment"),
    ("wiki_tall_buildings", "Tallest buildings in Bangladesh", "List of tallest buildings in Bangladesh", ["Name", "Floors"], "buildings / urban development"),
    ("wiki_films", "Highest-grossing Bangladeshi films", "List of highest-grossing Bangladeshi films", ["Title", "gross"], "film industry"),
    ("wiki_cities", "Cities of Bangladesh (population)", "List of cities and towns in Bangladesh", ["City", "Population"], "cities / population"),
    ("wiki_divisions", "Divisions of Bangladesh", "Divisions of Bangladesh", ["Division", "Capital"], "administrative divisions"),
    ("wiki_power_stations", "Power stations in Bangladesh", "List of power stations in Bangladesh", ["capacity"], "energy / power generation"),
]


def build_wiki():
    print("Wikipedia (CC BY-SA 4.0):")
    for tid, title, page, must, topic in WIKI:
        try:
            tables, url = wiki_tables(page)
            cands = [clean(t) for t in pick(tables, must)]
            if tid in ("wiki_universities", "wiki_power_stations"):
                # several sub-tables (public/private, by fuel type): stack them, keep shared columns
                base = cands[0].columns
                df = pd.concat([c[[x for x in base if x in c.columns]] for c in cands], ignore_index=True)
                df = df.loc[:, df.notna().mean() > 0.5]
            else:
                df = max(cands, key=lambda d: d.size)
            save(tid, df.head(300), title, topic, url, "CC BY-SA 4.0 (Wikipedia)", "real")
            time.sleep(0.5)
        except Exception as e:
            print(f"  {tid}: skipped ({e})", file=sys.stderr)


# ---------------------------------------------------------------- World Bank

COUNTRIES = "BGD;IND;PAK;NPL;LKA;BTN;MDV;AFG"
WB = [
    ("wb_health", "South Asia health indicators 2000-2023", "public health (country level)",
     {"SP.DYN.LE00.IN": "life_expectancy", "SP.DYN.IMRT.IN": "infant_mortality_per_1000",
      "SP.DYN.TFRT.IN": "fertility_rate", "SH.STA.MMRT": "maternal_mortality_per_100k"}),
    ("wb_digital_energy", "South Asia electricity, mobile and internet 2000-2023", "digital access / energy access",
     {"EG.ELC.ACCS.ZS": "electricity_access_pct", "IT.NET.USER.ZS": "internet_users_pct",
      "IT.CEL.SETS.P2": "mobile_subscriptions_per_100"}),
    ("wb_education", "South Asia education indicators 2000-2023", "education statistics (country level)",
     {"SE.PRM.ENRR": "primary_enrollment_gross_pct", "SE.SEC.ENRR": "secondary_enrollment_gross_pct",
      "SE.ADT.LITR.ZS": "adult_literacy_pct"}),
    ("wb_economy", "South Asia economy indicators 2000-2023", "macro-economy",
     {"NY.GDP.PCAP.CD": "gdp_per_capita_usd", "FP.CPI.TOTL.ZG": "inflation_pct",
      "SL.UEM.TOTL.ZS": "unemployment_pct", "NE.EXP.GNFS.ZS": "exports_pct_gdp"}),
    ("wb_environment", "South Asia population and environment 2000-2023", "population / environment",
     {"SP.POP.TOTL": "population", "SP.URB.TOTL.IN.ZS": "urban_population_pct",
      "AG.LND.FRST.ZS": "forest_area_pct", "EN.POP.DNST": "people_per_km2"}),
]


def wb_series(code):
    url = (f"https://api.worldbank.org/v2/country/{COUNTRIES}/indicator/{code}"
           f"?format=json&date=2000:2023&per_page=2000")
    for attempt in range(4):
        try:
            data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read())
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))
    return {(r["country"]["value"], int(r["date"])): r["value"] for r in (data[1] or [])}


def build_wb():
    print("World Bank Open Data (CC BY 4.0):")
    for tid, title, topic, ind in WB:
        try:
            cols = {name: wb_series(code) for code, name in ind.items()}
            keys = sorted(set().union(*[set(v) for v in cols.values()]))
            df = pd.DataFrame([{"country": k[0], "year": k[1], **{n: cols[n].get(k) for n in cols}} for k in keys])
            df = df.dropna(subset=list(cols), how="all")
            for n in cols:
                df[n] = df[n].round(2)
            save(tid, df, title, topic, "https://data.worldbank.org (indicators: " + ", ".join(ind) + ")",
                 "CC BY 4.0 (World Bank)", "real")
        except Exception as e:
            print(f"  {tid}: skipped ({e})", file=sys.stderr)


# ---------------------------------------------------------------- synthetic (hand-written designs)

def C(name, typ, **kw):
    return {"name": name, "type": typ, **kw}


DIV = ["Dhaka", "Chattogram", "Khulna", "Rajshahi", "Sylhet", "Barishal", "Rangpur", "Mymensingh"]
SYN = [
    ("syn_tcb_beneficiaries", "TCB family-card beneficiaries (fake people)", "food subsidy / TCB family card", 220, [
        C("card_no", "id", prefix="TCB"), C("জেলা", "category", values=["ঢাকা", "গাজীপুর", "নারায়ণগঞ্জ", "কুমিল্লা", "ময়মনসিংহ"]),
        C("ward", "category", values=["২১ নং ওয়ার্ড", "২২ নং ওয়ার্ড", "৫ নং ওয়ার্ড", "১২ নং ওয়ার্ড"]),
        C("নাম", "text", faker="name_bn"), C("pesha", "category", values=["চাকুরিজীবী", "কৃষক", "শ্রমিক", "গৃহিণী", "রিকশাচালক", "দিনমজুর"]),
        C("family_member", "int", min=1, max=9), C("jonmo_tarikh", "date", start="1950-01-01", end="2004-12-31"),
        C("monthly_income", "int", min=4000, max=30000), C("card_active", "bool", p_true=0.85),
        C("last_pickup", "date", start="2025-01-01", end="2025-11-30")]),
    ("syn_brick_kiln", "Brick kiln monthly production", "brick kiln production", 180, [
        C("kiln_name", "category", values=["Mayer Doa Bricks", "Bhai Bhai Bricks", "Sonali Bricks", "Taj Bricks", "MBR Bricks", "Al-Amin Bricks"]),
        C("upazila", "category", values=["Savar", "Keraniganj", "Dhamrai", "Narsingdi Sadar", "Gazipur Sadar"]),
        C("mash", "date", start="2023-11-01", end="2025-04-30"), C("int_utpadon", "int", min=80000, max=600000),
        C("কয়লা_টন", "float", min=50, max=400), C("sromik_sonkhya", "int", min=40, max=220),
        C("dam_per_1000", "int", min=9000, max=14000), C("environment_clearance", "bool", p_true=0.6)]),
    ("syn_ramadan_bazar", "Ramadan bazar daily prices", "Ramadan market prices", 240, [
        C("tarikh", "date", start="2025-03-01", end="2025-03-30"), C("bazar", "category", values=["Karwan Bazar", "Mohammadpur Krishi Market", "Jatrabari", "Mirpur 1", "New Market"]),
        C("পণ্য", "category", values=["ছোলা", "খেজুর", "চিনি", "সয়াবিন তেল", "পেঁয়াজ", "বেগুন", "মসুর ডাল", "মুরগি"]),
        C("unit", "category", values=["kg", "litre"]), C("dam_taka", "int", min=40, max=900), C("ager_soptaher_dam", "int", min=40, max=900),
        C("supply_level", "category", values=["কম", "স্বাভাবিক", "বেশি"])]),
    ("syn_courier_parcels", "Courier parcel deliveries", "courier / parcel delivery", 260, [
        C("parcel_id", "id", prefix="PCL"), C("booking_date", "date", start="2025-06-01", end="2025-09-30"),
        C("from_hub", "category", values=DIV[:5]), C("to_district", "category", values=["Bogura", "Cumilla", "Jashore", "Noakhali", "Pabna", "Dinajpur", "Feni", "Tangail"]),
        C("ojon_kg", "float", min=0.2, max=25), C("delivery_charge", "int", min=60, max=650), C("cod_amount", "int", min=0, max=15000),
        C("status", "category", values=["Delivered", "Returned", "In transit", "Cancelled"]), C("din_lagse", "int", min=1, max=8)]),
    ("syn_coaching_center", "Coaching center student fees", "coaching center / tuition fees", 150, [
        C("roll", "id", prefix="CC"), C("শিক্ষার্থীর_নাম", "text", faker="name_bn"), C("batch", "category", values=["SSC-26 Science", "SSC-26 Commerce", "HSC-26 Science", "Admission-25"]),
        C("branch", "category", values=["Farmgate", "Mirpur", "Uttara", "Dhanmondi"]), C("monthly_fee", "int", min=1500, max=6000),
        C("due_taka", "int", min=0, max=12000), C("attendance_pct", "float", min=40, max=100), C("model_test_marks", "int", min=20, max=100),
        C("admission_date", "date", start="2024-07-01", end="2025-08-31")]),
    ("syn_flat_rent", "Dhaka flat rent listings", "housing / flat rent", 200, [
        C("listing_id", "id", prefix="FL"), C("elaka", "category", values=["Mirpur", "Mohammadpur", "Uttara", "Bashundhara", "Dhanmondi", "Badda", "Rampura"]),
        C("bedroom", "int", min=1, max=4), C("bathroom", "int", min=1, max=4), C("size_sqft", "int", min=450, max=2200),
        C("ভাড়া", "int", min=8000, max=65000), C("service_charge", "int", min=0, max=6000), C("lift", "bool", p_true=0.55),
        C("family_only", "bool", p_true=0.7), C("available_from", "date", start="2025-07-01", end="2026-01-31")]),
    ("syn_poultry_farm", "Poultry farm daily egg production", "poultry / layer farm", 210, [
        C("tarikh", "date", start="2025-05-01", end="2025-08-31"), C("farm", "category", values=["Rahman Poultry", "Nabil Agro", "Sabuj Layer Farm"]),
        C("shed", "category", values=["A", "B", "C", "D"]), C("murgi_sonkhya", "int", min=800, max=3000), C("dim_utpadon", "int", min=500, max=2800),
        C("feed_kg", "float", min=80, max=330), C("mrittu", "int", min=0, max=12), C("dim_dam_hali", "int", min=38, max=55)]),
    ("syn_blood_donation", "Blood donation camp records (fake donors)", "blood donation camp", 170, [
        C("donor_id", "id", prefix="BD"), C("donor_name", "text", faker="name_en"), C("blood_group", "category", values=["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]),
        C("boyosh", "int", min=18, max=58), C("ojon_kg", "int", min=48, max=95), C("camp", "category", values=["DU TSC", "BUET", "Chittagong College", "RU", "SUST"]),
        C("donation_date", "date", start="2024-01-01", end="2025-10-31"), C("hemoglobin", "float", min=11.5, max=17.5), C("first_time", "bool", p_true=0.35)]),
    ("syn_flood_relief", "Flood relief distribution", "flood relief / disaster response", 190, [
        C("tarikh", "date", start="2024-08-20", end="2024-09-30"), C("জেলা", "category", values=["ফেনী", "নোয়াখালী", "কুমিল্লা", "লক্ষ্মীপুর", "চট্টগ্রাম", "সিলেট"]),
        C("union", "category", values=["Fulgazi", "Parshuram", "Chhagalnaiya", "Begumganj", "Senbag", "Chauddagram"]),
        C("songstha", "category", values=["Red Crescent", "BRAC", "Army", "Local volunteers", "Upazila administration"]),
        C("poribar_sonkhya", "int", min=20, max=900), C("chal_kg", "int", min=100, max=9000), C("pani_litre", "int", min=0, max=5000),
        C("food_pack", "int", min=0, max=1200), C("medical_camp", "bool", p_true=0.3)]),
    ("syn_launch_tickets", "Sadarghat launch ticket sales", "river launch / ferry tickets", 230, [
        C("journey_date", "date", start="2025-03-15", end="2025-04-15"), C("launch", "category", values=["MV Sundarban-10", "MV Parabat-12", "MV Kirtonkhola-2", "MV Adventure-9"]),
        C("route", "category", values=["Dhaka-Barishal", "Dhaka-Bhola", "Dhaka-Patuakhali", "Dhaka-Chandpur"]),
        C("class", "category", values=["Deck", "Single cabin", "Double cabin", "VIP"]), C("ticket_sonkhya", "int", min=1, max=120),
        C("dam_per_ticket", "int", min=300, max=8000), C("online_booking", "bool", p_true=0.4)]),
    ("syn_tangail_saree", "Tangail handloom saree sales", "handloom / saree sales", 200, [
        C("invoice", "id", prefix="TS"), C("bikri_tarikh", "date", start="2024-09-01", end="2025-04-30"),
        C("saree_type", "category", values=["জামদানি", "সুতি তাঁত", "হাফ সিল্ক", "বালুচরি", "সফট সিল্ক"]),
        C("tati", "category", values=["Pathrail", "Bajitpur", "Karatia", "Delduar"]), C("poriman", "int", min=1, max=40),
        C("dam_per_piece", "int", min=900, max=18000), C("customer_type", "category", values=["Retail", "Wholesale", "Online", "Export"]),
        C("utsob", "category", values=["Puja", "Eid", "Pohela Boishakh", "None"])]),
    ("syn_mobile_repair", "Mobile servicing shop jobs", "mobile phone repair shop", 180, [
        C("job_no", "id", prefix="MR"), C("receive_date", "date", start="2025-01-01", end="2025-10-31"),
        C("brand", "category", values=["Samsung", "Xiaomi", "Realme", "Oppo", "Vivo", "iPhone", "Symphony", "Walton"]),
        C("problem", "category", values=["Display vanga", "Charging problem", "Battery", "Software", "Pani dhukse", "Speaker"]),
        C("parts_cost", "int", min=0, max=9000), C("service_charge", "int", min=150, max=1500), C("technician", "category", values=["Rasel", "Sohag", "Jewel", "Mithun"]),
        C("ready_days", "int", min=0, max=7), C("warranty", "bool", p_true=0.25)]),
    ("syn_mosque_donation", "Mosque and madrasa donation collection", "religious institution donations", 160, [
        C("rashid_no", "id", prefix="DN"), C("tarikh", "date", start="2024-06-01", end="2025-06-30"),
        C("protishthan", "category", values=["Baitul Aman Masjid", "Darul Ulum Madrasa", "Jame Masjid", "Noorani Hafizia Madrasa"]),
        C("dan_er_dhoron", "category", values=["যাকাত", "সদকা", "ফিতরা", "নির্মাণ ফান্ড", "সাধারণ দান"]),
        C("amount", "int", min=100, max=100000), C("payment", "category", values=["Cash", "bKash", "Nagad", "Bank"]),
        C("prabashi", "bool", p_true=0.2)]),
    ("syn_gym_membership", "Gym membership records", "fitness / gym membership", 170, [
        C("member_id", "id", prefix="GM"), C("join_date", "date", start="2023-01-01", end="2025-09-30"),
        C("package", "category", values=["Monthly", "Quarterly", "Half-yearly", "Yearly"]), C("lingo", "category", values=["Male", "Female"]),
        C("boyosh", "int", min=16, max=65), C("ojon_shuru_kg", "float", min=45, max=120), C("ojon_ekhon_kg", "float", min=45, max=115),
        C("fee_paid", "int", min=1500, max=24000), C("personal_trainer", "bool", p_true=0.3), C("branch", "category", values=["Gulshan", "Mirpur DOHS", "Uttara"])]),
    ("syn_digital_center", "Union digital center services", "union digital center e-services", 220, [
        C("seba_id", "id", prefix="UDC"), C("tarikh", "date", start="2025-01-01", end="2025-09-30"),
        C("union_porishod", "category", values=["Baliadi", "Charmuguria", "Kashiani", "Sujanagar", "Rajapur"]),
        C("seba", "category", values=["জন্ম নিবন্ধন", "পাসপোর্ট আবেদন", "বিদ্যুৎ বিল", "ভূমি খাজনা", "চাকরির আবেদন", "ছবি প্রিন্ট"]),
        C("fee", "int", min=10, max=500), C("udyokta", "category", values=["Abdul Karim", "Shirin Akter", "Mahmud Hasan"]),
        C("somoy_minute", "int", min=3, max=60), C("nari_sebagrohita", "bool", p_true=0.45)]),
]


def build_syn():
    sys.path.insert(0, str(HERE))
    from tables import fill_table
    print("Synthetic (hand-written designs, fake values):")
    for i, (tid, title, topic, n, cols) in enumerate(SYN):
        df = fill_table({"n_rows": n, "columns": cols}, seed=900 + i)
        save(tid, df, title, topic, "generated by build_library.py (Faker + numpy, hand-written schema)",
             "own synthetic data (free to use)", "synthetic")


if __name__ == "__main__":
    build_wiki()
    build_wb()
    build_syn()
    json.dump(CATALOG, open(OUT / "library.json", "w"), indent=1, ensure_ascii=False)
    print(f"{len(CATALOG)} tables -> {OUT}")
