
import io, re, json, zipfile, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Gunakan tema Plotly terang secara eksplisit agar grafik konsisten di semua browser.
px.defaults.template = "plotly_white"

st.set_page_config(
    page_title="LaptopHub | Data Intelligence",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- THEME: CONSISTENT LIGHT SURFACE IN ANY STREAMLIT THEME ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root {
  color-scheme: light !important;
  --ink:#202a35; --muted:#647184; --line:#e2e8f0; --paper:#ffffff;
  --canvas:#f4f6f9; --accent:#2563a6; --accent-soft:#edf4fb;
}
html, body, [class*="css"], [data-testid="stAppViewContainer"] {
  font-family:'DM Sans',sans-serif !important; color:var(--ink) !important;
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] { background:var(--canvas) !important; color:var(--ink) !important; }
.block-container {padding-top:1.35rem !important;padding-bottom:2.5rem !important;max-width:1440px !important;}
[data-testid="stHeader"] {background:rgba(244,246,249,.96) !important;}
[data-testid="stToolbar"] {background:transparent !important;}
/* Force readable text even when Streamlit is configured to Dark or System. */
.stApp p, .stApp span, .stApp label, .stApp li, .stApp small,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] { color:var(--ink) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp small {color:var(--muted) !important;}
.hero {padding:1.45rem 1.6rem;border:1px solid var(--line);border-radius:18px;background:#fff !important;color:#202a35 !important;margin-bottom:1rem;box-shadow:0 5px 18px rgba(24,39,56,.045);}
.hero h1 {font-weight:800;letter-spacing:-.8px;margin:0;font-size:1.95rem;color:#202a35 !important;}
.hero p {color:#647184 !important;margin:.4rem 0 0;font-size:.94rem;}
.eyebrow {text-transform:uppercase;letter-spacing:1.6px;font-size:.68rem;font-weight:800;color:#2563a6 !important;margin-bottom:.35rem;}
.kpi {background:#fff !important;border:1px solid var(--line);border-radius:15px;padding:1.05rem 1.1rem;box-shadow:0 3px 12px rgba(24,39,56,.035);min-height:112px;}
.kpi .label {font-size:.76rem;color:#647184 !important;font-weight:700;}
.kpi .value {font-size:1.6rem;font-weight:800;color:#202a35 !important;margin-top:.3rem;overflow-wrap:anywhere;}
.kpi .hint {font-size:.74rem;color:#788596 !important;margin-top:.2rem;}
.section-title {font-weight:800;color:#202a35 !important;font-size:1.18rem;margin:.3rem 0 .15rem;}
.section-sub {color:#647184 !important;font-size:.86rem;margin-bottom:.85rem;}
.insight {border-left:4px solid #2563a6;background:#edf4fb !important;padding:.85rem 1rem;border-radius:0 11px 11px 0;color:#29445e !important;margin:.5rem 0 1rem;font-size:.9rem;}
.insight * {color:#29445e !important;}
.note {background:#fff8e9 !important;border:1px solid #f1dfb8;color:#72572b !important;border-radius:11px;padding:.8rem .95rem;font-size:.84rem;}
.note * {color:#72572b !important;}
.good {background:#edf7f0 !important;border:1px solid #d5eadb;color:#285c3b !important;border-radius:11px;padding:.8rem .95rem;font-size:.84rem;}
.good * {color:#285c3b !important;}
/* Metrics */
div[data-testid="stMetric"] {background:#fff !important;border:1px solid var(--line) !important;padding:14px 16px;border-radius:13px;box-shadow:none;}
div[data-testid="stMetric"] * {color:#202a35 !important;}
div[data-testid="stMetricLabel"] {color:#647184 !important;}
div[data-testid="stMetricValue"] {color:#202a35 !important;font-weight:800 !important;}
/* Navigation tabs: solid surface, dark labels, obvious selected state. */
.stTabs [data-baseweb="tab-list"] {gap:7px !important;background:#e9eef4 !important;padding:7px !important;border:1px solid #dce4ed !important;border-radius:13px !important;overflow-x:auto !important;}
.stTabs button[data-baseweb="tab"] {background:transparent !important;border:1px solid transparent !important;border-radius:9px !important;padding:10px 15px !important;color:#344252 !important;font-weight:700 !important;font-size:.88rem !important;opacity:1 !important;white-space:nowrap !important;}
.stTabs button[data-baseweb="tab"] * {color:#344252 !important;opacity:1 !important;font-weight:700 !important;}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {background:#fff !important;color:#174f7c !important;border-color:#cbd9e7 !important;box-shadow:0 2px 6px rgba(20,35,50,.09) !important;}
.stTabs button[data-baseweb="tab"][aria-selected="true"] * {color:#174f7c !important;}
.stTabs [data-baseweb="tab-highlight"] {background:#2563a6 !important;height:3px !important;}
/* Sidebar is intentionally light too, so it never depends on app theme. */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {background:#fff !important;color:#202a35 !important;border-right:1px solid #e2e8f0 !important;}
[data-testid="stSidebar"] * {color:#202a35 !important;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#647184 !important;}
[data-testid="stSidebar"] hr {border-color:#e2e8f0 !important;}
/* Inputs, multiselect chips, select menus, sliders, expander. */
.stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div, .stApp [data-baseweb="textarea"] > div {
 background:#fff !important;color:#202a35 !important;border-color:#cbd5e1 !important;
}
.stApp input, .stApp textarea { -webkit-text-fill-color:#202a35 !important; }
.stApp [data-baseweb="select"] *, .stApp [data-baseweb="popover"] *,
.stApp [role="listbox"] *, .stApp [role="option"] {color:#202a35 !important;}
.stApp [data-baseweb="tag"] {background:#e8f1fa !important;border:1px solid #c8d9eb !important;}
.stApp [data-baseweb="tag"] * {color:#174f7c !important;}
.stApp [data-testid="stExpander"] {background:#fff !important;border:1px solid #dce4ed !important;border-radius:13px !important;overflow:hidden;}
.stApp [data-testid="stExpander"] summary {background:#fff !important;color:#202a35 !important;font-weight:700 !important;}
.stApp [data-testid="stExpander"] summary * {color:#202a35 !important;}
.stApp [data-testid="stSlider"] * {color:#344252 !important;}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button {border-radius:9px !important;font-weight:700 !important;border:1px solid #cbd5e1 !important;background:#fff !important;color:#244c70 !important;}
.stButton>button:hover, .stDownloadButton>button:hover, [data-testid="stFormSubmitButton"] button:hover {border-color:#8daec9 !important;background:#f1f6fb !important;color:#183e60 !important;}
.stButton>button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {background:#285f91 !important;color:#fff !important;border-color:#285f91 !important;}
[data-testid="stDataFrame"], [data-testid="stTable"] {background:#fff !important;border:1px solid var(--line) !important;border-radius:11px !important;overflow:hidden;}
[data-testid="stPlotlyChart"] {background:#fff !important;border:1px solid var(--line) !important;border-radius:13px !important;padding:8px !important;min-height:350px;display:flex;align-items:center;}
[data-testid="stPlotlyChart"] > div {width:100% !important;background:#fff !important;}
[data-testid="stPlotlyChart"] iframe {background:#fff !important;}
hr {border-color:var(--line) !important;}
@media (max-width:760px) {
 .block-container {padding-left:1rem !important;padding-right:1rem !important;}
 .hero h1 {font-size:1.55rem;}
 .stTabs button[data-baseweb="tab"] {padding:8px 10px !important;font-size:.8rem !important;}
}
</style>
""", unsafe_allow_html=True)

# ---------- HELPERS ----------
BRAND_ALIASES = {
    "acer":"Acer","asus":"ASUS","apple":"Apple","axioo":"Axioo",
    "dell":"Dell","huawei":"Huawei","hp":"HP","lenovo":"Lenovo","msi":"MSI"
}
MODEL_BRAND = {
    "Aspire 5":"Acer","Nitro 5":"Acer","Swift 3":"Acer","TravelMate P2":"Acer",
    "TUF Gaming F15":"ASUS","VivoBook 14":"ASUS","VivoBook 15":"ASUS","ZenBook 14":"ASUS",
    "MacBook Air M1":"Apple","MacBook Air M2":"Apple","MacBook Pro 13 2020":"Apple",
    "MyBook Hype 5":"Axioo","Pongo 725":"Axioo","Slimbook 14":"Axioo",
    "G15":"Dell","Inspiron 14":"Dell","Latitude 5420":"Dell","Vostro 14":"Dell",
    "MateBook D14":"Huawei","MateBook D15":"Huawei",
    "EliteBook 840":"HP","Pavilion 14":"HP","ProBook 440":"HP","Victus 15":"HP",
    "IdeaPad Slim 3":"Lenovo","ThinkBook 14":"Lenovo","ThinkPad E14":"Lenovo","ThinkPad T14":"Lenovo",
    "GF63 Thin":"MSI","Modern 14":"MSI","Prestige 14":"MSI"
}
TEXT_COLS = ["brand","model","processor","storage_type","gpu","condition","category","target_usage","warranty","description"]
NUM_COLS = ["ram_gb","storage_gb","screen_inches","price","stock","year","battery_health_pct"]
MODEL_FEATURES = ["brand","processor","ram_gb","storage_gb","storage_type","gpu","screen_inches","condition","category","target_usage","year"]
INVENTORY_REQUIRED = ["sku","brand","model","processor","ram_gb","storage_gb","storage_type","gpu","screen_inches","condition","category","target_usage","price","stock","year"]
TRANSACTION_REQUIRED = ["transaction_id","sku","brand","payment_method","sales_channel","customer_city","transaction_status","salesperson","unit_cost","unit_selling_price","quantity_sold","discount_pct","transaction_date"]

def normalize_sku(series):
    s = series.astype("string").str.strip().str.upper().str.replace(" ","-",regex=False)
    return s.str.replace(r"^LP-(\d+)$",lambda m:"LP-"+m.group(1).zfill(5),regex=True)

def clean_inventory(raw):
    d = raw.copy()
    d.columns = d.columns.str.strip().str.lower()
    missing = [c for c in INVENTORY_REQUIRED if c not in d.columns]
    if missing:
        raise ValueError("Kolom inventory belum lengkap: " + ", ".join(missing))
    for c in TEXT_COLS:
        if c in d.columns:
            d[c] = d[c].astype("string").str.strip().str.replace(r"\s+"," ",regex=True)
    d["sku"] = normalize_sku(d["sku"])
    d["brand_input"] = d["brand"].astype("string").str.strip()
    d["brand_normalized"] = d["brand_input"].str.casefold().map(BRAND_ALIASES)
    d["brand_from_model"] = d["model"].map(MODEL_BRAND)
    d["brand_model_status"] = "Needs manual review"
    match = d["brand_from_model"].notna() & d["brand_normalized"].eq(d["brand_from_model"])
    mismatch = d["brand_from_model"].notna() & d["brand_normalized"].ne(d["brand_from_model"])
    d.loc[match,"brand_model_status"] = "Match"
    d.loc[mismatch,"brand_model_status"] = "Corrected from model reference"
    d["brand"] = d["brand_from_model"].fillna(d["brand_normalized"]).fillna("Unknown")
    d["condition"] = d["condition"].replace({"NEW":"New","used-good":"Used - Good","Second":"Used - Good","Refurb":"Refurbished"})
    d["storage_type"] = d["storage_type"].replace({"ssd":"SSD","Nvme":"NVMe SSD","Hard Disk":"HDD"})
    d["category"] = d["category"].replace({"business laptop":"Business","Gaming ":"Gaming"})
    # Indonesian currency convention for price
    d["price"] = (d["price"].astype("string").str.replace(r"(?i)rp","",regex=True)
                  .str.replace(" ","",regex=False).str.replace(".","",regex=False).str.replace(",",".",regex=False))
    d["price"] = pd.to_numeric(d["price"],errors="coerce")
    for c in ["ram_gb","storage_gb","screen_inches","stock","year","battery_health_pct"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c].astype("string").str.replace(r"(?i)gb|unit|%","",regex=True).str.strip(),errors="coerce")
    d.loc[(d["price"]<2_000_000)|(d["price"]>9_000_000),"price"] = np.nan
    d.loc[(d["stock"]<0)|(d["stock"]>10),"stock"] = np.nan
    d.loc[~d["ram_gb"].isin([4,8,16,32]),"ram_gb"] = np.nan
    d.loc[(d["storage_gb"]<128)|(d["storage_gb"]>1000),"storage_gb"] = np.nan
    if "battery_health_pct" in d:
        d.loc[~d["battery_health_pct"].between(0,100),"battery_health_pct"] = np.nan
    d.loc[~d["year"].between(2024,2026),"year"] = np.nan
    d.loc[~d["screen_inches"].between(10,20),"screen_inches"] = np.nan
    d = d.dropna(subset=["sku"])
    agg = {c:"first" for c in d.columns if c not in ["sku"]}
    for c in ["ram_gb","storage_gb","screen_inches","price","year","battery_health_pct"]:
        if c in agg: agg[c] = "median"
    if "stock" in agg: agg["stock"] = "max"
    d = d.groupby("sku",as_index=False).agg(agg)
    for c in NUM_COLS:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c],errors="coerce")
            if d[c].notna().any(): d[c] = d[c].fillna(d[c].median())
    for c in TEXT_COLS:
        if c in d.columns:
            d[c] = d[c].fillna("Unknown").replace("","Unknown")
    for c in ["stock","ram_gb","storage_gb","year"]:
        if c in d.columns: d[c] = d[c].round()
    d["stock"] = d["stock"].clip(lower=0)
    return d

def clean_transactions(raw, inventory):
    d = raw.copy()
    d.columns = d.columns.str.strip().str.lower()
    missing = [c for c in TRANSACTION_REQUIRED if c not in d.columns]
    if missing:
        raise ValueError("Kolom transactions belum lengkap: " + ", ".join(missing))
    for c in ["sku","brand","payment_method","sales_channel","customer_city","transaction_status","salesperson"]:
        d[c] = d[c].astype("string").str.strip()
    d["sku"] = normalize_sku(d["sku"])
    d = d.dropna(subset=["transaction_id"]).drop_duplicates(subset=["transaction_id"],keep="first")
    d["transaction_status"] = d["transaction_status"].str.strip().str.lower().replace({
        "complete":"Completed","done":"Completed","completed":"Completed",
        "cancel":"Cancelled","cancelled":"Cancelled","return":"Returned","returned":"Returned","pending":"Pending"
    })
    for c in ["unit_cost","unit_selling_price"]:
        d[c] = (d[c].astype("string").str.replace(r"(?i)rp","",regex=True)
                .str.replace(" ","",regex=False).str.replace(".","",regex=False).str.replace(",",".",regex=False))
        d[c] = pd.to_numeric(d[c],errors="coerce")
    d["quantity_sold"] = pd.to_numeric(d["quantity_sold"],errors="coerce")
    d["discount_pct"] = pd.to_numeric(d["discount_pct"].astype("string").str.replace("%","",regex=False),errors="coerce")
    d["transaction_date"] = pd.to_datetime(d["transaction_date"],errors="coerce",dayfirst=True)
    d.loc[~d["quantity_sold"].between(1,50),"quantity_sold"] = np.nan
    for c in ["unit_cost","unit_selling_price"]:
        d.loc[(d[c]<=0)|(d[c]>100_000_000),c] = np.nan
    d.loc[~d["discount_pct"].between(0,100),"discount_pct"] = np.nan
    inv_brand = inventory.set_index("sku")["brand"]
    d["brand_input"] = d["brand"]
    d["brand_inventory_reference"] = d["sku"].map(inv_brand)
    d["brand"] = d["brand_inventory_reference"].fillna(d["brand"].astype("string").str.casefold().map(BRAND_ALIASES)).fillna("Unknown")
    return d

def build_analysis(inv, tx):
    merged = tx.merge(inv,on="sku",how="left",suffixes=("_transaction","_inventory"),indicator=True)
    matched = merged[merged["_merge"]=="both"].copy()
    completed = matched[matched["transaction_status"].eq("Completed")].copy()
    if "brand_inventory" not in completed.columns:
        completed["brand_inventory"] = completed["brand"]
    brand_stock = inv.groupby("brand",dropna=False)["stock"].sum().sort_values(ascending=False)
    price_stats = inv["price"].describe()
    stock_condition = inv.groupby("condition")["stock"].sum().sort_values(ascending=False)
    specs = ["brand_inventory","model","processor","ram_gb","storage_gb","gpu"]
    if len(completed):
        sold = completed.groupby(specs,dropna=False)["quantity_sold"].sum().sort_values(ascending=False).reset_index(name="units_sold")
    else:
        sold = pd.DataFrame(columns=specs+["units_sold"])
    ramdata = inv[["ram_gb","price"]].dropna()
    pearson = ramdata["ram_gb"].corr(ramdata["price"],method="pearson") if len(ramdata)>1 else np.nan
    spearman = ramdata["ram_gb"].corr(ramdata["price"],method="spearman") if len(ramdata)>1 else np.nan
    return merged, matched, completed, brand_stock, price_stats, stock_condition, sold, ramdata, pearson, spearman

def rupiah(x, decimals=0):
    if pd.isna(x): return "—"
    return "Rp" + f"{x:,.{decimals}f}".replace(",",".")
def kpi(label,value,hint=""):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>',unsafe_allow_html=True)
def section(title,sub=None):
    st.markdown(f'<div class="section-title">{title}</div>',unsafe_allow_html=True)
    if sub: st.markdown(f'<div class="section-sub">{sub}</div>',unsafe_allow_html=True)
def csv_download(df,name,label):
    st.download_button(label,data=df.to_csv(index=False).encode("utf-8-sig"),file_name=name,mime="text/csv")

def render_chart(fig):
    """Render Plotly charts with a fixed high-contrast palette, independent of Streamlit theme."""
    fig.update_layout(
        template="plotly_white", autosize=True,
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="DM Sans, sans-serif", color="#263445", size=12),
        title_font=dict(color="#202a35", size=15),
        legend=dict(font=dict(color="#344252"), bgcolor="rgba(255,255,255,0.88)"),
        margin=dict(l=12, r=16, t=28, b=12),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color="#202a35")),
    )
    fig.update_xaxes(color="#475569", title_font=dict(color="#344252"), tickfont=dict(color="#475569"), gridcolor="#e8edf3", zerolinecolor="#d7e0e9")
    fig.update_yaxes(color="#475569", title_font=dict(color="#344252"), tickfont=dict(color="#475569"), gridcolor="#e8edf3", zerolinecolor="#d7e0e9")
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"responsive": True, "displaylogo": False})

# ---------- DATASET PATHS ----------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
INVENTORY_PATH = DATA_DIR / "inventory.csv"
TRANSACTIONS_PATH = DATA_DIR / "transactions.csv"

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 💻 LaptopHub")
    st.caption("SMART INVENTORY • DATA INTELLIGENCE")
    st.markdown("---")
    st.markdown("### Dataset")
    mode = st.radio(
        "Pilih sumber data",
        ["Dataset Repository", "Upload Dataset", "Demo sintetis"],
        index=0,
        help="Dataset Repository membaca CSV secara otomatis dari folder dataset/ di repository."
    )
    inv_file = tx_file = None
    if mode == "Dataset Repository":
        st.success("Sumber data: repository lokal aplikasi")
        st.caption("dataset/inventory.csv")
        st.caption("dataset/transactions.csv")
    elif mode == "Upload Dataset":
        inv_file = st.file_uploader("Upload inventory.csv", type=["csv"], key="inv")
        tx_file = st.file_uploader("Upload transactions.csv", type=["csv"], key="tx")
        st.caption("Gunakan dua file CSV dengan skema kolom sesuai README.")
    else:
        st.info("Mode demo menggunakan data sintetis, bukan data operasional CV Mediasuja.")
    st.markdown("---")
    st.caption("Alur analisis")
    st.markdown("1. Data Understanding\n2. Data Cleaning\n3. Data Integration\n4. EDA & Business Insights\n5. Machine Learning\n6. Recommendations")

# ---------- DATA LOAD ----------
@st.cache_data(show_spinner=False)
def demo_data():
    rng = np.random.default_rng(42)
    brands = ["Lenovo","Acer","ASUS","Dell","HP","Apple","MSI","Axioo"]
    models = {"Lenovo":["ThinkPad E14","IdeaPad Slim 3","ThinkBook 14"],"Acer":["Aspire 5","Nitro 5","Swift 3"],"ASUS":["VivoBook 14","TUF Gaming F15","ZenBook 14"],"Dell":["Inspiron 14","Latitude 5420","G15"],"HP":["Pavilion 14","EliteBook 840","Victus 15"],"Apple":["MacBook Air M1","MacBook Air M2","MacBook Pro 13 2020"],"MSI":["Modern 14","GF63 Thin"],"Axioo":["MyBook Hype 5","Pongo 725"]}
    rows=[]
    for i in range(420):
        b = rng.choice(brands,p=[.2,.15,.15,.13,.12,.1,.08,.07])
        model = rng.choice(models[b])
        ram = int(rng.choice([4,8,16,32],p=[.08,.42,.38,.12]))
        storage = int(rng.choice([128,256,512,1000],p=[.08,.35,.45,.12]))
        price = int(np.clip(1_800_000 + ram*85000 + storage*1700 + rng.normal(0,450000),2_000_000,9_000_000))
        rows.append({"sku":f"LP-{i+1:05d}","brand":b,"model":model,"processor":rng.choice(["Intel Core i5","Intel Core i7","AMD Ryzen 5","Apple M1","Apple M2"]),
            "ram_gb":ram,"storage_gb":storage,"storage_type":rng.choice(["SSD","NVMe SSD"]),"gpu":rng.choice(["Integrated","NVIDIA GeForce GTX 1650","AMD Radeon"]),
            "screen_inches":rng.choice([14.0,15.6,13.3]),"condition":rng.choice(["Used - Good","Used - Fair","Used - Excellent","Refurbished"]),
            "category":rng.choice(["Business","Gaming","Ultrabook"]),"target_usage":rng.choice(["Office","Design","Gaming","Study"]),
            "price":price,"stock":int(rng.integers(0,11)),"year":int(rng.choice([2024,2025,2026])),"battery_health_pct":int(rng.integers(65,100)),
            "warranty":"30 days","description":"Demo synthetic laptop"})
    inv=pd.DataFrame(rows)
    tr=[]
    for i in range(650):
        sku=rng.choice(inv["sku"])
        product=inv.loc[inv["sku"]==sku].iloc[0]
        tr.append({"transaction_id":f"TRX-{i+1:05d}","sku":sku,"brand":product["brand"],"payment_method":rng.choice(["Transfer","Cash","QRIS"]),
            "sales_channel":rng.choice(["Offline","Marketplace","Website"]),"customer_city":rng.choice(["Jombang","Surabaya","Malang","Kediri"]),
            "transaction_status":rng.choice(["Completed","Completed","Completed","Cancelled","Pending"]),"salesperson":rng.choice(["Sales A","Sales B","Sales C"]),
            "unit_cost":product["price"]*.78,"unit_selling_price":product["price"],"quantity_sold":int(rng.integers(1,3)),
            "discount_pct":float(rng.choice([0,2,5,10])),"transaction_date":pd.Timestamp("2025-01-01")+pd.Timedelta(days=int(rng.integers(0,350)))})
    return inv,pd.DataFrame(tr)

@st.cache_data(show_spinner=False)
def load_repository_data(inventory_path, transactions_path, inventory_mtime, transactions_mtime):
    """Load repository CSV files. File timestamps participate in the cache key."""
    inventory_file = Path(inventory_path)
    transactions_file = Path(transactions_path)

    if not inventory_file.is_file():
        raise FileNotFoundError(
            f"File {inventory_file.name} tidak ditemukan. Pastikan file berada di folder dataset/ pada repository."
        )
    if not transactions_file.is_file():
        raise FileNotFoundError(
            f"File {transactions_file.name} tidak ditemukan. Pastikan file berada di folder dataset/ pada repository."
        )

    inventory = pd.read_csv(inventory_file, dtype="object")
    transactions = pd.read_csv(transactions_file, dtype="object")
    return inventory, transactions


raw_inv = raw_tx = None
load_error = None
try:
    if mode == "Dataset Repository":
        if not DATA_DIR.is_dir():
            raise FileNotFoundError(
                "Folder dataset/ belum ditemukan. Buat folder dataset/ sejajar dengan app.py, "
                "lalu letakkan inventory.csv dan transactions.csv di dalamnya."
            )
        inv_mtime = INVENTORY_PATH.stat().st_mtime_ns if INVENTORY_PATH.exists() else 0
        tx_mtime = TRANSACTIONS_PATH.stat().st_mtime_ns if TRANSACTIONS_PATH.exists() else 0
        raw_inv, raw_tx = load_repository_data(
            str(INVENTORY_PATH), str(TRANSACTIONS_PATH), inv_mtime, tx_mtime
        )
    elif mode == "Upload Dataset":
        if inv_file is not None and tx_file is not None:
            raw_inv = pd.read_csv(inv_file, dtype="object")
            raw_tx = pd.read_csv(tx_file, dtype="object")
    elif mode == "Demo sintetis":
        raw_inv, raw_tx = demo_data()
except Exception as e:
    load_error = str(e)

if load_error:
    st.error(f"Gagal membaca dataset: {load_error}")
    st.markdown("Pastikan struktur repository seperti berikut:")
    st.code("""laptophub-data-intelligence/
├── app.py
├── requirements.txt
├── README.md
└── dataset/
    ├── inventory.csv
    └── transactions.csv""", language="text")
    st.stop()

if raw_inv is None or raw_tx is None:
    st.markdown('<div class="hero"><div class="eyebrow">SMART INVENTORY & BUSINESS INTELLIGENCE</div><h1>LaptopHub Data Intelligence</h1><p>Ubah data inventaris dan transaksi menjadi insight yang mudah dipahami.</p></div>',unsafe_allow_html=True)
    if mode == "Upload Dataset":
        st.info("Unggah **inventory.csv** dan **transactions.csv** pada sidebar untuk memulai analisis.")
    st.markdown("### Apa yang tersedia di dashboard?")
    cols=st.columns(3)
    for c,ic,t,d in zip(cols,["📦","📊","🤖"],["Inventory Insights","Business Intelligence","Machine Learning"],["Pantau stok, merek, harga, dan kondisi produk.","Jawab enam pertanyaan bisnis dengan visualisasi interaktif.","Bandingkan model prediksi harga dan coba estimasi."]):
        with c:
            st.markdown(f'<div class="kpi"><div class="value">{ic} {t}</div><div class="hint">{d}</div></div>',unsafe_allow_html=True)
    st.stop()

try:
    with st.spinner("Menyiapkan data dan menjalankan pipeline analisis..."):
        inv=clean_inventory(raw_inv)
        tx=clean_transactions(raw_tx,inv)
        merged,matched,completed,brand_stock,price_stats,stock_condition,sold,ramdata,pearson,spearman=build_analysis(inv,tx)
except Exception as e:
    st.error(f"Pipeline belum dapat dijalankan: {e}")
    st.info("Periksa kembali nama kolom pada kedua CSV. Skema yang dibutuhkan dijelaskan pada README.")
    st.stop()

# ---------- HEADER & FILTERS ----------
st.markdown('<div class="hero"><div class="eyebrow">LAPTOPHUB / INVENTORY INTELLIGENCE</div><h1>Inventory workspace</h1><p>Ringkasan inventaris, performa penjualan, kualitas data, dan estimasi harga laptop dalam satu tempat.</p></div>',unsafe_allow_html=True)
if mode == "Demo sintetis":
    st.markdown('<div class="note">⚠️ <b>DEMO DATA:</b> Seluruh angka pada tampilan ini dibuat secara sintetis untuk demonstrasi aplikasi. Bukan data operasional CV Mediasuja.</div>', unsafe_allow_html=True)
elif mode == "Dataset Repository":
    st.markdown('<div class="good">✓ Dataset inventory.csv dan transactions.csv berhasil dibaca otomatis dari folder repository/dataset. Pipeline cleaning dan integrasi siap dijalankan.</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="good">✓ Dataset berhasil dimuat dari file yang diunggah. Pipeline cleaning dan integrasi siap dijalankan.</div>', unsafe_allow_html=True)

with st.expander("Filter dashboard",expanded=True):
    f1,f2,f3,f4=st.columns(4)
    brand_options=sorted(inv["brand"].dropna().astype(str).unique())
    selected_brands=f1.multiselect("Merek",brand_options,default=brand_options)
    cond_options=sorted(inv["condition"].dropna().astype(str).unique())
    selected_conditions=f2.multiselect("Kondisi",cond_options,default=cond_options)
    min_price,max_price=int(inv["price"].min()),int(inv["price"].max())
    price_range=f3.slider("Rentang harga",min_value=min_price,max_value=max_price,value=(min_price,max_price),step=100000,format="Rp%d")
    stock_status=f4.selectbox("Status stok",["Semua","Tersedia","Stok kosong"])
filtered=inv[inv["brand"].astype(str).isin(selected_brands)&inv["condition"].astype(str).isin(selected_conditions)&inv["price"].between(price_range[0],price_range[1])]
if stock_status=="Tersedia": filtered=filtered[filtered["stock"]>0]
elif stock_status=="Stok kosong": filtered=filtered[filtered["stock"]==0]

# ---------- TABS ----------
tabs=st.tabs(["Overview","Data","Data Quality","Insights","Price Model","Actions","Export"])

with tabs[0]:
    section("Executive Overview","Ringkasan kondisi inventaris berdasarkan filter yang dipilih.")
    total_stock=int(filtered["stock"].sum())
    avg_price=filtered["price"].mean() if len(filtered) else 0
    top_brand=filtered.groupby("brand")["stock"].sum().sort_values(ascending=False)
    best_brand=f"{top_brand.index[0]}" if len(top_brand) else "—"
    c=st.columns(4)
    with c[0]: kpi("TOTAL PRODUK",f"{len(filtered):,}","SKU setelah cleaning")
    with c[1]: kpi("TOTAL STOK",f"{total_stock:,}","Unit tersedia pada filter")
    with c[2]: kpi("RATA-RATA HARGA",rupiah(avg_price),"Berdasarkan produk terfilter")
    with c[3]: kpi("STOK TERBANYAK",best_brand,f"{int(top_brand.iloc[0]) if len(top_brand) else 0:,} unit")
    st.write("")
    left,right=st.columns([1.15,1])
    with left:
        section("Komposisi stok per merek","Total unit, bukan jumlah baris produk.")
        b=filtered.groupby("brand",as_index=False)["stock"].sum().sort_values("stock",ascending=True)
        fig=px.bar(b,x="stock",y="brand",orientation="h",text="stock",color="stock",color_continuous_scale=["#b9c9ff","#315ee8"])
        fig.update_layout(template="plotly_white",height=340,autosize=True,paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",font=dict(color="#344252",family="DM Sans"),margin=dict(l=8,r=12,t=18,b=8),coloraxis_showscale=False,xaxis_title="Unit stok",yaxis_title="")
        render_chart(fig)
    with right:
        section("Stok berdasarkan kondisi","Total unit, bukan jumlah baris data.")
        cond=filtered.groupby("condition",as_index=False)["stock"].sum()
        fig=px.pie(cond,names="condition",values="stock",hole=.58,color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(template="plotly_white",height=340,autosize=True,paper_bgcolor="#ffffff",plot_bgcolor="#ffffff",font=dict(color="#344252",family="DM Sans"),margin=dict(l=8,r=8,t=18,b=8),legend_title="",legend=dict(orientation="h",yanchor="bottom",y=-0.18,xanchor="center",x=0.5))
        render_chart(fig)
    section("Sebaran harga laptop")
    fig=px.histogram(filtered,x="price",nbins=28,marginal="box",color_discrete_sequence=["#5578ed"])
    fig.update_layout(height=300,margin=dict(l=5,r=5,t=15,b=5),xaxis_title="Harga (Rp)",yaxis_title="Jumlah produk")
    render_chart(fig)
    st.caption(f"Dataset transaksi: {len(tx):,} baris • SKU cocok: {len(matched):,} • Transaksi completed yang cocok: {len(completed):,}")

with tabs[1]:
    section("Data Understanding","Kenali struktur data sebelum menarik kesimpulan.")
    a,b=st.columns(2)
    with a:
        st.markdown("**Inventory — data mentah**")
        st.metric("Baris",f"{len(raw_inv):,}")
        st.dataframe(raw_inv.head(8),use_container_width=True,height=260)
        profile=pd.DataFrame({"Tipe":raw_inv.dtypes.astype(str),"Missing":raw_inv.isna().sum(),"Missing (%)":(raw_inv.isna().mean()*100).round(2),"Nilai unik":raw_inv.nunique()})
        st.dataframe(profile,use_container_width=True)
    with b:
        st.markdown("**Transactions — data mentah**")
        st.metric("Baris",f"{len(raw_tx):,}")
        st.dataframe(raw_tx.head(8),use_container_width=True,height=260)
        profile2=pd.DataFrame({"Tipe":raw_tx.dtypes.astype(str),"Missing":raw_tx.isna().sum(),"Missing (%)":(raw_tx.isna().mean()*100).round(2),"Nilai unik":raw_tx.nunique()})
        st.dataframe(profile2,use_container_width=True)
    st.markdown('<div class="insight"><b>Tujuan tahap ini:</b> memahami ukuran data, struktur kolom, tipe data, missing values, dan duplikasi sebelum proses cleaning dilakukan.</div>',unsafe_allow_html=True)
    st.markdown("**Alur pengerjaan**")
    st.write("Raw data → pemeriksaan struktur → profiling missing values & duplikasi → cleaning → validasi → integrasi.")

with tabs[2]:
    section("Data Quality & Cleaning","Perbandingan kondisi data sebelum dan sesudah pembersihan.")
    q1,q2,q3,q4=st.columns(4)
    q1.metric("Inventory sebelum",f"{len(raw_inv):,}")
    q2.metric("Inventory sesudah",f"{len(inv):,}")
    q3.metric("Transaksi sebelum",f"{len(raw_tx):,}")
    q4.metric("Transaksi sesudah",f"{len(tx):,}")
    audit=pd.DataFrame([
        ["Inventory",len(raw_inv),len(inv),int(inv.isna().sum().sum()),int(inv["sku"].duplicated().sum())],
        ["Transactions",len(raw_tx),len(tx),int(tx.isna().sum().sum()),int(tx["transaction_id"].duplicated().sum())]
    ],columns=["Dataset","Rows raw","Rows clean","Missing values remaining","Duplicate key remaining"])
    st.dataframe(audit,use_container_width=True,hide_index=True)
    st.markdown("#### Audit integrasi SKU")
    join_counts=merged["_merge"].value_counts().rename_axis("Status").reset_index(name="Jumlah baris")
    join_counts["Persentase"]=(join_counts["Jumlah baris"]/max(len(merged),1)*100).round(2)
    l,r=st.columns([1,1])
    with l: st.dataframe(join_counts,use_container_width=True,hide_index=True)
    with r:
        fig=px.pie(join_counts,names="Status",values="Jumlah baris",hole=.55,color_discrete_sequence=["#315ee8","#e8a23a"])
        fig.update_layout(height=260,margin=dict(l=0,r=0,t=5,b=5))
        render_chart(fig)
    st.markdown("#### Validasi merek dan model")
    if "brand_model_status" in inv:
        brand_audit=inv["brand_model_status"].value_counts(dropna=False).rename_axis("Status").reset_index(name="Jumlah")
        st.dataframe(brand_audit,use_container_width=True,hide_index=True)
    st.markdown("#### Missing values setelah cleaning")
    miss=pd.DataFrame({"Inventory":inv.isna().sum(),"Transactions":tx.isna().sum()}).fillna(0).astype(int)
    st.dataframe(miss,use_container_width=True)
    st.caption("Catatan: transaksi yang tidak cocok dengan SKU inventory tetap dipertahankan pada audit integrasi, tidak dihapus diam-diam.")

with tabs[3]:
    section("Business Insights","Enam pertanyaan bisnis yang menjadi dasar analisis LaptopHub.")
    # Q1
    st.markdown("### 01 · Merek apa yang memiliki stok paling banyak?")
    bs=inv.groupby("brand",as_index=False)["stock"].sum().sort_values("stock",ascending=False)
    c1,c2=st.columns([1.25,1])
    with c1:
        fig=px.bar(bs.sort_values("stock"),x="stock",y="brand",orientation="h",text="stock",color="stock",color_continuous_scale=["#b9c9ff","#315ee8"])
        fig.update_layout(height=300,margin=dict(l=0,r=0,t=5,b=0),coloraxis_showscale=False,xaxis_title="Total unit stok",yaxis_title="")
        render_chart(fig)
    with c2:
        st.metric("Stok tertinggi",bs.iloc[0]["brand"],f'{int(bs.iloc[0]["stock"]):,} unit')
        st.write("Gunakan distribusi ini untuk memantau komposisi persediaan. Stok tinggi tidak otomatis berarti permintaan tinggi.")
    st.divider()
    # Q2
    st.markdown("### 02 · Bagaimana gambaran harga laptop?")
    p1,p2,p3,p4=st.columns(4)
    p1.metric("Rata-rata",rupiah(inv.price.mean()))
    p2.metric("Median",rupiah(inv.price.median()))
    p3.metric("Harga minimum",rupiah(inv.price.min()))
    p4.metric("Harga maksimum",rupiah(inv.price.max()))
    fig=px.histogram(inv,x="price",nbins=30,marginal="box",color_discrete_sequence=["#5b7cf0"])
    fig.update_layout(height=280,margin=dict(l=0,r=0,t=5,b=0),xaxis_title="Harga (Rp)",yaxis_title="Jumlah produk")
    render_chart(fig)
    st.divider()
    # Q3
    st.markdown("### 03 · Spesifikasi laptop apa yang paling banyak terjual?")
    if len(sold):
        top=sold.head(10).copy()
        top["Spesifikasi"]=top.apply(lambda r:f'{r["brand_inventory"]} {r["model"]} · RAM {r["ram_gb"]} GB · {r["storage_gb"]} GB',axis=1)
        fig=px.bar(top.sort_values("units_sold"),x="units_sold",y="Spesifikasi",orientation="h",text="units_sold",color_discrete_sequence=["#23a68c"])
        fig.update_layout(height=350,margin=dict(l=0,r=0,t=5,b=0),xaxis_title="Unit terjual",yaxis_title="")
        render_chart(fig)
        st.dataframe(top.drop(columns=["Spesifikasi"]),use_container_width=True,hide_index=True)
    else:
        st.info("Belum ada transaksi Completed dengan SKU yang cocok untuk analisis spesifikasi terlaris.")
    st.divider()
    # Q4
    st.markdown("### 04 · Bagaimana stok berdasarkan kondisi laptop?")
    sc=inv.groupby("condition",as_index=False)["stock"].sum().sort_values("stock",ascending=False)
    c1,c2=st.columns([1,1])
    with c1:
        fig=px.bar(sc,x="condition",y="stock",text="stock",color="stock",color_continuous_scale=["#b8e7dc","#1a9b80"])
        fig.update_layout(height=300,margin=dict(l=0,r=0,t=5,b=0),coloraxis_showscale=False,xaxis_title="",yaxis_title="Unit stok")
        render_chart(fig)
    with c2: st.dataframe(sc.rename(columns={"condition":"Kondisi","stock":"Total stok"}),use_container_width=True,hide_index=True)
    st.divider()
    # Q5
    st.markdown("### 05 · Merek apa yang memiliki stok paling sedikit?")
    low=bs.sort_values("stock")
    c1,c2=st.columns([1,1])
    with c1:
        st.metric("Stok terendah",low.iloc[0]["brand"],f'{int(low.iloc[0]["stock"]):,} unit')
        st.caption("Stok rendah perlu dibaca bersama data penjualan dan permintaan sebelum memutuskan restock.")
    with c2:
        fig=px.bar(low,x="brand",y="stock",text="stock",color_discrete_sequence=["#edaa4b"])
        fig.update_layout(height=260,margin=dict(l=0,r=0,t=5,b=0),xaxis_title="",yaxis_title="Unit stok")
        render_chart(fig)
    st.divider()
    # Q6
    st.markdown("### 06 · Apakah RAM berkaitan dengan harga?")
    c1,c2,c3=st.columns(3)
    c1.metric("Pearson",f"{pearson:.3f}" if pd.notna(pearson) else "—","Hubungan linear")
    c2.metric("Spearman",f"{spearman:.3f}" if pd.notna(spearman) else "—","Hubungan monotonik")
    strength=("positif" if pearson>0 else "negatif") if pd.notna(pearson) else "belum dapat dihitung"
    c3.metric("Arah hubungan",strength,"Korelasi bukan sebab-akibat")
    fig=px.scatter(ramdata,x="ram_gb",y="price",trendline="ols",opacity=.45,color_discrete_sequence=["#5578ed"])
    fig.update_layout(height=320,margin=dict(l=0,r=0,t=5,b=0),xaxis_title="RAM (GB)",yaxis_title="Harga (Rp)")
    render_chart(fig)
    st.caption("Pearson mengukur hubungan linear; Spearman mengukur hubungan monotonik. Keduanya tidak membuktikan bahwa RAM menyebabkan perubahan harga.")

with tabs[4]:
    section("Machine Learning Workbench","Eksperimen prediksi harga laptop menggunakan fitur spesifikasi produk.")
    st.markdown('<div class="note">Model dilatih dari data yang diunggah saat sesi ini berjalan. Hasilnya adalah eksperimen pada dataset ini, bukan jaminan harga pasar. Notebook menggunakan split 80:20 dan random_state=42.</div>',unsafe_allow_html=True)
    available=[c for c in MODEL_FEATURES+["price"] if c in inv.columns]
    if not all(c in inv.columns for c in MODEL_FEATURES+["price"]):
        st.error("Kolom untuk pemodelan belum lengkap. Pastikan semua atribut fitur dan kolom price tersedia.")
    elif len(inv)<30:
        st.warning("Data terlalu sedikit untuk eksperimen yang bermakna. Diperlukan setidaknya 30 baris sebagai batas praktis dashboard.")
    else:
        if st.button("🚀 Train & Evaluate Models",type="primary"):
            with st.spinner("Melatih Linear Regression dan Random Forest..."):
                model_data=inv[MODEL_FEATURES+["price"]].dropna(subset=["price"]).copy()
                X=model_data[MODEL_FEATURES]; y=model_data["price"]
                cat=X.select_dtypes(include=["object","string"]).columns.tolist()
                num=X.select_dtypes(include=["number"]).columns.tolist()
                num_pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())])
                cat_pipe=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
                prep=ColumnTransformer([("numeric",num_pipe,num),("categorical",cat_pipe,cat)])
                lr=Pipeline([("preprocessor",prep),("model",LinearRegression())])
                rf=Pipeline([("preprocessor",prep),("model",RandomForestRegressor(n_estimators=300,min_samples_leaf=2,random_state=42,n_jobs=-1))])
                X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=42)
                lr.fit(X_train,y_train); rf.fit(X_train,y_train)
                results=[]
                preds={}
                for name,model in [("Linear Regression",lr),("Random Forest",rf)]:
                    pr=model.predict(X_test); preds[name]=pr
                    results.append({"Model":name,"MAE":mean_absolute_error(y_test,pr),"RMSE":mean_squared_error(y_test,pr)**.5,"R²":r2_score(y_test,pr)})
                comp=pd.DataFrame(results).sort_values("RMSE")
                best_name=comp.iloc[0]["Model"]
                st.session_state["ml_models"]={"Linear Regression":lr,"Random Forest":rf}
                st.session_state["ml_metrics"]=comp
                st.session_state["ml_test"]=(y_test,preds[best_name],best_name)
                st.session_state["ml_features"]=MODEL_FEATURES
        if "ml_metrics" in st.session_state:
            comp=st.session_state["ml_metrics"]
            best=comp.iloc[0]
            st.success(f"Model dengan RMSE terendah pada pengujian ini: {best['Model']}")
            m1,m2,m3=st.columns(3)
            m1.metric("MAE",rupiah(best["MAE"]),"Rata-rata kesalahan absolut")
            m2.metric("RMSE",rupiah(best["RMSE"]),"Lebih sensitif pada error besar")
            m3.metric("R²",f'{best["R²"]:.3f}',"Variasi harga yang dijelaskan")
            st.dataframe(comp.style.format({"MAE":"{:,.0f}","RMSE":"{:,.0f}","R²":"{:.3f}"}),use_container_width=True,hide_index=True)
            fig=px.bar(comp.melt(id_vars="Model",value_vars=["MAE","RMSE"],var_name="Metrik",value_name="Nilai"),x="Model",y="Nilai",color="Metrik",barmode="group",color_discrete_sequence=["#315ee8","#82a2ff"])
            fig.update_layout(height=300,margin=dict(l=0,r=0,t=5,b=0),yaxis_title="Nilai error (Rp)")
            render_chart(fig)
            ytest,pred,bestname=st.session_state["ml_test"]
            actual_pred=pd.DataFrame({"Harga aktual":ytest.values,"Harga prediksi":pred})
            fig=px.scatter(actual_pred,x="Harga aktual",y="Harga prediksi",opacity=.6,color_discrete_sequence=["#315ee8"])
            lo=min(actual_pred.min()); hi=max(actual_pred.max())
            fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="Prediksi ideal",line=dict(dash="dash",color="#ef8d43")))
            fig.update_layout(height=340,margin=dict(l=0,r=0,t=5,b=0))
            render_chart(fig)
            st.markdown("#### Coba estimasi harga laptop")
            models=st.session_state["ml_models"]
            with st.form("predict_form"):
                a,b,c=st.columns(3)
                brand=a.selectbox("Merek",sorted(inv.brand.astype(str).unique()))
                processor=b.selectbox("Prosesor",sorted(inv.processor.astype(str).unique()))
                ram=c.selectbox("RAM (GB)",sorted(inv.ram_gb.dropna().unique()))
                d,e,f=st.columns(3)
                storage=d.selectbox("Storage (GB)",sorted(inv.storage_gb.dropna().unique()))
                storage_type=e.selectbox("Jenis storage",sorted(inv.storage_type.astype(str).unique()))
                gpu=f.selectbox("GPU",sorted(inv.gpu.astype(str).unique()))
                g,h,i=st.columns(3)
                screen=g.selectbox("Ukuran layar",sorted(inv.screen_inches.dropna().unique()))
                condition=h.selectbox("Kondisi",sorted(inv.condition.astype(str).unique()))
                category=i.selectbox("Kategori",sorted(inv.category.astype(str).unique()))
                j,k=st.columns(2)
                usage=j.selectbox("Target penggunaan",sorted(inv.target_usage.astype(str).unique()))
                year=k.selectbox("Tahun",sorted(inv.year.dropna().unique()))
                chosen_model=st.selectbox("Model prediksi",list(models.keys()),index=list(models.keys()).index(bestname))
                go_predict=st.form_submit_button("Hitung estimasi harga")
            if go_predict:
                sample=pd.DataFrame([{"brand":brand,"processor":processor,"ram_gb":ram,"storage_gb":storage,"storage_type":storage_type,"gpu":gpu,"screen_inches":screen,"condition":condition,"category":category,"target_usage":usage,"year":year}])
                estimate=models[chosen_model].predict(sample)[0]
                st.markdown(f'<div class="good"><b>Estimasi model:</b><div style="font-size:2rem;font-weight:800">{rupiah(estimate)}</div>Hasil ini merupakan estimasi statistik dari model, bukan harga jual yang dijamin.</div>',unsafe_allow_html=True)
            st.download_button("⬇️ Download perbandingan model",comp.to_csv(index=False).encode("utf-8-sig"),"model_comparison.csv","text/csv")
        else:
            st.info("Klik **Train & Evaluate Models** untuk menjalankan eksperimen Linear Regression dan Random Forest sesuai alur notebook.")
            st.write("Fitur yang digunakan:",", ".join(MODEL_FEATURES))
            st.write("Pembagian data: 80% training dan 20% testing • random_state=42 • preprocessing numerik dan kategorikal dalam pipeline.")

with tabs[5]:
    section("Business Recommendations","Terjemahkan temuan menjadi langkah yang dapat dipertimbangkan pengelola.")
    high=brand_stock.index[0] if len(brand_stock) else "—"
    low=brand_stock.sort_values().index[0] if len(brand_stock) else "—"
    highval=int(brand_stock.iloc[0]) if len(brand_stock) else 0
    lowval=int(brand_stock.sort_values().iloc[0]) if len(brand_stock) else 0
    recs=[
        ("Distribusi stok per merek",f"{high} memiliki stok tertinggi ({highval:,} unit).","Pantau komposisi stok dan bandingkan dengan permintaan/penjualan sebelum menentukan pengadaan."),
        ("Statistik harga",f"Rata-rata {rupiah(inv.price.mean())}; median {rupiah(inv.price.median())}.","Gunakan untuk memahami rentang dan segmentasi harga, bukan sebagai harga jual otomatis."),
        ("Spesifikasi terlaris",(f"{sold.iloc[0]['brand_inventory']} {sold.iloc[0]['model']} ({int(sold.iloc[0]['units_sold'])} unit)." if len(sold) else "Belum tersedia transaksi cocok berstatus Completed."),"Evaluasi spesifikasi terlaris setelah memastikan periode transaksi representatif dan atribut produk konsisten."),
        ("Stok berdasarkan kondisi",f"{stock_condition.index[0]} memiliki stok terbesar ({int(stock_condition.iloc[0]):,} unit)." if len(stock_condition) else "Belum ada data kondisi.","Pantau komposisi kondisi agar pengelola memahami karakter persediaan."),
        ("Merek dengan stok terendah",f"{low} memiliki stok terendah ({lowval:,} unit).","Evaluasi bersama data penjualan dan permintaan; stok rendah tidak otomatis berarti perlu restock."),
        ("Hubungan RAM dan harga",f"Pearson={pearson:.3f}; Spearman={spearman:.3f}." if pd.notna(pearson) else "Korelasi belum dapat dihitung.","Gunakan RAM sebagai salah satu atribut pembanding. Korelasi tidak membuktikan sebab-akibat.")
    ]
    for title,finding,recommendation in recs:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write("**Temuan:** "+finding)
            st.write("**Rekomendasi:** "+recommendation)
    st.markdown('<div class="note">Batas interpretasi: dataset latihan pada notebook bersifat sintetis. Insight di sini adalah demonstrasi analisis dan tidak boleh dianggap sebagai kondisi aktual CV Mediasuja. Validasi dengan data operasional berizin sebelum keputusan bisnis.</div>',unsafe_allow_html=True)

with tabs[6]:
    section("Data & Export","Unduh data hasil cleaning, ringkasan insight, dan audit yang dihasilkan dari sesi ini.")
    x1,x2=st.columns(2)
    with x1:
        st.markdown("**Dataset hasil cleaning**")
        csv_download(inv,"inventory_clean.csv","⬇️ inventory_clean.csv")
        csv_download(tx,"transactions_clean.csv","⬇️ transactions_clean.csv")
        csv_download(merged,"transactions_inventory_join_audit.csv","⬇️ hasil integrasi & audit")
    with x2:
        st.markdown("**Artefak analisis**")
        csv_download(brand_stock.rename("total_stock").reset_index(),"brand_stock_distribution.csv","⬇️ distribusi stok merek")
        csv_download(stock_condition.rename("total_stock").reset_index(),"stock_by_condition.csv","⬇️ stok berdasarkan kondisi")
        csv_download(sold,"most_sold_specifications.csv","⬇️ spesifikasi terlaris")
    quality=pd.DataFrame([
        ["inventory_rows_raw",len(raw_inv)],["inventory_rows_clean",len(inv)],
        ["transactions_rows_raw",len(raw_tx)],["transactions_rows_clean",len(tx)],
        ["inventory_missing_values",int(inv.isna().sum().sum())],["transactions_missing_values",int(tx.isna().sum().sum())],
        ["inventory_duplicate_sku",int(inv.sku.duplicated().sum())],["transactions_duplicate_id",int(tx.transaction_id.duplicated().sum())],
        ["matched_transaction_rows",int((merged["_merge"]=="both").sum())],["unmatched_transaction_rows",int((merged["_merge"]=="left_only").sum())],
        ["completed_matched_transactions",len(completed)]
    ],columns=["metric","value"])
    csv_download(quality,"data_quality_audit.csv","⬇️ data_quality_audit.csv")
    summary=pd.DataFrame([
        ["Merek dengan stok terbanyak",f"{brand_stock.index[0]} — {int(brand_stock.iloc[0]):,} unit" if len(brand_stock) else "—"],
        ["Rata-rata harga",rupiah(inv.price.mean())],
        ["Merek dengan stok paling sedikit",f"{brand_stock.sort_values().index[0]} — {int(brand_stock.sort_values().iloc[0]):,} unit" if len(brand_stock) else "—"],
        ["Pearson RAM-harga",f"{pearson:.3f}" if pd.notna(pearson) else "—"],
        ["Spearman RAM-harga",f"{spearman:.3f}" if pd.notna(spearman) else "—"]
    ],columns=["business_question","answer"])
    csv_download(summary,"business_summary.csv","⬇️ business_summary.csv")
    st.markdown("#### Inventaris terfilter")
    st.dataframe(filtered,use_container_width=True,height=300)
    csv_download(filtered,"inventory_filtered.csv","⬇️ Export hasil filter")

st.markdown("---")
st.caption("LaptopHub • Smart Laptop Inventory & Business Intelligence | Dashboard analitik berbasis notebook Data Analyst for LaptopHub.")
