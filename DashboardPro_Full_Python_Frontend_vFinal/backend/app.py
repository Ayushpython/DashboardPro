
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

try:
    from prophet import Prophet
    HAVE_PROPHET = True
except Exception:
    HAVE_PROPHET = False

app = Flask(__name__)
CORS(app)

CURRENT_DF = None

COLS = {
    "brand": "brand",
    "category": "category",
    "variant": "variant_name",
    "date": "month_start",
    "price": "price",
    "discount": "discount_percentage",
    "mrp": "MRP",
    "rating": "review_rating",
    "reviews": "number_of_reviews",
    "helpful": "helpful_votes",
    "sentiment": "review_sentiment_score",
    "sales": "sales",
    "stock": "stock_level",
    "restock": "restock_frequency_days",
    "ad": "ad_spend",
    "ctr": "click_through_rate",
    "rank": "search_rank_position",
}
REQUIRED = [COLS["brand"], COLS["category"], COLS["variant"], COLS["date"], COLS["sales"], COLS["price"]]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/summary")
def summary():
    return render_template("summary.html")

@app.post("/api/login")
def api_login():
    data = request.get_json(force=True, silent=True) or {}
    ok = (str(data.get("phone","")).strip()=="1234567890" and str(data.get("password","")).strip()=="ama@123")
    return jsonify({"ok": ok})

@app.post("/upload")
def upload():
    global CURRENT_DF
    if "file" not in request.files: return jsonify({"ok": False, "error":"No file part"}), 400
    f = request.files["file"]
    if not f.filename: return jsonify({"ok": False, "error":"No selected file"}), 400
    try:
        df = pd.read_csv(f)
    except Exception:
        try:
            f.seek(0); df = pd.read_excel(f)
        except Exception:
            return jsonify({"ok": False, "error":"Failed to read file"}), 400

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: return jsonify({"ok": False, "error": f"Missing columns: {missing}"}), 400

    df.columns = [c.strip() for c in df.columns]
    df["__date"] = pd.to_datetime(df[COLS["date"]], dayfirst=True, errors="coerce")
    num_cols = [c for c in [COLS["price"],COLS["discount"],COLS["mrp"],COLS["rating"],COLS["reviews"],
                            COLS["helpful"],COLS["sentiment"],COLS["sales"],COLS["stock"],
                            COLS["restock"],COLS["ad"],COLS["ctr"],COLS["rank"]] if c in df.columns]
    for c in num_cols: df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["__date"])
    CURRENT_DF = df
    return jsonify({"ok": True, "rows": int(df.shape[0])})

def ensure_df():
    if CURRENT_DF is None or CURRENT_DF.empty:
        return pd.DataFrame(columns=REQUIRED + ["__date"])
    return CURRENT_DF.copy()

def filtered_df(category=None, brand=None, model=None):
    d = ensure_df()
    if category: d = d[d[COLS["category"]].astype(str).str.lower()==str(category).lower()]
    if brand: d = d[d[COLS["brand"]].astype(str).str.lower()==str(brand).lower()]
    if model: d = d[d[COLS["variant"]].astype(str).str.lower()==str(model).lower()]
    return d

def month_agg(d: pd.DataFrame):
    if d.empty: return d
    g = (d.sort_values("__date").groupby(pd.Grouper(key="__date", freq="MS"))
         .agg({COLS["sales"]:"sum", COLS["price"]:"mean", COLS["stock"]:"mean", COLS["ad"]:"sum",
               COLS["discount"]:"mean", COLS["rating"]:"mean", COLS["reviews"]:"sum"}).reset_index())
    g["month"] = g["__date"].dt.strftime("%b %y")
    return g

def prophet_or_lr(monthly: pd.DataFrame, horizon_days=30):
    m = monthly[["__date", COLS["sales"]]].rename(columns={"__date":"ds", COLS["sales"]:"y"}).dropna()
    if m.shape[0] < 2: return []
    if HAVE_PROPHET:
        model = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=True)
        model.fit(m)
        future = pd.DataFrame({"ds": pd.date_range(m["ds"].max() + pd.Timedelta(days=1), periods=horizon_days, freq="D")})
        fc = model.predict(future)
        return [{"date": d.strftime("%Y-%m-%d"), "forecast": int(max(0, round(v)))} for d, v in zip(fc["ds"], fc["yhat"])]
    y = m["y"].values.reshape(-1,1); X = np.arange(len(y)).reshape(-1,1)
    lr = LinearRegression().fit(X,y)
    today = pd.Timestamp.today().normalize(); out=[]
    for i in range(1,31):
        step = len(y)-1 + (i/30.0)
        pred = float(lr.predict([[step]])[0][0]) / 30.0
        out.append({"date": (today + pd.Timedelta(days=i)).strftime("%Y-%m-%d"), "forecast": int(max(0, round(pred)))})
    return out

@app.get("/api/categories")
def categories():
    d = ensure_df()
    cats = sorted(d[COLS["category"]].astype(str).unique().tolist()) if not d.empty else []
    return jsonify(cats)

@app.get("/api/brands")
def brands():
    category = request.args.get("category","")
    d = filtered_df(category=category) if category else ensure_df()
    brs = sorted(d[COLS["brand"]].astype(str).unique().tolist()) if not d.empty else []
    return jsonify(brs)

@app.get("/api/models")
def models():
    category = request.args.get("category","")
    brand = request.args.get("brand","")
    d = filtered_df(category=category, brand=brand) if (category or brand) else ensure_df()
    mods = sorted(d[COLS["variant"]].astype(str).unique().tolist()) if not d.empty else []
    return jsonify(mods)

@app.get("/api/overview")
def overview():
    category = request.args.get("category","")
    brand = request.args.get("brand","")
    model = request.args.get("model","")
    d = filtered_df(category, brand, model)
    if d.empty:
        return jsonify({"revenue":0,"sales":0,"rating":0,"ad_spend":0,"trend":[],"stock":[]})
    monthly = month_agg(d)
    kpis = {"revenue": float((d.get(COLS["price"],0)*d.get(COLS["sales"],0)).sum()),
            "sales": int(d.get(COLS["sales"], pd.Series([0])).sum()),
            "rating": float(d.get(COLS["rating"], pd.Series([0])).replace(0,np.nan).mean()) if COLS["rating"] in d else 0.0,
            "ad_spend": float(d.get(COLS["ad"], pd.Series([0])).sum())}
    trend = monthly[["month", COLS["sales"], COLS["price"]]].rename(columns={COLS["sales"]:"sales", COLS["price"]:"avgPrice"}).to_dict(orient="records")
    stock = monthly[["month", COLS["sales"], COLS["stock"]]].rename(columns={COLS["sales"]:"sales", COLS["stock"]:"stock"}).to_dict(orient="records")
    return jsonify({**kpis, "trend":trend, "stock":stock})

@app.get("/api/forecast")
def forecast():
    category = request.args.get("category","")
    brand = request.args.get("brand","")
    model = request.args.get("model","")
    d = filtered_df(category, brand, model)
    if d.empty: return jsonify([])
    monthly = month_agg(d)
    return jsonify(prophet_or_lr(monthly, horizon_days=30))

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename, as_attachment=False)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
