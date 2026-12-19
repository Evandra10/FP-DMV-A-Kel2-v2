from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler
from fpdf import FPDF

st.set_page_config(page_title="Segmentasi Pelanggan Mall", page_icon="🛍️", layout="wide")

AGE, INC, SPD = "Age", "Annual Income (k$)", "Spending Score (1-100)"
FEATURES = [INC, SPD]
NUMERIC = [AGE, INC, SPD]
LABEL = {AGE: "Usia (tahun)", INC: "Pendapatan tahunan (k$)", SPD: "Spending score (1-100)"}

# Urutan, warna, dan simbol tetap per segmen (tidak berubah saat difilter)
SEGMENTS = ["Premium Customers", "Average Customers", "High Spending - Low Income",
            "High Income - Low Spending", "Low Income - Low Spending"]
COLOR = dict(zip(SEGMENTS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
SYMBOL = dict(zip(SEGMENTS, ["circle", "square", "diamond", "triangle-up", "cross"]))
GENDER_COLOR = {"Female": "#4a3aa7", "Male": "#1baf7a"}


def name_clusters(centers, data):
    """Nama segmen ditentukan dari posisi centroid, bukan nomor klaster,
    agar tetap benar walaupun urutan nomor klaster berubah."""
    middle = ((centers[INC] - data[INC].mean()) ** 2 + (centers[SPD] - data[SPD].mean()) ** 2).idxmin()
    names = {}
    for i, c in centers.iterrows():
        if i == middle:
            names[i] = "Average Customers"
        elif c[INC] > data[INC].mean():
            names[i] = "Premium Customers" if c[SPD] > data[SPD].mean() else "High Income - Low Spending"
        else:
            names[i] = "High Spending - Low Income" if c[SPD] > data[SPD].mean() else "Low Income - Low Spending"
    return names


@st.cache_data
def load_and_cluster():
    df = pd.read_csv(Path(__file__).parent / "Mall_Customers.csv")
    df = df.rename(columns={"Genre": "Gender"})
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    model = KMeans(n_clusters=5, random_state=42, n_init=10).fit(X)
    df["Cluster"] = model.labels_
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)

    names = name_clusters(centers, df)
    df["Customer Segment"] = df["Cluster"].map(names)
    centers["Cluster"] = centers.index
    centers["Customer Segment"] = centers.index.map(names)

    # Evaluasi K = 2..10
    rows = []
    for k in range(1, 11):
        m = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "Inertia": m.inertia_,
                     "Silhouette": silhouette_score(X, m.labels_) if k > 1 else None})
    metrics = {"silhouette": silhouette_score(X, model.labels_),
               "dbi": davies_bouldin_score(X, model.labels_),
               "inertia": model.inertia_}

    # Agglomerative (ward) untuk perbandingan
    agglo_rows = []
    for k in range(2, 11):
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        agglo_rows.append({"K": k, "Silhouette": silhouette_score(X, lab)})
    agglo_labels = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(X)
    agglo_centers = pd.DataFrame({f: [df.loc[agglo_labels == c, f].mean() for c in range(5)]
                                  for f in FEATURES})
    agglo_names = name_clusters(agglo_centers, df)
    df["Agglo Segment"] = pd.Series(agglo_labels).map(agglo_names).values
    evaluation = pd.DataFrame({
        "Algoritma": ["K-Means", "Agglomerative (ward)"],
        "Jumlah cluster": [5, 5],
        "Silhouette": [silhouette_score(X, model.labels_), silhouette_score(X, agglo_labels)],
        "Davies-Bouldin": [davies_bouldin_score(X, model.labels_), davies_bouldin_score(X, agglo_labels)],
        "Calinski-Harabasz": [calinski_harabasz_score(X, model.labels_),
                              calinski_harabasz_score(X, agglo_labels)],
    })
    agglo = dict(k_eval=pd.DataFrame(agglo_rows), evaluation=evaluation, X=X,
                 ari=adjusted_rand_score(model.labels_, agglo_labels))
    return df, centers, pd.DataFrame(rows), metrics, scaler, model, names, agglo


df, centers, k_eval, metrics, scaler, model, names, agglo = load_and_cluster()


CSS = """
<style>
.stApp { background: radial-gradient(circle at 100% 0%, #e8f1fd 0, transparent 38rem),
                     radial-gradient(circle at 0% 100%, #fdeee6 0, transparent 34rem), #fbfcfe; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #eef4fd 0%, #fdf3ee 100%); }
.hero { position: relative; overflow: hidden; border-radius: 20px; padding: 26px 32px; margin-bottom: 8px;
        background: linear-gradient(120deg, #184f95 0%, #2a78d6 55%, #4a3aa7 100%);
        box-shadow: 0 10px 26px rgba(42,120,214,.25); }
.hero h1 { color: #fff; margin: 0; padding: 0; font-size: 2rem; position: relative; z-index: 1; }
.hero p { color: #eef4ff; margin: 6px 0 0; position: relative; z-index: 1; }
.hero .icon { position: absolute; right: 34px; top: 50%; transform: translateY(-50%); font-size: 4rem;
              animation: float 4s ease-in-out infinite; }
.hero .bubble { position: absolute; border-radius: 50%; background: rgba(255,255,255,.10); }
.b1 { width: 170px; height: 170px; right: -30px; top: -70px; }
.b2 { width: 110px; height: 110px; right: 150px; bottom: -65px; }
.b3 { width: 46px; height: 46px; right: 290px; top: 14px; }
@keyframes float { 0%,100% { margin-top: 0; } 50% { margin-top: -10px; } }
@media (prefers-reduced-motion: reduce) { .hero .icon { animation: none; } }
@media (max-width: 640px) { .hero .icon, .hero .bubble { display: none; } }
[data-testid="stMetric"] { background: #fff; border-top: 4px solid #2a78d6 !important; border-radius: 14px;
                           box-shadow: 0 4px 14px rgba(20,40,80,.07); transition: transform .15s, box-shadow .15s; }
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: 0 10px 22px rgba(20,40,80,.13); }
[data-testid="stPlotlyChart"] { background: #fff; border-radius: 14px; overflow: hidden;
                                box-shadow: 0 4px 14px rgba(20,40,80,.07); }
.persona { display: flex; gap: 16px; align-items: center; background: #fff; border-radius: 14px;
           padding: 14px 20px; border-left: 8px solid var(--c); box-shadow: 0 4px 14px rgba(20,40,80,.07); }
.persona span { font-size: 2.6rem; }
.footer { text-align: center; color: #6b7280; font-size: .85rem; margin-top: 28px;
          padding-top: 14px; border-top: 1px dashed #cbd5e1; }
</style>
"""

PERSONA = {
    "Premium Customers": ("👑", "Sang Sultan: pendapatan tinggi, belanja tinggi"),
    "Average Customers": ("🛒", "Si Stabil: pendapatan dan belanja menengah"),
    "High Spending - Low Income": ("🎉", "Si Antusias: pendapatan rendah, gemar belanja"),
    "High Income - Low Spending": ("💼", "Si Hemat Mapan: pendapatan tinggi, jarang belanja"),
    "Low Income - Low Spending": ("🌱", "Si Cermat: pendapatan dan belanja rendah"),
}


def hero(icon, title, subtitle):
    st.html(f'<div class="hero"><div class="bubble b1"></div><div class="bubble b2"></div>'
            f'<div class="bubble b3"></div><div class="icon">{icon}</div>'
            f'<h1>{title}</h1><p>{subtitle}</p></div>')


def show(fig, height=400):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def summary(data):
    g = data.groupby("Customer Segment")
    out = g.agg(Pelanggan=("CustomerID", "count"), Usia=(AGE, "mean"),
                Pendapatan=(INC, "mean"), Spending=(SPD, "mean"))
    out["Porsi (%)"] = out["Pelanggan"] / len(data) * 100
    out["Perempuan (%)"] = g["Gender"].apply(lambda s: (s == "Female").mean() * 100)
    return out.reindex([s for s in SEGMENTS if s in out.index]).round(1)


# ---------- Filter global ----------
def sidebar_filters():
    st.sidebar.header("Filter")
    seg = st.sidebar.multiselect("Segmen", SEGMENTS, default=SEGMENTS, key="f_seg")
    gender = st.sidebar.multiselect("Gender", ["Female", "Male"], default=["Female", "Male"], key="f_gender")
    lo, hi = int(df[AGE].min()), int(df[AGE].max())
    age = st.sidebar.slider("Rentang usia", lo, hi, (lo, hi), key="f_age")
    data = df[df["Customer Segment"].isin(seg) & df["Gender"].isin(gender) & df[AGE].between(*age)]
    st.sidebar.caption(f"{len(data)} dari {len(df)} pelanggan ditampilkan")
    if data.empty:
        st.warning("Tidak ada pelanggan yang cocok dengan filter. Longgarkan filter di sidebar.")
        st.stop()
    return data


filtered = df


# ---------- Halaman ----------
def overview():
    hero("🛍️", "Overview", "Ringkasan basis pelanggan dan hasil segmentasi K-Means (K = 5)")
    data = filtered
    cols = st.columns(5)
    cols[0].metric("Total pelanggan", f"{len(data):,}", border=True)
    cols[1].metric("Rata-rata usia", f"{data[AGE].mean():.1f}", border=True)
    cols[2].metric("Rata-rata pendapatan", f"{data[INC].mean():.1f} k$", border=True)
    cols[3].metric("Rata-rata spending", f"{data[SPD].mean():.1f}", border=True)
    cols[4].metric("Jumlah segmen", data["Customer Segment"].nunique(), border=True)

    s = summary(data).reset_index()
    left, right = st.columns([3, 2])
    with left:
        fig = px.bar(s, x="Pelanggan", y="Customer Segment", color="Customer Segment",
                     color_discrete_map=COLOR, orientation="h", title="Distribusi cluster",
                     text=[f"{n} ({p:.1f}%)" for n, p in zip(s["Pelanggan"], s["Porsi (%)"])])
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(autorange="reversed", title=None, categoryorder="array", categoryarray=SEGMENTS)
        fig.update_xaxes(range=[0, s["Pelanggan"].max() * 1.25])
        fig.update_layout(showlegend=False)
        show(fig)
    with right:
        fig = px.pie(data, names="Gender", hole=0.55, color="Gender",
                     color_discrete_map=GENDER_COLOR, title="Komposisi gender")
        fig.update_traces(textinfo="label+percent", marker_line=dict(color="white", width=2))
        show(fig)

    top = s.loc[s["Pelanggan"].idxmax()]
    st.info(f"**Insight:** segmen terbesar adalah **{top['Customer Segment']}** "
            f"({top['Porsi (%)']:.1f}% dari data yang ditampilkan). "
            f"Perempuan mencakup {(data['Gender'] == 'Female').mean():.0%} pelanggan.")


def segmentation():
    hero("🎯", "Customer Segmentation", "Klaster dibentuk dari pendapatan tahunan dan spending score yang distandardisasi")
    data = filtered
    c = st.columns(3)
    c[0].metric("Silhouette score", f"{metrics['silhouette']:.3f}", help="Makin mendekati 1 makin baik", border=True)
    c[1].metric("Davies-Bouldin index", f"{metrics['dbi']:.3f}", help="Makin kecil makin baik", border=True)
    c[2].metric("Inertia", f"{metrics['inertia']:.2f}", border=True)

    show_centroid = st.toggle("Tampilkan centroid", value=True)
    fig = px.scatter(data, x=INC, y=SPD, color="Customer Segment", symbol="Customer Segment",
                     color_discrete_map=COLOR, symbol_map=SYMBOL,
                     category_orders={"Customer Segment": SEGMENTS}, labels=LABEL,
                     hover_data=["CustomerID", "Gender", AGE, "Cluster"])
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color="white")))
    if show_centroid:
        cen = centers[centers["Customer Segment"].isin(data["Customer Segment"])]
        fig.add_trace(go.Scatter(
            x=cen[INC], y=cen[SPD], mode="markers", name="Centroid",
            marker=dict(symbol="x", size=17, color="#0b0b0b", line=dict(width=2, color="white")),
            customdata=cen[["Customer Segment", "Cluster"]],
            hovertemplate="<b>Centroid %{customdata[0]}</b> (cluster %{customdata[1]})<br>"
                          "Pendapatan %{x:.1f} k$<br>Spending %{y:.1f}<extra></extra>"))
    show(fig, 560)
    st.caption("Centroid dihitung dari seluruh data, sehingga tidak bergeser saat difilter.")

    st.subheader("Koordinat centroid")
    st.dataframe(centers[["Cluster", "Customer Segment", INC, SPD]].round(2), hide_index=True, width="stretch")

    with st.expander("Mengapa K = 5? (Elbow dan Silhouette)"):
        a, b = st.columns(2)
        with a:
            fig = px.line(k_eval, x="K", y="Inertia", markers=True, title="Elbow method")
            fig.add_vline(x=5, line_dash="dot", line_color="gray")
            show(fig, 330)
        with b:
            fig = px.line(k_eval.dropna(), x="K", y="Silhouette", markers=True, title="Silhouette score")
            fig.add_vline(x=5, line_dash="dot", line_color="gray")
            show(fig, 330)
        st.write("K = 5 memberi silhouette score tertinggi pada rentang K = 2 sampai 10.")


def profiling():
    hero("👥", "Customer Profiling", "Sebaran usia, pendapatan, spending score, dan gender")
    data = filtered
    group = st.radio("Kelompokkan berdasarkan", ["Segmen", "Gender"], horizontal=True)
    split = group == "Segmen" and st.checkbox("Pisahkan tiap segmen berdasarkan gender")
    x = "Customer Segment" if group == "Segmen" else "Gender"
    color = "Gender" if split else x
    cmap = GENDER_COLOR if color == "Gender" else COLOR
    for tab, col in zip(st.tabs(["Usia", "Pendapatan", "Spending score"]), NUMERIC):
        with tab:
            fig = px.box(data, x=x, y=col, color=color, color_discrete_map=cmap, labels=LABEL,
                         points="all", hover_data=["CustomerID"],
                         category_orders={"Customer Segment": SEGMENTS, "Gender": ["Female", "Male"]})
            fig.update_layout(showlegend=split, boxmode="group" if split else "overlay")
            fig.update_xaxes(title=None)
            show(fig, 480)

    st.subheader("Gender per segmen")
    pct = (pd.crosstab(data["Customer Segment"], data["Gender"], normalize="index") * 100).round(1)
    long = pct.reset_index().melt(id_vars="Customer Segment", value_name="Persen")
    fig = px.bar(long, x="Persen", y="Customer Segment", color="Gender", orientation="h",
                 color_discrete_map=GENDER_COLOR, text_auto=".1f",
                 category_orders={"Customer Segment": SEGMENTS})
    fig.update_traces(marker_line=dict(color="white", width=2))
    fig.update_yaxes(title=None)
    show(fig, 340)


def comparison():
    hero("⚖️", "Segment Comparison", "Bandingkan karakteristik antar segmen")
    data = filtered
    s = summary(data)
    st.dataframe(s, width="stretch")

    metric_map = {"Usia": "Rata-rata usia", "Pendapatan": "Rata-rata pendapatan (k$)",
                  "Spending": "Rata-rata spending score"}
    for area, (col, title) in zip(st.columns(3), metric_map.items()):
        with area:
            fig = px.bar(s.reset_index(), x="Customer Segment", y=col, color="Customer Segment",
                         color_discrete_map=COLOR, text_auto=".1f", title=title)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(showticklabels=False, title=None)
            fig.update_yaxes(title=None)
            show(fig, 330)
    st.markdown(" &nbsp; ".join(
        f"<span style='color:{COLOR[n]}'>■</span> {n}" for n in s.index), unsafe_allow_html=True)

    st.subheader("Head-to-head")
    if len(s) < 2:
        st.write("Pilih minimal dua segmen di filter untuk membandingkan.")
        return
    a, b = st.columns(2)
    first = a.selectbox("Segmen A", s.index, index=0)
    second = b.selectbox("Segmen B", s.index, index=1)
    cols = st.columns(4)
    for area, (col, title) in zip(cols, {**metric_map, "Porsi (%)": "Porsi pelanggan (%)"}.items()):
        diff = s.loc[first, col] - s.loc[second, col]
        area.metric(f"{title}: A", f"{s.loc[first, col]:.1f}", f"{diff:+.1f} vs B",
                    delta_color="off", border=True)


PLAYBOOK = {
    "Premium Customers": dict(
        priority="Prioritas 1 · Pertahankan", goal="Jaga loyalitas dan naikkan nilai per pelanggan",
        actions=["Program membership VIP dengan benefit eksklusif",
                 "Akses awal ke koleksi baru dan event khusus",
                 "Rekomendasi personal dan bundling produk premium"],
        kpi="Retention rate, frekuensi kunjungan, nilai transaksi rata-rata"),
    "High Income - Low Spending": dict(
        priority="Prioritas 2 · Aktifkan", goal="Ubah daya beli menjadi transaksi",
        actions=["Survei singkat untuk mencari alasan belanja rendah",
                 "Kampanye personal yang menonjolkan kualitas dan pengalaman",
                 "Undangan trial, personal shopper, atau event tenant premium"],
        kpi="Conversion rate kampanye, kenaikan spending score"),
    "Average Customers": dict(
        priority="Prioritas 3 · Kembangkan", goal="Dorong naik kelas; ini basis terbesar",
        actions=["Loyalty points dengan target bertingkat",
                 "Promo cross-selling antar tenant",
                 "Kampanye musiman dan akhir pekan"],
        kpi="Partisipasi loyalty, jumlah item per transaksi"),
    "High Spending - Low Income": dict(
        priority="Prioritas 4 · Jaga keterlibatan", goal="Pertahankan antusiasme dengan penawaran terjangkau",
        actions=["Promo bundling dan flash sale",
                 "Konten media sosial, program referral",
                 "Hindari dorongan cicilan yang agresif"],
        kpi="Repeat visit, jumlah referral, redemption rate"),
    "Low Income - Low Spending": dict(
        priority="Prioritas 5 · Efisien", goal="Jangkau dengan biaya pemasaran rendah",
        actions=["Voucher diskon dan promo kebutuhan pokok",
                 "Komunikasi massal berbiaya rendah",
                 "Program hari hemat di jam sepi"],
        kpi="Redemption rate, biaya kampanye per transaksi"),
}


def recommendations():
    hero("💡", "Business Recommendations", "Strategi per segmen. Angka profil dihitung dari seluruh pelanggan.")
    s = summary(df)
    order = sorted(PLAYBOOK, key=lambda n: PLAYBOOK[n]["priority"])
    for tab, name in zip(st.tabs(order), order):
        with tab:
            row, plan = s.loc[name], PLAYBOOK[name]
            emoji, tagline = PERSONA[name]
            st.html(f'<div class="persona" style="--c:{COLOR[name]}"><span>{emoji}</span>'
                    f'<div><b>{name}</b><br>{tagline}</div></div>')
            st.subheader(plan["priority"])
            st.write(f"**Tujuan:** {plan['goal']}")
            cols = st.columns(4)
            cols[0].metric("Pelanggan", f"{int(row['Pelanggan'])} ({row['Porsi (%)']:.1f}%)", border=True)
            cols[1].metric("Rata-rata usia", f"{row['Usia']:.1f}", border=True)
            cols[2].metric("Rata-rata pendapatan", f"{row['Pendapatan']:.1f} k$", border=True)
            cols[3].metric("Rata-rata spending", f"{row['Spending']:.1f}", border=True)
            st.markdown("**Aksi yang disarankan**\n" + "\n".join(f"- {a}" for a in plan["actions"]))
            st.success(f"**KPI yang dipantau:** {plan['kpi']}")
    st.caption("Rekomendasi adalah usulan awal yang perlu diuji (misalnya A/B test). "
               "Data tidak memuat transaksi, sehingga dampak pendapatan belum bisa diperkirakan.")


def predict_segments(points):
    """Segmen untuk titik (pendapatan, spending) memakai scaler dan model yang sama."""
    X = scaler.transform(points[FEATURES])
    return pd.Series(model.predict(X), index=points.index).map(names), model.transform(X)


def prediction():
    hero("🔮", "Prediksi Segmen", "Masukkan data pelanggan baru dan lihat segmennya")
    a, b = st.columns(2)
    income = a.number_input("Pendapatan tahunan (k$)", 0, 300, 60)
    score = b.slider("Spending score (1-100)", 1, 100, 50)

    point = pd.DataFrame({INC: [income], SPD: [score]})
    segments, distances = predict_segments(point)
    name = segments.iloc[0]
    emoji, tagline = PERSONA[name]
    st.html(f'<div class="persona" style="--c:{COLOR[name]}"><span>{emoji}</span>'
            f'<div><b>{name}</b><br>{tagline}</div></div>')

    if not df[INC].min() <= income <= df[INC].max():
        st.warning(f"Pendapatan di luar rentang data latih ({df[INC].min()} sampai {df[INC].max()} k$), "
                   "sehingga hasilnya kurang bisa diandalkan.")
    first, second = sorted(distances[0])[:2]
    if second and first / second > 0.75:
        other = names[int(distances[0].argsort()[1])]
        st.info(f"Posisinya dekat batas dua segmen. Alternatif terdekat: **{other}**.")

    left, right = st.columns([3, 2])
    with left:
        fig = px.scatter(df, x=INC, y=SPD, color="Customer Segment", color_discrete_map=COLOR,
                         symbol="Customer Segment", symbol_map=SYMBOL, labels=LABEL, opacity=0.45,
                         category_orders={"Customer Segment": SEGMENTS}, title="Posisi pelanggan baru")
        fig.add_trace(go.Scatter(x=[income], y=[score], mode="markers", name="Pelanggan baru",
                                 marker=dict(symbol="star", size=24, color="#0b0b0b",
                                             line=dict(width=2, color="white"))))
        show(fig, 500)
    with right:
        plan = PLAYBOOK[name]
        st.subheader(plan["priority"])
        st.write(f"**Tujuan:** {plan['goal']}")
        st.markdown("\n".join(f"- {x}" for x in plan["actions"]))
        st.success(f"**KPI:** {plan['kpi']}")


def simulation():
    hero("🧪", "Simulasi Kampanye", "Bagaimana jika sebagian pelanggan jadi lebih banyak belanja?")
    a, b, c = st.columns(3)
    source = a.selectbox("Segmen sasaran", ["High Income - Low Spending", "Average Customers",
                                            "Low Income - Low Spending"])
    share = b.slider("Pelanggan yang merespons (%)", 0, 100, 20, step=5)
    boost = c.slider("Kenaikan spending score (poin)", 0, 80, 40, step=5)

    members = df[df["Customer Segment"] == source].sort_values(SPD, ascending=False)
    chosen = members.head(round(len(members) * share / 100)).index
    after = df.copy()
    after.loc[chosen, SPD] = (after.loc[chosen, SPD] + boost).clip(upper=100)
    if len(chosen):
        after.loc[chosen, "Customer Segment"] = predict_segments(after.loc[chosen])[0]

    moved = int((after["Customer Segment"] != df["Customer Segment"]).sum())
    cols = st.columns(3)
    cols[0].metric("Pelanggan merespons", len(chosen), border=True)
    cols[1].metric("Pindah segmen", moved, border=True)
    cols[2].metric("Rata-rata spending score", f"{after[SPD].mean():.1f}",
                   f"{after[SPD].mean() - df[SPD].mean():+.1f}", border=True)

    table = pd.DataFrame({
        "Sebelum": df["Customer Segment"].value_counts(),
        "Sesudah": after["Customer Segment"].value_counts(),
    }).reindex(SEGMENTS).fillna(0).astype(int)
    long = table.rename_axis("Segmen").reset_index().melt(id_vars="Segmen", var_name="Kondisi",
                                                          value_name="Pelanggan")
    fig = px.bar(long, x="Segmen", y="Pelanggan", color="Kondisi", barmode="group", text_auto=True,
                 color_discrete_map={"Sebelum": "#a8a7a1", "Sesudah": "#2a78d6"},
                 title="Jumlah pelanggan per segmen")
    fig.update_xaxes(title=None)
    show(fig, 430)
    table["Perubahan"] = table["Sesudah"] - table["Sebelum"]
    st.dataframe(table, width="stretch")
    st.caption("Ini skenario pengandaian, bukan prediksi. Angka respons dan kenaikan skor adalah asumsi kamu. "
               "Responden dipilih dari yang spending score-nya paling tinggi di segmen sasaran, "
               "lalu segmennya dihitung ulang dengan model K-Means yang sama.")


@st.cache_data
def build_pdf():
    s = summary(df)
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()

    def line(text, size=10, style="", h=5.5):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, h, text, new_x="LMARGIN", new_y="NEXT")

    pdf.set_fill_color(24, 79, 149)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_xy(10, 8)
    pdf.cell(0, 8, "Laporan Segmentasi Pelanggan Mall")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(10, 18)
    pdf.cell(0, 6, "Metode: K-Means (K = 5) pada pendapatan tahunan dan spending score")
    pdf.set_xy(10, 36)

    line("Ringkasan", 13, "B", 8)
    line(f"Total pelanggan: {len(df)}  |  Rata-rata usia: {df[AGE].mean():.1f} tahun  |  "
         f"Rata-rata pendapatan: {df[INC].mean():.1f} k$  |  Rata-rata spending: {df[SPD].mean():.1f}")
    line(f"Perempuan: {(df['Gender'] == 'Female').mean():.0%}  |  "
         f"Silhouette score: {metrics['silhouette']:.3f}  |  Davies-Bouldin: {metrics['dbi']:.3f}")
    pdf.ln(3)

    ev = agglo["evaluation"]
    line("Perbandingan model: " + "; ".join(
        f"{r['Algoritma']} silhouette {r['Silhouette']:.3f}, DBI {r['Davies-Bouldin']:.3f}"
        for _, r in ev.iterrows()) + ". Model terpilih: K-Means.")
    pdf.ln(3)

    line("Distribusi segmen", 13, "B", 8)
    for name, row in s.iterrows():
        y = pdf.get_y()
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(55, 6, name)
        width = 100 * row["Pelanggan"] / s["Pelanggan"].max()
        pdf.set_fill_color(*bytes.fromhex(COLOR[name][1:]))
        pdf.rect(66, y + 1, width, 4, "F")
        pdf.set_xy(68 + width, y)
        pdf.cell(30, 6, f"{int(row['Pelanggan'])} ({row['Porsi (%)']:.1f}%)")
        pdf.set_xy(10, y + 6)
    pdf.ln(4)

    line("Profil segmen", 13, "B", 8)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_fill_color(255, 255, 255)
    with pdf.table(col_widths=(55, 20, 18, 30, 25, 27), text_align="LEFT") as t:
        t.row(["Segmen", "Jumlah", "Usia", "Pendapatan (k$)", "Spending", "Perempuan (%)"])
        for name, r in s.iterrows():
            t.row([name, str(int(r["Pelanggan"])), f"{r['Usia']:.1f}", f"{r['Pendapatan']:.1f}",
                   f"{r['Spending']:.1f}", f"{r['Perempuan (%)']:.1f}"])

    pdf.add_page()
    line("Rekomendasi strategi", 13, "B", 8)
    for name in sorted(PLAYBOOK, key=lambda n: PLAYBOOK[n]["priority"]):
        plan = PLAYBOOK[name]
        with pdf.unbreakable() as _:
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(0, 6, f"{name} ({plan['priority'].replace(chr(183), '-')})",
                           new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            for text in [f"Tujuan: {plan['goal']}", *[f"- {x}" for x in plan["actions"]],
                         f"KPI: {plan['kpi']}"]:
                pdf.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    line("Catatan: rekomendasi adalah usulan awal yang perlu diuji. Data tidak memuat transaksi, "
         "sehingga dampak pendapatan belum bisa diperkirakan.", 9, "I")
    return bytes(pdf.output())


def report():
    hero("📄", "Laporan", "Unduh ringkasan untuk manajemen dalam bentuk PDF")
    st.markdown("Isi laporan:\n- Ringkasan KPI dan evaluasi model\n- Distribusi dan profil tiap segmen\n"
                "- Rekomendasi strategi dan KPI per segmen")
    st.caption("Laporan selalu memakai seluruh data pelanggan (tidak terpengaruh filter).")
    st.download_button("⬇️ Download laporan PDF", build_pdf(), "laporan_segmentasi.pdf",
                       "application/pdf", type="primary")


def agglomerative():
    hero("🌳", "Agglomerative Clustering", "Pembanding K-Means: hierarchical clustering dengan linkage ward")
    ev = agglo["evaluation"]
    st.subheader("Perbandingan metrik evaluasi")
    st.dataframe(ev.style.format({"Silhouette": "{:.4f}", "Davies-Bouldin": "{:.4f}",
                                  "Calinski-Harabasz": "{:.2f}"}), hide_index=True, width="stretch")
    km, ag = ev.iloc[0], ev.iloc[1]
    st.success(f"**Model terpilih: K-Means.** Silhouette {km['Silhouette']:.4f} vs {ag['Silhouette']:.4f}, "
               f"Davies-Bouldin {km['Davies-Bouldin']:.4f} vs {ag['Davies-Bouldin']:.4f} (lebih kecil lebih baik), "
               f"Calinski-Harabasz {km['Calinski-Harabasz']:.1f} vs {ag['Calinski-Harabasz']:.1f}. "
               "Selisihnya tipis, tetapi K-Means unggul di ketiga metrik, dan K-Means bisa memprediksi pelanggan baru.")
    st.caption("Metrik dihitung pada data yang distandardisasi, sama seperti di notebook.")

    t1, t2, t3, t4 = st.tabs(["Hasil klaster", "Dendrogram", "Silhouette per K", "Kesesuaian dengan K-Means"])
    with t1:
        a, b = st.columns(2)
        for area, col, title in [(a, "Customer Segment", "K-Means (K=5)"),
                                 (b, "Agglo Segment", "Agglomerative (K=5)")]:
            with area:
                fig = px.scatter(df, x=INC, y=SPD, color=col, symbol=col, color_discrete_map=COLOR,
                                 symbol_map=SYMBOL, labels=LABEL, title=title,
                                 category_orders={col: SEGMENTS})
                fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
                fig.update_layout(legend=dict(orientation="h", y=-0.25))
                show(fig, 470)
        st.caption("Warna dan nama segmen disamakan berdasarkan posisi pusat klaster, "
                   "sehingga kedua grafik bisa dibandingkan langsung.")
    with t2:
        Z = linkage(agglo["X"], "ward")
        tree = dendrogram(Z, no_plot=True)
        fig = go.Figure()
        for xs, ys in zip(tree["icoord"], tree["dcoord"]):
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#5b6472", width=1),
                                     hoverinfo="skip", showlegend=False))
        cut = (Z[-4, 2] + Z[-5, 2]) / 2
        fig.add_hline(y=cut, line_dash="dash", line_color="#eb6834",
                      annotation_text="Potongan untuk K = 5", annotation_position="top left")
        fig.update_xaxes(showticklabels=False, title="Pelanggan (200)")
        fig.update_yaxes(title="Jarak (ward)")
        fig.update_layout(title="Dendrogram")
        show(fig, 480)
        st.caption("Garis oranye memotong dendrogram menjadi 5 cabang, sesuai K yang dipilih.")
    with t3:
        ke = k_eval.dropna()
        data = pd.concat([ke.assign(Algoritma="K-Means")[["K", "Silhouette", "Algoritma"]],
                          agglo["k_eval"].assign(Algoritma="Agglomerative")])
        fig = px.line(data, x="K", y="Silhouette", color="Algoritma", markers=True,
                      color_discrete_map={"K-Means": "#2a78d6", "Agglomerative": "#eb6834"},
                      title="Silhouette score untuk K = 2 sampai 10")
        fig.add_vline(x=5, line_dash="dot", line_color="gray")
        show(fig, 420)
        st.write("Kedua algoritma sama-sama memuncak di K = 5.")
    with t4:
        ct = pd.crosstab(df["Customer Segment"], df["Agglo Segment"]).reindex(
            index=SEGMENTS, columns=SEGMENTS, fill_value=0)
        same = int((df["Customer Segment"] == df["Agglo Segment"]).sum())
        c = st.columns(2)
        c[0].metric("Pelanggan dengan segmen sama", f"{same} dari {len(df)} ({same / len(df):.1%})", border=True)
        c[1].metric("Adjusted Rand Index", f"{agglo['ari']:.3f}", help="1 berarti dua klaster identik", border=True)
        fig = px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                        labels=dict(x="Segmen Agglomerative", y="Segmen K-Means", color="Pelanggan"))
        show(fig, 430)
        diff = df[df["Customer Segment"] != df["Agglo Segment"]]
        with st.expander(f"Lihat {len(diff)} pelanggan yang segmennya berbeda"):
            st.dataframe(diff[["CustomerID", "Gender", AGE, INC, SPD, "Customer Segment", "Agglo Segment"]],
                         hide_index=True, width="stretch")


def customer_data():
    hero("🗂️", "Customer Data", "Cari, lihat, dan unduh data pelanggan beserta segmennya")
    data = filtered
    query = st.text_input("Cari CustomerID", placeholder="contoh: 25")
    if query.strip():
        data = data[data["CustomerID"].astype(str) == query.strip().lstrip("0")]
    st.write(f"{len(data)} pelanggan")
    st.dataframe(data, hide_index=True, width="stretch", height=480)
    st.download_button("⬇️ Download CSV", data.to_csv(index=False).encode("utf-8"),
                       "customer_segments.csv", "text/csv", type="primary", disabled=data.empty)


pages = [
    st.Page(overview, title="Overview", icon="📊", default=True),
    st.Page(segmentation, title="Customer Segmentation", icon="🎯"),
    st.Page(profiling, title="Customer Profiling", icon="👥"),
    st.Page(comparison, title="Segment Comparison", icon="⚖️"),
    st.Page(recommendations, title="Business Recommendations", icon="💡"),
    st.Page(prediction, title="Prediksi Segmen", icon="🔮"),
    st.Page(simulation, title="Simulasi Kampanye", icon="🧪"),
    st.Page(report, title="Laporan PDF", icon="📄"),
    st.Page(agglomerative, title="Agglomerative", icon="🌳"),
    st.Page(customer_data, title="Customer Data", icon="🗂️"),
]
page = st.navigation(pages)
for key in ("f_seg", "f_gender", "f_age"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
if page.title not in ("Business Recommendations", "Prediksi Segmen", "Simulasi Kampanye", "Laporan PDF", "Agglomerative"):
    filtered = sidebar_filters()
st.html(CSS)
page.run()
st.html('<div class="footer">🛍️ Dashboard Segmentasi Pelanggan Mall · K-Means (K = 5)</div>')
