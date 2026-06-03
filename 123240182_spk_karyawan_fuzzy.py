import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="SPK Karyawan Terbaik - Fuzzy Mamdani", layout="wide")

NORM_RANGES = {
    "tasks_completed":          (20, 59),
    "average_task_quality":     (5,  9),
    "projects_led":             (0,  4),
    "client_satisfaction_score":(50, 99),
    "hours_worked":             (30, 49),
    "deadline_met_score":       (5,  9),
    "innovation_score":         (1,  9),
    "efficiency_score":         (5,  9),
}

def normalize(val, col):
    lo, hi = NORM_RANGES[col]
    return round(float(np.clip((val - lo) / (hi - lo) * 100, 0, 100)), 2)

@st.cache_data
def load_data():
    df = pd.read_csv("structured_data_200_clean.csv")
    df.columns = df.columns.str.strip()

    for col in NORM_RANGES:
        df[col + "_norm"] = df[col].apply(lambda v: normalize(v, col))

    df["Kinerja"]      = df[["tasks_completed_norm",
                              "average_task_quality_norm",
                              "efficiency_score_norm"]].mean(axis=1).round(2)
    df["Kedisiplinan"] = df[["hours_worked_norm",
                              "deadline_met_score_norm"]].mean(axis=1).round(2)
    df["Sikap"]        = df["client_satisfaction_score_norm"].round(2)
    df["Inovasi"]      = df["innovation_score_norm"].round(2)
    df["KerjaTim"]     = df[["projects_led_norm",
                              "client_satisfaction_score_norm"]].mean(axis=1).round(2)

    df["Nama"] = df["employee_id"].astype(str)
    return df

df = load_data()
list_karyawan = df["Nama"].tolist()
KRITERIA = ["Kinerja", "Kedisiplinan", "Sikap", "Inovasi", "KerjaTim"]
KRITERIA_LABEL = {
    "Kinerja":      "Kinerja (Performance)",
    "Kedisiplinan": "Kedisiplinan (Kehadiran & Deadline)",
    "Sikap":        "Sikap & Kepuasan Klien",
    "Inovasi":      "Inovasi & Kreativitas",
    "KerjaTim":     "Kemampuan Kerja Tim",
}

u = np.arange(0, 101, 1)

MF_PARAMS = {
    "Rendah": ("trimf", [0,   0,  50]),
    "Sedang": ("trimf", [20, 50,  80]),
    "Tinggi": ("trimf", [50, 100, 100]),
}
MF_PARAMS_INPUT  = MF_PARAMS
MF_PARAMS_OUTPUT = MF_PARAMS

def make_3mf(universe, name, params=None):
    if params is None:
        params = MF_PARAMS_INPUT
    var = ctrl.Antecedent(universe, name)
    for label, (fn, pts) in params.items():
        var[label] = fuzz.trimf(universe, pts)
    return var

@st.cache_resource
def build_fuzzy_system():
    kinerja_v      = make_3mf(u, "Kinerja")
    kedisiplinan_v = make_3mf(u, "Kedisiplinan")
    sikap_v        = make_3mf(u, "Sikap")
    inovasi_v      = make_3mf(u, "Inovasi")
    kerjatim_v     = make_3mf(u, "KerjaTim")

    skor_v = ctrl.Consequent(u, "Skor", defuzzify_method="centroid")
    for label, (fn, pts) in MF_PARAMS_OUTPUT.items():
        skor_v[label] = fuzz.trimf(u, pts)

    R="Rendah"; S="Sedang"; T="Tinggi"
    k=kinerja_v; d=kedisiplinan_v; s=sikap_v; n=inovasi_v; tm=kerjatim_v; sc=skor_v

    rules = [
        ctrl.Rule(k[R] & d[R] & s[R] & n[R] & tm[R],  sc[R]),
        ctrl.Rule(k[R] & d[R] & s[R] & n[S] & tm[R],  sc[R]),
        ctrl.Rule(k[R] & d[R] & s[S] & n[R] & tm[R],  sc[R]),
        ctrl.Rule(k[R] & d[S] & s[R] & n[R] & tm[R],  sc[R]),
        ctrl.Rule(k[R] & d[R] & s[R] & n[R] & tm[S],  sc[R]),
        ctrl.Rule(k[R] & n[R] & tm[R],                 sc[R]),

        ctrl.Rule(k[S] & d[S] & s[S] & n[S] & tm[S],  sc[S]),
        ctrl.Rule(k[S] & d[S] & s[S] & n[R] & tm[S],  sc[S]),
        ctrl.Rule(k[S] & d[T] & s[S] & n[S] & tm[R],  sc[S]),
        ctrl.Rule(k[S] & d[S] & s[T] & n[S] & tm[T],  sc[S]),
        ctrl.Rule(k[R] & d[S] & s[S] & n[S] & tm[S],  sc[S]),
        ctrl.Rule(k[S] & d[R] & s[S] & n[S] & tm[S],  sc[S]),
        ctrl.Rule(k[T] & d[S] & s[S] & n[R] & tm[S],  sc[S]),
        ctrl.Rule(k[S] & s[S] & n[S],                  sc[S]),

        ctrl.Rule(k[T] & d[T] & s[T] & n[T] & tm[T],  sc[T]),
        ctrl.Rule(k[T] & d[T] & s[T] & n[S] & tm[T],  sc[T]),
        ctrl.Rule(k[T] & d[T] & s[S] & n[T] & tm[T],  sc[T]),
        ctrl.Rule(k[T] & d[S] & s[T] & n[T] & tm[T],  sc[T]),
        ctrl.Rule(k[S] & d[T] & s[T] & n[T] & tm[T],  sc[T]),
        ctrl.Rule(k[T] & d[T] & s[T] & n[T] & tm[S],  sc[T]),
        ctrl.Rule(k[T] & d[T] & tm[T],                 sc[T]),
    ]

    karyawan_ctrl = ctrl.ControlSystem(rules)
    return karyawan_ctrl, kinerja_v, kedisiplinan_v, sikap_v, inovasi_v, kerjatim_v, skor_v

karyawan_ctrl, kinerja_v, kedisiplinan_v, sikap_v, inovasi_v, kerjatim_v, skor_v = build_fuzzy_system()

VAR_MAP = {
    "Kinerja": kinerja_v, "Kedisiplinan": kedisiplinan_v,
    "Sikap": sikap_v, "Inovasi": inovasi_v, "KerjaTim": kerjatim_v,
}

RULE_TABLE = [
    (1,  "Rendah","Rendah","Rendah","Rendah","Rendah", "Rendah"),
    (2,  "Rendah","Rendah","Rendah","Sedang","Rendah", "Rendah"),
    (3,  "Rendah","Rendah","Sedang","Rendah","Rendah", "Rendah"),
    (4,  "Rendah","Sedang","Rendah","Rendah","Rendah", "Rendah"),
    (5,  "Rendah","Rendah","Rendah","Rendah","Sedang", "Rendah"),
    (6,  "Rendah","*",     "*",     "Rendah","Rendah", "Rendah"),
    (7,  "Sedang","Sedang","Sedang","Sedang","Sedang", "Sedang"),
    (8,  "Sedang","Sedang","Sedang","Rendah","Sedang", "Sedang"),
    (9,  "Sedang","Tinggi","Sedang","Sedang","Rendah", "Sedang"),
    (10, "Sedang","Sedang","Tinggi","Sedang","Tinggi", "Sedang"),
    (11, "Rendah","Sedang","Sedang","Sedang","Sedang", "Sedang"),
    (12, "Sedang","Rendah","Sedang","Sedang","Sedang", "Sedang"),
    (13, "Tinggi","Sedang","Sedang","Rendah","Sedang", "Sedang"),
    (14, "Sedang","*",     "Sedang","Sedang","*",      "Sedang"),
    (15, "Tinggi","Tinggi","Tinggi","Tinggi","Tinggi", "Tinggi"),
    (16, "Tinggi","Tinggi","Tinggi","Sedang","Tinggi", "Tinggi"),
    (17, "Tinggi","Tinggi","Sedang","Tinggi","Tinggi", "Tinggi"),
    (18, "Tinggi","Sedang","Tinggi","Tinggi","Tinggi", "Tinggi"),
    (19, "Sedang","Tinggi","Tinggi","Tinggi","Tinggi", "Tinggi"),
    (20, "Tinggi","Tinggi","Tinggi","Tinggi","Sedang", "Tinggi"),
    (21, "Tinggi","Tinggi","*",     "*",     "Tinggi", "Tinggi"),
]

SKOR_COLORS = {
    "Rendah": ("#e74c3c", "⚠️"),
    "Sedang": ("#f1c40f", "🔶"),
    "Tinggi": ("#27ae60", "✅"),
}

def run_fuzzy(vals: dict) -> float:
    sim = ctrl.ControlSystemSimulation(karyawan_ctrl)
    for k, v in vals.items():
        sim.input[k] = float(v)
    sim.compute()
    if "Skor" not in sim.output:
        return float(np.mean(list(vals.values())))
    return sim.output["Skor"]


def get_label(score: float) -> str:
    if score < 40:   return "Rendah"
    elif score < 65: return "Sedang"
    else:            return "Tinggi"


def membership_degree(variable, val: float) -> dict:
    return {
        term: round(float(fuzz.interp_membership(variable.universe, variable[term].mf, val)), 4)
        for term in variable.terms
    }


def mf_figure(variable, title: str, highlight_val=None):
    fig, ax = plt.subplots(figsize=(5, 3))
    palette = ["#e74c3c", "#f1c40f", "#27ae60"]
    for i, (label, term) in enumerate(variable.terms.items()):
        ax.plot(variable.universe, term.mf, label=label,
                color=palette[i % len(palette)], linewidth=2)
    if highlight_val is not None:
        ax.axvline(highlight_val, color="black", linestyle="--", linewidth=1.5,
                   label=f"Nilai = {highlight_val}")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Nilai (ternormalisasi 0–100)"); ax.set_ylabel("μ")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(-0.05, 1.15); ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


st.sidebar.image("https://img.icons8.com/fluency/96/star-half-empty.png", width=60)
st.sidebar.title("SPK Karyawan Terbaik")
st.sidebar.caption("Metode: Fuzzy Mamdani")
st.sidebar.markdown("---")

pilihan_halaman = st.sidebar.selectbox(
    "Pilih Halaman:",
    [
        "📋 Page 1 - Data Karyawan",
        "📐 Page 2 - Fungsi Keanggotaan",
        "📜 Page 3 - Rule Base",
        "🏆 Page 4 - Simulasi & Hasil",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Keterangan Kategori Fuzzy:**")
for cat, (color, icon) in SKOR_COLORS.items():
    st.sidebar.markdown(f"{icon} **{cat}**")


if "Page 1" in pilihan_halaman:
    st.title("📋 Data Karyawan")
    st.write(
        "Sistem Pendukung Keputusan ini menggunakan **Fuzzy Mamdani** untuk menilai dan "
        "menentukan karyawan terbaik berdasarkan **5 kriteria** dengan **3 kategori** fuzzy per variabel "
        "(Rendah, Sedang, Tinggi). Data mentah dinormalisasi ke skala 0–100 sebelum diolah."
    )

    st.subheader("Data Mentah (Raw Dataset)")
    raw_cols = ["employee_id", "tasks_completed", "average_task_quality", "projects_led",
                "client_satisfaction_score", "hours_worked", "deadline_met_score",
                "innovation_score", "efficiency_score"]
    st.dataframe(df[raw_cols], use_container_width=True, hide_index=True)

    st.subheader("Data Setelah Normalisasi & Komposisi Kriteria")
    display_cols = ["Nama"] + KRITERIA
    st.dataframe(
        df[display_cols].rename(columns={"Nama": "ID Karyawan", **KRITERIA_LABEL}),
        use_container_width=True, hide_index=True
    )

    st.subheader("Pemetaan Kolom Dataset → Kriteria Fuzzy")
    mapping_data = {
        "Kriteria Fuzzy": list(KRITERIA_LABEL.values()),
        "Kolom Sumber (dataset)": [
            "tasks_completed, average_task_quality, efficiency_score (rata-rata normalisasi)",
            "hours_worked, deadline_met_score (rata-rata normalisasi)",
            "client_satisfaction_score (normalisasi)",
            "innovation_score (normalisasi)",
            "projects_led, client_satisfaction_score (rata-rata normalisasi)",
        ],
        "Range Asli": [
            "20–59, 5–9, 5–9",
            "30–49, 5–9",
            "50–99",
            "1–9",
            "0–4, 50–99",
        ],
    }
    st.dataframe(pd.DataFrame(mapping_data), use_container_width=True, hide_index=True)

    st.subheader("Keterangan Kriteria")
    cols = st.columns(5)
    icons = ["📈", "⏰", "🤝", "💡", "👥"]
    descs = [
        "Gabungan: jumlah tugas selesai, kualitas tugas, dan efisiensi kerja.",
        "Gabungan: jam kerja dan ketepatan penyelesaian deadline.",
        "Kepuasan klien sebagai cerminan sikap dan profesionalisme.",
        "Kemampuan menghasilkan ide dan solusi baru.",
        "Gabungan: proyek yang dipimpin dan kepuasan klien.",
    ]
    for col, kr, icon, desc in zip(cols, KRITERIA, icons, descs):
        with col:
            st.info(f"{icon} **{KRITERIA_LABEL[kr]}**\n\n{desc}\n\n*Skala: 0 – 100 (ternormalisasi)*")

    st.subheader("Statistik Deskriptif (Nilai Ternormalisasi)")
    st.dataframe(
        df[KRITERIA].describe().round(2).rename(columns=KRITERIA_LABEL),
        use_container_width=True
    )


elif "Page 2" in pilihan_halaman:
    st.title("📐 Fungsi Keanggotaan (Membership Functions)")
    st.write(
        "Setiap variabel input memiliki **3 himpunan fuzzy**: Rendah, Sedang, Tinggi. "
        "Semua menggunakan **fungsi segitiga (trimf)** pada semesta pembicaraan 0–100 (ternormalisasi)."
    )

    st.subheader("Variabel Input")
    vars_input = [kinerja_v, kedisiplinan_v, sikap_v, inovasi_v, kerjatim_v]
    labels_input = [KRITERIA_LABEL[k] for k in KRITERIA]

    row1 = st.columns(3)
    row2 = st.columns(2)
    for i, (var, lbl) in enumerate(zip(vars_input, labels_input)):
        col = row1[i] if i < 3 else row2[i - 3]
        with col:
            st.pyplot(mf_figure(var, lbl))

    st.subheader("Variabel Output — Skor Karyawan")
    col_out, _ = st.columns([2, 1])
    with col_out:
        st.pyplot(mf_figure(skor_v, "Skor Karyawan (Output)"))

    st.subheader("Tabel Parameter Fungsi Keanggotaan")
    rows = []
    for label, (fn, pts) in MF_PARAMS_INPUT.items():
        rows.append({"Himpunan": label, "Fungsi": "trimf", "Parameter": str(pts), "Berlaku untuk": "Semua variabel input"})
    for label, (fn, pts) in MF_PARAMS_OUTPUT.items():
        rows.append({"Himpunan": label, "Fungsi": "trimf", "Parameter": str(pts), "Berlaku untuk": "Output (Skor)"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


elif "Page 3" in pilihan_halaman:
    st.title("📜 Rule Base — Basis Aturan Fuzzy Mamdani")
    st.write(
        f"Sistem ini menggunakan **{len(RULE_TABLE)} aturan IF-THEN** yang mewakili kombinasi penting "
        "dari 5 variabel input. Operator logika: **AND = minimum**. Tanda `*` berarti variabel tersebut "
        "tidak menjadi kondisi penentu pada rule tersebut (catch-all)."
    )

    COLOR_MAP = {"Rendah": "🔴", "Sedang": "🟡", "Tinggi": "🟢"}

    df_rules = pd.DataFrame(RULE_TABLE, columns=[
        "No", "Kinerja", "Kedisiplinan", "Sikap", "Inovasi", "Kerja Tim", "Output"
    ])

    def style_output(val):
        bg = {"Rendah": "#ffe0e0", "Sedang": "#fff9cc", "Tinggi": "#d4edda"}
        return f"background-color:{bg.get(val, '')}"

    styled_rules = df_rules.style.map(style_output, subset=["Output"])
    st.dataframe(styled_rules, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Representasi Teks Aturan")
    for row in RULE_TABLE:
        no, k, d, s, n, tm, out = row
        icon = COLOR_MAP.get(out, "")
        conds = " AND ".join([
            f"Kinerja=*{k}*", f"Kedisiplinan=*{d}*", f"Sikap=*{s}*",
            f"Inovasi=*{n}*", f"KerjaTim=*{tm}*"
        ])
        st.markdown(f"**Rule {no}:** IF {conds} → THEN Skor = {icon} **{out}**")

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("**Metode Inferensi:** Mamdani\n\nOperator AND menggunakan fungsi **minimum (min)**.\n\nAggregasi output: **maksimum (max)**.")
    with col_b:
        st.info("**Defuzzifikasi:** Centroid (Center of Gravity)\n\n"
                r"$$z^* = \frac{\int z \cdot \mu(z)\, dz}{\int \mu(z)\, dz}$$")


elif "Page 4" in pilihan_halaman:
    st.title("🏆 Simulasi & Hasil Penilaian Karyawan")

    tab1, tab2 = st.tabs(["📊 Penilaian Semua Karyawan", "🔍 Simulasi Satu Karyawan"])

    with tab1:
        st.subheader("Hasil Penilaian Fuzzy Seluruh Karyawan")

        hasil = []
        for _, row in df.iterrows():
            vals = {k: row[k] for k in KRITERIA}
            try:
                sc = run_fuzzy(vals)
            except Exception:
                sc = float(np.mean(list(vals.values())))
                st.warning(f"⚠️ Rule tidak terpicu untuk {row['Nama']}, menggunakan rata-rata input ({sc:.2f}).")
            lbl = get_label(sc)
            icon = SKOR_COLORS[lbl][1]
            hasil.append({
                "ID Karyawan": row["Nama"],
                "Kinerja": row["Kinerja"],
                "Kedisiplinan": row["Kedisiplinan"],
                "Sikap": row["Sikap"],
                "Inovasi": row["Inovasi"],
                "Kerja Tim": row["KerjaTim"],
                "Skor Fuzzy": round(sc, 4),
                "Kategori": f"{icon} {lbl}",
            })

        df_hasil = (
            pd.DataFrame(hasil)
            .sort_values("Skor Fuzzy", ascending=False)
            .reset_index(drop=True)
        )
        df_hasil.insert(0, "Ranking", df_hasil.index + 1)

        st.dataframe(df_hasil, use_container_width=True, hide_index=True)

        terbaik = df_hasil.iloc[0]
        st.success(
            f"🏆 **Kesimpulan:** Karyawan terbaik adalah **ID {terbaik['ID Karyawan']}** "
            f"dengan Skor Fuzzy Mamdani = **{terbaik['Skor Fuzzy']:.4f}** ({terbaik['Kategori']})."
        )

        st.subheader("Grafik Ranking Karyawan (Top 20)")
        top20 = df_hasil.head(20)
        fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
        bar_colors = [SKOR_COLORS[get_label(s)][0] for s in top20["Skor Fuzzy"][::-1]]
        bars = ax_bar.barh(top20["ID Karyawan"][::-1], top20["Skor Fuzzy"][::-1], color=bar_colors)
        ax_bar.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        for thresh, label, color in [(40, "Sedang", "#f1c40f"), (65, "Tinggi", "#27ae60")]:
            ax_bar.axvline(thresh, color=color, linestyle="--", alpha=0.6, linewidth=1.2,
                           label=f"Batas {label} ({thresh})")
        ax_bar.set_xlabel("Skor Fuzzy")
        ax_bar.set_title("Ranking Karyawan (Top 20) — Fuzzy Mamdani", fontweight="bold", fontsize=13)
        ax_bar.legend(fontsize=8); ax_bar.grid(axis="x", alpha=0.25)
        fig_bar.tight_layout()
        st.pyplot(fig_bar)

        st.subheader("Detail Fuzzifikasi per Karyawan")
        for _, row in df.iterrows():
            with st.expander(f"⚙️ Detail: ID {row['Nama']}"):
                cols_f = st.columns(5)
                for col, kr in zip(cols_f, KRITERIA):
                    deg = membership_degree(VAR_MAP[kr], row[kr])
                    with col:
                        st.markdown(f"**{KRITERIA_LABEL[kr]}**\nNilai: `{row[kr]}`")
                        df_deg = pd.DataFrame({"Himpunan": deg.keys(), "μ": deg.values()})
                        df_deg = df_deg[df_deg["μ"] > 0].reset_index(drop=True)
                        st.dataframe(df_deg, hide_index=True)
                try:
                    sc = run_fuzzy({k: row[k] for k in KRITERIA})
                    lbl = get_label(sc)
                    icon = SKOR_COLORS[lbl][1]
                    st.metric("Skor Defuzzifikasi (Centroid)", f"{sc:.4f}", f"{icon} {lbl}")
                except Exception as e:
                    st.error(str(e))

    with tab2:
        st.subheader("Simulasi Manual Fuzzy Mamdani")
        mode = st.radio("Mode Input:", ["Pilih dari data karyawan", "Input nilai manual"], horizontal=True)

        if mode == "Pilih dari data karyawan":
            nama_pilih = st.selectbox("Pilih ID Karyawan:", list_karyawan)
            row_p = df[df["Nama"] == nama_pilih].iloc[0]
            vals_input = {k: float(row_p[k]) for k in KRITERIA}
            st.info(" | ".join([f"{KRITERIA_LABEL[k]}: **{vals_input[k]}**" for k in KRITERIA]))
        else:
            cols_s = st.columns(5)
            vals_input = {}
            for col, kr in zip(cols_s, KRITERIA):
                with col:
                    vals_input[kr] = st.slider(KRITERIA_LABEL[kr], 0, 100, 75, key=f"sim_{kr}")

        if st.button("🚀 Jalankan Simulasi", type="primary"):
            st.markdown("---")

            st.subheader("Langkah 1 — Fuzzifikasi")
            st.write("Menghitung derajat keanggotaan setiap nilai input pada masing-masing himpunan fuzzy.")
            cols_fz = st.columns(5)
            all_degrees = {}
            for col, kr in zip(cols_fz, KRITERIA):
                deg = membership_degree(VAR_MAP[kr], vals_input[kr])
                all_degrees[kr] = deg
                with col:
                    st.markdown(f"**{KRITERIA_LABEL[kr]}**\n`{vals_input[kr]}`")
                    df_d = pd.DataFrame({"Himpunan": deg.keys(), "μ": [f"{v:.4f}" for v in deg.values()]})
                    st.dataframe(df_d, hide_index=True)
                    st.pyplot(mf_figure(VAR_MAP[kr], "", highlight_val=vals_input[kr]))

            st.subheader("Langkah 2 — Inferensi Mamdani (AND = min)")
            st.write("Menghitung fire strength (α) setiap rule dari nilai minimum derajat keanggotaan kondisi yang terpenuhi.")

            inf_rows = []
            for row in RULE_TABLE:
                no, k_lbl, d_lbl, s_lbl, n_lbl, tm_lbl, out_lbl = row
                kr_vals_deg = [
                    all_degrees["Kinerja"].get(k_lbl, 0)      if k_lbl  != "*" else 1,
                    all_degrees["Kedisiplinan"].get(d_lbl, 0)  if d_lbl  != "*" else 1,
                    all_degrees["Sikap"].get(s_lbl, 0)         if s_lbl  != "*" else 1,
                    all_degrees["Inovasi"].get(n_lbl, 0)       if n_lbl  != "*" else 1,
                    all_degrees["KerjaTim"].get(tm_lbl, 0)     if tm_lbl != "*" else 1,
                ]
                alpha = min(kr_vals_deg)
                inf_rows.append({
                    "Rule": no,
                    "Kinerja": k_lbl, "Kedisiplinan": d_lbl,
                    "Sikap": s_lbl, "Inovasi": n_lbl, "Kerja Tim": tm_lbl,
                    "Output": out_lbl,
                    "α (fire strength)": round(alpha, 4),
                    "Aktif": "✅" if alpha > 0 else "—",
                })

            df_inf = pd.DataFrame(inf_rows)
            st.dataframe(
                df_inf.style.map(
                    lambda v: "background-color:#d4edda" if v == "✅" else "",
                    subset=["Aktif"]
                ),
                use_container_width=True, hide_index=True
            )

            aktif_count = sum(1 for r in inf_rows if r["α (fire strength)"] > 0)
            st.caption(f"Rules aktif (α > 0): **{aktif_count}** dari {len(RULE_TABLE)} rules.")

            st.subheader("Langkah 3 — Defuzzifikasi (Centroid)")
            try:
                hasil_skor = run_fuzzy(vals_input)
                lbl = get_label(hasil_skor)
                icon, color = SKOR_COLORS[lbl][1], SKOR_COLORS[lbl][0]

                col_r1, col_r2, col_r3 = st.columns(3)
                with col_r1:
                    st.metric("Skor Fuzzy (Crisp Output)", f"{hasil_skor:.4f}")
                with col_r2:
                    st.metric("Kategori", f"{icon} {lbl}")
                with col_r3:
                    bintang = round(hasil_skor / 100 * 5, 1)
                    st.metric("Rating Kelayakan (0–5 ⭐)", f"{bintang}")

                st.subheader("Visualisasi Output Fuzzy")
                fig_out, ax_out = plt.subplots(figsize=(8, 3.5))
                palette = ["#e74c3c", "#f1c40f", "#27ae60"]
                for i, (term_name, term) in enumerate(skor_v.terms.items()):
                    ax_out.plot(skor_v.universe, term.mf, label=term_name,
                                color=palette[i], linewidth=2)
                ax_out.axvline(hasil_skor, color="black", linestyle="--", linewidth=2,
                               label=f"Defuzzifikasi = {hasil_skor:.2f}")
                ax_out.fill_between(skor_v.universe,
                                    [min(fuzz.interp_membership(skor_v.universe, skor_v[lbl].mf, x), 1)
                                     for x in skor_v.universe],
                                    alpha=0.15, color=color)
                ax_out.set_title("Output Fuzzy — Skor Karyawan", fontweight="bold")
                ax_out.set_xlabel("Skor"); ax_out.set_ylabel("μ")
                ax_out.legend(); ax_out.grid(alpha=0.25)
                fig_out.tight_layout()
                st.pyplot(fig_out)

                if lbl == "Tinggi":
                    st.success(f"✅ Karyawan ini **SANGAT LAYAK** — kandidat karyawan terbaik!")
                elif lbl == "Sedang":
                    st.warning(f"🔶 Karyawan ini **CUKUP** — masih perlu peningkatan di beberapa aspek.")
                else:
                    st.error(f"⚠️ Karyawan ini **KURANG** — perlu perhatian dan pembinaan.")

            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")