# -*- coding: utf-8 -*-
"""
Spectroscopic Discrimination of Structurally Similar Pharmaceutical Compounds
Streamlit application: UV-Visible and FTIR comparison

Run:
    pip install -r requirements.txt
    streamlit run spectroscopy_app.py
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# 1. Settings
# =============================================================================
st.set_page_config(
    page_title="Pharmaceutical Spectroscopy",
    page_icon="🧪",
    layout="wide",
)

UNKNOWN_SAMPLE_NAME = "pms-Duloxetine 30 mg"
GRID_POINTS = 1500

# =============================================================================
# 2. Compounds data
# =============================================================================
COMPOUNDS = {
    "Duloxetine": {
        "arabic": "دولوكسيتين",
        "formula": "C18H19NOS",
        "mw": 297.42,
        "elements": "C, H, N, O, S",
        "groups": [
            "حلقة نفثالين عطرية (Naphthalene)",
            "حلقة ثايوفين تحتوي على الكبريت (Thiophene)",
            "مجموعة أمين ثانوي (Secondary amine)",
            "رابطة إيثر (Ether)",
        ],
        "notes": (
            "في المستحضر الظاهر pms-Duloxetine تكون المادة الفعالة عادةً "
            "Duloxetine hydrochloride. الصيغة والكتلة أعلاه تخصان قاعدة "
            "Duloxetine الحرة؛ أما ملح الهيدروكلوريد فصيغته C18H20ClNOS "
            "وكتلته المولية نحو 333.88 g/mol. يجب تحديد صورة المادة القياسية "
            "المستخدمة قبل تحضير المحاليل والحسابات."
        ),
        "ftir": [
            ("3100–3000", "امتدادات C–H العطرية"),
            ("2960–2800", "امتدادات C–H الأليفاتية"),
            ("1600–1450", "اهتزازات C=C في الحلقات العطرية"),
            ("1300–1000", "اهتزازات C–N و C–O بحسب البيئة الكيميائية"),
            ("850–700", "انحناءات C–H خارج المستوى في الحلقات العطرية"),
        ],
    },
    "Imipramine": {
        "arabic": "إيميبرامين",
        "formula": "C19H24N2",
        "mw": 280.41,
        "elements": "C, H, N",
        "groups": [
            "نظام حلقات ثلاثية عطرية من نوع Dibenzazepine",
            "سلسلة جانبية أليفاتية",
            "مجموعة أمين ثالثي (Tertiary amine)",
        ],
        "notes": (
            "قد تكون المادة القياسية أو المستحضر على هيئة Imipramine "
            "hydrochloride؛ الصيغة والكتلة هنا تخصان القاعدة الحرة. "
            "ملح الهيدروكلوريد صيغته C19H25ClN2 وكتلته المولية نحو 316.87 g/mol."
        ),
        "ftir": [
            ("3100–3000", "امتدادات C–H العطرية"),
            ("2960–2800", "امتدادات C–H الأليفاتية"),
            ("1600–1450", "اهتزازات C=C في الحلقات العطرية"),
            ("1350–1000", "اهتزازات مرتبطة بـ C–N"),
            ("900–700", "انحناءات C–H العطرية خارج المستوى"),
        ],
    },
    "Acetylsalicylic acid (Aspirin)": {
        "arabic": "حمض أسيتيل الساليسيليك (الأسبرين)",
        "formula": "C9H8O4",
        "mw": 180.16,
        "elements": "C, H, O",
        "groups": [
            "مجموعة حمض كربوكسيلي (Carboxylic acid)",
            "مجموعة إستر (Ester)",
            "حلقة بنزين عطرية",
        ],
        "notes": (
            "الأسبرين يحتوي على مجموعتي كربونيل مختلفتين كيميائياً: "
            "كربونيل الحمض الكربوكسيلي وكربونيل الإستر. قد تتأثر الأطياف "
            "بالتحلل المائي والرطوبة وظروف التحضير."
        ),
        "ftir": [
            ("3300–2500", "امتداد O–H عريض لحمض كربوكسيلي"),
            ("1760–1735", "امتداد C=O للإستر"),
            ("1715–1680", "امتداد C=O للحمض الكربوكسيلي"),
            ("1600–1450", "اهتزازات C=C عطرية"),
            ("1300–1000", "اهتزازات C–O"),
        ],
    },
    "Paracetamol": {
        "arabic": "باراسيتامول",
        "formula": "C8H9NO2",
        "mw": 151.16,
        "elements": "C, H, N, O",
        "groups": [
            "مجموعة فينولية (Phenolic O–H)",
            "مجموعة أميد (Amide)",
            "حلقة بنزين عطرية",
        ],
        "notes": (
            "يحتوي الباراسيتامول على مجموعة هيدروكسيل فينولية ومجموعة "
            "أميد؛ وقد تظهر مساهمة الروابط الهيدروجينية في اتساع بعض الحزم."
        ),
        "ftir": [
            ("3600–3200", "امتداد O–H الفينولي و N–H الأميدي"),
            ("1680–1630", "امتداد C=O للأميد"),
            ("1610–1500", "اهتزازات الحلقة العطرية واهتزازات الأميد"),
            ("1320–1200", "اهتزازات C–N و C–O"),
            ("850–800", "انحناء C–H خارج المستوى"),
        ],
    },
}

# =============================================================================
# 3. Data and analysis functions
# =============================================================================


def read_spectrum(uploaded_file):
    """Read CSV/TXT with two numeric columns; tolerate common separators.

    Returns a DataFrame with columns x, y sorted by x.
    """
    raw = uploaded_file.getvalue()
    last_error = None
    df = None

    for sep in [",", ";", "\t", None]:
        try:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, engine="python", comment="#")
            if df.shape[1] >= 2:
                break
        except Exception as exc:
            last_error = exc
            df = None

    if df is None or df.shape[1] < 2:
        raise ValueError(f"تعذر قراءة الملف. تأكد أنه CSV أو TXT بعمودين. {last_error}")

    numeric_cols = []
    for col in df.columns:
        vals = pd.to_numeric(
            df[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        if vals.notna().sum() >= 3:
            numeric_cols.append(vals)

    if len(numeric_cols) < 2:
        raise ValueError("لم أجد عمودين رقميين كافيين. احفظ الطيف بعمود X وعمود Y.")

    out = pd.DataFrame({"x": numeric_cols[0], "y": numeric_cols[1]}).dropna()
    out = out.sort_values("x").drop_duplicates("x")
    if len(out) < 3:
        raise ValueError("يجب أن يحتوي الطيف على ثلاث نقاط مختلفة على الأقل.")
    return out.reset_index(drop=True)


def cosine_similarity(ref, sample):
    """Shape similarity of two spectra on their common x-range (mean-centered)."""
    low = max(ref["x"].min(), sample["x"].min())
    high = min(ref["x"].max(), sample["x"].max())
    if low >= high:
        raise ValueError("لا يوجد تداخل بين المجالين الطيفيين.")

    grid = np.linspace(low, high, GRID_POINTS)
    y1 = np.interp(grid, ref["x"], ref["y"])
    y2 = np.interp(grid, sample["x"], sample["y"])
    y1 = y1 - np.mean(y1)
    y2 = y2 - np.mean(y2)

    denom = np.linalg.norm(y1) * np.linalg.norm(y2)
    if denom == 0:
        return np.nan
    return float(np.dot(y1, y2) / denom)


def peak_table(data, n=10, valleys=False):
    """Return the n strongest local maxima (or minima if valleys=True)."""
    x = data["x"].to_numpy()
    y = data["y"].to_numpy()
    signal = -y if valleys else y

    is_peak = np.zeros(len(signal), dtype=bool)
    is_peak[1:-1] = (signal[1:-1] > signal[:-2]) & (signal[1:-1] >= signal[2:])

    if not is_peak.any():
        # fallback: strongest points
        idx = np.argsort(signal)[::-1][:n]
    else:
        peak_idx = np.where(is_peak)[0]
        idx = peak_idx[np.argsort(signal[peak_idx])[::-1][:n]]

    result = pd.DataFrame({"x": x[idx], "y": y[idx]})
    return result.sort_values("y", ascending=valleys).reset_index(drop=True)


def fit_calibration(conc, absorb):
    """Linear regression A = m*C + b. Returns slope, intercept, R2."""
    slope, intercept = np.polyfit(conc, absorb, 1)
    predicted = slope * conc + intercept
    ss_res = np.sum((absorb - predicted) ** 2)
    ss_tot = np.sum((absorb - np.mean(absorb)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return slope, intercept, r_squared


# =============================================================================
# 4. Plot functions
# =============================================================================


def plot_two_spectra(ref, sample, x_label, y_label, title, invert=False):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(ref["x"], ref["y"], label="Standard", linewidth=1.5)
    ax.plot(sample["x"], sample["y"], label="Unknown X", linewidth=1.5)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    if invert:
        ax.invert_xaxis()
    fig.tight_layout()
    return fig


def plot_calibration(conc, absorb, slope, intercept):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(conc, absorb, label="Standard measurements")
    line_x = np.linspace(np.min(conc), np.max(conc), 100)
    ax.plot(line_x, slope * line_x + intercept, label="Linear regression")
    ax.set_xlabel("Concentration (mg/L)")
    ax.set_ylabel("Absorbance")
    ax.set_title("Calibration curve")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


# =============================================================================
# 5. Page sections
# =============================================================================


def render_header():
    st.title("🧪 التمييز الطيفي للمركبات الدوائية المتشابهة بنيوياً")
    st.markdown(
        "**Spectroscopic Discrimination of Structurally Similar Pharmaceutical Compounds**  \n"
        "تحليل ومقارنة UV–Visible وFTIR لمركبات Duloxetine وImipramine وAspirin وParacetamol"
    )
    st.warning(
        "تنبيه علمي: البرنامج أداة مساعدة لتحليل ملفات الأطياف والبيانات المختبرية، "
        "ولا يثبت هوية المادة أو نقاوتها بصورة منفردة. يجب تأكيد النتائج باستخدام "
        "مواد قياسية موثقة، وضوابط جودة، وظروف قياس متطابقة."
    )


def render_sidebar():
    """Draw sidebar and return the selected standard compound name."""
    with st.sidebar:
        st.header("إعدادات الدراسة")
        selected = st.selectbox(
            "اختر المادة القياسية للمقارنة مع X",
            list(COMPOUNDS.keys()),
            index=0,
        )
        st.markdown("---")
        st.caption("العينة المجهولة X المحددة في مشروعك:")
        st.markdown(f"**{UNKNOWN_SAMPLE_NAME}**")
        st.caption("ارفع ملفات CSV/TXT المصدّرة من أجهزة المختبر.")
    return selected


def render_info_tab(selected_compound):
    st.header("التركيب الكيميائي للمركبات")
    for name, info in COMPOUNDS.items():
        with st.expander(f"{info['arabic']} — {name}", expanded=(name == selected_compound)):
            c1, c2, c3 = st.columns(3)
            c1.metric("الصيغة الجزيئية للقاعدة/المركب", info["formula"])
            c2.metric("الكتلة المولية (g/mol)", f"{info['mw']:.2f}")
            c3.metric("العناصر", info["elements"])

            st.markdown("**المجاميع أو الأجزاء التركيبية المهمة:**")
            for group in info["groups"]:
                st.write(f"- {group}")

            st.info(info["notes"])
            st.markdown("**مناطق FTIR الاسترشادية (cm⁻¹):**")
            st.table(pd.DataFrame(info["ftir"], columns=["المنطقة التقريبية", "التعيين المحتمل"]))

    st.caption(
        "مناطق FTIR تقريبية وليست قيماً تشخيصية مطلقة؛ تتغير باختلاف الحالة الصلبة، "
        "نوع الملح، المذيب، تقنية ATR/KBr، والترابط الهيدروجيني."
    )


def render_uv_tab(selected_compound):
    st.header("تحليل UV–Visible ومقارنة العينة X بالقياسي")
    st.write(
        "ارفع طيف القياسي للمركب المختار وطيف العينة المجهولة X. "
        "يجب أن يكون المحور الأفقي الطول الموجي بوحدة nm، والمحور العمودي الامتصاصية."
    )

    col1, col2 = st.columns(2)
    with col1:
        std_file = st.file_uploader("ملف UV للمادة القياسية (CSV/TXT)", type=["csv", "txt"], key="uv_std")
    with col2:
        unk_file = st.file_uploader("ملف UV للعينة X (CSV/TXT)", type=["csv", "txt"], key="uv_unknown")
    st.caption("يفضل أن يحتوي الملف على عمودين رقميين: Wavelength (nm) وAbsorbance.")

    if not (std_file and unk_file):
        st.info("ارفع الملفين حتى تظهر المقارنة والقمم.")
        return

    try:
        uv_std = read_spectrum(std_file)
        uv_x = read_spectrum(unk_file)

        st.pyplot(
            plot_two_spectra(
                uv_std, uv_x, "Wavelength (nm)", "Absorbance (A)",
                f"UV-Visible: {selected_compound} vs Unknown X",
            )
        )

        std_max = uv_std.loc[uv_std["y"].idxmax()]
        x_max = uv_x.loc[uv_x["y"].idxmax()]
        sim = cosine_similarity(uv_std, uv_x)

        m1, m2, m3 = st.columns(3)
        m1.metric("λmax للقياسي", f"{std_max['x']:.2f} nm")
        m2.metric("λmax للعينة X", f"{x_max['x']:.2f} nm")
        m3.metric("تشابه شكل الطيف", "غير متاح" if np.isnan(sim) else f"{sim * 100:.2f}%")

        st.markdown("**أعلى قمم الامتصاص المسجلة:**")
        st.write("القياسي")
        st.dataframe(peak_table(uv_std), use_container_width=True)
        st.write("العينة X")
        st.dataframe(peak_table(uv_x), use_container_width=True)

        st.caption(
            "قيمة λmax تعتمد على المذيب ودرجة الحموضة والتركيز وطبيعة الجهاز. "
            "لا تعتمد قيمة نظرية واحدة دون قياس فعلي. نسبة التشابه مقياس رياضي "
            "لشكل المنحنى وليست احتمالاً إحصائياً لصحة الهوية."
        )
    except Exception as exc:
        st.error(f"تعذر تحليل ملفات UV: {exc}")


def render_ftir_tab(selected_compound):
    st.header("تحليل FTIR ومقارنة البصمة الطيفية")
    st.write(
        "ارفع طيف FTIR للقياسي وطيف العينة X. المحور الأفقي هو العدد الموجي cm⁻¹. "
        "يجب أن تكون الإشارتان من النوع نفسه: Absorbance مع Absorbance أو "
        "%Transmittance مع %Transmittance."
    )

    col1, col2 = st.columns(2)
    with col1:
        std_file = st.file_uploader("ملف FTIR للمادة القياسية", type=["csv", "txt"], key="ftir_std")
    with col2:
        unk_file = st.file_uploader("ملف FTIR للعينة X", type=["csv", "txt"], key="ftir_unknown")

    signal_type = st.selectbox("نوع إشارة المحور العمودي", ["Absorbance", "% Transmittance"])

    if not (std_file and unk_file):
        st.info("ارفع ملفي FTIR حتى تظهر المقارنة.")
        return

    try:
        ft_std = read_spectrum(std_file)
        ft_x = read_spectrum(unk_file)

        st.pyplot(
            plot_two_spectra(
                ft_std, ft_x, "Wavenumber (cm-1)", signal_type,
                f"FTIR: {selected_compound} vs Unknown X",
                invert=True,
            )
        )

        sim = cosine_similarity(ft_std, ft_x)
        st.metric(
            "تشابه الطيفين (Cosine similarity)",
            "غير متاح" if np.isnan(sim) else f"{sim * 100:.2f}%",
        )

        is_transmittance = signal_type == "% Transmittance"
        label = "أبرز 10 انخفاضات" if is_transmittance else "أبرز 10 قمم"
        st.markdown(f"**{label} في طيف العينة X:**")
        st.dataframe(peak_table(ft_x, 10, valleys=is_transmittance), use_container_width=True)

        st.caption(
            "هذه النقاط ليست تعييناً آلياً للمجاميع الوظيفية. يجب قراءة مواضع الحزم "
            "وشكلها وشدتها ومقارنتها بالمراجع والطيف القياسي."
        )
    except Exception as exc:
        st.error(f"تعذر تحليل ملفات FTIR: {exc}")


def render_calibration_tab():
    st.header("منحنى المعايرة وحساب تركيز العينة المجهولة X")
    st.markdown(
        "أدخل تراكيز المحاليل القياسية وامتصاصيتها المقاسة عند λmax بعد تصفير الجهاز "
        "باستخدام Blank مناسب. استخدم الوحدات نفسها في جميع الحسابات."
    )

    default_df = pd.DataFrame({
        "Concentration_mg_L": [2.0, 4.0, 6.0, 8.0, 10.0],
        "Absorbance": [0.10, 0.20, 0.30, 0.40, 0.50],
    })
    st.caption("القيم الافتراضية توضيحية فقط؛ استبدلها بقراءاتك المختبرية الحقيقية.")
    cal_df = st.data_editor(default_df, num_rows="dynamic", use_container_width=True)

    unknown_abs = st.number_input("امتصاصية العينة X عند λmax", min_value=0.0, value=0.25, step=0.01)
    dilution_factor = st.number_input("عامل التخفيف الكلي (DF)", min_value=0.000001, value=1.0, step=1.0)
    final_volume_ml = st.number_input("الحجم النهائي للمستخلص (mL) — اختياري", min_value=0.0, value=0.0, step=1.0)
    nominal_amount_mg = st.number_input("الكمية الاسمية المراد المقارنة بها (mg) — اختياري", min_value=0.0, value=30.0, step=1.0)

    clean = cal_df.dropna()
    if len(clean) >= 2 and clean["Concentration_mg_L"].nunique() >= 2:
        conc = clean["Concentration_mg_L"].astype(float).to_numpy()
        absorb = clean["Absorbance"].astype(float).to_numpy()
        slope, intercept, r_squared = fit_calibration(conc, absorb)

        st.pyplot(plot_calibration(conc, absorb, slope, intercept))
        st.code(
            f"A = {slope:.6f} C + ({intercept:.6f})\n"
            f"R2 = {r_squared:.6f}\n"
            f"C = (A - intercept) / slope"
        )

        if slope != 0:
            measured_conc = (unknown_abs - intercept) / slope
            original_conc = measured_conc * dilution_factor
            st.metric("تركيز العينة قبل التخفيف", f"{original_conc:.4f} mg/L")

            if final_volume_ml > 0:
                mass_mg = original_conc * final_volume_ml / 1000.0
                st.metric("الكتلة المحسوبة في المستخلص", f"{mass_mg:.4f} mg")
                if nominal_amount_mg > 0:
                    percent = mass_mg / nominal_amount_mg * 100
                    st.metric("النسبة مقارنة بالكمية الاسمية", f"{percent:.2f}%")
        else:
            st.error("ميل منحنى المعايرة يساوي صفراً؛ لا يمكن حساب التركيز.")
    else:
        st.info("أدخل نقطتين قياسيتين على الأقل بتركيزين مختلفين.")

    st.markdown("**المعادلات المستخدمة**")
    st.latex(r"A = \varepsilon b c")
    st.write("قانون بير–لامبرت: A الامتصاصية، ε معامل الامتصاص المولي، b طول المسار الضوئي (cm)، c التركيز.")
    st.latex(r"A = mC + b")
    st.write("معادلة خط المعايرة: A الامتصاصية، m الميل، C التركيز، b الجزء المقطوع.")
    st.latex(r"C_{unknown} = \frac{A_{unknown}-b}{m}")
    st.latex(r"\text{Mass (mg)} = \frac{C\,(mg/L)\times V\,(mL)}{1000}")
    st.latex(r"\%\text{ of label claim} = \frac{\text{Measured amount}}{\text{Nominal amount}}\times100")


def render_method_tab():
    st.header("إرشادات مختبرية أساسية")

    st.subheader("UV–Visible")
    st.markdown("""
1. شغّل الجهاز واتركه حتى يستقر وفق تعليمات الشركة المصنّعة.
2. اختر المذيب المناسب الذي يذيب المادة ولا يتداخل امتصاصه مع منطقة القياس.
3. حضّر Blank يحتوي المذيب وجميع مكونات الوسط ما عدا المادة المراد قياسها.
4. استخدم كوفيت نظيفة ومتطابقة؛ الكوارتز مناسب عادةً لقياسات UV.
5. اشطف الكوفيت بقليل من المحلول، أزل الفقاعات وامسح الجوانب الشفافة.
6. ضع الـBlank بالاتجاه نفسه واضبط خط الأساس/الصفر حسب تعليمات الجهاز.
7. قِس القياسي والعينة ضمن المجال الخطي، وسجّل λmax والامتصاصية.
8. لا تستخدم امتصاصية خارج المجال الخطي؛ خفّف العينة وسجّل عامل التخفيف.
""")

    st.subheader("FTIR")
    st.markdown("""
1. تأكد من نظافة سطح ATR، ونفّذ Background وفق تعليمات الجهاز.
2. سجّل طيف الخلفية ثم طيف القياسي والعينة المجهولة بالطريقة نفسها.
3. عند استخدام ATR، حقق تلامساً جيداً بين العينة والبلورة دون إتلافها.
4. عند استخدام KBr، يجب أن يكون جافاً وتُحضّر العينة وفق بروتوكول المختبر.
5. استخدم مدى عدد موجي ودقة وعدد مسحات متماثلة للقياسي والعينة.
6. افحص مناطق المجموعات الوظيفية ومنطقة البصمة، ثم قارن مواضع الحزم وشكلها وشدتها.
7. سجّل طريقة القياس والمعالجة مثل baseline correction وnormalization إن استُخدمت.
""")

    st.subheader(f"ملاحظات خاصة بعينة {UNKNOWN_SAMPLE_NAME}")
    st.markdown(f"""
- العبوة تحمل اسم **{UNKNOWN_SAMPLE_NAME}**؛ تعامل معها كعينة مستحضر دوائي مجهول X.
- لا تفترض أن كامل وزن محتوى الكبسولة هو Duloxetine؛ فالمستحضر يحتوي سواغات.
- دوّن كتلة محتوى الكبسولة، وطريقة الاستخلاص، والمذيب، والحجم النهائي، وكل تخفيف.
- تأكد هل المقارنة على أساس Duloxetine hydrochloride أم مكافئ Duloxetine base.
- لا تتناول العينة أو تستخدمها علاجياً ضمن العمل المختبري.
""")


def render_footer():
    st.divider()
    st.caption(
        "إعداد تعليمي لمشروع التخرج. راجع البيانات الخام وسجلات الجهاز والمراجع الدوائية المعتمدة "
        "قبل إدراج أي نتيجة في التقرير النهائي."
    )


# =============================================================================
# 6. Main
# =============================================================================


def main():
    render_header()
    selected_compound = render_sidebar()

    tab_info, tab_uv, tab_ftir, tab_cal, tab_method = st.tabs([
        "معلومات المركبات",
        "UV–Visible",
        "FTIR",
        "المعايرة والحسابات",
        "إرشادات المختبر",
    ])

    with tab_info:
        render_info_tab(selected_compound)
    with tab_uv:
        render_uv_tab(selected_compound)
    with tab_ftir:
        render_ftir_tab(selected_compound)
    with tab_cal:
        render_calibration_tab()
    with tab_method:
        render_method_tab()

    render_footer()


main()
