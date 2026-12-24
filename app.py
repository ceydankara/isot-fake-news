from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# UYGULAMA AYARLARI

ROOT = Path(__file__).resolve().parent

MODELS = {
    "Naive Bayes": ("artifacts_nb", "nb"),
    "Logistic Regression": ("artifacts_lr", "lr"),
    "Linear SVM": ("artifacts_svm", "svm")
}

st.set_page_config(
    page_title="Haber Kontrolü",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ARAYÜZ TASARIMI

st.html("""
<style>

.stApp {
    background-color: #F5F7F9;
    color: #263340;
}

[data-testid="stHeader"] {
    background-color: #F5F7F9;
}

.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1180px;
    padding-top: 5.5rem !important;
    padding-bottom: 2rem;
}

/* Üst başlık */

.brand-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #FFFFFF;
    border: 1px solid #DFE5EB;
    border-radius: 10px;
    padding: 16px 22px;
    margin-bottom: 8px;
    gap: 15px;
}

.brand-left {
    display: flex;
    align-items: center;
    gap: 15px;
}

.brand-icon {
    width: 46px;
    height: 46px;
    flex-shrink: 0;
    background: #244E63;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 1px;
}

.brand-title {
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: 0.7px;
    color: #20384B;
    line-height: 1.3;
}

.brand-university {
    font-size: 12px;
    font-weight: 500;
    color: #687786;
}

/* Başlıklar */

h1, h2, h3, h4 {
    font-family: "Segoe UI", Arial, sans-serif !important;
    color: #263340 !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px;
}

h3 {
    font-size: 19px !important;
}

/* Sekmeler */

[data-baseweb="tab-list"] {
    gap: 26px;
}

button[role="tab"] {
    font-size: 13px;
    font-weight: 500;
    padding: 12px 3px;
}

button[role="tab"][aria-selected="true"],
button[role="tab"][aria-selected="true"] p {
    color: #27546C !important;
    font-weight: 700 !important;
}

[data-baseweb="tab-highlight"] {
    background-color: #27546C !important;
}

/* Haber giriş alanları */

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF;
    color: #263340;
    border-radius: 6px;
    font-size: 14px;
}

[data-testid="stWidgetLabel"] p {
    font-size: 12px !important;
    font-weight: 600;
    letter-spacing: 0.3px;
}

/* Butonlar */

.stButton button {
    border-radius: 6px;
    min-height: 43px;
    font-size: 13px;
    font-weight: 600;
}

button[kind="primary"],
[data-testid="stBaseButton-primary"] {
    background-color: #27546C !important;
    color: #FFFFFF !important;
    border: 1px solid #27546C !important;
}

button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
    background-color: #1D4154 !important;
}

/* Analiz sonucu */

.result-state {
    padding: 18px;
    border-radius: 7px;
    margin: 8px 0 12px;
}

.result-real {
    background: #E8F2EC;
    color: #286044;
    border: 1px solid #CFDFD4;
}

.result-fake {
    background: #F8ECEC;
    color: #963D3D;
    border: 1px solid #EBD3D3;
}

.result-neutral {
    background: #EDF0F4;
    color: #586574;
    border: 1px solid #DFE4EA;
}

.result-title {
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 7px;
}

.result-text {
    font-size: 14px;
    line-height: 1.6;
}

/* Model satırları */

.model-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 14px 0;
    border-bottom: 1px solid #E1E5EA;
    font-size: 14px;
}

.model-name {
    font-weight: 500;
    color: #293746;
}

.prediction-label {
    padding: 5px 10px;
    border-radius: 5px;
    font-size: 12px;
    font-weight: 600;
}

.label-real {
    background: #E8F2EC;
    color: #286044;
}

.label-fake {
    background: #F8ECEC;
    color: #963D3D;
}

.label-neutral {
    background: #EDF0F4;
    color: #687481;
}

/* Boş sonuç ekranı */

.empty-state {
    text-align: center;
    padding: 55px 15px;
    color: #75808C;
    font-size: 14px;
}

.empty-symbol {
    font-size: 30px;
    color: #889BA9;
    margin-bottom: 15px;
}

/* Alt bilgi */

.footer {
    border-top: 1px solid #DDE2E7;
    margin-top: 30px;
    padding-top: 18px;
    text-align: center;
    color: #75808C;
    font-size: 12px;
}

/* Mobil görünüm */

@media(max-width: 650px) {

    .brand-title {
        font-size: 19px;
    }

    .brand-university {
        display: none;
    }

    .brand-header {
        padding: 12px;
    }

    [data-baseweb="tab-list"] {
        gap: 12px;
    }

}

</style>
""")


# METİN ÖN İŞLEME

def combine_title_text(title, body):

    title = str(title).strip()
    body = str(body).strip()

    if not title:
        return body

    if not body:
        return title

    separator = " " if title[-1] in ".!?" else ". "

    return title + separator + body


def prepare_text(title, body):

    from handoff.source_cleaning import clean_source_cues

    return {
        "raw": combine_title_text(title, body),

        "clean": combine_title_text(
            clean_source_cues(title),
            clean_source_cues(body)
        )
    }


# MODEL YÜKLEME

@st.cache_resource(show_spinner=False)
def load_model(model_name, version):

    folder, prefix = MODELS[model_name]

    model_path = (
        ROOT / folder / f"{prefix}_model_{version}.joblib"
    )

    tfidf_path = (
        ROOT / folder / f"{prefix}_tfidf_{version}.joblib"
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model = joblib.load(model_path)
        vectorizer = joblib.load(tfidf_path)

    if list(model.classes_) != [0, 1]:

        raise ValueError("Model sınıf etiketleri uyumsuz.")

    messages = list(
        dict.fromkeys(str(w.message) for w in caught)
    )

    return model, vectorizer, messages


# HABER TAHMİNİ

def predict_news(model, vectorizer, text):

    X = vectorizer.transform([text])

    if X.nnz == 0:
        return None, pd.DataFrame()

    prediction = int(model.predict(X)[0])

    if hasattr(model, "feature_log_prob_"):

        weights = (
            model.feature_log_prob_[1]
            - model.feature_log_prob_[0]
        )

    elif hasattr(model, "coef_"):

        weights = model.coef_[0]

    else:

        return prediction, pd.DataFrame()

    indices = X.indices

    contributions = X.data * weights[indices]

    words = vectorizer.get_feature_names_out()[indices]

    order = np.argsort(-np.abs(contributions))[:12]

    explanation = pd.DataFrame({
        "Terim": words[order],
        "Katkı": np.round(contributions[order], 4)
    })

    return prediction, explanation


def run_analysis(title, body):

    texts = prepare_text(title, body)

    results = {}
    explanations = {}
    issues = []

    for version in ["clean", "raw"]:

        results[version] = {}

        for name in MODELS:

            try:

                model, vectorizer, model_warnings = load_model(
                    name,
                    version
                )

                prediction, explanation = predict_news(
                    model,
                    vectorizer,
                    texts[version]
                )

                results[version][name] = prediction

                explanations[(version, name)] = explanation

                for message in model_warnings:

                    issues.append(
                        f"{name} ({version}): {message}"
                    )

                if prediction is None:

                    issues.append(
                        f"{name} ({version}): "
                        "Analiz edilebilir özellik bulunamadı."
                    )

            except Exception as error:

                results[version][name] = None

                issues.append(
                    f"{name} ({version}): {error}"
                )

    return {
        "title": title,
        "texts": texts,
        "results": results,
        "explanations": explanations,
        "issues": issues
    }


def get_label(value):

    if value == 0:
        return "GERÇEK"

    if value == 1:
        return "SAHTE"

    return "SONUÇ YOK"


# ÖRNEK HABERLER

EXAMPLES = {
    "normal": {
        "title": "City Council Reviews Public Transport Plan",

        "body": (
            "The city council met on Tuesday to discuss "
            "proposed changes to the public transportation "
            "system. Officials presented a plan to improve "
            "bus services and reduce waiting times. "
            "A final decision is expected after a public "
            "consultation period next month."
        )
    },

    "sensational": {
        "title": "SHOCKING SECRET They Don't Want You to Know",

        "body": (
            "An unbelievable secret has finally been revealed. "
            "Anonymous sources claim that officials have been "
            "hiding the truth for years. Everyone needs to "
            "share this information immediately before it "
            "disappears. The shocking details have left "
            "people speechless."
        )
    }
}


def clear_result():

    st.session_state.pop("analysis_v5", None)


def load_example(example_name):

    example = EXAMPLES[example_name]

    st.session_state["news_title"] = example["title"]
    st.session_state["news_body"] = example["body"]

    clear_result()


def clear_fields():

    st.session_state["news_title"] = ""
    st.session_state["news_body"] = ""

    clear_result()


# ANALİZ SONUCUNU GÖSTER

def display_result(analysis):

    predictions = analysis["results"]["clean"]

    values = list(predictions.values())

    real_count = values.count(0)
    fake_count = values.count(1)

    valid_count = real_count + fake_count

    if valid_count != 3:

        style = "result-neutral"

        result_title = "EKSİK ANALİZ"

        description = (
            f"3 modelden {valid_count} tanesi "
            "geçerli sonuç üretti."
        )

    elif real_count > fake_count:

        style = "result-real"

        result_title = "GERÇEK HABER YÖNÜNDE TAHMİN"

        description = (
            f"3 modelden {real_count} tanesi "
            "haberi gerçek olarak sınıflandırdı."
        )

    else:

        style = "result-fake"

        result_title = "SAHTE HABER YÖNÜNDE TAHMİN"

        description = (
            f"3 modelden {fake_count} tanesi "
            "haberi sahte olarak sınıflandırdı."
        )

    st.html(f"""
    <div class="result-state {style}">
        <div class="result-title">
            {result_title}
        </div>
        <div class="result-text">
            {description}
        </div>
    </div>
    """)

    for name, prediction in predictions.items():

        label = get_label(prediction)

        if prediction == 0:

            label_class = "label-real"

        elif prediction == 1:

            label_class = "label-fake"

        else:

            label_class = "label-neutral"

        st.html(f"""
        <div class="model-row">
            <span class="model-name">
                {name}
            </span>
            <span class="prediction-label {label_class}">
                {label}
            </span>
        </div>
        """)

    st.caption(
        "Model tahminleri haberin doğruluğunu "
        "kesin olarak kanıtlamaz."
    )


# TEKNİK ANALİZ

def display_details(analysis):

    with st.expander("TEKNİK ANALİZ VE MODEL KARŞILAŞTIRMASI"):

        results = analysis["results"]

        rows = []

        for name in MODELS:

            raw = results["raw"][name]
            clean = results["clean"][name]

            if raw is None or clean is None:

                difference = "Belirsiz"

            elif raw == clean:

                difference = "Aynı"

            else:

                difference = "Değişti"

            rows.append({
                "Model": name,
                "Ham metin": get_label(raw),
                "Temiz metin": get_label(clean),
                "Tahmin farkı": difference
            })

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Ham ve temiz metin modelleri ayrı eğitilmiştir. "
            "Tahmin farkı tek başına kaynak izlerinin "
            "nedensel etkisini göstermez."
        )

        st.markdown("#### TAHMİNİ ETKİLEYEN TERİMLER")

        col1, col2 = st.columns(2)

        with col1:

            selected_model = st.selectbox(
                "MODEL",
                list(MODELS.keys())
            )

        with col2:

            selected_version = st.selectbox(
                "METİN TÜRÜ",
                ["clean", "raw"],
                format_func=lambda x: (
                    "Temiz" if x == "clean" else "Ham"
                )
            )

        explanation = analysis["explanations"].get(
            (selected_version, selected_model)
        )

        if explanation is not None and not explanation.empty:

            explanation = explanation.copy()

            explanation["Etki yönü"] = np.where(
                explanation["Katkı"] > 0,
                "Sahte",
                np.where(
                    explanation["Katkı"] < 0,
                    "Gerçek",
                    "Nötr"
                )
            )

            st.bar_chart(
                explanation.set_index("Terim")["Katkı"],
                color="#527B97"
            )

            st.dataframe(
                explanation,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "Pozitif katkılar sahte, negatif katkılar "
                "gerçek sınıfına yöneltir. "
                "Bu değerler olasılık değildir."
            )

        else:

            st.caption("Gösterilebilecek terim bulunamadı.")

    with st.expander("TEMİZLENMİŞ HABER METNİ"):

        st.text(analysis["texts"]["clean"])

    if analysis["issues"]:

        with st.expander("TEKNİK UYARILAR"):

            for issue in analysis["issues"]:

                st.text(issue)


# MODEL PERFORMANS VERİLERİ

def read_metrics():

    rows = []

    for name, (folder, prefix) in MODELS.items():

        path = ROOT / folder / f"{prefix}_results.json"

        if not path.exists():
            continue

        try:

            records = json.loads(
                path.read_text(encoding="utf-8")
            )

            for record in records:

                test = record["test"]

                rows.append({
                    "Model": name,

                    "Veri": (
                        "Temiz"
                        if record["version"] == "clean"
                        else "Ham"
                    ),

                    "Accuracy (%)": round(
                        test["accuracy"] * 100, 2
                    ),

                    "Precision (%)": round(
                        test["precision_fake"] * 100, 2
                    ),

                    "Recall (%)": round(
                        test["recall_fake"] * 100, 2
                    ),

                    "F1 (%)": round(
                        test["f1_fake"] * 100, 2
                    )
                })

        except (KeyError, ValueError, TypeError, OSError):

            continue

    return pd.DataFrame(rows)


# MODERN ÜST BAŞLIK

st.html("""
<div class="brand-header">

    <div class="brand-left">

        <div class="brand-icon">
            HC
        </div>

        <div class="brand-title">
            HABER KONTROLÜ
        </div>

    </div>

    <div class="brand-university">
        BANÜ · Bilgisayar Mühendisliği
    </div>

</div>
""")


tab1, tab2, tab3 = st.tabs([
    "HABER ANALİZİ",
    "PERFORMANS",
    "HAKKINDA"
])


# 1. HABER ANALİZİ

with tab1:

    if "news_title" not in st.session_state:

        st.session_state["news_title"] = ""

    if "news_body" not in st.session_state:

        st.session_state["news_body"] = ""

    left, right = st.columns(
        [1.3, 1],
        gap="large"
    )

    with left:

        st.subheader("HABER GİRİŞİ")

        st.caption("İngilizce haberler için kullanılabilir.")

        title = st.text_input(
            "HABER BAŞLIĞI",
            placeholder="Haberin başlığını girin...",
            key="news_title",
            on_change=clear_result,
            max_chars=1500
        )

        body = st.text_area(
            "HABER İÇERİĞİ",
            placeholder="Haber metnini buraya yapıştırın...",
            height=190,
            key="news_body",
            on_change=clear_result,
            max_chars=60000
        )

        analyze = st.button(
            "ANALİZ ET",
            type="primary",
            use_container_width=True
        )

        example_col, clear_col = st.columns([2, 1])

        with example_col:

            with st.popover(
                "ÖRNEK METİN YÜKLE",
                use_container_width=True
            ):

                st.button(
                    "HABER DİLİ ÖRNEĞİ",
                    on_click=load_example,
                    args=("normal",),
                    use_container_width=True
                )

                st.button(
                    "SANSASYONEL DİL ÖRNEĞİ",
                    on_click=load_example,
                    args=("sensational",),
                    use_container_width=True
                )

                st.caption("Örnek metinler kurgusaldır.")

        with clear_col:

            st.button(
                "TEMİZLE",
                on_click=clear_fields,
                use_container_width=True
            )

        if analyze:

            if not title.strip() or not body.strip():

                clear_result()

                st.warning(
                    "Haber başlığını ve içeriğini girin."
                )

            else:

                try:

                    with st.spinner("Analiz ediliyor..."):

                        st.session_state["analysis_v5"] = (
                            run_analysis(title, body)
                        )

                except Exception as error:

                    clear_result()

                    st.error(
                        "Analiz sırasında bir hata oluştu."
                    )

                    st.caption(str(error))

    with right:

        with st.container(border=True):

            st.subheader("ANALİZ SONUCU")

            if "analysis_v5" in st.session_state:

                display_result(
                    st.session_state["analysis_v5"]
                )

            else:

                st.html("""
                <div class="empty-state">
                    <div class="empty-symbol">—</div>
                    Henüz analiz yapılmadı.
                </div>
                """)

    if "analysis_v5" in st.session_state:

        st.divider()

        display_details(
            st.session_state["analysis_v5"]
        )


# 2. MODEL PERFORMANSI

with tab2:

    st.subheader("MODEL PERFORMANSI")

    metrics = read_metrics()

    if metrics.empty:

        st.warning("Performans verileri bulunamadı.")

    else:

        data_type = st.radio(
            "VERİ TÜRÜ",
            ["Temiz", "Ham", "Tümü"],
            horizontal=True
        )

        if data_type == "Tümü":

            filtered = metrics

        else:

            filtered = metrics[
                metrics["Veri"] == data_type
            ]

        st.dataframe(
            filtered,
            hide_index=True,
            use_container_width=True
        )

        st.subheader("F1 SKORU")

        chart_data = metrics.pivot_table(
            index="Model",
            columns="Veri",
            values="F1 (%)"
        )

        st.bar_chart(
            chart_data,
            stack=False
        )

        st.caption(
            "Test kümesi sonuçları. Precision, Recall ve F1 "
            "sahte haber sınıfı için hesaplanmıştır."
        )

    st.divider()

    st.subheader("KARMAŞIKLIK MATRİSİ")

    matrix_model = st.selectbox(
        "MODEL SEÇİN",
        list(MODELS.keys()),
        key="matrix_model"
    )

    matrix_version = st.radio(
        "METİN TÜRÜ",
        ["clean", "raw"],
        horizontal=True,
        format_func=lambda x: (
            "Temiz" if x == "clean" else "Ham"
        ),
        key="matrix_version"
    )

    _, prefix = MODELS[matrix_model]

    matrix_path = (
        ROOT / "figures"
        / f"{prefix}_confusion_matrix_{matrix_version}.png"
    )

    if matrix_path.exists():

        st.image(
            str(matrix_path),
            width=550
        )

    else:

        st.caption("Matris dosyası bulunamadı.")


# 3. PROJE HAKKINDA

with tab3:

    st.subheader("PROJE HAKKINDA")

    st.write(
        "Doğal dil işleme ile sahte haber tespiti "
        "ve üç makine öğrenmesi algoritmasının "
        "karşılaştırılması."
    )

    info_col1, info_col2 = st.columns(2)

    with info_col1:

        st.markdown("**VERİ SETİ**")

        st.write("ISOT Fake News Dataset")

        st.markdown("**ÖZELLİK ÇIKARIMI**")

        st.write("TF-IDF")

    with info_col2:

        st.markdown("**ALGORİTMALAR**")

        st.write("Naive Bayes")
        st.write("Logistic Regression")
        st.write("Linear SVM")

    st.divider()

    st.markdown("#### ÇALIŞMANIN AMACI")

    st.write(
        "Kaynak izlerinin temizlenmesinin modellerin "
        "sınıflandırma performansına etkisini incelemek."
    )

    st.markdown("#### SİSTEMİN SINIRLILIKLARI")

    st.markdown("""
    - İngilizce haber metinleri için geliştirilmiştir.
    - İnternet üzerinden doğruluk teyidi yapmaz.
    - Tahminler eğitim verisindeki dil örüntülerine dayanır.
    - Model tahminleri kesin doğruluk kanıtı değildir.
    """)

    st.markdown(
        "[GitHub proje deposu]"
        "(https://github.com/ceydankara/isot-fake-news)"
    )


# ALT BİLGİ

st.html("""
<div class="footer">
    Bandırma Onyedi Eylül Üniversitesi ·
    Bilgisayar Mühendisliği · Yapay Zekâ Projesi
</div>
""")