import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from google import genai
from nlp_logic import analyze_korean_passage, build_dataframes, summarize_vocabulary

st.set_page_config(
    page_title="Korean Reading & Grammar Analyzer",
    layout="wide"
)

st.title("Korean Reading & Grammar Analyzer")
st.write("ระบบวิเคราะห์บทความภาษาเกาหลี สกัดคำศัพท์ ไวยากรณ์ และสร้างแบบฝึกหัด Cloze Test")
st.info("ผู้จัดทำ: [ใส่ชื่อ-นามสกุลของคุณ] | รหัสนิสิต: [ใส่รหัสนิสิต] | รายวิชา: Programming for NLP")


@st.cache_resource
def get_gemini_client(api_key: str):
    return genai.Client(api_key=api_key)


try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = get_gemini_client(api_key)
except Exception:
    st.error("ไม่พบ GEMINI_API_KEY ใน Streamlit Secrets")
    st.stop()


with st.sidebar:
    st.header("ตั้งค่าการวิเคราะห์")
    target_level = st.selectbox(
        "ระดับความยากเป้าหมาย",
        ["ระดับต้น (TOPIK 1-2)", "ระดับกลาง (TOPIK 3-4)", "ระดับสูง (TOPIK 5-6)"],
        index=0
    )
    num_questions = st.slider("จำนวนข้อแบบฝึกหัด Cloze Test", min_value=3, max_value=10, value=5)


st.header("1. ข้อมูลนำเข้า (Input)")
tab_text, tab_file = st.tabs(["ป้อนข้อความ", "อัปโหลดไฟล์ CSV / Excel"])

korean_text = ""

with tab_text:
    sample_text = (
        "요즘 한국에서는 건강을 생각하는 사람들이 많아지면서 '저속노화' 식단이 큰 인기를 끌고 있습니다. "
        "저속노화 식단은 혈당을 급격하게 올리는 단순당과 정제 곡물을 줄이고, 잡곡밥, 채소, 단백질을 균형 있게 섭취하는 식습관입니다. "
        "이러한 식단은 노화를 늦출 뿐만 아니라 만성 질환을 예방하는 데도 큰 도움이 됩니다."
    )
    if st.button("ใช้ข้อความตัวอย่าง"):
        st.session_state["input_text"] = sample_text

    text_input = st.text_area(
        "บทความภาษาเกาหลี:",
        value=st.session_state.get("input_text", ""),
        height=150
    )
    if text_input.strip():
        korean_text = text_input.strip()

with tab_file:
    uploaded_file = st.file_uploader("เลือกไฟล์ CSV หรือ Excel", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df_raw = pd.read_csv(uploaded_file)
        else:
            df_raw = pd.read_excel(uploaded_file)

        st.write(f"ขนาดตาราง: {df_raw.shape[0]} แถว x {df_raw.shape[1]} คอลัมน์")
        st.dataframe(df_raw.head(5), use_container_width=True)

        selected_col = st.selectbox("เลือกคอลัมน์ข้อความภาษาเกาหลี:", df_raw.columns)
        valid_rows = df_raw.loc[df_raw[selected_col].notna(), selected_col].astype(str)

        import_mode = st.radio("รูปแบบการนำเข้า:", ["รวมทุกแถว", "เลือกเฉพาะแถว"])
        if import_mode == "รวมทุกแถว":
            korean_text = " ".join(valid_rows.tolist())
        else:
            row_idx = st.number_input("หมายเลขแถว (Index):", min_value=0, max_value=len(valid_rows)-1, value=0)
            korean_text = valid_rows.iloc[row_idx]

        st.text_area("ข้อความที่เลือก:", value=korean_text, height=100, disabled=True)


def convert_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


if st.button("เริ่มวิเคราะห์บทความ", type="primary"):
    if not korean_text:
        st.warning("กรุณาป้อนข้อความหรืออัปโหลดไฟล์ก่อนประมวลผล")
    else:
        with st.spinner("กำลังประมวลผล..."):
            try:
                result = analyze_korean_passage(client, korean_text, target_level, num_questions)
                st.session_state["result"] = result
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดจาก API: {e}")


if "result" in st.session_state:
    res = st.session_state["result"]
    df_vocab, df_grammar, df_cloze = build_dataframes(res)

    st.divider()
    st.header("2. ผลการวิเคราะห์ (Output)")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("คำแปลภาษาไทย")
        st.write(res.get("translation", ""))
    with col2:
        st.subheader("สรุปใจความสำคัญ")
        st.write(res.get("summary", ""))

    m1, m2, m3 = st.columns(3)
    m1.metric("จำนวนคำศัพท์ที่สกัดได้", len(df_vocab))
    m2.metric("จำนวนโครงสร้างไวยากรณ์", len(df_grammar))
    m3.metric("จำนวนข้อแบบฝึกหัด", len(df_cloze))

    out_vocab, out_grammar, out_cloze = st.tabs([
        "ตารางคำศัพท์และสถิติ",
        "ตารางไวยากรณ์",
        "แบบฝึกหัด Cloze Test"
    ])

    with out_vocab:
        if not df_vocab.empty:
            st.dataframe(df_vocab, use_container_width=True, hide_index=True)
            st.download_button(
                label="ดาวน์โหลดตารางคำศัพท์ (CSV)",
                data=convert_to_csv(df_vocab),
                file_name="korean_vocabulary.csv",
                mime="text/csv"
            )

            st.subheader("สรุปจำนวนคำศัพท์ตามชนิดของคำ (POS)")
            df_pos_summary = summarize_vocabulary(df_vocab)
            col_tbl, col_chart = st.columns(2)
            with col_tbl:
                st.dataframe(df_pos_summary, use_container_width=True, hide_index=True)
            with col_chart:
                fig, ax = plt.subplots(figsize=(6, 3.5))
                sns.barplot(data=df_pos_summary, x="word_count", y="ชนิดของคำ (POS)", ax=ax)
                ax.set_title("Vocabulary Count by Part of Speech")
                ax.set_xlabel("Count")
                ax.set_ylabel("Part of Speech")
                st.pyplot(fig)

    with out_grammar:
        if not df_grammar.empty:
            st.dataframe(df_grammar, use_container_width=True, hide_index=True)
            st.download_button(
                label="ดาวน์โหลดตารางไวยากรณ์ (CSV)",
                data=convert_to_csv(df_grammar),
                file_name="korean_grammar.csv",
                mime="text/csv"
            )

    with out_cloze:
        if not df_cloze.empty:
            st.subheader("โจทย์แบบฝึกหัด")
            st.dataframe(df_cloze[["ข้อที่", "ประโยคคำถาม", "ตัวเลือก"]], use_container_width=True, hide_index=True)

            with st.expander("ดูเฉลยและคำอธิบาย"):
                st.dataframe(df_cloze, use_container_width=True, hide_index=True)

            st.download_button(
                label="ดาวน์โหลดแบบฝึกหัด (CSV)",
                data=convert_to_csv(df_cloze),
                file_name="korean_cloze_test.csv",
                mime="text/csv"
            )
