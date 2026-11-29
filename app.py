import streamlit as st
import pandas as pd
import json
from google import genai
from google.genai import types

# 1. ตั้งค่าหน้าเว็บ (Page Config)
st.set_page_config(
    page_title="K-Text Lab | Korean Reading & Grammar Analyzer",
    page_icon="🇰🇷",
    layout="wide"
)

# 2. ส่วนหัวและข้อมูลผู้จัดทำ (ตามเงื่อนไข PA 4)
st.title("🇰🇷 K-Text Lab: ตัวช่วยวิเคราะห์บทความและสร้างแบบฝึกหัดภาษาเกาหลี")
st.markdown("""
แอปพลิเคชันช่วยวิเคราะห์โครงสร้างภาษาเกาหลีจากบทความ สกัดคำศัพท์ ไวยากรณ์ และสร้างแบบฝึกหัด Cloze Test อัตโนมัติด้วย **Google Gemini API**
""")
# *** แก้ไขชื่อและรหัสนิสิตของคุณตรงนี้ ***
st.info("👨‍💻 **จัดทำโดย:** [จิรายุ สุขช่วง] | **รหัสนิสิต:** [ุ6840031222] | **รายวิชา:** Programming for NLP (PA 4)")

# 3. เชื่อมต่อ Gemini API ผ่าน Streamlit Secrets
try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception as e:
    st.error("⚠️ ไม่พบ GEMINI_API_KEY ใน Streamlit Secrets กรุณาตั้งค่า API Key ก่อนใช้งาน")
    st.stop()

# 4. แถบตั้งค่าด้านข้าง (Sidebar)
with st.sidebar:
    st.header("⚙️ ตั้งค่าการวิเคราะห์")
    target_level = st.selectbox(
        "ระดับความยากเป้าหมายของผู้เรียน",
        ["ระดับต้น (TOPIK 1-2)", "ระดับกลาง (TOPIK 3-4)", "ระดับสูง (TOPIK 5-6)"],
        index=0
    )
    num_questions = st.slider("จำนวนข้อแบบฝึกหัด Cloze Test", min_value=3, max_value=10, value=5)
    
    st.divider()
    st.markdown("### 💡 คำแนะนำการใช้งาน")
    st.caption("1. วางบทความภาษาเกาหลี หรืออัปโหลดไฟล์ CSV/Excel\n2. กดปุ่ม 'เริ่มวิเคราะห์บทความ'\n3. ตรวจสอบตารางผลลัพธ์และดาวน์โหลดเป็น CSV ได้ทันที")

# 5. ส่วนรับ Input จากผู้ใช้ (รองรับทั้งพิมพ์ข้อความ และ อัปโหลดไฟล์ CSV/Excel)
st.subheader("📥 1. ป้อนข้อมูลบทความภาษาเกาหลี")
input_tab1, input_tab2 = st.tabs(["✍️ พิมพ์หรือวางข้อความ", "📂 อัปโหลดไฟล์ CSV / Excel"])

korean_text = ""

with input_tab1:
    sample_text = (
        "요즘 한국에서는 건강을 생각하는 사람들이 많아지면서 '저속노화' 식단이 큰 인기를 끌고 있습니다. "
        "저속노화 식단은 혈당을 급격하게 올리는 단순당과 정제 곡물을 줄이고, 잡곡밥, 채소, 단백질을 균형 있게 섭취하는 식습관입니다. "
        "이러한 식단은 노화를 늦출 뿐만 아니라 만성 질환을 예방하는 데도 큰 도움이 됩니다."
    )
    if st.button("ใช้ข้อความตัวอย่าง (เรื่องเทรนด์อาหารชะลอวัยในเกาหลี)"):
        st.session_state["input_text"] = sample_text

    korean_text_input = st.text_area(
        "วางบทความหรือย่อหน้าภาษาเกาหลีที่ต้องการวิเคราะห์:",
        value=st.session_state.get("input_text", ""),
        height=160,
        placeholder="เช่น 한국어를 공부하는 것은 정말 재미있습니다..."
    )
    if korean_text_input.strip():
        korean_text = korean_text_input.strip()

with input_tab2:
    uploaded_file = st.file_uploader("อัปโหลดไฟล์ CSV หรือ Excel ที่มีข้อความภาษาเกาหลี", type=["csv", "xlsx"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_upload = pd.read_csv(uploaded_file)
            else:
                df_upload = pd.read_excel(uploaded_file)
            
            st.write("ตัวอย่างข้อมูลจากไฟล์ที่อัปโหลด:")
            st.dataframe(df_upload.head(5), use_container_width=True)
            
            selected_col = st.selectbox("เลือกคอลัมน์ที่เก็บข้อความภาษาเกาหลี:", df_upload.columns)
            row_option = st.radio("เลือกรูปแบบการนำเข้าข้อมูล:", ["รวมทุกแถวเป็นบทความเดียว", "เลือกเฉพาะแถวที่ต้องการ"])
            
            if row_option == "รวมทุกแถวเป็นบทความเดียว":
                korean_text = " ".join(df_upload[selected_col].dropna().astype(str).tolist())
            else:
                row_idx = st.number_input("เลือกหมายเลขแถว (Index):", min_value=0, max_value=len(df_upload)-1, value=0)
                korean_text = str(df_upload.loc[row_idx, selected_col])
                
            st.text_area("ข้อความที่จะนำไปวิเคราะห์:", value=korean_text, height=100, disabled=True)
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดในการอ่านไฟล์: {e}")

# 6. ฟังก์ชันเรียกใช้งาน Gemini API เพื่อวิเคราะห์ NLP เชิงลึก
def analyze_korean_text(text: str, level: str, q_count: int) -> dict:
    prompt = f"""
คุณคือผู้เชี่ยวชาญด้านการสอนภาษาเกาหลีและภาษาศาสตร์ (Korean Linguistics & NLP Expert) สำหรับผู้เรียนชาวไทย
จงวิเคราะห์บทความภาษาเกาหลีต่อไปนี้ สำหรับผู้เรียนระดับ "{level}" และสร้างแบบฝึกหัด Cloze Test จำนวน {q_count} ข้อ

บทความภาษาเกาหลี:
\"\"\"{text}\"\"\"

จงส่งผลลัพธ์กลับมาเป็น JSON format เท่านั้น โดยมีโครงสร้างตาม key ดังต่อไปนี้:
1. "translation": คำแปลบทความทั้งหมดเป็นภาษาไทยที่สละสลวยและถูกต้องตามบริบท
2. "summary": สรุปใจความสำคัญของบทความนี้เป็นภาษาไทย 2-3 ประโยค
3. "vocabulary": รายการคำศัพท์สำคัญจากบทความ (อย่างน้อย 8-12 คำ) แต่ละรายการเป็น object ที่มี key:
   - "word": คำศัพท์รูปพจนานุกรม (เช่น 먹다, 건강)
   - "word_in_text": รูปคำที่ปรากฏจริงในบทความ
   - "pos": ชนิดของคำ (เช่น คำนาม, คำกริยา, คำคุณศัพท์, คำวิเศษณ์)
   - "meaning_th": ความหมายภาษาไทย
   - "difficulty": ระดับความยาก (เช่น TOPIK 1, TOPIK 2, TOPIK 3)
   - "example_kr": ตัวอย่างประโยคภาษาเกาหลีใหม่ที่เข้าใจง่าย
   - "example_th": คำแปลภาษาไทยของประโยคตัวอย่าง
4. "grammar": รายการไวยากรณ์ที่น่าสนใจที่ปรากฏในบทความ (3-6 รูปแบบ) แต่ละรายการเป็น object ที่มี key:
   - "pattern": รูปไวยากรณ์ (เช่น -아/어서, -(으)면서, -는 데 도움이 되다)
   - "meaning_usage": ความหมายและหลักการใช้ภาษาไทย
   - "sentence_from_text": ประโยคหรือวลีจากบทความที่ใช้ไวยากรณ์นี้
5. "cloze_test": แบบฝึกหัดเติมคำในช่องว่าง (Cloze Test) จำนวน {q_count} ข้อ โดยดัดแปลงหรือสร้างประโยคที่อิงจากคำศัพท์และไวยากรณ์ในบทความ แต่ละข้อเป็น object ที่มี key:
   - "question_no": หมายเลขข้อ (1, 2, 3...)
   - "question_sentence": ประโยคโจทย์ภาษาเกาหลีที่มีช่องว่าง [  ①  ] ให้เติมคำ
   - "choices": ตัวเลือก 4 ข้อในรูปแบบสตริงเดียว เช่น "1) ...  2) ...  3) ...  4) ..."
   - "correct_answer": คำตอบที่ถูกต้อง (ระบุหมายเลขและคำตอบ)
   - "explanation": คำอธิบายเหตุผลภาษาไทยว่าทำไมข้อนี้ถึงถูก และข้ออื่นผิดอย่างไร
"""
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3
        )
    )
    return json.loads(response.text)

# ฟังก์ชันช่วยแปลง DataFrame เป็น CSV รองรับภาษาไทย/เกาหลีใน Excel
def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")

# 7. ปุ่มประมวลผลและแสดงผลลัพธ์
if st.button("🚀 เริ่มวิเคราะห์บทความและสร้างแบบฝึกหัด", type="primary", use_container_width=True):
    if not korean_text:
        st.warning("⚠️ กรุณาป้อนข้อความภาษาเกาหลีหรืออัปโหลดไฟล์ก่อนกดวิเคราะห์ครับ")
    else:
        with st.spinner("กำลังวิเคราะห์โครงสร้างภาษา คำศัพท์ ไวยากรณ์ และสร้างแบบฝึกหัด..."):
            try:
                result = analyze_korean_text(korean_text, target_level, num_questions)
                st.session_state["analysis_result"] = result
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาดในการประมวลผลจาก Gemini API: {e}")

# 8. แสดงผลลัพธ์จาก Session State (เพื่อไม่ให้หายเวลากดดาวน์โหลด)
if "analysis_result" in st.session_state:
    res = st.session_state["analysis_result"]
    st.divider()
    st.subheader("📊 2. ผลการวิเคราะห์บทความ (Analysis Results)")

    # ส่วนคำแปลและสรุป
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🇹🇭 คำแปลภาษาไทย")
        st.success(res.get("translation", ""))
    with col2:
        st.markdown("### 📝 สรุปใจความสำคัญ")
        st.info(res.get("summary", ""))

    # แยก Tab แสดงตาราง DataFrame 3 หมวด
    out_tab1, out_tab2, out_tab3 = st.tabs([
        "📚 ตารางคำศัพท์ (Vocabulary)",
        "🧩 ตารางไวยากรณ์ (Grammar)",
        "✍️ แบบฝึกหัด (Cloze Test)"
    ])

    with out_tab1:
        df_vocab = pd.DataFrame(res.get("vocabulary", []))
        if not df_vocab.empty:
            df_vocab.columns = [
                "คำศัพท์ (รูปพจนานุกรม)", "คำที่พบในบทความ", "ชนิดของคำ (POS)",
                "ความหมาย", "ระดับความยาก", "ประโยคตัวอย่าง", "คำแปลตัวอย่าง"
            ]
            st.dataframe(df_vocab, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 ดาวน์โหลดตารางคำศัพท์ (CSV)",
                data=convert_df_to_csv(df_vocab),
                file_name="korean_vocabulary.csv",
                mime="text/csv"
            )

    with out_tab2:
        df_grammar = pd.DataFrame(res.get("grammar", []))
        if not df_grammar.empty:
            df_grammar.columns = ["โครงสร้างไวยากรณ์", "ความหมายและการใช้งาน", "ประโยคตัวอย่างจากบทความ"]
            st.dataframe(df_grammar, use_container_width=True, hide_index=True)
            st.download_button(
                label="📥 ดาวน์โหลดตารางไวยากรณ์ (CSV)",
                data=convert_df_to_csv(df_grammar),
                file_name="korean_grammar.csv",
                mime="text/csv"
            )

    with out_tab3:
        df_cloze = pd.DataFrame(res.get("cloze_test", []))
        if not df_cloze.empty:
            df_cloze.columns = ["ข้อที่", "ประโยคคำถาม", "ตัวเลือก", "เฉลย", "คำอธิบายละเอียด"]
            
            st.markdown("#### โจทย์แบบฝึกหัด (ลองทำก่อนดูเฉลย)")
            st.dataframe(df_cloze[["ข้อที่", "ประโยคคำถาม", "ตัวเลือก"]], use_container_width=True, hide_index=True)
            
            with st.expander("🔑 คลิกเพื่อดูตารางเฉลยและคำอธิบายละเอียด"):
                st.dataframe(df_cloze, use_container_width=True, hide_index=True)
            
            st.download_button(
                label="📥 ดาวน์โหลดแบบฝึกหัดพร้อมเฉลย (CSV)",
                data=convert_df_to_csv(df_cloze),
                file_name="korean_cloze_test.csv",
                mime="text/csv"
            )
