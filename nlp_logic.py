import re
import json
import time
import pandas as pd
from google import genai
from google.genai import types


def clean_korean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = re.sub(r"https?://\S+", "", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def analyze_korean_passage(client: genai.Client, text: str, level: str, q_count: int) -> dict:
    cleaned_text = clean_korean_text(text)

    prompt = f"""
Role: ผู้เชี่ยวชาญด้านการสอนภาษาเกาหลีและภาษาศาสตร์สำหรับผู้เรียนชาวไทย
Context: ผู้เรียนระดับ {level} ต้องการศึกษาบทความภาษาเกาหลีเชิงลึก
Result: วิเคราะห์บทความด้านล่างและสร้างแบบฝึกหัด Cloze Test จำนวน {q_count} ข้อ
Constraint: ตอบกลับเป็น JSON format เท่านั้น ห้ามมีข้อความอื่นปน

บทความภาษาเกาหลี:
\"\"\"{cleaned_text}\"\"\"

โครงสร้าง JSON ที่ต้องการ:
1. "translation": คำแปลบทความทั้งหมดเป็นภาษาไทย
2. "summary": สรุปใจความสำคัญภาษาไทย 2-3 ประโยค
3. "vocabulary": รายการคำศัพท์สำคัญ (8-12 คำ) แต่ละรายการเป็น object ที่มี key:
   - "word": คำศัพท์รูปพจนานุกรม
   - "word_in_text": รูปคำที่ปรากฏในบทความ
   - "pos": ชนิดของคำ (เช่น คำนาม, คำกริยา, คำคุณศัพท์, คำวิเศษณ์)
   - "meaning_th": ความหมายภาษาไทย
   - "difficulty": ระดับความยาก (เช่น TOPIK 1, TOPIK 2, TOPIK 3)
   - "example_kr": ตัวอย่างประโยคภาษาเกาหลี
   - "example_th": คำแปลประโยคตัวอย่าง
4. "grammar": รายการไวยากรณ์ที่ปรากฏในบทความ (3-6 รูปแบบ) แต่ละรายการเป็น object ที่มี key:
   - "pattern": รูปไวยากรณ์
   - "meaning_usage": ความหมายและหลักการใช้
   - "sentence_from_text": ประโยคหรือวลีจากบทความ
5. "cloze_test": แบบฝึกหัดเติมคำในช่องว่าง จำนวน {q_count} ข้อ แต่ละข้อเป็น object ที่มี key:
   - "question_no": หมายเลขข้อ (1, 2, 3...)
   - "question_sentence": ประโยคโจทย์ภาษาเกาหลีที่มีช่องว่าง [  ] ให้เติมคำ
   - "choices": ตัวเลือก 4 ข้อ ในรูปแบบ "1) ... 2) ... 3) ... 4) ..."
   - "correct_answer": คำตอบที่ถูกต้อง
   - "explanation": คำอธิบายเหตุผลภาษาไทย
"""

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.2
                    )
                )
                return json.loads(response.text)
            except Exception as e:
                last_error = e
                time.sleep(1)

    raise last_error


def build_dataframes(result: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_vocab = pd.DataFrame(result.get("vocabulary", []))
    if not df_vocab.empty:
        df_vocab = df_vocab.copy()
        df_vocab.columns = [
            "คำศัพท์ (รูปพจนานุกรม)",
            "คำที่พบในบทความ",
            "ชนิดของคำ (POS)",
            "ความหมาย",
            "ระดับความยาก",
            "ประโยคตัวอย่าง",
            "คำแปลตัวอย่าง"
        ]

    df_grammar = pd.DataFrame(result.get("grammar", []))
    if not df_grammar.empty:
        df_grammar = df_grammar.copy()
        df_grammar.columns = [
            "โครงสร้างไวยากรณ์",
            "ความหมายและการใช้งาน",
            "ประโยคตัวอย่างจากบทความ"
        ]

    df_cloze = pd.DataFrame(result.get("cloze_test", []))
    if not df_cloze.empty:
        df_cloze = df_cloze.copy()
        df_cloze.columns = [
            "ข้อที่",
            "ประโยคคำถาม",
            "ตัวเลือก",
            "เฉลย",
            "คำอธิบายละเอียด"
        ]

    return df_vocab, df_grammar, df_cloze


def summarize_vocabulary(df_vocab: pd.DataFrame) -> pd.DataFrame:
    if df_vocab.empty:
        return pd.DataFrame()
    summary = (
        df_vocab.groupby("ชนิดของคำ (POS)", as_index=False)
        .agg(word_count=("คำศัพท์ (รูปพจนานุกรม)", "count"))
        .sort_values("word_count", ascending=False)
    )
    return summary
