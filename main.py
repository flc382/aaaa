from aip import AipOcr, AipNlp
import pandas as pd
from PIL import Image
import os

# ====================== 1. 初始化百度AI客户端======================
# 替换为你在百度AI开放平台申请的真实密钥
# OCR 应用信息
OCR_APP_ID = "输入密钥"
OCR_API_KEY = "输入密钥"
OCR_SECRET_KEY = "输入密钥"

# NLP 应用信息（如果和OCR是同一个应用，可复用同一组密钥）
NLP_APP_ID = "输入密钥"
NLP_API_KEY = "输入密钥"
NLP_SECRET_KEY = "输入密钥"

# 初始化OCR和NLP客户端
ocr_client = AipOcr(OCR_APP_ID, OCR_API_KEY, OCR_SECRET_KEY)
nlp_client = AipNlp(NLP_APP_ID, NLP_API_KEY, NLP_SECRET_KEY)


# ==============================================================================


# ====================== 2. 图片预处理函数 ======================
def preprocess_image(image_path):
    """图片预处理：灰度化，提升OCR识别准确率"""
    try:
        img = Image.open(image_path)
        img_gray = img.convert("L")
        processed_path = "processed_" + os.path.basename(image_path)
        img_gray.save(processed_path)
        return processed_path
    except Exception as e:
        print(f"图片预处理失败: {e}")
        return image_path


# ====================== 3. OCR文字识别函数 ======================
def recognize_text(image_path):
    """调用百度OCR识别图片文字"""
    processed_path = preprocess_image(image_path)
    try:
        with open(processed_path, 'rb') as fp:
            image = fp.read()
        # 调用高精度OCR接口
        result = ocr_client.basicAccurate(image)
        if 'words_result' in result:
            text = "\n".join([item['words'] for item in result['words_result']])
            return text, result
        else:
            print(f"OCR识别失败，返回信息: {result}")
            return "", result
    except Exception as e:
        print(f"OCR调用异常: {e}")
        return "", {}


# ====================== 4. NLP文本分析函数 ======================
def analyze_text(text):
    """生成文档摘要、提取关键词，适配百度AI SDK正确接口"""
    if not text or len(text.strip()) < 10:
        # 短文本直接返回原文作为摘要
        return text.strip(), []

    try:
        # 1. 文本摘要：旧SDK用 newsSummary 接口，max_summary_len 控制长度
        summary_resp = nlp_client.newsSummary(text, 200)  # 200是摘要最大长度
        if 'summary' in summary_resp and summary_resp['summary'].strip():
            summary = summary_resp['summary']
        else:
            # 接口失败兜底：用原文前200字
            summary = text[:200] + "..." if len(text) > 200 else text

        # 2. 关键词提取：旧SDK用 keyword 接口，top_num 控制数量
        keyword_resp = nlp_client.keyword(text, {"top_num": 5})
        keywords = [item['item'] for item in keyword_resp.get('items', [])] if 'items' in keyword_resp else []

        # 关键词兜底：本地分词
        if not keywords:
            words = text.replace("\n", " ").replace("，", " ").replace("。", " ").split(" ")
            valid_words = list(set([w.strip() for w in words if len(w.strip()) > 1]))
            keywords = valid_words[:5]

        return summary, keywords
    except Exception as e:
        print(f"NLP接口调用异常，使用本地兜底：{e}")
        # 异常兜底
        summary = text[:200] + "..." if len(text) > 200 else text
        return summary, []


# ====================== 5. 结果导出为 TXT ======================
def export_result(text, summary, keywords, export_path="识别结果.txt"):
    """将结果导出为 TXT 纯文本"""
    try:
        with open(export_path, "w", encoding="utf-8") as f:
            f.write("===== 识别文字 =====\n")
            f.write(text + "\n\n")

            f.write("===== 文档摘要 =====\n")
            f.write(summary + "\n\n")

            f.write("===== 核心关键词 =====\n")
            f.write(", ".join(keywords))

        print(f"✅ 结果已成功导出至: {export_path}")
    except Exception as e:
        print(f"导出失败: {e}")


# ====================== 6. 主函数（程序入口） ======================
if __name__ == "__main__":
    # 替换为你要识别的图片路径（支持绝对路径/相对路径）
    # 示例："test.jpg" 表示项目根目录下的test.jpg
    image_path = "default.jpg"

    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"❌ 错误：图片文件 {image_path} 不存在，请检查路径！")
    else:
        # 1. 执行OCR识别
        print("🔍 正在进行OCR文字识别...")
        recognized_text, ocr_result = recognize_text(image_path)

        if not recognized_text:
            print("❌ OCR识别无结果，程序终止")
        else:
            print("\n=== 识别完成，原始文本预览 ===")
            print(recognized_text[:500] + "..." if len(recognized_text) > 500 else recognized_text)

            # 2. 执行NLP文本分析
            print("\n🧠 正在进行智能文本分析...")
            doc_summary, doc_keywords = analyze_text(recognized_text)

            print("\n=== 文档摘要 ===")
            print(doc_summary)
            print("\n=== 核心关键词 ===")
            print(", ".join(doc_keywords) if doc_keywords else "无有效关键词")

            # 3. 导出结果
            print("\n📤 正在导出结果...")
            export_result(recognized_text, doc_summary, doc_keywords)