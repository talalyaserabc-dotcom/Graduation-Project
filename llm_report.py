"""
llm_report.py — Groq LLM medical explanation generator
Acts as a specialist pulmonologist based on AI diagnosis results.

Requires env: GROQ_API_KEY. Optional: GROQ_MODEL (default: openai/gpt-oss-120b on Groq).
"""

import traceback

from envutil import get_groq_api_key, get_groq_model

# Valid Groq model id (see https://console.groq.com/docs/models)
_DEFAULT_GROQ_MODEL = 'openai/gpt-oss-120b'

# Friendly display names
CLASS_NAMES = {
    'Normal':          {'ar': 'رئة طبيعية',               'en': 'Normal Lungs'},
    'Lung_Opacity':    {'ar': 'ضبابية الرئة (Opacity)',    'en': 'Lung Opacity'},
    'Viral Pneumonia': {'ar': 'التهاب رئوي فيروسي',        'en': 'Viral Pneumonia'},
}


def get_medical_report(top_class: str, confidence: float,
                       predictions: list, language: str = 'ar') -> tuple[str | None, str | None]:
    """
    Call Groq LLM and return a structured medical explanation.
    Returns (report_text, error_message).
    """
    api_key = get_groq_api_key()
    if not api_key:
        return None, 'GROQ_API_KEY is not set (configure the environment variable).'
    model = get_groq_model(_DEFAULT_GROQ_MODEL)
    try:
        from groq import Groq
        client = Groq(api_key=api_key)

        cls_name = CLASS_NAMES.get(top_class, {}).get(language, top_class)
        parts = []
        if isinstance(predictions, list):
            for p in predictions:
                if not isinstance(p, dict):
                    continue
                cname = p.get('class', '?')
                try:
                    conf = float(p.get('confidence', 0))
                except (TypeError, ValueError):
                    conf = 0.0
                label = CLASS_NAMES.get(cname, {}).get(language, cname)
                parts.append(f'{label}: {conf:.1f}%')
        pred_text = ' | '.join(parts) if parts else '(no scores)'

        if language == 'ar':
            prompt = f"""أنت طبيب متخصص في أمراض الرئة وتفسير صور الأشعة السينية للصدر.

قام نظام ذكاء اصطناعي بتحليل صورة أشعة سينية على الصدر وحصل على النتائج التالية:
- التشخيص الرئيسي: {cls_name}
- نسبة الثقة: {confidence:.1f}%
- الدرجات الكاملة: {pred_text}

بناءً على هذا التشخيص، قدِّم تقريراً طبياً شاملاً ومنظماً يحتوي على الأقسام التالية:

**وصف الحالة**
اشرح التشخيص بوضوح وما يعنيه طبياً.

**الأعراض الشائعة**
اذكر الأعراض التي يعانيها المريض عادةً.

**التوصيات الطبية**
الإجراءات المقترحة والخطوات العلاجية.

**الأشياء الواجب تجنبها**
تحذيرات ومحاذير يجب مراعاتها.

**نصائح للتعافي والوقاية**
إرشادات مستقبلية للحفاظ على الصحة.

اكتب بأسلوب طبي واضح ومنظم. أضف تنبيهاً في النهاية بأن هذا التقرير للدعم فقط وليس بديلاً عن الطبيب."""

        else:
            prompt = f"""You are a specialist pulmonologist and expert in chest X-ray interpretation.

An AI system analyzed a chest X-ray image with the following results:
- Primary diagnosis: {cls_name}
- Confidence: {confidence:.1f}%
- Full scores: {pred_text}

Based on this diagnosis, provide a comprehensive, structured medical report with the following sections:

**Condition Overview**
Clear explanation of the diagnosis and its clinical significance.

**Common Symptoms**
Typical symptoms the patient may experience.

**Medical Recommendations**
Suggested actions, next steps, and treatment approach.

**Things to Avoid**
Warnings, contraindications, and precautions.

**Recovery & Prevention Tips**
Future health guidance and lifestyle recommendations.

Use a clear, organized medical writing style. Add a note at the end that this report is for decision support only."""

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1800,
            temperature=0.6,
        )
        return response.choices[0].message.content.strip(), None

    except Exception as e:
        traceback.print_exc()
        return None, str(e)
