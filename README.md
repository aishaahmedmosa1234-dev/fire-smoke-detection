# AI-Based Fire and Smoke Detection System

An AI-powered system that uses deep learning and computer vision to detect fire and smoke in images. It identifies fire and smoke, highlights their locations, and provides detection results to help improve early warning and safety.

**الموديل:** YOLOv8 | **الداتا:** D-Fire | **الواجهة:** Streamlit

## الفريق

| # | الاسم | GitHub | المهمة |
|---|---|---|---|
| 1 | | | تحليل البيانات وفحص جودتها |
| 2 | | | معالجة البيانات وزيادتها |
| 3 | | | تدريب الموديل الأساسي |
| 4 | | | تحسين الموديل وإجراء التجارب |
| 5 | | | تقييم الموديل واختباره |
| 6 | | | تشغيل الموديل واكتشاف الحريق والدخان |
| 7 | | | واجهة المستخدم وربط المشروع |

## الإعداد (مرة واحدة)

```
git clone https://github.com/aishaahmedmosa1234-dev/fire-smoke-detection.git
cd fire-smoke-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

لازم يظهر `(venv)` أول السطر. استخدموا Python 3.11.

## الداتا (D-Fire)

1. نزّلوا النسخة **المقسّمة** (Training, validation and test sets) من صفحة D-Fire الرسمية: https://github.com/gaiasd/DFireDataset
2. فكّوها جوّه فولدر `datasets/` في المشروع، لازم الهيكل يبقى:
   `datasets/data/train/images` و`train/labels` و`val/...` و`test/...`
3. **الداتا ما تترفعش على GitHub أبداً** (فولدر `datasets/` متجاهَل).
4. تأكدوا إنها كاملة:

```
(Get-ChildItem datasets -Recurse -Include *.jpg,*.jpeg,*.png).Count
(Get-ChildItem datasets -Recurse -Include *.txt).Count
```
الرقمين لازم يطلعوا **21527**.

## الملفات الكبيرة (Google Drive)

الداتا والأوزان الكبيرة ونتايج التدريب على: [https://drive.google.com/drive/folders/1FAVbemyxHqHJCo8Fuaz2kE_DRz8JiCLp?usp=sharing]

## هيكل المشروع

اقرأوا ملف `CONTRACTS.md` (المسارات، أسماء الملفات، شكل الدوال، قواعد Git، الجدول الزمني).

## تشغيل التطبيق

(هيتكتب بعد ما عضو 7 يخلّص الواجهة)

## المصدر

D-Fire dataset (Gaia). تفاصيل الاستشهاد الصحيحة في الصفحة الرسمية للداتا.