# اتفاقات الفريق (CONTRACTS)

## 1) المسارات

```
datasets/data/{train,val,test}/{images,labels}   الداتا (ما تترفعش)
data/data.yaml                                   عضو 2
scripts/                                         سكربتات التحليل والتدريب والتقييم
app/                                             inference.py, detection_utils.py, app.py
models/                                          أوزان صغيرة (.pt)؛ الكبيرة على Drive
report/  report/figures/                         صفحة كل عضو + الرسومات
```

## 2) ملفات كل عضو (الأسماء ثابتة، حسب ملف التقسيمة)

| # | الملفات | مكانها |
|---|---|---|
| 1 | dataset_analysis.py, dataset_validation.py, create_subset.py (إضافة) | scripts/ |
| 2 | preprocessing.py, augmentation.py | scripts/ |
| 2 | data.yaml | data/ |
| 3 | train_model.py | scripts/ |
| 4 | model_optimization.py | scripts/ |
| 5 | model_evaluation.py, robustness_testing.py | scripts/ |
| 6 | inference.py, detection_utils.py | app/ |
| 7 | app.py + ملفات الواجهة المساعدة | app/ |

كل عضو يعدّل ملفاته بس. لو محتاج تعديل في ملف حد تاني، كلّمه.

## 3) قواعد الكود

- شغّلوا كل حاجة من **جذر المشروع** (`python scripts/dataset_analysis.py`).
- ممنوع المسارات المطلقة (زي `D:\...`)؛ استخدموا `pathlib` ومسارات نسبية.
- أسماء الكلاسات (fire / smoke) تتاخد من `data.yaml` أو `model.names`، **مفيش حد يفترض الترتيب** قبل ما عضو 1 يتأكد منه.
- الرسومات تتحفظ في `report/figures/`.
- مكتبة جديدة؟ تتضاف في `requirements.txt` وتتبلّغ في الجروب.

## 4) عقد الدوال (عضو 6 ← عضو 7)

```python
load_model(weights_path)                         -> model
predict(model, image, conf=0.25, iou=0.45)       -> (annotated_image, detections)
# image: PIL.Image أو numpy RGB
# annotated_image: numpy RGB
# detections: قايمة من
#   {"class": "fire", "confidence": 0.87, "box": [x1, y1, x2, y2]}
```

عضو 7 يبدأ على `yolov8n.pt` العادي كبديل مؤقت، ولما `models/best.pt` يتحط يغيّر المسار بس.

## 5) أسماء الأوزان

- `models/baseline_best.pt`: عضو 3
- `models/exp_<اسم>_best.pt`: عضو 4
- `models/best.pt`: **عضو 5 بس** (الأفضل بعد التقييم)

## 6) Git

- **ممنوع** الرفع على `main` مباشرة.
- كل عضو branch: `task-1-dataset-analysis` ... `task-7-ui`.
- قبل أي شغل: `git pull origin main`.
- رسالة الـ commit تقول عملت إيه: `Add dataset_analysis.py`.
- لما تخلص: Push للـ branch ← Pull Request ← الليدر تدمج ← بلّغوا في الجروب.

```
git pull origin main
git checkout -b task-1-dataset-analysis
git add .
git commit -m "Add dataset_analysis.py"
git push origin task-1-dataset-analysis
```

## 7) الجدول الزمني (10 أيام)

| اليوم | اللي بيحصل |
|---|---|
| 1 | الإعداد، تنزيل الداتا والتأكد منها، عضو 6 و7 يتفقوا على الدوال |
| 2 | عضو 2 يسلّم `data.yaml`، عضو 1 يبدأ التحليل |
| 3-4 | عضو 3 يدرّب الموديل الأساسي، عضو 1 يخلّص التحليل، عضو 6 و7 على بديل مؤقت |
| 5-6 | عضو 4 يجرّب التحسينات |
| 7 | عضو 5 يقيّم ويختار `best.pt`، الدمج، **بعدها لا ميزات جديدة** |
| 8 | اختبار نهائي وإصلاح أخطاء، كل واحد يكتب صفحة التقرير |
| 9 | تجميع التقرير والعرض |
| 10 | احتياطي وبروفة |