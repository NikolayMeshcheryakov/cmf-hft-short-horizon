"""Отпечатки версии кода признаков. Нужны кэшу и сохранённым моделям, чтобы не смешать
признаки, посчитанные разными версиями features.py.

FHASH          — features.py + common.py (так помечается кэш; значение то же, что было в cache.py)
FEATURES_HASH  — только features.py (наш файл). predict.py сверяет его строго, а common.py —
                 только с предупреждением: это файл организаторов, у проверяющих он может
                 отличаться переводами строк или комментариями, и падать из-за этого нельзя.
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def files_hash(names):
    h = hashlib.sha256()
    for f in names:
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


FHASH = files_hash(["features.py", "common.py"])
FEATURES_HASH = files_hash(["features.py"])
# блок v2: features_v2.py опирается на помощники features.py и common.py
V2HASH = files_hash(["features.py", "features_v2.py", "common.py"])
FEATURES_V2_HASH = files_hash(["features_v2.py"])
# блок v3: features_v3.py опирается на помощники features.py и features_v2.py
V3HASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "common.py"])
FEATURES_V3_HASH = files_hash(["features_v3.py"])
# блок v4: features_v4.py опирается на помощники features.py, features_v2.py и features_v3.py
V4HASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "features_v4.py", "common.py"])
FEATURES_V4_HASH = files_hash(["features_v4.py"])
# блок v5: features_v5.py опирается на помощники features.py, features_v2.py, features_v3.py, features_v4.py
V5HASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "features_v4.py", "features_v5.py", "common.py"])
FEATURES_V5_HASH = files_hash(["features_v5.py"])
# блок v7: features_v7.py опирается на помощники features.py и features_v2…v5.py
V7HASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "features_v4.py", "features_v5.py",
                     "features_v7.py", "common.py"])
FEATURES_V7_HASH = files_hash(["features_v7.py"])
# блок v6: признаки агента (features_v6.py) считаются контекстом и помощниками feature_lab.py
V6HASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "features_v6.py", "feature_lab.py", "common.py"])
FEATURES_V6_HASH = files_hash(["features_v6.py", "feature_lab.py"])
# блок v6b: 12 новых признаков агента (features_v6b.py + их код в feats_v6b\), тот же контекст, что у v6.
# Если папки feats_v6b нет (например, в пакете сдачи), в отпечаток идут только сами .py — блок тогда не считается.
_V6B_CODE = [os.path.join("feats_v6b", f) for f in sorted(os.listdir(os.path.join(HERE, "feats_v6b")))
             if f.endswith(".py")] if os.path.isdir(os.path.join(HERE, "feats_v6b")) else []
V6BHASH = files_hash(["features.py", "features_v2.py", "features_v3.py", "features_v6.py", "features_v6b.py",
                      "feature_lab.py", "common.py"] + _V6B_CODE)
FEATURES_V6B_HASH = files_hash(["features_v6b.py", "features_v6.py", "feature_lab.py"] + _V6B_CODE)
