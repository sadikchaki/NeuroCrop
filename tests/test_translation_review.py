import csv
import json
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "scripts"))
import translation_review as tr  # noqa: E402


def test_export_apply_roundtrip_keeps_backup_and_placeholders(tmp_path, monkeypatch):
    cfg = tmp_path / "neurocrop_config.json"
    shutil.copy2(BASE / "neurocrop_config.json", cfg)
    monkeypatch.setattr(tr, "CONFIG", cfg)
    monkeypatch.setattr(tr, "BASE", tmp_path)
    sheet = tmp_path / "review.csv"
    tr.export(sheet)
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    assert len(rows) == 25  # 4 advisories + 10 class names + 7 photo templates + 4 sensor names
    ew = next(r for r in rows if r["id"] == "advisory_templates/*/early_warning")
    ew["Hindi correction"] = "ज़ोन {zone_id}: परीक्षण"           # keeps {zone_id}: accepted
    ew["Marathi correction"] = "झोन: चाचणी"                      # drops {zone_id}: rejected
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    before = json.loads(cfg.read_text(encoding="utf-8"))
    tr.apply(sheet, {"hi": "Reviewer A"})
    after = json.loads(cfg.read_text(encoding="utf-8"))
    assert after["advisory_templates"]["hi"]["early_warning"] == "ज़ोन {zone_id}: परीक्षण"
    assert after["advisory_templates"]["mr"]["early_warning"] == before["advisory_templates"]["mr"]["early_warning"]
    assert after["translation_review"]["hi"]["reviewed_by"] == "Reviewer A"
    assert len(list(tmp_path.glob("neurocrop_config.before_review_*.json"))) == 1
