"""
Document loaders for medical knowledge base.

Knowledge sources:
1. Data_数据/*/ - Medical Q&A by department (large CSV files, GBK encoded)
2. 样例_内科5000-6000.csv - Sample internal medicine Q&A
3. 武汉市公立医疗机构医疗服务项目价格目录.xlsx - Medical service pricing
4. 武汉地区二、三级医疗机构名单.xlsx - Hospital directory
"""

import logging
from pathlib import Path

from app.core.config import KB_DIR

logger = logging.getLogger(__name__)

DATA_DIR = KB_DIR / "Data_数据"


def _load_csv_qanda(filepath: str, encoding: str = "gbk", max_rows: int = 5000) -> list[dict]:
    """Load medical Q&A CSV, returning up to max_rows documents."""
    import csv

    docs = []
    with open(filepath, "r", encoding=encoding) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= max_rows:
                break
            if not row.get("ask", "").strip() and not row.get("answer", "").strip():
                continue

            dept = row.get("department", "").strip()
            title = row.get("title", "").strip()
            ask = row.get("ask", "").strip()
            answer = row.get("answer", "").strip()

            content = (
                f"【科室】{dept}\n"
                f"【问题】{title}\n"
                f"【患者描述】{ask}\n"
                f"【回答】{answer}"
            )
            metadata = {
                "source": str(filepath),
                "department": dept,
                "type": "medical_qa",
            }
            docs.append({"content": content, "metadata": metadata})
    return docs


def _load_hospital_list(filepath: str) -> list[dict]:
    """Load hospital directory XLSX."""
    import openpyxl

    docs = []
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    header_idx = None
    for i, row in enumerate(rows):
        if row and str(row[0] or "").strip() == "序号":
            header_idx = i
            break
    if header_idx is None:
        wb.close()
        return docs

    for row in rows[header_idx + 1:]:
        if row[0] is None:
            continue
        name = str(row[2] or "").strip()
        content = (
            f"【医疗机构】{name}\n"
            f"【行政区划】{str(row[1] or '').strip()}\n"
            f"【地址】{str(row[3] or '').strip()}\n"
            f"【经济类型】{str(row[4] or '').strip()}\n"
            f"【机构类别】{str(row[5] or '').strip()}\n"
            f"【机构级别】{str(row[6] or '').strip()}\n"
            f"【营利性质】{str(row[7] or '').strip()}"
        )
        metadata = {
            "source": str(filepath),
            "name": name,
            "type": "hospital",
        }
        docs.append({"content": content, "metadata": metadata})

    wb.close()
    return docs


def _load_price_catalog(filepath: str) -> list[dict]:
    """Load medical service price catalog XLSX."""
    import openpyxl

    docs = []
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))

    header_row = None
    for i, row in enumerate(rows):
        if row and str(row[0] or "").strip() == "编码":
            header_row = i
            break
    if header_row is None:
        wb.close()
        return docs

    for row in rows[header_row + 1:]:
        code = str(row[0] or "").strip() if len(row) > 0 else ""
        name = str(row[1] or "").strip() if len(row) > 1 else ""

        if not code or not name:
            continue
        if not code[0].isdigit():
            continue

        connotation = str(row[2] or "").strip() if len(row) > 2 else ""
        unit = str(row[4] or "").strip() if len(row) > 4 else ""

        price_map = {}
        for col, level in [(5, "三级"), (6, "二级"), (7, "一级")]:
            if len(row) > col and row[col] is not None:
                v = str(row[col]).strip()
                if v:
                    price_map[level] = v

        price_str = "，".join(f"{k}：{v}元" for k, v in price_map.items())
        note = str(row[8] or "").strip() if len(row) > 8 else ""

        content = (
            f"【编码】{code}\n"
            f"【项目名称】{name}\n"
            f"【项目内涵】{connotation}\n"
            f"【计价单位】{unit}\n"
            f"【价格】{price_str}\n"
            f"【说明】{note}"
        )
        metadata = {
            "source": str(filepath),
            "code": code,
            "name": name,
            "type": "price",
        }
        docs.append({"content": content, "metadata": metadata})

    wb.close()
    return docs


def load_all_documents() -> list[dict]:
    """Load all documents from all knowledge sources."""
    all_docs = []

    if DATA_DIR.exists():
        csv_files = sorted(DATA_DIR.rglob("*.csv"))
        for fp in csv_files:
            size_mb = fp.stat().st_size / (1024 * 1024)
            row_limit = 5000 if size_mb > 20 else 20000
            try:
                docs = _load_csv_qanda(str(fp), max_rows=row_limit)
                logger.info(f"  知识库: {fp.name} ({size_mb:.0f}MB) → {len(docs)} 条")
                all_docs.extend(docs)
            except Exception as e:
                logger.warning(f"  跳过 {fp.name}: {e}")

    sample = KB_DIR / "样例_内科5000-6000.csv"
    if sample.exists():
        try:
            docs = _load_csv_qanda(str(sample), max_rows=99999)
            logger.info(f"  知识库: {sample.name} → {len(docs)} 条")
            all_docs.extend(docs)
        except Exception as e:
            logger.warning(f"  跳过 {sample.name}: {e}")

    hosp = KB_DIR / "武汉地区二、三级医疗机构名单.xlsx"
    if hosp.exists():
        try:
            docs = _load_hospital_list(str(hosp))
            logger.info(f"  知识库: {hosp.name} → {len(docs)} 家机构")
            all_docs.extend(docs)
        except Exception as e:
            logger.warning(f"  跳过 {hosp.name}: {e}")

    price = KB_DIR / "武汉市公立医疗机构医疗服务项目价格目录.xlsx"
    if price.exists():
        try:
            docs = _load_price_catalog(str(price))
            logger.info(f"  知识库: {price.name} → {len(docs)} 条价格")
            all_docs.extend(docs)
        except Exception as e:
            logger.warning(f"  跳过 {price.name}: {e}")

    return all_docs
