"""N4 长文档合成数据生成器（严格训练/测试实体隔离 + 多长度 + 双年份 + 无答案 + 双结构）。

核心防作弊设计：
1. 训练与测试的「公司池」和「业务单元/部门池」100% 互斥（测试全为未见实体）；
2. 同时问当年（右列）和上一年（左列），各占 50%，彻底封死「盲抄最右列」捷径；
3. 答案均匀分布于文档 开头(Head) / 中间(Mid) / 结尾(Tail) 三段；
4. 包含「无答案题」（文档中不存在的业务单元-科目，标准答案为「未提及」）；
5. 同时支持多节表格（table）与多节叙述要点（prose）两种文档结构；
6. 所有公司名与年份严格用空格分隔，杜绝粘连 bug。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

UNITS = ["千元", "万元", "元"]

METRICS = [
    "研发费用",
    "销售费用",
    "管理费用",
    "营业成本",
    "资本开支",
    "营业收入",
    "销售毛利",
    "现金净额",
    "存货余额",
    "应收账款",
]

# 严格互斥的训练 / 测试公司名池
TRAIN_PREFIX = ["远山", "北辰", "联合", "恒远", "启明", "中科", "南方", "东方"]
TRAIN_SUFFIX = ["科技", "制造", "医药", "能源", "数据", "材料"]

TEST_PREFIX = ["海川", "天枢", "嘉禾", "磐石", "盛景", "新元", "润泽", "青云"]
TEST_SUFFIX = ["实业", "重工", "控股", "工业", "装备", "精密"]

# 严格互斥的训练 / 测试业务单元池（各 30 个 × 10 科目 = 300 个不重复键）
TRAIN_DEPTS = [
    "华东事业部", "华南业务部", "智能硬件组", "工业软件部", "新能源汽车组",
    "企业云服务部", "算力基础设施部", "生物制药组", "医疗影像部", "精密制造中心",
    "海外亚太区", "海外欧洲区", "供应链管理部", "零售终端部", "金融科技组",
    "数字能源部", "智慧物流部", "半导体封测组", "光学模组部", "机器人研发部",
    "航空材料部", "储能系统组", "物联网平台部", "安全合规部", "数据中台部",
    "自动化产线组", "电池材料部", "车联网事业部", "量子计算组", "智能座舱部",
]

TEST_DEPTS = [
    "西北运营中心", "西南大区", "海洋工程部", "轨道交通组", "航空航天分部",
    "高端装备事业部", "核电设备部", "农业科技组", "环保水务部", "纺织新材部",
    "跨境电商部", "本地生活组", "商业地产部", "文旅传媒组", "教育信息部",
    "智慧港口部", "卫星通信组", "特种化工部", "生物育种组", "冷链仓储部",
    "矿山机械部", "风电叶片组", "光伏组件部", "氢能装备部", "电力调度组",
    "医疗康复部", "口腔器械组", "消费电子部", "宠物营养组", "仪器仪表部",
]

SECTION_NOTES = [
    "本节数据经独立会计师事务所复核，均按权责发生制口径归集，不含关联方抵销前内部往来。",
    "以下各业务单元指标按报告期末合并范围统计，上年同期数已根据新会计准则做同口径重述。",
    "该分部涵盖核心主营产品线与配套服务，季节性波动已在附注中另行披露，表中列示全年合计数。",
    "报告期内各单元持续推进降本增效与产能优化，以下为经审计确认的年度分项明细金额。",
    "本表汇总该片区主要经营实体的核心财务科目，供管理层与外部审计核验明细使用。",
    "所有金额四舍五入至整数位，如出现分项加总与合计数尾差，均系精度保留所致。",
]

TRAIN_Q_TEMPLATES = [
    "{company} 在 {q_year} 年 {key} 的金额是多少{unit}？",
    "根据报告，{company} {q_year} 年 {key} 是多少{unit}？",
    "请查出 {company} 在 {q_year} 年 {key} 的具体金额（单位：{unit}）。",
    "{company} {q_year} 年度 {key} 的数值为多少{unit}？",
]

EVAL_Q_TEMPLATE = "{company} 在 {q_year} 年 {key} 的金额是多少{unit}？"

# 公平的 3-shot 提示：覆盖右列(2022)、左列(2021)、以及缺失项(未提及)
SHOTS_3 = """文档：
示例集团 2022 年度分部财务明细报告
金额单位：人民币万元

| 业务单元与科目 | 2021 | 2022 |
| --- | --- | --- |
| 甲部-管理费用 | 55,555 | 66,666 |
| 乙部-营业成本 | 12,345 | 23,456 |

问题：示例集团 在 2022 年 甲部-管理费用 的金额是多少万元？
答案：66,666

问题：示例集团 在 2021 年 乙部-营业成本 的金额是多少万元？
答案：12,345

问题：示例集团 在 2022 年 丙部-研发费用 的金额是多少万元？
答案：未提及

"""

SHOT_NUMBERS = ("55,555", "66,666", "12,345", "23,456")


@dataclass
class LongDoc:
    doc_id: str
    text: str
    company: str
    year: int
    unit: str
    style: str
    n_rows: int
    rows_order: List[str]
    values: Dict[str, Dict[int, int]] = field(default_factory=dict)
    unused_keys: List[str] = field(default_factory=list)


def _all_keys(split: str) -> List[str]:
    depts = TRAIN_DEPTS if split == "train" else TEST_DEPTS
    return [f"{d}-{m}" for d in depts for m in METRICS]


def make_longdoc(
    rng: random.Random,
    n_rows: int,
    style: str = "table",
    split: str = "test",
    doc_id: str = "d0",
) -> LongDoc:
    year = rng.choice([2023, 2024])
    unit = rng.choice(UNITS)
    prefixes = TRAIN_PREFIX if split == "train" else TEST_PREFIX
    suffixes = TRAIN_SUFFIX if split == "train" else TEST_SUFFIX
    company = rng.choice(prefixes) + rng.choice(suffixes) + f"{rng.randint(10, 99)}"

    all_keys = _all_keys(split)
    assert n_rows + 10 <= len(all_keys), f"n_rows={n_rows} exceeds key pool"
    shuffled = list(all_keys)
    rng.shuffle(shuffled)
    rows_order = shuffled[:n_rows]
    unused_keys = shuffled[n_rows:]

    values: Dict[str, Dict[int, int]] = {}
    used_nums = set()

    def sample_unique_num() -> int:
        while True:
            v = rng.randrange(10_000, 9_999_999)
            if v not in used_nums:
                used_nums.add(v)
                return v

    for k in rows_order:
        values[k] = {year - 1: sample_unique_num(), year: sample_unique_num()}

    lines = [
        f"{company} {year} 年度分部财务明细报告",
        f"金额单位：人民币{unit}",
        "",
    ]

    sec_size = 20 if n_rows >= 30 else n_rows
    sec_idx = 0
    for start in range(0, n_rows, sec_size):
        sec_idx += 1
        chunk = rows_order[start : start + sec_size]
        note = SECTION_NOTES[(sec_idx - 1) % len(SECTION_NOTES)]
        lines.append(f"## 第 {sec_idx} 分部明细（第 {start + 1} 至 {start + len(chunk)} 项）")
        lines.append(note)
        lines.append("")
        if style == "table":
            lines.append(f"| 业务单元与科目 | {year - 1} | {year} |")
            lines.append("| --- | --- | --- |")
            for k in chunk:
                lines.append(f"| {k} | {values[k][year - 1]:,} | {values[k][year]:,} |")
        else:
            for k in chunk:
                lines.append(
                    f"- {k}：{year - 1} 年为 {values[k][year - 1]:,}{unit}，{year} 年为 {values[k][year]:,}{unit}。"
                )
        lines.append("")

    lines.append(f"注：以上为 {company} {year} 年度全部经审计分部明细数据。")
    return LongDoc(
        doc_id=doc_id,
        text="\n".join(lines),
        company=company,
        year=year,
        unit=unit,
        style=style,
        n_rows=n_rows,
        rows_order=rows_order,
        values=values,
        unused_keys=unused_keys,
    )


def _bucket_ranges(n_rows: int) -> Dict[str, Tuple[int, int]]:
    h_end = max(2, int(n_rows * 0.2))
    m_start = max(h_end, int(n_rows * 0.4))
    m_end = max(m_start + 2, int(n_rows * 0.6))
    t_start = max(m_end, int(n_rows * 0.8))
    if t_start >= n_rows - 1:
        t_start = max(0, n_rows - 2)
    return {
        "head": (0, min(h_end, n_rows)),
        "mid": (min(m_start, n_rows - 1), min(m_end, n_rows)),
        "tail": (t_start, n_rows),
    }


def make_eval_suite(seed: int = 42, lengths: Tuple[Tuple[str, int], ...] = (("short", 10), ("medium", 50), ("long", 120))):
    """构建 144 题长文档评测集（3 档长度 × 6 篇 × 8 题）。"""
    rng = random.Random(seed)
    docs: List[LongDoc] = []
    tasks: List[dict] = []

    for bucket_name, n_rows in lengths:
        styles = ["table", "table", "table", "table", "prose", "prose"]
        for d_i, style in enumerate(styles):
            doc_id = f"{bucket_name}_{d_i}_{style}"
            doc = make_longdoc(rng, n_rows=n_rows, style=style, split="test", doc_id=doc_id)
            docs.append(doc)
            ranges = _bucket_ranges(n_rows)

            for pos_bucket in ("head", "mid", "tail"):
                lo, hi = ranges[pos_bucket]
                pool = list(range(lo, hi))
                chosen = rng.sample(pool, 2) if len(pool) >= 2 else [pool[0], pool[0]]
                for row_idx, year_type in zip(chosen, ("curr", "prev")):
                    key = doc.rows_order[row_idx]
                    q_year = doc.year if year_type == "curr" else doc.year - 1
                    other_year = doc.year - 1 if year_type == "curr" else doc.year
                    q = EVAL_Q_TEMPLATE.format(company=doc.company, q_year=q_year, key=key, unit=doc.unit)
                    tasks.append(
                        {
                            "doc_id": doc_id,
                            "length_bucket": bucket_name,
                            "n_rows": n_rows,
                            "style": style,
                            "pos_bucket": pos_bucket,
                            "row_idx": row_idx,
                            "year_type": year_type,
                            "answerable": True,
                            "key": key,
                            "q_year": q_year,
                            "question": q,
                            "gold": f"{doc.values[key][q_year]:,}",
                            "other_year_val": f"{doc.values[key][other_year]:,}",
                        }
                    )

            # 2 道无答案题（当年 / 上一年各 1）
            unans_keys = rng.sample(doc.unused_keys, 2)
            for key, year_type in zip(unans_keys, ("curr", "prev")):
                q_year = doc.year if year_type == "curr" else doc.year - 1
                q = EVAL_Q_TEMPLATE.format(company=doc.company, q_year=q_year, key=key, unit=doc.unit)
                tasks.append(
                    {
                        "doc_id": doc_id,
                        "length_bucket": bucket_name,
                        "n_rows": n_rows,
                        "style": style,
                        "pos_bucket": "unanswerable",
                        "row_idx": -1,
                        "year_type": year_type,
                        "answerable": False,
                        "key": key,
                        "q_year": q_year,
                        "question": q,
                        "gold": "未提及",
                        "other_year_val": None,
                    }
                )

    return docs, tasks


def make_train_corpus(
    seed: int = 101,
    n_short: int = 20,
    n_med: int = 24,
    n_long: int = 16,
    q_per_doc: int = 24,
):
    """构建训练集（与测试集实体 100% 互斥，覆盖多长度、双年份、双结构、无答案）。"""
    rng = random.Random(seed)
    docs: List[LongDoc] = []
    samples: List[dict] = []

    specs: List[Tuple[str, int]] = []
    for _ in range(n_short):
        specs.append(("short", rng.randint(8, 16)))
    for _ in range(n_med):
        specs.append(("medium", rng.randint(30, 60)))
    for _ in range(n_long):
        specs.append(("long", rng.randint(80, 115)))
    rng.shuffle(specs)

    for idx, (bucket, n_rows) in enumerate(specs):
        style = "table" if rng.random() < 0.7 else "prose"
        doc_id = f"tr_{idx}_{bucket}_{style}"
        doc = make_longdoc(rng, n_rows=n_rows, style=style, split="train", doc_id=doc_id)
        docs.append(doc)

        n_unans = max(2, q_per_doc // 6)  # ~17% 无答案
        n_ans = q_per_doc - n_unans

        # 均匀覆盖所有位置区间
        for j in range(n_ans):
            # 分层抽样保证头/中/尾均衡
            zone = j % 3
            if zone == 0:
                row_idx = rng.randrange(0, max(1, n_rows // 3))
            elif zone == 1:
                row_idx = rng.randrange(n_rows // 3, max(n_rows // 3 + 1, (2 * n_rows) // 3))
            else:
                row_idx = rng.randrange((2 * n_rows) // 3, n_rows)
            key = doc.rows_order[row_idx]
            year_type = "curr" if (j % 2 == 0) else "prev"
            q_year = doc.year if year_type == "curr" else doc.year - 1
            tpl = rng.choice(TRAIN_Q_TEMPLATES)
            q = tpl.format(company=doc.company, q_year=q_year, key=key, unit=doc.unit)
            samples.append(
                {
                    "doc_id": doc_id,
                    "length_bucket": bucket,
                    "style": style,
                    "answerable": True,
                    "year_type": year_type,
                    "question": q,
                    "gold": f"{doc.values[key][q_year]:,}",
                }
            )

        for key in rng.sample(doc.unused_keys, n_unans):
            q_year = rng.choice([doc.year, doc.year - 1])
            tpl = rng.choice(TRAIN_Q_TEMPLATES)
            q = tpl.format(company=doc.company, q_year=q_year, key=key, unit=doc.unit)
            samples.append(
                {
                    "doc_id": doc_id,
                    "length_bucket": bucket,
                    "style": style,
                    "answerable": False,
                    "year_type": "curr" if q_year == doc.year else "prev",
                    "question": q,
                    "gold": "未提及",
                }
            )

    return docs, samples


def make_prompt_plain(doc_text: str | None, question: str, use_shots: bool = True) -> str:
    head = SHOTS_3 if use_shots else ""
    if doc_text is not None:
        head += "文档：\n" + doc_text + "\n\n"
    return head + "问题：" + question + "\n答案："
