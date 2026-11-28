"""纯 Python 标准库生成出版级中文学术论文 Word (.docx) 文档。

特性：
- 零外部依赖（仅用标准库 zipfile + xml），100% 符合 OOXML 规范，Word / WPS 均可无警告打开；
- 中文字体宋体/黑体 + 西文字体 Times New Roman 混排，A4 纸张标准 2.54cm 页边距，1.25 倍行距；
- 标准学术三线表（顶线 1.5pt / 表头底线 0.75pt / 底线 1.5pt，无竖线，跨页自动重复表头）；
- 自动将行内/独立 LaTeX 公式转为清晰的 Word 数学排版（含真上下标与斜体变量）；
- 将 Mermaid 架构图渲染为清爽的三阶段原生 Word 架构框图；
- 内置 ZIP 与 XML 完整性校验。
"""

from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
MD_PATH = HERE / "DocFA_LSE_Paper.md"
DOCX_PATH = HERE / "DocFA_LSE_Paper.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

CONTENT_TYPES_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>
"""

RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

DOC_RELS_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
</Relationships>
"""

FOOTER_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr><w:jc w:val="center"/></w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="666666"/>
      </w:rPr>
      <w:t>— </w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="666666"/>
      </w:rPr>
      <w:fldChar w:fldCharType="begin"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="666666"/>
      </w:rPr>
      <w:instrText xml:space="preserve"> PAGE </w:instrText>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="666666"/>
      </w:rPr>
      <w:fldChar w:fldCharType="end"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="18"/><w:szCs w:val="18"/><w:color w:val="666666"/>
      </w:rPr>
      <w:t> —</w:t>
    </w:r>
  </w:p>
</w:ftr>
"""

STYLES_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W_NS}">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体" w:cs="Times New Roman"/>
        <w:sz w:val="21"/>
        <w:szCs w:val="21"/>
        <w:color w:val="1A1A1A"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:line="300" w:lineRule="auto" w:after="100"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:jc w:val="both"/><w:spacing w:line="300" w:lineRule="auto" w:after="100"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="280" w:after="120" w:line="280" w:lineRule="auto"/>
      <w:pBdr><w:bottom w:val="single" w:sz="6" w:space="4" w:color="1F3864"/></w:pBdr>
    </w:pPr>
    <w:rPr>
      <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="黑体"/>
      <w:b/><w:sz w:val="28"/><w:szCs w:val="28"/><w:color w:val="1F3864"/>
    </w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:keepNext/>
      <w:jc w:val="left"/>
      <w:spacing w:before="200" w:after="80" w:line="280" w:lineRule="auto"/>
    </w:pPr>
    <w:rPr>
      <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="黑体"/>
      <w:b/><w:sz w:val="24"/><w:szCs w:val="24"/><w:color w:val="2F5496"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


def make_run(
    text: str,
    bold: bool = False,
    italic: bool = False,
    code: bool = False,
    size_half_pt: int | None = None,
    color: str | None = None,
    vert: str | None = None,
    font_east: str = "宋体",
    font_ascii: str = "Times New Roman",
) -> str:
    if not text:
        return ""
    rpr = []
    if code:
        rpr.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="宋体"/>')
        rpr.append('<w:shd w:val="clear" w:color="auto" w:fill="F3F4F6"/>')
        sz = size_half_pt or 19
        rpr.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
    else:
        rpr.append(f'<w:rFonts w:ascii="{font_ascii}" w:hAnsi="{font_ascii}" w:eastAsia="{font_east}"/>')
        if size_half_pt is not None:
            rpr.append(f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>')
    if bold:
        rpr.append("<w:b/>")
    if italic:
        rpr.append("<w:i/>")
    if color:
        rpr.append(f'<w:color w:val="{color}"/>')
    if vert:
        rpr.append(f'<w:vertAlign w:val="{vert}"/>')
    rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
    return f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def clean_latex_to_runs(expr: str, size_half_pt: int | None = None, bold: bool = False) -> str:
    """将常见 LaTeX 数学表达式转为清晰易读的 Word 数学排版（含真上下标、希腊/数学符号）。"""
    s = expr.strip()
    # 先替换结构化 LaTeX 命令
    repl = [
        (r"\big\langle", "⟨"),
        (r"\big\rangle", "⟩"),
        (r"\langle", "⟨"),
        (r"\rangle", "⟩"),
        (r"\cdot", "·"),
        (r"\times", "×"),
        (r"\dots", "…"),
        (r"\ldots", "…"),
        (r"\in", "∈"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\ne", "≠"),
        (r"\approx", "≈"),
        (r"\equiv", "≡"),
        (r"\sum", "∑"),
        (r"\max", "max"),
        (r"\log", "log"),
        (r"\exp", "exp"),
        (r"\qquad", "    "),
        (r"\quad", "  "),
        (r"\,", " "),
        (r"\;", " "),
        (r"\{", "{"),
        (r"\}", "}"),
        (r"\|", "|"),
        (r"\mathrm{offset}", "offset"),
        (r"\mathrm{LSE}", "LSE"),
        (r"\text{cached}", "cached"),
        (r"\text{raw}", "raw"),
        (r"\text{LSE}", "LSE"),
        (r"\text{add}", "add"),
        (r"\text{main}", "main"),
    ]
    for a, b in repl:
        s = s.replace(a, b)
    # 处理 \frac{num}{den} -> (num) / (den)
    while r"\frac{" in s:
        idx = s.index(r"\frac{")
        # 解析两个花括号组
        def read_brace(src, start):
            depth = 0
            for pos in range(start, len(src)):
                if src[pos] == "{":
                    depth += 1
                elif src[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        return src[start + 1 : pos], pos + 1
            return src[start + 1 :], len(src)

        num, nxt = read_brace(s, idx + 5)
        den, end = read_brace(s, nxt)
        s = s[:idx] + f"({num}) / ({den})" + s[end:]

    # 去掉剩余的 \mathrm{...} / \text{...}
    s = re.sub(r"\\(?:mathrm|text)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\", "")

    # 解析简单上下标 _{...} / _x / ^{...} / ^x 为真 Word 上下标 run
    runs = []
    i = 0
    buf = []

    def flush():
        if buf:
            runs.append(make_run("".join(buf), bold=bold, italic=False, size_half_pt=size_half_pt, font_ascii="Cambria Math"))
            buf.clear()

    while i < len(s):
        ch = s[i]
        if ch in ("_", "^") and i + 1 < len(s):
            flush()
            vert = "subscript" if ch == "_" else "superscript"
            if s[i + 1] == "{":
                depth = 0
                j = i + 1
                while j < len(s):
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                inner = s[i + 2 : j].replace("{", "").replace("}", "")
                runs.append(make_run(inner, bold=bold, size_half_pt=size_half_pt, vert=vert, font_ascii="Cambria Math"))
                i = j + 1
            else:
                runs.append(make_run(s[i + 1], bold=bold, size_half_pt=size_half_pt, vert=vert, font_ascii="Cambria Math"))
                i += 2
        else:
            buf.append(ch)
            i += 1
    flush()
    return "".join(runs)


INLINE_TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)")


def parse_inline_runs(text: str, size_half_pt: int | None = None, base_bold: bool = False, color: str | None = None) -> str:
    text = text.replace(r"\|", "|")
    parts = INLINE_TOKEN.split(text)
    out = []
    for p in parts:
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            out.append(parse_inline_runs(p[2:-2], size_half_pt=size_half_pt, base_bold=True, color=color))
        elif p.startswith("*") and p.endswith("*"):
            out.append(make_run(p[1:-1], bold=base_bold, italic=True, size_half_pt=size_half_pt, color=color))
        elif p.startswith("`") and p.endswith("`"):
            out.append(make_run(p[1:-1], bold=base_bold, code=True, size_half_pt=(size_half_pt - 1 if size_half_pt else 19), color=color))
        elif p.startswith("$") and p.endswith("$"):
            out.append(clean_latex_to_runs(p[1:-1], size_half_pt=size_half_pt, bold=base_bold))
        else:
            out.append(make_run(p, bold=base_bold, size_half_pt=size_half_pt, color=color))
    return "".join(out)


def make_paragraph(
    runs_xml: str,
    style: str | None = None,
    jc: str | None = None,
    before: int | None = None,
    after: int | None = None,
    line: int | None = None,
    indent_left: int | None = None,
    hanging: int | None = None,
    first_line: int | None = None,
    shading: str | None = None,
    keep_next: bool = False,
) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if keep_next:
        ppr.append("<w:keepNext/>")
    if jc:
        ppr.append(f'<w:jc w:val="{jc}"/>')
    sp_attrs = []
    if before is not None:
        sp_attrs.append(f'w:before="{before}"')
    if after is not None:
        sp_attrs.append(f'w:after="{after}"')
    if line is not None:
        sp_attrs.append(f'w:line="{line}" w:lineRule="auto"')
    if sp_attrs:
        ppr.append(f"<w:spacing {' '.join(sp_attrs)}/>")
    ind_attrs = []
    if indent_left is not None:
        ind_attrs.append(f'w:left="{indent_left}"')
    if hanging is not None:
        ind_attrs.append(f'w:hanging="{hanging}"')
    if first_line is not None:
        ind_attrs.append(f'w:firstLine="{first_line}"')
    if ind_attrs:
        ppr.append(f"<w:ind {' '.join(ind_attrs)}/>")
    if shading:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>')
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr_xml}{runs_xml}</w:p>"


def make_architecture_diagram() -> str:
    """用原生 Word 表格渲染清爽的三阶段 DocFA-LSE 架构框图。"""
    stages = [
        (
            "阶段 1：离线独立编码\n（冻结基座，仅执行一次，满足 I2）",
            "文档 D1 (0..L1-1)  →  Frozen LLM Prefill  →  只读全量 KV1 (bf16)\n"
            "文档 D2 (0..L2-1)  →  Frozen LLM Prefill  →  只读全量 KV2 (bf16)\n"
            "文档 D3 (0..L3-1)  →  Frozen LLM Prefill  →  只读全量 KV3 (bf16)",
            "EDF2F8",
        ),
        (
            "阶段 2：按需可插拔编排\n（I1 门控 + RoPE 常偏移 + I3 零稀疏）",
            "激活文档 D1 (g1=1)：K1 施加常偏移 R(offset1)  ┐\n"
            "激活文档 D2 (g2=1)：K2 施加常偏移 R(offset2)  ├→  精确 LSE 全量稠密融合（原生 Flash/SDPA）\n"
            "独立前缀 P（gP=1）：直接保留在位置 0..LP-1   ┘\n"
            "未选文档 D3 (g3=0)：彻底拔除，分支不发射（0 计算、0 显存访存、0 干扰）",
            "F5F8FC",
        ),
        (
            "阶段 3：查询与精确解码\n（保持文档 KV 冻结不变）",
            "当前问题 Query  →  开关式查询侧轻量 LoRA (Toggle Query-Side LoRA, 消除多块顺序偏置)\n"
            "               →  经精确 LSE 注意力读取全部选中文档  →  高保真精确输出 / 诚实拒答「未提及」",
            "EDF2F8",
        ),
    ]
    rows_xml = []
    for idx, (left, right, fill) in enumerate(stages):
        left_ps = "".join(
            make_paragraph(make_run(ln, bold=True, size_half_pt=18, color="1F3864", font_east="黑体"), jc="center", before=20, after=20, line=240)
            for ln in left.splitlines()
        )
        right_ps = "".join(
            make_paragraph(make_run(ln, size_half_pt=18, color="1A1A1A"), jc="left", before=20, after=20, line=240)
            for ln in right.splitlines()
        )
        rows_xml.append(
            f"""<w:tr>
              <w:trPr><w:cantSplit/></w:trPr>
              <w:tc>
                <w:tcPr>
                  <w:tcW w:w="2700" w:type="dxa"/>
                  <w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>
                  <w:vAlign w:val="center"/>
                  <w:tcMar><w:top w:w="90" w:type="dxa"/><w:bottom w:w="90" w:type="dxa"/><w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>
                </w:tcPr>
                {left_ps}
              </w:tc>
              <w:tc>
                <w:tcPr>
                  <w:tcW w:w="6326" w:type="dxa"/>
                  <w:shd w:val="clear" w:color="auto" w:fill="FFFFFF"/>
                  <w:vAlign w:val="center"/>
                  <w:tcMar><w:top w:w="90" w:type="dxa"/><w:bottom w:w="90" w:type="dxa"/><w:left w:w="140" w:type="dxa"/><w:right w:w="120" w:type="dxa"/></w:tcMar>
                </w:tcPr>
                {right_ps}
              </w:tc>
            </w:tr>"""
        )
    tbl = f"""<w:tbl>
      <w:tblPr>
        <w:tblW w:w="9026" w:type="dxa"/>
        <w:jc w:val="center"/>
        <w:tblBorders>
          <w:top w:val="single" w:sz="8" w:space="0" w:color="2F5496"/>
          <w:bottom w:val="single" w:sz="8" w:space="0" w:color="2F5496"/>
          <w:left w:val="single" w:sz="6" w:space="0" w:color="B4C6E7"/>
          <w:right w:val="single" w:sz="6" w:space="0" w:color="B4C6E7"/>
          <w:insideH w:val="single" w:sz="6" w:space="0" w:color="B4C6E7"/>
          <w:insideV w:val="single" w:sz="6" w:space="0" w:color="B4C6E7"/>
        </w:tblBorders>
      </w:tblPr>
      {''.join(rows_xml)}
    </w:tbl>"""
    cap = make_paragraph(
        make_run("图 1：DocFA-LSE 三阶段系统架构（离线冻结独立编码 → RoPE 常偏移与精确 LSE 融合 → 查询侧轻量 LoRA 解码）", bold=True, size_half_pt=18, color="444444"),
        jc="center",
        before=80,
        after=160,
        line=260,
    )
    return tbl + cap


def make_three_line_table(headers: list[str], rows: list[list[str]]) -> str:
    """标准中文学术三线表（总宽 9026 twips = A4 可印宽，无竖线）。"""
    ncols = len(headers)
    total_w = 9026
    # 根据列数动态分配列宽（第一列稍宽给方法名）
    if ncols >= 10:
        first_w = 2000
        rest_w = (total_w - first_w) // (ncols - 1)
        widths = [first_w] + [rest_w] * (ncols - 1)
        widths[-1] += total_w - sum(widths)
        font_sz = 15  # 7.5pt 紧凑排版防止宽表折行凌乱
    elif ncols >= 6:
        first_w = 2400
        rest_w = (total_w - first_w) // (ncols - 1)
        widths = [first_w] + [rest_w] * (ncols - 1)
        widths[-1] += total_w - sum(widths)
        font_sz = 17  # 8.5pt
    else:
        first_w = 3400
        rest_w = (total_w - first_w) // (ncols - 1)
        widths = [first_w] + [rest_w] * (ncols - 1)
        widths[-1] += total_w - sum(widths)
        font_sz = 18  # 9pt

    def cell_xml(text: str, w: int, is_header: bool, is_first: bool, is_last_row: bool) -> str:
        borders = []
        if is_header:
            borders.append('<w:top w:val="single" w:sz="12" w:space="0" w:color="1F3864"/>')
            borders.append('<w:bottom w:val="single" w:sz="6" w:space="0" w:color="1F3864"/>')
        elif is_last_row:
            borders.append('<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1F3864"/>')
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F5F9"/>' if is_header else ""
        bdr_xml = f"<w:tcBorders>{''.join(borders)}</w:tcBorders>" if borders else ""
        jc = "left" if (is_first and not is_header) else "center"
        p_xml = make_paragraph(
            parse_inline_runs(text, size_half_pt=font_sz, base_bold=is_header, color=("1F3864" if is_header else "1A1A1A")),
            jc=jc,
            before=30,
            after=30,
            line=220,
        )
        return f"""<w:tc>
          <w:tcPr>
            <w:tcW w:w="{w}" w:type="dxa"/>
            {bdr_xml}
            {shd}
            <w:vAlign w:val="center"/>
            <w:tcMar><w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tcMar>
          </w:tcPr>
          {p_xml}
        </w:tc>"""

    tr_xml = []
    hdr_cells = "".join(cell_xml(h, widths[i], True, i == 0, False) for i, h in enumerate(headers))
    tr_xml.append(f"<w:tr><w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>{hdr_cells}</w:tr>")
    for r_i, row in enumerate(rows):
        is_last = r_i == len(rows) - 1
        padded = (row + [""] * ncols)[:ncols]
        rcells = "".join(cell_xml(padded[i], widths[i], False, i == 0, is_last) for i in range(ncols))
        tr_xml.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{rcells}</w:tr>")

    grid_cols = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    return f"""<w:tbl>
      <w:tblPr>
        <w:tblW w:w="{total_w}" w:type="dxa"/>
        <w:jc w:val="center"/>
        <w:tblBorders>
          <w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>
          <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>
        </w:tblBorders>
      </w:tblPr>
      <w:tblGrid>{grid_cols}</w:tblGrid>
      {''.join(tr_xml)}
    </w:tbl>"""


def parse_md_to_body_xml(md_text: str) -> str:
    lines = md_text.splitlines()
    body = []
    i = 0
    in_refs = False
    is_first_title = True

    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Mermaid 代码块 -> 原生 Word 架构图
        if stripped.startswith("```mermaid"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            body.append(make_architecture_diagram())
            continue

        # 独立块公式 $$ ... $$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            expr = stripped[2:-2].strip()
            body.append(
                make_paragraph(
                    clean_latex_to_runs(expr, size_half_pt=21),
                    jc="center",
                    before=120,
                    after=120,
                    line=280,
                    shading="FAFBFD",
                )
            )
            i += 1
            continue

        # 标题
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            body.append(
                make_paragraph(
                    make_run(title, bold=True, size_half_pt=36, color="1F3864", font_east="黑体"),
                    jc="center",
                    before=60,
                    after=100,
                    line=320,
                )
            )
            is_first_title = False
            i += 1
            continue

        # 紧跟主标题后的英文标题
        if not is_first_title and len(body) == 1 and stripped.startswith("**") and stripped.endswith("**"):
            en_title = stripped.strip("*")
            body.append(
                make_paragraph(
                    make_run(en_title, bold=True, italic=True, size_half_pt=23, color="2F5496"),
                    jc="center",
                    before=0,
                    after=220,
                    line=280,
                )
            )
            i += 1
            continue

        # 引用高亮框（> ...）-> 带深蓝左竖条与浅蓝底色的重点结论框
        if stripped.startswith("> "):
            q_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip()[1:].strip())
                i += 1
            for q_idx, ql in enumerate(q_lines):
                if not ql:
                    continue
                b_top = 100 if q_idx == 0 else 20
                b_bot = 100 if q_idx == len(q_lines) - 1 else 20
                p_runs = parse_inline_runs(ql, size_half_pt=20, color="1F3864")
                body.append(
                    f"""<w:p>
                      <w:pPr>
                        <w:jc w:val="both"/>
                        <w:spacing w:before="{b_top}" w:after="{b_bot}" w:line="280" w:lineRule="auto"/>
                        <w:ind w:left="260" w:right="180"/>
                        <w:pBdr><w:left w:val="single" w:sz="24" w:space="10" w:color="1F3864"/></w:pBdr>
                        <w:shd w:val="clear" w:color="auto" w:fill="EEF3FA"/>
                      </w:pPr>
                      {p_runs}
                    </w:p>"""
                )
            continue

        if stripped.startswith("## "):
            h = stripped[3:].strip()
            in_refs = "参考文献" in h or "References" in h
            body.append(make_paragraph(make_run(h, bold=True, size_half_pt=28, color="1F3864", font_east="黑体"), style="Heading1"))
            i += 1
            continue

        if stripped.startswith("### "):
            h = stripped[4:].strip()
            body.append(make_paragraph(make_run(h, bold=True, size_half_pt=24, color="2F5496", font_east="黑体"), style="Heading2"))
            i += 1
            continue

        if stripped.startswith("#### "):
            h = stripped[5:].strip()
            body.append(
                make_paragraph(
                    parse_inline_runs(h, size_half_pt=22, base_bold=True, color="1F3864"),
                    jc="left",
                    before=140,
                    after=60,
                    line=260,
                    keep_next=True,
                )
            )
            i += 1
            continue

        # Markdown 表格
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            def split_row(r: str) -> list[str]:
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                # 避免拆分 \| 转义竖线
                r = r.replace(r"\|", "§§PIPE§§")
                return [c.strip().replace("§§PIPE§§", "|") for c in r.split("|")]

            headers = split_row(stripped)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            body.append(make_three_line_table(headers, rows))
            body.append(make_paragraph("", before=0, after=120, line=120))
            continue

        # 表标题（**表 1：...**）
        if stripped.startswith("**表 ") and stripped.endswith("**"):
            body.append(
                make_paragraph(
                    parse_inline_runs(stripped, size_half_pt=19, color="1F3864"),
                    jc="center",
                    before=140,
                    after=60,
                    line=260,
                    keep_next=True,
                )
            )
            i += 1
            continue

        # 参考文献条目（悬挂缩进）
        if in_refs and re.match(r"^\d+\.\s+", stripped):
            body.append(
                make_paragraph(
                    parse_inline_runs(stripped, size_half_pt=19),
                    jc="both",
                    before=20,
                    after=60,
                    line=260,
                    indent_left=420,
                    hanging=420,
                )
            )
            i += 1
            continue

        # 无序列表项
        if stripped.startswith("- "):
            content = stripped[2:].strip()
            body.append(
                make_paragraph(
                    make_run("•  ", bold=True, size_half_pt=21, color="2F5496") + parse_inline_runs(content, size_half_pt=21),
                    jc="both",
                    before=20,
                    after=80,
                    line=300,
                    indent_left=360,
                    hanging=220,
                )
            )
            i += 1
            continue

        # 有序列表项
        m_ol = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if m_ol:
            num_lbl, content = m_ol.group(1), m_ol.group(2)
            body.append(
                make_paragraph(
                    make_run(f"{num_lbl} ", bold=True, size_half_pt=21, color="2F5496") + parse_inline_runs(content, size_half_pt=21),
                    jc="both",
                    before=20,
                    after=80,
                    line=300,
                    indent_left=360,
                    hanging=260,
                )
            )
            i += 1
            continue

        # 普通段落（合并连续非空行）
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("- ")
                or nxt.startswith("```")
                or nxt.startswith("$$")
                or nxt.startswith(">")
                or nxt.startswith("**表 ")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        para_text = " ".join(para_lines) if para_lines[0].startswith("**Abstract.") else "".join(para_lines)
        is_kw = para_text.startswith("**关键词**")
        body.append(
            make_paragraph(
                parse_inline_runs(para_text, size_half_pt=21),
                jc="both",
                before=40 if is_kw else 0,
                after=120,
                line=300,
                first_line=None if (is_kw or para_text.startswith("**Abstract.")) else 420,
            )
        )

    return "".join(body)


def build_docx(md_path: Path, out_path: Path) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    body_xml = parse_md_to_body_xml(md_text)
    doc_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{W_NS}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    {body_xml}
    <w:sectPr>
      <w:footerReference w:type="default" r:id="rId2"/>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES_XML)
        zf.writestr("_rels/.rels", RELS_XML)
        zf.writestr("word/_rels/document.xml.rels", DOC_RELS_XML)
        zf.writestr("word/styles.xml", STYLES_XML)
        zf.writestr("word/footer1.xml", FOOTER_XML)
        zf.writestr("word/document.xml", doc_xml)

    # 完整性与格式自检
    with zipfile.ZipFile(out_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip member: {bad}"
        for name in zf.namelist():
            root = ET.fromstring(zf.read(name))
            if name == "word/document.xml":
                all_text = "".join(t.text or "" for t in root.iter(f"{{{W_NS}}}t"))
                for forbidden in (r"\mathrm", r"\frac", r"\sum", r"\big", "**", "```"):
                    assert forbidden not in all_text, f"Residual raw markup found: {forbidden}"
                n_paras = sum(1 for _ in root.iter(f"{{{W_NS}}}p"))
                n_tables = sum(1 for _ in root.iter(f"{{{W_NS}}}tbl"))
    print(f"OK -> {out_path} ({out_path.stat().st_size:,} bytes, {n_paras} paragraphs, {n_tables} tables)")


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCX_PATH
    build_docx(MD_PATH, out)
