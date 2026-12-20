"""生成论文汇报幻灯片 GAT论文汇报.pptx（16:9，python-pptx）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

TEXT = RGBColor(0x19, 0x19, 0x19)
TEXT2 = RGBColor(0x66, 0x66, 0x66)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
AQUA = RGBColor(0x00, 0xB8, 0x94)
LIGHT = RGBColor(0xF2, 0xF5, 0xF9)
LIGHT_OR = RGBColor(0xFD, 0xF1, 0xEA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD9, 0xDF, 0xE7)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5


def set_run(run, size=16, bold=False, color=TEXT, name=FONT, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", name)


def textbox(slide, left, top, width, height, text="", size=16, bold=False, color=TEXT,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=FONT, italic=False, fill=None, line=None):
    shape = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    if fill is not None:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    if line is not None:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = text.split("\n") if text else [""]
    for i, line_text in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line_text
        set_run(r, size=size, bold=bold, color=color, name=name, italic=italic)
    return shape


def card(slide, left, top, width, height, title, body, title_color=BLUE, fill=LIGHT, title_size=17, body_size=14):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = BORDER
    shape.line.width = Pt(1)
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.1)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = title
    set_run(r, size=title_size, bold=True, color=title_color)
    for line_text in body.split("\n"):
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(4)
        r = p.add_run(); r.text = line_text
        set_run(r, size=body_size, color=TEXT)
    return shape


def add_slide(title=None, subtitle=None, page=None):
    s = prs.slides.add_slide(BLANK)
    # 顶部装饰细条
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.09))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    if title:
        textbox(s, 0.55, 0.28, 12.2, 0.7, title, size=27, bold=True, color=TEXT)
    if subtitle:
        textbox(s, 0.58, 0.95, 12.2, 0.4, subtitle, size=13.5, color=TEXT2)
    if page is not None:
        textbox(s, 0.55, 7.08, 8.0, 0.3, "GAT 论文汇报与消融 · 孙立珩 2024212703 · 2026-12-20", size=9.5, color=TEXT2)
        textbox(s, 12.2, 7.08, 0.6, 0.3, str(page), size=10, color=TEXT2, align=PP_ALIGN.RIGHT)
    return s


def bullets(slide, left, top, width, height, items, size=15.5, space=6, color=TEXT):
    """items: list of (text, level) or dict(text, level, bold, color, size)"""
    shape = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = shape.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        if isinstance(it, str):
            it = {"text": it}
        level = it.get("level", 0)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space)
        prefix = "•  " if level == 0 else "–  "
        if level >= 2:
            prefix = "·  "
        p.level = level
        r = p.add_run()
        r.text = prefix + it["text"] if level < 3 else "      " + it["text"]
        set_run(r, size=it.get("size", size if level == 0 else size - 1.5), bold=it.get("bold", False),
                color=it.get("color", color))
    return shape


def add_table(slide, data, left, top, width, height, col_widths=None, font_size=12,
              header_fill=BLUE, header_color=WHITE, row_height=None, highlight_rows=()):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Emu(int(Inches(width) * cw / total))
    if row_height:
        for r_i in range(rows):
            table.rows[r_i].height = Inches(row_height)
    for r_i in range(rows):
        for c_i in range(cols):
            cell = table.cell(r_i, c_i)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run(); r.text = str(data[r_i][c_i])
            if r_i == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
                set_run(r, size=font_size, bold=True, color=header_color)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xFD, 0xF1, 0xEA) if r_i in highlight_rows else (
                    WHITE if r_i % 2 else LIGHT)
                set_run(r, size=font_size, bold=(r_i in highlight_rows), color=TEXT)
    return table


def add_image(slide, path, left, top, width=None, height=None):
    kw = {}
    if width is not None:
        kw["width"] = Inches(width)
    if height is not None:
        kw["height"] = Inches(height)
    return slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)


def formula_box(slide, left, top, width, height, lines, size=21, fill=LIGHT, color=TEXT):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.adjustments[0] = 0.08
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = BORDER; shp.line.width = Pt(1); shp.shadow.inherit = False
    tf = shp.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.2); tf.margin_top = Inches(0.1); tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(4)
        r = p.add_run(); r.text = t
        set_run(r, size=size, color=color, name="Cambria Math")
    return shp


# ------------------------------------------------------------------ LaTeX 风格公式图
EQ_DIR = Path("figures/equations")
EQ_DIR.mkdir(parents=True, exist_ok=True)


def render_tex(tex: str, name: str, fontsize: int = 26) -> str:
    plt.rcParams["mathtext.fontset"] = "stix"
    path = EQ_DIR / f"{name}.png"
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=fontsize, color="#191919")
    fig.savefig(path, dpi=260, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return str(path)


def tex_box(slide, left, top, width, height, tex, name, fill=LIGHT, tex_h=0.58, label=None, label_size=14.5):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.adjustments[0] = 0.08
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = BORDER; shp.line.width = Pt(1); shp.shadow.inherit = False
    path = render_tex(tex, name)
    with Image.open(path) as im:
        aspect = im.size[0] / im.size[1]
    th = min(tex_h, height - 0.16)
    tw = th * aspect
    max_w = width - 0.5 - (3.9 if label else 0.0)
    if tw > max_w:
        tw = max_w
        th = tw / aspect
    slide.shapes.add_picture(path, Inches(left + 0.28), Inches(top + (height - th) / 2), height=Inches(th))
    if label:
        textbox(slide, left + 0.28 + tw + 0.35, top, width - (0.28 + tw + 0.35) - 0.15, height,
                label, size=label_size, color=TEXT2, anchor=MSO_ANCHOR.MIDDLE)


# ------------------------------------------------------------------ 1 封面
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(2.1))
bg.fill.solid(); bg.fill.fore_color.rgb = BLUE; bg.line.fill.background()
textbox(s, 0.7, 0.42, 12.0, 0.8, "Graph Attention Networks (GAT)", size=40, bold=True, color=WHITE)
textbox(s, 0.72, 1.28, 12.0, 0.6, "论文汇报与消融：注意力公式 · 邻域 softmax · 多头聚合 · 去注意力/头数实验", size=19, color=WHITE)
textbox(s, 0.7, 2.55, 12.0, 0.6, "Veličković, Cucurull, Casanova, Romero, Liò, Bengio. ICLR 2018 · arXiv:1710.10903", size=17, color=TEXT2)
card(s, 0.7, 3.45, 5.85, 2.25, "汇报人", "孙立珩 · 2024212703\n2026-12-20", title_color=BLUE, body_size=17)
card(s, 6.8, 3.45, 5.85, 2.25, "交付物", "纯 PyTorch 手工 GAT（manual_gat.py）\n32 个单元测试（含 PyG GATConv 对照）\n5 折 × 5 次重复 CV 消融 + submission.csv\n报告 REPORT.md · 日志 logs/ · 图表 figures/", title_color=BLUE, body_size=14.5)

# ------------------------------------------------------------------ 2 大纲
s = add_slide("汇报大纲", page=2)
card(s, 0.7, 1.35, 3.85, 2.4, "1  论文与公式", "背景：GCN 的固定权重与 GAT 的学习权重\n单头注意力公式与邻域 softmax\n多头聚合：隐层 concat · 输出 mean", body_size=14.5)
card(s, 4.75, 1.35, 3.85, 2.4, "2  实现与验证", "公式 ↔ manual_gat.py ↔ PyG GATConv\n32 个单元测试：手算/边界/数值稳定\n最小复现：platform baseline + GAT", title_color=ORANGE, fill=LIGHT_OR, body_size=14.5)
card(s, 8.8, 1.35, 3.85, 2.4, "3  消融与分析", "去注意力：GCN 均值 / 对称归一\n头数：H = 1 / 2 / 4 / 8\n学习曲线、混淆矩阵、注意力分析", title_color=AQUA, body_size=14.5)
card(s, 0.7, 4.1, 11.95, 2.45, "核心结论（156 个训练节点，OOF Macro-F1，5 折 × 5 次重复）",
     "• 图结构贡献最大：MLP 0.8132 → GCN 均值 0.9634（+0.1502，5/5 seed）\n"
     "• 去注意力：GAT H=4 0.9745 vs GCN 均值 0.9634（+0.0111，4/5 seed）；但 vs GCN 对称归一 0.9746 无可靠优势（−0.0002）\n"
     "• 头数：H=2/4/8 均优于 H=1（+0.009 / +0.013 / +0.010）；H=2→4→8 差异在噪声内，H=4 略优\n"
     "• 注意力分析：归一化熵 0.90–0.98，接近均匀、仅略偏向同类邻居 → 解释注意力增益为何小",
     title_color=BLUE, body_size=14.5)

# ------------------------------------------------------------------ 3 背景
s = add_slide("背景：从固定邻域权重到可学习注意力", "GCN 用图结构预先固定每个邻居的权重；GAT 让权重由数据学习", page=3)
card(s, 0.7, 1.55, 5.85, 2.55, "GCN：固定系数",
     "h_i' = σ( Σ_{j∈N(i)∪{i}} (1/√(d_i d_j)) · W h_j )\n\n"
     "• 权重只由度决定，与节点内容无关\n"
     "• 依赖固定图拉普拉斯，inductive 泛化弱\n"
     "• 大度邻居被减小，无法突出“重要邻居”", title_color=TEXT2, fill=LIGHT, body_size=14.5)
card(s, 6.8, 1.55, 5.85, 2.55, "GAT：学习注意力系数 α_ij",
     "h_i' = σ( Σ_{j∈N(i)∪{i}} α_ij · W h_j )\n\n"
     "• α_ij 由 (h_i, h_j) 经共享注意力机制计算\n"
     "• 只有局部邻域 softmax，不依赖全局图结构\n"
     "• 多头并行，可同时关注不同邻居子集\n"
     "• 边上是共享参数，可处理未见过的图（inductive）", title_color=BLUE, fill=LIGHT, body_size=14.5)
card(s, 0.7, 4.35, 11.95, 2.1, "记号约定（与 PyG 一致）",
     "• 边 j→i：j 是 source（邻居 / key），i 是 target（中心节点 / query）；edge_index[0]=source，edge_index[1]=target\n"
     "• N(i)∪{i}：训练/推理时先删除输入已有自环，再为每个节点补一条自环，使节点能保留自身信息\n"
     "• 隐层激活 ELU（放在 GAT 层外），输出层线性，接交叉熵损失；注意力 dropout 在 softmax 之后",
     title_color=AQUA, body_size=14.5)

# ------------------------------------------------------------------ 4 单头公式
s = add_slide("单头图注意力层：注意力公式", "式 (1) 打分 → 式 (2) 邻域 softmax 归一化 → 式 (3) 加权聚合", page=4)
tex_box(s, 0.7, 1.55, 11.95, 0.85,
        r"$e_{ij}=\mathrm{LeakyReLU}\!\left(a^{T}\,[\,W h_i \,\|\, W h_j\,]\right)\qquad a\in\mathbb{R}^{2F'},\;\; W\in\mathbb{R}^{F\times F'}$",
        "eq_score", tex_h=0.55)
tex_box(s, 0.7, 2.55, 11.95, 0.85,
        r"$\alpha_{ij}=\dfrac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}(i)\cup\{i\}}\exp(e_{ik})}$",
        "eq_softmax", fill=LIGHT_OR, tex_h=0.66, label="按 target i 的入边分组 softmax（权重和 = 1）")
tex_box(s, 0.7, 3.55, 11.95, 0.85,
        r"$h_i'=\sigma\left(\sum_{j\in\mathcal{N}(i)\cup\{i\}}\alpha_{ij}\,W h_j\right)$",
        "eq_update", tex_h=0.60, label="单头输出：F′ 维")
bullets(s, 0.75, 4.65, 11.9, 2.2, [
    {"text": "注意力向量 a 拆成两半：a_dst 作用在 target 的 W h_i，a_src 作用在 source 的 W h_j → e_ij = LeakyReLU(att_dst·Wh_i + att_src·Wh_j)"},
    {"text": "拼接内积与两向量相加等价；PyG GATConv 的参数名就是 att_src / att_dst，本实现保持一致，便于逐元素对照"},
    {"text": "负斜率 0.2（可配置）；只有邻域内节点参与 softmax，不需要预先知道整张图；计算复杂度 O(|V|·F·F' + |E|·F')"},
    {"text": "注意：同一层内 att_dst·Wh_i 对 target i 的所有入边是常数，softmax 中抵消 → 邻居排序只取决于 source key（原版 GAT 的静态注意力，见后文）", "color": ORANGE},
], size=14.5, space=7)

# ------------------------------------------------------------------ 5 邻域 softmax
s = add_slide("邻域 softmax：定义、数值稳定与边界语义", "按 target 分组归一化：每个节点入边注意力之和为 1", page=5)
tex_box(s, 0.7, 1.5, 11.95, 0.8,
        r"$m_i^k=\max_{j\to i} e_{ij}^k\,,\qquad \alpha_{ij}^k=\dfrac{\exp(e_{ij}^k-m_i^k)}{\sum_{k'\to i}\exp(e_{ik'}^k-m_i^k)}$",
        "eq_stable_softmax", fill=LIGHT_OR, tex_h=0.62)
bullets(s, 0.75, 2.5, 5.9, 4.3, [
    {"text": "按 target 分组：PyG softmax(alpha, index=edge_index[1])", "bold": True},
    {"text": "先减每个 target、每个 head 的最大 logit，防 exp 上溢；float64 + 权重放大 1e4 测试仍有限且与稠密参考一致"},
    {"text": "无入边的孤立节点（仅 add_self_loops=False 时）权重输出 0 而不是 NaN"},
    {"text": "自环语义：先 remove_self_loops 再 add_self_loops，节点恰有 1 条自环（与 PyG 2.8.1 一致），测试核对自环数 = N"},
    {"text": "重复边：每条边实例独立占一个 softmax 项，不自动去重；稠密参考用 +log(重数) 等价实现"},
], size=14, space=7)
card(s, 6.95, 2.5, 5.7, 4.25, "对应代码（manual_gat.py）",
     "L43–61  remove_self_loops / add_self_loops_fn\n"
     "L64–96  segment_softmax(scores, index, num_segments)\n"
     "    L80  scatter_reduce(reduce=\"amax\") → m_i^k\n"
     "    L85  exp(scores − safe_max[index])\n"
     "    L88  denom.index_add_(0, index, exp_scores)\n"
     "    L91  out = exp_scores / safe_denom[index]\n\n"
     "L181  xw = (x @ weight).view(n, H, C)\n"
     "L186  e = alpha_src[src] + alpha_dst[dst]\n"
     "L187  e = F.leaky_relu(e, slope)\n"
     "L190  alpha = segment_softmax(e, dst, n)\n"
     "L191  alpha = F.dropout(alpha, p, training)\n"
     "L194–195  msg = xw[src] * alpha.unsqueeze(-1); scatter_add",
     title_color=BLUE, body_size=12.5)

# ------------------------------------------------------------------ 6 多头聚合
s = add_slide("多头聚合：隐层拼接、输出层平均", "K 组独立参数 (W^k, a_src^k, a_dst^k)，每个头独立做打分 → 邻域 softmax → 聚合", page=6)
tex_box(s, 0.7, 1.55, 11.95, 0.85,
        r"$h_i'=\left\|_{k=1}^{K}\;\sum_{j\in\mathcal{N}(i)\cup\{i\}}\alpha_{ij}^{k}\,W^{k}h_j\right.$",
        "eq_multihead_hidden", tex_h=0.62, label="隐层 hidden：concat，输出维度 K·C")
tex_box(s, 0.7, 2.55, 11.95, 0.85,
        r"$h_i'=\dfrac{1}{K}\sum_{k=1}^{K}\;\sum_{j\in\mathcal{N}(i)\cup\{i\}}\alpha_{ij}^{k}\,W^{k}h_j$",
        "eq_multihead_output", fill=LIGHT_OR, tex_h=0.62, label="输出层 output：mean，输出维度 C")
add_table(s, [
    ["张量", "形状", "说明"],
    ["x", "[N, F_in]", "节点特征"],
    ["weight", "[F_in, K·C]", "共享线性变换，reshape [N, K, C]"],
    ["att_src / att_dst", "[1, K, C]", "source / target 注意力向量（每头独立）"],
    ["alpha", "[E, K]", "邻域 softmax 后每条边每头权重，Σ_{j→i} = 1"],
    ["msg", "[E, K, C]", "xw[src] * alpha.unsqueeze(-1)"],
    ["out", "[N, K, C] → [N, K·C] 或 [N, C]", "concat：reshape；mean：out.mean(dim=1)；再加 bias"],
], 0.7, 3.65, 11.95, 2.85, col_widths=[2.1, 2.7, 7.15], font_size=12, row_height=0.38)

# ------------------------------------------------------------------ 7 实现对应
s = add_slide("公式 ↔ 手工实现 ↔ PyG GATConv 对应关系", "manual_gat.py 参数命名与 PyG 对齐；复制权重后输出/注意力逐元素一致", page=7)
add_table(s, [
    ["公式 / 语义", "manual_gat.py", "PyG GATConv 2.8.1 对应"],
    ["去旧自环 + 补 I", "L43–61 remove_self_loops / add_self_loops_fn", "remove_self_loops + add_self_loops"],
    ["W h_i（多头）", "L181 xw = (x @ weight).view(n, H, C)", "self.lin(x).view(-1, H, C)"],
    ["att_src·Wh_j + att_dst·Wh_i", "L184–186 alpha_src[src] + alpha_dst[dst]", "alpha_src[src] + alpha_dst[dst]"],
    ["LeakyReLU", "L187 F.leaky_relu(e, slope)", "edge_update: F.leaky_relu"],
    ["邻域 softmax（按 dst）", "L190 segment_softmax(e, dst, n)", "softmax(alpha, index=edge_index[1])"],
    ["注意力 dropout（softmax 后）", "L191 F.dropout(alpha, training)", "softmax 之后 F.dropout"],
    ["消息 α_ij·Wh_j", "L194 xw[src] * alpha.unsqueeze(-1)", "message: alpha.unsqueeze(-1) * x_j"],
    ["聚合 Σ_{j→i}", "L195 scatter_add（index_add_）", "propagate aggr='add'"],
    ["多头合并", "L198–201 reshape / mean(dim=1)", "view(-1, H*C) / out.mean(dim=1)"],
    ["bias", "L202–203 out + self.bias", "out = out + self.bias"],
], 0.7, 1.5, 11.95, 4.65, col_widths=[2.7, 4.5, 4.75], font_size=12, row_height=0.41)
textbox(s, 0.72, 6.3, 11.9, 0.6,
        "去注意力对照：GAT 取 att_src = att_dst = 0 → logits 恒 0 → softmax 退化为均匀 1/deg，等价 GCN 均值聚合（test_uniform_equals_fixed_attention_gat 验证）",
        size=13, color=ORANGE)

# ------------------------------------------------------------------ 8 验证
s = add_slide("验证：32 个单元测试与 PyG 数值对照", "python -m pytest -q test_manual_gat.py  →  32 passed, 1 warning in 4.67s", page=8)
card(s, 0.7, 1.55, 3.85, 4.85, "公式与性质（8）",
     "• 稠密参考对照 ×4：H=1 / H=2 concat / H=3 mean / H=4，含孤立点非对称图\n"
     "• 3 节点小图逐项手算公式\n"
     "• 邻域 softmax 权重和 = 1（按 target 按头）\n"
     "• 自环数 = N（已有自环被替换）\n"
     "• 大 logit 数值稳定（float64，1e4 倍）\n"
     "• 梯度有限", title_color=BLUE, body_size=13.5)
card(s, 4.75, 1.55, 3.85, 4.85, "边界与去注意力（12）",
     "• 孤立点：有自环 → Wh_i；无自环 → bias 且无 NaN\n"
     "• 已有自环、重复边、空图 N=0、N>0 E=0\n"
     "• 特征维度 (F_in, F_out, heads) 5 组\n"
     "• eval 下 attention dropout 为恒等\n"
     "• 非法输入抛 ValueError\n"
     "• UniformGCNConv mean/sym 与稠密参考一致 ×2\n"
     "• GAT att=0 == 均匀 GCN mean", title_color=ORANGE, fill=LIGHT_OR, body_size=13.5)
card(s, 8.8, 1.55, 3.85, 4.85, "PyG GATConv 对照（6）+ 辅助（6）",
     "• (H, concat, self_loops, slope) 5 组：输出、edge_index、注意力权重逐元素一致（rtol 1e-5）\n"
     "• 含已有自环 + 重复边 1 组与 PyG 一致\n"
     "• softmax 空 segment / 无入边行输出 0\n"
     "• 自环辅助函数语义\n"
     "• 稠密参考：masked softmax，重复边 log(重数)", title_color=AQUA, body_size=13.5)
textbox(s, 0.72, 6.5, 11.9, 0.45,
        "唯一 warning 来自 PyTorch 自带 torch.jit.script 弃用提示；日志见 logs/test.log，测试列表见 test_manual_gat.py",
        size=12, color=TEXT2)

# ------------------------------------------------------------------ 9 数据与协议
s = add_slide("数据与验证协议：只看训练集，测试标签不参与任何选择", page=9)
add_table(s, [
    ["项目", "内容"],
    ["数据来源 / 许可", "平台原创教学合成数据（data/README.md）；本任务无可下载文件；未使用外部数据或隐藏标签"],
    ["图规模", "240 节点 · 4 维特征 · 888 条 connects 无向边（补反向边后 1776 条有向边 + 240 自环 = 2016 边实例）"],
    ["划分", "train 156 个带标签节点 {0:53, 1:53, 2:50}；test 84 个无标签节点；Macro-F1"],
    ["图统计", "度 min/中位/均值/max = 1 / 7 / 7.4 / 15；无孤立点；无缺失；标注-标注边同类率 81.96%"],
    ["验证集", "仅训练集：重复分层 5 折 CV × 5 次重复（seeds 0–4）；每 seed 一份完整 OOF；均值 ± 样本标准差"],
    ["防泄漏", "中位数/均值/标准差只在训练折特征上拟合；损失只用训练折标签；无早停（固定 125 epoch）"],
    ["传导式设定", "按 data/README.md 允许使用 train+test 的公开特征与公开图结构；所有模型共享同一无向化图"],
    ["共享训练配置", "隐藏宽度 32 · dropout 0.2 · attn_dropout 0 · LeakyReLU 0.2 · Adam lr 0.01 · wd 5e-3 · 125 epoch · 全批量"],
    ["预实验 pilot.py", "24 组网格（仅训练集 seed=0 的 5 折 CV），前三名差距 0.0003；冻结 hidden=32/lr=0.01/wd=5e-3/125 epoch"],
], 0.7, 1.45, 11.95, 5.1, col_widths=[2.2, 9.75], font_size=12, row_height=0.52)
textbox(s, 0.72, 6.62, 11.9, 0.35,
        "基线：baseline.py / baseline.ipynb 本地运行成功且 84/84 一致；消融中 kNN 复现同一逻辑用于 CV（测试提交 100% 一致）",
        size=12, color=TEXT2)

# ------------------------------------------------------------------ 10 消融总览
s = add_slide("消融结果：图结构是主因，注意力与头数影响较小", "OOF Macro-F1（5 折 × 5 次重复，均值 ± 标准差）；同一折划分、同一训练配置", page=10)
add_image(s, "figures/fig1_ablation_overview.png", 0.45, 1.38, height=5.55)
card(s, 9.55, 1.45, 3.2, 5.35, "要点",
     "• 图结构：MLP 0.8132 →\n  GCN 均值 0.9634\n  （+0.1502，5/5 seed）\n\n"
     "• 去注意力 vs 均值 GCN：\n  GAT H=4 +0.0111 ± 0.0093\n  （4/5 seed，p=0.055）\n\n"
     "• 去注意力 vs 对称 GCN：\n  0.9746 vs 0.9745\n  （−0.0002 ± 0.0133，p=0.98）\n\n"
     "• 头数：H=2/4/8 均优于 H=1；\n  H=2→4→8 差异在噪声内\n\n"
     "• 验证集 156 节点，差异约\n  1–4 个节点量级",
     title_color=BLUE, body_size=11.8)

# ------------------------------------------------------------------ 11 头数消融
s = add_slide("头数消融：多头优于单头，H=4 后饱和", "固定总隐层宽度 32（每头 32/H 维）；输出层 H 头平均；同一训练配置", page=11)
add_image(s, "figures/fig2_heads_ablation.png", 0.4, 1.55, height=4.65)
add_table(s, [
    ["对比（同 seed）", "均值差", "A 更好", "p"],
    ["H=2 − H=1", "+0.0088", "5/5", "0.047"],
    ["H=4 − H=1", "+0.0127", "5/5", "0.031"],
    ["H=8 − H=1", "+0.0103", "4/5", "0.077"],
    ["H=4 − H=2", "+0.0038", "4/5", "0.411"],
    ["H=8 − H=4", "−0.0024", "3/5", "0.634"],
    ["H=4 − GCN 对称", "−0.0002", "2/5", "0.980"],
], 8.35, 1.65, 4.4, 3.3, col_widths=[1.55, 1.0, 0.75, 0.8], font_size=11.5, row_height=0.44)
card(s, 8.35, 5.1, 4.4, 1.75, "容量说明",
     "参数量 H=1/2/4/8：329 / 431 / 635 / 1043；H 增加 → 每头更窄（32/H）、输出层参数增加。未做固定每头维度的对照（标注为未完成）。",
     title_color=ORANGE, fill=LIGHT_OR, body_size=11.5)

# ------------------------------------------------------------------ 12 学习曲线
s = add_slide("训练动态：图模型约 40 轮接近平台，无图 MLP 上限约 0.81", "25 次运行（5 折 × 5 seed）验证折 Macro-F1 均值 ± 1 标准差；每 5 epoch 记录", page=12)
add_image(s, "figures/fig3_learning_curves.png", 0.55, 1.5, width=8.6)
card(s, 9.35, 1.7, 3.45, 4.9, "观察",
     "• epoch 40 时：MLP 0.806；GCN 均值 0.948；GCN 对称 0.956；GAT H=1 0.946；GAT H=4 0.960\n\n"
     "• epoch 125：0.810 / 0.963 / 0.975 / 0.962 / 0.974\n\n"
     "• GAT H=1 前期上升更快但平台更低；H=4 平台最高\n\n"
     "• 训练集 5-seed 平均概率拟合准确率 0.9936 vs OOF 0.9744，未见严重过拟合\n\n"
     "• 固定 125 epoch、无早停：避免用验证折调参",
     title_color=BLUE, body_size=12.5)

# ------------------------------------------------------------------ 13 混淆矩阵
s = add_slide("错误分析：多数错误集中在类别 1 与 0/2 的边界", "混淆矩阵按真实类别行归一化着色；格内数字为 5 次重复 OOF 的平均节点数", page=13)
add_image(s, "figures/fig4_confusion.png", 0.45, 1.45, width=9.4)
card(s, 10.0, 1.55, 2.85, 4.95, "读图",
     "• kNN：类 1 召回最差，被误判到 0/2 共约 22.6 个节点/次\n\n"
     "• GCN 均值：类 0 误判 1 约 2.2 个/次，类 2 误判 1 约 2.2 个/次\n\n"
     "• GAT H=4：类 0 误判 1 约 1.0 个/次；类 2 误判 1 约 1.4 个/次；类 1→0/2 各 0.8/0.2 个/次\n\n"
     "• 图模型每类错误均 ≤ 2.2 个节点，已接近数据上限\n\n"
     "• 报告第 5.6 节给出全部混淆矩阵",
     title_color=BLUE, body_size=12)

# ------------------------------------------------------------------ 14 注意力分析
s = add_slide("注意力分析：权重接近均匀，仅轻度偏向同类邻居", "GAT H=4 全训练集 5 个 seed；2016 条边实例（含自环）；逐 target 统计", page=14)
add_image(s, "figures/fig5_attention_analysis.png", 0.45, 1.45, width=9.2)
card(s, 9.85, 1.55, 3.0, 5.0, "发现",
     "• 归一化熵 0.90–0.98（1=均匀）；第二层更均匀\n\n"
     "• 自环权重 0.141–0.147 vs 均匀基线 0.137\n\n"
     "• 同类邻居注意力质量比边占比高 +0.6~2.3pp；第二层四头一致 +2pp\n\n"
     "• 这解释了 GAT ≈ 去注意力 GCN：4 维特征、82% 同配下，图平滑本身已足够\n\n"
     "• 观察：top-1 注意力邻居同类率 0.69–0.74 < 随机 0.81 → 原版 GAT 排序只依赖 source key（静态注意力，GATv2 动机）；样本小，仅描述性",
     title_color=BLUE, body_size=11.2)

# ------------------------------------------------------------------ 15 结论与局限
s = add_slide("结论、局限与未完成实验", page=15)
card(s, 0.65, 1.35, 5.95, 3.3, "结论（仅限本数据集）",
     "1. 图结构是主要增益：+0.15 Macro-F1 相对无图 MLP（5/5 seed）\n"
     "2. 去注意力：相对均匀均值 GCN，GAT H=4 +1.1pp（4/5）；相对对称归一 GCN 无可靠优势\n"
     "3. 头数：H≥2 稳定优于 H=1（5/5、5/5、4/5）；H=2→4→8 无进一步收益\n"
     "4. 注意力学到的是接近均匀的轻度重加权（熵 0.90–0.98，同类质量 +0.6~2.3pp）\n"
     "5. 主提交 submission.csv：GAT H=4，156 训练节点 × 5 seed 平均概率；OOF Macro-F1 0.9745 ± 0.0077",
     title_color=BLUE, body_size=13.5)
card(s, 6.8, 1.35, 5.9, 3.3, "局限与未完成实验（⚠️ 明确标注）",
     "⚠️ 测试标签隐藏：无测试分数，仅 OOF 验证；不猜测榜单\n"
     "⚠️ 未复现论文 Cora/Citeseer/Pubmed（本任务无数据下载）\n"
     "⚠️ 未做固定每头维度的头数对照；H 与输出层容量有混淆\n"
     "⚠️ 未探索 attention dropout>0、残差、边特征、更深层、GATv2\n"
     "⚠️ 仅 5 次重复、156 个标注节点；配对 t 检验未做多重校正，仅描述性\n"
     "⚠️ pilot 与正式 CV 共享 seed=0 划分：绝对分数可能略乐观，横向比较公平",
     title_color=ORANGE, fill=LIGHT_OR, body_size=12.5)
card(s, 0.65, 4.85, 12.05, 1.8, "可复现性",
     "环境：AMD Ryzen 7 8845HS（8C16T，32GB，CPU-only）· Windows 11 · Python 3.11.9 · torch 2.15.0+cpu · PyG 2.8.1（仅对照）· numpy 2.4.6 / pandas 3.1.1 / sklearn 1.9.1\n"
     "命令：pytest -q test_manual_gat.py → 32 passed；python pilot.py；python run_ablation.py；python analyze_attention.py；python make_figures.py\n"
     "证据：logs/env.txt · env-hardware.txt · pip-freeze.txt · commit.txt (c543fc0) · data-sha256.txt · test.log · pilot.log · ablation.log · results/*.json",
     title_color=AQUA, body_size=12.5)

# ------------------------------------------------------------------ 16 问答准备
s = add_slide("导师问答准备（公式与源码）", "回答均可回到 REPORT.md 对应小节与代码行号", page=16)
qa = [
    ("为什么用 att_src 与 att_dst 两个向量？", "与原论文 a=[a_dst‖a_src] 的拼接内积等价：aᵀ[Wh_i‖Wh_j] = a_dstᵀWh_i + a_srcᵀWh_j；也是 PyG 的参数化（manual_gat.py:184-186）。"),
    ("邻域 softmax 怎么保证数值稳定？", "每个 target、每个 head 先 scatter amax 求 m_i^k，再 exp(e−m)，分母 index_add，空邻域输出 0（manual_gat.py:64-96；test 大 logit 用例）。"),
    ("多头怎么合并？参数量？", "隐层 concat（K·C），输出层 mean（C）；H=1/2/4/8 参数 329/431/635/1043；总隐层宽度固定 32（manual_gat.py:198-201，models.py:11-43）。"),
    ("去注意力怎么定义？", "GAT 令 att_src=att_dst=0 → softmax 均匀 1/deg，等价 GCN 均值 D̃⁻¹Ã；另加对称归一 D̃^{-1/2}ÃD̃^{-1/2} 对照（UniformGCNConv，manual_gat.py:213-267，测试验证等价）。"),
    ("怎么确认实现等于 GAT 论文/PyG？", "复制 lin.weight(转置)/att_src/att_dst/bias 后与 PyG GATConv 2.8.1 在 5 组超参 + 含自环/重复边用例上输出与注意力逐元素一致（rtol 1e-5）；另有稠密参考手算对照。"),
    ("验证集怎么划分？有没有泄漏？", "仅 156 训练节点做分层 5 折 × 5 重复；预处理只在训练折拟合；验证折不参与损失/早停；测试标签未用；提交用全部训练节点 × 5 seed 平均概率。"),
    ("结果是否说明注意力没用？", "仅说明在本 4 维特征、82% 同配的小合成图上：相对均匀均值 GCN 有 +1.1pp 边缘提升，相对对称归一 GCN 无可靠优势；注意力接近均匀（熵 0.90–0.98），不能外推到论文基准或异配图。"),
    ("为什么 H=8 反而略降？", "总宽度固定 32 时每头仅 4 维，输出层参数增至 1043；与 H=4 差 −0.0024 ± 0.0105（p=0.63）在噪声内；未做固定每头维度对照，已在局限标注。"),
]
rows = [["问题", "回答要点"]]
rows += [[q, a] for q, a in qa]
add_table(s, rows, 0.55, 1.3, 12.25, 5.3, col_widths=[2.62, 9.63], font_size=10.0, row_height=0.58)

out = "GAT论文汇报.pptx"
prs.save(out)
print("saved slides:", len(prs.slides))
