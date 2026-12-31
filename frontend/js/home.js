// 双科总览开屏主页 + 三样式网状知识图谱（星网拓扑 / 脉络泳道 / 聚焦脑图，支持大节点展开小节与细化知识点）+ 二级功能页路由控制器。

import {
  S,
  scored,
  viewStatus,
  capturesInOrder,
  latestEvaluatedNote,
  applyServerEvent,
  defaultCompanion,
  formatCompanionView,
} from './store.js';
import { $, $$, esc, tex, store, confirmTap } from './util.js';
import { createPostureCompanion } from './posture-companion.js';

const WEEKDAYS = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
const STATUS_LABEL = {
  mastered: '已掌握',
  learning: '正在学',
  next: '待解锁',
  locked: '未学',
};

const FALLBACK_GRAPHS = {
  math: {
    subject: 'math',
    title: '初中数学',
    publisher: '人教版 · 七年级上册 — 九年级下册',
    current: {
      book_id: 'math_9a',
      book_title: '九年级上册',
      chapter_no: '第二十一章',
      chapter_title: '一元二次方程',
      section_code: '21.2.3',
      section_title: '因式分解法',
      chapter_mastery: 74,
      today_focus: '提公因式与十字相乘法解方程 · 警惕两边同除含未知数因式导致丢根',
    },
    stats: { lit_nodes: 64, total_nodes: 92, progress_pct: 70, books_count: 6, chapters_count: 29 },
    books: [],
    edges: [],
    macro_graph: {
      lanes: [
        { lane: 0, title: '数与代数', sub: '数式运算 → 方程不等式 → 三大函数' },
        { lane: 1, title: '图形与几何', sub: '平行倒角 → 全等轴对称 → 四边形与圆 → 相似三角' },
        { lane: 2, title: '统计与概率', sub: '数据抽样整理 → 集中与离散度量 → 随机概率' },
      ],
      current_macro_id: 'mn_quad_eq',
      nodes: [
        { macro_id: 'mn_num', title: '有理数与实数', short_title: '有理数·实数', domain: '数与代数', lane: 0, stage: 0, pos: [95, 130], status: 'mastered', mastery: 88, lit_count: 8, total_count: 8, today: false, summary: '数轴、绝对值与平方根立方根。', children: [
          { key: '1.2', code: '1.2', title: '有理数与数轴·绝对值', status: 'mastered', mastery: 92, key_points: ['数轴三要素：原点、正方向、单位长度', '非负性：|a|≥0，若 |a|+b²=0 则 a=0, b=0'], formulas: ['|a| \\ge 0'] },
          { key: '6.1', code: '6.1', title: '平方根与算术平方根', status: 'mastered', mastery: 85, key_points: ['正数有两个互为相反数的平方根，算术平方根为非负根'], formulas: ['(\\pm\\sqrt{a})^2 = a\\;(a\\ge 0)'] },
        ] },
        { macro_id: 'mn_alg', title: '整式与因式分解', short_title: '整式·因式分解', domain: '数与代数', lane: 0, stage: 1, pos: [255, 95], status: 'mastered', mastery: 85, lit_count: 5, total_count: 5, today: false, summary: '整式加减、乘法公式与因式分解。', children: [
          { key: '14.2', code: '14.2', title: '平方差与完全平方公式', status: 'mastered', mastery: 86, key_points: ['平方差公式：(a+b)(a−b)=a²−b²', '完全平方公式：(a±b)²=a²±2ab+b²'], formulas: ['(a\\pm b)^2 = a^2 \\pm 2ab + b^2'] },
          { key: '14.3', code: '14.3', title: '提公因式法与公式法因式分解', status: 'mastered', mastery: 84, key_points: ['一提二套三检查：分解到每个因式不能再分解为止'], formulas: ['ma+mb+mc=m(a+b+c)'] },
        ] },
        { macro_id: 'mn_lin_eq', title: '一次方程与不等式', short_title: '一次方程·不等式', domain: '数与代数', lane: 0, stage: 1, pos: [265, 225], status: 'mastered', mastery: 90, lit_count: 11, total_count: 11, today: false, summary: '一次方程、二元一次方程组与不等式组。', children: [
          { key: '3.2', code: '3.2', title: '一元一次方程解法与应用', status: 'mastered', mastery: 91, key_points: ['去分母勿漏乘常数项，移项要变号'], formulas: [] },
          { key: '8.2', code: '8.2', title: '消元——解二元一次方程组', status: 'mastered', mastery: 89, key_points: ['代入消元法与加减消元法化二元为一元'], formulas: [] },
          { key: '9.1', code: '9.1', title: '不等式的性质与解集', status: 'mastered', mastery: 88, key_points: ['两边同乘除负数时，不等号方向必须改变'], formulas: [] },
        ] },
        { macro_id: 'mn_frac_rad', title: '分式与二次根式', short_title: '分式·二次根式', domain: '数与代数', lane: 0, stage: 2, pos: [445, 90], status: 'mastered', mastery: 88, lit_count: 6, total_count: 6, today: false, summary: '分式方程验根与二次根式化简。', children: [
          { key: '15.3', code: '15.3', title: '分式方程与增根检验', status: 'mastered', mastery: 86, key_points: ['去分母化整式方程后必须检验最简公分母是否为 0'], formulas: [] },
          { key: '16.1', code: '16.1', title: '二次根式的性质与化简', status: 'mastered', mastery: 90, key_points: ['被开方数非负 a≥0，最简二次根式分母不含根号'], formulas: ['\\sqrt{a^2}=|a|'] },
        ] },
        { macro_id: 'mn_coord_lin', title: '坐标系与一次函数', short_title: '坐标系·一次函数', domain: '数与代数', lane: 0, stage: 2, pos: [460, 235], status: 'mastered', mastery: 92, lit_count: 5, total_count: 5, today: false, summary: '平面直角坐标系与一次函数图象性质。', children: [
          { key: '19.2', code: '19.2', title: '一次函数 y=kx+b 图象与性质', status: 'mastered', mastery: 90, key_points: ['k>0 随 x 增大而增大；k<0 随 x 增大而减小', '与 x 轴交点即方程 kx+b=0 的解'], formulas: ['y = kx + b\\;(k\\neq 0)'] },
        ] },
        { macro_id: 'mn_quad_eq', title: '一元二次方程', short_title: '一元二次方程', domain: '数与代数', lane: 0, stage: 3, pos: [645, 115], status: 'learning', mastery: 74, lit_count: 4, total_count: 6, today: true, summary: '配方法、公式法、因式分解法与韦达定理。', children: [
          { key: '21.1', code: '21.1', title: '一元二次方程的定义与根', status: 'mastered', mastery: 86, key_points: ['一般式 ax²+bx+c=0（必须满足 a≠0）', '满足 a+b+c=0 时必有根 x=1；满足 a−b+c=0 时必有根 x=−1'], formulas: ['ax^2 + bx + c = 0\\;(a\\neq 0)'] },
          { key: '21.2.1', code: '21.2.1', title: '直接开平方法与配方法', status: 'mastered', mastery: 80, key_points: ['x²=p (p>0) 开平方得 x=±√p 两个互为相反数的根，切勿漏掉负根', '二次项系数化 1 后两边同加一次项系数一半的平方'], formulas: ['(x+m)^2 = n\\;(n\\ge 0) \\Rightarrow x = -m \\pm \\sqrt{n}'] },
          { key: '21.2.2', code: '21.2.2', title: '根的判别式与公式法', status: 'mastered', mastery: 74, key_points: ['Δ=b²−4ac>0 两不等实根；Δ=0 两相等实根；Δ<0 无实数根'], formulas: ['\\Delta = b^2 - 4ac,\\quad x = \\frac{-b \\pm \\sqrt{b^2-4ac}}{2a}'] },
          { key: '21.2.3', code: '21.2.3', title: '因式分解法', status: 'learning', mastery: 68, today: true, key_points: ['移项使右边为 0，提公因式或十字相乘化为 A·B=0 降次求解', '易错警示：严禁在方程两边同除以含未知数的因式，防止丢根'], formulas: ['A\\cdot B = 0 \\iff A=0\\;\\text{或}\\;B=0'] },
          { key: '21.2.4', code: '21.2.4', title: '根与系数的关系（韦达定理）', status: 'next', mastery: 25, key_points: ['x₁+x₂=−b/a，x₁x₂=c/a，前提 Δ≥0'], formulas: ['x_1 + x_2 = -\\frac{b}{a},\\quad x_1 x_2 = \\frac{c}{a}'] },
          { key: '21.3', code: '21.3', title: '实际问题与一元二次方程', status: 'next', mastery: 0, key_points: ['传播问题 (1+x)²=N、增长率与面积建模，解后检验实际意义'], formulas: ['1 + x + x(1+x) = (1+x)^2'] },
        ] },
        { macro_id: 'mn_inv_fn', title: '反比例函数', short_title: '反比例函数', domain: '数与代数', lane: 0, stage: 4, pos: [665, 255], status: 'locked', mastery: 0, lit_count: 0, total_count: 2, today: false, summary: '双曲线性质与 k 的几何意义。', children: [
          { key: '26.1', code: '26.1', title: '反比例函数的图象与性质', status: 'locked', mastery: 0, key_points: ['在每个象限内分析增减性，过双曲线一点作坐标轴垂线矩形面积为 |k|'], formulas: ['y = \\frac{k}{x}\\;(k\\neq 0)'] },
        ] },
        { macro_id: 'mn_quad_fn', title: '二次函数', short_title: '二次函数', domain: '数与代数', lane: 0, stage: 5, pos: [875, 165], status: 'locked', mastery: 0, lit_count: 0, total_count: 3, today: false, summary: '抛物线顶点式、最值与代几综合。', children: [
          { key: '22.1', code: '22.1', title: '二次函数的图象与性质', status: 'locked', mastery: 0, key_points: ['顶点式 y=a(x−h)²+k 顶点为 (h,k)，对称轴 x=h'], formulas: ['y = a(x-h)^2 + k'] },
          { key: '22.2', code: '22.2', title: '二次函数与一元二次方程', status: 'locked', mastery: 0, key_points: ['抛物线与 x 轴交点横坐标即 ax²+bx+c=0 的实根'], formulas: [] },
        ] },
        { macro_id: 'mn_geo_base', title: '相交平行与三角形', short_title: '平行线·三角形', domain: '图形与几何', lane: 1, stage: 0, pos: [140, 395], status: 'mastered', mastery: 85, lit_count: 11, total_count: 11, today: false, summary: '平行线判定性质与三角形内外角。', children: [
          { key: '11.2', code: '11.2', title: '与三角形有关的角', status: 'mastered', mastery: 88, key_points: ['三角形内角和 180°，外角等于不相邻两内角之和'], formulas: ['\\angle A+\\angle B+\\angle C=180^\\circ'] },
        ] },
        { macro_id: 'mn_cong_sym', title: '全等三角形与轴对称', short_title: '全等·轴对称', domain: '图形与几何', lane: 1, stage: 1, pos: [345, 395], status: 'mastered', mastery: 84, lit_count: 7, total_count: 7, today: false, summary: '全等五大判定定理与等腰三角形。', children: [
          { key: '12.2', code: '12.2', title: '三角形全等的判定', status: 'mastered', mastery: 84, key_points: ['SSS、SAS、ASA、AAS、HL；注意 SSA 不能判全等'], formulas: ['\\triangle ABC \\cong \\triangle DEF'] },
        ] },
        { macro_id: 'mn_pyth_quad', title: '勾股定理与平行四边形', short_title: '勾股·四边形', domain: '图形与几何', lane: 1, stage: 2, pos: [545, 395], status: 'mastered', mastery: 83, lit_count: 4, total_count: 4, today: false, summary: '勾股定理与矩形菱形正方形。', children: [
          { key: '17.1', code: '17.1', title: '勾股定理与折叠求边', status: 'mastered', mastery: 83, key_points: ['直角三角形两直角边平方和等于斜边平方 a²+b²=c²'], formulas: ['a^2 + b^2 = c^2'] },
        ] },
        { macro_id: 'mn_rot_circle', title: '旋转与圆', short_title: '旋转·圆', domain: '图形与几何', lane: 1, stage: 4, pos: [735, 395], status: 'locked', mastery: 0, lit_count: 0, total_count: 7, today: false, summary: '旋转变换、垂径定理、圆周角与切线。', children: [
          { key: '24.1', code: '24.1', title: '圆的有关性质（垂径·圆周角）', status: 'locked', mastery: 0, key_points: ['垂径定理构造直角三角形，直径所对圆周角为 90°'], formulas: [] },
        ] },
        { macro_id: 'mn_sim_trig', title: '相似、三角函数与视图', short_title: '相似·三角函数', domain: '图形与几何', lane: 1, stage: 5, pos: [905, 385], status: 'locked', mastery: 0, lit_count: 0, total_count: 8, today: false, summary: '相似比例模型与锐角三角函数。', children: [
          { key: '27.2', code: '27.2', title: '相似三角形的判定与性质', status: 'locked', mastery: 0, key_points: ['面积比等于相似比的平方'], formulas: [] },
        ] },
        { macro_id: 'mn_stat_prob', title: '统计分析与概率', short_title: '统计·概率', domain: '统计与概率', lane: 2, stage: 3, pos: [545, 540], status: 'mastered', mastery: 91, lit_count: 6, total_count: 9, today: false, summary: '中位数众数方差与树状图概率。', children: [
          { key: '20.1', code: '20.1', title: '数据的集中趋势（平均数·中位数·众数）', status: 'mastered', mastery: 92, key_points: ['求中位数先排序；比较个人排名是否过半看中位数'], formulas: [] },
          { key: '25.1', code: '25.1', title: '随机事件与古典概型概率', status: 'locked', mastery: 0, key_points: ['列表法或树状图列举等可能结果'], formulas: ['P(A)=\\frac{m}{n}'] },
        ] },
      ],
      edges: [
        { from: 'mn_num', to: 'mn_alg', rel: '字母代数化' },
        { from: 'mn_num', to: 'mn_lin_eq', rel: '等式运算' },
        { from: 'mn_num', to: 'mn_coord_lin', rel: '数轴到平面' },
        { from: 'mn_num', to: 'mn_stat_prob', rel: '数据度量' },
        { from: 'mn_alg', to: 'mn_frac_rad', rel: '分式根式扩充' },
        { from: 'mn_alg', to: 'mn_quad_eq', rel: '因式分解降次' },
        { from: 'mn_lin_eq', to: 'mn_coord_lin', rel: '一次函数对应' },
        { from: 'mn_lin_eq', to: 'mn_quad_eq', rel: '一次升二次' },
        { from: 'mn_frac_rad', to: 'mn_quad_eq', rel: '配方开方' },
        { from: 'mn_frac_rad', to: 'mn_inv_fn', rel: '分式函数化' },
        { from: 'mn_frac_rad', to: 'mn_pyth_quad', rel: '根式边长' },
        { from: 'mn_coord_lin', to: 'mn_inv_fn', rel: '函数图象' },
        { from: 'mn_coord_lin', to: 'mn_quad_fn', rel: '一次升二次函数' },
        { from: 'mn_quad_eq', to: 'mn_quad_fn', rel: '零点与抛物线' },
        { from: 'mn_quad_eq', to: 'mn_rot_circle', rel: '弦切方程' },
        { from: 'mn_inv_fn', to: 'mn_quad_fn', rel: '函数综合' },
        { from: 'mn_geo_base', to: 'mn_cong_sym', rel: '倒角到全等' },
        { from: 'mn_cong_sym', to: 'mn_pyth_quad', rel: '特殊四边形证明' },
        { from: 'mn_cong_sym', to: 'mn_rot_circle', rel: '旋转全等模型' },
        { from: 'mn_pyth_quad', to: 'mn_coord_lin', rel: '两点距离' },
        { from: 'mn_pyth_quad', to: 'mn_rot_circle', rel: '垂径勾股' },
        { from: 'mn_pyth_quad', to: 'mn_sim_trig', rel: '直角边角比' },
        { from: 'mn_rot_circle', to: 'mn_sim_trig', rel: '圆中相似' },
        { from: 'mn_quad_fn', to: 'mn_sim_trig', rel: '代几压轴' },
      ],
    },
  },
  en: {
    subject: 'en',
    title: '初中英语',
    publisher: '人教版 Go for it! · 七年级上册 — 九年级全一册',
    current: {
      book_id: 'en_9',
      book_title: '九年级全一册',
      unit_id: 'en_9_u5',
      unit_code: 'Unit 5',
      unit_title: 'What are the shirts made of?',
      grammar_focus: '一般现在时的被动语态',
      unit_mastery: 76,
      today_focus: 'be made of / from / in 辨析 · 一般现在时被动语态 am/is/are + done',
    },
    stats: { lit_nodes: 45, total_nodes: 58, progress_pct: 80, vocab_learned: 1240, vocab_total: 1600, books_count: 5 },
    books: [],
    edges: [],
    macro_graph: {
      lanes: [
        { lane: 0, title: '词法与时态根基', sub: '词性构词 → 八大核心时态 → 比较等级' },
        { lane: 1, title: '谓语与非谓语进阶', sub: '情态动词推测 → 被动语态体系 → 非谓语动词' },
        { lane: 2, title: '复合从句与特殊句式', sub: '特殊句式 → 状语从句 → 宾语从句 → 定语从句' },
      ],
      current_macro_id: 'gc_passive',
      nodes: [
        { macro_id: 'gc_morphology', title: '词法与构词基础', short_title: '词法·构词', domain: '词法与时态根基', lane: 0, stage: 0, pos: [110, 175], status: 'mastered', mastery: 88, lit_count: 10, total_count: 12, today: false, summary: '名词、代词、冠词与方位介词。', children: [
          { key: 'en_8a_u1', code: '八上 Unit 1', title: '复合不定代词用法', status: 'mastered', mastery: 88, key_points: ['形容词修饰 something/anything 必须后置'] },
        ] },
        { macro_id: 'gc_tenses', title: '动词八大核心时态', short_title: '八大核心时态', domain: '词法与时态根基', lane: 0, stage: 1, pos: [320, 125], status: 'mastered', mastery: 84, lit_count: 11, total_count: 14, today: false, summary: '一般、进行、完成时态时间标志与动词变形。', children: [
          { key: 'en_7a_u5', code: '七上 Unit 5', title: '实义动词一般现在时与助动词 do/does', status: 'mastered', mastery: 89, key_points: ['第三人称单数谓语加 -s/-es，疑问否定借助 does 还原动词原形'] },
          { key: 'en_7b_u6', code: '七下 Unit 6', title: '现在进行时 am/is/are + V-ing', status: 'mastered', mastery: 87, key_points: ['表示此刻正在进行的动作，注意重读闭音节双写尾字母加 -ing'] },
          { key: 'en_8b_u8', code: '八下 Unit 8', title: '现在完成时 have/has done', status: 'mastered', mastery: 85, key_points: ['短暂性动词转换成延续性状态才能接 for + 时间段'] },
          { key: 'en_9_u4', code: '九全 Unit 4', title: 'used to 过去习惯对比', status: 'mastered', mastery: 82, key_points: ['used to do 过去常常 vs be used to doing 习惯于做'] },
          { key: 'en_9_u12', code: '九全 Unit 12', title: '过去完成时 had + 过去分词', status: 'locked', mastery: 0, key_points: ['表示在过去某一时间或动作之前已经完成的动作（过去的过去）'] },
        ] },
        { macro_id: 'gc_comparison', title: '形容词副词比较等级', short_title: '比较级·最高级', domain: '词法与时态根基', lane: 0, stage: 2, pos: [330, 265], status: 'mastered', mastery: 87, lit_count: 4, total_count: 4, today: false, summary: '原级、比较级与最高级句式。', children: [
          { key: 'en_8a_u4', code: '八上 Unit 4', title: '最高级与比较级结构', status: 'mastered', mastery: 87, key_points: ['one of the + 形容词最高级 + 可数名词复数'] },
        ] },
        { macro_id: 'gc_modals', title: '情态动词与推测', short_title: '情态动词·推测', domain: '谓语与非谓语进阶', lane: 1, stage: 1, pos: [290, 415], status: 'next', mastery: 79, lit_count: 5, total_count: 8, today: false, summary: 'can/must/should 及推测用法。', children: [
          { key: 'en_9_u7', code: '九全 Unit 7', title: '含情态动词的被动语态', status: 'next', mastery: 20, key_points: ['should / must + be + 过去分词（done）'] },
        ] },
        { macro_id: 'gc_non_finite', title: '非谓语动词', short_title: '非谓语动词', domain: '谓语与非谓语进阶', lane: 1, stage: 2, pos: [525, 375], status: 'mastered', mastery: 83, lit_count: 3, total_count: 6, today: false, summary: 'to do 不定式与 V-ing 动名词搭配。', children: [
          { key: 'en_9_u1', code: '九全 Unit 1', title: 'by + V-ing 表达方式方法', status: 'mastered', mastery: 86, key_points: ['介词 by 后接动名词 doing 表通过某种方式'] },
        ] },
        { macro_id: 'gc_passive', title: '被动语态体系', short_title: '被动语态体系', domain: '谓语与非谓语进阶', lane: 1, stage: 3, pos: [565, 165], status: 'learning', mastery: 76, lit_count: 1, total_count: 6, today: true, summary: '各时态与情态动词的 be + done 被动结构。', children: [
          { key: 'en_9_u5', code: '九全 Unit 5', title: '一般现在时的被动语态', status: 'learning', mastery: 76, today: true, key_points: ['结构：am / is / are + 过去分词', 'be made of（看得出原料）/ made from（看不出）/ made in（产地）'], key_vocab: ['glass n. 玻璃', 'cotton n. 棉', 'silver n. 银', 'produce v. 生产'] },
          { key: 'en_9_u6', code: '九全 Unit 6', title: '一般过去时的被动语态', status: 'next', mastery: 20, key_points: ['结构：was / were + 过去分词（如 was invented in/by）'] },
        ] },
        { macro_id: 'gc_special_sentences', title: '感叹句与特殊句式', short_title: '感叹·特殊句式', domain: '复合从句与特殊句式', lane: 2, stage: 2, pos: [510, 520], status: 'mastered', mastery: 84, lit_count: 4, total_count: 6, today: false, summary: 'There be、祈使句与感叹句。', children: [
          { key: 'en_7b_u8', code: '七下 Unit 8', title: 'There be 存现句就近原则', status: 'mastered', mastery: 88, key_points: ['There be 谓语单复数与紧邻的第一个主语一致'] },
        ] },
        { macro_id: 'gc_adverbial_clause', title: '状语从句（含主将从现）', short_title: '状语从句', domain: '复合从句与特殊句式', lane: 2, stage: 3, pos: [745, 325], status: 'mastered', mastery: 82, lit_count: 6, total_count: 7, today: false, summary: '条件、时间、原因与让步状语从句。', children: [
          { key: 'en_8a_u10', code: '八上 Unit 10', title: 'if 条件状语从句（主将从现）', status: 'mastered', mastery: 85, key_points: ['主句 will do，if 条件从句用一般现在时表将来'] },
        ] },
        { macro_id: 'gc_object_clause', title: '宾语从句', short_title: '宾语从句', domain: '复合从句与特殊句式', lane: 2, stage: 4, pos: [825, 160], status: 'mastered', mastery: 83, lit_count: 2, total_count: 3, today: false, summary: '引导词、陈述语序与时态呼应。', children: [
          { key: 'en_9_u2', code: '九全 Unit 2', title: 'that/if/whether 宾语从句', status: 'mastered', mastery: 84, key_points: ['宾语从句一律用陈述语序（连接词 + 主语 + 谓语）'] },
          { key: 'en_9_u3', code: '九全 Unit 3', title: 'wh- 宾语从句与礼貌问路', status: 'mastered', mastery: 82, key_points: ['Could you please tell me where ... is? 委婉语气非过去时'] },
        ] },
        { macro_id: 'gc_attributive_clause', title: '定语从句', short_title: '定语从句', domain: '复合从句与特殊句式', lane: 2, stage: 5, pos: [900, 445], status: 'locked', mastery: 0, lit_count: 0, total_count: 2, today: false, summary: 'who/which/that 关系代词定语从句。', children: [
          { key: 'en_9_u9', code: '九全 Unit 9', title: 'that/who/which 定语从句', status: 'locked', mastery: 0, key_points: ['先行词指人用 who/that，指物用 which/that'] },
        ] },
      ],
      edges: [
        { from: 'gc_morphology', to: 'gc_tenses', rel: '主谓一致' },
        { from: 'gc_morphology', to: 'gc_comparison', rel: '形副延伸' },
        { from: 'gc_morphology', to: 'gc_modals', rel: '助动词基础' },
        { from: 'gc_morphology', to: 'gc_special_sentences', rel: '基础句型' },
        { from: 'gc_tenses', to: 'gc_passive', rel: '时态+be done' },
        { from: 'gc_tenses', to: 'gc_non_finite', rel: '谓语非谓语区分' },
        { from: 'gc_tenses', to: 'gc_adverbial_clause', rel: '主将从现' },
        { from: 'gc_tenses', to: 'gc_object_clause', rel: '时态呼应' },
        { from: 'gc_modals', to: 'gc_passive', rel: '情态动词被动' },
        { from: 'gc_modals', to: 'gc_object_clause', rel: '委婉请求' },
        { from: 'gc_comparison', to: 'gc_adverbial_clause', rel: 'the+比较级' },
        { from: 'gc_non_finite', to: 'gc_object_clause', rel: '疑问词+to do' },
        { from: 'gc_non_finite', to: 'gc_attributive_clause', rel: '分词与定从' },
        { from: 'gc_special_sentences', to: 'gc_object_clause', rel: '感叹与宾从' },
        { from: 'gc_adverbial_clause', to: 'gc_object_clause', rel: 'if双重用法' },
        { from: 'gc_passive', to: 'gc_attributive_clause', rel: '被动后置修饰' },
      ],
    },
  },
};

const TERM_OPTIONS = [
  { id: '7a', label: '七年级上册', grade: '七年级', mathBookId: 'math_7a', enBookId: 'en_7a', mathMacro: 'mn_lin_eq', mathKey: '3.2', mathTitle: '七年级上册 · 第三章 一元一次方程', mathSectionTitle: '一元一次方程解法与应用', enMacro: 'gc_tenses', enKey: 'en_7a_u5', enBookTitle: '七年级上册', enUnitCode: 'Unit 5', progressRank: 0 },
  { id: '7b', label: '七年级下册', grade: '七年级', mathBookId: 'math_7b', enBookId: 'en_7b', mathMacro: 'mn_lin_eq', mathKey: '8.2', mathTitle: '七年级下册 · 第八章 二元一次方程组', mathSectionTitle: '消元——解二元一次方程组', enMacro: 'gc_tenses', enKey: 'en_7b_u6', enBookTitle: '七年级下册', enUnitCode: 'Unit 6', progressRank: 1 },
  { id: '8a', label: '八年级上册', grade: '八年级', mathBookId: 'math_8a', enBookId: 'en_8a', mathMacro: 'mn_alg', mathKey: '14.3', mathTitle: '八年级上册 · 第十四章 整式的乘法与因式分解', mathSectionTitle: '提公因式法与公式法因式分解', enMacro: 'gc_adverbial_clause', enKey: 'en_8a_u10', enBookTitle: '八年级上册', enUnitCode: 'Unit 10', progressRank: 2 },
  { id: '8b', label: '八年级下册', grade: '八年级', mathBookId: 'math_8b', enBookId: 'en_8b', mathMacro: 'mn_coord_lin', mathKey: '19.2', mathTitle: '八年级下册 · 第十九章 一次函数', mathSectionTitle: '一次函数 y=kx+b 图象与性质', enMacro: 'gc_tenses', enKey: 'en_8b_u8', enBookTitle: '八年级下册', enUnitCode: 'Unit 8', progressRank: 3 },
  { id: '9a', label: '九年级上册', grade: '九年级', mathBookId: 'math_9a', enBookId: 'en_9', mathMacro: 'mn_quad_eq', mathKey: '21.2.3', mathTitle: '九年级上册 · 第二十一章 一元二次方程', mathSectionTitle: '因式分解法', enMacro: 'gc_passive', enKey: 'en_9_u5', enBookTitle: '九年级上册', enUnitCode: 'Unit 5', progressRank: 4 },
  { id: '9b', label: '九年级下册', grade: '九年级', mathBookId: 'math_9b', enBookId: 'en_9', mathMacro: 'mn_sim_trig', mathKey: '27.2', mathTitle: '九年级下册 · 第二十七章 相似', mathSectionTitle: '相似三角形的判定与性质', enMacro: 'gc_tenses', enKey: 'en_9_u12', enBookTitle: '九年级下册', enUnitCode: 'Unit 12', progressRank: 5 },
];
const VALID_TERMS = new Set(TERM_OPTIONS.map((t) => t.id));

function buildFallbackGraphForTerm(subject, termId) {
  const base = JSON.parse(JSON.stringify(FALLBACK_GRAPHS[subject] || FALLBACK_GRAPHS.math));
  const spec = TERM_OPTIONS.find((t) => t.id === termId) || TERM_OPTIONS[4];
  base.term = spec.id;
  base.term_label = spec.label;
  if (subject === 'math') {
    base.current.term = spec.id;
    base.current.term_label = spec.label;
    base.current.book_id = spec.mathBookId;
    base.current.book_title = spec.label;
    base.current.section_code = spec.mathKey;
    base.current.section_title = spec.mathSectionTitle;
    base.macro_graph.current_macro_id = spec.mathMacro;
  } else {
    base.current.term = spec.id;
    base.current.term_label = spec.label;
    base.current.book_id = spec.enBookId;
    base.current.book_title = spec.enBookTitle;
    base.current.display_book_title = spec.enBookTitle;
    base.current.unit_id = spec.enKey;
    base.current.unit_code = spec.enUnitCode;
    base.macro_graph.current_macro_id = spec.enMacro;
  }
  const targetMacro = subject === 'math' ? spec.mathMacro : spec.enMacro;
  const targetKey = subject === 'math' ? spec.mathKey : spec.enKey;
  const maxStage = spec.progressRank;
  for (const mn of base.macro_graph.nodes || []) {
    if (mn.macro_id === targetMacro) {
      mn.status = 'learning';
      mn.today = true;
      if (!mn.mastery) mn.mastery = 72;
      if (!mn.lit_count) mn.lit_count = Math.max(1, Math.ceil((mn.total_count || 2) / 2));
    } else if (mn.stage < maxStage) {
      mn.status = 'mastered';
      mn.today = false;
      if (!mn.mastery) mn.mastery = 85;
      mn.lit_count = mn.total_count;
    } else if (mn.stage === maxStage) {
      mn.status = 'next';
      mn.today = false;
      if (!mn.mastery) mn.mastery = 35;
    } else {
      mn.status = 'locked';
      mn.today = false;
      mn.mastery = 0;
      mn.lit_count = 0;
    }
    for (const ch of mn.children || []) {
      if (ch.key === targetKey) {
        ch.status = 'learning';
        ch.today = true;
        if (!ch.mastery) ch.mastery = 72;
      } else if (mn.status === 'mastered') {
        ch.status = 'mastered';
        ch.today = false;
        if (!ch.mastery) ch.mastery = 86;
      } else if (mn.status === 'locked') {
        ch.status = 'locked';
        ch.today = false;
        ch.mastery = 0;
      }
    }
  }
  return base;
}

function greetingByHour(h) {
  if (h < 6) return '夜深了';
  if (h < 11) return '早上好';
  if (h < 14) return '中午好';
  if (h < 18) return '下午好';
  return '晚上好';
}

function formatNum(n) {
  return Number(n || 0).toLocaleString('en-US');
}

export function renderCompanionDom(comp = S.d.companion, opts = {}) {
  const nowSec = (opts.nowMs ?? Date.now()) / 1000;
  const fallbackElapsedSec = Math.max(0, Math.floor(nowSec - (S.d.study_started_at || nowSec)));
  const view = formatCompanionView(comp, { mock: opts.mock ?? S.mock, fallbackElapsedSec });

  const root = $('#railCompanion');
  if (root) root.dataset.companionStatus = view.status;

  const dot = $('#railPostureDot');
  if (dot) dot.className = `posture-dot ${view.dotTone}`;

  const label = $('#railLampStatus');
  if (label) label.textContent = view.statusLabel;

  const seatClock = $('#railSeatClock');
  if (seatClock) seatClock.textContent = view.seatedClock;

  const studyMin = $('#studyMin');
  if (studyMin) studyMin.textContent = String(view.focusedMinutes);

  const voiceBtn = $('#companionVoiceBtn');
  if (voiceBtn) {
    voiceBtn.textContent = view.voiceEnabled ? '语音开' : '静音';
    voiceBtn.classList.toggle('muted', !view.voiceEnabled);
    voiceBtn.setAttribute('aria-pressed', String(view.voiceEnabled));
  }

  const toggleBtn = $('#companionToggleBtn');
  if (toggleBtn) {
    toggleBtn.textContent = view.enabled ? '暂停' : '恢复';
    toggleBtn.classList.toggle('paused', !view.enabled);
    toggleBtn.setAttribute('aria-pressed', String(!view.enabled));
  }

  const hasRecognized = Object.keys(S.d.questions || {}).length > 0 || Object.keys(S.d.captures || {}).length > 0;
  const clearBtns = $$('[data-clear-questions]');
  if (clearBtns.length) {
    clearBtns.forEach((btn) => { btn.disabled = !hasRecognized; });
  } else {
    const clearBtn = $('#clearQuestionsBtn');
    if (clearBtn) clearBtn.disabled = !hasRecognized;
  }

  const banner = $('#railPhoneBanner');
  if (banner) {
    banner.hidden = !view.alertActive;
    banner.textContent = view.bannerText;
  }

  const tags = $('#railPostureTags');
  if (tags) {
    tags.innerHTML = view.chips
      .map((ch) => `<span class="posture-chip ${esc(ch.cls)}">${esc(ch.text)}</span>`)
      .join('');
  }
  return view;
}

export function createHomeAndGraph(app) {
  const savedTerm = store.get('aixb-kg-term');
  const state = {
    route: 'overview', // overview | math | en | workbench | vocab | notes | mistakes
    wbTab: 'hw',
    overview: null,
    graphs: { math: null, en: null },
    kgSubj: 'math',
    kgMode: 'map', // map | syllabus
    kgStyle: 'radial',
    kgTerm: VALID_TERMS.has(savedTerm) ? savedTerm : '9a',
    kgQuery: '',
    expandedMacroId: null, // 大节点展开状态（点击大节点展开下辖小节）
    selectedNodeKey: null, // 选中的具体小节
    inspectorOpen: false,  // 右侧三级详情抽屉按需渐进打开
    returnQuestion: null,  // { uid, no } 从作业错题跳入图谱时支持一键返回
    netTransform: { x: 0, y: 0, scale: 1 },
    pillDismissed: false,
  };

  const shell = $('#shell');
  const viewOverview = $('#viewOverview');
  const viewGraph = $('#viewGraph');
  const viewFeature = $('#viewFeature');
  const viewWorkbench = $('#app');
  const kgCanvas = $('#kgCanvas');
  const kgCanvasWrap = $('#kgCanvasWrap');
  const kgInspector = $('#kgInspector');
  const kgWorkspace = $('#kgWorkspace');

  /* ---------- 数据拉取（含离线兜底） ---------- */
  async function loadOverview() {
    if (typeof fetch !== 'function') return;
    try {
      const r = await fetch(`api/knowledge/overview?term=${encodeURIComponent(state.kgTerm)}`);
      if (r.ok) {
        state.overview = await r.json();
        renderOverview();
        renderRailStats();
      }
    } catch {
      /* 离线或纯静态模式使用默认降级 */
    }
  }

  async function ensureGraph(subject, force = false) {
    if (state.graphs[subject] && state.graphs[subject].term === state.kgTerm && !force) {
      return state.graphs[subject];
    }
    if (typeof fetch === 'function') {
      try {
        const r = await fetch(`api/knowledge/graph/${encodeURIComponent(subject)}?term=${encodeURIComponent(state.kgTerm)}`);
        if (r.ok) {
          state.graphs[subject] = await r.json();
          return state.graphs[subject];
        }
      } catch {
        /* ignore */
      }
    }
    if (!state.graphs[subject] || state.graphs[subject].term !== state.kgTerm || force) {
      state.graphs[subject] = buildFallbackGraphForTerm(subject, state.kgTerm);
    }
    return state.graphs[subject];
  }

  /* ---------- 路由切换 ---------- */
  const railEl = $('#rail');
  const routeAnimTimers = new WeakMap();
  function playRouteAnim(el, cls) {
    if (!el || !cls) return;
    const prevTimer = routeAnimTimers.get(el);
    if (prevTimer) clearTimeout(prevTimer);
    el.classList.remove('route-enter-forward', 'route-enter-back', 'route-rail-in');
    void el.offsetWidth;
    el.classList.add(cls);
    const cleanup = () => {
      el.classList.remove(cls);
      const t = routeAnimTimers.get(el);
      if (t) {
        clearTimeout(t);
        routeAnimTimers.delete(el);
      }
    };
    el.addEventListener?.('animationend', cleanup, { once: true });
    routeAnimTimers.set(el, setTimeout(cleanup, 260));
  }

  let hasNavigated = false;
  async function navigate(route, opts = {}) {
    const prevRoute = state.route;
    if (route === 'math' || route === 'en') {
      state.kgSubj = route;
      state.route = route;
    } else {
      state.route = route;
    }
    if (opts.wbTab) state.wbTab = opts.wbTab;
    if (opts.term && VALID_TERMS.has(opts.term)) {
      state.kgTerm = opts.term;
      store.set('aixb-kg-term', opts.term);
    }
    if (opts.style && ['net', 'lane', 'radial'].includes(opts.style)) {
      state.kgStyle = opts.style;
      state.kgMode = 'map';
      store.set('aixb-kg-style', opts.style);
    }

    shell.dataset.route = state.route;
    viewOverview.hidden = state.route !== 'overview';
    viewGraph.hidden = !(state.route === 'math' || state.route === 'en');
    viewFeature.hidden = !(state.route === 'vocab' || state.route === 'notes' || state.route === 'mistakes');
    viewWorkbench.hidden = state.route !== 'workbench';

    if (hasNavigated && state.route !== prevRoute) {
      const activeView = state.route === 'overview'
        ? viewOverview
        : (state.route === 'math' || state.route === 'en')
          ? viewGraph
          : state.route === 'workbench'
            ? viewWorkbench
            : viewFeature;
      if (state.route === 'overview') {
        playRouteAnim(activeView, 'route-enter-back');
        playRouteAnim(railEl, 'route-rail-in');
      } else {
        playRouteAnim(activeView, 'route-enter-forward');
      }
    }
    hasNavigated = true;

    $$('[data-route-go]').forEach((btn) => {
      const target = btn.dataset.routeGo;
      const tab = btn.dataset.wbTab;
      let active = false;
      if (target === 'overview') active = state.route === 'overview' || state.route === 'math' || state.route === 'en';
      else if (target === 'workbench') active = state.route === 'workbench' && (!tab || tab === state.wbTab);
      else active = state.route === target;
      if (btn.classList.contains('overview-nav') || btn.classList.contains('fn-card')) {
        btn.setAttribute('aria-current', active ? 'page' : 'false');
      }
    });

    app.onRouteChange?.(state.route, state.wbTab);

    if (state.route === 'overview') {
      state.returnQuestion = null;
      loadOverview();
      renderOverview();
    } else if (state.route === 'math' || state.route === 'en') {
      if (opts.fromQuestionUid) {
        state.returnQuestion = { uid: opts.fromQuestionUid, no: opts.fromQuestionNo || '' };
      } else if (prevRoute !== 'math' && prevRoute !== 'en') {
        state.returnQuestion = null;
      }
      state.netTransform = { x: 0, y: 0, scale: 1 };
      await ensureGraph(state.kgSubj, opts.refresh);
      const g = state.graphs[state.kgSubj];
      const mg = g?.macro_graph;
      if (opts.macroId) {
        state.expandedMacroId = opts.macroId;
      } else if (opts.nodeKey && mg?.nodes) {
        const owner = mg.nodes.find((m) => (m.child_keys || []).includes(opts.nodeKey) || (m.children || []).some((c) => c.key === opts.nodeKey));
        state.expandedMacroId = owner ? owner.macro_id : (mg.current_macro_id || mg.nodes[0]?.macro_id || null);
      } else if (opts.collapseAll) {
        state.expandedMacroId = null;
      } else {
        // 默认在泳道和脑图中展开今日正在学的大节点；星网拓扑若带 nodeKey 展开对应节点，否则可点选任一大节点展开
        state.expandedMacroId = opts.expandCurrent !== false
          ? (mg?.current_macro_id || mg?.nodes?.[0]?.macro_id || null)
          : null;
      }
      if (g) {
        state.selectedNodeKey = opts.nodeKey || (state.kgSubj === 'math' ? g.current.section_code : g.current.unit_id);
      }
      state.inspectorOpen = Boolean(opts.openInspector || opts.fromQuestionUid);
      renderGraphView(true);
    } else if (state.route === 'vocab' || state.route === 'notes' || state.route === 'mistakes') {
      renderFeatureView();
    }

    if (!opts.fromPop) {
      const hash = state.route === 'overview' ? '#overview'
        : state.route === 'workbench' ? `#workbench/${state.wbTab}`
        : (state.route === 'math' || state.route === 'en') ? `#${state.route}/${state.kgStyle}`
        : `#${state.route}`;
      if (location.hash !== hash) history.replaceState(null, '', hash);
    }
  }

  /* ---------- 左侧边栏与开屏主页渲染 ---------- */
  function updateClockAndGreeting() {
    const now = new Date();
    const m = now.getMonth() + 1;
    const d = now.getDate();
    const wd = WEEKDAYS[now.getDay()];
    const term = state.overview?.student?.term_label || '九年级上学期 · 第 10 周';
    const name = state.overview?.student?.name || '小宇';
    const dateEl = $('#ovDateLine');
    const greetEl = $('#ovGreeting');
    if (dateEl) dateEl.textContent = `${m}月${d}日 ${wd} · ${term}`;
    if (greetEl) greetEl.textContent = `${greetingByHour(now.getHours())}，${name}`;
    renderCompanionDom(S.d.companion, { mock: S.mock, nowMs: now.getTime() });
  }

  async function updateCompanionConfig(patch) {
    const cur = S.d.companion || (S.d.companion = defaultCompanion());
    Object.assign(cur, patch);
    if (patch.enabled === false) {
      cur.status = 'paused';
      cur.status_label = '陪伴监测已暂停';
      cur.phone_present = false;
    } else if (patch.enabled === true && cur.status === 'paused') {
      cur.status = 'studying';
      cur.status_label = '专注学习中';
    }
    renderCompanionDom(cur, { mock: S.mock });
    if (S.mock || typeof fetch !== 'function') return;
    try {
      const r = await fetch('api/companion/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      if (r.ok) {
        const data = await r.json();
        applyServerEvent(S.d, { type: 'companion.state', ...(data.companion || data) });
        renderCompanionDom(S.d.companion, { mock: S.mock });
        return;
      }
    } catch {
      /* ignore */
    }
    const modeMsg = { type: 'session.set_mode' };
    if (typeof patch.enabled === 'boolean') modeMsg.companion_enabled = patch.enabled;
    if (typeof patch.voice_enabled === 'boolean') modeMsg.companion_voice_enabled = patch.voice_enabled;
    app.send?.(modeMsg);
  }

  function setPct(valEl, pct) {
    if (valEl) valEl.textContent = `${Math.round(Math.max(0, Math.min(100, Number(pct) || 0)))}%`;
  }

  function renderRailStats() {
    const caps = capturesInOrder();
    const allQs = Object.values(S.d.questions).filter(scored);
    const wrongQs = allQs.filter((q) => viewStatus(q) === 'wrong');
    const targetPages = state.overview?.tasks?.homework?.target_pages || 4;
    const donePages = caps.length;
    const hwPct = Math.min(100, Math.round((donePages / targetPages) * 100));

    $('#fnHwSub').textContent = donePages ? `今日已批改 ${donePages}/${targetPages} 页` : '放到台灯下自动批改';
    $('#fnHwPill').textContent = `${donePages}/${targetPages}`;
    $('#fnHwBar').style.width = `${hwPct}%`;
    $('#fnHwStat').textContent = `${donePages} / ${targetPages}`;

    const mr = S.d.mistakes_review;
    const hasMr = mr && typeof mr.due_count === 'number';
    const dueTotal = hasMr
      ? mr.due_count
      : (state.overview?.tasks?.mistakes?.due_count ?? wrongQs.length);
    const activeTotal = hasMr
      ? (mr.active_count ?? dueTotal)
      : (state.overview?.tasks?.mistakes?.active_count ?? dueTotal);
    const freshPct = Math.max(
      0,
      Math.min(
        100,
        Math.round(
          hasMr
            ? (mr.freshness_pct ?? 100)
            : (state.overview?.student?.mistake_freshness_pct ?? (wrongQs.length ? Math.max(25, 100 - wrongQs.length * 15) : 100))
        )
      )
    );
    $('#fnMkSub').textContent = dueTotal > 0
      ? `${dueTotal} 题到期复习`
      : activeTotal > 0
        ? `${activeTotal} 题排期巩固中`
        : '暂无待复习错题';
    const mkPill = $('#fnMkPill');
    mkPill.textContent = String(dueTotal);
    $('#fnMkVal')?.classList.toggle('alert', dueTotal > 0);
    const alertDot = $('#railToolsAlertDot');
    if (alertDot) alertDot.hidden = dueTotal <= 0;
    $('#fnMkBar').style.width = `${freshPct}%`;
    $('#fnMkStat').textContent = `保鲜 ${freshPct}%`;

    const latestNote = latestEvaluatedNote();
    const noteScore = latestNote ? latestNote.score : (state.overview?.tasks?.notes?.last_score ?? 73);
    $('#fnNoteBar').style.width = `${Math.max(0, Math.min(100, noteScore))}%`;
    $('#fnNoteStat').textContent = String(noteScore);

    const vocabMistakes = Number(S.d.vocab?.mistakes_count ?? state.overview?.tasks?.vocab?.mistakes_count ?? 0);
    $('#fnVocabSub').textContent = vocabMistakes ? `推荐 12 词 · 错词 ${vocabMistakes}` : '智能推荐 12 词';
    $('#fnVocabStat').textContent = vocabMistakes ? `错词本 ${vocabMistakes} 词` : '推荐 12 词';

    renderCompanionDom(S.d.companion, { mock: S.mock });
  }

  function renderOverview() {
    updateClockAndGreeting();
    renderRailStats();
    const ov = state.overview;
    if (!ov) return;

    $('#railStudentName').textContent = ov.student.name;
    $('#railStudentGrade').textContent = ov.student.grade;
    $('#railStreak').textContent = ov.student.streak_days;
    $('#kpiStreakVal').textContent = ov.student.streak_days;

    setPct($('#kpiLitVal'), ov.student.knowledge_lit_pct);
    setPct($('#kpiFreshVal'), ov.student.mistake_freshness_pct);

    const m = ov.subjects.math;
    if (m) {
      $('#mathPublisher').textContent = m.publisher;
      const mBook = m.current.book_title || '';
      $('#mathCurrentTitle').textContent = mBook ? `${mBook} · ${m.current.chapter_no} ${m.current.chapter_title}` : `${m.current.chapter_no} ${m.current.chapter_title}`;
      $('#mathCurrentSub').textContent = '';
      $('#mathProgBar').style.width = `${m.stats.progress_pct}%`;
      $('#mathProgPct').textContent = `${m.stats.progress_pct}%`;
      $('#mathLitCount').textContent = `${m.stats.lit_nodes} / ${m.stats.total_nodes}`;
    }

    const en = ov.subjects.en;
    if (en) {
      $('#enPublisher').textContent = en.publisher;
      const enBook = en.current.display_book_title || en.current.book_title;
      $('#enCurrentTitle').textContent = `${enBook} · ${en.current.unit_code}`;
      $('#enCurrentSub').textContent = '';
      $('#enProgBar').style.width = `${en.stats.progress_pct}%`;
      $('#enProgPct').textContent = `${en.stats.progress_pct}%`;
      $('#enLitCount').textContent = `${en.stats.lit_nodes} / ${en.stats.total_nodes}`;
    }

    const pill = $('#lampPill');
    if (pill) pill.hidden = true;
  }

  /* ---------- 知识图谱索引构建 ---------- */
  function allNodesMap(g) {
    const map = new Map();
    if (!g) return map;
    if (g.books?.length) {
      if (g.subject === 'math') {
        for (const b of g.books) {
          for (const ch of b.chapters || []) {
            for (const sec of ch.sections || []) {
              map.set(sec.code, { ...sec, key: sec.code, book: b, chapter: ch });
            }
          }
        }
      } else {
        for (const b of g.books) {
          for (const u of b.units || []) {
            map.set(u.unit_id, { ...u, key: u.unit_id, book: b });
          }
        }
      }
    }
    // 同时补充 macro_graph.children 以兼容离线精简图谱
    for (const mn of g.macro_graph?.nodes || []) {
      for (const ch of mn.children || []) {
        if (!map.has(ch.key)) {
          map.set(ch.key, {
            ...ch,
            unit_id: ch.key,
            grammar_focus: ch.title,
            grammar_points: ch.key_points || [],
            book: { title: ch.book_title || mn.title, book_id: 'all' },
            chapter: { no: mn.short_title, title: mn.title, domain: mn.domain },
          });
        }
      }
    }
    return map;
  }

  function macroMatchesQuery(mn, q) {
    if (!q) return true;
    const s = q.toLowerCase();
    if (mn.title.toLowerCase().includes(s) || (mn.summary || '').toLowerCase().includes(s)) return true;
    return (mn.children || []).some((c) =>
      (c.code || '').toLowerCase().includes(s)
      || (c.title || '').toLowerCase().includes(s)
      || (c.key_points || []).some((kp) => kp.toLowerCase().includes(s))
      || (c.key_vocab || []).some((v) => v.toLowerCase().includes(s))
    );
  }

  function renderAnchorAndTabs(g) {
    const isMath = g.subject === 'math';
    const cur = g.current;
    const curKey = isMath ? cur.section_code : cur.unit_id;
    // 册次已在旁边选中，这里只写当前小节
    const curLabel = isMath ? `${cur.section_code} ${cur.section_title}` : cur.unit_code;
    const chip = $('#kgAnchorChip');
    if (chip) {
      chip.innerHTML = `<i class="anc-dot"></i><button type="button" class="anc-jump" data-jump-current="${esc(curKey)}">${esc(curLabel)}</button>`;
    }

    $$('[data-kg-term]').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.kgTerm === state.kgTerm));
    });

    const retBtn = $('#kgReturnHw');
    if (retBtn) {
      if (state.returnQuestion) {
        retBtn.hidden = false;
        retBtn.textContent = `← 回到第 ${state.returnQuestion.no || ''} 题`;
      } else {
        retBtn.hidden = true;
      }
    }
  }

  /* =========================================================================
     样式一（net）：全景星网拓扑 + 点击大节点放射展开小节卫星环
     ========================================================================= */
  function computeSatellites(parentPos, count, stageW = 1020, stageH = 620) {
    const [cx, cy] = parentPos;
    const radius = count <= 4 ? 124 : count <= 8 ? 146 : 168;
    // 避开画布边缘自动选择扇形中心角
    const biasX = cx > stageW * 0.68 ? Math.PI : cx < stageW * 0.32 ? 0 : -Math.PI / 2;
    const spread = count <= 5 ? Math.PI * 1.25 : Math.PI * 1.65;
    const startAng = count >= 8 ? -Math.PI / 2 : biasX - spread / 2;
    const step = count >= 8 ? (Math.PI * 2) / count : count > 1 ? spread / (count - 1) : 0;

    return Array.from({ length: count }, (_, i) => {
      const ang = startAng + step * i;
      const sx = Math.max(76, Math.min(stageW - 76, cx + Math.cos(ang) * radius));
      const sy = Math.max(46, Math.min(stageH - 46, cy + Math.sin(ang) * (radius * 0.84)));
      return [sx, sy];
    });
  }

  function renderStyleNet(g) {
    const mg = g.macro_graph || FALLBACK_GRAPHS[g.subject].macro_graph;
    const nodes = mg.nodes || [];
    const edges = mg.edges || [];
    const nodeById = new Map(nodes.map((n) => [n.macro_id, n]));
    const q = state.kgQuery.trim();
    const expId = state.expandedMacroId;
    const expNode = expId ? nodeById.get(expId) : null;

    const W = 1020, H = 620;

    // 1. 全量网状边（大节点之间的前置/进阶有向曲线）
    const connectedIds = new Set();
    if (expId) connectedIds.add(expId);
    let edgePaths = '';
    for (const e of edges) {
      const n1 = nodeById.get(e.from);
      const n2 = nodeById.get(e.to);
      if (!n1 || !n2) continue;
      const [x1, y1] = n1.pos;
      const [x2, y2] = n2.pos;
      const dx = x2 - x1, dy = y2 - y1;
      const mx = (x1 + x2) / 2 - dy * 0.12;
      const my = (y1 + y2) / 2 + dx * 0.08;
      const isPrereq = expId && e.to === expId;
      const isNext = expId && e.from === expId;
      if (isPrereq) connectedIds.add(e.from);
      if (isNext) connectedIds.add(e.to);
      const bothMastered = n1.status === 'mastered' && (n2.status === 'mastered' || n2.status === 'learning');
      const cls = isPrereq
        ? 'net-edge prereq'
        : isNext
          ? 'net-edge next'
          : expId
            ? 'net-edge muted'
            : bothMastered
              ? 'net-edge lit'
              : 'net-edge';
      const marker = isPrereq ? 'url(#arrGreen)' : isNext ? 'url(#arrGold)' : 'url(#arrInk)';
      edgePaths += `<path class="${cls}" d="M ${x1} ${y1} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${x2} ${y2}" marker-end="${marker}"/>`;
    }

    // 2. 若展开了某个大节点，绘制它到各卫星小节的辐射连线与卫星卡片
    let satLines = '';
    let satCardsHTML = '';
    let inlineKeyPointsHTML = '';
    if (expNode) {
      const children = (expNode.children || []).slice(0, 10);
      const satCoords = computeSatellites(expNode.pos, children.length, W, H);
      const [px, py] = expNode.pos;
      children.forEach((ch, idx) => {
        const [sx, sy] = satCoords[idx];
        const isSel = state.selectedNodeKey === ch.key;
        satLines += `<line class="sat-spoke${isSel ? ' active' : ''}" x1="${px}" y1="${py}" x2="${sx.toFixed(1)}" y2="${sy.toFixed(1)}"/>`;
        satCardsHTML += `<button type="button" class="net-sat-node st-${esc(ch.status)}${isSel ? ' selected' : ''}" data-sat-key="${esc(ch.key)}" style="left:${(sx / W * 100).toFixed(2)}%;top:${(sy / H * 100).toFixed(2)}%">
          <span class="sat-code">${esc(ch.code)}</span>
          <strong class="sat-title">${esc(ch.title)}</strong>
          <span class="sat-pct num">${ch.mastery ? ch.mastery + '%' : STATUS_LABEL[ch.status]}</span>
        </button>`;
      });

      const activeSec = children.find((c) => c.key === state.selectedNodeKey) || children[0];
      if (activeSec) {
        const kps = (activeSec.key_points || []).slice(0, 4);
        inlineKeyPointsHTML = `
          <div class="net-float-card">
            <div class="nfc-head">
              <h4>${esc(activeSec.code)} ${esc(activeSec.title)}</h4>
              <div class="nfc-acts">
                <button type="button" class="mini" data-open-inspector="${esc(activeSec.key)}">详情</button>
                <button type="button" class="mini" data-collapse-macro="1" aria-label="收起">×</button>
              </div>
            </div>
            <ul class="nfc-kps">
              ${kps.map((p) => `<li>${esc(p)}</li>`).join('')}
            </ul>
            <div class="nfc-foot">
              <span class="muted num">${activeSec.mastery}%</span>
              <div class="nfc-btns">
                <button type="button" class="mini" data-route-go="mistakes">错题</button>
                <button type="button" class="mini on" data-route-go="workbench" data-wb-tab="hw">批改作业</button>
              </div>
            </div>
          </div>`;
      }
    }

    // 3. 大节点渲染
    const macroHTML = nodes.map((mn) => {
      const [nx, ny] = mn.pos;
      const hit = macroMatchesQuery(mn, q);
      const isExp = expId === mn.macro_id;
      const isDim = (q && !hit) || (expId && !connectedIds.has(mn.macro_id));
      const r = 21;
      const C = (2 * Math.PI * r).toFixed(1);
      const off = (2 * Math.PI * r * (1 - (mn.mastery || 0) / 100)).toFixed(1);
      return `<button type="button" class="net-macro-node st-${esc(mn.status)}${isExp ? ' expanded' : ''}${isDim ? ' dimmed' : ''}" data-macro-id="${esc(mn.macro_id)}" style="left:${(nx / W * 100).toFixed(2)}%;top:${(ny / H * 100).toFixed(2)}%">
        <span class="nm-ring-wrap">
          <svg class="nm-ring" viewBox="0 0 48 48" aria-hidden="true">
            <circle class="nm-r-bg" cx="24" cy="24" r="${r}"/>
            <circle class="nm-r-fg" cx="24" cy="24" r="${r}" stroke-dasharray="${C}" stroke-dashoffset="${off}"/>
          </svg>
          <span class="nm-pct num">${mn.mastery ? mn.mastery + '%' : '—'}</span>
        </span>
        <strong class="nm-title">${esc(mn.short_title || mn.title)}</strong>
      </button>`;
    }).join('');

    const { x, y, scale } = state.netTransform;
    kgCanvas.innerHTML = `
      <div class="kg-net-shell">
        <div class="kg-net-viewport" id="kgNetViewport">
          <div class="kg-zoom-float">
            ${expNode ? `<button type="button" class="mini" data-collapse-macro="1">全网</button>` : ''}
            <button type="button" class="mini" data-net-zoom="out">−</button>
            <button type="button" class="mini" data-net-zoom="reset">100%</button>
            <button type="button" class="mini" data-net-zoom="in">+</button>
          </div>
          <div class="kg-net-plane" id="kgNetPlane" style="transform:translate(${x}px,${y}px) scale(${scale})">
            <svg class="kg-net-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">
              <defs>
                <marker id="arrInk" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#B9BEC4"/>
                </marker>
                <marker id="arrGreen" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#4A6F5B"/>
                </marker>
                <marker id="arrGold" viewBox="0 0 10 10" refX="26" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#C4A772"/>
                </marker>
              </defs>
              ${edgePaths}
              ${satLines}
            </svg>
            ${macroHTML}
            ${satCardsHTML}
          </div>
          ${inlineKeyPointsHTML}
        </div>
      </div>`;

    bindNetDrag();
  }

  function bindNetDrag() {
    const vp = $('#kgNetViewport');
    const plane = $('#kgNetPlane');
    if (!vp || !plane) return;
    let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
    vp.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 || e.target.closest('button, .net-float-card')) return;
      dragging = true;
      sx = e.clientX;
      sy = e.clientY;
      ox = state.netTransform.x;
      oy = state.netTransform.y;
      try { vp.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });
    vp.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      state.netTransform.x = ox + (e.clientX - sx);
      state.netTransform.y = oy + (e.clientY - sy);
      plane.style.transform = `translate(${state.netTransform.x}px,${state.netTransform.y}px) scale(${state.netTransform.scale})`;
    });
    const stop = () => { dragging = false; };
    vp.addEventListener('pointerup', stop);
    vp.addEventListener('pointercancel', stop);
  }

  /* =========================================================================
     样式二（lane）：三大领域脉络泳道网 + 原地二级手风琴展开小节与细化点
     ========================================================================= */
  function renderStyleLane(g) {
    const mg = g.macro_graph || FALLBACK_GRAPHS[g.subject].macro_graph;
    const lanes = mg.lanes || [];
    const nodes = mg.nodes || [];
    const edges = mg.edges || [];
    const q = state.kgQuery.trim();
    const expId = state.expandedMacroId || mg.current_macro_id || nodes[0]?.macro_id;
    const expNode = nodes.find((n) => n.macro_id === expId) || nodes[0];

    const connected = new Set([expId]);
    edges.forEach((e) => {
      if (e.from === expId) connected.add(e.to);
      if (e.to === expId) connected.add(e.from);
    });

    const lanesHTML = lanes.map((ln) => {
      const laneNodes = nodes
        .filter((n) => n.lane === ln.lane)
        .sort((a, b) => a.stage - b.stage);
      return `<div class="lane-row">
        <div class="lane-meta">
          <strong>${esc(ln.title)}</strong>
        </div>
        <div class="lane-track">
          ${laneNodes.map((mn) => {
            const isExp = mn.macro_id === expId;
            const hit = macroMatchesQuery(mn, q);
            const dim = (q && !hit) || (!q && expId && !connected.has(mn.macro_id));
            return `<button type="button" class="lane-node st-${esc(mn.status)}${isExp ? ' expanded' : ''}${dim ? ' dimmed' : ''}" data-macro-id="${esc(mn.macro_id)}" style="--stage:${mn.stage}">
              <div class="ln-top">
                <strong class="ln-title">${esc(mn.short_title || mn.title)}</strong>
                <span class="ln-pct num">${mn.mastery ? mn.mastery + '%' : '—'}</span>
              </div>
              <span class="ln-bar"><i style="width:${mn.mastery || 0}%"></i></span>
            </button>`;
          }).join('')}
        </div>
      </div>`;
    }).join('');

    let drawerHTML = '';
    if (expNode) {
      const children = expNode.children || [];
      const activeSec = children.find((c) => c.key === state.selectedNodeKey) || children[0];
      const prereqNames = edges.filter((e) => e.to === expNode.macro_id).map((e) => nodes.find((n) => n.macro_id === e.from)).filter(Boolean);
      const nextNames = edges.filter((e) => e.from === expNode.macro_id).map((e) => nodes.find((n) => n.macro_id === e.to)).filter(Boolean);

      drawerHTML = `<section class="lane-expand-drawer">
        <header class="led-head">
          <h3>${esc(expNode.title)}</h3>
          <div class="led-rels">
            ${prereqNames.map((p) => `<button type="button" class="mini" data-macro-id="${esc(p.macro_id)}">← ${esc(p.short_title)}</button>`).join('')}
            ${nextNames.map((n) => `<button type="button" class="mini" data-macro-id="${esc(n.macro_id)}">${esc(n.short_title)} →</button>`).join('')}
          </div>
        </header>
        <div class="led-body">
          <div class="led-sections" role="listbox" aria-label="小节列表">
            ${children.map((ch) => {
              const sel = activeSec && activeSec.key === ch.key;
              return `<button type="button" class="led-sec-btn st-${esc(ch.status)}${sel ? ' selected' : ''}" data-sat-key="${esc(ch.key)}">
                <span class="led-sec-code num">${esc(ch.code)}</span>
                <span class="led-sec-title">${esc(ch.title)}</span>
                <strong class="led-sec-pct num">${ch.mastery ? ch.mastery + '%' : '—'}</strong>
              </button>`;
            }).join('')}
          </div>
          ${activeSec ? `<div class="led-detail">
            <div class="led-d-head">
              <h4>${esc(activeSec.code)} ${esc(activeSec.title)}</h4>
              <div class="led-d-acts">
                <button type="button" class="mini" data-open-inspector="${esc(activeSec.key)}">详情</button>
                <button type="button" class="mini on" data-route-go="workbench" data-wb-tab="hw">批改作业</button>
              </div>
            </div>
            <div class="led-kps-list">
              ${(activeSec.key_points || []).map((kp, i) => `
                <div class="led-kp-row">
                  <span class="kp-idx num">${i + 1}</span>
                  <p>${esc(kp)}</p>
                </div>
              `).join('')}
            </div>
            ${(activeSec.formulas || []).length ? `<div class="led-formulas">${activeSec.formulas.map((f) => `<div class="kgi-formula">${tex(f, false)}</div>`).join('')}</div>` : ''}
            ${(activeSec.key_vocab || []).length ? `<div class="kgi-vocab-chips">${activeSec.key_vocab.map((w) => `<span class="kgi-vocab">${esc(w)}</span>`).join('')}</div>` : ''}
          </div>` : ''}
        </div>
      </section>`;
    }

    kgCanvas.innerHTML = `
      <div class="kg-lane-shell">
        <div class="lane-board" id="kgLaneBoard">
          <svg class="lane-edges-svg" id="kgLaneEdgesSvg" aria-hidden="true"></svg>
          ${lanesHTML}
        </div>
        ${drawerHTML}
      </div>`;

    requestAnimationFrame(() => drawLaneEdges(mg, expId));
  }

  function drawLaneEdges(mg, expId) {
    const svg = $('#kgLaneEdgesSvg');
    const board = $('#kgLaneBoard');
    if (!svg || !board?.getBoundingClientRect || !mg) return;
    const rect = board.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    svg.setAttribute('viewBox', `0 0 ${rect.width} ${rect.height}`);

    let paths = '';
    for (const e of mg.edges || []) {
      const el1 = board.querySelector(`[data-macro-id="${CSS.escape(e.from)}"]`);
      const el2 = board.querySelector(`[data-macro-id="${CSS.escape(e.to)}"]`);
      if (!el1 || !el2) continue;
      const r1 = el1.getBoundingClientRect();
      const r2 = el2.getBoundingClientRect();
      const x1 = r1.right - rect.left;
      const y1 = r1.top + r1.height / 2 - rect.top;
      const x2 = r2.left - rect.left;
      const y2 = r2.top + r2.height / 2 - rect.top;
      const span = Math.max(36, Math.abs(x2 - x1) * 0.48);
      const isPre = expId && e.to === expId;
      const isNxt = expId && e.from === expId;
      const cls = isPre ? 'lane-edge prereq' : isNxt ? 'lane-edge next' : 'lane-edge';
      paths += `<path class="${cls}" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + span).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - span).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}"/>`;
    }
    svg.innerHTML = paths;
  }

  /* =========================================================================
     样式三（radial）：聚焦脑图（前置大节点 → 核心大节点 → 二级小节 → 三级细化点）
     ========================================================================= */
  function renderStyleRadial(g) {
    const mg = g.macro_graph || FALLBACK_GRAPHS[g.subject].macro_graph;
    const nodes = mg.nodes || [];
    const edges = mg.edges || [];
    const q = state.kgQuery.trim();
    const focusId = state.expandedMacroId || mg.current_macro_id || nodes[0]?.macro_id;
    const focusNode = nodes.find((n) => n.macro_id === focusId) || nodes[0];
    if (!focusNode) return;

    const prereqNodes = edges.filter((e) => e.to === focusId).map((e) => ({
      node: nodes.find((n) => n.macro_id === e.from),
      rel: e.rel,
    })).filter((x) => x.node);

    const nextNodes = edges.filter((e) => e.from === focusId).map((e) => ({
      node: nodes.find((n) => n.macro_id === e.to),
      rel: e.rel,
    })).filter((x) => x.node);

    const children = focusNode.children || [];
    const activeSec = children.find((c) => c.key === state.selectedNodeKey) || children[0];
    const kps = activeSec?.key_points || [];

    const stripHTML = `<div class="radial-mesh-strip">
      <div class="rms-chips">
        ${nodes.map((mn) => `<button type="button" class="rms-chip st-${esc(mn.status)}${mn.macro_id === focusId ? ' active' : ''}${macroMatchesQuery(mn, q) ? '' : ' dimmed'}" data-macro-id="${esc(mn.macro_id)}">${esc(mn.short_title || mn.title)}</button>`).join('')}
      </div>
    </div>`;

    kgCanvas.innerHTML = `
      <div class="kg-radial-shell">
        ${stripHTML}
        <div class="radial-mindmap" id="kgRadialStage">
          <svg class="radial-svg" id="kgRadialSvg" aria-hidden="true"></svg>

          <div class="rm-col rm-col-rels">
            <div class="rm-group">
              ${prereqNodes.length ? prereqNodes.map(({ node }) => `
                <button type="button" class="rm-rel-card prereq st-${esc(node.status)}" data-macro-id="${esc(node.macro_id)}" data-rm-prereq="${esc(node.macro_id)}">
                  <strong>${esc(node.title)}</strong>
                  <span class="num">${node.mastery}%</span>
                </button>
              `).join('') : ''}
            </div>
            <div class="rm-group">
              ${nextNodes.length ? nextNodes.map(({ node }) => `
                <button type="button" class="rm-rel-card next st-${esc(node.status)}" data-macro-id="${esc(node.macro_id)}" data-rm-next="${esc(node.macro_id)}">
                  <strong>${esc(node.title)}</strong>
                  <span class="num">${node.mastery ? node.mastery + '%' : '—'}</span>
                </button>
              `).join('') : ''}
            </div>
          </div>

          <div class="rm-col rm-col-hub">
            <div class="rm-hub-card st-${esc(focusNode.status)}" id="rmHubCard">
              <h3>${esc(focusNode.title)}</h3>
              <div class="rm-hub-meter">
                <div class="rm-hm-row"><span class="num">${focusNode.lit_count}/${focusNode.total_count}</span><strong class="num">${focusNode.mastery}%</strong></div>
                <div class="rm-hm-bar"><i style="width:${focusNode.mastery}%"></i></div>
              </div>
            </div>
          </div>

          <div class="rm-col rm-col-secs">
            ${children.map((ch) => {
              const sel = activeSec && activeSec.key === ch.key;
              return `<button type="button" class="rm-sec-node st-${esc(ch.status)}${sel ? ' selected' : ''}" data-sat-key="${esc(ch.key)}" data-rm-sec="${esc(ch.key)}">
                <span class="rms-code num">${esc(ch.code)}</span>
                <strong class="rms-title">${esc(ch.title)}</strong>
                <span class="rms-pct num">${ch.mastery ? ch.mastery + '%' : '—'}</span>
              </button>`;
            }).join('')}
          </div>

          <div class="rm-col rm-col-leaves">
            ${kps.map((kp, idx) => `
              <div class="rm-leaf-row" data-rm-leaf="${idx}">
                <span class="rm-leaf-no num">${idx + 1}</span>
                <span class="rm-leaf-txt">${esc(kp)}</span>
              </div>
            `).join('')}
            ${(activeSec?.formulas || []).map((f) => `<div class="rm-leaf-formula" data-rm-leaf="f">${tex(f, false)}</div>`).join('')}
            <div class="rm-leaf-actions">
              <button type="button" class="mini" data-route-go="mistakes">错题</button>
              ${g.subject === 'en' ? '<button type="button" class="mini" data-route-go="vocab">单词</button>' : ''}
              <button type="button" class="mini on" data-route-go="workbench" data-wb-tab="hw">批改作业</button>
            </div>
          </div>
        </div>
      </div>`;

    requestAnimationFrame(() => {
      drawRadialMindmapLines();
      // 窄屏章节条横向滚动，保证当前章可见
      const chip = kgCanvas.querySelector?.('.rms-chip.active');
      const strip = chip?.parentElement;
      if (strip && strip.scrollWidth > strip.clientWidth) strip.scrollLeft = chip.offsetLeft - strip.clientWidth / 3;
    });
  }

  function drawRadialMindmapLines() {
    const svg = $('#kgRadialSvg');
    const stage = $('#kgRadialStage');
    const hub = $('#rmHubCard');
    if (!svg || !stage?.getBoundingClientRect || !hub?.getBoundingClientRect) return;
    const sr = stage.getBoundingClientRect();
    if (!sr.width || !sr.height) return;
    svg.setAttribute('viewBox', `0 0 ${sr.width} ${sr.height}`);

    const hr = hub.getBoundingClientRect();
    const hxL = hr.left - sr.left;
    const hy = hr.top + hr.height / 2 - sr.top;
    const hxR = hr.right - sr.left;

    let paths = '';
    const curve = (x1, y1, x2, y2, cls) => {
      const dx = Math.abs(x2 - x1) * 0.5;
      return `<path class="${cls}" d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}"/>`;
    };

    stage.querySelectorAll('[data-rm-prereq]').forEach((el) => {
      const r = el.getBoundingClientRect();
      paths += curve(r.right - sr.left, r.top + r.height / 2 - sr.top, hxL, hy - 14, 'rm-line prereq');
    });
    stage.querySelectorAll('[data-rm-next]').forEach((el) => {
      const r = el.getBoundingClientRect();
      paths += curve(r.right - sr.left, r.top + r.height / 2 - sr.top, hxL, hy + 18, 'rm-line next');
    });

    let activeSecEl = null;
    stage.querySelectorAll('[data-rm-sec]').forEach((el) => {
      const r = el.getBoundingClientRect();
      const isSel = el.classList.contains('selected');
      if (isSel) activeSecEl = el;
      paths += curve(hxR, hy, r.left - sr.left, r.top + r.height / 2 - sr.top, isSel ? 'rm-line sec active' : 'rm-line sec');
    });

    if (activeSecEl) {
      const ar = activeSecEl.getBoundingClientRect();
      const ax = ar.right - sr.left;
      const ay = ar.top + ar.height / 2 - sr.top;
      stage.querySelectorAll('[data-rm-leaf]').forEach((el) => {
        const lr = el.getBoundingClientRect();
        paths += curve(ax, ay, lr.left - sr.left, lr.top + lr.height / 2 - sr.top, 'rm-line leaf');
      });
    }
    svg.innerHTML = paths;
  }

  /* ---------- 辅助：教材全章目录表 ---------- */
  function renderSyllabusCanvas(g, nmap) {
    const isMath = g.subject === 'math';
    const q = state.kgQuery.trim().toLowerCase();
    // 目录跟随当前册次；搜索时查全部册次
    const term = TERM_OPTIONS.find((t) => t.id === state.kgTerm);
    const termBook = isMath ? term?.mathBookId : term?.enBookId;
    const books = (g.books || []).filter((b) => q || b.book_id === termBook);

    const html = books.map((b) => {
      if (isMath) {
        const rows = (b.chapters || []).flatMap((ch) =>
          (ch.sections || []).filter((sec) => !q || sec.code.toLowerCase().includes(q) || sec.title.toLowerCase().includes(q)).map((sec) => `
            <button type="button" class="kgs-row${state.selectedNodeKey === sec.code ? ' selected' : ''}" data-open-inspector="${esc(sec.code)}">
              <span class="num muted">${esc(sec.code)}</span>
              <strong>${esc(sec.title)}</strong>
              <span class="muted">${esc((sec.key_points || []).slice(0, 2).join(' · '))}</span>
              <span class="num">${sec.mastery ? sec.mastery + '%' : STATUS_LABEL[sec.status]}</span>
            </button>
          `)
        ).join('');
        return `<div class="kgs-card"><div class="kgs-head"><h3>${esc(b.title)}</h3><span class="muted num">已点亮 ${b.lit_sections}/${b.total_sections}</span></div><div class="kgs-rows">${rows}</div></div>`;
      }
      const rows = (b.units || []).filter((u) => !q || u.code.toLowerCase().includes(q) || u.title.toLowerCase().includes(q) || (u.grammar_focus || '').toLowerCase().includes(q)).map((u) => `
        <button type="button" class="kgs-row${state.selectedNodeKey === u.unit_id ? ' selected' : ''}" data-open-inspector="${esc(u.unit_id)}">
          <span class="num muted">${esc(u.code)}</span>
          <strong>${esc(u.title)}</strong>
          <span class="muted">${esc(u.grammar_focus || '')}</span>
          <span class="num">${u.mastery ? u.mastery + '%' : STATUS_LABEL[u.status]}</span>
        </button>
      `).join('');
      return `<div class="kgs-card"><div class="kgs-head"><h3>${esc(b.title)}</h3><span class="muted num">已点亮 ${b.lit_units}/${b.total_units}</span></div><div class="kgs-rows">${rows}</div></div>`;
    }).join('');

    kgCanvas.innerHTML = `<div class="kg-syllabus-table">${html || '<p class="empty">没有找到相关知识点</p>'}</div>`;
    void nmap;
  }

  /* ---------- 右侧按需滑出的三级细化详情抽屉 ---------- */
  function renderInspector(g, nmap) {
    if (!kgInspector) return;
    kgInspector.hidden = !state.inspectorOpen;
    if (kgWorkspace) kgWorkspace.classList.toggle('with-inspector', state.inspectorOpen);
    if (!state.inspectorOpen) return;

    const isMath = g.subject === 'math';
    const node = nmap.get(state.selectedNodeKey) || [...nmap.values()][0];
    if (!node) {
      kgInspector.innerHTML = '';
      return;
    }

    const prereqNodes = (node.prereqs || []).map((k) => nmap.get(k)).filter(Boolean);
    const nextNodes = (g.edges || [])
      .filter((e) => e.from === node.key)
      .map((e) => nmap.get(e.to))
      .filter(Boolean);

    const closeBtn = `<button type="button" class="kgi-close" data-close-inspector="1" aria-label="收起详情面板">×</button>`;

    if (isMath) {
      const formulasHTML = (node.formulas || []).length
        ? `<div class="kgi-sec"><h4>公式</h4>${node.formulas.map((f) => `<div class="kgi-formula">${tex(f, false)}</div>`).join('')}</div>`
        : '';
      const practiceHTML = node.session_practice
        ? `<div class="kgi-sec"><h4>今晚作业</h4><p class="muted">${node.session_practice.total} 题 · 答对 ${node.session_practice.right} 题 · 错 ${node.session_practice.wrong} 题</p></div>`
        : '';

      kgInspector.innerHTML = `
        <div class="kgi-eyebrow">
          <span>${esc(node.book?.title || '')} · ${esc(node.chapter?.no || '')}</span>
          <span class="kgi-eyebrow-r"><span class="kgi-status ${esc(node.status)}">${esc(STATUS_LABEL[node.status] || node.status)}</span>${closeBtn}</span>
        </div>
        <h3 class="kgi-title">${esc(node.code)} ${esc(node.title)}</h3>
        <p class="kgi-sub">${esc(node.chapter?.title || '')} · ${esc(node.exam_weight || '核心考点')}</p>

        <div class="kgi-meter">
          <div class="kgi-meter-row"><span>掌握度</span><strong class="num">${node.mastery}%</strong></div>
          <div class="kgi-meter-bar"><i style="width:${node.mastery}%"></i></div>
        </div>

        <div class="kgi-sec">
          <h4>知识点</h4>
          <ul class="kgi-list">${(node.key_points || []).map((p) => `<li>${esc(p)}</li>`).join('')}</ul>
        </div>

        ${formulasHTML}
        ${practiceHTML}

        ${(prereqNodes.length || nextNodes.length) ? `<div class="kgi-sec">
          <h4>相关小节</h4>
          <div class="kgi-rel-btns">
            ${prereqNodes.map((p) => `<button type="button" class="kgi-rel-btn" data-open-inspector="${esc(p.key)}">← ${esc(p.code)} ${esc(p.title)}</button>`).join('')}
            ${nextNodes.map((n) => `<button type="button" class="kgi-rel-btn" data-open-inspector="${esc(n.key)}">${esc(n.code)} ${esc(n.title)} →</button>`).join('')}
          </div>
        </div>` : ''}

        <div class="kgi-actions">
          ${state.returnQuestion ? `<button type="button" class="kgi-cta secondary" data-return-hw="1">← 回到第 ${esc(state.returnQuestion.no)} 题</button>` : ''}
          <button type="button" class="kgi-cta" data-route-go="workbench" data-wb-tab="hw">批改本节作业</button>
        </div>
      `;
      return;
    }

    kgInspector.innerHTML = `
      <div class="kgi-eyebrow">
        <span>${esc(node.book?.title || '')} · ${esc(node.code)}</span>
        <span class="kgi-eyebrow-r"><span class="kgi-status ${esc(node.status)}">${esc(STATUS_LABEL[node.status] || node.status)}</span>${closeBtn}</span>
      </div>
      <h3 class="kgi-title">${esc(node.en_title || node.title)}</h3>
      <p class="kgi-sub">${esc(node.cn_title || '')} · ${esc(node.grammar_focus || node.title || '')}</p>

      <div class="kgi-meter">
        <div class="kgi-meter-row"><span>掌握度</span><strong class="num">${node.mastery}%</strong></div>
        <div class="kgi-meter-bar"><i style="width:${node.mastery}%"></i></div>
      </div>

      <div class="kgi-sec">
        <h4>语法</h4>
        <ul class="kgi-list">${(node.grammar_points || node.key_points || []).map((p) => `<li>${esc(p)}</li>`).join('')}</ul>
      </div>

      ${(node.key_vocab || []).length ? `<div class="kgi-sec"><h4>词汇</h4><div class="kgi-vocab-chips">${node.key_vocab.map((w) => `<span class="kgi-vocab">${esc(w)}</span>`).join('')}</div></div>` : ''}

      <div class="kgi-actions">
        <button type="button" class="kgi-cta secondary" data-route-go="vocab">背诵本单元单词</button>
        <button type="button" class="kgi-cta" data-route-go="workbench" data-wb-tab="hw">批改本单元作业</button>
      </div>
    `;
  }

  function renderGraphView() {
    const g = state.graphs[state.kgSubj];
    $$('[data-kg-subj]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.kgSubj === state.kgSubj)));
    $$('[data-kg-mode]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.kgMode === state.kgMode)));
    $$('[data-kg-style]').forEach((b) => b.setAttribute('aria-pressed', String(state.kgMode === 'map' && b.dataset.kgStyle === state.kgStyle)));

    if (!g) {
      kgCanvas.innerHTML = '<p class="empty">正在加载知识图谱数据…</p>';
      return;
    }

    $('#kgPublisher').textContent = g.publisher || '';
    const nmap = allNodesMap(g);
    if (!state.selectedNodeKey || !nmap.has(state.selectedNodeKey)) {
      state.selectedNodeKey = g.subject === 'math' ? g.current.section_code : g.current.unit_id;
    }

    renderAnchorAndTabs(g);
    if (state.kgMode === 'syllabus') {
      renderSyllabusCanvas(g, nmap);
    } else if (state.kgStyle === 'lane') {
      renderStyleLane(g);
    } else if (state.kgStyle === 'radial') {
      renderStyleRadial(g);
    } else {
      renderStyleNet(g);
    }
    renderInspector(g, nmap);
  }

  function setStyle(style) {
    if (!['net', 'lane', 'radial'].includes(style)) return;
    state.kgStyle = style;
    state.kgMode = 'map';
    store.set('aixb-kg-style', style);
    if (state.route === 'math' || state.route === 'en') {
      history.replaceState(null, '', `#${state.route}/${state.kgStyle}`);
      renderGraphView();
    }
  }

  async function setTerm(termId) {
    if (!VALID_TERMS.has(termId)) return;
    state.kgTerm = termId;
    store.set('aixb-kg-term', termId);
    state.graphs.math = null;
    state.graphs.en = null;
    loadOverview();
    if (state.route === 'math' || state.route === 'en') {
      await ensureGraph(state.kgSubj, true);
      const g = state.graphs[state.kgSubj];
      const mg = g?.macro_graph;
      state.expandedMacroId = mg?.current_macro_id || mg?.nodes?.[0]?.macro_id || null;
      state.selectedNodeKey = state.kgSubj === 'math' ? g?.current?.section_code : g?.current?.unit_id;
      state.netTransform = { x: 0, y: 0, scale: 1 };
      renderGraphView();
    }
  }

  /* ---------- 单词背诵 / 笔记检查 / 错题复习二级页 ---------- */
  function renderFeatureView() {
    if (state.route === 'vocab') {
      $('#vfTitle').textContent = '单词背诵';
      app.renderVocab?.();
    } else if (state.route === 'mistakes') {
      $('#vfTitle').textContent = '错题复习';
      app.renderMistakes?.();
    } else {
      $('#vfTitle').textContent = '笔记检查';
      app.renderNotes?.();
    }
  }

  /* ---------- 事件绑定 ---------- */
  document.addEventListener('click', (e) => {
    // 点击空白处自动收起已打开的二级下拉菜单
    $$('details.wb-drop[open]').forEach((d) => {
      if (!d.contains(e.target)) d.open = false;
    });

    const goBtn = e.target.closest?.('[data-route-go]');
    if (goBtn) {
      e.preventDefault();
      navigate(goBtn.dataset.routeGo, { wbTab: goBtn.dataset.wbTab });
      return;
    }
    if (e.target.closest?.('#kgReturnHw') || e.target.closest?.('[data-return-hw]')) {
      const rq = state.returnQuestion;
      navigate('workbench', { wbTab: 'hw' });
      if (rq?.uid) setTimeout(() => app.select?.(rq.uid), 30);
      return;
    }
    const subjBtn = e.target.closest?.('[data-kg-subj]');
    if (subjBtn) {
      navigate(subjBtn.dataset.kgSubj);
      return;
    }
    const termBtn = e.target.closest?.('[data-kg-term]');
    if (termBtn) {
      setTerm(termBtn.dataset.kgTerm);
      return;
    }
    const styleBtn = e.target.closest?.('[data-kg-style]');
    if (styleBtn) {
      setStyle(styleBtn.dataset.kgStyle);
      return;
    }
    const modeBtn = e.target.closest?.('[data-kg-mode]');
    if (modeBtn) {
      state.kgMode = modeBtn.dataset.kgMode;
      renderGraphView();
      return;
    }
    const zoomBtn = e.target.closest?.('[data-net-zoom]');
    if (zoomBtn) {
      const dir = zoomBtn.dataset.netZoom;
      if (dir === 'reset') state.netTransform = { x: 0, y: 0, scale: 1 };
      else if (dir === 'in') state.netTransform.scale = Math.min(1.65, +(state.netTransform.scale + 0.16).toFixed(2));
      else state.netTransform.scale = Math.max(0.68, +(state.netTransform.scale - 0.16).toFixed(2));
      const plane = $('#kgNetPlane');
      if (plane) plane.style.transform = `translate(${state.netTransform.x}px,${state.netTransform.y}px) scale(${state.netTransform.scale})`;
      return;
    }
    if (e.target.closest?.('[data-collapse-macro]')) {
      state.expandedMacroId = null;
      state.inspectorOpen = false;
      renderGraphView();
      return;
    }
    if (e.target.closest?.('[data-close-inspector]')) {
      state.inspectorOpen = false;
      renderGraphView();
      return;
    }
    const jumpBtn = e.target.closest?.('[data-jump-current]');
    if (jumpBtn) {
      const g = state.graphs[state.kgSubj];
      const curKey = jumpBtn.dataset.jumpCurrent;
      const owner = g?.macro_graph?.nodes?.find((m) => (m.children || []).some((c) => c.key === curKey));
      state.expandedMacroId = owner ? owner.macro_id : (g?.macro_graph?.current_macro_id || null);
      state.selectedNodeKey = curKey;
      state.kgMode = 'map';
      state.netTransform = { x: 0, y: 0, scale: 1 };
      renderGraphView();
      return;
    }
    const macroBtn = e.target.closest?.('[data-macro-id]');
    if (macroBtn && !viewGraph.hidden) {
      const mid = macroBtn.dataset.macroId;
      const g = state.graphs[state.kgSubj];
      const mn = g?.macro_graph?.nodes?.find((n) => n.macro_id === mid);
      if (state.kgStyle === 'net' && state.expandedMacroId === mid && macroBtn.classList.contains('net-macro-node')) {
        state.expandedMacroId = null;
      } else {
        state.expandedMacroId = mid;
        if (mn?.children?.length) {
          const curChild = mn.children.find((c) => c.today || c.status === 'learning') || mn.children[0];
          state.selectedNodeKey = curChild.key;
        }
      }
      renderGraphView();
      return;
    }
    const satBtn = e.target.closest?.('[data-sat-key]');
    if (satBtn && !viewGraph.hidden) {
      state.selectedNodeKey = satBtn.dataset.satKey;
      renderGraphView();
      return;
    }
    const inspBtn = e.target.closest?.('[data-open-inspector]');
    if (inspBtn && !viewGraph.hidden) {
      const key = inspBtn.dataset.openInspector;
      const g = state.graphs[state.kgSubj];
      const owner = g?.macro_graph?.nodes?.find((m) => (m.children || []).some((c) => c.key === key));
      if (owner) state.expandedMacroId = owner.macro_id;
      state.selectedNodeKey = key;
      state.inspectorOpen = true;
      renderGraphView();
    }
  });

  const openMath = () => navigate('math');
  const openEn = () => navigate('en');
  $('#cardMath')?.addEventListener('click', openMath);
  $('#cardMath')?.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openMath(); } });
  $('#cardEn')?.addEventListener('click', openEn);
  $('#cardEn')?.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openEn(); } });

  $('#kgBack')?.addEventListener('click', () => navigate('overview'));
  $('#lampPillClose')?.addEventListener('click', () => {
    state.pillDismissed = true;
    $('#lampPill').hidden = true;
  });
  $('#companionVoiceBtn')?.addEventListener('click', () => {
    const cur = S.d.companion || defaultCompanion();
    updateCompanionConfig({ voice_enabled: cur.voice_enabled === false });
  });
  $('#companionToggleBtn')?.addEventListener('click', () => {
    const cur = S.d.companion || defaultCompanion();
    updateCompanionConfig({ enabled: cur.enabled === false });
  });

  const postureCamBtn = $('#railPostureCamBtn');
  const postureCalibBtn = $('#companionCalibBtn');
  const postureCompanion = createPostureCompanion({
    videoEl: $('#railPosturePreview'),
    isPaused: () => S.d.companion?.enabled === false,
    deskCamera: () => app.usbCam?.state?.() || {},
    onState: ({ running, calibrating, calibrated }) => {
      if (postureCamBtn) {
        postureCamBtn.textContent = running ? '坐姿中' : '坐姿';
        postureCamBtn.classList.toggle('active', running);
        postureCamBtn.setAttribute('aria-pressed', String(running));
      }
      if (postureCalibBtn) {
        postureCalibBtn.hidden = !running;
        postureCalibBtn.disabled = calibrating;
        postureCalibBtn.textContent = calibrating ? '校准中' : (calibrated ? '重校准' : '校准');
      }
    },
    onError: (msg) => app.toast?.(msg, 'alert'),
  });
  // 打开网站自动识别坐姿；用户手动关闭后，本次访问不再自动开启。
  let postureWanted = true;
  function autoStartPosture() {
    if (postureWanted && S.d.companion?.enabled !== false) postureCompanion.start({ auto: true });
  }
  postureCamBtn?.addEventListener('click', async () => {
    app.unlockAudio?.();
    postureWanted = !postureCompanion.isRunning();
    const started = await postureCompanion.toggle();
    if (started) app.toast?.('已开启前置摄像头坐姿监测');
  });
  postureCalibBtn?.addEventListener('click', () => {
    if (postureCompanion.calibrate()) app.toast?.('请端坐保持 1.5 秒完成校准');
  });
  let clearingQuestions = false;
  $$('[data-clear-questions]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      if (clearingQuestions || !confirmTap(btn, '确认清空？')) return;
      clearingQuestions = true;
      $$('[data-clear-questions]').forEach((b) => { b.disabled = true; });
      try {
        await app.clearQuestions?.();
      } finally {
        clearingQuestions = false;
        renderCompanionDom(S.d.companion, { mock: S.mock });
      }
    });
  });

  $('#kgSearch')?.addEventListener('input', (e) => {
    state.kgQuery = e.target.value || '';
    renderGraphView();
  });
  // 回车直达第一个匹配的知识点
  $('#kgSearch')?.addEventListener('keydown', (e) => {
    const q = state.kgQuery.trim().toLowerCase();
    if (e.key !== 'Enter' || e.isComposing || !q || state.kgMode !== 'map') return;
    const nodes = state.graphs[state.kgSubj]?.macro_graph?.nodes || [];
    const hit = nodes.find((n) => macroMatchesQuery(n, q));
    if (!hit) { app.toast?.('没有找到相关知识点'); return; }
    const sec = (hit.children || []).find((c) => [c.code, c.title, ...(c.key_points || []), ...(c.key_vocab || [])]
      .some((t) => String(t || '').toLowerCase().includes(q)));
    state.expandedMacroId = hit.macro_id;
    state.selectedNodeKey = (sec || hit.children?.[0])?.key || null;
    renderGraphView();
  });

  // Esc：先收起浮层与详情抽屉，再交给其他处理（如取消选题）
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    const open = $$('details.wb-drop[open]');
    if (open.length) open.forEach((d) => { d.open = false; });
    else if (state.inspectorOpen && !viewGraph.hidden) { state.inspectorOpen = false; renderGraphView(); }
    else return;
    e.stopImmediatePropagation();
  }, { capture: true });

  kgCanvasWrap?.addEventListener('scroll', () => {
    if (state.kgMode === 'map' && !viewGraph.hidden) {
      const g = state.graphs[state.kgSubj];
      if (state.kgStyle === 'lane') drawLaneEdges(g?.macro_graph, state.expandedMacroId);
      else if (state.kgStyle === 'radial') drawRadialMindmapLines();
    }
  }, { passive: true });

  window.addEventListener?.('resize', () => {
    if (state.kgMode === 'map' && !viewGraph.hidden) {
      const g = state.graphs[state.kgSubj];
      if (state.kgStyle === 'lane') drawLaneEdges(g?.macro_graph, state.expandedMacroId);
      else if (state.kgStyle === 'radial') drawRadialMindmapLines();
    }
  });

  function applyInitialHash() {
    const h = (location.hash || '').replace(/^#/, '');
    const [head, sub] = h.split('/');
    if (head === 'math' || head === 'en') {
      navigate(head, { style: 'radial', fromPop: true });
    } else if (head === 'vocab' || head === 'notes' || head === 'mistakes') {
      navigate(head, { fromPop: true });
    } else if (head === 'workbench') {
      navigate('workbench', { wbTab: sub || 'hw', fromPop: true });
    } else {
      navigate('overview', { fromPop: true });
    }
  }
  window.addEventListener?.('hashchange', applyInitialHash);

  function onSessionUpdated(evType) {
    renderRailStats();
    if (
      evType === 'page.grade_done'
      || evType === 'question.verdict'
      || evType === 'note.evaluated'
      || evType === 'mistakes.updated'
      || evType === 'variant.updated'
      || evType === 'session.snapshot'
    ) {
      loadOverview();
      if (state.route === 'math' || state.route === 'en') {
        ensureGraph(state.kgSubj, true).then(() => renderGraphView());
      }
    }
  }

  return {
    state,
    navigate,
    setStyle,
    setTerm,
    init: applyInitialHash,
    tick: updateClockAndGreeting,
    autoStartPosture,
    onSessionUpdated,
  };
}
