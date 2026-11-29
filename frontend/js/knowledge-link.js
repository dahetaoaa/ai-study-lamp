// 题目考点 ↔ 知识图谱大节点 / 小节 / 细化知识点双向映射工具（纯函数，兼容 GJS 单测与离线 ?mock=1）。

export const MATH_NODE_CATALOG = {
  '21.1': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.1 一元二次方程的定义与根',
    keyPoints: [
      '一般形式 ax²+bx+c=0（必须满足 a≠0）',
      '将已知根代入方程，或利用 a+b+c=0 速判 x=1 为根',
    ],
  },
  '21.2.1': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.2.1 直接开平方法与配方法',
    keyPoints: [
      'x²=p (p>0) 开平方必得正负两个互为相反数的根 x=±√p，谨防漏负根',
      '配方口诀：二次项系数化 1 后，两边同加一次项系数一半的平方',
    ],
  },
  '21.2.2': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.2.2 根的判别式与公式法',
    keyPoints: [
      '判别式 Δ=b²−4ac：Δ>0 两不等实根，Δ=0 两相等实根，Δ<0 无实数根',
      '用求根公式前必须先化为一般式确定 a, b, c 的正负号',
    ],
  },
  '21.2.3': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.2.3 因式分解法解方程',
    keyPoints: [
      '先移项使右边为 0，再提公因式或十字相乘化为 A·B=0 降次求解',
      '严禁在方程两边同除以含未知数的因式（如 x 或 x−a），防止丢根',
    ],
  },
  '21.2.4': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.2.4 根与系数的关系（韦达定理）',
    keyPoints: [
      'x₁+x₂ = −b/a，x₁·x₂ = c/a',
      '使用韦达定理隐藏前提：必须同时检验 Δ = b²−4ac ≥ 0',
    ],
  },
  '21.3': {
    macroId: 'mn_quad_eq',
    macroTitle: '一元二次方程',
    sectionTitle: '21.3 实际问题与一元二次方程',
    keyPoints: [
      '传播问题模型：1 + x + x(1+x) = (1+x)² = 总人数',
      '面积与利润应用题解出根后须检验是否符合实际正数/取值范围',
    ],
  },
  '22.1': {
    macroId: 'mn_quad_fn',
    macroTitle: '二次函数',
    sectionTitle: '22.1 二次函数的图象与性质',
    keyPoints: [
      '顶点式 y=a(x−h)²+k 的对称轴为 x=h，顶点坐标为 (h, k)（注意括号内符号相反）',
      'a>0 开口向上有最小值；a<0 开口向下有最大值',
    ],
  },
  '22.2': {
    macroId: 'mn_quad_fn',
    macroTitle: '二次函数',
    sectionTitle: '22.2 二次函数与一元二次方程',
    keyPoints: [
      '抛物线与 x 轴交点横坐标即对应方程 ax²+bx+c=0 的实数根',
      '交点个数由 Δ=b²−4ac 决定（2 个、1 个或无交点）',
    ],
  },
  '22.3': {
    macroId: 'mn_quad_fn',
    macroTitle: '二次函数',
    sectionTitle: '22.3 实际问题与二次函数',
    keyPoints: [
      '利润 = 单件利润 × 销量，配方求顶点并结合自变量取值范围取最值',
    ],
  },
  '20.1': {
    macroId: 'mn_stat_prob',
    macroTitle: '统计分析与概率',
    sectionTitle: '20.1 数据的集中趋势（平均数·中位数·众数）',
    keyPoints: [
      '求中位数必须先将数据按大小排序，奇数个取正中间，偶数个取中间两数平均',
      '判断个人成绩处于前半/能否进决赛，需与全部数据的中位数比较',
    ],
  },
  '20.2': {
    macroId: 'mn_stat_prob',
    macroTitle: '统计分析与概率',
    sectionTitle: '20.2 数据的波动程度（方差）',
    keyPoints: [
      '方差 s² 越小，数据波动越小、发挥越稳定',
    ],
  },
  '23.1': {
    macroId: 'mn_rot_circle',
    macroTitle: '旋转与圆',
    sectionTitle: '23.1 图形的旋转与中心对称',
    keyPoints: [
      '旋转前后图形全等，对应点到旋转中心距离相等，夹角等于旋转角',
    ],
  },
  '24.1': {
    macroId: 'mn_rot_circle',
    macroTitle: '旋转与圆',
    sectionTitle: '24.1 圆的有关性质（垂径·圆周角）',
    keyPoints: [
      '垂径定理常连半径构造直角三角形用勾股定理 r² = d² + (a/2)²',
      '同弧所对圆周角等于圆心角的一半；直径所对圆周角为 90°',
    ],
  },
  '25.1': {
    macroId: 'mn_stat_prob',
    macroTitle: '统计分析与概率',
    sectionTitle: '25.1 随机事件与概率',
    keyPoints: [
      '两步等可能试验用列表法或画树状图，注意区分“放回”与“不放回”',
    ],
  },
  '26.1': {
    macroId: 'mn_inv_fn',
    macroTitle: '反比例函数',
    sectionTitle: '26.1 反比例函数的图象与性质',
    keyPoints: [
      '在每个象限内判断增减性（不可跨象限比较），过双曲线一点向坐标轴作垂线矩形面积为 |k|',
    ],
  },
  '27.2': {
    macroId: 'mn_sim_trig',
    macroTitle: '相似、三角函数与视图',
    sectionTitle: '27.2 相似三角形的判定与性质',
    keyPoints: [
      '相似三角形周长比等于相似比 k，面积比等于相似比的平方 k²',
    ],
  },
  '28.1': {
    macroId: 'mn_sim_trig',
    macroTitle: '相似、三角函数与视图',
    sectionTitle: '28.1 锐角三角函数',
    keyPoints: [
      '熟记 30°、45°、60° 正弦、余弦、正切特殊值，构造直角三角形求解',
    ],
  },
};

export const EN_NODE_CATALOG = {
  en_9_u1: {
    macroId: 'gc_non_finite',
    macroTitle: '非谓语动词',
    sectionTitle: '九全 Unit 1 · by + V-ing 学习策略',
    keyPoints: [
      '用 by + doing 回答 how 引导的方式提问（介词后动词用 -ing）',
      'the + 比较级 ..., the + 比较级 ... 表示“越……越……”',
    ],
  },
  en_9_u2: {
    macroId: 'gc_object_clause',
    macroTitle: '宾语从句',
    sectionTitle: '九全 Unit 2 · 宾语从句引导词与感叹句',
    keyPoints: [
      '一般疑问意义用 if / whether 引导，且必须使用陈述句语序',
      '感叹句：What + (a/an) + adj. + 名词；How + adj./adv. + 主谓',
    ],
  },
  en_9_u3: {
    macroId: 'gc_object_clause',
    macroTitle: '宾语从句',
    sectionTitle: '九全 Unit 3 · wh- 宾语从句陈述语序',
    keyPoints: [
      'wh- 引导宾语从句一律保持“连接词 + 主语 + 谓语”陈述语序',
      '疑问词 + to do 可与对应宾语从句转换',
    ],
  },
  en_9_u4: {
    macroId: 'gc_tenses',
    macroTitle: '动词八大核心时态',
    sectionTitle: '九全 Unit 4 · used to 过去习惯对比',
    keyPoints: [
      'used to do（过去常常做）与 be used to doing（习惯于做）严格区分',
    ],
  },
  en_9_u5: {
    macroId: 'gc_passive',
    macroTitle: '被动语态体系',
    sectionTitle: '九全 Unit 5 · 一般现在时的被动语态',
    keyPoints: [
      '一般现在时被动结构：am / is / are + 过去分词（done）',
      '辨析 be made of（看得出原料）/ made from（看不出原料）/ made in（产地）',
    ],
  },
  en_9_u6: {
    macroId: 'gc_passive',
    macroTitle: '被动语态体系',
    sectionTitle: '九全 Unit 6 · 一般过去时的被动语态',
    keyPoints: [
      '一般过去时被动结构：was / were + 过去分词（done）',
    ],
  },
  en_9_u7: {
    macroId: 'gc_modals',
    macroTitle: '情态动词与推测',
    sectionTitle: '九全 Unit 7 · 含情态动词的被动语态',
    keyPoints: [
      '情态动词被动结构：should / must / can + be + 过去分词（done）',
    ],
  },
  en_9_u9: {
    macroId: 'gc_attributive_clause',
    macroTitle: '定语从句',
    sectionTitle: '九全 Unit 9 · 关系代词定语从句',
    keyPoints: [
      '先行词指人用 who / that，指物用 which / that，从句谓语与先行词单复数一致',
    ],
  },
  en_8a_u4: {
    macroId: 'gc_comparison',
    macroTitle: '形容词副词比较等级',
    sectionTitle: '八上 Unit 4 · 形容词与副词比较级/最高级',
    keyPoints: [
      '两者比较用比较级 + than；三者及以上范围用 the + 最高级',
    ],
  },
  en_8a_u10: {
    macroId: 'gc_adverbial_clause',
    macroTitle: '状语从句（含主将从现）',
    sectionTitle: '八上 Unit 10 · if 条件状语从句（主将从现）',
    keyPoints: [
      '主句一般将来时（will do），if 条件从句用一般现在时表将来',
    ],
  },
  en_8b_u2: {
    macroId: 'gc_non_finite',
    macroTitle: '非谓语动词',
    sectionTitle: '八下 Unit 2 · 动词不定式 to do 用法',
    keyPoints: [
      'want / decide / plan / hope 后接 to do；否定形式为 not to do',
    ],
  },
  en_8b_u8: {
    macroId: 'gc_tenses',
    macroTitle: '动词八大核心时态',
    sectionTitle: '八下 Unit 8 · 现在完成时 have/has done',
    keyPoints: [
      'already 常用肯定句，yet 常用否定和疑问句；短暂性动词不可直接接 for 时间段',
    ],
  },
};

const MATH_RULES = [
  [['一元二次方程的定义', '一元二次方程的根'], '21.1'],
  [['直接开平方法', '配方法', '平方根'], '21.2.1'],
  [['判别式', '公式法'], '21.2.2'],
  [['因式分解法', '一元二次方程的解法'], '21.2.3'],
  [['韦达定理', '根与系数的关系'], '21.2.4'],
  [['一元二次方程的实际应用', '传播问题', '面积问题'], '21.3'],
  [['二次函数图象', '二次函数的图象', '顶点式', '对称性', '增减性', '开口大小', '平移', '待定系数法', '最值'], '22.1'],
  [['二次函数与坐标轴', '二次函数与一次函数', '抛物线与x轴'], '22.2'],
  [['二次函数实际应用', '最大利润', '二次函数综合'], '22.3'],
  [['中位数', '众数', '平均数'], '20.1'],
  [['方差', '波动'], '20.2'],
  [['旋转', '中心对称'], '23.1'],
  [['圆', '垂径', '圆周角', '切线'], '24.1'],
  [['概率', '随机事件'], '25.1'],
  [['反比例函数'], '26.1'],
  [['相似', '位似'], '27.2'],
  [['三角函数', '解直角三角形'], '28.1'],
  [['一元二次方程', '丢根', '求根', '解方程'], '21.2.3'],
  [['二次函数', '抛物线'], '22.1'],
];

const EN_RULES = [
  [['by + doing', 'by hand', '询问学习', '学习方法'], 'en_9_u1'],
  [['感叹句', '宾语从句引导词', 'if 引导宾语从句', '节日'], 'en_9_u2'],
  [['礼貌问路', '宾语从句语序', '疑问词+不定式', '校园场所'], 'en_9_u3'],
  [['used to'], 'en_9_u4'],
  [['被动语态', '一般现在时的被动', '传统非遗', '文化介绍', 'made of', 'made from'], 'en_9_u5'],
  [['一般过去时的被动'], 'en_9_u6'],
  [['情态动词'], 'en_9_u7'],
  [['定语从句'], 'en_9_u9'],
  [['现在完成', '过去分词'], 'en_8b_u8'],
  [['条件状语从句', '一般将来时'], 'en_8a_u10'],
  [['最高级', '比较级'], 'en_8a_u4'],
  [['动名词', '动词不定式'], 'en_8b_u2'],
  [['被动'], 'en_9_u5'],
  [['宾语从句'], 'en_9_u2'],
];

export function inferQuestionSubject(q, cap) {
  if (cap?.subject === 'en' || q?.subject === 'en') return 'en';
  if (cap?.subject === 'math' || q?.subject === 'math') return 'math';
  const probe = `${q?.tag || ''} ${q?.stem || ''} ${q?.short_stem || ''}`;
  if (/[a-zA-Z]{4,}/.test(probe) && !/\\[a-zA-Z]+/.test(probe)) return 'en';
  return 'math';
}

export function resolveQuestionKnowledge(q, cap) {
  const subject = inferQuestionSubject(q, cap);
  const text = `${q?.tag || ''} ${q?.short_stem || ''} ${q?.stem || ''}`;
  const rules = subject === 'en' ? EN_RULES : MATH_RULES;
  let nodeKey = null;
  for (const [keywords, key] of rules) {
    if (keywords.some((kw) => text.includes(kw))) {
      nodeKey = key;
      break;
    }
  }
  const fallbackKey = subject === 'en' ? 'en_9_u5' : '21.2.3';
  const finalKey = nodeKey || fallbackKey;
  const catalog = subject === 'en' ? EN_NODE_CATALOG : MATH_NODE_CATALOG;
  const meta = catalog[finalKey] || catalog[fallbackKey];
  return {
    subject,
    matched: Boolean(nodeKey),
    nodeKey: finalKey,
    macroId: meta.macroId,
    macroTitle: meta.macroTitle,
    sectionTitle: meta.sectionTitle,
    tagLabel: q?.tag || meta.sectionTitle,
    keyPoints: meta.keyPoints || [],
  };
}
