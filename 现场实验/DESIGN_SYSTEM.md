# 域流 · 实验工作区设计系统

适用于 `现场实验/web` 的六个 hash 路由。面向授课投屏、逐点读图和实验复核。所有页面先交代当前实验来源，再呈现该页的主要证据。

## 页面结构与依赖

|路由|主要问题|视图与数据源|
|---|---|---|
|#data|采集了什么，质量如何|dataPage，state.info 与 profile 的 quality、profiles、splits|
|#window|一个预测样本如何形成|windowPage，window 的 history、used、truth、origin 和 gap|
|#training|当前 Run 训练到哪里|TrainingMonitor.render，state 的真实 batches、batch_losses、history、training_trace、device_evidence|
|#models|选中了哪个版本，可取出哪些文件|modelsPage，state.runs 与 artifact；保留失败 JSON 的脱敏下载|
|#forecast|未来三个采样点预测得怎样|forecastPage，已有权重的单窗 forecast；完整测试集生成沿用原操作|
|#evaluation|相同条件下谁的误差较小|evaluationPage，已评估 Run 的 metrics；复用既有筛选、聚合与可比性规则|

index.html 提供导航、标题、实验上下文和通知区。app.js 管理 hash、选择状态、数据请求与公共 field、card、table、facts、plot 组件。training-monitor.js 单独管理训练图表及其交互。theme.css 提供原始基础令牌，style.css 定义本站工作区，training-monitor.css 负责训练监视器局部细节。保留原有入口、接口与轮询。

## 色彩与数字

|语义|令牌|色值或用法|
|---|---|---|
|主要操作 / 实测曲线 / 深色核心区|--yl-action / --yl-observed / --yl-forest|#2B5875 / #286899 / #202F3B|
|背景 / 表面 / 分区|--yl-canvas / --yl-surface / --yl-surface-sage|#F2EFEA / #FBFAF7 / #E9EEF2|
|正文 / 次级 / 边框|--yl-text / --yl-muted / --yl-border|#152633 / #536370 / #DCDCD6|
|验证 / 预测|--yl-validation / --yl-forecast|#4C708C / #A45319|
|成功 / 警告 / 失败|--ws-success / --ws-warning / --ws-danger|#286951 / #875F2B / #93483F|

正文首选 Inter、Geist，中文回退到 Microsoft YaHei、PingFang SC；本机无相应英文字体时使用系统无衬线。Run ID、时间戳与代码使用 Geist Mono、JetBrains Mono、Consolas。页面使用等宽数字。标题 30–34px，模块 18–21px，指标 26–40px，正文 14–16px，表头和辅助文字 12–14px。无需在线加载字体。

## 布局与组件

桌面导航固定在左侧，导航链接、项目上下文、页面筛选分开呈现。低宽度切换横向导航。页内用 16px 间距、20px 内边距与一层容器表达主次。数据探索使用四列指标卡，训练与实验评估使用深蓝灰核心指标区，模型管理在列表下展开当前模型和权重文件。桌面验收视口为 1280×800、1366×768、1440×900。卡片半径 12px、控件 7px、发丝边框 1px；阴影仅用于轻微分层。表格行高至少 40px，数值对齐，长标识允许换行，选中行同时显示文字或图标。表格溢出在容器内处理。

复用 .yl-card、.facts、.tools、.plotbox、.ws-split、.ws-rail、.ws-pill。标签紧邻控件；同一模块只突出主操作。空状态说明缺少的真实输入及可行操作。归档显示只读，下一次训练配置与当前 Run 独立。错误摘要及复制保留脱敏行为。

## 图表与交互

流量统一标注「辆 / 5 分钟」。历史观测使用钢蓝，预测与滑动窗口未来目标使用琥珀，回放中的未来实测使用蓝灰虚线，验证使用蓝灰。图表阴影面积跟随真实观测。坐标标示时间或样本索引。排名条从零开始且在同一筛选范围共用尺度，排序变化同时更新标签、数字及单位。未经评估时保持空态。站点零流量与非有限值分别计数，百分比的分母是所选实验站点的流量值总数。各区间的样本比例以该区间窗口数除以总窗口数。

链接与按钮有 hover、active 和键盘 focus-visible。禁用时保留可读文字。反馈使用真实请求或已有状态。过渡默认 160ms，尊重 prefers-reduced-motion。窗口播放展示已有输入，预测回放调用已有推理，播放动画不生成实验数值。

## 设计参考

- [Linear：页面层级与导航](https://linear.app/now/behind-the-latest-design-refresh)
- [Vercel：项目上下文与导航](https://vercel.com/changelog/dashboard-navigation-redesign-rollout)
- [Vercel：键盘、反馈与动效](https://vercel.com/design/guidelines)
- [Vercel：设计文档、样式及验收](https://vercel.com/blog/how-our-agents-build-on-brand-pages-with-design-md)
- [Stripe：按业务任务组织指标和范围](https://support.stripe.com/questions/dashboard-home-page-charts-for-business-insights?locale=zh-CN)
- [Datadog：状态、时序指标与日志](https://www.datadoghq.com/products/observability/)

