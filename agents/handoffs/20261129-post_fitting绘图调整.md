## 用户

请帮我在 post_fitting.py 的 plot_obs_fit_res() 函数里改一下：

1. 115行的函数中黑色描边显示 chi2 / dof 就不要用黄色了（因为我感觉我手头这个数据的噪声不理想，就算好的拟合也不见得约化卡方趋近于一）。大小和 dof 和 chi2 的文字一致。可以采用 data_prep/plot.py 第51-53行的样式。
2. 在模型成像和光谱那一列的图像中，显示代表拟合结果参数（现在是无描边白色字）改成用描边白色字。请见326-336、537-544行。
3. 现在，第367行的for遍历光谱后，交由第436行调用_PanelPlotter.draw()，用各自当前 i 的光谱数据光谱的 vmin、vmax 画图。我想在调用之前，如果用户提供了自定的 vmin、vmax 给_PanelPlotter.draw()，画图时就按这个画；否则就按照当前的代码默认进行。这是因为我的拟合似然定义式根据的是所有光谱的数据与模型差值的绝对水平而定；而画图显示时，如不采用统一的 vmin 和 vmax 值，就无法展示这一点。

有不懂的请问我

## Codex

我先检查 `plot_obs_fit_res()`、`_PanelPlotter.draw()` 的参数和现有文字样式，再按你列的三处修改，并做一次针对性的验证。

## Codex

看到光谱面板目前在 `draw()` 内按当前观测数据计算色标上下限；我会给 `plot_obs_fit_res()` 加可选的光谱色标参数，并传给每一行光谱。未传时仍按各行原有范围显示。成像行会保持原有色标。

## Codex

三处改动已写入。现在检查自定义色标是否会在多行光谱间保持一致，以及留空时是否仍逐行取值；同时核对文字颜色、描边和字号。

## Codex

已修改 [core/post_fitting.py](/xdisk/timeifler/jiyundi/kl_binospec/core/post_fitting.py)：

- `χ²/dof` 改为黑色描边的白字，字号与 `χ²`、`dof` 一致。
- 成像和光谱模型面板中的白色参数文字加了黑色描边。
- `plot_obs_fit_res()` 新增可选参数 `spec_vmin`、`spec_vmax`。传入后，各行光谱的观测和模型面板共用指定色标；留空时仍按每行数据取值。残差面板沿用原有的对称范围规则，以 `spec_vmax` 为界。

已通过语法检查，并在项目环境中验证了自定义色标、默认色标和 `χ²/dof` 的文字样式。

## 用户

模型一列和残差一列的描边效果不太好，参数我还是想分开设置，该在哪里设置？

## Codex

目前两列文字共用 `_PanelPlotter._STROKE`，所以改描边宽度会同时影响模型参数和残差的 `χ²/dof`。我会把它拆成两组独立设置，集中放在类开头，方便你分别调整。

## Codex

已把描边拆开，并保留了你对 `χ²` 文字和光谱色标的修改。在 [post_fitting.py](/xdisk/timeifler/jiyundi/kl_binospec/core/post_fitting.py:71) 的 `_PanelPlotter` 类开头分别调整：

- `_FIT_PARAMS_STROKE`：模型列参数文字，目前描边宽度为 `2.5`。
- `_RESIDUAL_CHI2_STROKE`：残差列 `χ²` 文字，目前描边宽度为 `3`。

两组都可以各自修改 `linewidth` 和 `foreground`。已通过语法检查。

## 用户

备份交接

## Codex

我会按本会话可见的对话原文创建交接文件。文件名日期采用上次实质性修改代码的 2026-11-29，并在创建后告诉你路径。

## Codex

交接已保存到 [20261129-post_fitting绘图调整.md](/xdisk/timeifler/jiyundi/kl_binospec/agents/handoffs/20261129-post_fitting绘图调整.md)。
