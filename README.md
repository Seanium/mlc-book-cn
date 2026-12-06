# MLC：机器学习编译（Machine Learning Compilation 中文双版本）

基于陈天奇团队开源课程 [Machine Learning Compilation](https://book.mlc.ai/)（[mlc-ai/mlc-en](https://github.com/mlc-ai/mlc-en)）构建的中文双版本学习站，逐页覆盖全部 7 大章与所有配套习题/端到端编译作业（12 节 / 双版本共 24 页），保留全部 36 张原版架构图与完整可运行 TVMScript/Relax 代码，并配备 TensorIR Schedule 变换与 GPU 线程绑定交互实验室。

## 在线阅读

- 交互精学版：https://seanium.github.io/mlc-book-cn/guide/
- 完整译文版：https://seanium.github.io/mlc-book-cn/

## 章节目录（12 节 / 双版本共 24 页）

- Part 0：总览与机器学习编译全景
- Ch 1：机器学习编译导论与核心抽象
- Ch 2（上/中/下）：张量程序抽象（TensorIR）、Schedule 循环变换案例剖析、TensorIR 专项习题精解
- Ch 3（上/下）：端到端模型执行（Relax IRModule）、端到端编译实战作业精解
- Ch 4：自动程序优化与 MetaSchedule 搜索
- Ch 5：与主流 ML 框架集成（PyTorch FX / ONNX / 外部算子库）
- Ch 6（上/下）：GPU 硬件加速（线程绑定与向量化、Shared Memory 分块与张量核心）
- Ch 7：计算图优化、模式匹配与算子融合

## 本地构建

```bash
npm install
npm run build
```

静态输出目录为 `docs/`，可直接通过 GitHub Pages 部署。
