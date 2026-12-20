# 数据说明

平台独立生成的小规模教学合成数据；用于练习数据流程、建模与评价，分数不代表真实公开基准表现。 nodes.csv含公开节点特征，edges.csv为无测试标签的公开图结构。允许使用训练与测试节点的公开特征进行传导式学习，不能使用隐藏标签。

来源：平台原创教学合成数据

train.csv 有 target，test.csv 没有 target。评分用的真实标签仅保存在服务器。sample_submission.csv 是训练集均值/多数类参考提交，页面参考分对应此文件。baseline.py / baseline.ipynb 是可进一步对比的kNN起点，在本地运行并生成 submission.csv。缺失值、标准化和调参只使用训练集。
