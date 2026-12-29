# 基于 Spark 的电影数据分析与个性化推荐系统（实验五）

## 一、系统功能
- **数据概览**：评分总数、用户数、电影数、均分等核心指标卡片；评分分布柱状图、24小时评分集中度折线图、题材热度与口碑双轴图、热门电影 Top10 横向柱状图。
- **高分电影榜**：采用贝叶斯加权评分（考虑评分人数），支持片名/题材关键字实时过滤与柱状图联动。
- **个性化推荐**：基于 Spark MLlib ALS 矩阵分解算法生成 Top-N 推荐；支持选择用户、调整推荐数量 K、查看用户画像；支持一键模拟新用户冷启动。
- **算法调优对比**：对 ALS 的 `rank`、`regParam`、`maxIter` 进行多组对比，按验证集 RMSE 自动选优；可视化展示 RMSE 与训练耗时。

## 二、目录结构
```
bigdata-lab5/
├── generate_data.py      # 生成可复现的模拟评分数据集（10万条评分，种子固定）
├── spark_analysis.py     # PySpark 离线统计分析 + ALS 参数寻优与全量重训
├── app.py                # Flask Web 服务与 API 接口
├── templates/index.html  # 前端单页可视化界面（本地 ECharts，无需外网CDN）
├── static/               # CSS 样式与本地 echarts.min.js
├── data/                 # movies.csv 与 ratings.csv
├── output/               # 离线预计算结果 JSON（已预生成，可直接启动界面）
└── screenshots/          # 系统实际运行界面截图
```

## 三、快速运行（WSL / Ubuntu）
### 1. 安装依赖
```bash
pip3 install "flask>=2.2,<3.1" -i https://pypi.tuna.tsinghua.edu.cn/simple
# 若 pyspark 尚未安装：
pip3 install pyspark==3.5.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
# 若提示找不到 pyspark 命令，将 ~/.local/bin 加入 PATH：
echo 'export PATH=$PATH:$HOME/.local/bin' >> ~/.bashrc && source ~/.bashrc
```

### 2. 直接启动可视化系统（已内置预计算结果，秒级启动）
```bash
python3 app.py
```
在 Windows 浏览器打开：`http://localhost:5000`

### 3. 重新运行 Spark 离线分析与算法调优（可选，约1~3分钟）
```bash
# 确保 Hadoop 已启动（若使用 HDFS）或直接读取本地 data 目录
python3 spark_analysis.py --data-path data --output-dir output

# 若使用 HDFS 伪分布式路径，可先上传数据再指定 HDFS 地址：
hdfs dfs -mkdir -p /user/hadoop/lab5/data
hdfs dfs -put data/movies.csv data/ratings.csv /user/hadoop/lab5/data/
python3 spark_analysis.py --data-path hdfs://localhost:9000/user/hadoop/lab5/data --output-dir output
```
重新计算完成后刷新浏览器页面即可看到新结果。

## 四、实验实测结果
- 数据集：1000 名用户、600 部电影、100,000 条评分，平均评分 3.1997。
- 24小时评分高峰出现在 **20:00**（约 10,500 次），凌晨 4 点前后最低。
- ALS 正则化调参：初始弱正则 `regParam=0.01` 时验证集 RMSE 为 **1.2106**；调优至 `rank=8, regParam=0.15, maxIter=12` 时 RMSE 降至 **1.0527**，相对降低 **13.04%**；继续增大正则至 0.4 后 RMSE 回升至 1.1097（欠拟合）。
