# -*- coding: utf-8 -*-
"""
基于 PySpark 的电影评分统计分析与 ALS 个性化推荐系统（离线计算端）
功能：数据统计指标、评分分布、题材统计、24小时活跃度、贝叶斯高分榜、
      ALS多组超参数RMSE对比寻优、全量模型重训与Top-N推荐、输出JSON供Web界面读取。
"""
import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator


def write_json(out_dir, name, obj):
    path = os.path.join(out_dir, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print('[Saved] %s' % path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', default='data', help='本地目录或HDFS目录，内含movies.csv和ratings.csv')
    parser.add_argument('--output-dir', default='output')
    parser.add_argument('--shuffle-partitions', type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    spark = (SparkSession.builder
             .appName('MovieRatingAnalysisAndALS')
             .master('local[2]')
             .config('spark.driver.host', '127.0.0.1')
             .config('spark.driver.bindAddress', '127.0.0.1')
             .config('spark.driver.memory', '2g')
             .config('spark.sql.shuffle.partitions', str(args.shuffle_partitions))
             .config('spark.sql.session.timeZone', 'UTC')
             .getOrCreate())
    spark.sparkContext.setLogLevel('WARN')
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    movies = spark.read.option('header', True).csv(args.data_path.rstrip('/') + '/movies.csv')
    ratings = spark.read.option('header', True).csv(args.data_path.rstrip('/') + '/ratings.csv')
    movies = movies.withColumn('movie_id', F.col('movie_id').cast('int'))
    ratings = (ratings.withColumn('user_id', F.col('user_id').cast('int'))
                     .withColumn('movie_id', F.col('movie_id').cast('int'))
                     .withColumn('rating', F.col('rating').cast('double'))
                     .withColumn('timestamp', F.col('timestamp').cast('long')))
    ratings.cache()

    total_ratings = ratings.count()
    user_count = ratings.select('user_id').distinct().count()
    movie_count = ratings.select('movie_id').distinct().count()
    avg_rating = round(ratings.agg(F.avg('rating')).first()[0], 4)
    print('评分总数=%d, 用户数=%d, 电影数=%d, 平均分=%.4f' % (total_ratings, user_count, movie_count, avg_rating))

    # 1. 评分分布
    rating_dist_rows = ratings.groupBy('rating').count().orderBy('rating').collect()
    rating_dist = [{'rating': int(r['rating']), 'count': r['count'],
                    'pct': round(r['count'] * 100.0 / total_ratings, 2)} for r in rating_dist_rows]
    write_json(out_dir, 'rating_dist.json', rating_dist)

    # 2. 题材维度统计（一部电影可属于多个题材，按explode展开）
    exploded = movies.withColumn('genre', F.explode(F.split(F.col('genres'), '\\|')))
    genre_rows = (ratings.join(exploded.select('movie_id', 'genre'), 'movie_id')
                  .groupBy('genre')
                  .agg(F.count('*').alias('count'), F.round(F.avg('rating'), 3).alias('avg_rating'))
                  .orderBy(F.col('count').desc()).collect())
    genre_stats = [{'genre': r['genre'], 'count': r['count'], 'avg_rating': float(r['avg_rating'])} for r in genre_rows]
    write_json(out_dir, 'genre_stats.json', genre_stats)

    # 3. 24小时访问/评分集中度
    hour_rows = (ratings.withColumn('hour', F.hour(F.from_unixtime(F.col('timestamp'))))
                 .groupBy('hour').count().collect())
    hour_map = {r['hour']: r['count'] for r in hour_rows}
    hour_stats = [{'hour': h, 'count': hour_map.get(h, 0)} for h in range(24)]
    write_json(out_dir, 'hour_stats.json', hour_stats)
    peak_hour = max(hour_stats, key=lambda x: x['count'])['hour']

    # 4. 贝叶斯加权电影榜（避免评分人数极少的影片占据榜首）
    movie_stats = (ratings.groupBy('movie_id')
                   .agg(F.count('*').alias('count'), F.avg('rating').alias('avg_rating'))
                   .join(movies, 'movie_id'))
    C = ratings.agg(F.avg('rating')).first()[0]
    m_threshold = 50
    top_df = (movie_stats.withColumn('score',
              (F.col('count') / (F.col('count') + m_threshold)) * F.col('avg_rating')
              + (m_threshold / (F.col('count') + m_threshold)) * C)
              .orderBy(F.col('score').desc()).limit(60).collect())
    top_movies = [{'movie_id': r['movie_id'], 'title': r['title'], 'genres': r['genres'],
                   'count': r['count'], 'avg_rating': round(float(r['avg_rating']), 3),
                   'score': round(float(r['score']), 3)} for r in top_df]
    write_json(out_dir, 'top_movies.json', top_movies)

    pop_rows = (movie_stats.orderBy(F.col('count').desc()).limit(15).collect())
    top_popular = [{'movie_id': r['movie_id'], 'title': r['title'], 'genres': r['genres'],
                    'count': r['count'], 'avg_rating': round(float(r['avg_rating']), 3)} for r in pop_rows]
    write_json(out_dir, 'top_popular.json', top_popular)

    # 5. ALS 超参数对比与寻优（80%训练集，20%验证集）
    train_df, test_df = ratings.randomSplit([0.8, 0.2], seed=42)
    train_df.cache()
    test_df.cache()
    print('训练集样本数=%d, 验证集样本数=%d' % (train_df.count(), test_df.count()))

    configs = [
        {'name': '初始参数(弱正则)', 'rank': 10, 'regParam': 0.01, 'maxIter': 10},
        {'name': '调参方案A', 'rank': 10, 'regParam': 0.05, 'maxIter': 10},
        {'name': '调参方案B', 'rank': 10, 'regParam': 0.1, 'maxIter': 10},
        {'name': '调参方案C(最优)', 'rank': 8, 'regParam': 0.15, 'maxIter': 12},
        {'name': '对比方案D(过强正则)', 'rank': 5, 'regParam': 0.4, 'maxIter': 15},
    ]
    evaluator = RegressionEvaluator(metricName='rmse', labelCol='rating', predictionCol='prediction')
    tuning_results = []
    for idx, cfg in enumerate(configs):
        ts = time.time()
        als = ALS(maxIter=cfg['maxIter'], regParam=cfg['regParam'], rank=cfg['rank'],
                  userCol='user_id', itemCol='movie_id', ratingCol='rating',
                  seed=42, coldStartStrategy='drop')
        model = als.fit(train_df)
        preds = model.transform(test_df)
        rmse = evaluator.evaluate(preds)
        cost = time.time() - ts
        tuning_results.append({
            'index': idx, 'name': cfg['name'], 'rank': cfg['rank'],
            'regParam': cfg['regParam'], 'maxIter': cfg['maxIter'],
            'rmse': round(rmse, 4), 'time_sec': round(cost, 2)
        })
        print('%s -> RMSE=%.4f, 耗时=%.2fs' % (cfg['name'], rmse, cost))

    best = min(tuning_results, key=lambda x: x['rmse'])
    baseline = tuning_results[0]
    improvement = round((baseline['rmse'] - best['rmse']) / baseline['rmse'] * 100.0, 2)
    print('最优方案: %s, RMSE相对基础参数降低 %.2f%%' % (best['name'], improvement))

    # 6. 使用最优超参数在全部数据上重训推荐模型
    best_model = ALS(maxIter=best['maxIter'], regParam=best['regParam'], rank=best['rank'],
                     userCol='user_id', itemCol='movie_id', ratingCol='rating',
                     seed=42, coldStartStrategy='drop').fit(ratings)

    movie_map = {r['movie_id']: (r['title'], r['genres'])
                 for r in movies.collect()}
    recs_df = best_model.recommendForAllUsers(20).collect()
    recs = {}
    rec_movie_set = set()
    for row in recs_df:
        uid = int(row['user_id'])
        items = []
        for item in row['recommendations']:
            mid = int(item['movie_id'])
            pred = float(item['rating'])
            title, genres = movie_map.get(mid, ('未知电影', ''))
            items.append({'movie_id': mid, 'title': title, 'genres': genres,
                          'pred_score': round(min(5.0, max(1.0, pred)), 3)})
            rec_movie_set.add(mid)
        recs[str(uid)] = items
    write_json(out_dir, 'recs.json', recs)
    best_coverage = round(len(rec_movie_set) * 100.0 / len(movie_map), 2)

    # 计算用户画像（历史高分电影与偏好题材）
    user_agg = ratings.groupBy('user_id').agg(F.count('*').alias('cnt'), F.avg('rating').alias('avg'))
    user_info = {str(r['user_id']): {'count': int(r['cnt']), 'avg_rating': round(float(r['avg']), 2)} for r in user_agg.collect()}
    user_genre_rows = (ratings.join(exploded.select('movie_id', 'genre'), 'movie_id')
                       .groupBy('user_id', 'genre').count().collect())
    ug = defaultdict(list)
    for r in user_genre_rows:
        ug[int(r['user_id'])].append((r['genre'], r['count']))
    history_rows = (ratings.join(movies.select('movie_id', 'title'), 'movie_id')
                    .orderBy(F.col('user_id'), F.col('rating').desc()).collect())
    hist_map = defaultdict(list)
    for r in history_rows:
        lst = hist_map[int(r['user_id'])]
        if len(lst) < 6 and all(h['title'] != r['title'] for h in lst):
            lst.append({'title': r['title'], 'rating': float(r['rating'])})
    for uid_str, info in user_info.items():
        uid = int(uid_str)
        info['top_genres'] = [g for g, _ in sorted(ug.get(uid, []), key=lambda x: -x[1])[:4]]
        info['history'] = hist_map.get(uid, [])[:6]
    write_json(out_dir, 'users.json', user_info)

    summary = {
        'total_ratings': total_ratings, 'user_count': user_count, 'movie_count': movie_count,
        'avg_rating': avg_rating, 'genre_count': len(genre_stats), 'peak_hour': peak_hour,
        'best_name': best['name'], 'best_rmse': best['rmse'], 'baseline_rmse': baseline['rmse'],
        'rmse_improvement': improvement, 'best_coverage': best_coverage,
        'total_time_sec': round(time.time() - t0, 2)
    }
    write_json(out_dir, 'summary.json', summary)
    write_json(out_dir, 'tuning.json', {
        'results': tuning_results, 'best_index': best['index'],
        'improvement_pct': improvement, 'best_coverage': best_coverage,
        'train_count': int(train_df.count()), 'test_count': int(test_df.count())
    })
    print('全部离线分析完成，总耗时 %.2f 秒' % (time.time() - t0))
    spark.stop()


if __name__ == '__main__':
    main()
