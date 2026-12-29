# -*- coding: utf-8 -*-
"""生成电影评分模拟数据集（参照MovieLens格式，固定随机种子保证可复现）"""
import csv
import math
import os
import random
import time

random.seed(42)

GENRES = ['科幻', '动作', '喜剧', '爱情', '悬疑', '剧情', '动画', '奇幻', '恐怖', '纪录']
PREFIX = ['星际', '午夜', '寂静', '追光', '逆光', '迷雾', '深蓝', '荒野', '云端', '极速',
          '无尽', '猎鹰', '风暴', '幻影', '破晓', '霓虹', '暗流', '冰封', '炽热', '远行']
CORE = ['旅人', '密码', '回响', '边境', '之城', '传说', '计划', '档案', '轨迹', '恋人',
        '猎手', '钟声', '房间', '列车', '之门', '航线', '森林', '海岸', '棋局', '救赎']

def make_titles(n):
    titles = []
    for i in range(n):
        p = PREFIX[i % len(PREFIX)]
        c = CORE[(i // len(PREFIX) + i) % len(CORE)]
        suffix = '' if i < len(PREFIX) * len(CORE) else ' %d' % (i // (len(PREFIX) * len(CORE)) + 1)
        titles.append(p + c + suffix)
    random.shuffle(titles)
    return titles

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, 'data')
    os.makedirs(data_dir, exist_ok=True)

    n_movies = 600
    titles = make_titles(n_movies)
    movies = []
    for mid in range(1, n_movies + 1):
        k = random.choices([1, 2, 3], weights=[0.45, 0.45, 0.10])[0]
        gs = random.sample(GENRES, k)
        year = random.randint(1985, 2025)
        # Zipf类 popularity，少数热门电影获得更多评分
        pop = 1.0 / math.pow(mid, 0.65) * random.uniform(0.7, 1.4)
        movies.append((mid, titles[mid - 1], '|'.join(gs), year, pop))

    # 每个用户具有2~4个偏好题材
    users = {}
    for uid in range(1, 1001):
        fav = random.sample(GENRES, random.randint(2, 4))
        users[uid] = set(fav)

    # 电影权重结合用户题材偏好与热度
    hour_weights = [0.3, 0.2, 0.15, 0.1, 0.1, 0.2, 0.4, 0.7, 1.0, 1.2, 1.1, 1.0,
                    1.2, 1.1, 1.0, 1.0, 1.3, 1.9, 2.8, 3.5, 3.8, 3.2, 2.0, 1.0]
    hour_cum = []
    s = sum(hour_weights)
    acc = 0.0
    for w in hour_weights:
        acc += w / s
        hour_cum.append(acc)

    def sample_hour():
        r = random.random()
        for h, c in enumerate(hour_cum):
            if r <= c:
                return h
        return 23

    base_ts = 1767225600  # 2026-01-01 00:00:00
    ratings = []
    # 保证每个用户至少有30次评分，总数10万条
    per_user_base = 30
    for uid in range(1, 1001):
        fav = users[uid]
        for _ in range(per_user_base):
            # 80%概率从偏好题材中选片，20%概率随机探索
            pool = [m for m in movies if fav.intersection(m[2].split('|'))] if random.random() < 0.8 else movies
            weights = [m[4] for m in pool]
            m = random.choices(pool, weights=weights, k=1)[0]
            overlap = len(fav.intersection(m[2].split('|')))
            mean_score = 2.5 + 0.65 * overlap + (0.25 if m[4] > 0.04 else 0)
            rating = max(1, min(5, int(round(random.gauss(mean_score, 0.85)))))
            day = random.randint(0, 29)
            hour = sample_hour()
            minute = random.randint(0, 59)
            ts = base_ts + day * 86400 + hour * 3600 + minute * 60
            ratings.append((uid, m[0], rating, ts))

    # 补足至100000条
    while len(ratings) < 100000:
        uid = random.randint(1, 1000)
        fav = users[uid]
        pool = [m for m in movies if fav.intersection(m[2].split('|'))] if random.random() < 0.8 else movies
        weights = [m[4] for m in pool]
        m = random.choices(pool, weights=weights, k=1)[0]
        overlap = len(fav.intersection(m[2].split('|')))
        mean_score = 2.5 + 0.65 * overlap
        rating = max(1, min(5, int(round(random.gauss(mean_score, 0.85)))))
        day = random.randint(0, 29)
        hour = sample_hour()
        ts = base_ts + day * 86400 + hour * 3600 + random.randint(0, 3599)
        ratings.append((uid, m[0], rating, ts))

    random.shuffle(ratings)
    # 去除同一用户对同一电影的重复评分（模拟真实场景），去重后不足则补充
    seen = set()
    dedup = []
    for r in ratings:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            dedup.append(r)
    while len(dedup) < 100000:
        uid = random.randint(1, 1000)
        mid = random.randint(1, n_movies)
        if (uid, mid) in seen:
            continue
        seen.add((uid, mid))
        rating = random.choices([1, 2, 3, 4, 5], weights=[0.1, 0.15, 0.25, 0.3, 0.2])[0]
        ts = base_ts + random.randint(0, 29 * 86400)
        dedup.append((uid, mid, rating, ts))
    dedup = dedup[:100000]

    with open(os.path.join(data_dir, 'movies.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['movie_id', 'title', 'genres', 'release_year'])
        for m in movies:
            w.writerow(m[:4])
    with open(os.path.join(data_dir, 'ratings.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['user_id', 'movie_id', 'rating', 'timestamp'])
        for r in dedup:
            w.writerow(r)
    print('生成完成：600部电影，1000名用户，%d条评分记录' % len(dedup))

if __name__ == '__main__':
    main()
