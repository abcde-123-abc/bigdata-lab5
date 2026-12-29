# -*- coding: utf-8 -*-
"""电影数据分析与推荐系统 Web 可视化端（Flask + ECharts）"""
import json
import os
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'output')

app = Flask(__name__)


def load_json(name, default=None):
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        return default if default is not None else {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


DATA = {
    'summary': load_json('summary.json'),
    'rating_dist': load_json('rating_dist.json', []),
    'genre_stats': load_json('genre_stats.json', []),
    'hour_stats': load_json('hour_stats.json', []),
    'top_movies': load_json('top_movies.json', []),
    'top_popular': load_json('top_popular.json', []),
    'tuning': load_json('tuning.json', {}),
    'recs': load_json('recs.json', {}),
    'users': load_json('users.json', {}),
}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/overview')
def api_overview():
    return jsonify({k: DATA[k] for k in [
        'summary', 'rating_dist', 'genre_stats', 'hour_stats', 'top_movies', 'top_popular'
    ]})


@app.route('/api/tuning')
def api_tuning():
    return jsonify(DATA['tuning'])


@app.route('/api/recs')
def api_recs():
    try:
        uid = int(request.args.get('user_id', '1'))
    except ValueError:
        uid = 1
    topn = min(20, max(1, int(request.args.get('topn', '10'))))
    uid_str = str(uid)
    if uid_str in DATA['recs']:
        profile = DATA['users'].get(uid_str, {})
        return jsonify({
            'user_id': uid, 'is_cold_start': False, 'profile': profile,
            'recommendations': DATA['recs'][uid_str][:topn]
        })
    # 冷启动策略：无历史行为用户回退到贝叶斯加权高分热门榜
    cold_items = []
    for item in DATA['top_movies'][:topn]:
        cold_items.append({
            'movie_id': item['movie_id'], 'title': item['title'], 'genres': item['genres'],
            'pred_score': item['score']
        })
    return jsonify({
        'user_id': uid, 'is_cold_start': True,
        'profile': {'count': 0, 'avg_rating': 0, 'top_genres': [], 'history': []},
        'recommendations': cold_items
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
