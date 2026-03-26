import pickle
import numpy as np
import re
import scipy.sparse as sp
import os
from collections import defaultdict, deque
# import jieba

# Use relative path based on current file location
_current_dir = os.path.dirname(os.path.abspath(__file__))
_default_path = os.path.join(_current_dir, "data", "dataset", "twitter15")
file_path = os.path.join(_default_path, "dev.pkl")

def set_relation_weights_to_one(relation_matrix):
    """
    将关系矩阵中的所有系数（权重值）设置为1
    
    参数:
        relation_matrix: scipy.sparse.coo_matrix 类型的关系矩阵
    
    返回:
        scipy.sparse.coo_matrix: 所有权重都为1的关系矩阵
    """
    # 确保输入是COO格式
    if not isinstance(relation_matrix, sp.coo_matrix):
        relation_matrix = relation_matrix.tocoo()
    ones_data = np.ones_like(relation_matrix.data)
    new_relation = sp.coo_matrix(
        (ones_data, (relation_matrix.row, relation_matrix.col)),
        shape=relation_matrix.shape,
        dtype=np.float32  
    )
    return new_relation

def build_graph_from_coo(matrix, is_directed=False):
    """从COO矩阵构建图的邻接表表示"""
    graph = defaultdict(list)
    # 遍历所有非零元素，构建邻接表
    for i, j in zip(matrix.row, matrix.col):
        if i != j:  # 忽略自环
            graph[i].append(j)
            if not is_directed:  # 无向图添加反向边
                graph[j].append(i)
    return graph

def bfs_with_levels(graph, start):
    """
    执行BFS并记录每个节点的层次
    返回: 字典 {节点: 层次}
    """
    levels = {}
    queue = deque()
    queue.append((start, 0)) 
    visited = set()
    max_level = 0
    
    while queue:
        node, level = queue.popleft()
        if node not in visited:
            visited.add(node)
            levels[node] = level
            for neighbor in graph.get(node, []):
                if neighbor not in visited:
                    queue.append((neighbor, level + 1))
                    if level + 1 > max_level:
                        max_level = level + 1
    
    return levels


def calculate_layer_average_degrees(adj_matrix, start_node=0, is_directed=False):
    """计算DFS各层节点的平均度数"""
    # 1. 计算所有节点的度数
    node_degrees = adj_matrix.sum(axis=1).A1  # 每行求和得到度数
    graph = build_graph_from_coo(adj_matrix, is_directed)
    # print(graph)
    node_levels = bfs_with_levels(graph, start_node)
    # print(node_levels)
    
    if not node_levels:
        return {}
    level_nodes = defaultdict(list)
    for node, level in node_levels.items():
        level_nodes[level].append(node)
    level_averages = {}
    for level, nodes in level_nodes.items():
        # print(level)
        total_degree = sum(node_degrees[node] for node in nodes)
        level_averages[level] = total_degree / len(nodes)
    return dict(sorted(level_averages.items()))


def calculate_average_degree(adj_matrix):
    """
    计算网络的平均度数
    
    参数:
        adj_matrix: scipy.sparse.coo_matrix 类型的邻接矩阵
    
    返回:
        float: 平均度数
    """
    # 计算每个节点的度数（每行非零元素的数量）
    node_degrees = adj_matrix.sum(axis=1).A1  # A1将矩阵转换为一维数组
    average_degree = node_degrees.mean()
    return average_degree


dic = {
    'non-rumor': 0,   # Non-rumor   NR
    'false': 1,   # false rumor    FR
    'unverified': 2,  # unverified tweet  UR
    'true': 3,    # debunk rumor  TR
}

def build_symmetric_adjacency_matrix(edges, shape):
    def normalize_adj(mx):
        """Row-normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv_sqrt = np.power(rowsum, -0.5).flatten()
        r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
        r_mat_inv_sqrt = sp.diags(r_inv_sqrt)
        return mx.dot(r_mat_inv_sqrt).transpose().dot(r_mat_inv_sqrt)

    adj = sp.coo_matrix((edges[:, 2], (edges[:, 0], edges[:, 1])), shape=shape, dtype=np.float32)
    # build symmetric adjacency matrix
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = normalize_adj(adj + sp.eye(adj.shape[0]))
    return adj.tocoo()


def clean_str_cut(string, task):
    """
    Tokenization/string cleaning for all datasets except for SST.
    Original taken from https://github.com/yoonkim/CNN_sentence/blob/master/process_data.py
    """
    if task != "weibo":
        string = re.sub(r"[^A-Za-z0-9(),!?#@\'\`]", " ", string)
        string = re.sub(r"\'s", " \'s", string)
        string = re.sub(r"\'ve", " \'ve", string)
        string = re.sub(r"n\'t", " n\'t", string)
        string = re.sub(r"\'re", " \'re", string)
        string = re.sub(r"\'d", " \'d", string)
        string = re.sub(r"\'ll", " \'ll", string)

    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", " \( ", string)
    string = re.sub(r"\)", " \) ", string)
    string = re.sub(r"\?", " \? ", string)
    string = re.sub(r"\s{2,}", " ", string)

    words = list(jieba.cut(string.strip().lower())) if task == "weibo" else string.strip().lower().split()
    return words

def preprocess_twitter15(file_path):
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        print(f"数据类型: {type(data)}")
        print(f"数据长度: {len(data) if isinstance(data, (list, dict)) else 'N/A'}")
        if isinstance(data, list) and len(data) > 0:
            print("前3项数据示例:")
            for item in data[:3]:
                print(item)
                print("---")
        elif isinstance(data, dict):
            print("前3个键值对示例:")
            for key, value in list(data.items())[:3]:
                print(f"{key}:")
                print("---")

    except FileNotFoundError:
        print(f"错误: 文件 '{file_path}' 不存在")
    except Exception as e:
        print(f"读取文件时发生错误: {str(e)}")

# preprocess_twitter15()  # Example: preprocess_twitter15(os.path.join(_default_path, "dev.pkl"))
root_path = _default_path
file_name = "twitter15"

X_tids = []
X_uids = []
with open(root_path + file_name +".train", 'r', encoding='utf-8') as input:
    X_train_tid, X_train_content, y_train = [], [], []
    for line in input.readlines():
        tid, content, label = line.strip().split("\t")
        X_tids.append(tid)
        X_train_tid.append(tid)
        X_train_content.append(clean_str_cut(content, file_name))
        y_train.append(dic[label])

with open(root_path + file_name +".dev", 'r', encoding='utf-8') as input:
    X_dev_tid, X_dev_content, y_dev = [], [], []
    for line in input.readlines():
        tid, content, label = line.strip().split("\t")
        X_tids.append(tid)
        X_dev_tid.append(tid)
        X_dev_content.append(clean_str_cut(content, file_name))
        y_dev.append(dic[label])

with open(root_path + file_name +".test", 'r', encoding='utf-8') as input:
    X_test_tid, X_test_content, y_test = [], [], []
    for line in input.readlines():
        tid, content, label = line.strip().split("\t")
        X_tids.append(tid)
        X_test_tid.append(tid)
        X_test_content.append(clean_str_cut(content, file_name))
        y_test.append(dic[label])

with open(root_path + file_name +"_graph.txt", 'r', encoding='utf-8') as input:
    relation = []
    for line in input.readlines():
        tmp = line.strip().split()
        src = tmp[0]
        X_uids.append(src)

        for dst_ids_ws in tmp[1:]:
            dst, w = dst_ids_ws.split(":")
            X_uids.append(dst)
            relation.append([src, dst, w])

X_id = list(set(X_tids + X_uids))
num_node = len(X_id)
# print(num_node)
X_id_dic = {id:i for i, id in enumerate(X_id)}

relation = np.array([[X_id_dic[tup[0]], X_id_dic[tup[1]], tup[2]] for tup in relation])
relation = build_symmetric_adjacency_matrix(relation, shape=(num_node, num_node))
relation = set_relation_weights_to_one(relation)
# print(type(relation))
# print(relation)
a=calculate_layer_average_degrees(relation)
print(a)


X_train_tid = np.array([X_id_dic[tid] for tid in X_train_tid])
X_dev_tid = np.array([X_id_dic[tid] for tid in X_dev_tid])
X_test_tid = np.array([X_id_dic[tid] for tid in X_test_tid])
