import networkx as nx
import matplotlib.pyplot as plt
import json

# 使用 json.load() 加载文件内容
with open("TwiBot-20_sample.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# 查看第一个用户的数据
print(data[0])
# 创建一个有向图
graph = nx.DiGraph()

# 边的存储列表
edges = []

# 遍历每个用户，提取关系
for user in data:
    user_id = user['ID']
    neighbors = user['neighbor']
    if neighbors:
        # 记录 following 关系 (user_id -> following_id)
        for following_id in neighbors['following']:
            edges.append((user_id, following_id))
        
        # 记录 follower 关系 (follower_id -> user_id)
        for follower_id in neighbors['follower']:
            edges.append((follower_id, user_id))

# 将边添加到图中
graph.add_edges_from(edges)

# 保存边的信息到 txt 文件
with open("graph_edges.txt", "w") as file:
    file.write("A\tB\n")  # 写入表头
    for edge in edges:
        file.write(f"{edge[0]}\t{edge[1]}\n")

# 绘制网络图
plt.figure(figsize=(12, 12))
pos = nx.spring_layout(graph, seed=42)  # 使用 spring 布局
nx.draw(
    graph,
    pos,
    with_labels=False,
    node_size=50,
    font_size=8,
    node_color="skyblue",
    edge_color="gray",
    arrowsize=10
)
plt.title("User Relationship Network", fontsize=16)
plt.show()