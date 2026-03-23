import os
import torch
import numpy as np
import pandas as pd
import argparse
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score

class MultiLayerPerceptron(torch.nn.Module):
    def __init__(self, input_dim, embed_dims, dropout, output_layer=True):
        '''
        初始化MLP结构
        Args:
            input_dim:输入特征维度
            embed_dims(list of int):一个列表，定义每一层隐藏层的神经元数量。
            dropout(float):Dropout层的概率，用于防止过拟合
            output_layer(bool,optional):是否在最后添加一个输出层。
                                        默认为True,此时最后一层是一个输出维度为1的线性层，用于预测任务
                                        若为False，则最后一层是ReLU激活层
        '''
        super().__init__()
        layers = list()  # 用于存放所有要构建的层

        for embed_dim in embed_dims:  # 遍历定义每一层维度
            layers.append(torch.nn.Linear(input_dim, embed_dim))
            # 移除BatchNorm1d,小型推荐任务中会导致不稳定
            layers.append(torch.nn.ReLU())
            layers.append(torch.nn.Dropout(p=dropout))
            input_dim = embed_dim
        if output_layer:
            # 将最后一层隐藏层的特征压缩为1个数值（通常代表未经过 Sigmoid 的预测分数/Logit）
            layers.append(torch.nn.Linear(input_dim, 1))

        # 使用nn.Sequential将列表中的所有层打包成一个可以按照顺序执行的Pytorch块
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        """
            前向传播函数
            参数:
                x (Tensor): 输入的数据张量，形状通常为 [batch_size, input_dim]
            返回:
                Tensor: MLP 处理后的输出张量
        """
        return self.mlp(x)

def get_args():
    """
    解析命令行参数
    """
    # 1创建一个解析器对象，用来接收和处理终端传来的参数
    parser = argparse.ArgumentParser()
    # ---数据路径配置---
    parser.add_argument('--train_path', default='./datahub/taobaoAd/process/train.csv', help="训练数据集路径")
    parser.add_argument('--test_path', default='./datahub/taobaoAd/process/test.csv', help="测试集/验证集数据的路径")
    # --- 模型训练核心超参数 (Hyperparameters) ---
    # type=int 强制规定输入的值必须是整数
    # bsz (Batch Size): 每次喂给模型多少条数据。512 是一个中等大小，显存不够可以调小，想跑快点可以调大。
    parser.add_argument('--bsz', type=int, default=512, help="Batch Size 批大小")
    # 决定每个 Epoch 开始前是否把数据顺序打乱。推荐为 1 (True)，这能防止模型记住数据的顺序，提高泛化能力。
    parser.add_argument('--shuffle', type=int, default=1, help="是否打乱训练数据 (1: 是, 0: 否)")
    # epoch: 整个训练集要被模型反复看多少遍。这里默认只跑 1 遍（可能是为了快速跑通代码测试）。
    parser.add_argument('--epoch', type=int, default=1, help="总训练轮数")
    # lr (Learning Rate): 学习率。决定了模型每次更新权重的步子迈多大。0.0005 对 Adam 优化器来说是个比较温和的初始值。
    parser.add_argument('--lr', type=float, default=0.0005, help="初始学习率")
    # weight_decay: 权重衰减（即 L2 正则化）。防止模型学得太“死”（过拟合），通过惩罚过大的权重参数来让模型更平滑。
    parser.add_argument('--weight_decay', type=float, default=1e-5, help="L2 正则化系数")

    # --- 运行环境配置 ---
    # 指定计算发生在哪里。如果有显卡一般在终端传 '--device cuda'，默认使用 CPU。
    parser.add_argument('--device', default='cpu', help="运行设备 ('cpu' 或 'cuda')")
    # seed: 随机种子。深度学习里有很多随机操作（如网络初始化、打乱数据）。
    # 固定种子（如 2024）能保证每次运行代码得到的结果一模一样，方便排查 Bug 和对比实验。
    parser.add_argument('--seed', type=int, default=2024, help="全局随机种子，确保实验可复现")
    # 2. 收集并解析所有的参数
    args = parser.parse_args()
    # 将打包好的参数对象返回，后续代码可以通过 args.lr, args.bsz 这样的方式调用
    return args

class DINDataLoaders(object):
    """
    数据加载管理类，负责读取 train.csv 和 test.csv、进行特征工程（归一化、编码映射），
    并最终创建 PyTorch 的 DataLoader 供模型训练和测试使用。
    """
    def __init__(self, train_path, test_path, device, bsz=2048, shuffle=True):
        # --- 1. 读取原始数据 ---
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # 清除列名中可能存在的多余空格，防止引发KeyError
        for df in [train_df, test_df]:
            df.columns = [c.strip() for c in df.columns]
            # 确保两个目标标签（点击和购买）的数据类型是整数，方便后续计算Loss
            if 'clk_label' in df.columns:
                df['clk_label'] = df['clk_label'].astype(int)
            if 'pay_label' in df.columns:
                df['pay_label'] = df['pay_label'].astype(int)

        # --- 2. 定义特征列 ---
        # cat_cols: 分类/离散特征（用户ID,商品ID, 性别， 年龄段）
        cat_cols = ['user_id','item_id','cms_segid','cms_group_id','final_gender_code','age_level',
                    'pvalue_level','shopping_level','occupation','new_user_class_level','cate_id',
                    'campaign_id','customer','brand']
        # 过滤掉数据集中实际不存在的列，增加代码的鲁棒性
        cat_cols = [c for c in cat_cols if c in train_df.columns]

        # ctn_cols: 连续/数值特征（如价格）
        ctn_cols = ['price']
        ctn_cols = [c for c in ctn_cols if c in train_df.columns]

        # 对连续特征进行 Z-score 归一化处理（变成均值为0，标准差为1的分布）
        # 核心细节：计算均值和标准差时，必须【只使用训练集】的数据，然后再应用到测试集上。
        # 如果把测试集混进来一起算均值，会导致“数据穿越/泄露 (Data Leakage)”。
        for c in ctn_cols:
            mean = train_df[c].mean()
            std = train_df[c].std() + 1e-9  # 加 1e-9 是为了防止标准差为 0 导致除零错误
            train_df[c] = (train_df[c] - mean) / std
            test_df[c] = (test_df[c] - mean) / std

        # --- 3. 处理历史行为序列 ---
        # 找出用户最近点击的 5 个商品 ID
        seq_base = 'hist_seq'
        hist_cols = [c for c in ['hist_item_1', 'hist_item_2', 'hist_item_3', 'hist_item_4', 'hist_item_5'] if
                     c in train_df.columns]
        seq_cols = []
        if len(hist_cols) > 0:
            # 将列名统一重命名为 hist_seq_1, hist_seq_2 等，方便后续打包提取
            seq_cols = [seq_base + '_' + str(i + 1) for i in range(len(hist_cols))]
            for df in [train_df, test_df]:
                for i, hc in enumerate(hist_cols):
                    df[seq_cols[i]] = df[hc]

        # --- 4. 构建统一的 item_id 编码器（词表） ---
        # 💡 为什么要合并 train 和 test？
        # 防止测试集中出现训练集中没见过的商品 ID。把它们拼在一起统计，保证所有商品都有一个唯一的整数 ID。
        all_item_ids = pd.concat([train_df['item_id'], test_df['item_id']]).fillna(-1).astype(float).astype(int)
        item_unique = sorted(all_item_ids.unique().tolist())
        # 构建映射字典。注意：索引从 i+1 开始！因为 0 通常被保留用作 Padding（表示序列中没有商品的位置）
        item_map = {v: i + 1 for i, v in enumerate(item_unique)}

        # --- 5. 构建其他分类特征的编码器 (Encoders) ---

        # encoders 是一个大字典，用来保存所有特征的“翻译字典”。
        # 格式类似：{'gender': {1: 0, 2: 1}, 'user_id': {185015: 0, ...}}
        encoders = {}

        # description 是特征的“结构图纸”。
        # 它会传递给后方的 DINModel，告诉模型一共需要建立多少个 Embedding 层，每个层的大小是多少。
        description = []

        # 遍历所有定义好的离散类别特征列 (如 user_id, item_id, gender 等)
        for c in cat_cols:

            # 针对目标商品 item_id 的特殊处理：
            if c == 'item_id':
                # 因为在前面的代码中，为了配合历史序列 (hist_seq) 的 0 值 Padding 操作，
                # 我们已经专门为 item_id 建立过从 1 开始的映射字典 (item_map)
                encoders[c] = item_map
                # 词表大小需要 +1，因为字典里的索引是从 1 开始的，我们要把 0 号位置也算入词表总容量中
                size = len(item_map) + 1

                # 针对其他普通分类特征（如 user_id, 性别，职业等）的处理：
            else:
                # 💡 极其重要：基于全量数据（训练集 + 测试集）构建词表
                # 如果只用训练集构建，当测试集中出现新用户时，模型就会报 KeyError (查无此人)。
                all_vals = pd.concat([train_df[c], test_df[c]])

                # 数据清洗：缺失值填充为 -1，并强制转换为整数格式
                all_vals = all_vals.fillna(-1).astype(float).astype(int)

                # 提取当前特征所有的唯一取值，并从小到大排序
                uniq = sorted(list(all_vals.unique()))

                # 使用字典推导式构建映射字典。
                # enumerate 会自动生成 0, 1, 2... 的连续索引。
                # 比如 uniq 是 [-1, 10, 20]，映射后就是 {-1: 0, 10: 1, 20: 2}
                enc = {v: i for i, v in enumerate(uniq)}

                # 将建好的字典存入 encoders 大字典中备用
                encoders[c] = enc
                # 词表大小就是该特征所有不同取值的总个数
                size = len(enc)

            # 记录当前特征的配置信息，打包成元组追加到图纸中
            # 格式为：(特征名称, 该特征的词表大小, 'spr')
            # 'spr' 是 sparse (稀疏/离散) 的缩写，模型拿到 'spr' 就知道要为它创建一个 Embedding 层
            description.append((c, size, 'spr'))

        # --- 记录连续特征信息 (Continuous Features) ---
        for c in ctn_cols:
            # 遍历所有的连续特征（比如 'price' 商品价格）
            # 连续特征不需要去查词表，它本身就是一个有大小意义的实数（比如价格 160.0）。
            # 所以它的特征维度（size）固定为 1。
            # 'ctn' 是 continuous（连续的）的缩写，模型看到这个标记，就不会给它建 Embedding 层，
            # 而是直接把它当作一个数值特征拼接到最终的输入向量里。
            description.append((c, 1, 'ctn'))

        # --- 记录序列特征信息 (Sequence/Historical Features) ---
        if len(hist_cols) > 0:
            # 如果数据集中存在用户的历史点击记录（比如 hist_item_1 到 5）
            # seq_base 就是我们前面统一改好的前缀名字：'hist_seq'
            # 💡 极其关键的一步：序列的词表大小必须和目标商品 (item_id) 的大小完全一致！
            # 就是 len(item_map) + 1。因为用户历史点击的，也是这些商品。
            # 'seq' 是 sequence（序列）的缩写，模型看到这个标记，就知道要为它开启 Attention (注意力) 计算。
            description.append((seq_base, len(item_map) + 1, 'seq'))

        # --- 记录标签信息 (Labels) ---
        # 告诉模型我们需要预测哪些目标。
        # 'clk_label' 是点击标签，'pay_label' 是购买标签。
        # 这里的 2 代表这是一个二分类任务（只有 0 和 1 两种可能的结果）。
        # 'label' 标记告诉模型：这是要作为真实答案 (Ground Truth) 去计算 Loss 的，不要把它当成特征喂给网络。
        description.append(('clk_label', 2, 'label'))
        description.append(('pay_label', 2, 'label'))

        # --- 保存最终图纸 ---
        # 把这份包含了所有特征名字、大小、类型的完整列表，挂载到类的属性上。
        # 后面初始化 DINModel 的时候，直接把 self.description 扔给模型即可。
        self.description = description

        # --- 6. 构建最终的编码字典 (Final Encoders) ---

        # 复制一份前面针对分类特征建好的字典，作为一个完整的大字典
        all_encoders = dict(encoders)

        if len(seq_cols) > 0:
            # 💡 极其重要的一步：共享词表！
            # seq_base 就是 'hist_seq'（用户的历史点击商品序列）。
            # 把 target item (目标商品) 的翻译字典，直接原封不动地赋给历史序列。
            # 为什么？假设商品A的 ID 是 5739。
            # 只有当目标商品和历史商品共用一本字典时，5739 才会被映射成同一个整数索引（比如 4）。
            # 这样到了模型里，它们才能通过同一个 Embedding 层找到同一个稠密向量，
            # 后续的 Attention (注意力机制) 才能去计算：“哦，你历史上点过商品A，现在又要推给你商品A，匹配度 100%！”
            all_encoders[seq_base] = encoders['item_id']

        # --- 7. 创建 Dataset 和 DataLoader (接入 PyTorch 引擎) ---

        # 实例化自定义的 DINDataset 类。
        # 这里把原始表格 (train_df)、图纸 (description)、字典 (all_encoders) 和设备 (device) 传进去。
        # DINDataset 会在内部大干一场，把 DataFrame 彻底转换成 GPU/CPU 能直接计算的 Tensor 张量。
        train_dataset = DINDataset(train_df, description, all_encoders, device)
        test_dataset = DINDataset(test_df, description, all_encoders, device)

        # 包装成 PyTorch 官方的 DataLoader。
        # Dataset 的作用是“怎么拿一条数据”，而 DataLoader 的作用是“怎么拿一批(batch)数据”。
        self.dataloaders = {
            # 训练集：需要打乱顺序 (shuffle=True/False 根据参数决定)，防止模型记住数据的先后规律
            'train': DataLoader(train_dataset, batch_size=bsz, shuffle=shuffle),

            # 测试集：绝对不能打乱！(shuffle=False)。
            # 因为我们在测试时只需要按顺序算一遍准确率，打乱没有任何意义，反而会浪费时间。
            'test': DataLoader(test_dataset, batch_size=bsz, shuffle=False)
        }

    def __getitem__(self, name):
        """
        Python 的魔法方法 (Magic Method)。
        它的作用是让这个类（DINDataLoaders）实例化出来的对象，可以像字典一样被调用。
        """
        # 比如你在外部写了： loaders = DINDataLoaders(...)
        # 你就可以直接这样拿训练数据： train_loader = loaders['train']
        # 这里的 name 就是你传进去的字符串 'train' 或 'test'。
        return self.dataloaders[name]


class DINDataset(Dataset):
    """
    自定义数据集类，用于将 Pandas DataFrame 转换为 PyTorch 张量
    """

    def __init__(self, df, description, encoders, device):
        """
        初始化数据集
        参数:
            df: 包含原始数据的 Pandas DataFrame。
            description: 特征描述列表，格式为 [(name, vocab_size, type), ...]。
                         它告诉 Dataset 哪些列是离散特征(spr)、连续特征(ctn)或序列特征(seq)。
            encoders: 编码字典映射。这是最关键的部分：
                      它是一个大字典，Key 是特征名（如 'user_id'），Value 是一个内部字典。
                      内部字典负责将原始值（如字符串 'user_123' 或 ID 1001）映射为从 0 开始的连续整数索引。
                      例如：self.encoders['user_id'] = {1001: 0, 1002: 1, ...}
                      这样模型才能通过这个索引在 Embedding 层中查找对应的向量。
            device: 数据存放的设备 (cpu 或 cuda)。
        """
        # 存储原始数据和配置
        self.df = df
        self.description = description
        self.encoders = encoders
        self.device = device

        # 1. 提取所有特征列的名称（排除标签列）
        self.features = [name for name, _, t in description if t != 'label']
        # 2. 找到所有标签列的名称
        self.label_names = [name for name, _, t in description if t == 'label']

        # 3. 将特征按类型分类，方便后续分别处理
        # seq_names: 历史行为序列特征（如 'hist_seq'）
        self.seq_names = [name for name, _, t in description if t == 'seq']
        # spr_names: 离散/稀疏特征（如 'user_id', 'item_id', 'brand' 等）
        self.spr_names = [name for name, _, t in description if t == 'spr']
        # ctn_names: 连续特征（如 'price'）
        self.ctn_names = [name for name, _, t in description if t == 'ctn']

        # 4. 调用内部方法，将 DataFrame 中的所有数据预先转换为内存中的 Tensor，提高读取速度
        self._build_tensors()

    def _build_tensors(self):
        """
        核心预处理逻辑：根据特征类型，将 DataFrame 中的原始数据转换为 PyTorch 张量并存入 self.name2array 字典。
        """
        # name2array 用于存放处理好的张量，Key 是特征名，Value 是对应的 Tensor
        self.name2array = {}

        # --- A. 处理离散(稀疏)特征 (Sparse Features) ---
        for name in self.spr_names:
            # 获取该特征对应的编码字典（翻译字典）
            enc = self.encoders[name]
            # 遍历 DataFrame 中的原始值，通过编码字典转换为整数索引
            # .get(v, 0): 如果遇到没见过的原始值，统一映射为索引 0 (Padding/Unknown)
            vals = [enc.get(v, 0) for v in self.df[name].tolist()]
            # 将索引列表转换为形状为 [N, 1] 的长整型 Tensor (N 为样本数)
            arr = torch.from_numpy(np.array(vals).reshape([-1, 1])).to(self.device).to(torch.long)
            self.name2array[name] = arr

        # --- B. 处理连续特征 (Continuous Features) ---
        for name in self.ctn_names:
            # 连续特征不需要编码，直接取原始数值（如价格）
            # .fillna(0.0): 缺失值补 0.0
            vals = self.df[name].astype(float).fillna(0.0).tolist()
            # 将数值列表转换为形状为 [N, 1] 的浮点型 Tensor
            arr = torch.from_numpy(np.array(vals).reshape([-1, 1])).to(self.device).to(torch.float32)
            self.name2array[name] = arr

        # --- C. 处理序列特征 (Sequence Features，如用户点击历史) ---
        for name in self.seq_names:
            # 在 DataFrame 中寻找该序列特征对应的具体列名（如 'hist_seq_1', 'hist_seq_2' ...）
            seq_cols = [c for c in self.df.columns if c.startswith(name + '_')]
            # 序列特征（如点击历史）通常与对应的离散特征（如 item_id）共享同一个编码字典
            enc = self.encoders[name]
            # 取出这些列的原始值，结果是一个二维 NumPy 数组 [N, T]
            seq_vals = self.df[seq_cols].values
            idx_vals = []
            # 对每一行的每一个历史点击进行编码转换
            for row in seq_vals:
                idx_row = [enc.get(v, 0) for v in row]
                idx_vals.append(idx_row)
            # 将二维索引列表转换为形状为 [N, T] 的长整型 Tensor (T 为序列长度)
            arr = torch.from_numpy(np.array(idx_vals)).to(self.device).to(torch.long)
            self.name2array[name] = arr

        # --- D. 处理标签 (Labels) ---
        for label_name in self.label_names:
            labels = self.df[label_name].astype(int).tolist()
            # 标签 Tensor 形状为 [N, 1]
            self.name2array[label_name] = torch.from_numpy(np.array(labels).reshape([-1, 1])).to(self.device).to(
                torch.float32)

        self.length = len(self.df)

    def __getitem__(self, index):
        """
        DataLoader 在训练时会调用此方法，根据索引获取一个样本。
        参数:
            index: 样本在数据集中的索引位置。
        返回:
            一个元组 (features_dict, labels_dict)
            features_dict: 字典，包含该样本所有特征的 Tensor。
            labels_dict: 字典，包含 clk_label 和 pay_label。
        """
        feat_dict = {name: self.name2array[name][index] for name in self.features}
        label_dict = {name: self.name2array[name][index] for name in self.label_names}
        return feat_dict, label_dict

    def __len__(self):
        """
        返回数据集中的样本总数，用于 DataLoader 确定迭代次数。
        """
        return self.length


class AttentionUnit(nn.Module):
    """
    DIN 核心注意力单元 (Local Activation Unit)
    """

    def __init__(self, embed_dim, hidden_dims=(64, 32), dropout=0.2):
        super().__init__()
        # 💡 核心设计：为什么输入维度是 4 * embed_dim？
        # 因为我们要把 4 种不同的信息拼接在一起喂给网络去打分。
        # 输出层设为 True (output_layer=True)，意味着 MLP 最后一层会输出一个 1 维的单一数值（也就是那个相关性分数）。
        self.mlp = MultiLayerPerceptron(4 * embed_dim, hidden_dims, dropout, output_layer=True)

    def forward(self, target, history):
        # target: 目标商品的 Embedding 向量，形状通常为 [Batch, D]
        # history: 历史点击序列的 Embedding 矩阵，形状为 [Batch, T, D]
        # B = 批次大小(Batch)，T = 序列长度(如 5)，D = 向量维度(embed_dim，如 4)
        B, T, D = history.shape

        # 1. 扩展目标向量 (Broadcasting)
        # 目标商品只有一个，但历史商品有 T 个。
        # 为了能让目标商品和每一个历史商品“一对一”地进行对比，
        # 我们把目标商品复制 T 份，形状变成 [B, T, D]。
        target_expanded = target.unsqueeze(1).expand(-1, T, -1)

        # 2. 构造特征交叉 (Feature Crossing)
        # 极其硬核的一步！把目标和历史用四种不同的姿势“捆绑”在一起。
        combined = torch.cat([
            target_expanded,  # 姿势 1: 目标商品原本的样子 (q)
            history,  # 姿势 2: 历史商品原本的样子 (h)
            target_expanded - history,  # 姿势 3: 它们的差值 (q - h)，捕捉两者的差异
            target_expanded * history  # 姿势 4: 它们的乘积 (q * h)，捕捉两者的相似度/共现关系
        ], dim=-1)
        # 拼接完后，最后一个维度的长度就变成了 4 * D (比如 4 * 4 = 16维)

        # 3. 计算每个位置的分数 (Scoring)
        # .view(-1, 4 * D): 把数据压平，送进 MLP 神经网络中去算分。
        # .view(B, T): 算完分之后，再把形状还原成 [Batch, T]。
        # 此时，scores 矩阵里的每一个数值，就代表了某个历史商品对当前目标商品的“激活强度”。
        # 💡 DIN 标准做法：不使用 Softmax 归一化，保留兴趣强度！
        scores = self.mlp(combined.view(-1, 4 * D)).view(B, T)

        # 返回这个分数矩阵
        return scores

class DINModel(nn.Module):
    def __init__(self, description, embed_dim=4, mlp_dims=(64, 32), dropout=0.2, item_id_name='item_id',
                 seq_name='hist_seq'):
        super().__init__()
        self.raw_description = description
        self.item_id_name = item_id_name
        self.seq_name = seq_name

        # --- 1. 共享 Embedding 层 (Shared Embedding Layer) ---

        # 先准备一个空变量，用来存放商品ID的词表大小（也就是总共有多少个不同的商品）
        item_vocab_size = None

        # 遍历我们之前在 DINDataLoaders 里千辛万苦建好的特征图纸 (description)
        # 图纸里的每一项都是一个元组：(特征名, 词表大小, 特征类型)
        # 比如：('user_id', 150000, 'spr'), ('item_id', 60001, 'spr')
        for name, size, type in description:
            # 如果当前遍历到的特征名，正好是我们设定的目标商品名（默认是 'item_id'）
            if name == self.item_id_name:
                # 抓取它的词表大小（比如 60001）
                item_vocab_size = size
                # 既然已经找到了目标，就不需要再往下找了，直接打断循环，提高效率
                break

        # 💡 核心武器铸造：
        # 使用 PyTorch 原生的 nn.Embedding 层，创建一个专门针对商品的“稠密向量查找表”。
        # 它的输入参数是：(词表总大小, 每个商品要被转换成的向量维度)
        # 比如：nn.Embedding(60001, 4)，意味着创建了一个 60001 行、4 列的浮点数矩阵。
        self.shared_item_embed = nn.Embedding(item_vocab_size, embed_dim)

        # --- 2. 其他特征 Embedding (Other Features Embedding) ---

        # 💡 核心知识点：为什么用 nn.ModuleDict() 而不是普通的 Python 字典 {}？
        # 因为在 PyTorch 中，如果你把神经网络层放进普通的 Python 字典或列表里，
        # PyTorch 的优化器是“看不见”它们的，也就无法更新它们的权重参数（梯度将无法反向传播）。
        # nn.ModuleDict 是 PyTorch 官方提供的容器，装在里面的层才会被正常注册和训练。
        self.embed_layers = nn.ModuleDict()

        # 准备一个计数器，用来计算最后把所有特征拼接在一起时，总共有多长（多少维）。
        # 这个数字极其重要，因为后面的全连接网络（MLP）必须知道自己要接收多长的向量。
        input_dim = 0

        # 再次拿出图纸，挨个查阅特征的配置
        for name, size, type in description:

            # 1. 如果是离散/稀疏特征 (Sparse)
            if type == 'spr':
                # 如果这个特征是目标商品 (item_id)
                if name == self.item_id_name:
                    # 我们在上一段代码已经为它专门建好了 shared_item_embed，
                    # 所以这里千万不要重复创建！只需要把它的维度加到总长度里即可。
                    input_dim += embed_dim
                # 如果是其他的离散特征（比如 user_id, gender 等）
                else:
                    # 为它们各自创建一个专属的 Embedding 层，并按名字存入 ModuleDict 字典中
                    self.embed_layers[name] = nn.Embedding(size, embed_dim)
                    # 每建好一个特征的 Embedding，总长度就增加 embed_dim (比如 4 维)
                    input_dim += embed_dim

            # 2. 如果是连续特征 (Continuous)
            elif type == 'ctn':
                # 连续特征（比如价格 price）是不需要 Embedding 降维查表的。
                # 它本身就是一个实实在在的数值，直接占 1 个维度即可。
                input_dim += 1

            # 3. 如果是序列特征 (Sequence / 历史行为序列)
            elif type == 'seq':
                # 注意：历史序列里面哪怕包含了 5 个商品，
                # 但经过接下来强大的 Attention (注意力机制) 浓缩后，
                # 这 5 个商品的向量会被“加权融合”成唯一的一个综合向量（我们称之为“兴趣向量”）。
                # 所以，无论序列有多长，它最终拼接到大一统向量里时，也只占用 1 个 embed_dim 的长度。
                input_dim += embed_dim

        # --- 3. 注意力单元 (Attention Unit) ---

        # 这是 DIN 模型真正的“灵魂”！
        # 它的作用是：算出一个分数，判断用户历史点击过的商品，和现在正要推给他的商品有多像。
        # 传入 embed_dim (商品向量的维度大小，比如 4)，
        # hidden_dims=(32, 16) 是注意力单元内部小网络的隐藏层大小，用来做特征交叉。
        self.attention_unit = AttentionUnit(embed_dim, hidden_dims=(32, 16), dropout=dropout)

        # --- 4. 双头预测网络 (Dual-Head MLP for Multi-Task) ---

        # 💡 核心亮点：为什么需要两个 MLP (多层感知机)？
        # 因为我们有两份完全不同的作业要交：
        # 1. 猜用户会不会点 (CTR - Click Through Rate)
        # 2. 猜用户点完后会不会买 (CVR - Conversion Rate)
        # input_dim 就是我们在上一段代码里，辛辛苦苦把所有特征（画像+上下文+兴趣向量）拼接起来的总长度！

        # 预测头 1：点击率 (CTR) 预测大脑
        self.clk_mlp = MultiLayerPerceptron(input_dim, mlp_dims, dropout)

        # 预测头 2：转化/购买率 (CVR) 预测大脑
        self.pay_mlp = MultiLayerPerceptron(input_dim, mlp_dims, dropout)

        # --- 5. 初始化权重 (Weight Initialization) ---
        # 刚建好的神经网络，里面的参数都是极其随机或者默认的。
        # 调用这个内部方法，给所有的线性和 Embedding 层进行科学的初始化（比如 Xavier 初始化），
        # 这样能让模型在训练的第一步就走在正确的方向上，防止梯度爆炸或消失。
        self._init_weights()

    def _init_weights(self):
        # 遍历当前模型 (self) 里的每一个子模块 (module/layer)
        # 比如之前建好的 clk_mlp, pay_mlp 里的每一层，以及所有的 Embedding 层
        for m in self.modules():

            # --- 1. 初始化全连接层 (Linear Layers) ---
            if isinstance(m, nn.Linear):
                # 如果这一层是全连接层 (nn.Linear)
                # 使用大名鼎鼎的 Xavier 均匀分布初始化 (也叫 Glorot 初始化)
                # 它的作用是：保证输入和输出的方差一致，让信号在网络中正向传播和反向传播时，
                # 既不会变得无限大（爆炸），也不会迅速衰减成零（消失）。
                nn.init.xavier_uniform_(m.weight)

                # 如果这一层带有偏置项 (Bias)
                if m.bias is not None:
                    # 将偏置项老老实实地全部初始化为 0
                    # 因为权重已经打破了对称性，偏置从 0 开始学是最稳妥的
                    nn.init.constant_(m.bias, 0)

            # --- 2. 初始化 Embedding 层 (Embedding Layers) ---
            elif isinstance(m, nn.Embedding):
                # 如果这一层是 Embedding 查表层 (比如 user_id, item_id 的字典)
                # 使用均匀分布 (Uniform Distribution)，把所有的向量权重随机打散在 -0.1 到 0.1 之间
                # 为什么范围这么小？因为 Embedding 直接跟输入的 One-hot / 索引相乘，
                # 初始值给得太大的话，容易导致模型一上来就陷入极端的局部最优解，拉不回来。
                nn.init.uniform_(m.weight, -0.1, 0.1)

    def forward(self, x_dict):
        # x_dict 是 DataLoader 运过来的一车数据（一个 Batch 比如 512 条）
        # 里面装满了 {'user_id': Tensor, 'item_id': Tensor, ...}

        # 准备一个空列表，用来收集等会儿处理好的所有特征，最后要把它们像串糖葫芦一样串起来
        all_features = []

        # 提前准备好两个空位：
        # qi (Query Item): 代表当前要预测的“目标商品”的向量
        # H (History): 代表用户“历史点击商品序列”的矩阵
        qi = None
        H = None

        # --- Step 1: 查表与特征提取 (Feature Extraction) ---
        # 看着之前画好的特征图纸，依次处理每一个特征
        for name, size, type in self.raw_description:

            # 如果是离散/稀疏特征 (比如 user_id, gender)
            if type == 'spr':
                # 回忆一下 Dataset 里，我们把它们变成了 [Batch, 1] 的形状。
                # .squeeze(-1) 是把最后那个多余的 1 维挤掉，变成纯粹的一维列表 [Batch]
                x = x_dict[name].squeeze(-1)

                # 如果这个特征正好是目标商品 (item_id)
                if name == self.item_id_name:
                    # 走专属的共享通道！把商品 ID 变成稠密向量 [Batch, embed_dim]
                    emb = self.shared_item_embed(x)
                    qi = emb  # 把算好的目标商品向量保存给 qi，等会算注意力要用
                else:
                    # 其他普通离散特征，走各自普通的 Embedding 通道
                    emb = self.embed_layers[name](x)

                # 把查好表的稠密向量扔进候选列表里
                all_features.append(emb)

            # 如果是连续特征 (比如价格 price)
            elif type == 'ctn':
                # 不需要查表，直接原封不动地扔进候选列表里
                all_features.append(x_dict[name])

            # 如果是序列特征 (比如 hist_seq 历史点击)
            elif type == 'seq':
                seq = x_dict[name]  # 形状是 [Batch, T] (T是历史长度，比如 5)
                # 🌟 极其关键：历史商品和目标商品走的是同一个 shared_item_embed 通道！
                # 出来后的形状是三维矩阵：[Batch, T, embed_dim]
                H = self.shared_item_embed(seq)

        # --- Step 2: 核心注意力计算 (Attention & Masking) ---
        # 把目标商品 qi 和历史记录 H 扔进注意力大脑，算出每个历史商品的相关性分数
        # scores 形状: [Batch, T]
        scores = self.attention_unit(qi, H)

        # 制作掩码 (Mask)：历史序列里为 0 的地方是我们当初强行补齐的假数据 (Padding)
        # x_dict[self.seq_name] > 0 会生成 True/False，.float() 变成 1.0 和 0.0
        mask = (x_dict[self.seq_name] > 0).float()

        # 物理消灭：把所有假商品位置的分数强行乘 0 抹除！
        scores = scores * mask

        # 加权求和得到【最终兴趣向量】！
        # 1. scores.unsqueeze(-1): 把 [Batch, T] 变成 [Batch, T, 1] 以便和 H 相乘
        # 2. * H: 让每个历史商品的向量，乘以它对应的分数权重
        # 3. .sum(dim=1): 沿着时间轴 (T) 把这 5 个向量暴力相加，浓缩成 1 个代表用户绝对兴趣的向量！
        # interest 形状: [Batch, embed_dim]
        interest = (scores.unsqueeze(-1) * H).sum(dim=1)

        # --- Step 3: 终极拼接 (Concatenation) ---
        # 把刚刚算出来的“灵魂兴趣向量”也塞进候选列表
        all_features.append(interest)

        # 把所有特征（画像、上下文、目标商品、兴趣向量）在横向（dim=1）死死拼装在一起！
        # 形成一根极长的特征大炮 [Batch, input_dim]
        x = torch.cat(all_features, dim=1)

        # --- Step 4: 双头预测输出 (Dual-Head Prediction) ---
        # 点击头：把大炮特征轰进去，.squeeze(1) 拍平，过 Sigmoid 变成 0~1 的点击概率
        y_clk = torch.sigmoid(self.clk_mlp(x).squeeze(1))

        # 购买头：把大炮特征轰进去，得到 0~1 的购买概率
        y_pay = torch.sigmoid(self.pay_mlp(x).squeeze(1))

        # 返回这两个预测概率，交给外面的训练循环去算 Loss！
        return y_clk, y_pay


import torch
from sklearn.metrics import roc_auc_score


def test(model, data_loader, device):
    """
    在测试集上评估模型性能 (AUC)

    Args:
        model: 待评估的PyTorch模型。
        data_loader: PyTorch DataLoader对象，提供测试数据。
        device: 指定模型和数据运行的设备（如 'cuda' 或 'cpu'）。

    Returns:
        tuple: 包含两个AUC分数的元组 (clk_auc, pay_auc)。
               clk_auc: 点击率（Click-Through Rate）预测的AUC。
               pay_auc: 付费转化率（Payment Conversion Rate）预测的AUC。
    """
    # 1. 将模型设置为评估模式
    # 这会关闭Dropout层和BatchNorm层的特殊行为，确保评估的一致性。
    model.eval()

    # 2. 初始化列表，用于收集所有批次的预测结果和真实标签
    clk_labels = []  # 存储所有样本的真实点击标签 (0或1)
    clk_scores = []  # 存储所有样本的点击预测概率/得分
    pay_labels = []  # 存储所有样本的真实付费标签 (0或1)
    pay_scores = []  # 存储所有样本的付费预测概率/得分

    # 3. 开始评估循环，禁用梯度计算以节省内存和加速推理
    with torch.no_grad():
        for batch_idx, (features, label_dict) in enumerate(data_loader):
            # a. 将一个批次的特征数据移动到指定设备 (CPU/GPU)
            features = {key: value.to(device) for key, value in features.items()}

            # b. 将特征数据传入模型，进行前向传播，获取预测结果
            # 假设模型返回两个输出：y_clk (点击预测), y_pay (付费预测)
            y_clk, y_pay = model(features)

            # c. 将真实的标签和模型的预测结果从GPU移回CPU，并转换为Python列表
            # 这是为了后续使用sklearn计算AUC分数，它需要CPU上的numpy数组或list
            clk_labels.extend(label_dict['clk_label'].tolist())  # 真实点击标签
            clk_scores.extend(y_clk.tolist())  # 模型点击预测得分
            pay_labels.extend(label_dict['pay_label'].tolist())  # 真实付费标签
            pay_scores.extend(y_pay.tolist())  # 模型付费预测得分

    # 4. 计算AUC分数
    # roc_auc_score函数接收真实标签和预测得分，计算ROC曲线下面积
    clk_auc = roc_auc_score(clk_labels, clk_scores)
    pay_auc = roc_auc_score(pay_labels, pay_scores)

    # 5. 返回计算得到的两个AUC指标
    return clk_auc, pay_auc


def train(model, data_loader, device, epoch, lr, weight_decay):
    """
    模型训练主循环
    """
    model.train()
    # 使用标准二元交叉熵损失
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch_i in range(1, epoch + 1):
        epoch_loss = 0.0
        total_iters = len(data_loader)
        for i, (features, label_dict) in enumerate(data_loader):
            # 明确将特征和标签移动到指定设备
            features = {key: value.to(device) for key, value in features.items()}
            clk_label = label_dict['clk_label'].to(device).squeeze(1)  # [B]
            pay_label = label_dict['pay_label'].to(device).squeeze(1)  # [B]

            # --- 1. 点击任务更新 (CTR Update) ---
            # 只更新共享参数和 clk_mlp
            optimizer.zero_grad()
            y_clk, _ = model(features)
            loss_clk = criterion(y_clk, clk_label)
            loss_clk.backward()
            optimizer.step()

            # --- 2. 购买任务更新 (CVR Update) ---
            # 只更新共享参数和 pay_mlp
            optimizer.zero_grad()
            # 重新前向传播以应用 CTR 更新后的共享参数
            _, y_pay = model(features)
            loss_pay = criterion(y_pay, pay_label)
            loss_pay.backward()
            optimizer.step()

            loss = loss_clk + loss_pay
            epoch_loss += loss.item()
            # 打印训练进度
            if (i + 1) % 10 == 0:
                print(
                    f"    iters {i + 1}/{total_iters} loss: {loss.item():.4f} (clk: {loss_clk.item():.4f}, pay: {loss_pay.item():.4f})",
                    end='\r')

        print(f"Epoch {epoch_i}/{epoch} 平均训练损失: {epoch_loss / total_iters:.4f}")

if __name__ == '__main__':
    # 1. 获取参数和设置随机种子
    args = get_args()
    if args.seed > -1:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device(args.device)
    print(f"使用设备: {device}")

    # 2. 加载数据并初始化模型
    print("正在加载数据...")
    dataloaders = DINDataLoaders(args.train_path, args.test_path, device, bsz=args.bsz, shuffle=(args.shuffle == 1))

    print("正在构建模型...")
    model = DINModel(dataloaders.description).to(device)

    # 3. 初始评估 (未训练状态)
    clk_auc, pay_auc = test(model, dataloaders['test'], device)
    print(f"训练前测试集评估 -> Click AUC: {clk_auc:.4f}, Pay AUC: {pay_auc:.4f}")

    # 4. 开始训练
    print("开始模型训练...")
    train(model, dataloaders['train'], device, args.epoch, args.lr, args.weight_decay)

    # 5. 最终评估
    clk_auc, pay_auc = test(model, dataloaders['test'], device)
    print(f"训练后测试集评估 -> Click AUC: {clk_auc:.4f}, Pay AUC: {pay_auc:.4f}")

