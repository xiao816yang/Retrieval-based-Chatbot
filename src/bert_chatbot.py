# -*- coding: utf-8 -*-
"""基于 BERT 的检索式聊天机器人（原 Jupyter Notebook 导出）"""


# ## 安装依赖库

pip install transformers gradio modelscope torch

pip install modelscope

import json
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from modelscope.hub.snapshot_download import snapshot_download
import gradio as gr
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


# ## 准备对话数据集

# 1.创建100条对话数据的JSON文件
data = [
    {"question": "你好", "answer": "你好！有什么可以帮助你的吗？"},
    {"question": "今天天气如何", "answer": "抱歉，我无法获取实时天气数据。你可以查看天气预报网站。"},
    {"question": "推荐一部电影", "answer": "《流浪地球2》是一部非常不错的科幻电影，值得一看！"},
    {"question": "你会做什么", "answer": "我是一个智能对话助手，可以回答你的问题并提供相关信息。"},
    {"question": "你叫什么名字", "answer": "我是基于BERT的智能对话助手，你可以随时问我问题。"},
    {"question": "如何学习自然语言处理", "answer": "学习自然语言处理需要掌握Python编程、机器学习基础和深度学习知识，推荐阅读《自然语言处理入门》这本书。"},
    {"question": "今天星期几", "answer": "抱歉，我无法获取实时日期信息。你可以查看手机或电脑上的日历。"},
    {"question": "推荐一本好书", "answer": "《人类简史》是一本非常值得一读的书，它讲述了人类从原始石器时代到21世纪的发展历程。"},
    {"question": "你能做什么", "answer": "我可以回答问题、提供信息、进行简单对话，还可以不断学习新的知识。"},
    {"question": "再见", "answer": "再见！祝你有个愉快的一天，如果有其他问题，随时可以回来找我。"},
    {"question": "什么是人工智能", "answer": "人工智能是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。"},
    {"question": "什么是机器学习", "answer": "机器学习是人工智能的一个子集，它使计算机能够在没有明确编程的情况下学习和改进。"},
    {"question": "什么是深度学习", "answer": "深度学习是机器学习的一个分支，使用多层神经网络来学习数据的层次化表示。"},
    {"question": "Python适合做什么", "answer": "Python适合数据分析、人工智能、Web开发、自动化脚本、科学计算等多个领域。"},
    {"question": "如何开始学习编程", "answer": "可以从Python开始学习编程，网上有很多免费教程，建议多动手实践，从小项目开始。"},
    {"question": "什么是BERT模型", "answer": "BERT是Google提出的预训练语言模型，通过双向Transformer编码器理解上下文。"},
    {"question": "什么是Transformer", "answer": "Transformer是一种基于自注意力机制的神经网络架构，在机器翻译等任务上表现优异。"},
    {"question": "什么是Gradio", "answer": "Gradio是一个Python库，可以快速为机器学习模型创建Web界面。"},
    {"question": "什么是ModelScope", "answer": "ModelScope是阿里巴巴开源的模型即服务平台，提供丰富的预训练模型。"},
    {"question": "如何提高学习效率", "answer": "制定合理的学习计划、使用番茄工作法、定期复习、实践项目结合理论。"},
    {"question": "什么是云计算", "answer": "云计算是通过互联网提供计算资源的服务模式，按需付费，弹性扩展。"},
    {"question": "什么是大数据", "answer": "大数据是指无法用传统数据处理方法处理的大规模、高速度、多样化的数据集合。"},
    {"question": "什么是区块链", "answer": "区块链是一种分布式账本技术，保证数据不可篡改、不可伪造。"},
    {"question": "什么是物联网", "answer": "物联网是将物理设备连接到互联网，使它们能够收集和交换数据的网络系统。"},
    {"question": "什么是5G", "answer": "5G是第五代移动通信技术，具有高速率、低延迟、大连接的特点。"},
    {"question": "什么是元宇宙", "answer": "元宇宙是一个虚拟的、沉浸式的数字世界，用户通过VR/AR设备进入。"},
    {"question": "什么是ChatGPT", "answer": "ChatGPT是OpenAI开发的对话式AI模型，能够进行自然对话、回答问题、协助创作等。"},
  
]

# 保存到文件
with open('sample_data.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(len(data))




# ## 创建聊天机器人实例

class ChatBot:
    """基于BERT的智能对话机器人"""
    
    def __init__(self, model_name='tiansz/bert-base-chinese', data_path='sample_data.json'):
        """
        初始化聊天机器人
        
        Args:
            model_name: 模型名称
            data_path: 数据文件路径
        """
        # 下载模型
        model_dir = snapshot_download(model_name)
        
        # 加载分词器和模型
        self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        self.model = BertModel.from_pretrained(model_dir)
        self.model.eval()  # 设置为评估模式
        
        # 初始化知识库
        self.questions = []
        self.answers = []
        self.question_embeddings = None
        self.history = []
        
        # 加载数据
        if data_path:
            self.load_data(data_path)
            if self.questions:
                print("正在计算问题嵌入向量...")
                self.compute_embeddings()
                print("嵌入向量计算完成")
    
    def load_data(self, data_path: str):
        """加载问答数据"""
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.questions = []
            self.answers = []
            for item in data:
                self.questions.append(item['question'])
                self.answers.append(item['answer'])
            
            print(f"成功加载 {len(self.questions)} 对问答数据")
        except FileNotFoundError:
            print(f"文件 {data_path} 未找到，将使用空知识库")
        except json.JSONDecodeError:
            print(f"文件 {data_path} 格式错误，请检查JSON格式")
    
    def get_text_embedding(self, text: str, max_length: int = 128) -> np.ndarray:
        """获取单个文本的BERT嵌入向量"""
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # 使用[CLS]标记的向量作为句子表示
            embedding = outputs.last_hidden_state[:, 0, :].numpy()
        
        return embedding[0]
    
    def compute_embeddings(self, batch_size: int = 16, max_length: int = 128):
        """批量计算问题的BERT嵌入向量"""
        embeddings = []
        
        for i in range(0, len(self.questions), batch_size):
            batch_questions = self.questions[i:i+batch_size]
            inputs = self.tokenizer(
                batch_questions,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
                embeddings.append(batch_embeddings)
        
        self.question_embeddings = np.concatenate(embeddings, axis=0)
    
    def retrieve_answer(self, query: str, top_k: int = 1, similarity_threshold: float = 0.1) -> str:
        """
        基于余弦相似度检索最相关回答
        
        Args:
            query: 用户问题
            top_k: 返回最相关的k个回答
            similarity_threshold: 相似度阈值
        """
        if self.question_embeddings is None or len(self.question_embeddings) == 0:
            return "抱歉，知识库为空，请先添加一些问答对。"
        
        # 获取查询嵌入
        query_embedding = self.get_text_embedding(query)
        
        # 计算余弦相似度
        norms = np.linalg.norm(self.question_embeddings, axis=1)
        query_norm = np.linalg.norm(query_embedding)
        
        if query_norm == 0:
            return "抱歉，无法处理您的问题。"
        
        similarities = np.dot(self.question_embeddings, query_embedding) / (norms * query_norm)
        
        # 获取top_k个最相似的索引
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # 如果最高相似度低于阈值，返回默认回答
        if similarities[top_indices[0]] < similarity_threshold:
            return "抱歉，我没有找到与您问题相关的答案。您可以尝试换个方式提问，或者在知识库中添加这个问题。"
        
        # 返回最相关的回答
        if top_k == 1:
            return self.answers[top_indices[0]]
        else:
            # 返回多个相关回答
            responses = [f"{i+1}. {self.answers[idx]}" for i, idx in enumerate(top_indices)]
            return "\n\n".join(responses)
    
    def add_to_history(self, question: str, answer: str):
        """添加对话历史"""
        self.history.append((question, answer))
    
    def clear_history(self):
        """清空对话历史"""
        self.history = []
    
    def add_knowledge(self, question: str, answer: str, batch_size: int = 16, max_length: int = 128):
        """添加新的知识条目"""
        if not question or not answer:
            return False, "问题和答案不能为空"
        
        self.questions.append(question)
        self.answers.append(answer)
        self.compute_embeddings(batch_size, max_length)
        
        # 保存到文件
        self.save_data('sample_data.json')
        
        return True, f" 已添加: {question} -> {answer}"
    
    def save_data(self, data_path: str):
        """保存问答数据到文件"""
        data = [{'question': q, 'answer': a} for q, a in zip(self.questions, self.answers)]
        with open(data_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_knowledge_base(self) -> str:
        """获取知识库内容"""
        if not self.questions:
            return " 知识库当前为空"
        
        knowledge_text = " 知识库内容：\n\n"
        for i, (q, a) in enumerate(zip(self.questions, self.answers), 1):
            knowledge_text += f"【{i}】问题：{q}\n    回答：{a}\n\n"
            knowledge_text += "-" * 50 + "\n\n"
        
        return knowledge_text



# ## 搭建交互界面

# ============ Gradio 界面函数 ============

def chat_interface(message: str, chat_history: List[Tuple], chatbot_state: ChatBot):
    """处理聊天输入并返回回复"""
    if not message or not message.strip():
        return chat_history, chatbot_state
    
    # 获取回答
    response = chatbot_state.retrieve_answer(message)
    
    # 添加到历史
    chatbot_state.add_to_history(message, response)
    
    # 更新聊天历史
    chat_history.append((message, response))
    
    return chat_history, chatbot_state


def clear_chat(chat_history: List[Tuple], chatbot_state: ChatBot):
    """清空聊天历史"""
    chatbot_state.clear_history()
    return [], chatbot_state


def add_knowledge(question: str, answer: str, chatbot_state: ChatBot):
    """添加新的知识条目"""
    if not question or not answer:
        return " 请输入问题和答案", chatbot_state, "", ""
    
    success, message = chatbot_state.add_knowledge(question, answer)
    
    if success:
        # 清空输入框并显示成功消息
        return message, chatbot_state, "", ""
    else:
        return message, chatbot_state, question, answer


def refresh_knowledge(chatbot_state: ChatBot):
    """刷新知识库显示"""
    return chatbot_state.get_knowledge_base()




def create_gradio_app():
    """创建Gradio应用"""
    # 初始化聊天机器人
    chatbot = ChatBot(data_path='sample_data.json')
    
    student_id = "20240001"
    student_name = "张三"
    
    with gr.Blocks(title="BERT智能对话系统", theme=gr.themes.Soft(), css="""
        footer {
            text-align: center;
            padding: 20px;
            color: #666;
        }
        .gradio-container {
            max-width: 1200px !important;
            margin: auto !important;
        }
    """) as app:
        
        # 标题区域
        gr.Markdown(f"""
        #  BERT智能对话系统
        ### 基于BERT的智能对话机器人 | 自然语言处理大作业
        **学号：{student_id} | 姓名：{student_name}**
        """)
        
        # 创建状态对象
        chatbot_state = gr.State(chatbot)
        
        with gr.Tab(" 对话"):
            chatbot_component = gr.Chatbot(
                label="对话历史",
                height=500,
                bubble_full_width=False,
                show_label=True
            )
            
            with gr.Row():
                message = gr.Textbox(
                    label="输入问题",
                    placeholder="请输入您的问题...",
                    scale=4,
                    lines=2
                )
                submit_btn = gr.Button("发送", variant="primary", scale=1)
            
            with gr.Row():
                clear_btn = gr.Button(" 清空对话", size="sm", variant="secondary")
                gr.Markdown(" **提示**：您可以问任何知识库中包含的问题")
            
            # 绑定事件
            submit_btn.click(
                chat_interface,
                inputs=[message, chatbot_component, chatbot_state],
                outputs=[chatbot_component, chatbot_state]
            ).then(
                lambda: "",  # 清空输入框
                outputs=[message]
            )
            
            message.submit(
                chat_interface,
                inputs=[message, chatbot_component, chatbot_state],
                outputs=[chatbot_component, chatbot_state]
            ).then(
                lambda: "",
                outputs=[message]
            )
            
            clear_btn.click(
                clear_chat,
                inputs=[chatbot_component, chatbot_state],
                outputs=[chatbot_component, chatbot_state]
            )
        
        with gr.Tab(" 知识库管理"):
            gr.Markdown("###  添加新知识")
            gr.Markdown("在下方输入问题和对应的答案，点击添加按钮即可将新知识加入知识库。")
            
            with gr.Group():
                new_question = gr.Textbox(
                    label="问题",
                    placeholder="例如：什么是人工智能？",
                    lines=2
                )
                new_answer = gr.Textbox(
                    label="答案",
                    placeholder="例如：人工智能是研究、开发用于模拟和扩展人类智能的理论、方法、技术及应用系统的科学。",
                    lines=3
                )
            
            with gr.Row():
                add_btn = gr.Button(" 添加到知识库", variant="primary")
                clear_inputs_btn = gr.Button(" 清空输入", variant="secondary")
            
            add_result = gr.Textbox(label="操作结果", interactive=False, lines=2)
            
            gr.Markdown("###  查看知识库")
            gr.Markdown("点击下方按钮查看当前知识库中的所有问答对。")
            
            with gr.Row():
                view_btn = gr.Button(" 刷新知识库", variant="secondary")
            
            knowledge_view = gr.Textbox(
                label="知识库内容",
                lines=20,
                interactive=False,
                show_copy_button=True
            )
            
            # 绑定事件
            add_btn.click(
                add_knowledge,
                inputs=[new_question, new_answer, chatbot_state],
                outputs=[add_result, chatbot_state, new_question, new_answer]
            )
            
            clear_inputs_btn.click(
                lambda: ("", ""),
                outputs=[new_question, new_answer]
            )
            
            view_btn.click(
                refresh_knowledge,
                inputs=[chatbot_state],
                outputs=[knowledge_view]
            )
        
        with gr.Tab(" 参数设置"):
            gr.Markdown("### 模型参数配置")
            gr.Markdown("以下是当前系统的参数设置，您可以修改代码中的默认值来调整系统行为。")
            
            gr.Markdown("#### 当前参数值：")
            params_data = [
                ["max_length", "128", "最大文本长度，影响长文本处理能力"],
                ["batch_size", "16", "批量处理大小，影响计算速度和内存占用"],
                ["top_k", "1", "返回最相关答案的数量"],
                ["similarity_threshold", "0.1", "相似度阈值，低于此值返回默认回答"]
            ]
            
            gr.Dataframe(
                value=params_data,
                headers=["参数名", "当前值", "说明"],
                label="参数配置表",
                interactive=False
            )
            
            gr.Markdown("""
            ### 参数调优建议：
            
           max_length：调整tokenizer的max_length参数（如从 128 改为 256），提升长文本处理能力。

            batch_size：在compute_embeddings中调整批量大小，适配硬件内存（如 GPU 显存不足时减小至 8）。

            top_k：在retrieve_answer中增大top_k值（如设为 3），返回多个相关回答。
            """)
        
        # 页脚
        gr.Markdown("---")
        gr.Markdown(
            " **基于BERT的智能对话系统** | 自然语言处理课程设计 | "
          
        )
    
    return app


# ============ 主函数 ============
print("=" * 50)
print("BERT智能对话系统启动中...")
print("=" * 50)

app = create_gradio_app()

# 启动应用
app.launch(
    server_name="127.0.0.1",
    server_port=7860,
    share=False,
    debug=False
)


