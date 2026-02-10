# +
"""
通用于线上与线下的数据预处理
与data_processing中train_filter.py作区别，其为专用于清洗训练数据使用。
"""
import re
from .rule_pattern import *
from opencc import OpenCC

# 初始化 opencc 转换器（繁体转简体）
cc = OpenCC('t2s')  # t2s: traditional to simplified

def remove_exception_char(text):
    """ 删除文本中的异常字符

    Args:
        text(str): 字符串文本

    Returns:
         str: 删除异常字符后的文本
    """
    return re.compile(EXCEPTION_PATTERN).sub(' ', text)

def convert_full2half(text):
    """ 将全角字符转换为半角字符
    其中分为空格字符和非空格字符
    """
    full_angle_pattern = str.maketrans(FULL_ANGLE_ALPHABET, HALF_ANGLE_ALPHABET)

    return text.translate(full_angle_pattern)

def tra2sim(text):
    """繁体转简体"""
    return cc.convert(text)
    

def clean_text(text, convert_full2half_flag=True, remove_exception_char_flag=True, convert_tra_flag=False):
    """ 清洗文本，关键字参数均默认为 True
    Args:
        text(str): 待清理文本
        remove_exception_char(bool): 是否删除异常字符，如“敩衞趑”等
        convert_full2half(bool): 是否将全角字符转换为半角

    Returns:
        str: 清理后的文本

    """
    if remove_exception_char_flag:
        text = remove_exception_char(text)
    if convert_full2half_flag:
        text = convert_full2half(text)
    if convert_tra_flag:
        text = tra2sim(text)
    return text


# -

# ====== 测试样例 ======
if __name__ == "__main__":
    tests = {
        # 1. 混合全角英数 + 中文标点 + 英文逗号
        "混合全角英数": "【提醒】“快递单号：JT１２３４５６７８９０１２３”送达啦！怎么会？这样呢。我的天,OK",
        # 2. 全角空格 / 零宽字符 / NBSP
        "空白与零宽": "　JT１２３\u200b\u200d\xa0４５６　",
        # 3. 全角标点会不会被转（－．／）
        "全角标点": "价格为１００．５０／件－特价",
        # 4. Emoji 与日/韩文（会被当异常字符替换为空格）
        "emoji日韩": "需要帮忙😊 カタカナ 테스트",
        # 5. 纯全角大写（你词表常缺这类；转半角可避免 [UNK]）
        "全角大写": "ＡＢＣｄｅｆ",
        # 6. 中文常见标点（应保留，不被异常过滤）
        "中文标点": "你好，今天怎么样？吃了吗！【括号】（圆括号）——挺好；：。",
        # 7. 繁体字输入（仅当 convert_tra_flag=True 时会被转换）
        "繁体字": "今天天氣好晴朗，想喫速食麵。妳還在工作嗎？",
    }

    print("🔍 文本清洗功能测试：\n")
    for name, s in tests.items():
        print("=" * 8, name)
        print("原始:                ", repr(s))
        print("remove_exception:    ", repr(remove_exception_char(s)))
        print("convert_full2half:   ", repr(convert_full2half(s)))
        print("clean_text(都关闭): ", repr(clean_text(s, False, False, False)))
        print("clean_text(全开启): ", repr(clean_text(s, True, True, True)))
        print()



