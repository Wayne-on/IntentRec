# +
import re
from rule_pattern import *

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

def is_valid_training_text(text, max_len=200, min_len=2):
    """
    判断一条文本是否是合法的训练样本

    Args:
        text (str): 清洗后的文本
        max_len (int): 最大长度（默认 200）
        min_len (int): 最小长度（默认 2）

    Returns:
        bool: 是否为有效训练样本
    """
    if text is None:
        return False
    text = text.strip()
    return min_len <= len(text) <= max_len
# training pipeline
df["query_clean"] = df["query"].map(clean_text)
df = df[df["query_clean"].map(is_valid_training_text)]

def clean_text(text, convert_full2half_flag=True, remove_exception_char_flag=True):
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
    return text


# +
# ====== 测试样例 ======
if 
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
}

for name, s in tests.items():
    print("="*8, name)
    print("原始:                ", repr(s))
    print("remove_exception:    ", repr(remove_exception_char(s)))
    print("convert_full2half:   ", repr(convert_full2half(s)))
    print("clean_text(都开启):  ", repr(clean_text(s, True, True)))
    print()
# -


