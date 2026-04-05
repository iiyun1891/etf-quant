import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import os

# ========================== 环境交互配置 ==========================
# 优先从环境变量读取 IS_SERVER 设置（由主脚本控制是否交互）
if "IS_SERVER" in os.environ:
    IS_SERVER = os.environ["IS_SERVER"] == "1"
else:
    # 若未设置环境变量，则进入交互模式
    resp = input("是否为服务器环境？输入 y 表示服务器，n 表示本地：").strip().lower()
    IS_SERVER = (resp == 'y')

ROOT_PATH = "/data1" if IS_SERVER else os.path.abspath(os.path.join(os.path.dirname(__file__), "."))


print(f"[配置] 当前环境: {'服务器' if IS_SERVER else '本地'}")
print(f"[配置] 根路径: {ROOT_PATH}")

# ========================== 原始数据路径 ==========================

RAW_DATA_PATH = os.path.join(ROOT_PATH, 'clean_data')

# ========================== 解析后数据路径 ==========================

PARSED_DATA_ROOT_PATH = os.path.join(ROOT_PATH, 'parsed_data')
PARSED_DATA_ETF_PATH = os.path.join(PARSED_DATA_ROOT_PATH, 'ETF')
PARSED_DATA_SHARE_PATH = os.path.join(PARSED_DATA_ROOT_PATH, 'share')

# ========================== 输出路径（模型/特征/结果） ==========================

OUTPUT_PATH = os.path.join(ROOT_PATH, 'output')
MODEL_PATH_ETF = os.path.join(OUTPUT_PATH, 'model_etf.pkl')
MODEL_PATH_SHARE = os.path.join(OUTPUT_PATH, 'model_share.pkl')
FEATURE_COL_PATH_ETF = os.path.join(OUTPUT_PATH, 'feature_cols_etf.txt')
FEATURE_COL_PATH_SHARE = os.path.join(OUTPUT_PATH, 'feature_cols_share.txt')
FEATURE_SAVE_PATH = os.path.join(OUTPUT_PATH, 'features.parquet')
BACKTEST_OUTPUT_ETF = os.path.join(OUTPUT_PATH, 'backtest_all_etf')
BACKTEST_OUTPUT_SHARE = os.path.join(OUTPUT_PATH, 'backtest_all_share')

# ========================== 标签与特征工程参数 ==========================

HORIZON = 8
THRESHOLD = 0.00005
TICK_THRESHOLD = 1
ROLLING_WINDOW = 5
VERBOSE = True

# ========================== ETF 代码表路径 & 涨停池路径 ==========================

ETF_CODE_CSV_PATH = os.path.join(os.path.dirname(__file__), 'T0_ETF_withdrawal.csv')
LIMIT_UP_SAVE_PATH = os.path.join(ROOT_PATH, 'limit_up_list')

# ========================== MySQL 涨停股票及日内ETF提取配置 ==========================

STOCK_LIB_MYSQL_SLAVE = {
    "host": "139.9.175.151",
    "port": 3306,
    "db": "db_stock",
    "user": "quant_read",
    "password": "QRead_92194017"
}

# ========================== TORA 实时行情订阅配置 ==========================

MULTICAST_ADDRESS = "udp://224.224.224.15:7889"
LOCAL_IF_ADDRESS = "10.168.9.17"  # 本地请根据实际网卡改写
SENDER_IF_ADDRESS = ""

# ========================== ETF订阅列表 ==========================

# SH_Securities = [
#     b"501018", b"501021", b"501023", b"501025", b"501300", b"501301", b"501302", b"501303", b"501305", b"501306",
#     b"501307", b"501310", b"501311", b"501312", b"510900", b"511010", b"511020", b"511030", b"511060", b"511070",
#     b"511090", b"511100", b"511110", b"511130", b"511160", b"511180", b"511190", b"511200", b"511220", b"511260",
#     b"511270", b"511360", b"511380", b"511520", b"511580", b"511600", b"511620", b"511650", b"511660", b"511670",
#     b"511690", b"511700", b"511770", b"511800", b"511810", b"511820", b"511830", b"511850", b"511860", b"511880",
#     b"511900", b"511910", b"511920", b"511930", b"511950", b"511960", b"511970", b"511980", b"511990"
# ]
#
# SZ_Securities = [
#     b"159001", b"159003", b"159005", b"159302", b"159303", b"159312", b"159316", b"159318", b"159323", b"159329",
#     b"159331", b"159333", b"159395", b"159396", b"159397", b"159398", b"159501", b"159502", b"159506", b"159509",
#     b"159513", b"159518", b"159519", b"159529", b"159545", b"159557", b"159561", b"159567", b"159568", b"159569",
#     b"159570", b"159577", b"159605", b"159607", b"159612", b"159615", b"159632", b"159636", b"159649", b"159650",
#     b"159651", b"159655", b"159659", b"159660"
# ]


# # ========================== ETF订阅列表(高波动版本) ==========================
SH_Securities = [b"513090"]
SZ_Securities = [
    b"159529"
    # b"159529",b"159509",b"159518",b"159329",b"159570",
    # b"159567",b"159612",b"159632",b"159605",b"159561",
    # b"159636",b"159655",b"159506",b"159323",b"159615",
    # b"159659",b"159501",b"159660",b"159568",b"159607"
]

# ========================== 高频波动ETF白名单（用于训练） ==========================
TOP20_ETF_LIST = [
    b"159529",b"159509",b"159518",b"159329",b"159570",
    b"159567",b"159612",b"159632",b"159605",b"159561",
    b"159636",b"159655",b"159506",b"159323",b"159615",
    b"159659",b"159501",b"159660",b"159568",b"159607"
]

# ========================== 说明性字段列（不参与训练） ==========================

FEATURE_COLS = [
    'imbalance1', 'imbalance5', 'depth1', 'depth5',
    'spread', 'delta_vol', 'orderflow', 'cancel_rate'
]

# ========================== 交易配置 ==========================

TRADER_CONFIG = {
    "user_id": "00030557",           # 操作员账户（同客户号）
    "password": "17522830",          # 交易密码（非登录密码）
    "account_id": "00030557",        # 资金账户
    "department_id": "0001",         # 默认客户号前四位
    "sse_id": "A00030557",           # 上交所股东账户
    "sz_id": "700030557",            # 深交所股东账户（目前未用，可留作备用）
    "front": "tcp://210.14.72.21:4400",  # 模拟环境交易前置地址
}

# ========================== 模拟测试配置 ==========================
config = {
    "UserID": "00044321",                 # 用户代码
    "Password": "78716665",               # 登录密码
    "InvestorID": "11160150",             # 投资者ID
    "DepartmentID": "3202",               # 部门ID
    "AccountID": "00044359",              # 资金账户
    "SSE_ShareHolderID": "A00044359",     # 沪市股东账号
    "SZSE_ShareHolderID": "700044359"     # 深市股东账号
}

