# === 可重试错误关键字列表（小写匹配） ===
# 若捕获的异常信息包含以下任一子串，则会自动尝试重新下单
import time
import os
from datetime import datetime

RETRYABLE_ERRORS = [
    "network error",
    "connection reset",
    "暂时不可用",
    "系统繁忙",
    "timeout",
    "超时"
]

def submit_order_with_retry(trader, order, max_retries=3, wait_seconds=2):
    """
    提交订单并自动重试机制：
    - trader：交易对象（须含 ReqOrderInsert 方法和 __req_id 自增属性）
    - order：报单请求字段对象
    - max_retries：最大重试次数（默认3次）
    - wait_seconds：每次重试间等待秒数（默认2秒）
    返回值：
        True 表示下单成功；False 表示最终失败（含不可重试异常或重试超限）
    """
    for attempt in range(1, max_retries + 1):
        try:
            # trader.ReqOrderInsert 需要 req_id，尝试自动生成
            # 若 order 已有 req_id，可在外部传入；此处假定 order 只需传递 order 字段
            # 这里假设 trader 有 ._TraderSpi__req_id 属性自增
            if hasattr(trader, "_TraderSpi__req_id"):
                trader._TraderSpi__req_id += 1
                req_id = trader._TraderSpi__req_id
            else:
                req_id = 1
            # 发起下单请求，返回 0 表示成功，其它为错误码
            result = trader.ReqOrderInsert(order, req_id)
            if result == 0:
                print(f"[✓] 下单成功（第 {attempt} 次尝试）")
                return True
            else:
                print(f"[×] 下单失败（第 {attempt} 次），错误码: {result}")
        except Exception as e:
            error_msg = str(e).lower()
            print(f"[×] 下单异常（第 {attempt} 次）: {e}")
            # 判断是否为可重试错误（关键字匹配），否则跳过重试
            if not any(keyword in error_msg for keyword in RETRYABLE_ERRORS):
                print("[×] 错误不可重试，跳过")
                # 将错误信息写入 trade_log.txt，包含标的代码、价格、方向等
                try:
                    log_path = os.path.join(os.path.dirname(__file__), "../output/trade_log.txt")
                    os.makedirs(os.path.dirname(log_path), exist_ok=True)
                    with open(log_path, "a") as logf:
                        logf.write(f"{datetime.now()} | {getattr(order, 'SecurityID', '?')} | {getattr(order, 'LimitPrice', '?')} | {getattr(order, 'Direction', '?')} | 下单异常不可重试: {e}\n")
                except Exception:
                    pass
                return False
        time.sleep(wait_seconds)
    print("[×] 达到最大重试次数，跳过该信号")
    # 将错误信息写入 trade_log.txt，包含标的代码、价格、方向等
    try:
        log_path = os.path.join(os.path.dirname(__file__), "../output/trade_log.txt")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a") as logf:
            logf.write(f"{datetime.now()} | {getattr(order, 'SecurityID', '?')} | {getattr(order, 'LimitPrice', '?')} | {getattr(order, 'Direction', '?')} | 下单重试失败\n")
    except Exception:
        pass
    return False

# === 最大允许滑点比例（默认 0.15%） ===
SLIPPAGE_THRESHOLD = 0.0015

# === 实时价格获取函数（需根据实际行情接口替换） ===
def get_real_time_price(symbol):
    """
    获取实时价格函数（占位）：
    - 实际部署中应替换为接入实盘行情接口
    """
    # TODO: 替换为从行情接口中获取 symbol 当前价格
    return 1.0  # 占位返回

# === 涨跌停价占位函数（如有行情模块可替换为实际行情获取） ===
def get_upper_limit_price(symbol):
    """
    获取指定标的的涨停/跌停价（当前为占位返回）：
    - 实际部署应使用行情接口查询
    """
    # TODO: 替换为真实行情数据
    # 注意：返回的是占位值，如需实际使用请接入行情接口
    return 9999

def get_lower_limit_price(symbol):
    """
    获取指定标的的涨停/跌停价（当前为占位返回）：
    - 实际部署应使用行情接口查询
    """
    # TODO: 替换为真实行情数据
    # 注意：返回的是占位值，如需实际使用请接入行情接口
    return 0
#!/usr/bin/python3
# -*- coding: UTF-8 -*-

import traderapi
import json
import pandas as pd
from datetime import datetime

''' 注意: 如果提示找不到_tradeapi 且与已发布的库文件不一致时,可自行重命名为_tradeapi.so (windows下为_tradeapi.pyd)'''

# 投资者账户
InvestorID = "39800010662801";
'''
该默认账号为共用连通测试使用,自有测试账号请到n-sight.com.cn注册并从个人中心获取交易编码,不是网站登录密码,不是手机号
实盘交易时，取客户号，请注意不是资金账号或咨询技术支持
'''

# 操作员账户
UserID = "39800010662801";  # 同客户号保持一致即可

# 资金账户
AccountID = "39800010662801";  # 以Req(TradingAccount)查询的为准

# 登陆密码
Password = "818323";  # N视界注册模拟账号的交易密码，不是登录密码

DepartmentID = "0001";  # 生产环境默认客户号的前4位

SSE_ShareHolderID = 'A413202570'  # 不同账号的股东代码需要接口ReqQryShareholderAccount去查询
SZ_ShareHolderID = '0391717815'  # 不同账号的股东代码需要接口ReqQryShareholderAccount去查询


class TraderSpi(traderapi.CTORATstpTraderSpi):
    def __init__(self, api):
        traderapi.CTORATstpTraderSpi.__init__(self)
        self.__api = api
        self.__req_id = 0
        self.__front_id = 0
        self.__session_id = 0

    def OnFrontConnected(self) -> "void":
        print('OnFrontConnected')

        # 获取终端信息
        self.__req_id += 1
        ret = self.__api.ReqGetConnectionInfo(self.__req_id)
        if ret != 0:
            print('ReqGetConnectionInfo fail, ret[%d]' % ret)

    def OnFrontDisconnected(self, nReason: "int") -> "void":
        print('OnFrontDisconnected: [%d]' % nReason)

    def OnRspGetConnectionInfo(self, pConnectionInfoField: "CTORATstpConnectionInfoField",
                               pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('inner_ip_address[%s]' % pConnectionInfoField.InnerIPAddress)
            print('inner_port[%d]' % pConnectionInfoField.InnerPort)
            print('outer_ip_address[%s]' % pConnectionInfoField.OuterIPAddress)
            print('outer_port[%d]' % pConnectionInfoField.OuterPort)
            print('mac_address[%s]' % pConnectionInfoField.MacAddress)

            # 请求登录
            login_req = traderapi.CTORATstpReqUserLoginField()

            # 支持以用户代码、资金账号和股东账号方式登录
            # （1）以用户代码方式登录
            login_req.LogInAccount = UserID
            login_req.LogInAccountType = traderapi.TORA_TSTP_LACT_UserID
            # （2）以资金账号方式登录
            # login_req.DepartmentID = DepartmentID
            # login_req.LogInAccount = AccountID
            # login_req.LogInAccountType = traderapi.TORA_TSTP_LACT_AccountID
            # （3）以上海股东账号方式登录
            # login_req.LogInAccount = SSE_ShareHolderID
            # login_req.LogInAccountType = traderapi.TORA_TSTP_LACT_SHAStock
            # （4）以深圳股东账号方式登录
            # login_req.LogInAccount = SZSE_ShareHolderID
            # login_req.LogInAccountType = traderapi.TORA_TSTP_LACT_SZAStock

            # 支持以密码和指纹(移动设备)方式认证
            # （1）密码认证
            # 密码认证时AuthMode可不填
            # login_req.AuthMode = traderapi.TORA_TSTP_AM_Password
            login_req.Password = Password
            # （2）指纹认证
            # 非密码认证时AuthMode必填
            # login_req.AuthMode = traderapi.TORA_TSTP_AM_FingerPrint
            # login_req.DeviceID = '03873902'
            # login_req.CertSerial = '9FAC09383D3920CAEFF039'

            # 终端信息采集
            # UserProductInfo填写终端名称
            login_req.UserProductInfo = 'HXGFQW4J05'
            # 按照监管要求填写终端信息
            login_req.TerminalInfo = 'PC;IIP=NA;IPORT=NA;LIP=10.168.9.17;MAC=b0:26:28:ee:4e:68;HD=0080bf5837a194572c00a29ccbf098cd'
            # 以下内外网IP地址若不填则柜台系统自动采集，若填写则以终端填值为准报送
            # login_req.MacAddress = '5C-87-9C-96-F3-E3'
            # login_req.InnerIPAddress = '10.0.1.102'
            # login_req.OuterIPAddress = '58.246.43.50'

            # 启用动态口令（如需要）
            # login_req.DynamicPassword = '47KgxA0s'

            self.__req_id += 1
            ret = self.__api.ReqUserLogin(login_req, self.__req_id)
            if ret != 0:
                print('ReqUserLogin fail, ret[%d]' % ret)

        else:
            print('GetConnectionInfo fail, [%d] [%d] [%s]!!!' % (nRequestID, pRspInfoField.ErrorID,
                                                                 pRspInfoField.ErrorMsg))

    def OnRspUserLogin(self, pRspUserLoginField: "traderapi.CTORATstpRspUserLoginField",
                       pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('Login success! [%d]' % nRequestID)

            self.__front_id = pRspUserLoginField.FrontID
            self.__session_id = pRspUserLoginField.SessionID

            if 0:
                # 修改密码
                req_field = traderapi.CTORATstpUserPasswordUpdateField()
                req_field.UserID = UserID
                req_field.OldPassword = Password
                req_field.NewPassword = '123456'

                self.__req_id += 1
                ret = self.__api.ReqUserPasswordUpdate(req_field, self.__req_id)
                if ret != 0:
                    print('ReqUserPasswordUpdate fail, ret[%d]' % ret)
                return

            if 0:
                # 查询合约
                req_field = traderapi.CTORATstpQrySecurityField()
                # 以下字段不填表示不设过滤条件，即查询全部合约
                # req_field.ExchangeID = traderapi.TORA_TSTP_EXD_SSE
                # req_field.SecurityID = '600000'
                self.__req_id += 1
                ret = self.__api.ReqQrySecurity(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQrySecurity fail, ret[%d]' % ret)

            if 0:
                # 查询投资者
                req_field = traderapi.CTORATstpQryInvestorField()
                # 以下字段不填表示不设过滤条件
                # req_field.InvestorID = InvestorID
                self.__req_id += 1
                ret = self.__api.ReqQryInvestor(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQryInvestor fail, ret[%d]' % ret)

            if 1:
                # 查询股东账号
                req_field = traderapi.CTORATstpQryShareholderAccountField()
                # 以下字段不填表示不设过滤条件，即查询所有股东账号
                # req_field.ExchangeID = traderapi.TORA_TSTP_EXD_SSE
                self.__req_id += 1
                ret = self.__api.ReqQryShareholderAccount(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQryShareholderAccount fail, ret[%d]' % ret)

            if 0:
                # 查询资金账号
                req_field = traderapi.CTORATstpQryTradingAccountField()
                # 以下字段不填表示不设过滤条件，即查询所有资金账号
                req_field.InvestorID = InvestorID
                req_field.DepartmentID = DepartmentID
                req_field.AccountID = AccountID
                self.__req_id += 1
                ret = self.__api.ReqQryTradingAccount(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQryTradingAccount fail, ret[%d]' % ret)

            if 0:
                # 查询报单
                req_field = traderapi.CTORATstpQryOrderField()
                # 以下字段不填表示不设过滤条件，即查询所有报单
                # req_field.SecurityID = '600000'
                # req_field.InsertTimeStart = '09:35:00'
                # req_field.InsertTimeEnd = '10:00:00'
                # IsCancel字段填1表示只查询可撤报单
                # req_field.IsCancel = 1
                self.__req_id += 1
                ret = self.__api.ReqQryOrder(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQryOrder fail, ret[%d]' % ret)

            # ==== 新增：登录成功后自动查询持仓，半动态同步 ====
            if 1:
                # 查询持仓以更新 position_snapshot.txt
                req_field = traderapi.CTORATstpQryPositionField()
                self.__req_id += 1
                ret = self.__api.ReqQryPosition(req_field, self.__req_id)
                if ret != 0:
                    print('ReqQryPosition fail, ret[%d]' % ret)

            if 1:
                # 请求报单
                from datetime import datetime
                import os
                # 检查是否在交易核心时段
                now_time = datetime.now().time()
                if not (datetime.strptime("09:30", "%H:%M").time() <= now_time <= datetime.strptime("14:57", "%H:%M").time()):
                    print(f"[跳过] 当前不在交易核心时段（09:30~14:57），已跳过下单")
                    return

                req_field = traderapi.CTORATstpInputOrderField()

                # 从信号文件加载交易参数（自动匹配最新模型信号文件）
                import glob
                file_list = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "../output/trade_signal_h*.txt")))
                if not file_list:
                    print("[×] 未发现任何 trade_signal_h*.txt 文件")
                    return
                signal_path = file_list[-1]
                if not os.path.exists(signal_path):
                    print(f"[✓] 登录成功，但未发现 signal 文件: {signal_path}")
                    return

                with open(signal_path, "r", encoding="utf-8-sig") as f:
                    try:
                        lines = list(f)
                        # 跳过表头和空行、美观分隔线
                        lines = [line for line in lines if line.strip() and not line.startswith("timestamp") and not line.startswith("-")]
                        if not lines:
                            print(f"[!] 信号文件中无有效数据")
                            return
                        last_line = lines[-1].strip()
                        tokens = last_line.split()
                        if len(tokens) != 5:
                            print(f"[!] 信号格式错误: {last_line}")
                            return
                        timestamp = tokens[0] + " " + tokens[1]
                        symbol = tokens[2]
                        price = tokens[3]
                        signal = tokens[4]
                        # 兼容 symbol, signal 字节类型
                        if isinstance(symbol, bytes):
                            symbol = symbol.decode()
                        symbol = str(symbol).strip().upper()
                        # === symbol 校验：必须为数字和大写字母且长度在5-10 ===
                        if not symbol or not symbol.isalnum() or len(symbol) < 5 or len(symbol) > 10 or not symbol.isupper():
                            print(f"[风控] 无效标的代码: {symbol}")
                            return
                        if isinstance(signal, bytes):
                            signal = signal.decode()
                        signal = str(signal).strip().lower()
                        print(f"[✓] 读取信号成功: {symbol}, {price}, {signal}")
                        try:
                            price = float(price)
                        except ValueError:
                            print(f"[风控] 解析价格失败，非浮点数: {price}")
                            return
                        # === 价格合理性判断（防止价格为 0、涨停/跌停等误报） ===
                        if price <= 0:
                            print(f"[风控] 无效信号价格为 0，symbol={symbol}，跳过下单")
                            return
                        upper_limit = get_upper_limit_price(symbol)
                        lower_limit = get_lower_limit_price(symbol)
                        if upper_limit == 9999 or lower_limit == 0:
                            print("[警告] 涨跌停价为占位值，跳过风控判断")
                        else:
                            if price >= upper_limit:
                                print(f"[风控] 报价接近或等于涨停价，symbol={symbol}, price={price:.4f} ≥ 涨停价={upper_limit:.4f}，跳过")
                                return
                            if price <= lower_limit:
                                print(f"[风控] 报价接近或等于跌停价，symbol={symbol}, price={price:.4f} ≤ 跌停价={lower_limit:.4f}，跳过")
                                return
                        # === 价格滑点容忍机制 ===
                        current_price = get_real_time_price(symbol)  # TODO: 替换为你的实盘价格获取方法
                        if abs(current_price - price) / price > SLIPPAGE_THRESHOLD:
                            with open(os.path.join(os.path.dirname(__file__), "../output/trade_log.txt"), "a", encoding="utf-8-sig") as logf:
                                logf.write(f"{datetime.now()} | {symbol} | {price} | {signal} | 滑点过大跳过下单\n")
                            print(f"[风控] 滑点过大，当前价: {current_price:.4f}, 信号价: {price:.4f}，拒绝下单")
                            return
                        # === 移动止盈逻辑判断 ===
                        if signal == "sell":
                            rolling_path = os.path.join(os.path.dirname(__file__), "../output/rolling_max_return.txt")
                            try:
                                if os.path.exists(rolling_path):
                                    with open(rolling_path, "r", encoding="utf-8-sig") as f_rolling:
                                        for line in f_rolling:
                                            tokens = line.strip().split(",")
                                            if len(tokens) != 3:
                                                continue
                                            t_symbol, t_max_ret, t_now_ret = tokens
                                            # 确保 symbol 类型和大小写一致
                                            t_symbol = str(t_symbol).strip().upper()
                                            if t_symbol == symbol:
                                                t_max_ret = float(t_max_ret)
                                                t_now_ret = float(t_now_ret)
                                                # 最高涨幅超过0.6%，但当前价格回落超过0.5%（即低于最高涨幅0.1%以内）
                                                if t_max_ret >= 0.006 and (t_max_ret - t_now_ret) >= 0.005:
                                                    print(f"[止盈策略] 达到移动止盈条件，symbol={symbol}, max_ret={t_max_ret:.4%}, now_ret={t_now_ret:.4%}")
                                                    break
                                                else:
                                                    print(f"[止盈策略] 不满足移动止盈条件，跳过卖出")
                                                    return
                            except Exception as e:
                                import traceback
                                print(f"[异常] 读取 rolling_max_return.txt 失败: {e}")
                                traceback.print_exc()
                                return
                    except Exception as e:
                        print(f"[!] 解析信号失败: {e}")
                        return

                # === 风控：加载已买入记录，避免重复买入 ===
                buy_record_path = os.path.join(os.path.dirname(__file__), "../output/buy_record.txt")
                bought_symbols = set()
                if os.path.exists(buy_record_path):
                    with open(buy_record_path, "r", encoding="utf-8-sig") as f:
                        for line in f:
                            s = line.strip()
                            if isinstance(s, bytes):
                                s = s.decode()
                            s = str(s).strip().upper()
                            if s:
                                bought_symbols.add(s)

                if signal == "buy" and symbol in bought_symbols:
                    print(f"[风控] 已买入标的 {symbol}，封仓逻辑触发，拒绝重复买入")
                    with open(os.path.join(os.path.dirname(__file__), "../output/trade_log.txt"), "a", encoding="utf-8-sig") as logf:
                        logf.write(f"{datetime.now()} | {symbol} | {signal} | 跳过重复买入\n")
                    return

                # === 风控：空仓限制卖出，读取持仓快照 ===
                position_path = os.path.join(os.path.dirname(__file__), "../output/position_snapshot.txt")
                held_symbols = set()
                if os.path.exists(position_path):
                    with open(position_path, "r", encoding="utf-8-sig") as f:
                        for line in f:
                            s = line.strip()
                            if isinstance(s, bytes):
                                s = s.decode()
                            s = str(s).strip().upper()
                            if s:
                                held_symbols.add(s)

                if signal == "sell" and symbol not in held_symbols:
                    print(f"[风控] 当前无持仓 {symbol}，禁止卖出")
                    with open(os.path.join(os.path.dirname(__file__), "../output/trade_log.txt"), "a", encoding="utf-8-sig") as logf:
                        logf.write(f"{datetime.now()} | {symbol} | {signal} | 空仓禁止卖出\n")
                    return

                # 股东代码和交易所选择逻辑
                if symbol.startswith("6"):
                    req_field.ExchangeID = traderapi.TORA_TSTP_EXD_SSE
                    req_field.ShareholderID = SSE_ShareHolderID
                else:
                    req_field.ExchangeID = traderapi.TORA_TSTP_EXD_SZSE
                    req_field.ShareholderID = SZ_ShareHolderID

                req_field.SecurityID = symbol  # 证券代码
                req_field.Direction = traderapi.TORA_TSTP_D_Buy if signal == "buy" else traderapi.TORA_TSTP_D_Sell  # 买卖方向
                req_field.VolumeTotalOriginal = 100  # 下单股数（现保持为固定值）
                '''
                固定价格申报指令：

                上交所支持限价指令和最优五档剩撤、最优五档剩转限两种市价指令，对于科创板额外支持本方最优和对手方最优两种市价指令和盘后
                深交所支持限价指令和立即成交剩余撤销、全额成交或撤销、本方最优、对手方最优和最优五档剩撤五种市价指令
                限价指令和上交所科创板盘后固定价格申报指令需填写报单价格，其它市价指令无需填写报单价格
                以下以上交所限价指令为例，其它指令参考开发指南相关说明填写OrderPriceType、TimeCondition和VolumeCondition三个字段：
                '''
                req_field.LimitPrice = float(price)  # 限价价格

                req_field.OrderPriceType = traderapi.TORA_TSTP_OPT_LimitPrice
                req_field.TimeCondition = traderapi.TORA_TSTP_TC_GFD
                req_field.VolumeCondition = traderapi.TORA_TSTP_VC_AV

                '''
                OrderRef为报单引用，类型为整型，该字段报单时为选填
                若不填写，则系统会为每笔报单自动分配一个报单引用
                若填写，则需保证同一个TCP会话下报单引用严格单调递增，不要求连续递增，至少需从1开始编号
                '''
                # req_field.OrderRef = 1

                '''
                InvestorID为选填，若填写则需保证填写正确
                Operway为委托方式，根据券商要求填写，无特殊说明置空即可
                终端自定义字段，终端可根据需要填写如下字段的值，该字段值不会被柜台系统修改，在报单回报和查询报单时返回给终端
                '''
                # req_field.SInfo = 'sinfo'
                # req_field.IInfo = 123

                '''
                其它字段置空
                '''

                # === 使用下单重试机制 ===
                order_success = submit_order_with_retry(self.__api, req_field)
                if order_success:
                    # 信号消费锁定
                    done_path = os.path.join(os.path.dirname(__file__), "../output/trade_signal_done.txt")
                    with open(done_path, "a", encoding="utf-8-sig") as done_file:
                        done_file.write(last_line + "\n")
                    with open(signal_path, "r", encoding="utf-8-sig") as f:
                        lines = f.readlines()
                    # 保护性空文件写入检查
                    with open(signal_path, "w", encoding="utf-8-sig") as f:
                        if lines:
                            f.writelines(lines[:-1])  # 删除最后一行
                    # 写入风控买入记录（去重）
                    if signal == "buy":
                        # 重新读取已买入集合，防止并发问题
                        bought_symbols = set()
                        if os.path.exists(buy_record_path):
                            with open(buy_record_path, "r", encoding="utf-8-sig") as f:
                                for line in f:
                                    s = line.strip()
                                    if isinstance(s, bytes):
                                        s = s.decode()
                                    s = str(s).strip().upper()
                                    if s:
                                        bought_symbols.add(s)
                        if symbol not in bought_symbols:
                            with open(buy_record_path, "a", encoding="utf-8-sig") as f:
                                f.write(symbol + "\n")

                    # 写入风控交易日志
                    with open(os.path.join(os.path.dirname(__file__), "../output/trade_log.txt"), "a", encoding="utf-8-sig") as f:
                        f.write(f"{datetime.now()} | {symbol} | {price} | {signal} | 成功下单\n")

            if 0:
                # 请求撤单
                req_field = traderapi.CTORATstpInputOrderActionField()

                req_field.ExchangeID = traderapi.TORA_TSTP_EXD_SSE
                req_field.ActionFlag = traderapi.TORA_TSTP_AF_Delete
                # 撤单支持以下两种方式定位原始报单：
                # （1）报单引用方式
                # req_field.FrontID = self.__front_id
                # req_field.SessionID = self.__session_id
                # req_field.OrderRef = 1
                # （2）系统报单编号方式
                req_field.OrderSysID = '110019400000005'
                # OrderActionRef报单操作引用，用法同报单引用，可根据需要选填
                '''
                终端自定义字段，终端可根据需要填写如下字段的值，该字段值不会被柜台系统修改，在查询撤单时返回给终端
                '''
                # req_field.SInfo = 'sinfo'
                # req_field.IInfo = 123
                '''
                委托方式字段根据券商要求填写，无特殊说明置空即可
                其它字段置空
                '''
                self.__req_id += 1
                ret = self.__api.ReqOrderAction(req_field, self.__req_id)
                if ret != 0:
                    print('ReqOrderAction fail, ret[%d]' % ret)

            if 0:
                # 查询集中交易资金
                req_field = traderapi.CTORATstpReqInquiryJZFundField()
                req_field.DepartmentID = DepartmentID
                req_field.AccountID = AccountID
                req_field.CurrencyID = traderapi.TORA_TSTP_CID_CNY
                self.__req_id += 1
                ret = self.__api.ReqInquiryJZFund(req_field, self.__req_id)
                if ret != 0:
                    print('ReqInquiryJZFund fail, ret[%d]' % ret)

            if 0:
                # 资金转移(包括资金调拨和银证转账)
                req_field = traderapi.CTORATstpInputTransferFundField()
                req_field.DepartmentID = DepartmentID
                req_field.AccountID = AccountID
                req_field.CurrencyID = traderapi.TORA_TSTP_CID_CNY
                req_field.Amount = 100000.0
                '''
                转移方向：
                TORA_TSTP_TRNSD_MoveIn表示资金从集中交易柜台调拨至快速交易柜台
                TORA_TSTP_TRNSD_MoveOut表示资金从快速交易柜台调拨至集中交易柜台
                TORA_TSTP_TRNSD_StockToBank表示证券快速交易系统资金转入银行，即出金
                TORA_TSTP_TRNSD_BankToStock表示银行资金转入证券快速交易系统，即入金
                以下说明各场景下字段填值：
                '''
                # （1）资金从集中交易柜台调拨至快速交易柜台
                req_field.TransferDirection = traderapi.TORA_TSTP_TRNSD_MoveIn
                # （2）资金从快速交易柜台调拨至集中交易柜台
                # req_field.TransferDirection = traderapi.TORA_TSTP_TRNSD_MoveOut
                # （3）证券快速交易系统资金转入银行，需填写银行代码和资金密码
                # req_field.TransferDirection = traderapi.TORA_TSTP_TRNSD_StockToBank
                # req_field.BankID = traderapi.TORA_TSTP_BKID_CCB
                # req_field.AccountPassword = '123456'
                # （4）银行资金转入证券快速交易系统，需填写银行代码和银行卡密码
                # req_field.TransferDirection = traderapi.TORA_TSTP_TRNSD_BankToStock
                # req_field.BankID = traderapi.TORA_TSTP_BKID_CCB
                # req_field.BankPassword = '123456'
                '''
                申请流水号ApplySerial字段为选填字段
                若不填写则柜台系统会自动生成一个申请流水号
                若填写则需保证同一个TCP会话下申请流水号不重复
                '''
                # req_field.ApplySerial = 1
                self.__req_id += 1
                ret = self.__api.ReqTransferFund(req_field, self.__req_id)
                if ret != 0:
                    print('ReqTransferFund fail, ret[%d]', ret)

            if 0:
                '''登出,目前登出成功连接会立即被柜台系统断开，终端不会收到OnRspUserLogout应答
                连接断开后接口内部会触发重新连接，为不使连接成功后又触发重新登录，需终端做好逻辑控制
                一般情况下若希望登出，直接调用Release接口即可，释放成功连接将被终端强制关闭，Release接口调用注意事项见下文说明
                '''
                req_field = traderapi.CTORATstpUserLogoutField()
                self.__req_id += 1
                ret = self.__api.ReqUserLogout(req_field, self.__req_id)
                if ret != 0:
                    print('ReqUserLogout fail, ret[%d]' % ret)
        else:
            print('Login fail!!! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))
        return

    def OnRspUserPasswordUpdate(self, pUserPasswordUpdateField: "CTORATstpUserPasswordUpdateField",
                                pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('OnRspUserPasswordUpdate: OK! [%d]' % nRequestID)
        else:
            print('OnRspUserPasswordUpdate: Error! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspOrderInsert(self, pInputOrderField: "CTORATstpInputOrderField", pRspInfoField: "CTORATstpRspInfoField",
                         nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('OnRspOrderInsert: OK! [%d]' % nRequestID)
        else:
            print('OnRspOrderInsert: Error! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspOrderAction(self, pInputOrderActionField: "CTORATstpInputOrderActionField",
                         pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('OnRspOrderAction: OK! [%d]' % nRequestID)
        else:
            print('OnRspOrderAction: Error! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspInquiryJZFund(self, pRspInquiryJZFundField: "CTORATstpRspInquiryJZFundField",
                           pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('OnRspInquiryJZFund: OK! [%d] [%.2f] [%.2f]'
                  % (nRequestID, pRspInquiryJZFundField.UsefulMoney, pRspInquiryJZFundField.FetchLimit))
        else:
            print('OnRspInquiryJZFund: Error! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspTransferFund(self, pInputTransferFundField: "CTORATstpInputTransferFundField",
                          pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int") -> "void":
        if pRspInfoField.ErrorID == 0:
            print('OnRspTransferFund: OK! [%d]' % nRequestID)
        else:
            print('OnRspTransferFund: Error! [%d] [%d] [%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRtnOrder(self, pOrderField: "CTORATstpOrderField") -> "void":
        print(
            'OnRtnOrder: InvestorID[%s] SecurityID[%s] OrderRef[%d] OrderLocalID[%s] LimitPrice[%.2f] VolumeTotalOriginal[%d] OrderSysID[%s] OrderStatus[%s]'
            % (pOrderField.InvestorID, pOrderField.SecurityID, pOrderField.OrderRef, pOrderField.OrderLocalID,
               pOrderField.LimitPrice, pOrderField.VolumeTotalOriginal, pOrderField.OrderSysID,
               pOrderField.OrderStatus))

    def OnRtnTrade(self, pTradeField: "CTORATstpTradeField") -> "void":
        print(
            'OnRtnTrade: TradeID[%s] InvestorID[%s] SecurityID[%s] OrderRef[%d] OrderLocalID[%s] Price[%.2f] Volume[%d]'
            % (pTradeField.TradeID, pTradeField.InvestorID, pTradeField.SecurityID,
               pTradeField.OrderRef, pTradeField.OrderLocalID, pTradeField.Price, pTradeField.Volume))
        # === 成交日志记录 ===
        log_dir = os.path.join(os.path.dirname(__file__), "../log/trade_records")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"trade_log_{datetime.now().strftime('%Y%m%d')}.csv")
        trade_data = {
            "时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "证券代码": pTradeField.SecurityID,
            "买卖方向": pTradeField.Direction,
            "成交价格": pTradeField.Price,
            "成交数量": pTradeField.Volume,
            "成交编号": pTradeField.TradeID,
            "委托编号": pTradeField.OrderSysID,
            "报单引用": pTradeField.OrderRef
        }
        df = pd.DataFrame([trade_data])
        if os.path.exists(log_path):
            df.to_csv(log_path, mode="a", header=False, index=False, encoding="utf-8-sig")
        else:
            df.to_csv(log_path, mode="w", header=True, index=False, encoding="utf-8-sig")
        print(f"[成交日志] 已记录: {trade_data}")
        # === 若为买入方向，则记录持仓成本到 position_detail.txt ===
        # Direction 字段为 b'1' 表示买入（bytes类型）；如为字符串则去掉 .decode() 和 b 前缀
        direction = pTradeField.Direction
        if isinstance(direction, bytes):
            is_buy = direction == b'1'
        else:
            is_buy = direction == '1'
        if is_buy:
            position_log_dir = os.path.join(os.path.dirname(__file__), "../output")
            os.makedirs(position_log_dir, exist_ok=True)
            position_log_path = os.path.join(position_log_dir, "position_detail.txt")
            security_id = pTradeField.SecurityID
            if isinstance(security_id, bytes):
                security_id = security_id.decode()
            # 去重：只记录未重复的标的
            existed_symbols = set()
            if os.path.exists(position_log_path):
                with open(position_log_path, "r") as f:
                    for line in f:
                        s = line.strip().split(",")[0]
                        if isinstance(s, bytes):
                            s = s.decode()
                        s = str(s).strip().upper()
                        if s:
                            existed_symbols.add(s)
            if str(security_id).strip().upper() not in existed_symbols:
                position_record = f"{security_id}, {pTradeField.Price:.4f}, {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                try:
                    with open(position_log_path, "a") as f:
                        f.write(position_record)
                except Exception as e:
                    print(f"[异常] 写入持仓记录失败: {e}")
                print(f"[持仓记录] 已记录买入：{position_record.strip()}")

    def OnRtnMarketStatus(self, pMarketStatusField: "CTORATstpMarketStatusField") -> "void":
        print('OnRtnMarketStatus: MarketID[%s] MarketStatus[%s]'
              % (pMarketStatusField.MarketID, pMarketStatusField.MarketStatus))

    def OnRspQrySecurity(self, pSecurityField: "CTORATstpSecurityField", pRspInfoField: "CTORATstpRspInfoField",
                         nRequestID: "int", bIsLast: "bool") -> "void":
        if bIsLast != 1:
            print(
                'OnRspQrySecurity[%d]: SecurityID[%s] SecurityName[%s] MarketID[%s] OrderUnit[%s] OpenDate[%s] UpperLimitPrice[%.2f] LowerLimitPrice[%.2f]'
                % (nRequestID, pSecurityField.SecurityID, pSecurityField.SecurityName, pSecurityField.MarketID,
                   pSecurityField.OrderUnit, pSecurityField.OpenDate, pSecurityField.UpperLimitPrice,
                   pSecurityField.LowerLimitPrice))
        else:
            print('查询合约结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspQryInvestor(self, pInvestorField: "CTORATstpInvestorField", pRspInfoField: "CTORATstpRspInfoField",
                         nRequestID: "int", bIsLast: "bool") -> "void":
        if bIsLast != 1:
            print('OnRspQryInvestor[%d]: InvestorID[%s]  Operways[%s]'
                  % (nRequestID, pInvestorField.InvestorID,
                     pInvestorField.Operways))
        else:
            print('查询投资者结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspQryShareholderAccount(self, pShareholderAccountField: "CTORATstpShareholderAccountField",
                                   pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int",
                                   bIsLast: "bool") -> "void":
        if bIsLast != 1:
            print('OnRspQryShareholderAccount[%d]: InvestorID[%s] ExchangeID[%s] ShareholderID[%s]'
                  % (nRequestID, pShareholderAccountField.InvestorID, pShareholderAccountField.ExchangeID,
                     pShareholderAccountField.ShareholderID))
        else:
            print('查询股东账户结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspQryTradingAccount(self, pTradingAccountField: "CTORATstpTradingAccountField",
                               pRspInfoField: "CTORATstpRspInfoField", nRequestID: "int", bIsLast: "bool") -> "void":
        if bIsLast != 1:
            print(
                'OnRspQryTradingAccount[%d]: DepartmentID[%s] InvestorID[%s] AccountID[%s] CurrencyID[%s] UsefulMoney[%.2f] FetchLimit[%.2f]'
                % (nRequestID, pTradingAccountField.DepartmentID, pTradingAccountField.InvestorID,
                   pTradingAccountField.AccountID, pTradingAccountField.CurrencyID,
                   pTradingAccountField.UsefulMoney, pTradingAccountField.FetchLimit))
        else:
            print('查询资金账号结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspQryOrder(self, pOrderField: "CTORATstpOrderField", pRspInfoField: "CTORATstpRspInfoField",
                      nRequestID: "int", bIsLast: "bool") -> "void":
        if bIsLast != 1:
            print(
                'OnRspQryOrder[%d]: SecurityID[%s] OrderLocalID[%s] OrderRef[%d] OrderSysID[%s] VolumeTraded[%d] OrderStatus[%s] OrderSubmitStatus[%s], StatusMsg[%s]'
                % (nRequestID, pOrderField.SecurityID, pOrderField.OrderLocalID, pOrderField.OrderRef,
                   pOrderField.OrderSysID,
                   pOrderField.VolumeTraded, pOrderField.OrderStatus, pOrderField.OrderSubmitStatus,
                   pOrderField.StatusMsg))
        else:
            print('查询报单结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))

    def OnRspQryPosition(self, pPositionField: "CTORATstpPositionField", pRspInfoField: "CTORATstpRspInfoField",
                         nRequestID: "int", bIsLast: "bool") -> "void":
        # 写入持仓标的到 position_snapshot.txt
        log_dir = os.path.join(os.path.dirname(__file__), "../output")
        os.makedirs(log_dir, exist_ok=True)
        pos_path = os.path.join(log_dir, "position_snapshot.txt")
        if pRspInfoField.ErrorID == 0 and pPositionField:
            try:
                security_id = pPositionField.SecurityID
                if isinstance(security_id, bytes):
                    security_id = security_id.decode()
                security_id = str(security_id).strip().upper()
                # 去重：只写入未重复的标的
                existed_symbols = set()
                if os.path.exists(pos_path):
                    with open(pos_path, "r") as f:
                        for line in f:
                            s = line.strip()
                            if isinstance(s, bytes):
                                s = s.decode()
                            s = str(s).strip().upper()
                            if s:
                                existed_symbols.add(s)
                if security_id not in existed_symbols:
                    with open(pos_path, "a") as f:
                        f.write(f"{security_id}\n")
            except Exception as e:
                print(f"[!] 写入持仓快照失败: {e}")
        if bIsLast != 1:
            print('OnRspQryPosition[%d]: InvestorID[%s] SecurityID[%s] HistoryPos[%d] TodayBSPos[%d] TodayPRPos[%d]'
                  % (nRequestID, pPositionField.InvestorID, pPositionField.SecurityID, pPositionField.HistoryPos,
                     pPositionField.TodayBSPos, pPositionField.TodayPRPos))
        else:
            print('查询持仓结束[%d] ErrorID[%d] ErrorMsg[%s]'
                  % (nRequestID, pRspInfoField.ErrorID, pRspInfoField.ErrorMsg))


if __name__ == '__main__':
    # 打印接口版本号
    print("TradeAPI Version:::" + traderapi.CTORATstpTraderApi_GetApiVersion())

    # 创建接口对象
    # pszFlowPath为私有流和公有流文件存储路径，若订阅私有流和公有流且创建多个接口实例，每个接口实例应配置不同的路径
    # bEncrypt为网络数据是否加密传输，考虑数据安全性，建议以互联网方式接入的终端设置为加密传输
    api = traderapi.CTORATstpTraderApi.CreateTstpTraderApi('./flow', False)

    # 创建回调对象
    spi = TraderSpi(api)

    # 注册回调接口
    api.RegisterSpi(spi)

    if 1:  # 模拟环境，TCP 直连Front方式
        # 注册单个交易前置服务地址
        TD_TCP_FrontAddress = "tcp://220.82.167.31:6500"  # 仿真交易环境
        # TD_TCP_FrontAddress="tcp://210.14.72.15:4400" #24小时环境A套
        # TD_TCP_FrontAddress="tcp://210.14.72.16:9500" #24小时环境B套
        api.RegisterFront(TD_TCP_FrontAddress)
        # 注册多个交易前置服务地址，用逗号隔开 形如: api.RegisterFront("tcp://10.0.1.101:6500,tcp://10.0.1.101:26500")
        print("TD_TCP_FensAddress[sim or 24H]::%s\n" % TD_TCP_FrontAddress)

    else:  # 模拟环境，FENS名字服务器方式
        TD_TCP_FensAddress = "tcp://210.14.72.21:42370";  # 模拟环境通用fens地址
        '''********************************************************************************
        * 注册 fens 地址前还需注册 fens 用户信息，包括环境编号、节点编号、Fens 用户代码等信息
        * 使用名字服务器的好处是当券商系统部署方式发生调整时外围终端无需做任何前置地址修改
        * *****************************************************************************'''
        fens_user_info_field = traderapi.CTORATstpFensUserInfoField()
        fens_user_info_field.FensEnvID = "stock"  # 必填项，暂时固定为“stock”表示普通现货柜台
        fens_user_info_field.FensNodeID = "sim"  # 必填项，生产环境需按实际填写,仿真环境为sim
        fens_user_info_field.FensNodeID = "24a"  # 必填项，生产环境需按实际填写,24小时A套环境为24a
        # fens_user_info_field.FensNodeID="24b" #必填项，生产环境需按实际填写,24小时B套环境为24b
        api.RegisterFensUserInfo(fens_user_info_field)
        api.RegisterNameServer(TD_TCP_FensAddress)
        # 注册名字服务器地址，支持多服务地址逗号隔开 形如:api.RegisterNameServer('tcp://10.0.1.101:52370,tcp://10.0.1.101:62370')
        print("TD_TCP_FensAddress[%s]::%s\n" % (fens_user_info_field.FensNodeID, TD_TCP_FensAddress))

    # 订阅私有流
    api.SubscribePrivateTopic(traderapi.TORA_TERT_QUICK)
    # 订阅公有流
    api.SubscribePublicTopic(traderapi.TORA_TERT_QUICK)
    '''**********************************
	*	TORA_TERT_RESTART, 从日初开始
	*	TORA_TERT_RESUME, 从断开时候开始
	*	TORA_TERT_QUICK, 从最新时刻开始
	*************************************'''
    # 启动接口
    api.Init()

    # 等待程序结束
    input()

    # 释放接口对象
    api.Release()