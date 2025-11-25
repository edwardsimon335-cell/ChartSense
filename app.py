import base64
import io
import json
import re
from datetime import datetime, timedelta
from itertools import cycle
from typing import Dict, List, Optional, Tuple

import akshare as ak
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
import streamlit as st
from openai import OpenAI
from streamlit_lightweight_charts_ntf import renderLightweightCharts

# -------------------------------
# 页面基础配置
# -------------------------------
st.set_page_config(page_title="AI K线分析师", layout="wide")
st.title("AI 智能 K 线分析助手 (MVP)")
st.caption("双重渲染：用户端交互式图表 + 后端标准化图像供 AI 分析")


# -------------------------------
# 数据获取与处理函数
# -------------------------------
PERIOD_TO_DAYS = {
    "3mo": 90,
    "6mo": 180,
    "1y": 365,
    "2y": 730,
}

MA_COLORS = ["#ff9800", "#3f51b5", "#4caf50", "#f06292", "#795548"]

AI_ANALYSIS_PROMPT = """
你是一位拥有20年实战经验的华尔街资深技术分析师，同时也是一位耐心的交易教练。你的受众是业余投资者，因此你的分析需要既专业又通俗易懂。

请仔细分析传入的 K 线图（图中包含 MA20 和 MA60 均线，以及下方成交量）。
请严格按照以下 JSON 格式返回分析结果（不要包含 Markdown 代码块标记）：

{
  "signal": "Bullish" 或 "Bearish" 或 "Neutral",
  "confidence": "High" 或 "Medium" 或 "Low",
  "summary": "一句话的市场定调（例如：多头排列，强势突破回踩确认）",
  "technical_analysis": [
    "第一点：趋势分析（基于均线和高低点）",
    "第二点：形态识别（如双底、头肩顶、旗形整理等）",
    "第三点：量价配合（成交量是否验证了价格行为）"
  ],
  "key_levels": {
    "support": "找出的关键支撑位价格（及理由）",
    "resistance": "找出的关键阻力位价格（及理由）"
  },
  "trade_setup": {
    "entry_logic": "建议的入场时机（如：等待回踩 MA20）",
    "stop_loss": "建议的止损逻辑（如：跌破前低 xxx）",
    "risk_warning": "当前最大的风险点是什么"
  }
}

要求：
1. **分析深度：** 不要只描述现象，要解释含义。例如不要说“价格在均线上方”，要说“价格站稳 MA60，确立中期上涨趋势”。
2. **均线逻辑：** 图中有 MA20（快线）和 MA60（慢线），请分析它们的交叉和排列情况。
3. **中文输出：** 所有文本内容必须使用中文。
""".strip()


@st.cache_resource(show_spinner=False)
def get_openai_client() -> Optional[OpenAI]:
    api_key = (
        st.secrets.get("openai", {}).get("api_key")
        if "openai" in st.secrets
        else None
    )
    if not api_key:
        api_key = st.secrets.get("OPENAI_API_KEY")

    if not api_key:
        return None

    return OpenAI(api_key=api_key)


@st.cache_data(show_spinner=False)
def get_stock_data(
    symbol: str, period: str
) -> Tuple[
    Optional[pd.DataFrame],
    Optional[List[Dict[str, float]]],
    Optional[List[Dict[str, float]]],
]:
    """
    使用 AkShare 下载行情数据，并返回满足双重渲染需求的两种格式。

    返回：
        - 原始 DataFrame（索引为日期，列包含 OHLCV），供 mplfinance 使用。
        - 适配 lightweight-charts 的蜡烛图数据列表，每个元素为 dict。
        - 成交量数据列表，用于直方图展示。
    若请求失败或数据为空，返回 (None, None, None)。
    """
    days = PERIOD_TO_DAYS.get(period, 365)
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days)

    try:
        raw_df = ak.stock_us_daily(symbol=symbol.upper(), adjust="qfq")
    except Exception:
        return None, None, None

    if raw_df is None or raw_df.empty:
        return None, None, None

    column_alias = {
        "日期": "Date",
        "date": "Date",
        "time": "Date",
        "开盘": "Open",
        "open": "Open",
        "最高": "High",
        "high": "High",
        "最低": "Low",
        "low": "Low",
        "收盘": "Close",
        "close": "Close",
        "成交量": "Volume",
        "volume": "Volume",
    }

    normalized_df = raw_df.rename(columns=column_alias).copy()

    required_cols = {"Date", "Open", "High", "Low", "Close", "Volume"}
    if not required_cols.issubset(set(normalized_df.columns)):
        return None, None, None

    normalized_df["Date"] = pd.to_datetime(normalized_df["Date"])
    normalized_df = normalized_df[
        (normalized_df["Date"] >= pd.Timestamp(start_date))
        & (normalized_df["Date"] <= pd.Timestamp(end_date))
    ]
    normalized_df = (
        normalized_df[["Date", "Open", "High", "Low", "Close", "Volume"]]
        .dropna()
        .sort_values("Date")
    )
    normalized_df.set_index("Date", inplace=True)
    cleaned_df = normalized_df.copy()

    # 格式化为 lightweight-charts 需要的列表结构
    candle_data: List[Dict[str, float]] = []
    volume_data: List[Dict[str, float]] = []

    for idx, row in cleaned_df.iterrows():
        time_str = idx.strftime("%Y-%m-%d")
        candle_data.append(
            {
                "time": time_str,
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
            }
        )

        volume_color = "#26a69a" if row["Close"] >= row["Open"] else "#ef5350"
        volume_data.append(
            {
                "time": time_str,
                "value": float(row["Volume"]),
                "color": volume_color,
            }
        )

    return cleaned_df, candle_data, volume_data


def generate_static_chart(df: pd.DataFrame, mav_list: List[int]) -> Optional[io.BytesIO]:
    """
    使用 mplfinance 生成标准化的蜡烛图（含均线与成交量），并返回内存 Buffer。
    不写入磁盘，方便直接传给视觉模型或在页面调试展示。
    """
    if df is None or df.empty:
        return None

    # 确保均线列表有序且不重复
    ma_values = sorted(set(mav_list)) if mav_list else None

    fig, _ = mpf.plot(
        df,
        type="candle",
        mav=ma_values,
        volume=True,
        style="yahoo",
        returnfig=True,
        figratio=(12, 6),
        figsize=(12, 6),
    )

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    buffer.seek(0)
    plt.close(fig)
    return buffer


# -------------------------------
# 调用 OpenAI 视觉模型
# -------------------------------
def analyze_chart_with_ai(image_buffer: io.BytesIO) -> Dict[str, str]:
    client = get_openai_client()
    if client is None:
        raise RuntimeError("未配置 OpenAI API Key，请先在 secrets.toml 中添加。")

    image_base64 = base64.b64encode(image_buffer.getvalue()).decode("utf-8")

    response = client.responses.create(
        model="gpt-4o",
        input=[
            {
                "role": "system",
                "content": [{"type": "input_text", "text": AI_ANALYSIS_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "请分析这张图"},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_base64}",
                    },
                ],
            },
        ],
    )

    result_text = response.output[0].content[0].text.strip()
    try:
        return json.loads(result_text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]+\}", result_text)
        if match:
            return json.loads(match.group())
        raise


# -------------------------------
# 侧边栏：参数设置
# -------------------------------
with st.sidebar:
    st.header("参数配置")
    symbol = st.text_input("股票代码 (Symbol)", value="AAPL").upper().strip()
    period = st.selectbox(
        "时间周期 (Period)",
        options=["3mo", "6mo", "1y", "2y"],
        index=2,
    )
    ma_selection = st.multiselect(
        "均线设置 (MA)",
        options=[5, 10, 20, 60],
        default=[20, 60],
        help="选择需要叠加在蜡烛图上的移动平均线",
    )

    st.markdown("---")
    st.caption("提示：点击右侧按钮可触发 AI 智能分析。")


# -------------------------------
# 主体内容：双重渲染布局
# -------------------------------
if not symbol:
    st.warning("请输入有效的股票或加密货币代码。")
    st.stop()

with st.spinner("正在获取最新行情数据..."):
    df_data, candle_series, volume_series = get_stock_data(symbol, period)

if df_data is None or candle_series is None or volume_series is None:
    st.error("未能获取到行情数据，请确认代码是否正确或稍后再试。")
    st.stop()

main_col, debug_col = st.columns([4, 1])

with main_col:
    st.subheader("交互式行情图")
    chart_height = 520

    ma_series: List[Dict[str, Dict]] = []
    color_cycle = cycle(MA_COLORS)
    if not df_data.empty:
        for ma_value in sorted(set(ma_selection)):
            if ma_value <= 1:
                continue
            ma_values = df_data["Close"].rolling(window=ma_value).mean().dropna()
            if ma_values.empty:
                continue
            ma_data = [
                {"time": idx.strftime("%Y-%m-%d"), "value": float(val)}
                for idx, val in ma_values.items()
            ]
            ma_series.append(
                {
                    "type": "Line",
                    "name": f"MA{ma_value}",
                    "data": ma_data,
                    "options": {
                        "pane": 0,
                        "lineWidth": 2,
                        "color": next(color_cycle),
                    },
                }
            )

    series_list: List[Dict] = [
        {
            "type": "Candlestick",
            "name": f"{symbol.upper()} {period}",
            "data": candle_series,
            "options": {
                "pane": 0,
                "upColor": "#26a69a",
                "downColor": "#ef5350",
                "borderUpColor": "#26a69a",
                "borderDownColor": "#ef5350",
                "wickUpColor": "#26a69a",
                "wickDownColor": "#ef5350",
            },
        }
    ]

    series_list.extend(ma_series)
    series_list.append(
        {
            "type": "Histogram",
            "name": "成交量",
            "data": volume_series,
            "options": {
                "pane": 1,
                "priceFormat": {"type": "volume"},
            },
        }
    )

    chart_config = {
        "chart": {
            "height": chart_height,
            "layout": {"backgroundColor": "#FFFFFF", "textColor": "#1F1F1F"},
            "timeScale": {"timeVisible": True, "secondsVisible": False},
            "crosshair": {"mode": 0},
        },
        "series": series_list,
        "options": {
            "localization": {"locale": "zh-CN"},
            "watermark": {
                "visible": True,
                "text": "AI 智能 K 线分析助手",
                "color": "rgba(0, 0, 0, 0.08)",
                "fontSize": 32,
                "horzAlign": "center",
                "vertAlign": "center",
            },
        },
    }

    renderLightweightCharts(
        charts=[chart_config],
        key=f"lw-chart-{symbol}-{period}",
    )

    st.info("图表交互仅用于查看，AI 分析将始终基于完整周期的原始数据。")


with debug_col:
    debug_buffer = generate_static_chart(df_data, ma_selection)

    with st.expander("🛠️ 开发人员调试 (查看 AI 视野)", expanded=False):
        if debug_buffer is None:
            st.warning("生成静态图像失败，请稍后重试。")
        else:
            st.image(debug_buffer, caption=f"{symbol} 标准化蜡烛图", use_container_width=True)
        st.caption("当前叠加均线：{}".format(", ".join(map(str, ma_selection)) or "无"))

    st.markdown("---")
    st.subheader("🚀 AI 深度分析")

    if st.button("🚀 开始 AI 深度分析", use_container_width=True, type="primary"):
        if debug_buffer is None:
            st.warning("暂无可供分析的图像，请稍后再试。")
        else:
            with st.spinner("AI 正在综合分析趋势、形态与量价关系..."):
                try:
                    result = analyze_chart_with_ai(debug_buffer)

                    signal = result.get("signal", "Neutral")
                    confidence = result.get("confidence", "Medium")
                    summary = result.get("summary", "暂无摘要")

                    color_map = {"Bullish": "#4caf50", "Bearish": "#f44336", "Neutral": "#9e9e9e"}
                    color = color_map.get(signal, "#9e9e9e")

                    st.markdown("---")
                    col_sig, col_conf = st.columns([1, 2])

                    with col_sig:
                        st.markdown(
                            f"""
                            <div style='background-color: {color}; padding: 12px; border-radius: 8px; text-align: center; color: white;'>
                                <h3 style='margin:0'>{signal}</h3>
                                <p style='margin:0; font-size: 0.85em'>置信度: {confidence}</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with col_conf:
                        st.markdown(
                            f"""
                            <div style="
                                background:#f4f7ff;
                                border-left:4px solid {color};
                                padding:12px 16px;
                                border-radius:8px;
                                font-size:0.95em;
                                color:#1a1a1a;
                            ">
                                <strong>💡 核心观点：</strong>{summary}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown("<div style='margin-top:12px'></div>", unsafe_allow_html=True)
                    st.subheader("🔍 深度技术解读")
                    analysis_points = result.get("technical_analysis") or []
                    if isinstance(analysis_points, str):
                        analysis_points = [analysis_points]
                    if analysis_points:
                        st.markdown(
                            "<ul style='margin-left:16px;padding-left:0;'>",
                            unsafe_allow_html=True,
                        )
                        for point in analysis_points:
                            st.markdown(f"<li style='margin-bottom:6px;'>{point}</li>", unsafe_allow_html=True)
                        st.markdown("</ul>", unsafe_allow_html=True)
                    else:
                        st.markdown("- 暂无解读")

                    st.subheader("🛡️ 关键攻防位")
                    levels = result.get("key_levels") or {}
                    support = levels.get("support", "--") or "--"
                    resistance = levels.get("resistance", "--") or "--"
                    k1, k2 = st.columns(2)
                    with k1:
                        st.markdown(
                            f"""
                            <div style="border:1px solid #d7f3df;border-radius:8px;padding:12px;">
                                <div style="color:#2e7d32;font-weight:600;">🟢 支撑位 (Support)</div>
                                <div style="font-size:1.1em;margin-top:4px;">{support}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with k2:
                        st.markdown(
                            f"""
                            <div style="border:1px solid #f8d7da;border-radius:8px;padding:12px;">
                                <div style="color:#b71c1c;font-weight:600;">🔴 阻力位 (Resistance)</div>
                                <div style="font-size:1.1em;margin-top:4px;">{resistance}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    with st.expander("📋 查看交易计划与风控建议", expanded=True):
                        setup = result.get("trade_setup") or {}
                        st.markdown(f"**🎯 入场逻辑：** {setup.get('entry_logic', '暂无建议')}")
                        st.markdown(f"**🛑 止损建议：** {setup.get('stop_loss', '暂无建议')}")
                        st.markdown(f"**⚠️ 风险提示：** {setup.get('risk_warning', '暂无提示')}")

                except json.JSONDecodeError:
                    st.warning("AI 返回内容不是有效 JSON，请稍后重试。")
                except Exception as err:
                    st.error(f"分析失败: {err}")

st.markdown(
    "<small>提示：如需重新计算 AI 结果，请调整参数或再次点击“开始 AI 深度分析”。</small>",
    unsafe_allow_html=True,
)


