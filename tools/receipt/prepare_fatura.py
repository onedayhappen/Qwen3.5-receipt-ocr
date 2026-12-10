#!/usr/bin/env python3
"""转换 FATURA 数据并生成票据清单。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from receipt.sources import fatura_main

if __name__ == "__main__":
    fatura_main()
