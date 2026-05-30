#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
parse_x_jdb.py
解析 x.jdb 的启发式脚本：
 - 如果是 SQLite：导出表结构与若干样本行（并以 JSON/CSV 保存）
 - 否则：提取可读字符串、扫描 zlib 压缩块并尝试解压、启发式解析长度前缀记录
 - 输出结果到 ./dump_x_jdb/ 和 x_jdb_strings.txt

用法:
    python parse_x_jdb.py /path/to/x.jdb

作者: ChatGPT (为减字数据提取准备)
"""
import sys
import os
import io
import re
import json
import struct
import sqlite3
import zlib
from collections import Counter

FILENAME = "x.jdb"
OUTDIR = "dump_x_jdb"
SAMPLE_ROWS = 1000000

os.makedirs(OUTDIR, exist_ok=True)

def is_sqlite_file(path):
    try:
        with open(path, "rb") as f:
            h = f.read(16)
        return h.startswith(b"SQLite format 3")
    except Exception:
        return False

def dump_sqlite(path):
    print("[*] Detected SQLite format. Dumping tables...")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cur = conn.cursor()
    cur.execute("SELECT name, type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name;")
    objs = cur.fetchall()
    meta = {"tables": []}
    for name, kind in objs:
        meta["tables"].append({"name": name, "type": kind})
    with open(os.path.join(OUTDIR, "sqlite_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # For each table, export columns and sample rows
    for name, kind in objs:
        if kind.lower() != "table":
            continue
        try:
            cur.execute(f"PRAGMA table_info('{name}')")
            cols = [r[1] for r in cur.fetchall()]
            cur.execute(f"SELECT * FROM '{name}' LIMIT {SAMPLE_ROWS}")
            rows = cur.fetchall()
            print(f"  Table `{name}` columns={cols} rows_sample={len(rows)}")
            # save sample as json
            sample = [dict(zip(cols, row)) for row in rows]
            with open(os.path.join(OUTDIR, f"{name}_sample.json"), "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False, indent=2)
            # save as csv-ish
            csv_path = os.path.join(OUTDIR, f"{name}_sample.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(",".join(cols) + "\n")
                for r in rows:
                    # make simple csv-safe
                    line = []
                    for v in r:
                        if v is None:
                            line.append("")
                        else:
                            s = str(v).replace('"', '""')
                            if "," in s or "\n" in s:
                                s = f'"{s}"'
                            line.append(s)
                    f.write(",".join(line) + "\n")
        except Exception as e:
            print("    (failed to dump table)", name, e)
    conn.close()
    print(f"[*] SQLite dump done -> {OUTDIR}\n")

def extract_readable_strings(path, min_len=4, max_results=200000):
    """
    从文件中提取可读字符串：包含中文、英文、数字、下划线、IDS 符号等
    返回 list（去重后的，按出现频率排序）
    """
    b = open(path, "rb").read()
    # 尝试用 utf-8 解码并用正则抽取
    s = b.decode("utf-8", errors="ignore")
    # 匹配中文块或英数字符串
    pattern = re.compile(r"[\u4e00-\u9fff]{%d,}|[A-Za-z0-9_\-\.\:]{%d,}|[⿰⿱⿴⿵⿻]{2,}" % (min_len, min_len))
    found = pattern.findall(s)
    # 计数和去重，按频率排序
    cnt = Counter(found)
    items = [k for k,_ in cnt.most_common()]
    # 限制长度
    return items[:max_results]

def find_zlib_chunks(path):
    """
    扫描字节流中可能的 zlib 压缩块头（0x78 0x9C/0x01/0xDA/0x5E 等）
    尝试解压这些块并返回解压成功的文本块（utf-8 解码成功的）
    """
    data = open(path, "rb").read()
    results = []
    # common zlib headers: 78 9C, 78 01, 78 DA
    candidates = []
    for m in re.finditer(b"\x78[\x01\x5E\x9C\xDA]", data):
        candidates.append(m.start())
    # also try a sliding window every N bytes if few candidates
    if len(candidates) < 20:
        step = 256
        candidates = sorted(set(candidates + list(range(0, len(data), step))))
    seen = 0
    for off in candidates:
        # try decompressing from off to off+chunk up to some max
        for length in (256, 1024, 4096, 16384, 65536):
            chunk = data[off:off+length]
            try:
                dec = zlib.decompress(chunk)
                # decode if possible
                try:
                    s = dec.decode("utf-8")
                except:
                    s = None
                results.append({"offset": off, "length": len(chunk), "decomp_len": len(dec), "text": s})
                seen += 1
                break
            except Exception:
                continue
        if seen >= 200:
            break
    return results

def heuristic_length_prefixed_records(path, max_records=1000):
    """
    启发式尝试：许多二进制格式存储记录前会写4字节长度
    扫描全文件，寻找合理的 length + utf-8 数据对
    返回 (offset, length, decoded_text) 列表（只保留 decode 成功且长度合理的）
    """
    data = open(path, "rb").read()
    results = []
    N = len(data)
    i = 0
    while i < N - 8:
        # read little-endian uint32 as length
        length = struct.unpack_from("<I", data, i)[0]
        # skip obviously invalid lengths
        if 1 <= length <= 20000 and i+4+length <= N:
            chunk = data[i+4:i+4+length]
            try:
                s = chunk.decode("utf-8")
                # require some chinese or IDS-like tokens or ascii words
                if re.search(r"[\u4e00-\u9fff]|⿰|⿱|IDS|部首|偏旁", s):
                    results.append((i, length, s[:2000]))
                    if len(results) >= max_records:
                        break
                    # skip ahead a bit
                    i += 4 + length
                    continue
            except Exception:
                pass
        i += 1
    return results

def main(path):
    print(f"[*] Parsing file: {path}")
    if not os.path.exists(path):
        print("File not found.")
        return
    if is_sqlite_file(path):
        dump_sqlite(path)
        print("[*] Also extracting readable strings for completeness...")
        strs = extract_readable_strings(path, min_len=2)
        with open(os.path.join(OUTDIR, "x_jdb_strings.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(strs))
        print(f"[*] Wrote strings -> {os.path.join(OUTDIR, 'x_jdb_strings.txt')}")
        return

    # 非 SQLite，做深度二进制分析
    print("[*] Not SQLite. Doing binary heuristics...")

    # 1) extract readable strings
    print("  - extracting readable strings...")
    strs = extract_readable_strings(path, min_len=3, max_results=50000)
    # filter to lines that look promising for '减字' (部首、IDS、glyph、stroke、radical)
    keywords = ["部首", "偏旁", "偏旁部首", "IDS", "⿰", "⿱", "glyph", "radical", "stroke", "component", "radicals", "components", "strokes"]
    filtered = [s for s in strs if any(k.lower() in s.lower() for k in keywords) or re.search(r"[\u4e00-\u9fff]", s)]
    # save full strings and filtered
    with open(os.path.join(OUTDIR, "x_jdb_strings_all.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(strs))
    with open(os.path.join(OUTDIR, "x_jdb_strings_filtered.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(filtered))

    print(f"    -> extracted {len(strs)} raw tokens, {len(filtered)} filtered tokens (see {OUTDIR})")

    # 2) try find zlib chunks and decompress
    print("  - scanning for zlib-compressed chunks (may be many) ...")
    zres = find_zlib_chunks(path)
    print(f"    found {len(zres)} decompressed candidates (writing first 50)...")
    z_out = os.path.join(OUTDIR, "zlib_decompressed_samples.json")
    with open(z_out, "w", encoding="utf-8") as f:
        json.dump(zres[:200], f, ensure_ascii=False, indent=2)
    print(f"    -> wrote decompressed candidates to {z_out}")

    # 3) heuristic length-prefixed records
    print("  - scanning for length-prefixed utf-8 records (heuristic)...")
    recs = heuristic_length_prefixed_records(path, max_records=300)
    print(f"    found {len(recs)} candidate records (writing...)")
    rec_out = os.path.join(OUTDIR, "length_prefixed_records.json")
    with open(rec_out, "w", encoding="utf-8") as f:
        json.dump([{"offset": o, "length": l, "sample": s} for (o,l,s) in recs], f, ensure_ascii=False, indent=2)
    print(f"    -> wrote candidates to {rec_out}")

    # 4) summary top tokens
    print("  - summarizing top tokens (freq)...")
    cnt = Counter(strs)
    top = cnt.most_common(100)
    with open(os.path.join(OUTDIR, "top_tokens.txt"), "w", encoding="utf-8") as f:
        for k,v in top:
            f.write(f"{v}\t{k}\n")
    print(f"    -> top tokens written to {os.path.join(OUTDIR, 'top_tokens.txt')}")

    # 5) quick heuristic: try to extract utf-8 lines separated by nulls/newlines and write those containing IDS-like patterns
    data = open(path, "rb").read()
    try:
        s_full = data.decode("utf-8", errors="ignore")
        candidates = []
        for line in re.split(r'[\r\n\x00]+', s_full):
            if len(line) < 6:
                continue
            if any(k in line for k in keywords) or re.search(r"⿰|⿱|⿴|⿵|⿻|部首|偏旁|IDS|glyph", line):
                candidates.append(line.strip())
        with open(os.path.join(OUTDIR, "candidate_lines.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(candidates[:10000]))
        print(f"    -> wrote candidate lines to {os.path.join(OUTDIR,'candidate_lines.txt')}")
    except Exception as e:
        print("    -> failed to decode full file as utf-8:", e)

    print("\n[*] Done. 请检查目录:", OUTDIR)
    print("  - x_jdb_strings_all.txt / filtered.txt 里可能有减字部件名或 IDS 表达式")
    print("  - zlib_decompressed_samples.json 与 length_prefixed_records.json 可能包含更结构化的文本")
    print("\n建议下一步：")
    print("  1) 用文本编辑器打开 filtered.txt、candidate_lines.txt 搜索 '⿰'、'部首'、'偏旁'、'IDS'。")
    print("  2) 如果发现表/键名（如 glyph / components / strokes / ids），把样本贴出来，我可以继续写精确解析器。")
    print("  3) 如怀疑为某种已知 DB（例如 LevelDB、BerkeleyDB、Java Serialized），把前几 KB 十六进制贴来我可做进一步判断。")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or dump the Guangling Shenqi x.jdb database.")
    parser.add_argument("path", nargs="?", default=FILENAME, help="Path to x.jdb.")
    parser.add_argument("--outdir", default=OUTDIR, help="Directory for extracted metadata samples.")
    args = parser.parse_args()
    OUTDIR = args.outdir
    os.makedirs(OUTDIR, exist_ok=True)
    main(args.path)
