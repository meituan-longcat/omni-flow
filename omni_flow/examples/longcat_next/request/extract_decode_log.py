#!/usr/bin/env python3
import argparse
import re
import sys
'''
用法
python3 omni_flow/examples/longcat_next/request/extract_decode_log.py omni_flow/examples/longcat_next/omni_flow.log
'''
PATTERN = re.compile(r"Decode batch,\s*#running-req:.*?#queue-req:\s*\d+")


def main():
    parser = argparse.ArgumentParser(description="Extract 'Decode batch' lines from a log file.")
    parser.add_argument("log", help="Path to the input log file")
    parser.add_argument("-o", "--output", default="omni_flow/examples/longcat_next/decode_log.log")
    args = parser.parse_args()

    count = 0
    with open(args.log, "r", encoding="utf-8", errors="replace") as fin, \
            open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            m = PATTERN.search(line)
            if m:
                fout.write(line if line.endswith("\n") else line + "\n")
                count += 1

    print(f"Extracted {count} lines -> {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
