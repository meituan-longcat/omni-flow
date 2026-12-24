#!/usr/bin/env python3
"""Enumerate boundary mechanisms, including retained legacy callers.

This lexical inventory is deliberately not a proof of transitively nonblocking
execution. Each family must also be reviewed against BOUNDARIES.md.
"""
import argparse,json,re
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
PATTERNS={
 'gil_entry':r'Python::with_gil|\bwith_python\(',
 'gil_detach':r'\.without_gil\(|\.allow_threads\(',
 'python_callback':r'\.call_method[01]?\(|\.call[01]\(py[,)]',
 'python_business_dispatch':r'\bsdk_call\(|\bsdk_stream\(|\bsdk_stream_call\(',
 'python_async_dispatch':r'\bsdk_awaitable\(|\bsubmit_python\(|\brun_coroutine_threadsafe\(',
 'python_executor':r'\bThreadPoolExecutor\(|\brun_in_executor\(|\bto_thread\(',
 'native_wait':r'\.blocking_wait\(|\bblock_on\(|std::thread::sleep\(',
 'native_owner_loop_dispatch':r'\bDispatchSender\b|\bNativeDispatchPort\b|\bCallbackDispatcher\b',
 'native_async_io':r'\bcall_async\(|\bcall_json_async\(|\bPool::new\(',
 'python_future_adapter':r'\bwrap_future\(|\bawait_native\(|\bawait_owned\(',
 'native_future_adapter':r'\bfuture_to_python\(|\bdirect_future_to_python\(|\bowned_future_to_python\(',
}
def scan():
 result=[]
 for parent in [ROOT/'omni_flow',ROOT/'utils']:
  for path in sorted(parent.rglob('*')):
   if path.suffix not in {'.py','.rs'} or not path.is_file():continue
   rel=path.relative_to(ROOT)
   if any(p in {'target','.venv','__pycache__','tests','examples','ci','.git'} for p in rel.parts) or path.name.startswith('test_') or path==Path(__file__).resolve():continue
   for line,text in enumerate(path.read_text(errors='replace').splitlines(),1):
    if text.lstrip().startswith(('#','//','*')):continue
    for kind,pattern in PATTERNS.items():
     if re.search(pattern,text):result.append(dict(path=str(rel),line=line,kind=kind,code=text.strip()))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args();rows=scan()
 report={'scope':'runtime lexical boundary sites; transitive review required','counts':dict(Counter(x['kind'] for x in rows)),'sites':rows}
 if a.output:a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 else:print(json.dumps(report,ensure_ascii=False,indent=2))
