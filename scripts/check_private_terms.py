#!/usr/bin/env python3
"""公开仓库隐私检查器：结构型模式 + 字面量清单。

本仓库是公开仓库，检查目标只有一个：**任何将被发布的内容**。因此所有扫描都走
git grep（只看被跟踪/已暂存/历史中的内容），.opencode/、.qoder/、tmp/、data/ 等 gitignore
目录天然不在扫描范围内——敏感词清单自己不会被扫到，也不会被扫成"命中"。

用法:
    python3 scripts/check_private_terms.py --tree                  # 当前工作树（默认）
    python3 scripts/check_private_terms.py --staged                # 暂存区（提交前跑）
    python3 scripts/check_private_terms.py --all                   # 全部历史树 + 全部提交信息
    python3 scripts/check_private_terms.py --tree --structural-only  # 仅结构型扫描（公开 CI）

选项:
    --terms-dir PATH    字面量清单目录（默认依次探测环境变量 CSV_PLOT_PRIVACY_DIR、
                        <repo>/.opencode/privacy、主仓 git-common-dir 旁的 .opencode/privacy、
                        脚本所在目录）
    --terms-file PATH   额外加载一份字面量清单（自测/应急用，可重复）
    --structural-only   跳过字面量词表，仅执行结构型模式扫描（供无词表的公开 CI 使用）
    --message-file PATH 额外检查一条待提交信息（配合 commit-msg 钩子）
    --max-print N       最多打印多少条命中（默认 40，仍会统计总数）

退出码:
    0 = 干净    1 = 有命中    2 = 配置错误（未传 --structural-only 且清单缺失——**不会**静默放行）

两类检查:
    结构型：UNC 主机、/Users/<名字>、file URI、Windows 盘符用户目录。
            白名单只含合成词（fileserver/host/x/demo 等），真实主机名会被拦下。
    字面量：private_terms.*.txt 里的真实标识，大小写不敏感 + 子串匹配。
            清单缺失即 exit 2，避免"换台机器清单没带 → 虚假的干净信号"。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PRIVACY_ENV_VAR = "CSV_PLOT_PRIVACY_DIR"

# ---------- 结构型白名单：只允许合成标识 ----------
ALLOWED_HOSTS = {
    "fileserver", "host", "h", "s", "x", "cwd", "server", "share",
    "demo", "example", "localhost", "local",
}
ALLOWED_LOCAL_USERS = {
    "demo", "x", "user", "test", "example", "me", "you",
    # [2026-09-21] 仓库作者本人的历史本机用户名（GitHub handle Melon793 已公开），
    # 非客户数据；沿用"作者邮箱不处理"的同一决定。见历史文档里的 file URI 引用。
    "melon",
}

# ---------- 结构型候选（git grep -E 粗筛，python 侧精筛）----------
# 注意：候选必须尽量窄——历史上 URL 极多，粗筛吐出太多行会拖慢 --all。
STRUCT_ERES = [
    r"\\\\[A-Za-z0-9_.-]+",                # UNC 反斜杠：\\host\share
    r"//[A-Za-z0-9_-]+/",                  # 正斜杠主机：不含点，天然排除 github.com 等超链接
    r"/Users/[A-Za-z0-9_.-]*[A-Za-z0-9]",  # POSIX 本机用户目录
    "file://" + "/",                       # file URI
    r"[A-Za-z]:\\\\Users",                 # Windows 盘符用户目录
]

TERMS_FILES = ["private_terms.local.txt", "private_terms.data.txt"]
ALLOW_FILE = "private_terms.allow.txt"
# 明细展开上限：字面量命中超过这么多文件时只列文件，不再逐行精查
MAX_DETAIL = 30


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    # Windows 控制台默认 cp936，git 输出是 UTF-8；显式指定编码避免解码崩溃。
    # core.quotepath=false 让中文文件名按原样输出，而不是八进制转义。
    return subprocess.run(["git", "-c", "core.quotepath=false",
                           "-C", str(repo), *args],
                          capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def _has_terms_file(directory: Path) -> bool:
    return any((directory / name).exists() for name in TERMS_FILES)


def resolve_terms_dir(repo: Path, explicit_dir: Path | None = None) -> Path | None:
    """按优先级探测字面量清单目录（支持 worktree 自动定位主仓 .opencode/privacy）。"""
    candidates: list[Path] = []
    if explicit_dir is not None:
        return explicit_dir.resolve()
    env_dir = os.environ.get(PRIVACY_ENV_VAR, "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(repo / ".opencode" / "privacy")

    r = git(repo, "rev-parse", "--git-common-dir")
    if r.returncode == 0:
        raw = r.stdout.strip()
        if raw:
            common_dir = Path(raw)
            if not common_dir.is_absolute():
                common_dir = (repo / common_dir).resolve()
            else:
                common_dir = common_dir.resolve()
            candidates.append(common_dir.parent / ".opencode" / "privacy")

    candidates.append(SCRIPT_DIR)

    for candidate in candidates:
        if candidate.is_dir() and _has_terms_file(candidate):
            return candidate.resolve()
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return None


def _read_lines(path: Path) -> list[str]:
    try:
        return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
    except OSError as e:
        print(f"[!] 无法读取 {path}: {e}", file=sys.stderr)
        sys.exit(2)


def load_terms(extra: list[Path], terms_dir: Path | None = None) -> list[str]:
    """terms = (local ∪ data) − allow；另加 --terms-file 指定项。"""
    terms: set[str] = set()
    base_dir = terms_dir if terms_dir is not None else SCRIPT_DIR
    for name in TERMS_FILES:
        p = base_dir / name
        if p.exists():
            terms.update(_read_lines(p))
    allow: set[str] = set()
    ap = base_dir / ALLOW_FILE
    if ap.exists():
        allow = set(_read_lines(ap))
    for f in extra:
        terms.update(_read_lines(f))
    allow_lower = {a.lower() for a in allow}
    terms = {t for t in terms if t.lower() not in allow_lower}
    if not terms:
        print("[!] 未找到任何字面量清单（private_terms.local.txt / .data.txt）。", file=sys.stderr)
        print("    这是配置错误而非'干净'：清单必须随本机存在，缺失时停止检查。", file=sys.stderr)
        print("    恢复：确保 .opencode/privacy/private_terms.local.txt 存在，"
              "或通过 --terms-dir / CSV_PLOT_PRIVACY_DIR 指定目录；"
              "公开 CI 环境请显式传 --structural-only。", file=sys.stderr)
        sys.exit(2)
    # 去重且按长度降序（长词优先，输出更好读）
    return sorted(terms, key=lambda s: (-len(s), s))


def grep(repo: Path, mode: str, *args: str) -> subprocess.CompletedProcess:
    """按模式构造 git grep 调用。"""
    base = ["grep", "-I"]
    if mode == "all":
        revs = git(repo, "rev-list", "--all").stdout.split()
        if not revs:
            return subprocess.CompletedProcess([], 1, "", "")
        # Windows CreateProcess 命令行上限约 32K 字符：分批传 revs，
        # 否则 --all 会因参数过长报 WinError 206。
        chunk = 200
        outs: list[str] = []
        rc = 1
        for i in range(0, len(revs), chunk):
            r = git(repo, *base, *args, *revs[i:i + chunk])
            outs.append(r.stdout)
            if r.returncode == 0:
                rc = 0
        return subprocess.CompletedProcess([], rc, "".join(outs), "")
    if mode == "staged":
        return git(repo, *base, "--cached", *args)
    return git(repo, *base, *args)  # tree


def _detail(repo: Path, mode: str, target: str, terms: list[str]) -> list[str]:
    """对单个命中目标做精查，回答"命中的是哪个词、在哪一行"。"""
    args = ["-I", "-n", "-i", "-F", "-o", *[f"-e{t}" for t in terms]]
    if mode == "all":
        sha, _, path = target.partition(":")
        r = git(repo, "grep", *args, sha, "--", path)
        prefix = f"{sha[:10]}:{path}"
    elif mode == "staged":
        r = git(repo, "grep", *args, "--cached", "--", target)
        prefix = target
    else:
        r = git(repo, "grep", *args, "--", target)
        prefix = target
    out = []
    for ln in r.stdout.splitlines():
        # tree/staged: path:lineno:match     all: sha:path:lineno:match
        parts = ln.split(":", 3 if mode == "all" else 2)
        if len(parts) < (4 if mode == "all" else 3):
            continue
        lineno, matched = parts[-2], parts[-1]
        out.append(f"{prefix}:{lineno}: 命中 {matched!r}")
    return out


def scan_literals(repo: Path, mode: str, terms: list[str]) -> list[str]:
    if not terms:
        return []
    r = grep(repo, mode, "-l", "-i", "-F", *[f"-e{t}" for t in terms])
    entries = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if not entries:
        return []
    # 按路径归并：--all 模式下同一文件会在每个含它的提交里各出现一次
    by_path: dict[str, list[str]] = {}
    for e in entries:
        path = e.partition(":")[2] if mode == "all" else e
        by_path.setdefault(path, []).append(e)

    hits: list[str] = []
    for path, ents in list(by_path.items())[:MAX_DETAIL]:
        hits.extend(_detail(repo, mode, ents[0], terms))
        if len(ents) > 1:
            hits.append(f"{path}: 另有 {len(ents) - 1} 个历史提交同样含此文件")
    if len(by_path) > MAX_DETAIL:
        rest = list(by_path)[MAX_DETAIL:]
        hits.append(f"…另有 {len(rest)} 个文件命中（明细未展开）：" + ", ".join(rest[:5]))
    return hits


# ---------- 结构型精筛 ----------
def _host_ok(host: str) -> bool:
    return host.lower() in ALLOWED_HOSTS


def structural_hits(text: str) -> list[str]:
    """对一段文本做结构型判定，返回可疑片段。"""
    out: list[str] = []
    # 1) 反斜杠 UNC：\\host\...
    for m in re.finditer(r"\\\\[A-Za-z0-9_.-]+\\", text):
        host = m.group(0)[2:-1]
        if not _host_ok(host):
            out.append(f"UNC 主机 '{host}'")
    # 2) 正斜杠主机：//host/...，排除 scheme:// 与 file URI 里的多斜杠段
    for m in re.finditer(r"(?<![A-Za-z0-9+.:/])//([A-Za-z0-9_.-]+)/", text):
        host = m.group(1)
        if "." in host:          # 超链接/FQDN，交给字面量清单兜底
            continue
        if not _host_ok(host):
            out.append(f"POSIX 主机 '{host}'")
    # 3) /Users/<名字>
    for m in re.finditer(r"/Users/([A-Za-z0-9_.-]*[A-Za-z0-9])", text):
        seg = m.group(1)
        if seg.lower() not in ALLOWED_LOCAL_USERS:
            out.append(f"本机用户 '{seg}'")
    # 4) file URI（放行 <合成名>、<省略号占位>、{f-string 模板}）
    file_uri_prefix = "file://" + "/"
    for m in re.finditer(file_uri_prefix, text):
        rest = text[m.end():m.end() + 64]
        if rest.startswith("{"):      # URI 模板占位，如 file:///{resource_path('icon.ico')}
            continue
        mm = re.match(r"Users/([^\s`/]*)", rest)
        seg = mm.group(1) if mm else ""
        is_placeholder = seg == "" or seg[0] in "….．"
        if mm and (is_placeholder or seg.lower() in ALLOWED_LOCAL_USERS):
            continue
        out.append(file_uri_prefix + " 绝对路径")
    # 5) Windows 盘符用户目录
    for m in re.finditer(r"[A-Za-z]:\\" + "Users" + r"\\", text):
        out.append(f"Windows 用户目录 '{m.group(0)}'")
    return out


def scan_structural(repo: Path, mode: str) -> list[str]:
    r = grep(repo, mode, "-n", "-E", *[f"-e{e}" for e in STRUCT_ERES])
    hits: list[str] = []
    grouped: dict[tuple[str, str], set[str]] = {}
    for raw in r.stdout.splitlines():
        parts = raw.split(":", 3 if mode == "all" else 2)
        if mode == "all":
            if len(parts) < 4:
                continue
            sha, path, lineno, text = parts
            where = f"{sha[:10]}:{path}:{lineno}"
        else:
            if len(parts) < 3:
                continue
            path, lineno, text = parts
            where = f"{path}:{lineno}"
        for bad in structural_hits(text):
            if mode == "all":
                # 同一文件在多个历史提交里重复出现，按 (路径, 命中类型) 归并，
                # 否则 --all 会把 3000+ 条重复项淹没成噪声。
                grouped.setdefault((path, bad), set()).add(sha[:10])
            else:
                hits.append(f"{where}: {bad}")
    if mode == "all":
        for (path, bad), shas in sorted(grouped.items()):
            uniq = sorted(shas)
            more = f"（{len(uniq)} 个提交）" if len(uniq) > 1 else ""
            hits.append(f"{uniq[0]}:{path}: {bad}{more}")
    return hits


def scan_messages(repo: Path, mode: str, terms: list[str],
                  message_file: Path | None) -> list[str]:
    hits: list[str] = []
    if mode == "all":
        body = git(repo, "log", "--all", "--format=%H%x09%B").stdout
    else:
        body = ""
    if message_file is not None:
        try:
            body += message_file.read_text(encoding="utf-8")
        except OSError as e:
            print(f"[!] 无法读取提交信息 {message_file}: {e}", file=sys.stderr)
            sys.exit(2)
    if not body:
        return hits
    low = body.lower()
    for t in terms:
        n = low.count(t.lower())
        if n:
            hits.append(f"提交信息中出现字面量 {t!r} × {n}")
    return hits


def main() -> None:
    # 统一输出 UTF-8（Windows 控制台/管道默认 cp1252/cp936 会把中文替换成 ?）。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
    ap = argparse.ArgumentParser(description="公开仓库隐私检查器")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--tree", action="store_true", help="当前工作树（默认）")
    group.add_argument("--staged", action="store_true", help="暂存区")
    group.add_argument("--all", action="store_true", help="全部历史树 + 提交信息")
    ap.add_argument("--terms-dir", type=Path, default=None,
                    help="字面量清单目录（覆盖环境变量与自动探测）")
    ap.add_argument("--terms-file", type=Path, action="append", default=[],
                    help="额外字面量清单（可重复）")
    ap.add_argument("--structural-only", action="store_true",
                    help="仅执行结构型模式扫描（跳过字面量词表，供公开 CI 使用）")
    ap.add_argument("--message-file", type=Path, default=None)
    ap.add_argument("--max-print", type=int, default=40)
    ap.add_argument("--repo", type=Path, default=Path.cwd())
    args = ap.parse_args()
    mode = "all" if args.all else ("staged" if args.staged else "tree")

    repo = args.repo.resolve()
    if git(repo, "rev-parse", "--git-dir").returncode != 0:
        print(f"[!] 不是 git 仓库：{repo}", file=sys.stderr)
        sys.exit(2)

    if args.structural_only:
        terms: list[str] = []
        print(f"模式={mode}(structural-only)  仓库={repo}")
    else:
        terms_dir = resolve_terms_dir(repo, args.terms_dir)
        terms = load_terms(args.terms_file, terms_dir=terms_dir)
        print(f"模式={mode}  字面量 {len(terms)} 条  仓库={repo}")

    lit = [] if args.structural_only else scan_literals(repo, mode, terms)
    stru = scan_structural(repo, mode)
    msg = [] if args.structural_only else scan_messages(repo, mode, terms, args.message_file)

    all_hits = (
        [f"[字面量] {h}" for h in lit]
        + [f"[结构] {h}" for h in stru]
        + [f"[信息] {h}" for h in msg]
    )
    for line in all_hits[: args.max_print]:
        print("  " + line)
    if len(all_hits) > args.max_print:
        print(f"  …还有 {len(all_hits) - args.max_print} 条未显示")

    if all_hits:
        print(f"\n✗ 发现 {len(all_hits)} 处可疑内容（字面量 {len(lit)} / "
              f"结构 {len(stru)} / 提交信息 {len(msg)}）")
        sys.exit(1)
    if args.structural_only:
        print("\n✓ 干净：无结构型可疑路径")
    else:
        print("\n✓ 干净：无字面量命中，无结构型可疑路径")


if __name__ == "__main__":
    main()
