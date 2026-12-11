"""vm/poke.py: overwrite one Python number in a running process, without running any code in it (D25).

    sudo python3 poke.py PID float OLD NEW [--write]
    sudo python3 poke.py PID int OLD NEW [--write]

Used once, to change the load-control limit and the end of the launch window in the base test run (amendment 4)
without losing the questions in flight. Finds every CPython 3.12 object of that type holding exactly OLD, checks
its type by reading the type's own name, and replaces the value in place. Without --write it only reports.
"""
import argparse
import re
import struct


def regions(pid):
    for line in open(f"/proc/{pid}/maps"):
        m = re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ (\d+)\s*(.*)", line)
        lo, hi, perm, name = int(m[1], 16), int(m[2], 16), m[3], m[5]
        if perm.startswith("rw") and (name in ("", "[heap]")) and hi - lo < 4 << 30:
            yield lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("kind", choices=("float", "int"))
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.kind == "float":
        pattern, value_at, before, new = struct.pack("<d", float(a.old)), 0, 16, struct.pack("<d", float(a.new))
    else:  # one 30-bit digit, positive: lv_tag 8, then the digit
        assert 0 < int(a.old) < 2 ** 30 and 0 < int(a.new) < 2 ** 30
        pattern, value_at, before, new = struct.pack("<QI", 8, int(a.old)), 8, 16, struct.pack("<I", int(a.new))
    found = []
    with open(f"/proc/{a.pid}/mem", "r+b" if a.write else "rb", buffering=0) as mem:
        def read(addr, n):
            mem.seek(addr)
            return mem.read(n)

        for lo, hi in regions(a.pid):
            at = lo
            while at < hi:
                try:
                    block = read(at, min(64 << 20, hi - at))
                except (OSError, ValueError, OverflowError):
                    break
                if not block:
                    break
                k = block.find(pattern)
                while k >= 0:
                    addr = at + k
                    if addr % 8 == 0 and k >= before:
                        refs, typ = struct.unpack("<QQ", block[k - before:k])
                        try:
                            name_ptr = struct.unpack("<Q", read(typ + 24, 8))[0]
                            name = read(name_ptr, 16).split(b"\0")[0].decode("ascii", "replace")
                        except (OSError, ValueError, OverflowError, struct.error):
                            name = ""
                        if name == a.kind and 0 < refs < 1000:
                            found.append((addr + value_at, refs))
                    k = block.find(pattern, k + 1)
                at += max(8, len(block) - 64)  # overlap, so an object across two blocks is not missed
                if len(block) < 64 << 20:
                    break
        found = sorted(set(found))
        print(f"{len(found)} {a.kind} object(s) hold {a.old}: {[(hex(x), f'{r} reference(s)') for x, r in found]}")
        if a.write:
            if len(found) != 1:
                raise SystemExit("not exactly one object: nothing written")
            mem.seek(found[0][0])
            mem.write(new)
            print(f"written; now reads {struct.unpack('<d' if a.kind == 'float' else '<I', read(found[0][0], len(new)))[0]}")


if __name__ == "__main__":
    main()
