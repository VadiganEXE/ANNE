"""Peek safetensors headers over HTTP range requests without downloading weights."""
import urllib.request, json, struct

tok = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()


def read_range(url, start, length):
    req = urllib.request.Request(url, headers={
        'Authorization': 'Bearer ' + tok,
        'Range': f'bytes={start}-{start + length - 1}',
    })
    return urllib.request.urlopen(req, timeout=60).read()


def peek_header(url, max_header=8_000_000):
    b = read_range(url, 0, 8)
    n = struct.unpack('<Q', b)[0]
    assert n < max_header, f'header too big: {n}'
    hdr = json.loads(read_range(url, 8, n))
    return n, hdr


if __name__ == '__main__':
    import sys
    url = sys.argv[1]
    n, hdr = peek_header(url)
    print(f'header bytes: {n}')
    meta = hdr.pop('__metadata__', None)
    print('metadata:', meta)
    print(f'num tensors: {len(hdr)}')
    for k in sorted(hdr)[:400]:
        v = hdr[k]
        print(f"{k}: {v['dtype']} {v['shape']}")
