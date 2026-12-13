"""Upload the verified v0.4 output model to the HF Hub (replaces the old
broken v0.2 blob in the same repo).

Env hardening from the upload war story (download/ANNE_STATUS.md):
  HF_HUB_ENABLE_HF_TRANSFER=1  (Rust streamer, small fixed buffer)
  HF_HUB_DISABLE_XET=1         (the xet chunk-dedup backend OOMs on 3.9GB boxes)

Server-side sha verification happens AFTER upload (HfApi model_info lfs oid).
The old repo's other files keep their names; model.safetensors is replaced
in place. Only run AFTER the final 48-seq gate passes.
"""
import hashlib
import os
import sys

os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'

SRC = '/home/z/my-project/anne_github/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
TOK = '/home/z/my-project/anne_repo/Hf.txt'
REPO = 'VADAGIN/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'

from huggingface_hub import HfApi  # noqa: E402


def sha256(path, _blk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(_blk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    model = SRC + '/model.safetensors'
    local_sha = sha256(model)
    print('local  sha256:', local_sha, flush=True)
    bench = __import__('json').load(open('/home/z/my-project/anne_github/state/v04_benchmark.json'))
    print('gate: nll_out', bench['nll_out'], 'delta', bench['delta'], flush=True)

    api = HfApi(token=open(TOK).read().strip())
    w = api.whoami()
    print('namespace:', w['name'], flush=True)
    url = api.upload_folder(
        folder_path=SRC,
        repo_id=REPO,
        repo_type='model',
        commit_message='ANNE v0.4: evidence-gated donor-expert blend (188 slots, kappa=0.025, NLL gate '
                       f"{bench['nll_out']} vs base 1.2369, delta {bench['delta']})",
        commit_description=(f'model.safetensors sha256 {local_sha}\n'
                            'v0.4 = v0.3.1 transplant re-blended per-slot toward base under a measured '
                            'perturbation bound; 188/192 slots retain donor content, 4 reverted to '
                            'byte-identical base. Full evidence in the model card.'),
    )
    print('uploaded:', url, flush=True)
    print('link: https://huggingface.co/' + REPO, flush=True)

    info = api.model_info(REPO, files_metadata=True)
    for s in info.siblings:
        if s.rfilename == 'model.safetensors' and getattr(s, 'lfs', None):
            print('server sha256:', s.lfs.get('oid'), flush=True)
            print('VERIFIED' if s.lfs.get('oid') == local_sha else 'SHA MISMATCH!', flush=True)
            print('server size:', s.lfs.get('size'), flush=True)


if __name__ == '__main__':
    main()
