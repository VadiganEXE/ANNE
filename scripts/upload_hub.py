"""Upload the verified ANNE output model to the HF Hub.

Resumable via upload_folder (dedup). Target namespace from whoami.
Repo: <ns>/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE
Uses hf_transfer (Rust, small fixed buffer) to avoid the OOM the pure-python
uploader hit on this 3.9 GB RAM box.
"""
import os
import sys

os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'  # xet chunker OOMs (3.1GB anon) on this 3.9GB box
sys.path.insert(0, '/home/z/my-project/anne_repo')
from huggingface_hub import HfApi

SRC = '/home/z/my-project/anne_repo/output/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
tok = open('/home/z/my-project/anne_repo/Hf.txt').read().strip()
sha = open('/home/z/my-project/anne_repo/upload_sha256.txt').read().split()[0]
api = HfApi(token=tok)
info = api.whoami()
ns = info['name']
print(f'namespace: {ns} (type={info.get("type")})')
repo = f'{ns}/Qwen3.5-2B-MoE-A1.3B-abliterated-ANNE'
try:
    api.create_repo(repo, exist_ok=True)
    print('repo ready:', repo)
except Exception as e:
    print('create_repo:', e)
    raise
url = api.upload_folder(
    folder_path=SRC,
    repo_id=repo,
    repo_type='model',
    commit_message='ANNE run 3: expert transplant from Qwen4-35B-A3B (2328 patches, byte-audit PASS)',
    commit_description=(f'model.safetensors sha256 {sha}\n'
                        'FP16, 3,776,697,000 bytes. Byte-audit: exactly 2328 tensors changed, '
                        'nothing outside experts/routers. Functional NLL eval pending (see model card).'),
)
print('uploaded:', url)
print('link: https://huggingface.co/' + repo)
